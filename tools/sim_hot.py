#!/usr/bin/env python3
"""Offline study of expert cache ideas (E5.6, X1 of docs/roadmap/backlog-plan.md): hotness decay, a built-in hot list, ds4's prefill read rule.

Usage: sim_hot.py [--mib 4096,8192,14336] [--read-rule] trace.experts [more traces]

A trace is what sluice writes with SLUICE_TEST_TRACE_EXPERTS=FILE (a session in -i) or --dump-experts FILE (one-shot) together with SLUICE_TEST_TRACE_MARKS=1:
every decode starts with the marker -1, n, n_output, then layer 0..38 with n x 8 expert ids and the last layer with n_output x 8. Slot sizes and pool shares match
create_caches (tools/sim_cache.py has the helpers). The policy of the real cache is replayed, not its timing: per pool (layers with equal expert size), LRU, a batch-loaded
expert (n >= 16 tokens) next to be evicted (decided at ec_release, in the order of the pinned list), and in batches of >= 1,024 tokens (the read-ahead batches) the per-layer quota
with the ordering key counts << 32 | heat as victim rule exactly as take_slot applies it (from the cold end, any slot of any layer over its quota, the lowest key, ties the coldest).
"hit" = the expert was resident when its layer was visited; the bytes read are the misses (read-ahead only moves the time of those reads).

Policies: today; keydecayN (the counters of the key are halved every N decode tokens, the rest as today); lfuN (decode eviction by the lowest decayed count, ties LRU);
the same with "+seed": the counters start from a hot list built from the other traces (leave-one-out, scaled to a maximum of 64); "preload": ds4's idea, the cache is filled at start
from that list as model_preload does (rank order under the pools' free slots), with today's policy afterwards ("preload+seed" also seeds the counters, as --expert-counts does; "preload50"
loads half of each pool's bytes). The preload's bytes are counted apart from the reads of the run.
"""
import array
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_cache  # noqa: E402

N_LAYER, N_EXPERT, R = 40, 256, 8
SCAN_MIN, QUOTA_MIN = 16, 1024


def load(path):
    """-> list of decodes (n, n_out, [per layer: list of ids (with repeats, row order)])."""
    a = array.array("i")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    i, out = 0, []
    while i < len(a):
        if a[i] != -1:
            raise SystemExit(f"{path}: no marker at {i}: record the trace with SLUICE_TEST_TRACE_MARKS=1")
        n, no = a[i + 1], a[i + 2]
        i += 3
        layers = []
        for il in range(N_LAYER):
            rows = n if il < N_LAYER - 1 else no
            layers.append(a[i:i + rows * R])
            i += rows * R
        out.append((n, no, layers))
    return out


class Pool:
    """One pool of the cache: the LRU list (least recent first; the slots pinned by the layer being served are not in it, as in expert_cache.c) and the slots per layer."""

    def __init__(self, slots, layers_in_pool):
        self.slots = slots
        self.q = max(0, (slots - 2 * N_EXPERT) // max(1, layers_in_pool))  # quota_of: (slots - 2 experts) / layers
        self.order = collections.OrderedDict()
        self.layer_n = collections.Counter()  # slots per layer, pinned ones included
        self.pinned_n = 0

    def full(self):
        return len(self.order) + self.pinned_n >= self.slots

    def victim(self, quota, counts, heat, lfu):
        """take_slot: in a batch with the quota on, from the cold end the slot of any layer over its quota with the lowest key (counts << 32 | heat), ties the coldest;
        else (and when no layer is over its quota) the coldest slot. lfu (decode only): the lowest decayed count, ties the coldest."""
        if quota:
            best, bk = None, None
            for k in self.order:
                if self.layer_n[k[0]] <= self.q:
                    continue
                key = (counts[k] << 32) | heat[k]
                if best is None or key < bk:
                    best, bk = k, key
                    if not key:
                        break
            if best is not None:
                return best
        if lfu:
            best, bc = None, None
            for k in self.order:
                if bc is None or counts[k] < bc:
                    best, bc = k, counts[k]
            return best
        return next(iter(self.order))


def preload_order(layer_pool, seed, mib_cap, expert_bytes, slot_bytes_of):
    """model_preload: the experts of the list by count (then layer, expert) while their pool has a free slot and the bytes stay under the cap; then per layer ascending the chosen experts
    in rank order are acquired (ec_acquire + ec_release: each becomes the most recent one). Returns {pool: [(layer, expert)] in the order they enter the LRU list}."""
    free = collections.Counter({gi: slots for gi, slots in layer_pool.values()})
    chosen = collections.defaultdict(list)
    loaded = 0
    for (il, e), c in sorted(seed.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])):
        gi = layer_pool[il][0]
        sb = slot_bytes_of[gi]
        if not free[gi] or loaded + sb > mib_cap:
            continue
        free[gi] -= 1
        loaded += sb
        chosen[il].append(e)
    per_pool = collections.defaultdict(list)
    for il in range(N_LAYER):
        for e in chosen.get(il, []):
            per_pool[layer_pool[il][0]].append((il, e))
    return per_pool, loaded


def simulate(decodes, layer_pool, mode, seed=None, pre=None):
    """mode: ('today',) | ('keydecay', N) | ('lfu', N). seed: initial counters of the key. pre: {pool: [(layer, expert)]} resident before the first decode.
    Returns ({phase: [hits, misses]}, miss log)."""
    kind = mode[0]
    period = mode[1] if len(mode) > 1 else 0
    pools = {}
    counts = collections.Counter(seed or {})
    heat = collections.Counter()
    st = {"prefill1024": [0, 0], "prompt": [0, 0], "decode": [0, 0]}
    dec_tokens = 0
    layers_of = collections.Counter(gi for gi, _ in layer_pool.values())
    for gi, slots in {gi: sl for gi, sl in layer_pool.values()}.items():
        pools[gi] = Pool(slots, layers_of[gi])
        for k in (pre or {}).get(gi, []):
            pools[gi].order[k] = True
            pools[gi].layer_n[k[0]] += 1
    miss_log = []  # per decode: (phase, [per layer sorted missing ids]) for the read rule
    for n, no, layers in decodes:
        phase = "prefill1024" if n >= QUOTA_MIN else "prompt" if n > 1 else "decode"
        in_batch, quota = n >= SCAN_MIN, n >= QUOTA_MIN
        if n == 1 and period:
            dec_tokens += 1
            if dec_tokens % period == 0:
                for k in list(counts):
                    counts[k] >>= 1
                    if not counts[k]:
                        del counts[k]
                for k in list(heat):
                    heat[k] >>= 1
        layer_miss = []
        for il in range(N_LAYER):
            gi, _ = layer_pool[il]
            pool = pools[gi]
            tok = collections.Counter(layers[il])
            uniq = sorted(tok)
            for e in uniq:  # the counters are updated before the acquire
                counts[(il, e)] += 1
                heat[(il, e)] += tok[e]
            kinds = []  # per id in order: "hit" or "fresh"
            miss = []
            for e in uniq:  # ec_acquire: a hit leaves the list (pinned), a miss takes a slot and is pinned
                k = (il, e)
                if k in pool.order:
                    del pool.order[k]
                    pool.pinned_n += 1
                    st[phase][0] += 1
                    kinds.append("hit")
                else:
                    st[phase][1] += 1
                    miss.append(e)
                    if pool.full():
                        v = pool.victim(quota, counts, heat, kind == "lfu" and not in_batch)
                        del pool.order[v]
                        pool.layer_n[v[0]] -= 1
                    pool.pinned_n += 1
                    pool.layer_n[il] += 1
                    kinds.append("fresh")
            for e, kd in zip(uniq, kinds):  # ec_release, in the order of the pinned list: a fresh batch load is the next victim unless its layer is within its quota
                k = (il, e)
                pool.order[k] = True
                if kd == "fresh" and in_batch and not (quota and pool.layer_n[il] <= pool.q):
                    pool.order.move_to_end(k, last=False)
            pool.pinned_n -= len(uniq)
            layer_miss.append(miss)
        miss_log.append((phase, layer_miss))
    return st, miss_log


def hot_list(traces, skip):
    """Counters (one per layer and expert) from every trace but `skip`, scaled to a maximum of 64: the built-in hot list."""
    tot = collections.Counter()
    for name, dec in traces.items():
        if name == skip:
            continue
        c = collections.Counter()
        for n, no, layers in dec:
            for il in range(N_LAYER):
                for e in set(layers[il]):
                    c[(il, e)] += 1
        m = max(c.values())
        for k, v in c.items():
            tot[k] += v * 64 / m
    m = max(tot.values())
    return {k: max(1, int(v * 64 / m)) for k, v in tot.items()}


def read_runs(miss_log, part_bytes, part_off, gap):
    """Reads of the misses of a decode: sluice's rule (three preads per expert, each its aligned span) against the merged one (experts sorted, the parts of runs of ids at most
    `gap` apart read as one range). Returns (reads, bytes) for the old and the merged rule over the batches of >= 1,024 tokens."""
    def span(off, nbytes):
        a = off & ~4095
        b = (off + nbytes + 4095) & ~4095
        return a, b
    old_r = old_b = new_r = new_b = 0
    for phase, layer_miss in miss_log:
        if phase != "prefill1024":
            continue
        for il, miss in enumerate(layer_miss):
            if not miss:
                continue
            for p in range(3):
                off0, nb = part_off[il][p], part_bytes[il][p]
                for e in miss:
                    a, b = span(off0 + e * nb, nb)
                    old_r += 1
                    old_b += b - a
                run = [miss[0]]
                for e in miss[1:] + [None]:
                    if e is not None and e - run[-1] <= gap + 1:
                        run.append(e)
                        continue
                    a, _ = span(off0 + run[0] * nb, nb)
                    _, b = span(off0 + run[-1] * nb, nb)
                    new_r += 1
                    new_b += b - a
                    run = [e] if e is not None else []
    return old_r, old_b, new_r, new_b


def gguf_parts(path):
    """(bytes per expert part, absolute file offset of each part's tensor) per layer: gate, up, down."""
    import struct
    f = open(path, "rb")
    _, _, nt, nk = struct.unpack("<4sIQQ", f.read(24))

    def s():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(t):
        if t == 8:
            s()
        elif t == 9:
            a, n = struct.unpack("<IQ", f.read(12))
            if a in sz:
                f.seek(n * sz[a], 1)
            else:
                for _ in range(n):
                    skip(a)
        else:
            f.seek(sz[t], 1)
    align = 32
    for _ in range(nk):
        key = s()
        t = struct.unpack("<I", f.read(4))[0]
        if key == "general.alignment" and t == 4:
            align = struct.unpack("<I", f.read(4))[0]
        else:
            skip(t)
    tensors = {}
    for _ in range(nt):
        n = s()
        nd = struct.unpack("<I", f.read(4))[0]
        ne = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        ty, off = struct.unpack("<IQ", f.read(12))
        tensors[n] = (ne, ty, off)
    data = (f.tell() + align - 1) // align * align
    pb, po = [], []
    for il in range(N_LAYER):
        b, o = [], []
        for part in ("gate", "up", "down"):
            ne, ty, off = tensors[f"blk.{il}.ffn_{part}_exps.weight"]
            b.append(ne[0] // 256 * sim_cache.BLOCK_BYTES[ty] * ne[1])
            o.append(data + off)
        pb.append(b)
        po.append(o)
    return pb, po


def main():
    args = sys.argv[1:]
    mibs = [4096, 8192, 14336]
    read_rule = False
    while args and args[0].startswith("--"):
        a = args.pop(0)
        if a == "--mib":
            mibs = [int(x) for x in args.pop(0).split(",")]
        elif a == "--read-rule":
            read_rule = True
    model = os.environ.get("MODEL", "models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
    traces = {os.path.basename(p).split(".")[0]: load(p) for p in args}
    spec = sim_cache.spec_from_gguf(model)
    modes = [("today", ("today",)), ("keydecay16", ("keydecay", 16)), ("keydecay64", ("keydecay", 64)), ("keydecay256", ("keydecay", 256)),
             ("lfu16", ("lfu", 16)), ("lfu64", ("lfu", 64)), ("lfu256", ("lfu", 256))]
    print("| Trace | Cache MiB | Policy | Decode hit | Prefill (>=1,024) hit | Short prompt hit | Read MiB in the run | Preload MiB | Read + preload MiB |")
    print("|---|---|---|---|---|---|---|---|---|")
    results = {}
    for name, dec in traces.items():
        seed = hot_list(traces, name) if len(traces) > 1 else None
        for mib in mibs:
            layer_pool = sim_cache.pools(mib << 20, spec)
            eb = {il: e for g, (layers, slot, e) in spec.items() for il in layers}
            slot_of = {}
            for g, (layers, slot, e) in spec.items():
                for il in layers:
                    slot_of[layer_pool[il][0]] = slot
            runs = [(label, mode, None, None, 0) for label, mode in modes]
            if seed:
                runs += [(label + "+seed", mode, seed, None, 0) for label, mode in modes]
                for label, cap, sd in (("preload", 1 << 60, None), ("preload+seed", 1 << 60, seed), ("preload50", (mib << 20) // 2, None)):
                    pre, loaded = preload_order(layer_pool, seed, cap, eb, slot_of)
                    runs.append((label, ("today",), sd, pre, loaded))
            for label, mode, sd, pre, loaded in runs:
                st, ml = simulate(dec, layer_pool, mode, sd, pre)
                rd = {"decode": 0, "prefill1024": 0, "prompt": 0}
                for ph, lm in ml:
                    rd[ph] += sum(len(m) * eb[il] for il, m in enumerate(lm))
                run_mib = sum(rd.values()) / 2**20
                results[(name, mib, label)] = (st, run_mib, loaded / 2**20)

                def rate(ph):
                    h, m = st[ph]
                    return 100 * h / (h + m) if h + m else float("nan")
                print(f"| {name} | {mib} | {label} | {rate('decode'):.2f}% | {rate('prefill1024'):.2f}% | {rate('prompt'):.2f}% | {run_mib:.0f} | {loaded / 2**20:.0f} | {run_mib + loaded / 2**20:.0f} |", flush=True)
                if read_rule and label == "today":
                    pb, po = gguf_parts(model)
                    for gap in (0, 1, 3):
                        o_r, o_b, n_r, n_b = read_runs(ml, pb, po, gap)
                        print(f"|   read rule | {name} {mib} | gap {gap} | prefill reads {o_r} -> {n_r} ({100 * (n_r - o_r) / max(o_r, 1):+.1f}%) | bytes {o_b / 2**20:.0f} -> {n_b / 2**20:.0f} MiB ({100 * (n_b - o_b) / max(o_b, 1):+.1f}%) | | | | |", flush=True)
    # the gate, against today, per trace and size. A gain: 3% fewer MiB read in the run (the preload's bytes apart), or 3 points more decode hit rate; a loss: 1% more MiB
    # read in the run, or 1 point less decode hit rate. The preload's bytes are listed in the table and judged in the text (when they are read, what they cost).
    print("\nGate (a gain: >= 3% fewer MiB read in the run, or >= 3 points more decode hit rate; a loss: >= 1% more MiB read, or >= 1 point less decode hit rate; against today, per trace and size):")
    labels = [l for l, _ in modes] + [l + "+seed" for l, _ in modes] + ["preload", "preload+seed", "preload50"]
    for label in labels:
        gains, losses = [], []
        for (name, mib, lab), (st, run_mib, pre_mib) in results.items():
            if lab != label or label == "today":
                continue
            bst, base_mib, _ = results[(name, mib, "today")]
            rel = 100 * (base_mib - run_mib) / base_mib if base_mib else 0.0

            def dh(x):
                h, m = x["decode"]
                return 100 * h / (h + m) if h + m else 0.0
            dpt = dh(st) - dh(bst)
            note = f"{name}@{mib}: {rel:+.1f}% reads, {dpt:+.2f} points decode hit"
            if rel >= 3 or dpt >= 3:
                gains.append(note)
            if rel <= -1 or dpt <= -1:
                losses.append(note)
        print(f"- {label}: gains {gains or '-'}; losses {losses or '-'}")


if __name__ == "__main__":
    main()
