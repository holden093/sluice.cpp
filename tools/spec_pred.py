#!/usr/bin/env python3
"""Offline study of speculative expert prefetch during generation (E5.9): can the experts of layer L+1 be guessed while layer L runs?

Usage: spec_pred.py [--mib 4096,8192,14336] [--layers] [--window-ms X] [--miss-ms Y] NAME=TRACE.experts:TRACE.pred:TRACE.post [more]    e.g. session=rec/session.experts:rec/session.pred:rec/session.post

TRACE.experts: the true routing picks with decode marks (SLUICE_TEST_TRACE_EXPERTS + SLUICE_TEST_TRACE_MARKS, or --dump-experts) (tools/sim_hot.py reads it).
TRACE.pred: what the test hook SLUICE_TEST_ROUTE_PRED writes (CPU path, one-token decodes): the marker -1, then for the layers 1..39 the 16 best experts of the router of that layer
applied to the hidden state at the entry of the layer (the output of the layer before, after the layer's post norm). Both come from the same run.

Predictors per token and layer L >= 1 (the guess for the true top-8 of layer L, made before layer L's attention or DeltaNet runs):
  a8, a12, a16   the best 8 / 12 / 16 of the hook (layer L's router on the hidden state at its entry)
  d8, d12, d16   the best 8 / 12 / 16 of the hook SLUICE_TEST_ROUTE_PRED_POST (layer L's router input, i.e. after its attention or DeltaNet, with the post norm and router of layer L+1: the guess is
                 ready at the routing of layer L, before its experts run, so it needs no extra GPU to CPU sync; TRACE.post)
  b              the 8 picks of the previous token at layer L (for the first token after a prompt: the last prompt token)
  c8, c12, c16   the union of a and b taken in turn (a1, b1, a2, b2, ...) until k distinct experts
Reported: precision (|guess and true| / |guess|) and recall (|guess and true| / 8), per layer (--layers) and overall; then a replay of the cache at the given sizes in which every guess
is loaded before the layer's routing: into the coldest slot of the pool, as the next victim (the replay is the policy of tools/sim_hot.py; pinned slots are never touched). Measured per
run (decode tokens only): the misses without and with the guess, the misses a guess covered (the expert was loaded by a guess and used by the layer), the reads that were wasted (loaded by
a guess and evicted unused), the extra misses of experts that a guess had evicted (hot experts lost), the bytes read, and the time that the covered misses would hide, with the model of
--window-ms (time from the end of layer L to its routing, E5.8) and --miss-ms (the wait of a layer visit with a miss, E5.8)."""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import array  # noqa: E402
import sim_cache  # noqa: E402
import sim_hot  # noqa: E402

N_LAYER, R, K = sim_hot.N_LAYER, sim_hot.R, 16
L1_MS, BW_GBS, WINDOW = 0.8, 4.5, {"a": 0.5, "c": 0.5, "b": 0.5, "d": 0.75}  # set in main()
PREDICTORS = ["a8", "a12", "a16", "d8", "d12", "d16", "b", "c8", "c12", "c16"]


def load_pred(path):
    a = array.array("i")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    out, i = [], 0
    while i < len(a):
        if a[i] != -1:
            raise SystemExit(f"{path}: no marker at {i}")
        i += 1
        out.append([list(a[i + k * K:i + (k + 1) * K]) for k in range(N_LAYER - 1)])  # layer 1..39
        i += (N_LAYER - 1) * K
    return out


def guesses(dec, pred, post):
    """-> per decode index with n == 1: {predictor: [per layer 1..39: list of ids]}, the true picks [layer 0..39] (8 ids), and the list index."""
    out = {}
    pi = 0
    prev = None  # picks of the previous token per layer
    for di, (n, no, layers) in enumerate(dec):
        if n == 1:
            p = pred[pi]
            pd = post[pi]
            pi += 1
            g = {}
            if prev is not None:
                for name in PREDICTORS:
                    g[name] = []
                    for il in range(1, N_LAYER):
                        a, b = p[il - 1], list(prev[il])
                        if name[0] == "a":
                            g[name].append(a[:int(name[1:])])
                        elif name[0] == "d":
                            g[name].append(pd[il - 1][:int(name[1:])])
                        elif name == "b":
                            g[name].append(b)
                        else:
                            k = int(name[1:])
                            u = []
                            for x, y in zip(a, b + [None] * (K - len(b))):
                                for e in (x, y):
                                    if e is not None and e not in u:
                                        u.append(e)
                                if len(u) >= k:
                                    break
                            g[name].append(u[:k])
            out[di] = g
        prev = [list(layers[il][-R:]) for il in range(N_LAYER)]
    if pi != len(pred) or len(post) != len(pred):
        raise SystemExit(f"{pi} one-token decodes in the picks but {len(pred)} records in the prediction file: not the same run")
    return out


def prec_recall(dec, gs):
    """-> {predictor: {layer: [guessed, hit, true, n]}}"""
    res = {p: collections.defaultdict(lambda: [0, 0, 0, 0]) for p in PREDICTORS}
    for di, g in gs.items():
        if not g:
            continue
        layers = dec[di][2]
        for name in PREDICTORS:
            for il in range(1, N_LAYER):
                tr = set(layers[il][:R])
                gu = g[name][il - 1]
                c = res[name][il]
                c[0] += len(gu)
                c[1] += len(tr & set(gu))
                c[2] += len(tr)
                c[3] += 1
    return res


def replay(dec, layer_pool, gs, name, eb, count_from=0, gate=0):
    """The cache of sim_hot.simulate ('today' policy) with the guesses of predictor `name` (None: no guesses) loaded before each layer's routing in one-token decodes.
    As in expert_cache.c's acquire, the resident experts of a layer are pinned first, then the missing ones take victims. A guess takes the coldest slot that is not one of the guesses
    of the same layer and is put back at the cold end (the next victim); it never takes a pinned slot (pinned slots are not in the list). Counters are for the one-token decodes that
    have a prediction (the same tokens with and without guesses)."""
    pools = {}
    layers_of = collections.Counter(gi for gi, _ in layer_pool.values())
    for gi, slots in {gi: sl for gi, sl in layer_pool.values()}.items():
        pools[gi] = sim_hot.Pool(slots, layers_of[gi])
    counts = collections.Counter()
    heat = collections.Counter()
    spec_slot = set()          # (layer, expert) loaded by a guess and not used yet
    evicted_by_guess = set()   # evicted to make room for a guess
    c = collections.Counter()
    prev_miss = 1 << 30   # misses of the token before (gate: guesses only when it missed at least `gate` experts)
    for di, (n, no, layers) in enumerate(dec):
        tok_miss = 0
        in_batch, quota = n >= sim_hot.SCAN_MIN, n >= sim_hot.QUOTA_MIN
        counted = n == 1 and bool(gs.get(di)) and di >= count_from
        loaded = n == 1 and bool(gs.get(di)) and prev_miss >= gate  # guesses are made in every one-token decode that the gate lets through, counted or not
        if loaded and counted:
            c["guess_tokens"] += 1
        g = gs.get(di) if n == 1 else None
        for il in range(N_LAYER):
            gi, _ = layer_pool[il]
            pool = pools[gi]
            mine = set()  # the guesses loaded for this layer
            if name and loaded and il >= 1:
                for e in g[name][il - 1]:
                    k = (il, e)
                    if k in pool.order:
                        continue
                    if pool.full():
                        v = next((x for x in pool.order if x not in mine), None)
                        if v is None:
                            continue
                        del pool.order[v]
                        pool.layer_n[v[0]] -= 1
                        if v in spec_slot:
                            if counted:
                                c["wasted"] += 1
                            spec_slot.discard(v)
                        else:
                            evicted_by_guess.add(v)
                    pool.layer_n[il] += 1
                    pool.order[k] = True
                    pool.order.move_to_end(k, last=False)
                    spec_slot.add(k)
                    mine.add(k)
                    if counted:
                        c["spec_reads"] += 1
                        c["spec_bytes"] += eb[il]
            tok = collections.Counter(layers[il])
            uniq = sorted(tok)
            for e in uniq:
                counts[(il, e)] += 1
                heat[(il, e)] += tok[e]
            hits = [e for e in uniq if (il, e) in pool.order]
            fresh = [e for e in uniq if (il, e) not in pool.order]
            cov = 0
            for e in hits:
                k = (il, e)
                del pool.order[k]
                pool.pinned_n += 1
                if k in spec_slot:
                    spec_slot.discard(k)
                    cov += 1
            for e in fresh:
                k = (il, e)
                if counted and k in evicted_by_guess:
                    c["lost"] += 1
                evicted_by_guess.discard(k)
                if pool.full():
                    v = pool.victim(quota, counts, heat, False)
                    del pool.order[v]
                    pool.layer_n[v[0]] -= 1
                    if v in spec_slot:
                        if counted:
                            c["wasted"] += 1
                        spec_slot.discard(v)
                pool.pinned_n += 1
                pool.layer_n[il] += 1
            for e in hits + fresh:
                k = (il, e)
                pool.order[k] = True
                if e in fresh and in_batch and not (quota and pool.layer_n[il] <= pool.q):
                    pool.order.move_to_end(k, last=False)
            pool.pinned_n -= len(uniq)
            tok_miss += len(fresh)
            if counted:
                # The wait of the layer visit, in the model of the docstring: m reads cost L1 + m x (expert bytes / bandwidth), the guesses of the layer (g, covered or not) start a window
                # earlier and share the bandwidth with the reads that the routing still asks for.
                per = eb[il] / (BW_GBS * 1e9) * 1000.0
                mb, g_n = len(fresh) + cov, len(mine)
                c["wait_base"] += (L1_MS + mb * per) if mb else 0.0
                w = WINDOW[name[0]] if name else 0.0
                if len(fresh):
                    c["wait_new"] += max(L1_MS + len(fresh) * per, L1_MS + (g_n + len(fresh)) * per - w)
                elif cov:
                    c["wait_new"] += max(0.0, L1_MS + g_n * per - w)
                c["misses"] += len(fresh)
                c["covered"] += cov
                c["bytes"] += len(fresh) * eb[il]
                if len(fresh) == 0 and cov > 0:
                    c["visits_covered_all"] += 1
                if fresh:
                    c["visits_missing"] += 1
        if n == 1:
            prev_miss = tok_miss
        if counted:
            c["tokens"] += 1
    c["wasted"] += len(spec_slot)
    return c


def main():
    args = sys.argv[1:]
    mibs = [4096, 8192, 14336]
    global L1_MS, BW_GBS
    window_ms, window_d_ms, miss_ms = 0.5, 0.75, 1.1
    layers_out = False
    guess_ms = 0.0
    while args and args[0].startswith("--"):
        a = args.pop(0)
        if a == "--mib":
            mibs = [int(x) for x in args.pop(0).split(",")]
        elif a == "--window-ms":
            window_ms = float(args.pop(0))
        elif a == "--window-d-ms":
            window_d_ms = float(args.pop(0))
        elif a == "--miss-ms":
            miss_ms = float(args.pop(0))
        elif a == "--l1-ms":
            L1_MS = float(args.pop(0))
        elif a == "--bw-gbs":
            BW_GBS = float(args.pop(0))
        elif a == "--guess-ms":
            guess_ms = float(args.pop(0))
        elif a == "--layers":
            layers_out = True
    WINDOW.update({"a": window_ms, "c": window_ms, "b": window_ms, "d": window_d_ms})
    model = os.environ.get("MODEL", "models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
    spec = sim_cache.spec_from_gguf(model)
    eb = {il: e for g, (layers, slot, e) in spec.items() for il in layers}
    traces = {}
    for a in args:
        name, files = a.split("=")
        ex, pr, po = files.split(":")
        dec = sim_hot.load(ex)
        cf = max((i for i, d in enumerate(dec) if d[0] > 1), default=0) + 1 if name.endswith("-warm") else 0  # the timed decodes of a warm run start after its last batch
        traces[name] = (dec, guesses(dec, load_pred(pr), load_pred(po)), cf)
    print("### Precision and recall of the true top-8 (decode tokens, layers 1 to 39)\n")
    print("| Trace | Predictor | Guesses per layer | Precision | Recall | Tokens |\n|---|---|---|---|---|---|")
    allres = {}
    for name, (dec, gs, cf) in traces.items():
        pr = prec_recall(dec, {k: v for k, v in gs.items() if k >= cf})
        allres[name] = pr
        for p in PREDICTORS:
            g = sum(v[0] for v in pr[p].values()); h = sum(v[1] for v in pr[p].values()); t = sum(v[2] for v in pr[p].values()); nn = max(v[3] for v in pr[p].values())
            print(f"| {name} | {p} | {g / (nn * 39):.1f} | {100 * h / g:.1f}% | {100 * h / t:.1f}% | {nn} |")
    if layers_out:
        print("\n### Per layer (recall of the true top-8, %)\n")
        print("| Layer | " + " | ".join(f"{n} {p}" for n in traces for p in ("a8", "b", "c8", "c16")) + " |\n|---|" + "---|" * (4 * len(traces)))
        for il in range(1, N_LAYER):
            cells = []
            for name in traces:
                for p in ("a8", "b", "c8", "c16"):
                    v = allres[name][p][il]
                    cells.append(f"{100 * v[1] / v[2]:.0f}")
            print(f"| {il} | " + " | ".join(cells) + " |")
    if guess_ms:
        print("\n### Net gain with the cost of the guess and a gate (guesses only after a token with at least T misses)\n")
        print(f"The guess costs {guess_ms} ms of GPU time per token that makes one (E5.8: post norm + router matrices + route of 39 layers).\n")
        print("| Trace | Cache MiB | Predictor | T | Tokens with guesses | Gain ms/token (before cost) | Cost ms/token | Net ms/token | Net % of 41.5 ms | Read MiB with / without |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for name, (dec, gs, cf) in traces.items():
            for mib in mibs:
                lp = sim_cache.pools(mib << 20, spec)
                base = replay(dec, lp, gs, None, eb, cf)
                nt = max(1, base["tokens"])
                for p in ("d8", "d12"):
                    for T in (0, 1, 2, 4, 8, 16):
                        c = replay(dec, lp, gs, p, eb, cf, T)
                        gain = (c["wait_base"] - c["wait_new"]) / nt
                        cost = guess_ms * c["guess_tokens"] / nt
                        print(f"| {name} | {mib} | {p} | {T} | {c['guess_tokens']} of {nt} | {gain:.2f} | {cost:.2f} | {gain - cost:.2f} | {100 * (gain - cost) / 41.5:.1f}% | {(c['bytes'] + c['spec_bytes']) / 2**20:.0f} / {base['bytes'] / 2**20:.0f} |")
    print("\n### Replay of the cache (decode tokens)\n")
    print("| Trace | Cache MiB | Predictor | Misses/token without | with | Covered/token | Wasted reads/token | Hot lost/token | Read MiB without | with | Visits fully covered/token | Estimated gain ms/token | % of a 41.5 ms token |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, (dec, gs, cf) in traces.items():
        for mib in mibs:
            lp = sim_cache.pools(mib << 20, spec)
            base = replay(dec, lp, gs, None, eb, cf)
            nt = max(1, base["tokens"])
            for p in PREDICTORS:
                c = replay(dec, lp, gs, p, eb, cf)
                gain = (c["wait_base"] - c["wait_new"]) / nt
                print(f"| {name} | {mib} | {p} | {base['misses'] / nt:.2f} | {c['misses'] / nt:.2f} | {c['covered'] / nt:.2f} | {c['wasted'] / nt:.2f} | {c['lost'] / nt:.2f} | "
                      f"{base['bytes'] / 2**20:.0f} | {(c['bytes'] + c['spec_bytes']) / 2**20:.0f} | {c['visits_covered_all'] / nt:.2f} | {gain:.2f} | {100 * gain / 41.5:.1f}% |")


if __name__ == "__main__":
    main()
