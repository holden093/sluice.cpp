#!/usr/bin/env python3
"""Replays --dump-experts traces through expert cache policies.

Usage: sim_cache.py trace.experts:N_PROMPT:UBATCH [more traces]

A trace holds 8 ids per layer per token, in layer order, and the final layer of a
batch covers only its last token. N_PROMPT and UBATCH say how the prompt was split,
so the trace can be cut back into the requests the engine made. Each trace starts a
new process with an empty cache, like the engine. Pass one trace to check against a
real run.

Slot sizes and pool shares match create_caches in src/model.c for the model of MODEL (default: the
Qwen3.6 file); for a split model give every part that holds experts, comma-separated. CACHE_MIB
(default 2048,4096,8192) lists the cache sizes. "Read per generated token" is the expert bytes of the
generation misses, without the page rounding of the reads and without any prefetch.
"""
import array
import collections
import os
import sys

N_LAYER, N_EXPERT, N_ROUTED = 40, 256, 8


def load_requests(path, n_prompt, ubatch):
    """Yields (layer, set of ids, in_batch, is_generation) per ec_acquire."""
    ids = array.array("i")
    with open(path, "rb") as f:
        ids.frombytes(f.read())
    i = 0
    out = []
    sizes = [min(ubatch, n_prompt - s) for s in range(0, n_prompt, ubatch)]
    total_prompt_ids = sum(n * 8 * (N_LAYER - 1) + 8 for n in sizes)
    n_gen = (len(ids) - total_prompt_ids) // (N_LAYER * N_ROUTED)
    for n, is_gen in [(n, False) for n in sizes] + [(1, True)] * n_gen:
        for il in range(N_LAYER):
            rows = n if il < N_LAYER - 1 else 1
            count = rows * N_ROUTED
            out.append((il, frozenset(ids[i:i + count]), n > 1, is_gen))
            i += count
    if i != len(ids):
        raise SystemExit(f"{path}: consumed {i} of {len(ids)} ids")
    return out


class Lru:
    """The engine's policy: LRU, with batch-loaded experts next to be evicted."""

    def __init__(self, slots, _layer_count=None):
        self.slots = slots
        self.order = collections.OrderedDict()  # least recent first

    def access(self, key, in_batch, hit):
        if hit:
            self.order.move_to_end(key)

    def insert(self, key, in_batch):
        self.order[key] = True
        if in_batch:
            self.order.move_to_end(key, last=False)

    def victim(self, pinned):
        for k in self.order:
            if k not in pinned:
                del self.order[k]
                return k
        raise SystemExit("no victim")


class Lfu(Lru):
    """Evicts the lowest use count, ties by least recent. Counts survive eviction."""

    def __init__(self, slots, _=None):
        super().__init__(slots)
        self.count = collections.Counter()

    def access(self, key, in_batch, hit):
        self.count[key] += 1
        if hit:
            self.order.move_to_end(key)

    def victim(self, pinned):
        best = min((k for k in self.order if k not in pinned), key=lambda k: self.count[k])
        del self.order[best]
        return best


class Hybrid(Lru):
    """Two segments: a key returns to the protected part only on a repeat use.

    Probation is evicted first, so one-time visits cannot push out repeated experts.
    Protected is capped, and its oldest entries fall back to probation.
    """

    def __init__(self, slots, _=None):
        super().__init__(slots)
        self.protected = collections.OrderedDict()
        self.cap = int(slots * 0.8)

    def access(self, key, in_batch, hit):
        if not hit:
            return
        if key in self.protected:
            self.protected.move_to_end(key)
        elif not in_batch:
            del self.order[key]
            self.protected[key] = True
            while len(self.protected) > self.cap:
                old, _ = self.protected.popitem(last=False)
                self.order[old] = True
        else:
            self.order.move_to_end(key)

    def victim(self, pinned):
        for k in self.order:
            if k not in pinned:
                del self.order[k]
                return k
        for k in self.protected:
            if k not in pinned:
                del self.protected[k]
                return k
        raise SystemExit("no victim")


def pools(budget, spec):
    """spec: {group key: (layers, slot bytes, expert bytes)}. Returns layer -> (group, slots)."""
    total = sum(len(l) * N_EXPERT * e for l, s, e in spec.values())
    out = {}
    for gi, (layers, slot, ebytes) in enumerate(spec.values()):
        share = int(budget * (len(layers) * N_EXPERT * ebytes / total))
        one_layer = (ebytes + 3 * 8192) * N_EXPERT
        share = max(share, one_layer)
        slots = min(share // slot, len(layers) * N_EXPERT)
        for il in layers:
            out[il] = (gi, slots, ebytes)
    return out


def simulate(requests_by_run, policy_cls, layer_pool):
    stats = {"gh": 0, "gm": 0, "ph": 0, "pm": 0, "gen_bytes": 0, "gen_visits": 0}
    for reqs in requests_by_run:
        caches = {}
        for il, ids, in_batch, is_gen in reqs:
            gi, slots, ebytes = layer_pool[il]
            stats["gen_visits"] += is_gen
            c = caches.setdefault(gi, (policy_cls(slots), set()))
            pol, present = c
            pinned = {(il, e) for e in ids}
            misses = []
            for e in sorted(ids):
                k = (il, e)
                hit = k in present
                pol.access(k, in_batch, hit)
                if hit:
                    stats["gh" if is_gen else "ph"] += 1
                else:
                    stats["gm" if is_gen else "pm"] += 1
                    stats["gen_bytes"] += ebytes if is_gen else 0
                    misses.append(k)
            for k in misses:
                if len(present) >= slots:
                    present.discard(pol.victim(pinned))
                present.add(k)
                pol.insert(k, in_batch)
    return stats


def read_spec(path):
    """Tensor shapes and types from a GGUF header."""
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
    for _ in range(nk):
        s()
        skip(struct.unpack("<I", f.read(4))[0])
    tensors = {}
    for _ in range(nt):
        n = s()
        nd = struct.unpack("<I", f.read(4))[0]
        ne = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        ty, _ = struct.unpack("<IQ", f.read(12))
        tensors[n] = (ne, ty)
    return tensors


# Bytes per 256 elements, as in gguf_row_bytes.
BLOCK_BYTES = {8: 272, 12: 144, 13: 176, 14: 210, 21: 110, 23: 136, 30: 512}


def spec_from_gguf(path):
    """Groups layers by expert bytes, the way create_caches does."""
    tensors = {}
    for part in path.split(","):
        tensors.update(read_spec(part))
    groups = {}
    for il in range(N_LAYER):
        ebytes = 0
        slot = 0
        for part in ("gate", "up", "down"):
            ne, ty = tensors[f"blk.{il}.ffn_{part}_exps.weight"]
            b = ne[0] // 256 * BLOCK_BYTES[ty] * ne[1]
            ebytes += b
            slot += ((b + 4095) & ~4095) + 4096
        g = groups.setdefault(ebytes, ([], 0, ebytes))
        groups[ebytes] = (g[0] + [il], max(g[1], slot), ebytes)
    return groups


def main():
    model = os.environ.get("MODEL", "models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
    runs = []
    for a in sys.argv[1:]:
        path, n_prompt, ubatch = a.split(":")
        runs.append(load_requests(path, int(n_prompt), int(ubatch)))
    spec = spec_from_gguf(model)
    print("| Cache MiB | Policy | Generation hit rate | Prompt hit rate | Read per generated token (MiB) |")
    print("|---|---|---|---|---|")
    for mib in (int(x) for x in os.environ.get("CACHE_MIB", "2048,4096,8192").split(",")):
        layer_pool = pools(mib << 20, spec)
        for name, cls in (("LRU", Lru), ("LFU", Lfu), ("Hybrid", Hybrid)):
            st = simulate(runs, cls, layer_pool)
            g = st["gh"] + st["gm"]
            p = st["ph"] + st["pm"]
            tokens = st["gen_visits"] / N_LAYER
            print(f"| {mib} | {name} | {100 * st['gh'] / max(g, 1):.1f}% | {100 * st['ph'] / max(p, 1):.1f}% | {st['gen_bytes'] / max(tokens, 1) / (1 << 20):.1f} |", flush=True)


if __name__ == "__main__":
    main()
