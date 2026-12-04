#!/usr/bin/env python3
"""The expert reads of a run, and what merging adjacent reads would save (E5.12).

Usage:
  read_log.py summary [--prompt-only] LOG [LOG...]             per log: reads, bytes, read sizes, reads in flight, the time the reads were in flight (union), the groups
  read_log.py replay MODEL LOG [threads=32] [gap=0] [reps=3] [--prompt-only|--demand-only|--prefetch-only]
                                                replays the recorded reads against the model file with O_DIRECT, as recorded and merged (alternating), and prints the wall times

LOG is written by a run with SLUICE_TEST_READ_LOG=FILE (src/expert_cache.c): one 56-byte record for every part (gate, up, down) of an expert that a reader thread read:
cache id, visit, layer, expert, part, demand flag, reads in flight when it started, batch flag, the aligned file range (base, span), start and end time.
A group is the reads of one visit of one cache that follow each other in time (a layer of a batch, or a decode's misses of one layer). Merging: inside a group the reads are sorted by file
offset and a read whose range touches or overlaps the one before, or starts at most `gap` bytes after it, joins it: one read from the first start to the last end (the bytes between
two ranges that are `gap` apart are read too). Neighbouring experts of one part are neighbours in the file, so their ranges touch (they share the 4 KiB page between them).
The replay issues the reads in the order of their start times with `threads` threads and no barriers, each into an aligned buffer, and is the NVMe's side only: no GPU work, no copy
into the slots, no repack. It says what the reads would cost, not what a prompt would save: the saving on the critical path is at most the time the GPU waited for them."""
import collections
import mmap
import os
import struct
import sys
import threading
import time

REC = struct.Struct("<8iQQdd")  # cache, visit, layer, expert, part, demand, inflight, batch, base, span, t0, t1


def load(path):
    data = open(path, "rb").read()
    n = len(data) // REC.size
    out = []
    for i in range(n):
        c, v, l, e, p, d, f, bt, base, span, t0, t1 = REC.unpack_from(data, i * REC.size)
        out.append({"cache": c, "visit": v, "layer": l, "expert": e, "part": p, "demand": d, "inflight": f, "batch": bt, "base": base, "span": span, "t0": t0, "t1": t1})
    out.sort(key=lambda r: r["t0"])
    return out


def groups(recs, gap_s=0.02):
    """Reads of one (cache, visit) that follow each other (a pause of more than gap_s between the end of the latest and the start of the next starts a new group)."""
    open_g = {}
    out = []
    for r in recs:
        k = (r["cache"], r["visit"])
        g = open_g.get(k)
        if g is None or r["t0"] - g["end"] > gap_s:
            g = {"reads": [], "end": r["t1"]}
            open_g[k] = g
            out.append(g)
        g["reads"].append(r)
        g["end"] = max(g["end"], r["t1"])
    return out


def merge(reads, gap=0):
    """Merged ranges [(base, end, first_t0)] of the reads of one group, per part, sorted by offset."""
    by_part = collections.defaultdict(list)
    for r in reads:
        by_part[r["part"]].append(r)
    out = []
    for p in sorted(by_part):
        rs = sorted(by_part[p], key=lambda r: r["base"])
        cur = None
        for r in rs:
            a, b = r["base"], r["base"] + r["span"]
            if cur and a <= cur[1] + gap:
                cur[1] = max(cur[1], b)
                cur[2] = min(cur[2], r["t0"])
            else:
                if cur:
                    out.append(tuple(cur))
                cur = [a, b, r["t0"]]
        if cur:
            out.append(tuple(cur))
    return out


def union_time(recs):
    iv = sorted((r["t0"], r["t1"]) for r in recs)
    tot, cur_a, cur_b = 0.0, None, None
    for a, b in iv:
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                tot += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        tot += cur_b - cur_a
    return tot


def summary(path, gap=0, only=None):
    recs = load(path)
    if only == "prompt":
        recs = [r for r in recs if (not r["demand"]) or r["batch"]]
    if not recs:
        print(f"{path}: no reads")
        return
    sizes = sorted(r["span"] for r in recs)
    tot = sum(sizes)
    g = groups(recs)
    merged = [m for gr in g for m in merge(gr["reads"], gap)]
    mb = sum(b - a for a, b, _ in merged)
    infl = [r["inflight"] for r in recs]
    dem = [r for r in recs if r["demand"]]
    print(f"{os.path.basename(path)}: {len(recs)} reads, {tot / 2**20:.1f} MiB, size median {sizes[len(sizes) // 2] / 1024:.0f} KiB (min {sizes[0] / 1024:.0f}, max {sizes[-1] / 1024:.0f}); "
          f"in flight at a start: mean {sum(infl) / len(infl):.1f}, max {max(infl)}; reads in flight for {union_time(recs):.2f} s of {recs[-1]['t1'] - recs[0]['t0']:.2f} s; "
          f"demand reads {len(dem)} ({sum(r['span'] for r in dem) / 2**20:.1f} MiB); {len(g)} groups; merged (gap {gap}): {len(merged)} reads, {mb / 2**20:.1f} MiB "
          f"({100 * (len(merged) / len(recs) - 1):+.0f}% reads, {100 * (mb / tot - 1):+.1f}% bytes)")


def replay_once(fd, items, threads):
    """items: [(base, nbytes)] in issue order. Returns wall seconds."""
    idx = [0]
    lock = threading.Lock()
    bufs = threading.local()

    def worker():
        while True:
            with lock:
                i = idx[0]
                idx[0] += 1
            if i >= len(items):
                return
            base, n = items[i]
            if not hasattr(bufs, "m") or len(bufs.m) < n:
                bufs.m = mmap.mmap(-1, max(n, 1 << 20))
            got = os.preadv(fd, [memoryview(bufs.m)[:n]], base)
            if got != n:
                raise SystemExit(f"short read: {got} of {n} bytes at {base} (past the end of the file?)")

    ts = [threading.Thread(target=worker) for _ in range(threads)]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return time.perf_counter() - t0


def replay(model, path, threads=32, gap=0, reps=3, only=None):
    recs = load(path)
    if only == "prompt":  # the reads of the prompt's batches: the read-ahead (not demand) and the batch acquires' own; not the preload or a decode's misses
        recs = [r for r in recs if (not r["demand"]) or r["batch"]]
    elif only == "demand":
        recs = [r for r in recs if r["demand"]]
    elif only == "prefetch":
        recs = [r for r in recs if not r["demand"]]
    if not recs:
        print("no reads")
        return
    orig = [(r["t0"], r["base"], r["span"]) for r in recs]
    merged = []
    for g in groups(recs):
        for a, b, t in merge(g["reads"], gap):
            merged.append((t, a, b - a))
    orig.sort()
    merged.sort()
    # Repacked on disk (option b): one read for an expert, its three parts contiguous. The layout is emulated inside the model file (the data is not read for its content): the experts
    # (cache, layer, expert) of the log, in sorted order, get consecutive slots of the size of one expert, 4 KiB aligned, spread over the same range as the real expert tensors, so
    # that the reads are as dense as in a repacked file (an expert's neighbours are the neighbouring ids of its layer).
    grp = groups(recs)
    keys_all = sorted({(r["cache"], r["layer"], r["expert"]) for r in recs})
    layer_rank = {kl: i for i, kl in enumerate(sorted({(k[0], k[1]) for k in keys_all}))}  # one rank for each (cache, layer): 40 layers in all
    sizes_all = []
    per = []
    for g in grp:  # one read an expert and group: what the cache would ask for in one visit (a layer of a batch)
        ex = collections.defaultdict(lambda: [0, 1e30])
        for r in g["reads"]:
            k = (r["cache"], r["layer"], r["expert"])
            ex[k][0] += r["span"]
            ex[k][1] = min(ex[k][1], r["t0"])
        per.append(ex)
        sizes_all.extend(v[0] for v in ex.values())
    sizes_all.sort()
    slot_b = (sizes_all[len(sizes_all) // 2] + 4095) // 4096 * 4096  # the spacing of the emulated layout: the typical expert (the few larger ones, Q6_K, read a little into the next slot)
    rep = []
    rep_merged = []
    for ex in per:  # one group: (b) is one read an expert; (b)+(a) merges the experts of the group that are neighbours in the repacked file
        items = sorted(((layer_rank[(k[0], k[1])] * 256 + k[2]) * slot_b, n, t) for k, (n, t) in ex.items())
        cur = None
        for off, n, t in items:
            rep.append((t, off, n))
            if cur and off <= cur[1] + cur[2] + gap:
                cur[2] = off + n - cur[1]
                cur[0] = min(cur[0], t)
            else:
                if cur:
                    rep_merged.append(tuple(cur))
                cur = [t, off, n]
        if cur:
            rep_merged.append(tuple(cur))
    rep.sort()
    rep_merged.sort()
    fd = os.open(model, os.O_RDONLY | os.O_DIRECT)
    variants = {"as recorded (3 reads an expert)": orig, "(a) merged": merged, "(b) repacked, 1 read an expert": rep, "(b)+(a) repacked and merged": rep_merged}
    res = {k: [] for k in variants}
    for _ in range(reps):
        for k, items in variants.items():
            res[k].append(replay_once(fd, [(b, n) for _, b, n in items], threads))
    best0 = min(res["as recorded (3 reads an expert)"])
    for k, v in res.items():
        items = variants[k]
        nbytes = sum(n for _, _, n in items)
        best = min(v)
        print(f"{os.path.basename(path)} {k}: {len(items)} reads, {nbytes / 2**20:.1f} MiB, best {best:.3f} s ({nbytes / best / 1e9:.2f} GB/s), {100 * (best / best0 - 1):+.1f}% ({best0 - best:+.3f} s) [{', '.join('%.3f' % x for x in v)}]")


def main():
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "summary":
        only = "prompt" if "--prompt-only" in a else None
        for p in a[1:]:
            if not p.startswith("--"):
                summary(p, 0, only)
        return 0
    if len(a) >= 3 and a[0] == "replay":
        only = None
        rest = [x for x in a[3:] if not x.startswith("--")]
        for x in a[3:]:
            if x == "--prompt-only":
                only = "prompt"
            elif x == "--demand-only":
                only = "demand"
            elif x == "--prefetch-only":
                only = "prefetch"
        replay(a[1], a[2], int(rest[0]) if len(rest) > 0 else 32, int(rest[1]) if len(rest) > 1 else 0, int(rest[2]) if len(rest) > 2 else 3, only)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
