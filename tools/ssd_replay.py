#!/usr/bin/env python3
"""Replays the reads of the prefill batches (>= 1,024 tokens) of a trace against the model file with O_DIRECT, sluice's rule against ds4's (E5.6, X1 (d)).

Usage: ssd_replay.py MODEL TRACE [cache MiB=8192] [threads=32] [gap=0]

The misses of every layer of every such batch come from the policy replay of tools/sim_hot.py ("today"). The old rule reads each missing expert's three parts as three reads of
their aligned span; the merged rule sorts the misses by id and reads each run of experts (ids at most `gap` apart) as one range per part. Reads are issued layer by layer, in
that order, by `threads` threads (the first layer's reads, then the next: the order the read-ahead issues them in, without its pacing), each into an aligned buffer; the time is the
wall time of the whole batch's reads. This is the NVMe's side only: no GPU work, no cache copy.
"""
import mmap
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_cache  # noqa: E402
import sim_hot  # noqa: E402


def span(off, nbytes):
    return off & ~4095, (off + nbytes + 4095) & ~4095


def build_reads(miss_log, pb, po, gap, merged):
    reads = []  # (offset, length) in issue order
    for phase, layer_miss in miss_log:
        if phase != "prefill1024":
            continue
        for il, miss in enumerate(layer_miss):
            if not miss:
                continue
            for p in range(3):
                nb, off0 = pb[il][p], po[il][p]
                if not merged:
                    for e in miss:
                        a, b = span(off0 + e * nb, nb)
                        reads.append((a, b - a))
                    continue
                run = [miss[0]]
                for e in miss[1:] + [None]:
                    if e is not None and e - run[-1] <= gap + 1:
                        run.append(e)
                        continue
                    a, _ = span(off0 + run[0] * nb, nb)
                    _, b = span(off0 + run[-1] * nb, nb)
                    reads.append((a, b - a))
                    run = [e] if e is not None else []
    return reads


def replay(fd, reads, threads):
    it = iter(reads)
    lock = threading.Lock()
    total = [0]

    def work():
        buf = mmap.mmap(-1, 1 << 26)
        while True:
            with lock:
                r = next(it, None)
            if r is None:
                return
            off, ln = r
            if ln > len(buf):
                big = mmap.mmap(-1, (ln + 4095) & ~4095)
                os.preadv(fd, [big], off)
                big.close()
            else:
                os.preadv(fd, [memoryview(buf)[:ln]], off)
            total[0] += ln
    t0 = time.time()
    ths = [threading.Thread(target=work) for _ in range(threads)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return time.time() - t0, total[0]


def main():
    model, trace = sys.argv[1], sys.argv[2]
    mib = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
    threads = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    gap = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    spec = sim_cache.spec_from_gguf(model)
    dec = sim_hot.load(trace)
    _, ml = sim_hot.simulate(dec, sim_cache.pools(mib << 20, spec), ("today",))
    pb, po = sim_hot.gguf_parts(model)
    fd = os.open(model, os.O_RDONLY | os.O_DIRECT)
    print("| Rule | Reads | MiB | Seconds | GB/s |")
    print("|---|---|---|---|---|")
    res = {}
    for rep in range(3):  # alternate old / merged three times, take the median
        for label, merged in (("sluice (3 reads per expert)", False), (f"merged runs (gap {gap})", True)):
            reads = build_reads(ml, pb, po, gap, merged)
            dt, tot = replay(fd, reads, threads)
            res.setdefault(label, []).append((dt, len(reads), tot))
    for label, rows in res.items():
        rows.sort()
        dt, n, tot = rows[len(rows) // 2]
        print(f"| {label} | {n} | {tot / 2**20:.0f} | {dt:.2f} | {tot / dt / 1e9:.2f} |  (runs: {', '.join('%.2f' % r[0] for r in rows)})")


if __name__ == "__main__":
    main()
