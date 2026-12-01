#!/usr/bin/env python3
"""O_DIRECT read throughput of the model file against the size of one read (E5.6: what merging adjacent expert parts into one read would buy).

Usage: ssd_read_sizes.py MODEL [threads=32] [GiB per size=1.5]

Reads blocks of each size at random 4 KiB-aligned offsets inside the file with `threads` threads (sluice's reader threads: EC_READERS 32), `GiB` per size, and prints GB/s and
reads/s. Sizes: 0.6 MiB (one expert part of this model), then 2x, 3x, 6x (runs of adjacent parts), and 1.8 MiB (an expert's three parts as one read, as the repack hook allows).
Sequential offsets inside each block are not needed: the point is the cost of a read as a function of its size. Run it under flock, a capped scope and memwatch like any model run.
"""
import mmap
import os
import random
import sys
import threading
import time


def main():
    path = sys.argv[1]
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    gib = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
    size_file = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    part = 4096 * 150  # about 0.6 MiB: an expert part rounded to the sector
    print("| Read size | GB/s | reads/s | MiB per read |")
    print("|---|---|---|---|")
    for mult in (1, 2, 3, 6, 12):
        sz = part * mult
        n = int(gib * (1 << 30) / sz)
        rnd = random.Random(7)
        offs = [rnd.randrange(0, (size_file - sz) // 4096) * 4096 for _ in range(n)]
        it = iter(offs)
        lock = threading.Lock()

        def work():
            buf = mmap.mmap(-1, sz)
            while True:
                with lock:
                    o = next(it, None)
                if o is None:
                    return
                got = os.preadv(fd, [buf], o)
                if got != sz:
                    raise SystemExit(f"short read {got} of {sz}")
        t0 = time.time()
        ths = [threading.Thread(target=work) for _ in range(threads)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        dt = time.time() - t0
        print(f"| {sz / (1 << 20):.2f} | {n * sz / dt / 1e9:.2f} | {n / dt:.0f} | {sz / (1 << 20):.2f} |", flush=True)


if __name__ == "__main__":
    main()
