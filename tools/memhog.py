#!/usr/bin/env python3
"""Memory pressure for the governor stress run. Usage: memhog.py [floor GiB] [hold seconds]

Takes memory in steps until MemAvailable reaches the floor, holds it, then frees it.
It stops growing and frees early if memory stalls get serious, to protect the desktop.
Prints a time series of MemAvailable and memory pressure.
"""
import mmap
import sys
import time

floor = float(sys.argv[1]) if len(sys.argv) > 1 else 1.2
hold = float(sys.argv[2]) if len(sys.argv) > 2 else 60
STEP = 1 << 29
ABORT_PSI = 25.0


def available():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1 << 20)
    raise SystemExit("no MemAvailable")


def psi():
    some = full = 0.0
    for line in open("/proc/pressure/memory"):
        v = float(line.split()[1].split("=")[1])
        if line.startswith("some"):
            some = v
        else:
            full = v
    return some, full


blocks = []
t0 = time.time()
peak_full = 0.0


def report(state):
    global peak_full
    some, full = psi()
    peak_full = max(peak_full, full)
    print(f"{time.time() - t0:7.1f} s {state:8} held {len(blocks) * STEP / (1 << 30):6.1f} GiB, available {available():6.2f} GiB, psi some {some:5.2f} full {full:5.2f}", flush=True)
    return full


aborted = False
while available() > floor:
    if report("growing") > ABORT_PSI:
        aborted = True
        break
    m = mmap.mmap(-1, STEP)
    for off in range(0, STEP, 4096):
        m[off] = 1
    blocks.append(m)
    time.sleep(0.5)

end = time.time() + hold
while time.time() < end and not aborted:
    if report("holding") > ABORT_PSI:
        aborted = True
    time.sleep(5)

for m in blocks:
    m.close()
blocks.clear()
for _ in range(6):
    report("freed")
    time.sleep(5)
print(f"peak full pressure {peak_full:.2f}%, {'aborted for safety' if aborted else 'completed'}")
