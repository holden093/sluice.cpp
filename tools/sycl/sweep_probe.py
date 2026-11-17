#!/usr/bin/env python3
"""Responsiveness probes for the power/cache sweep (Y5s). Runs until it gets SIGTERM from its parent (exact PID) or --seconds ends, then
writes a JSON summary to OUT. Three probes, one thread each is avoided on purpose (GIL): the tick probe runs in this process, the compile and
memory-touch probes run as non-blocking child processes (one at a time) polled by the main loop.
  tick:    sleep to a 100 ms deadline, then a fixed 4 ms busy task (sha256 of 4 MiB, repeated to ~4 ms); records lateness of the wake-up and the
           task time (p50/p99, ms)
  compile: gcc -O2 -c src/quant.c every ~4 s, wall time (p50/p99, s)
  touch:   a child allocates and touches 512 MiB every ~8 s, in 4 MiB steps; records the slowest step and the total (p50/p99 over cycles)
Usage: sweep_probe.py OUT [--seconds N]"""
import hashlib, json, os, signal, statistics, subprocess, sys, time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
stop = False
def on_term(*_):
    global stop
    stop = True
signal.signal(signal.SIGTERM, on_term)
signal.signal(signal.SIGINT, on_term)

TOUCH = ("import time,sys\nt0=time.perf_counter();b=bytearray(512<<20);w=0.0\n"
         "for i in range(0,len(b),4<<20):\n s=time.perf_counter();b[i:i+(4<<20)]=b'\\x01'*(4<<20);w=max(w,time.perf_counter()-s)\n"
         "print(time.perf_counter()-t0,w)\n")

def pct(v, q):
    if not v:
        return None
    s = sorted(v)
    return s[min(len(s) - 1, int(q * len(s)))]

def main():
    out = sys.argv[1]
    secs = float(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else 1e9
    data = os.urandom(1 << 22)
    t_end = time.time() + secs
    late, task, comp, touch, tmax = [], [], [], [], []
    next_comp, next_touch = time.time() + 2, time.time() + 4
    cproc = tproc = None
    cstart = 0.0
    nxt = time.perf_counter() + 0.1
    while not stop and time.time() < t_end:
        d = nxt - time.perf_counter()
        if d > 0:
            time.sleep(d)
        late.append((time.perf_counter() - nxt) * 1000)
        s = time.perf_counter()
        hashlib.sha256(data).digest()
        task.append((time.perf_counter() - s) * 1000)
        nxt += 0.1
        if nxt < time.perf_counter():
            nxt = time.perf_counter() + 0.1
        now = time.time()
        if cproc is not None and cproc.poll() is not None:
            comp.append(time.perf_counter() - cstart)
            cproc = None
            next_comp = now + 4
        if tproc is not None and tproc.poll() is not None:
            try:
                a_, b_ = tproc.stdout.read().split()
                touch.append(float(a_)); tmax.append(float(b_))
            except ValueError:
                pass
            tproc = None
            next_touch = now + 8
        if cproc is None and tproc is None and now >= next_comp and next_comp <= next_touch:
            cstart = time.perf_counter()
            cproc = subprocess.Popen(["gcc", "-O2", "-c", "-o", "/dev/null", "-I", os.path.join(REPO, "src"), os.path.join(REPO, "src", "quant.c")],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=REPO)
        elif cproc is None and tproc is None and now >= next_touch:
            tproc = subprocess.Popen([sys.executable, "-I", "-c", TOUCH], stdout=subprocess.PIPE, text=True)
    for pr in (cproc, tproc):
        if pr is not None:
            pr.kill()
            pr.wait()
    res = {"n_tick": len(late), "tick_late_ms_p50": pct(late, .5), "tick_late_ms_p99": pct(late, .99), "tick_late_ms_max": max(late) if late else None,
           "task_ms_p50": pct(task, .5), "task_ms_p99": pct(task, .99),
           "n_compile": len(comp), "compile_s_p50": pct(comp, .5), "compile_s_p99": pct(comp, .99),
           "n_touch": len(touch), "touch_s_p50": pct(touch, .5), "touch_s_p99": pct(touch, .99), "touch_step_max_s_p50": pct(tmax, .5), "touch_step_max_s_max": max(tmax) if tmax else None}
    with open(out, "w") as f:
        json.dump(res, f)

main()
