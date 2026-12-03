#!/usr/bin/env python3
"""Desktop pressure during a sluice session (E5.8): samples /proc/pressure/{memory,cpu,io} while a piped `-i` session runs, and reports each phase of it.

Usage:
  psi_sampler.py session SLUICE MODEL OUTDIR LABEL [SLUICE ARGS...]   one session; OUTDIR/LABEL.json and LABEL.err
  psi_sampler.py table OUTDIR/LABEL.json...                           markdown rows: per phase the stall time (total deltas) and the highest avg10 of memory, cpu and io

The session (test path `-i`, SLUICE_TEST_REPL=1): the program starts, the first prompt (about 1.5K tokens) goes at once, three more turns follow, then the session waits
long enough for the idle release (`--idle-release 4` is added unless you give one) and a fifth turn makes the cache regrow. Phases: load (start to the ready line), first
prompt, turns 2 to 4, idle (the wait), regrow and last turn. The texts are those of tools/sweep_mem.py. Each phase reports, for the three resources, the growth of
`total=` (microseconds of stall, "some" and, where the kernel has it, "full") and the highest avg10 seen. Pressure of the machine's other programs is in the numbers too: run it quiet,
and compare builds in alternation. Read-only: only /proc/pressure is read."""
import json
import os
import select
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sweep_mem  # noqa: E402

RES = ("memory", "cpu", "io")


def read_psi():
    out = {}
    for r in RES:
        try:
            for line in open("/proc/pressure/" + r):
                kind, *kv = line.split()
                d = dict(x.split("=") for x in kv)
                out[(r, kind)] = (float(d["avg10"]), int(d["total"]))
        except OSError:
            pass
    return out


def session(sluice, model, outdir, label, extra):
    os.makedirs(outdir, exist_ok=True)
    if "--idle-release" not in extra:
        extra = extra + ["--idle-release", "4"]
    env = dict(os.environ, SLUICE_TEST_REPL="1", SLUICE_TEST_IDLE_LOG="1")
    argv = [sluice, "-m", model, "-i", "-P", "chat", "--temp", "0", "-c", "16384", "-n", "64", "--think", "off", "--tools", "off", "--stats"] + extra
    samples = []
    stop = threading.Event()
    t0 = time.time()

    def sampler():
        while not stop.is_set():
            samples.append((time.time() - t0, read_psi()))
            time.sleep(0.25)
    th = threading.Thread(target=sampler)
    th.start()
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    os.set_blocking(p.stderr.fileno(), False)
    os.set_blocking(p.stdout.fileno(), False)
    err = b""
    marks = {}

    def pump(wait=0.2):
        nonlocal err
        select.select([p.stderr, p.stdout], [], [], wait)
        for st in (p.stderr, p.stdout):
            try:
                d = os.read(st.fileno(), 65536)
            except BlockingIOError:
                d = b""
            if st is p.stderr:
                err += d

    def wait_for(needle, start=0, timeout=600):
        end = time.time() + timeout
        while err.find(needle, start) < 0 and time.time() < end and p.poll() is None:
            pump()
        return err.find(needle, start)
    marks["start"] = 0.0
    if wait_for(b"/help lists the commands") < 0:
        p.kill()
        stop.set()
        th.join()
        sys.exit("no ready line: %r" % err[-300:])
    marks["ready"] = time.time() - t0
    msgs = sweep_mem.messages()
    plan = [(0, "first prompt"), (1, "turns 2-4"), (3, None), (4, "regrow")]
    for i in range(5):
        if i == 4:  # wait for the idle release (the log line), then a short pause
            pos = len(err)
            marks["idle_start"] = time.time() - t0
            wait_for(b"idle: release took", pos, 60)
            for _ in range(20):
                pump(0.25)
            marks["idle_end"] = time.time() - t0
        m = msgs[i] if i < 3 else msgs[3 + (i - 3)]
        mark = len(err)
        if i == 0:
            marks["p1_start"] = time.time() - t0
        if i == 1:
            marks["t2_start"] = time.time() - t0
        if i == 4:
            marks["last_start"] = time.time() - t0
        p.stdin.write(m.encode() + b"\n")
        p.stdin.flush()
        if wait_for(b"turn %d:" % (i + 1), mark) < 0:
            p.kill()
            stop.set()
            th.join()
            sys.exit("turn %d did not complete: %r" % (i + 1, err[-300:]))
        marks["turn%d_end" % (i + 1)] = time.time() - t0
        for _ in range(3):
            pump()
    p.stdin.close()
    while p.poll() is None:
        pump(0.5)
    marks["end"] = time.time() - t0
    stop.set()
    th.join()
    open(os.path.join(outdir, label + ".err"), "wb").write(err)
    phases = [("load", 0.0, marks["ready"]), ("first prompt", marks["p1_start"], marks["turn1_end"]), ("turns 2-4", marks["t2_start"], marks["turn4_end"]),
              ("idle", marks["idle_start"], marks["idle_end"]), ("regrow and last turn", marks["last_start"], marks["turn5_end"])]
    res = {"label": label, "argv": argv, "rc": p.returncode, "marks": marks, "released_seen": b"idle: release took" in err, "phases": {}}
    for name, a, b in phases:
        ph = {}
        inside = [s for s in samples if a <= s[0] <= b]
        if len(inside) < 2:
            inside = [min(samples, key=lambda s: abs(s[0] - a)), min(samples, key=lambda s: abs(s[0] - b))]
        for key in inside[0][1]:
            if key not in inside[-1][1]:
                continue
            ph["%s %s" % key] = {"stall_ms": (inside[-1][1][key][1] - inside[0][1][key][1]) / 1000.0, "max_avg10": max(s[1][key][0] for s in inside if key in s[1]), "seconds": b - a}
        res["phases"][name] = ph
    json.dump(res, open(os.path.join(outdir, label + ".json"), "w"), indent=1)
    print(json.dumps({"label": label, "rc": p.returncode, "released": res["released_seen"]}))
    return 0 if p.returncode == 0 else 1


def table(paths):
    rows = [json.load(open(p)) for p in paths]
    print("| Run | Phase | Seconds | memory some ms | memory full ms | cpu some ms | io some ms | io full ms | max avg10 memory some | max avg10 cpu some | max avg10 io some |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        for name, ph in r["phases"].items():
            def g(k, f="stall_ms"):
                return "%.0f" % ph[k][f] if k in ph and f == "stall_ms" else ("%.2f" % ph[k][f] if k in ph else "-")
            sec = next(iter(ph.values()))["seconds"] if ph else 0
            print("| %s | %s | %.1f | %s | %s | %s | %s | %s | %s | %s | %s |" % (r["label"], name, sec, g("memory some"), g("memory full"), g("cpu some"), g("io some"), g("io full"),
                                                                              g("memory some", "max_avg10"), g("cpu some", "max_avg10"), g("io some", "max_avg10")))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 5 and a[0] == "session":
        sys.exit(session(a[1], a[2], a[3], a[4], a[5:]))
    if len(a) >= 2 and a[0] == "table":
        table(a[1:])
        sys.exit(0)
    sys.exit(__doc__)
