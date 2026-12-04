#!/usr/bin/env python3
"""Memory and speed sweep of the interactive modes (E5.7): one `sluice -i` session per run (the test path, piped input, SLUICE_TEST_REPL=1) with the same eight turns, so every
mode meets the same text.

Usage:
  sweep_mem.py run SLUICE MODEL OUTDIR MODE DELAY     one session -> OUTDIR/result.json (run it inside the model lock, a capped scope and memwatch: docs/runbook/tests.md)
  sweep_mem.py table RESULT.json...                   the markdown table of finished runs
MODE: c4096 | c4096_np | c8192 | c8192_np | gov_np (E5.12: a fixed cache, or the governor, with the hot-list preload on or off, _np; SWEEP_ONLY=0 or 2 sends only that message) | fixed4096 | fixed8192 | fixed12288 (--cache-mib N, no governor) | gov (the interactive default: governor, start small, preload) | gov16 (--mem-target-gib 16) | gov_t8 (the governor default with -t 8: the thread default of the GPU path is 4, E5.10) | cpu (--cpu).
DELAY: seconds between the ready line and the first prompt (typing time; 0 = at once).

Turns (the text is docs/history/2026-11-epic/sweep-text.txt, the old single-file runbook, one line per message; -c 16384, -n 128, greedy, --think off, --tools off):
  1 and 2: about 1,300 tokens each (turn 1 is the first prompt after launch; turn 2 the same size with the cache warm), 3: about 8,000 tokens, 4 to 8: five short mixed turns.
Cells: time to the ready line, each turn's prompt and generation rate from its stats line, peak VmRSS and VmLck (/proc status every 0.2 s), the lowest MemAvailable
(/proc/meminfo), the load average at the start and the end, and the sha256 of the context ids (SLUICE_TEST_DUMP_HISTORY): greedy answers must be identical in every mode.
Needs no root: the page cache is not dropped; the state of the model file in it is whatever the earlier runs left (said in the table's conditions)."""
import hashlib
import json
import os
import re
import select
import subprocess
import sys
import time

MODES = {
    "fixed4096": ["--cache-mib", "4096"],
    "fixed8192": ["--cache-mib", "8192"],
    "fixed12288": ["--cache-mib", "12288"],
    "gov": [],
    "gov_t8": ["-t", "8"],
    "c4096": ["--cache-mib", "4096"],
    "c4096_np": ["--cache-mib", "4096", "--preload-hot", "off"],
    "c8192": ["--cache-mib", "8192"],
    "c8192_np": ["--cache-mib", "8192", "--preload-hot", "off"],
    "gov_np": ["--preload-hot", "off"],
    "gov16": ["--mem-target-gib", "16"],
    "cpu": ["--cpu"],
}
SHORT = [
    "Write a Python function that returns the n-th Fibonacci number, and explain it in two sentences.",
    "Describe in a short paragraph how a lighthouse works.",
    "Spiega in italiano, in poche frasi, che cos'e' un numero primo.",
    "What is the derivative of x^3 * sin(x)? Show the steps.",
    "Summarise in three bullet points what we talked about so far.",
]


def messages():
    # a fixed text, so that a rerun sends the same messages as the runs of the results table: the runbook as it was on 2026-12-01 (before the documentation was reorganized)
    txt = " ".join(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "history", "2026-11-epic", "sweep-text.txt"), errors="replace").read().split())
    return [txt[2000:7200], txt[13000:18200], txt[30000:62800]] + SHORT


def meminfo_avail():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return -1


def run(sluice, model, out, mode, delay):
    os.makedirs(out, exist_ok=True)
    ids = os.path.join(out, "ids.txt")
    if os.path.exists(ids):
        os.unlink(ids)
    env = dict(os.environ, SLUICE_TEST_REPL="1", SLUICE_TEST_IDLE_LOG="1", SLUICE_TEST_DUMP_HISTORY=ids)
    only = os.environ.get("SWEEP_ONLY")  # E5.12: "0" or "2": only that message (0: about 1,500 tokens, 2: about 9,500 tokens), -n 1: the first prompt after launch
    argv = [sluice, "-m", model, "-i", "-P", "chat", "--temp", "0", "-c", "16384", "-n", "1" if only else "128", "--think", "off", "--tools", "off", "--stats"] + MODES[mode]
    load0 = float(open("/proc/loadavg").read().split()[0])
    t0 = time.time()
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    os.set_blocking(p.stderr.fileno(), False)
    os.set_blocking(p.stdout.fileno(), False)
    err = b""
    peak = {"VmRSS": 0, "VmLck": 0}
    avail_min = meminfo_avail()
    load_max = load0

    def pump(wait=0.2):
        nonlocal err, avail_min, load_max
        select.select([p.stderr, p.stdout], [], [], wait)
        for st in (p.stderr, p.stdout):
            try:
                d = os.read(st.fileno(), 65536)
            except BlockingIOError:
                d = b""
            if st is p.stderr:
                err += d
        try:
            for line in open("/proc/%d/status" % p.pid):
                k = line.split(":")[0]
                if k in peak:
                    peak[k] = max(peak[k], int(line.split()[1]) // 1024)
        except OSError:
            pass
        avail_min = min(avail_min, meminfo_avail())
        load_max = max(load_max, float(open("/proc/loadavg").read().split()[0]))

    def wait_for(needle, start=0, timeout=900):
        end = time.time() + timeout
        while err.find(needle, start) < 0 and time.time() < end:
            if p.poll() is not None:
                break
            pump()
        return err.find(needle, start)

    if wait_for(b"/help lists the commands", 0, 300) < 0:
        p.kill()
        sys.exit("no ready line: %r" % err[-400:])
    ready = round(time.time() - t0, 2)
    end = time.time() + delay
    while time.time() < end:
        pump()
    msgs = messages()
    if only:
        msgs = [msgs[int(x)] for x in only.split(",")]
    for i, m in enumerate(msgs):
        mark = len(err)
        p.stdin.write(m.encode() + b"\n")
        p.stdin.flush()
        if wait_for(b"turn %d:" % (i + 1), mark) < 0:
            p.kill()
            sys.exit("turn %d did not complete: %r" % (i + 1, err[-400:]))
        for _ in range(3):
            pump()
    p.stdin.close()
    while p.poll() is None:
        pump(0.5)
    txt = err.decode(errors="replace")
    turns = re.findall(r"turn (\d+): prompt (\d+) tokens \(context [\d>\- ]+\) in ([\d.]+) s, generated (\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\)", txt)
    res = {
        "mode": mode, "delay": delay, "ready_s": ready, "rc": p.returncode,
        "turns": [{"n": int(n), "prompt_tokens": int(pt), "prompt_s": float(ps), "prompt_tps": round(int(pt) / float(ps), 1) if float(ps) else None, "gen_tokens": int(gt), "gen_tps": float(gs)}
                  for n, pt, ps, gt, _, gs in turns],
        "peak_rss_mib": peak["VmRSS"], "peak_vmlck_mib": peak["VmLck"], "memavail_min_mib": avail_min,
        "load_start": load0, "load_max": load_max, "load_end": float(open("/proc/loadavg").read().split()[0]),
        "ids_sha256": hashlib.sha256(open(ids, "rb").read()).hexdigest() if os.path.exists(ids) else None,
        "argv": argv[3:], "model_cached_mib_hint": "page cache not dropped",
    }
    open(os.path.join(out, "stderr.txt"), "wb").write(err)
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    print(json.dumps(res))
    return 0 if p.returncode == 0 and len(turns) == len(msgs) else 1


def table(paths):
    rows = [json.load(open(p)) for p in paths]
    print("| Mode | First prompt delay s | Ready s | Turn 1 prompt tok/s (first, ~1.3K) | Turn 2 prompt tok/s (warm, ~1.3K) | 8K prefill tok/s | Gen after 1.3K / warm tok/s | Gen at 8K tok/s | Turns 4-8 gen tok/s | Peak RSS MiB | Peak VmLck MiB | MemAvailable min MiB | Load start / max | ids sha256 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        t = {x["n"]: x for x in r["turns"]}
        mixed = " ".join("%.1f" % t[n]["gen_tps"] for n in range(4, 9) if n in t)
        print("| %s | %g | %.2f | %s | %s | %s | %.1f / %.1f | %.1f | %s | %d | %d | %d | %.1f / %.1f | %s |" % (
            r["mode"], r["delay"], r["ready_s"], t[1]["prompt_tps"], t[2]["prompt_tps"], t[3]["prompt_tps"], t[1]["gen_tps"], t[2]["gen_tps"], t[3]["gen_tps"], mixed,
            r["peak_rss_mib"], r["peak_vmlck_mib"], r["memavail_min_mib"], r["load_start"], r["load_max"], (r["ids_sha256"] or "-")[:8]))


if __name__ == "__main__":
    if len(sys.argv) >= 7 and sys.argv[1] == "run":
        sys.exit(run(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], float(sys.argv[6])))
    if len(sys.argv) >= 3 and sys.argv[1] == "table":
        table(sys.argv[2:])
        sys.exit(0)
    sys.exit(__doc__)
