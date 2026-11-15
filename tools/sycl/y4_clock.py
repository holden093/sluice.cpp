#!/usr/bin/env python3
"""GPU clock state of end-to-end runs (Y4).
  run OUT CMD...   runs CMD (e.g. python3 -I tools/bench.py prefill 4) while sampling the xe sysfs files every 20 ms (act_freq, throttle/reasons,
                   ADP1/online; read only) into OUT/freq.txt (epoch seconds). tools/bench.py writes t_start/t_end per run into its jsonl.
  analyze OUT JSONL  per record the median act_freq in the timed prompt's window (first_token - prompt_s .. first_token after the process start; the whole process when those are missing) and the throttle reasons seen; state full (median >= 1900 MHz, no pl1),
                   throttled (median < 1700 and pl1), else mixed. Prints per (label, state) the n and the median, min and max of the metrics."""
import json, os, statistics, subprocess, sys, threading, time

FREQ = "/sys/class/drm/card1/device/tile0/gt0/freq0/"

def rd(p):
    try:
        return open(p).read().strip()
    except OSError:
        return "?"

def run(out, cmd):
    os.makedirs(out, exist_ok=True)
    stop = threading.Event()
    def sampler():
        with open(os.path.join(out, "freq.txt"), "a") as f:
            f.write("# %s ; columns: epoch act_freq throttle/reasons ADP1/online\n" % FREQ)
            while not stop.is_set():
                f.write("%.3f %s %s %s\n" % (time.time(), rd(FREQ + "act_freq"), rd(FREQ + "throttle/reasons"), rd("/sys/class/power_supply/ADP1/online")))
                time.sleep(0.02)
    th = threading.Thread(target=sampler)
    th.start()
    try:
        rc = subprocess.run(cmd).returncode
    finally:
        stop.set()
        th.join()
    sys.exit(rc)

def analyze(out, jsonl, keys):
    samples = []
    for line in open(os.path.join(out, "freq.txt")):
        if line.startswith("#"):
            continue
        t, f, r, a = line.split()
        samples.append((float(t), int(f) if f.isdigit() else 0, r, a))
    rows = [json.loads(l) for l in open(jsonl)]
    groups = {}
    for r in rows:
        if "t_start" not in r:
            continue
        lo, hi = r["t_start"], r["t_end"]
        if "first_token" in r and "prompt_s" in r:  # the timed prompt's window: it ends at the first token and lasts prompt_s (the engine's own numbers)
            hi, lo = r["t_start"] + r["first_token"], r["t_start"] + r["first_token"] - r["prompt_s"]
        r["_window"] = "prompt" if hi != r["t_end"] else "process"
        w = [s for s in samples if lo <= s[0] <= hi]
        busy = [s[1] for s in w if s[1] > 300] or [0]
        med = statistics.median(busy)
        reasons = sorted({s[2] for s in w if s[2] not in ("0", "?")})
        pl1 = any("pl1" in x for x in reasons)
        state = "full" if med >= 1900 and not pl1 else "throttled" if med < 1700 and pl1 else "mixed"
        r["_state"], r["_med"], r["_ac"] = state, med, sorted({s[3] for s in w})
        groups.setdefault((r["label"], state), []).append(r)
    for (label, state), rs in sorted(groups.items()):
        cells = []
        for k in keys:
            v = [r[k] for r in rs if k in r]
            cells.append("%s %.2f (%.2f-%.2f)" % (k, statistics.median(v), min(v), max(v)) if v else "%s n/a" % k)
        print("%-44s %-9s n=%d  act_freq %d MHz  AC %s  %s" % (label, state, len(rs), statistics.median(r["_med"] for r in rs), ",".join(rs[0]["_ac"]), "  ".join(cells)))

if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3:])
    else:
        analyze(sys.argv[2], sys.argv[3], sys.argv[4:] or ["prompt_tps", "gen_tps"])
