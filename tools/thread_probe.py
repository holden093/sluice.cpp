#!/usr/bin/env python3
"""Thread placement probe (E5.8): runs one sluice command and samples, every 0.5 s, what the machine does while it runs. Read-only (/proc and /sys reads, no writes, no root).

Usage:
  thread_probe.py run OUTDIR LABEL -- COMMAND...      e.g. -- taskset -c 0-3 build/sluice -m MODEL ... -t 4 --stats
  thread_probe.py table OUTDIR/LABEL.json...          markdown rows

Writes OUTDIR/LABEL.err (the stderr of the command) and OUTDIR/LABEL.json: the numbers of --stats (tools/breakdown.py parse), and the averages of the samples:
the effective PL1 (the lower of the constraint_0 values of the two RAPL zones), the GPU clock (act_freq of card1), the package temperature (coretemp), the busy share of
each CPU from /proc/stat (cpu0-3 are the P-cores, cpu4-7 the E-cores), the load average and the power source. The package energy counter (energy_uj) is readable by root only,
so the probe cannot give watts: it records the limit that applied and the clock and temperature instead (the file says "energy_uj": null)."""
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import breakdown  # noqa: E402


def rd(path, default=None):
    try:
        return open(path).read().strip()
    except OSError:
        return default


def cpu_times():
    out = {}
    for line in open("/proc/stat"):
        if line.startswith("cpu") and line[3].isdigit():
            f = line.split()
            v = list(map(int, f[1:9]))
            out[int(f[0][3:])] = (sum(v), v[3] + v[4])  # total, idle+iowait
    return out


def temp_package():
    for h in os.listdir("/sys/class/hwmon"):
        if rd("/sys/class/hwmon/%s/name" % h) == "coretemp":
            v = rd("/sys/class/hwmon/%s/temp1_input" % h)
            return int(v) / 1000.0 if v else None
    return None


def pl1():
    vals = []
    for z in ("intel-rapl:0", "intel-rapl-mmio:0"):
        v = rd("/sys/class/powercap/%s/constraint_0_power_limit_uw" % z)
        if v:
            vals.append(int(v) / 1e6)
    return min(vals) if vals else None


def run(outdir, label, cmd):
    os.makedirs(outdir, exist_ok=True)
    samples = []
    stop = threading.Event()
    c0 = cpu_times()

    def sampler():
        while not stop.is_set():
            samples.append({"t": time.time(), "pl1_w": pl1(), "gpu_mhz": rd("/sys/class/drm/card1/device/tile0/gt0/freq0/act_freq"), "temp_c": temp_package(), "cpu": cpu_times()})
            time.sleep(0.5)
    th = threading.Thread(target=sampler)
    load0 = float(open("/proc/loadavg").read().split()[0])
    ac = rd("/sys/class/power_supply/ADP1/online")
    th.start()
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    wall = time.time() - t0
    stop.set()
    th.join()
    text = p.stderr.decode(errors="replace")
    open(os.path.join(outdir, label + ".err"), "w").write(text)
    res = breakdown.parse(text)
    ncpu = max(c0)
    busy = {}
    for c in range(ncpu + 1):
        a, b = samples[0]["cpu"][c], samples[-1]["cpu"][c]
        busy[c] = round(100.0 * (1 - (b[1] - a[1]) / max(1, b[0] - a[0])), 1)
    gm = [int(s["gpu_mhz"]) for s in samples if s["gpu_mhz"]]
    res.update({"label": label, "cmd": cmd, "rc": p.returncode, "wall_s": wall, "load_start": load0, "ac_online": ac, "samples": len(samples),
                "pl1_w_min": min((s["pl1_w"] for s in samples if s["pl1_w"]), default=None), "pl1_w_max": max((s["pl1_w"] for s in samples if s["pl1_w"]), default=None),
                "gpu_mhz_avg": round(sum(gm) / len(gm)) if gm else None, "gpu_mhz_max": max(gm) if gm else None,
                "temp_c_max": max((s["temp_c"] for s in samples if s["temp_c"]), default=None), "cpu_busy_percent": busy, "energy_uj": None})
    json.dump(res, open(os.path.join(outdir, label + ".json"), "w"), indent=1)
    print(json.dumps({k: res.get(k) for k in ("label", "rc", "prompt_tps", "gen_tps", "pl1_w_min", "gpu_mhz_avg", "temp_c_max")}))
    return p.returncode


def table(paths):
    print("| Run | Prefill tok/s | Generation tok/s | PL1 W | GPU MHz avg / max | Package C max | P-cores busy % (cpu0-3) | E-cores busy % (cpu4-7) | Load at start |")
    print("|---|---|---|---|---|---|---|---|---|")
    for p in paths:
        r = json.load(open(p))
        b = r["cpu_busy_percent"]
        pb = sum(b[k] for k in ("0", "1", "2", "3")) / 4
        eb = sum(b[k] for k in ("4", "5", "6", "7")) / 4
        print("| %s | %s | %s | %s-%s | %s / %s | %s | %.0f | %.0f | %.1f |" % (r["label"], r.get("prompt_tps", "-"), r.get("gen_tps", "-"), r["pl1_w_min"], r["pl1_w_max"], r["gpu_mhz_avg"], r["gpu_mhz_max"], r["temp_c_max"], pb, eb, r["load_start"]))


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 4 and a[0] == "run" and "--" in a:
        i = a.index("--")
        sys.exit(run(a[1], a[2], a[i + 1:]))
    if len(a) >= 2 and a[0] == "table":
        table(a[1:])
        sys.exit(0)
    sys.exit(__doc__)
