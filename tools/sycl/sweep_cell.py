#!/usr/bin/env python3
"""One engine run of the power/cache sweep (Y5s), run as the invoking user (never root). Also the run-time estimator.
  sweep_cell.py run OUTDIR LIMIT CACHE CELL [--rep N] [--probe] [--energy-log FILE] [--bin PATH]
  sweep_cell.py probe-off OUTDIR LIMIT [--seconds N]        probes alone, engine off
  sweep_cell.py estimate TIMES.json N_LIMITS N_CACHES REPS  prints the estimated sweep time
LIMIT: label such as 25-30 (only logged; sweep_power.sh sets it). CACHE: 4096 | 8192 | 10240 | gov (--mem-target-gib 16).
CELL: long (warm 1,314 prefill), longcold (cold 1,314), real8k (8K prefill), gen1314 (128 tokens after the 1,314 prompt), gen8k (128 tokens at
real 8K), code (--draft-max 1, code prompt, 200 tokens, -c 8192). Prefill cells generate 1 token; the others use --warm-tokens as y5f_paired.py.
Binary: build/sluice (its RPATH finds the oneAPI libraries). No counts file is used (no --prompt-cache / --expert-counts), so nothing is copied.
Output: OUTDIR/{prefill,gen}.csv and, for --probe runs, {prefill,gen}_probe.csv (one row per run), raw OUTDIR/raw/<tag>.{out,err,samples.csv,probe.json}.
Samplers every 100 ms: GPU act_freq + throttle reasons, x86_pkg_temp (thermal_zone10), coretemp hwmon10 temp1, acpi fan hwmon1, loadavg, MemAvailable,
engine RSS (exact child PID). Energy: root's sampler file (--energy-log), unwrapped cumulatively, interpolated at the run start/end and at the phase boundaries (load, warm, prompt, generation).\n  sweep_cell.py collect SRC DEST   copies root's public files into the results dir (as the user)
Exact PIDs only: the engine and the probe are children of this script; nothing else is signalled."""
import bisect, csv, json, os, shutil, signal, statistics, subprocess, sys, threading, time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = os.path.join(REPO, "models", "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
FREQ = "/sys/class/drm/card1/device/tile0/gt0/freq0"
CELLS = {  # ids, warm tokens, n generated, extra args, draft
    "long": ("build/bench/long.ids", 1442, 1, [], 0),
    "longcold": ("build/bench/long.ids", 0, 1, [], 0),
    "real8k": ("build/igpu/real8k.ids", 8320, 1, [], 0),
    "gen1314": ("build/bench/long.ids", 1442, 128, [], 0),
    "gen8k": ("build/igpu/real8k.ids", 8320, 128, [], 0),
    "code": ("build/bench/code.ids", 232, 200, ["-c", "8192"], 1),
}
CACHE_ARGS = {"gov": ["--mem-target-gib", "16"]}
RAPL_WRAP = 262143328850

def rd(p, d="?"):
    try:
        return open(p).read().strip()
    except OSError:
        return d

def meminfo_avail_mib():
    for l in rd("/proc/meminfo", "").splitlines():
        if l.startswith("MemAvailable:"):
            return int(l.split()[1]) // 1024
    return -1

def rss_mib(pid):
    for l in rd("/proc/%d/status" % pid, "").splitlines():
        if l.startswith("VmRSS:"):
            return int(l.split()[1]) // 1024
    return -1

def read_energy_log(path):
    """Root's sampler file: first line '#wrap <msr_range_uj> <mmio_range_uj>' (max_energy_range_uj), then 'epoch msr_uj mmio_uj' lines.
    Returns cumulative rows [(epoch, msr_uj, mmio_uj)] unwrapped over the whole file: the range is added at every decrease of a counter
    (any number of wraps; one wrap at most between two samples, 0.25 s)."""
    wrap = [RAPL_WRAP, RAPL_WRAP]
    raw = []
    for l in rd(path, "").splitlines():
        w = l.split()
        if len(w) == 3 and w[0] == "#wrap":
            wrap = [int(w[1]), int(w[2])]
        elif len(w) == 3 and not w[0].startswith("#"):
            try:
                raw.append((float(w[0]), int(w[1]), int(w[2])))
            except ValueError:
                pass
    rows, add, prev = [], [0, 0], None
    for t, a, b in raw:
        if prev is not None:
            if a < prev[0]:
                add[0] += wrap[0]
            if b < prev[1]:
                add[1] += wrap[1]
        prev = (a, b)
        rows.append((t, a + add[0], b + add[1]))
    return rows

def cum_at(rows, t):
    i = bisect.bisect_left(rows, (t,))
    if not rows or i >= len(rows) or (i == 0 and rows[0][0] > t):
        return None
    if rows[i][0] == t or i == 0:
        return rows[i][1:]
    (t0, a0, b0), (t1, a1, b1) = rows[i - 1], rows[i]
    f = (t - t0) / (t1 - t0)
    return (a0 + (a1 - a0) * f, b0 + (b1 - b0) * f)

def joules(rows, t0, t1):
    """[msr_J, mmio_J] consumed between epochs t0 and t1, or [None, None] when the window is not inside the log."""
    x, y = cum_at(rows, t0), cum_at(rows, t1)
    if x is None or y is None:
        return [None, None]
    return [(y[0] - x[0]) / 1e6, (y[1] - x[1]) / 1e6]

def collect(src, dest):
    """Copies the regular files root left in SRC (world-readable, root-owned) into the user's results dir DEST. Runs as the user."""
    os.makedirs(dest, exist_ok=True)
    for n in sorted(os.listdir(src)):
        p = os.path.join(src, n)
        if os.path.isfile(p) and not os.path.islink(p):
            try:
                shutil.copyfile(p, os.path.join(dest, "root-" + n))
            except OSError as e:  # root-only file (the 0600 copy of the original limits): say so, copy the rest
                print("skipped %s: not readable by this user (%s)" % (n, e.strerror), file=sys.stderr)
                continue
            print("collected", n)
    return 0

def read_pl():
    """PL1/PL2 (W) of both zones from the world-readable powercap files: {'pl1_msr_w':..}."""
    root = os.environ.get("SWEEP_POWERCAP_ROOT", "/sys/class/powercap")
    d = {}
    for key, z in (("msr", "intel-rapl:0"), ("mmio", "intel-rapl-mmio:0")):
        for n, c in (("pl1", 0), ("pl2", 1)):
            v = rd("%s/%s/constraint_%d_power_limit_uw" % (root, z, c))
            d["%s_%s_w" % (n, key)] = int(v) // 1000000 if v.isdigit() else None
    return d

def engine_args(engine, explicit_bin, ids, warm, n, ctx, cacheargs, draft, extra):
    """The sluice command line of a cell. --no-config keeps the user's ~/.config/sluice/config out of the sweep (sweep_power.sh runs this as `sudo -u USER -H`, which
    keeps HOME); an explicit --bin may be a binary that predates the option, which child_env covers."""
    return [engine] + ([] if explicit_bin else ["--no-config"]) + ["-m", MODEL, "--tokens", os.path.join(REPO, ids), "--warm-tokens", str(warm), "-n", str(n), "--temp", "0"] + ctx + cacheargs + [
        "--stats", "--ignore-eos", "--draft-max", str(draft)] + extra


def child_env(outdir):
    """The environment of sluice: an empty XDG_CONFIG_HOME (sudo's env reset drops a caller's, so it is set here, in a directory the cell's user can write)."""
    d = os.path.join(os.path.abspath(outdir), "xdg-empty")
    os.makedirs(d, exist_ok=True)
    return dict(os.environ, XDG_CONFIG_HOME=d)


def run(a):
    outdir, limit, cache, cell = a[0], a[1], a[2], a[3]
    rep = int(a[a.index("--rep") + 1]) if "--rep" in a else 1
    probe = "--probe" in a
    elog = a[a.index("--energy-log") + 1] if "--energy-log" in a else None
    ids, warm, n, extra, draft = CELLS[cell]
    ctx = [] if "-c" in extra else ["-c", "131072", "-b", "2048"]
    cacheargs = CACHE_ARGS.get(cache) or ["--cache-mib", cache]
    engine = a[a.index("--bin") + 1] if "--bin" in a else os.path.join(REPO, "build", "sluice")
    args = engine_args(engine, "--bin" in a, ids, warm, n, ctx, cacheargs, draft, extra)
    raw = os.path.join(outdir, "raw")
    os.makedirs(raw, exist_ok=True)
    tag = "%s-L%s-C%s-r%d%s" % (cell, limit, cache, rep, "-probe" if probe else "")
    rec = {"limit": limit, "cache": cache, "cell": cell, "rep": rep, "probe": int(probe), "adp1": rd("/sys/class/power_supply/ADP1/online"), **read_pl(),
           "load_start": rd("/proc/loadavg").split()[0], "avail_start_mib": meminfo_avail_mib(), "temp_start_c": int(rd("/sys/class/thermal/thermal_zone10/temp", "0")) / 1000}
    samples, stop = [], threading.Event()
    child = {}
    def sample():
        while not stop.is_set():
            pid = child.get("pid")
            samples.append((time.time(), rd(FREQ + "/act_freq"), rd(FREQ + "/throttle/reasons"), rd("/sys/class/thermal/thermal_zone10/temp", "0"),
                            rd("/sys/class/hwmon/hwmon10/temp1_input", "0"), rd("/sys/class/hwmon/hwmon1/fan1_input", "0"), rd("/proc/loadavg").split()[0],
                            meminfo_avail_mib(), rss_mib(pid) if pid else -1))
            time.sleep(0.1)
    pr = None
    if probe:
        pr = subprocess.Popen([sys.executable, "-I", os.path.join(REPO, "tools", "sycl", "sweep_probe.py"), os.path.join(raw, tag + ".probe.json")])
        time.sleep(3)  # probes settle before the engine starts
    th = threading.Thread(target=sample)
    th.start()
    t0 = time.time()
    with open(os.path.join(raw, tag + ".out"), "wb") as fo, open(os.path.join(raw, tag + ".err"), "wb") as fe:
        p = subprocess.Popen(args, cwd=REPO, stdout=fo, stderr=fe, env=child_env(outdir))
        child["pid"] = p.pid
        signal.signal(signal.SIGTERM, lambda *_: (p.terminate(), None))  # exact child PID only
        rc = p.wait()
    t1 = time.time()
    stop.set()
    th.join()
    if pr is not None:
        pr.send_signal(signal.SIGTERM)
        pr.wait()
        try:
            rec.update({"probe_" + k: v for k, v in json.load(open(os.path.join(raw, tag + ".probe.json"))).items()})
        except (OSError, ValueError) as e:
            rec["probe_error"] = str(e)
    with open(os.path.join(raw, tag + ".samples.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "act_freq", "throttle", "pkg_temp_mc", "coretemp_mc", "fan_rpm", "load1", "avail_mib", "rss_mib"])
        w.writerows(samples)
    end = read_pl()
    rec["pl_end"] = "msr %s/%s mmio %s/%s" % (end["pl1_msr_w"], end["pl2_msr_w"], end["pl1_mmio_w"], end["pl2_mmio_w"])
    rec["pl_changed"] = int(any(end[k] != rec[k] for k in end))
    rec.update(rc=rc, engine_pid=p.pid, wall_s=round(t1 - t0, 2), load_end=rd("/proc/loadavg").split()[0], avail_end_mib=meminfo_avail_mib())
    fr = [int(s[1]) for s in samples if s[1].isdigit()]
    if fr:
        rec.update(clk_median=statistics.median(fr), clk_min=min(fr), clk_max=max(fr))
    thr = {}
    for s in samples:
        thr[s[2]] = thr.get(s[2], 0) + 1
    rec["throttle_reasons"] = ";".join("%s=%d" % kv for kv in sorted(thr.items()))
    tc = [int(s[3]) / 1000 for s in samples if s[3].lstrip("-").isdigit()]
    if tc:
        rec.update(temp_max_c=max(tc), temp_end_c=tc[-1])
    fan = [int(s[5]) for s in samples if s[5].isdigit()]
    if fan:
        rec["fan_max_rpm"] = max(fan)
    rss = [s[8] for s in samples]
    if rss:
        rec["rss_max_mib"] = max(rss)
    for line in open(os.path.join(raw, tag + ".err"), errors="replace").read().splitlines():
        w = line.split()
        if line.startswith("prompt ") and "tok/s" in line and len(w) > 6:
            rec["prompt_toks"], rec["prompt_s"], rec["prompt_tok_s"] = int(w[1]), float(w[4]), float(w[6].strip("("))
        if line.startswith("generation ") and "tok/s" in line and len(w) > 6:
            rec["gen_toks"], rec["gen_s"], rec["gen_tok_s"] = int(w[1]), float(w[4]), float(w[6].strip("("))
        if line.startswith("draft ") and "acceptance" in line:
            rec["drafted"], rec["accepted"] = int(w[1]), int(w[3])
    for line in open(os.path.join(raw, tag + ".err"), errors="replace").read().splitlines():
        w = line.split()
        if line.startswith("load ") and len(w) >= 3 and w[2] == "s":
            rec["load_s"] = float(w[1])
        if line.startswith("first token ") and len(w) >= 3:
            rec["first_token_s"] = float(w[2])
    if elog:
        rows = read_energy_log(elog)
        for _ in range(20):  # the sampler writes every 0.25 s: wait for a sample after the end of the run
            if rows and rows[-1][0] >= t1:
                break
            time.sleep(0.2)
            rows = read_energy_log(elog)
        j = joules(rows, t0, t1)
        rec["energy_msr_j"], rec["energy_mmio_j"] = (round(x, 1) if x is not None else None for x in j)
        if j[0] is not None and t1 > t0:
            rec["avg_w_msr"] = round(j[0] / (t1 - t0), 2)
        # phases (MSR zone) from the engine's own timings, relative to the process start t0: load [0, load_s]; warm decode up to the prompt;
        # prompt [first_token - prompt_s, first_token]; generation [first_token, first_token + gen_s]. Offsets are the engine's clock, +-0.1 s.
        ft, ps, gs = rec.get("first_token_s"), rec.get("prompt_s"), rec.get("gen_s")
        def phase(name, a_, b_, toks):
            jj = joules(rows, t0 + a_, t0 + b_)[0]
            if jj is not None and b_ > a_:
                rec["energy_%s_j" % name] = round(jj, 2)
                rec["%s_w" % name] = round(jj / (b_ - a_), 2)
                if toks:
                    rec["j_tok_%s" % name] = round(jj / toks, 3)
        if rec.get("load_s") is not None and ft is not None and ps is not None:
            phase("load", 0, rec["load_s"], None)
            phase("warm", rec["load_s"], ft - ps, None)
            phase("prompt", ft - ps, ft, rec.get("prompt_toks"))
        if ft is not None and gs is not None and n > 1:
            phase("gen", ft, ft + gs, rec.get("gen_toks"))
    path = os.path.join(outdir, ("prefill" if n == 1 else "gen") + ("_probe" if probe else "") + ".csv")
    new = not os.path.exists(path)
    keys = ["limit", "pl1_msr_w", "pl2_msr_w", "pl1_mmio_w", "pl2_mmio_w", "pl_end", "pl_changed", "cache", "cell", "rep", "probe", "rc", "engine_pid", "wall_s", "prompt_toks", "prompt_s", "prompt_tok_s", "gen_toks", "gen_s", "gen_tok_s",
            "drafted", "accepted", "load_s", "first_token_s", "energy_msr_j", "energy_mmio_j", "avg_w_msr", "energy_load_j", "energy_warm_j",
            "energy_prompt_j", "prompt_w", "j_tok_prompt", "energy_gen_j", "gen_w", "j_tok_gen", "clk_median", "clk_min", "clk_max", "throttle_reasons",
            "temp_start_c", "temp_max_c", "temp_end_c", "fan_max_rpm", "load_start", "load_end", "avail_start_mib", "avail_end_mib", "rss_max_mib", "adp1"] + sorted(
            k for k in rec if k.startswith("probe_"))
    if not new:  # keep the first header; extra probe columns of later rows are written by name below
        keys = next(csv.reader(open(path)))
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(rec)
    print(json.dumps({k: rec.get(k) for k in ("cell", "limit", "cache", "rc", "prompt_tok_s", "gen_tok_s", "avg_w_msr", "clk_median", "temp_max_c", "wall_s")}), flush=True)
    return rc

def probe_off(a):
    outdir, limit = a[0], a[1]
    secs = a[a.index("--seconds") + 1] if "--seconds" in a else "30"
    raw = os.path.join(outdir, "raw")
    os.makedirs(raw, exist_ok=True)
    f = os.path.join(raw, "probe-off-L%s.json" % limit)
    subprocess.run([sys.executable, "-I", os.path.join(REPO, "tools", "sycl", "sweep_probe.py"), f, "--seconds", secs], check=True)
    rec = json.load(open(f))
    rec["limit"] = limit
    path = os.path.join(outdir, "probe_off.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["limit"] + [k for k in rec if k != "limit"])
        if new:
            w.writeheader()
        w.writerow(rec)
    print(json.dumps(rec))
    return 0

def estimate(a):
    """estimate TIMES NL NC REPS [CELLS_CSV BLOCK_REST_S PROBE_OFF_S PROBED]: seconds, a lower bound."""
    times = json.load(open(a[0]))  # {cell: seconds per run (incl. load)}
    nl, nc, reps = int(a[1]), int(a[2]), int(a[3])
    cells = a[4].split(",") if len(a) > 4 else list(CELLS)
    block_rest = float(a[5]) if len(a) > 5 else 150.0
    probe_off = float(a[6]) if len(a) > 6 else 30.0
    probed = (a[7] == "1") if len(a) > 7 else True
    rest = float(os.environ.get("SWEEP_REST_AVG_S", "45"))
    per = sum(times[c] + rest for c in cells) * reps
    if probed:
        per += sum(times[c] + rest + 3 for c in ("gen1314", "long") if c in cells)
    return nl * (nc * per + probe_off + block_rest + 15) + 10

if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "collect":
        sys.exit(collect(a[0], a[1]))
    if cmd == "estimate":
        t = estimate(a)
        print("%.0f s (%.1f h)" % (t, t / 3600))
    else:
        sys.exit({"run": run, "probe-off": probe_off}[cmd](a))
