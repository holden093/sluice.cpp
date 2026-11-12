#!/usr/bin/env python3
"""Layer-sum timing by GPU clock state (Y2 round 3).
  run     OUT TAG SEQ...   runs the sequence of jobs once, in order, with one 20 ms sampler of the xe sysfs frequency files
                           (act_freq, cur_freq, throttle/reasons, ADP1/online; read only) for the whole session, stamped with
                           time.monotonic(); every stderr line of a job is stamped the same way. A job is "sycl" (sk_mm_experts' own
                           pick), "sycl:K" (configuration K of every type forced, SYCL_LAYER_VARIANT) or "vk" (the disposable
                           test_gpu copy). Writes OUT/freq-TAG.txt and OUT/<job>-TAG-<i>.err.
  analyze OUT TAG...       classifies each layer of each run by the act_freq samples inside it and prints sums per state.
A layer is "full" when the median of its busy samples (act_freq >= 1000: idle reads 0) is the maximum clock (1950 MHz; brief dips at layer boundaries do not matter), "throttled" when the median is below
1700 MHz and throttle/reasons showed pl1, else "mixed". The interval of layer N is (stamp of layer N - 1, stamp of layer N]."""
import glob, os, re, statistics, subprocess, sys, threading, time

repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
model = os.path.join(repo, "models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
FREQ = "/sys/class/drm/card1/device/tile0/gt0/freq0/"
FULL = 1950

def rd(p):
    try:
        return open(p).read().strip()
    except OSError:
        return "?"

def run_session(out, tag, jobs, dump, vk_bin, sycl_bin):
    os.makedirs(out, exist_ok=True)
    stop = threading.Event()
    def sampler():
        with open(os.path.join(out, "freq-%s.txt" % tag), "w") as f:
            f.write("# path %s ; columns: monotonic act_freq cur_freq throttle/reasons ADP1/online\n" % FREQ)
            while not stop.is_set():
                f.write("%.4f %s %s %s %s\n" % (time.monotonic(), rd(FREQ + "act_freq"), rd(FREQ + "cur_freq"), rd(FREQ + "throttle/reasons"), rd("/sys/class/power_supply/ADP1/online")))
                time.sleep(0.02)
    th = threading.Thread(target=sampler)
    th.start()
    base = dict(os.environ)
    sy = dict(base, LD_LIBRARY_PATH="/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib", SYCL_LAYER_DUMP=dump, SYCL_LAYER_ALL="1", SYCL_CHECK_TIME="1", SYCL_CHECK_NMAX="1", SYCL_CHECK_CASE="zzz")
    vk = dict(base, GPU_LAYER_DUMP=dump, GPU_CHECK_NMAX="2048")
    try:
        for i, job in enumerate(jobs):
            if job.startswith("sycl"):
                env = dict(sy)
                if ":" in job:
                    env["SYCL_LAYER_VARIANT"] = job.split(":")[1]
                cmd = [sycl_bin, model]
            else:
                env, cmd = vk, [vk_bin, model]
            path = os.path.join(out, "%s-%s-%d.err" % (job.replace(":", "_"), tag, i))
            p = subprocess.Popen(cmd, env=env, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True, cwd=repo)
            with open(path, "w") as f:
                f.write("# job %s pid %d start %.4f ac %s\n" % (job, p.pid, time.monotonic(), rd("/sys/class/power_supply/ADP1/online")))
                for line in p.stderr:
                    f.write("%.4f %s" % (time.monotonic(), line))
                rc = p.wait()
                f.write("# exit %d end %.4f ac %s\n" % (rc, time.monotonic(), rd("/sys/class/power_supply/ADP1/online")))
            print(job, i, rc, flush=True)
    finally:
        stop.set()
        th.join()

def load_samples(path):
    s = []
    for line in open(path):
        if line.startswith("#"):
            continue
        p = line.split()
        if len(p) >= 5 and p[1].isdigit():
            s.append((float(p[0]), int(p[1]), int(p[2]) if p[2].isdigit() else 0, p[3], p[4]))
    return s

def analyze_run(err, samples):
    stamps = {}
    start = None
    for line in open(err):
        if line.startswith("# job"):
            start = float(line.split("start")[1].split()[0])
        m = re.match(r"(\d+\.\d+)\s+TIME (?:vk )?layer-sum layer (\d+) .*total ([\d.]+) us", line)
        if m:
            stamps[int(m.group(2))] = (float(m.group(1)), float(m.group(3)))
    layers = []
    prev = None
    for l in sorted(stamps):
        t, us = stamps[l]
        t0 = prev if prev is not None else t - 2.0
        prev = t
        seg = [x for x in samples if t0 < x[0] <= t and x[1] >= 1000]  # samples with the GPU busy (idle reads 0 or a few hundred MHz)
        acts = [x[1] for x in seg]
        reasons = " ".join(x[3] for x in seg)
        if not acts:
            st = "mixed"
        elif statistics.median(acts) >= FULL:
            st = "full"
        elif statistics.median(acts) < 1700 and "pl1" in reasons:
            st = "throttled"
        else:
            st = "mixed"
        layers.append((l, us, st, statistics.median(acts) if acts else 0, min(acts) if acts else 0))
    return layers

def analyze(out, tags):
    for tag in tags:
        samples = load_samples(os.path.join(out, "freq-%s.txt" % tag))
        for err in sorted(glob.glob(os.path.join(out, "*-%s-*.err" % tag)), key=lambda p: int(re.search(r"-(\d+)\.err$", p).group(1))):
            layers = analyze_run(err, samples)
            if len(layers) < 39:
                continue
            tot = sum(x[1] for x in layers)
            by = {}
            for l, us, st, med, mn in layers:
                by.setdefault(st, []).append(us)
            states = " | ".join("%s %d layers %.0f ms%s" % (st, len(v), sum(v) / 1000, " (mean/layer %.0f us -> x39 %.0f ms)" % (statistics.mean(v), statistics.mean(v) * 39 / 1000)) for st, v in sorted(by.items()))
            run_state = "full" if set(by) == {"full"} else "throttled" if set(by) == {"throttled"} else "mixed"
            ac = {x[4] for x in samples if layers and x[0] > 0}
            print("%s %-18s total %8.1f ms  run:%-9s | %s" % (tag, os.path.basename(err).replace(".err", ""), tot / 1000, run_state, states))

def summary(out, tags):
    """Markdown: per job and clock state the layers seen, the mean layer time x 39, and the whole runs that stayed in one state."""
    agg = {}
    pure = {}
    for tag in tags:
        samples = load_samples(os.path.join(out, "freq-%s.txt" % tag))
        for err in glob.glob(os.path.join(out, "*-%s-*.err" % tag)):
            job = os.path.basename(err).split("-%s-" % tag)[0]
            layers = analyze_run(err, samples)
            if len(layers) < 39:
                continue
            for l, us, st, med, mn in layers:
                agg.setdefault((job, st), []).append(us)
            states = {x[2] for x in layers}
            if len(states) == 1:
                pure.setdefault((job, states.pop()), []).append(sum(x[1] for x in layers) / 1000)
    print("| job | state | layers | mean layer us | x 39 ms | whole runs in that state (ms) |")
    print("|---|---|---|---|---|---|")
    for (job, st) in sorted(agg):
        v = agg[(job, st)]
        pr = pure.get((job, st), [])
        print("| %s | %s | %d | %.0f | %.0f | %s |" % (job, st, len(v), statistics.mean(v), statistics.mean(v) * 39 / 1000, ", ".join("%.0f" % x for x in sorted(pr)) or "none"))

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        out, tag, jobs = sys.argv[2], sys.argv[3], sys.argv[4:]
        dump = os.path.join(repo, "docs/roadmap/sycl-evidence/Y2/round-2/experts-1314.i32")
        run_session(out, tag, jobs, dump, os.path.join(repo, "build/y2/vk-tree/build/test_gpu"), os.path.join(repo, "build-sycl/test_sycl_kernels"))
    elif cmd == "summary":
        summary(sys.argv[2], sys.argv[3:])
    else:
        analyze(sys.argv[2], sys.argv[3:])
