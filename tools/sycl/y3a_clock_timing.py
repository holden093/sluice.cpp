#!/usr/bin/env python3
"""Y3a timing by GPU clock state. Runs the Y3a timing cases of test_sycl_kernels (SYCL_CHECK_TIME=1 SYCL_CHECK_Y3A_ONLY=1) and, for the Vulkan
side, build/engine with ENGINE_GPU_PROFILE=1, each under one 20 ms sampler of the xe sysfs files (act_freq, throttle/reasons, ADP1/online; read only).
  run OUT TAG JOB...   JOB is "sycl" (the test), "vk-prompt" / "vk-prompt5" (1314-token prompt, 2 prompt decodes + 1 / 5 tokens: the difference is the prompt) or "vk-decode" (1-token prompt, 60 tokens).
                       Writes OUT/freq-TAG.txt and OUT/<job>-TAG-<i>.err (every stderr line stamped with time.monotonic()).
  sycl OUT TAG...      every TIME line of the sycl runs, classified by the busy act_freq samples between the previous stamped line and its own:
                       full (median >= 1900 MHz), throttled (median < 1700 and pl1 seen), else mixed. Prints a table, one row per measurement:
                       us per state (median over runs).
  vk OUT TAG...        the Vulkan profile (ms per decode by pipeline) of each vk run and its clock state (median act_freq of busy samples).
Usage: y3a_clock_timing.py run|sycl|vk ..."""
import glob, os, re, statistics, subprocess, sys, threading, time

repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
model = os.path.join(repo, "models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
FREQ = "/sys/class/drm/card1/device/tile0/gt0/freq0/"

def rd(p):
    try:
        return open(p).read().strip()
    except OSError:
        return "?"

def run_session(out, tag, jobs, sycl_bin, vk_bin):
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
    ld = "/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib"
    try:
        for i, job in enumerate(jobs):
            env = dict(os.environ)
            if job == "sycl":
                env.update(LD_LIBRARY_PATH=ld, SYCL_CHECK_TIME="1", SYCL_CHECK_Y3A_ONLY="1")
                cmd = [sycl_bin, model]
            elif job == "vk-prompt":
                env.update(ENGINE_GPU_PROFILE="1")
                cmd = [vk_bin, "-m", model, "--stats", "--tokens", "build/bench/long.ids", "--warm-tokens", "1314", "-b", "2048", "--cache-mib", "8192", "--temp", "0", "-c", "131072", "-n", "1"]
            elif job == "vk-prompt5":
                env.update(ENGINE_GPU_PROFILE="1")
                cmd = [vk_bin, "-m", model, "--stats", "--tokens", "build/bench/long.ids", "--warm-tokens", "1314", "-b", "2048", "--cache-mib", "8192", "--temp", "0", "-c", "131072", "-n", "5"]
            elif job == "vk-decode":
                env.update(ENGINE_GPU_PROFILE="1")
                cmd = [vk_bin, "-m", model, "--stats", "--tokens", "build/scout-9/one.ids", "--cache-mib", "8192", "--temp", "0", "-c", "131072", "-n", "60", "--ignore-eos"]
            else:
                raise SystemExit("job " + job)
            path = os.path.join(out, "%s-%s-%d.err" % (job, tag, i))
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
            s.append((float(p[0]), int(p[1]), p[3], p[4]))
    return s

def state_of(seg):
    acts = [x[1] for x in seg]
    if not acts:
        return "mixed"
    reasons = " ".join(x[2] for x in seg)
    med = statistics.median(acts)
    if med >= 1900:
        return "full"
    if med < 1700 and "pl1" in reasons:
        return "throttled"
    return "mixed"

def sycl_table(out, tags):
    rows = {}
    order = []
    for tag in tags:
        samples = load_samples(os.path.join(out, "freq-%s.txt" % tag))
        for err in sorted(glob.glob(os.path.join(out, "sycl-%s-*.err" % tag))):
            prev = None
            ac_bad = 0
            for line in open(err):
                if line.startswith("# job"):
                    prev = float(line.split("start")[1].split()[0])
                    if line.rstrip().endswith("ac 0"):
                        ac_bad += 1
                m = re.match(r"(\d+\.\d+)\s+  TIME y3a (\S+) (.*) (default|fused|unfused[^:]*|[^:]*): ([\d.]+) us", line)
                if line.startswith("#"):
                    continue
                m = re.match(r"(\d+\.\d+)\s+  TIME y3a (\S+) (.*?): ([\d.]+) us", line)
                if m:
                    t = float(m.group(1))
                    key = (m.group(2), m.group(3))
                    seg = [x for x in samples if prev < x[0] <= t and x[1] >= 1000]
                    if any(x[3] == "0" for x in samples if prev < x[0] <= t):
                        ac_bad += 1
                        prev = t
                        continue
                    rows.setdefault(key, {}).setdefault(state_of(seg), []).append(float(m.group(4)))
                    if key not in order:
                        order.append(key)
                    prev = t
                elif re.match(r"\d+\.\d+\s", line):
                    prev = float(line.split()[0])
            if ac_bad:
                print("# %s: %d measurements discarded (AC online = 0 seen)" % (err, ac_bad), file=sys.stderr)
    print("| kernel | measurement | full us | n | throttled us | n | mixed us | n |")
    print("|---|---|---|---|---|---|---|---|")
    for key in order:
        d = rows[key]
        cells = []
        for st in ("full", "throttled", "mixed"):
            v = d.get(st, [])
            cells += ["%.1f" % statistics.median(v) if v else "-", str(len(v))]
        print("| %s | %s | %s |" % (key[0], key[1], " | ".join(cells)))

def vk_profile(out, tags):
    for tag in tags:
        samples = load_samples(os.path.join(out, "freq-%s.txt" % tag))
        for err in sorted(glob.glob(os.path.join(out, "vk-*-%s-*.err" % tag))):
            txt = open(err).read()
            m = re.search(r"gpu profile over (\d+) decodes", txt)
            if not m:
                print(os.path.basename(err), "no profile")
                continue
            n = int(m.group(1))
            start = float(re.search(r"start ([\d.]+)", txt).group(1))
            end = float(re.search(r"# exit \d+ end ([\d.]+)", txt).group(1))
            seg = [x for x in samples if start < x[0] <= end and x[1] >= 1000]
            d = {}
            for l in txt[m.end():].splitlines():
                r = re.match(r"(?:[\d.]+ )?\s*(\w+)\s+([\d.]+) ms\s+[\d.]+%\s+([\d.]+) runs", l)
                if r:
                    d[r.group(1)] = (float(r.group(2)) * n, float(r.group(3)) * n)
            acs = [x[1] for x in seg]
            print("%s decodes %d state %s median act_freq %s AC0 samples %d" % (os.path.basename(err), n, state_of(seg), statistics.median(acs) if acs else None, sum(1 for x in samples if start < x[0] <= end and x[3] == "0")))
            for k, (ms, runs) in sorted(d.items(), key=lambda kv: -kv[1][0]):
                print("   %-14s %9.1f ms total over %d decodes  %6.0f runs" % (k, ms, n, runs))

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run_session(sys.argv[2], sys.argv[3], sys.argv[4:], os.path.join(repo, "build-sycl/test_sycl_kernels"), os.path.join(repo, "build/engine"))
    elif cmd == "sycl":
        sycl_table(sys.argv[2], sys.argv[3:])
    elif cmd == "vk":
        vk_profile(sys.argv[2], sys.argv[3:])
