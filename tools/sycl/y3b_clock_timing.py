#!/usr/bin/env python3
"""Attention timing by GPU clock state (Y3b).
  run OUT TAG JOB...   runs the jobs in order with one 20 ms sampler of the xe sysfs frequency files (act_freq, throttle/reasons, ADP1/online; read only)
                       for the whole session. A job is "sycl:CTX,N" (test_sycl_kernels SYCL_CHECK_ATTN_BENCH=CTX,N,-2: the default selection, pos0 = CTX - N),
                       "sycl1:CTX,N" (the same with the round-1 kernel binary), or "vk:LEN:NTOK" (build/engine, ENGINE_GPU_PROFILE=1, prompt = the first LEN tokens of
                       real8k, NTOK generated tokens; LEN 1314, 2048, 4096, 6144, 8192).
                       Writes OUT/freq-TAG.txt, OUT/<job>-TAG.out/.err and OUT/jobs-TAG.txt (job, start, end, exit).
  analyze OUT TAG      per job the median busy act_freq, the throttle reasons seen, the state (full: median >= 1900 MHz and no pl1; throttled: median < 1700 and pl1;
                       else mixed), the SYCL time per call and the Vulkan attention time (prompt and per token, from two runs with different NTOK)."""
import os, re, statistics, subprocess, sys, threading, time

repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
model = os.path.join(repo, "models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
FREQ = "/sys/class/drm/card1/device/tile0/gt0/freq0/"
LD = "/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib"

def rd(p):
    try:
        return open(p).read().strip()
    except OSError:
        return "?"

def cmd_for(job):
    env = dict(os.environ)
    if job.startswith("sycl:") or job.startswith("sycl1:"):  # sycl1: the round-1 kernel (build/y3b/test_sycl_kernels.round1)
        env.update(LD_LIBRARY_PATH=LD, SYCL_CHECK_Y3B_ONLY="1", SYCL_CHECK_ATTN_BENCH=job.split(":")[1] + ",-2")
        exe = "build-sycl/test_sycl_kernels" if job.startswith("sycl:") else "build/y3b/test_sycl_kernels.round1"
        return [os.path.join(repo, exe), model], env
    _, shape, ntok = job.split(":")  # vk:<prompt length>:<generated tokens>; ids = prefix of real8k, docs/roadmap/sycl-evidence/Y3b/review/timing/p<N>.ids
    env["ENGINE_GPU_PROFILE"] = "1"
    return [os.path.join(repo, "build/engine"), "-m", model, "--tokens", os.path.join(repo, "docs/roadmap/sycl-evidence/Y3b/review/timing/p%s.ids" % shape), "--warm-tokens", shape, "-b", "2048",
            "--cache-mib", "8192", "--temp", "0", "-c", "131072", "-n", ntok], env

def run(out, tag, jobs):
    os.makedirs(out, exist_ok=True)
    stop = threading.Event()
    def sampler():
        with open(os.path.join(out, "freq-%s.txt" % tag), "w") as f:
            f.write("# path %s ; columns: monotonic act_freq throttle/reasons ADP1/online\n" % FREQ)
            while not stop.is_set():
                f.write("%.4f %s %s %s\n" % (time.monotonic(), rd(FREQ + "act_freq"), rd(FREQ + "throttle/reasons"), rd("/sys/class/power_supply/ADP1/online")))
                time.sleep(0.02)
    th = threading.Thread(target=sampler)
    th.start()
    try:
        with open(os.path.join(out, "jobs-%s.txt" % tag), "w") as jf:
            for job in jobs:
                cmd, env = cmd_for(job)
                name = job.replace(":", "_").replace(",", "_")
                t0 = time.monotonic()
                with open(os.path.join(out, "%s-%s.out" % (name, tag)), "w") as fo, open(os.path.join(out, "%s-%s.err" % (name, tag)), "w") as fe:
                    p = subprocess.run(cmd, stdout=fo, stderr=fe, env=env, cwd=repo)
                t1 = time.monotonic()
                jf.write("%s %.4f %.4f %d\n" % (job, t0, t1, p.returncode))
                jf.flush()
                print(job, p.returncode, "%.1f s" % (t1 - t0), "ADP1", rd("/sys/class/power_supply/ADP1/online"), flush=True)
    finally:
        stop.set()
        th.join()

def samples(path):
    s = []
    for line in open(path):
        p = line.split()
        if len(p) >= 4 and p[1].isdigit():
            s.append((float(p[0]), int(p[1]), p[2], p[3]))
    return s

def state(seg):
    busy = [x[1] for x in seg if x[1] >= 1000]
    if not busy:
        return "idle", 0
    med = statistics.median(busy)
    pl1 = any("pl1" in x[2] for x in seg)
    return ("full" if med >= 1900 and not pl1 else "throttled" if med < 1700 and pl1 else "mixed"), med

def vk_attn(path):
    t = open(path).read()
    m = re.search(r"gpu profile over (\d+) decodes", t)
    n = int(m.group(1))
    d = {}
    for l in t[m.end():].splitlines():
        r = re.match(r"\s+(attn_\w+)\s+([\d.]+) ms\s+[\d.]+%\s+([\d.]+) runs", l)
        if r:
            d[r.group(1)] = float(r.group(2)) * n
    return n, sum(d.values())

def analyze(out, tags):
    vk = {}
    for tag in tags.split(","):
      sm = samples(os.path.join(out, "freq-%s.txt" % tag))
      for line in open(os.path.join(out, "jobs-%s.txt" % tag)):
        job, t0, t1, rc = line.split()
        seg = [x for x in sm if float(t0) <= x[0] <= float(t1)]
        st, med = state(seg)
        reasons = sorted({r for x in seg for r in x[2].split()})
        adp = sorted({x[3] for x in seg})
        name = job.replace(":", "_").replace(",", "_")
        res = ""
        if job.startswith("sycl"):
            m = re.search(r"BENCH .* default\s+([\d.]+) us", open(os.path.join(out, "%s-%s.err" % (name, tag))).read())
            res = "%s us per layer-call, x10 layers = %.2f ms" % (m.group(1), float(m.group(1)) * 10 / 1000) if m else "no result"
        else:
            _, shape, ntok = job.split(":")
            nd, tot = vk_attn(os.path.join(out, "%s-%s.err" % (name, tag)))
            vk.setdefault(shape, {})[int(ntok)] = (nd, tot)
            res = "attention %.1f ms over %d decodes" % (tot, nd)
        print("%s %-24s rc %s %-9s median busy act_freq %5s MHz  throttle %s  ADP1 %s  %s" % (tag, job, rc, st, int(med), ",".join(reasons), ",".join(adp), res))
    prev = 0.0
    for shape in sorted(vk, key=int):
        runs = vk[shape]
        if len(runs) == 2:
            pd = 2 * ((int(shape) + 2047) // 2048)  # warm + timed prompt, each ceil(N / 2048) decodes
            (nA, (dA, tA)), (nB, (dB, tB)) = sorted(runs.items())
            tok = (tB - tA) / (dB - dA)
            prompt = (tA - tok * (dA - pd)) / 2
            print("vulkan prompt %5s: attention per prompt %8.1f ms (+%.1f over the previous prefix), per generated token %.3f ms (-n %d and -n %d, %d prompt decodes)" % (shape, prompt, prompt - prev, tok, nA, nB, pd))
            prev = prompt

if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        analyze(sys.argv[2], sys.argv[3])
