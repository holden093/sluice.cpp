#!/usr/bin/env python3 -I
"""(copied from the Y5a round-2 review scratch; adds the -gov configs) A/B: alternates engines per rep and config, samples the GPU clock and throttle reasons every 50 ms during the run.
Usage: ab.py OUTDIR REPS CONFIG[,CONFIG...] LABEL=ENGINE ... ; CONFIG in long-warm long-cold real8k-warm real8k-cold. Run from the repo root.
Extra env per label: LABEL=ENGINE:VAR=VAL:VAR=VAL."""
import glob, os, re, statistics, subprocess, sys, threading, time

def ana(logfile, newlab, baselab):
    """Paired analysis of a log written by this script: per cell the paired new/base ratio of the prompt (or generation) tok/s, the bootstrap 95% CI of
    its median and the exact sign-flip permutation p of the paired differences (the method of the Y5a round-4 review's ana.py). A cell is slower when
    the CI lies wholly below 1 and p < 0.05. GiB read, hit rate, load and clock per cell are printed beside it."""
    import itertools, random
    rows = []
    for l in open(logfile):
        m = re.match(r"(\S+) (\S+) r(\d+) ([\d.?]+) tok/s \S+ s load ([\d.]+)/([\d.]+) gpu_freq median ([\d.]+) .*?prompt_hit ([\d.?]+)% prompt_read ([\d.?]+)GiB gen ([\d.?]+) tok/s hit ([\d.?]+)%", l)
        if m: rows.append(m.groups())
    for c in sorted(set(r[0] for r in rows)):
        idx = 9 if (c.endswith("gen") or c.startswith("fill")) else 3
        d = {}
        for r in rows:
            if r[0] == c and r[idx] != "?": d.setdefault(int(r[2]), {})[r[1]] = (float(r[idx]), float(r[4]), float(r[6]), r[8], r[10], r[7])
        pairs = [(v[newlab], v[baselab]) for k, v in sorted(d.items()) if newlab in v and baselab in v]
        if not pairs: continue
        nv = [p[0][0] for p in pairs]; bv = [p[1][0] for p in pairs]; rat = [a / b for a, b in zip(nv, bv)]
        diffs = [a - b for a, b in zip(nv, bv)]; obs = statistics.mean(diffs)
        cnt = sum(1 for sg in itertools.product((1, -1), repeat=len(diffs)) if abs(statistics.mean([x * y for x, y in zip(diffs, sg)])) >= abs(obs) - 1e-12)
        pv = cnt / 2 ** len(diffs)
        random.seed(1); bs = sorted(statistics.median(random.choices(rat, k=len(rat))) for _ in range(5000))
        lo, hi = bs[125], bs[4875]
        verdict = "SLOWER" if hi < 1 and pv < 0.05 else ("faster" if lo > 1 and pv < 0.05 else "not distinguishable")
        print(f"{c}: n={len(pairs)} {newlab} median {statistics.median(nv):.1f} ({min(nv):.1f}-{max(nv):.1f}) {baselab} median {statistics.median(bv):.1f} ({min(bv):.1f}-{max(bv):.1f}); ratio {statistics.median(rat):.3f} [CI {lo:.3f}-{hi:.3f}] {newlab}>{baselab} in {sum(x > 1 for x in rat)}/{len(rat)}, p={pv:.3f} -> {verdict}")
        print(f"   load {min(min(p[0][1], p[1][1]) for p in pairs):.0f}-{max(max(p[0][1], p[1][1]) for p in pairs):.0f}; GPU MHz {newlab} {sorted(set(p[0][2] for p in pairs))} {baselab} {sorted(set(p[1][2] for p in pairs))}; prompt GiB read {newlab} {sorted(set(p[0][3] for p in pairs))} {baselab} {sorted(set(p[1][3] for p in pairs))}; prompt hit {newlab} {sorted(set(p[0][5] for p in pairs))} {baselab} {sorted(set(p[1][5] for p in pairs))}; gen hit {newlab} {sorted(set(p[0][4] for p in pairs))} {baselab} {sorted(set(p[1][4] for p in pairs))}")

if len(sys.argv) > 1 and sys.argv[1] == "ana":  # y5a_ab.py ana LOG NEWLABEL BASELABEL
    ana(sys.argv[2], sys.argv[3], sys.argv[4]); sys.exit(0)
out, reps, cfgs = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
specs = []
for a in sys.argv[4:]:
    lab, rest = a.split("=", 1)
    parts = rest.split(":")
    specs.append((lab, parts[0], dict(p.split("=", 1) for p in parts[1:])))
os.makedirs(out, exist_ok=True)
fd = sorted(glob.glob("/sys/class/drm/card*/device/tile0/gt0/freq0"))[0]
M = "models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"
C = {"long-warm": ("build/long.ids", ["--warm-tokens", "1314"]), "long-cold": ("build/long.ids", []),
     "real8k-warm": ("build/igpu/real8k.ids", ["--warm-tokens", "8192"]), "real8k-cold": ("build/igpu/real8k.ids", [])}
for ctx in (8192, 32768, 131072):  # generation filled to a context (the code prompt, as bench.py gpu gen)
    C[f"fill{ctx // 1024}k"] = ("build/bench/code.ids", ["-c", str(ctx + 512), "-b", "512", "--warm-tokens", "200", "--bench-fill-context", str(ctx)])
for n_ in (8, 32, 63):  # short prompts, warm (AB_N=1)
    C[f"p{n_}"] = (f"docs/roadmap/sycl-evidence/Y4/round-3/speed/p{n_}.ids", ["--warm-tokens", str(n_)])
C["long-gen"] = ("build/long.ids", [])  # generation after the 1,314-token prompt (AB_N=128)
C["real8k-gen"] = ("build/igpu/real8k.ids", [])
for k in list(C):
    if k.endswith("-gen") or k.startswith("fill") or k.startswith("p"): continue
    C[k + "-gov"] = (C[k][0], C[k][1] + ["--mem-target-gib", "16"])
    C[k + "-gov4"] = (C[k][0], C[k][1] + ["--mem-target-gib", "4"])
env0 = {**os.environ, "LD_LIBRARY_PATH": "/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib", "SLUICE_GPU_TIMING": "1"}
def rd(p):
    try: return open(p).read().strip()
    except OSError: return ""
summ = open(f"{out}/summary.txt", "a")
for r in range(reps):
    for cfg in cfgs:
        ids, extra = C[cfg]
        for lab, eng, ev in (specs if r % 2 == 0 else specs[::-1]):  # the build order is swapped on odd reps (review-4)
            f = f"{out}/{cfg}-{lab}-{r}"
            freqs, thr, stop = [], set(), [False]
            def samp():
                while not stop[0]:
                    v = rd(f"{fd}/act_freq")
                    if v.isdigit() and int(v) > 0: freqs.append(int(v))
                    t = rd(f"{fd}/throttle/reasons")
                    if t and t != "none": thr.update(t.split())
                    time.sleep(0.05)
            th = threading.Thread(target=samp); th.start()
            load = open("/proc/loadavg").read().split()[0]
            if float(load) > 3: print(f"# load average {load} > 3 before {f}: loaded block", flush=True)
            with open(f + ".out", "w") as o, open(f + ".err", "w") as e:
                subprocess.run([eng, "-m", M, "--tokens", ids, "-n", os.environ.get("AB_N", "16"), "--temp", "0", "-c", "131072", "-b", "2048", "--cache-mib", os.environ.get("AB_CACHE", "8192"),
                                "--stats", "--ignore-eos"] + extra + os.environ.get("AB_EXTRA", "").split(), stdout=o, stderr=e, env={**env0, "XDG_CONFIG_HOME": "/nonexistent-sluice-config", **ev})  # no user config file in a measurement
            stop[0] = True; th.join()
            load_after = open("/proc/loadavg").read().split()[0]
            err = open(f + ".err").read()
            m = re.search(r"^prompt\s+(\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\)", err, re.M)
            gn = re.search(r"^generation\s+(\d+) tokens in [\d.]+ s \(([\d.]+) tok/s\)", err, re.M)
            gh = re.search(r"^generation\s+hit rate ([\d.]+)%", err, re.M)
            nv = re.search(r"^nvme reads\s+([\d.]+) GiB", err, re.M)
            ph = re.search(r"^prompt\s+hit rate ([\d.]+)%, ([\d.]+) GiB read", err, re.M)
            pf = re.search(r"^prefetch\s+(.*)$", err, re.M)
            hr = re.search(r"^experts\s+(.*)$", err, re.M)
            busy = [x for x in freqs if x > 300]
            line = (f"{cfg} {lab} r{r} {m.group(3) if m else '?'} tok/s {m.group(2) if m else '?'} s load {load}/{load_after} "
                    f"gpu_freq median {statistics.median(busy) if busy else 0} max {max(busy) if busy else 0} n={len(busy)} throttle={','.join(sorted(thr)) or 'none'}"
                    f" prompt_hit {ph.group(1) if ph else '?'}% prompt_read {ph.group(2) if ph else '?'}GiB gen {gn.group(2) if gn else '?'} tok/s hit {gh.group(1) if gh else '?'}% | {hr.group(1) if hr else ''} | {pf.group(1) if pf else ''}")
            print(line, flush=True); summ.write(line + "\n"); summ.flush()
            time.sleep(float(os.environ.get("AB_REST", "5")))
