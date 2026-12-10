#!/usr/bin/env python3
# Q4.9e round 2: the q4_gpu_* tests judge the output of a GPU run, so the run must have been the GPU's. Reads the --stats table of a sluice run (stderr log) and requires what only the GPU decode of
# qwen4exp produces: the `gpu` stage has time in the prompt and in the generation (q4_decode adds to it), and the CPU forward's own stages (routing, experts, shared, deltanet, attention) have none.
# A model that was loaded for the GPU but decoded on the CPU has the opposite table. Usage: check_gpu_forward.py LOG [--no-generation]; exit 0 when the run was the GPU's, 1 otherwise (a message says why).
import re
import sys

log, want_gen = sys.argv[1], "--no-generation" not in sys.argv[2:]
stages = {}
for line in open(log, errors="replace"):
    m = re.match(r"\s+(embed|routing|experts|shared|deltanet|attention|lm_head|io|gpu)\s+(-?[\d.]+)\s+\S+\s+(-?[\d.]+)\s+\S+\s+\S+\s*$", line)
    if m:
        stages[m[1]] = (float(m[2]), float(m[3]))
if "gpu" not in stages:
    print("check_gpu_forward: no --stats stage table in %s: the run cannot be shown to be the GPU's" % log)
    sys.exit(1)
gp, gg = stages["gpu"]
cpu = {k: v for k, v in stages.items() if k in ("routing", "experts", "shared", "deltanet", "attention")}
cpu_time = sum(p + g for p, g in cpu.values())
if gp <= 0 or (want_gen and gg <= 0) or cpu_time > 0:
    print("check_gpu_forward: not the GPU forward: gpu stage %.3f s prompt, %.3f s generation; the CPU forward's stages total %.3f s (%s)" % (gp, gg, cpu_time, log))
    sys.exit(1)
print("check_gpu_forward: the GPU forward ran (gpu stage %.3f s prompt, %.3f s generation; the CPU forward's stages 0)" % (gp, gg))
