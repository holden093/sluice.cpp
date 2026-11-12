#!/usr/bin/env python3
"""Y2 speed table: SYCL (test_sycl_kernels SYCL_CHECK_TIME logs) against Vulkan (test_gpu GPU_CHECK_TIME logs), per case and
size, medians over the runs, and the prefill estimate from the scout-8 per-kernel times.
Usage: y2_speed.py <dir with sycl_time_N.err and vulkan_time_N.err>"""
import re, sys, statistics, glob, collections

d = sys.argv[1]
sy = collections.defaultdict(lambda: collections.defaultdict(list))   # (case, n) -> field -> [values over runs]
vk = collections.defaultdict(list)
for f in sorted(glob.glob(d + "/sycl_time_*.err")):
    for line in open(f, errors="replace"):
        m = re.match(r"\s+TIME mm (\S+) (.*) \[default \(sk_mm\)\] n=(\d+): ([\d.]+) us single, ([\d.]+) us back-to-back, ([\d.]+) TOPS", line)
        if m:
            t, c, n, single, back, tops = m.groups()
            sy[(c, int(n))]["single"].append(float(single)); sy[(c, int(n))]["back"].append(float(back)); sy[(c, int(n))]["tops"].append(float(tops))
            sy[(c, int(n))]["type"] = t
for f in sorted(glob.glob(d + "/vulkan_time_*.err")):
    last = None
    for line in open(f, errors="replace"):
        m = re.match(r"\s+([\d.]+) us, [\d.]+ GB/s of weights", line)
        if m:
            last = float(m.group(1)); continue
        m = re.match(r"(.*?)\s+n=(\d+)\s+max diff", line)
        if m and last is not None:
            vk[(m.group(1).strip(), int(m.group(2)))].append(last); last = None
rows = []
print("| case | n | Vulkan us | SYCL us (back-to-back) | SYCL us (single) | ratio (Vulkan / SYCL) | SYCL TOPS |")
print("|---|---|---|---|---|---|---|")
res = {}
for (c, n) in sorted(sy, key=lambda k: (k[1], list(sy).index(k))):
    if n not in (512, 2048) or "layer 39" in c and False:
        continue
    v = vk.get((c, n))
    if not v:
        continue
    vm = statistics.median(v); bm = statistics.median(sy[(c, n)]["back"]); sm = statistics.median(sy[(c, n)]["single"]); tm = statistics.median(sy[(c, n)]["tops"])
    res[(c, n)] = (vm, bm, sm, tm, sy[(c, n)]["type"])
    print("| %s | %d | %.0f (%.0f-%.0f) | %.0f (%.0f-%.0f) | %.0f | %.2f | %.2f |" % (c, n, vm, min(v), max(v), bm, min(sy[(c, n)]["back"]), max(sy[(c, n)]["back"]), sm, vm / bm, tm))
# per type at n = 2048: sum over cases
print()
print("Per weight type at n = 2048 (sum of the cases' medians):")
bytype = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
for (c, n), (vm, bm, sm, tm, t) in res.items():
    if n != 2048:
        continue
    bytype[t][0] += vm; bytype[t][1] += bm
for t, (a, b, _) in bytype.items():
    print("  %s: Vulkan %.0f us, SYCL %.0f us, ratio %.2f" % (t, a, b, a / b))
