#!/usr/bin/env python3
"""Median over the TIME y5d lines of several runs of test_sycl_kernels (SYCL_CHECK_TIME=1 SYCL_CHECK_Y5D_ONLY=1). Usage: y5d_timing.py FILE..."""
import collections, re, statistics, sys
d = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sys.argv[1:]:
    for l in open(f):
        m = re.match(r"\s+TIME y5d layer (\d+) (\d) tokens: gate\+up few-member ([\d.]+) us \(([\d.]+) GB/s\) vs mm_expert x2 ([\d.]+) us \(([\d.]+) GB/s\); down few-member ([\d.]+) us \(([\d.]+) GB/s\) vs mm_expert ([\d.]+) us \(([\d.]+) GB/s\)", l)
        if m:
            for j, n in enumerate(("gu_new", "gu_newgb", "gu_old", "gu_oldgb", "dn_new", "dn_newgb", "dn_old", "dn_oldgb")):
                d[(int(m.group(1)), int(m.group(2)))][n].append(float(m.group(3 + j)))
for k in sorted(d):
    v = {n: statistics.median(x) for n, x in d[k].items()}
    print("layer %2d, %d token(s): gate+up %5.0f us %5.1f GB/s (joint_matrix x2: %5.0f us %5.1f)   down %4.0f us %5.1f GB/s (joint_matrix: %4.0f us %5.1f)" %
          (k[0], k[1], v["gu_new"], v["gu_newgb"], v["gu_old"], v["gu_oldgb"], v["dn_new"], v["dn_newgb"], v["dn_old"], v["dn_oldgb"]))
