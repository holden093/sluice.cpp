#!/usr/bin/env python3
"""Summarizes a SYCL_CHECK_TIME log of test_sycl_kernels: per case and size the back-to-back time of every batch kernel
configuration. Usage: y2_table.py log [case substring]"""
import re, sys, collections
rows = collections.OrderedDict()
for line in open(sys.argv[1], errors="replace"):
    m = re.match(r"\s+TIME mm(-experts)? (\S+) (.*) \[(.*)\] (n=\d+|\d+ tiles): ([\d.]+) us single, ([\d.]+) us back-to-back, ([\d.]+) TOPS", line)
    if not m:
        continue
    exp, typ, case, var, size, single, back, tops = m.groups()
    if len(sys.argv) > 2 and sys.argv[2] not in case:
        continue
    rows.setdefault((typ, case, size), []).append((var, float(single), float(back), float(tops)))
for key, vs in rows.items():
    print("%s | %s | %s" % key)
    for v in sorted(vs, key=lambda x: x[2]):
        print("    %-28s single %9.1f  b2b %9.1f us  %6.2f TOPS" % (v[0], v[1], v[2], v[3]))
