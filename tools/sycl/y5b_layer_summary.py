#!/usr/bin/env python3
"""Medians of the y5b_layer.sh logs per variant and matrix (ms), for runs at clock median 1950 MHz and for the others, with the load range."""
import re, statistics, sys, collections
rows = collections.defaultdict(list)
for fn in sys.argv[1:]:
    for l in open(fn):
        m = re.match(r"round=\d+ variant=(\d+) adp=(\d) load1m=([\d.]+) clk_med (\d+) .*\| gate ([\d.]+)us [\d.]+TOPS;up ([\d.]+)us [\d.]+TOPS;down ([\d.]+)us", l)
        if m:
            v, adp, load, clk = int(m[1]), m[2], float(m[3]), int(m[4])
            rows[(v, "1950" if clk >= 1950 else "<1950")].append((float(m[5]) / 1000, float(m[6]) / 1000, float(m[7]) / 1000, load))
for (v, st), r in sorted(rows.items()):
    print("variant %2d clock %s: n=%d gate %.2f up %.2f down %.2f ms (median); load %.1f-%.1f" % (v, st, len(r), *[statistics.median(x[i] for x in r) for i in range(3)], min(x[3] for x in r), max(x[3] for x in r)))
