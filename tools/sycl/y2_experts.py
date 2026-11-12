#!/usr/bin/env python3
"""Per-layer routed-expert member counts from an engine --dump-experts file (raw int32; the prompt batch is layers 0..38 with n
rows of 8 ids each, layer 39 one row, then the generated token's 40 rows). Usage: y2_experts.py file n [layer to print counts of]"""
import array, sys, statistics
a = array.array('i'); a.frombytes(open(sys.argv[1], "rb").read())
n = int(sys.argv[2])
L = 39
print("file %s: %d ids = %d x %d x 8 + 8 (layer 39 last-token row) + decode rows" % (sys.argv[1], len(a), L, n))
per = []
for l in range(L):
    c = [0] * 256
    for v in a[l * n * 8:(l + 1) * n * 8]:
        c[v] += 1
    per.append(c)
    print("layer %2d: min %3d median %5.1f max %3d zero-experts %3d  experts>64: %3d  tiles(64): %d" % (l, min(c), statistics.median(c), max(c), c.count(0), sum(1 for x in c if x > 64), sum((x + 63) // 64 for x in c)))
if len(sys.argv) > 3:
    print(" ".join(map(str, per[int(sys.argv[3])])))
