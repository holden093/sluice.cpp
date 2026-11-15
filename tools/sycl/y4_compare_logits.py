#!/usr/bin/env python3
"""Compares two engine --dump-logits files step by step (Y4): max |diff|, cosine, argmax, and the first step where the greedy token differs.
Usage: y4_compare_logits.py A.logits B.logits   (raw little-endian float32, 248320 values per step)"""
import array, math, sys
N = 248320
def load(p):
    a = array.array("f")
    a.frombytes(open(p, "rb").read())
    return a
a, b = load(sys.argv[1]), load(sys.argv[2])
steps = min(len(a), len(b)) // N
print("steps", len(a) // N, len(b) // N)
first = None
worst_cos, worst_abs = 1.0, 0.0
for s in range(steps):
    x, y = a[s * N:(s + 1) * N], b[s * N:(s + 1) * N]
    dot = sum(p * q for p, q in zip(x, y)); nx = math.sqrt(sum(p * p for p in x)); ny = math.sqrt(sum(q * q for q in y))
    cos = dot / (nx * ny)
    d = max(abs(p - q) for p, q in zip(x, y))
    ia = max(range(N), key=x.__getitem__); ib = max(range(N), key=y.__getitem__)
    worst_cos, worst_abs = min(worst_cos, cos), max(worst_abs, d)
    if ia != ib and first is None:
        first = (s, ia, ib, sorted(x, reverse=True)[0] - sorted(x, reverse=True)[1])
    if s < 3 or ia != ib:
        print("step %d cos %.6f max|diff| %.4f argmax %d %d%s" % (s, cos, d, ia, ib, "  DIFFERENT" if ia != ib else ""))
print("min cos %.6f max|diff| %.4f; first differing greedy token: %s" % (worst_cos, worst_abs, "none in %d steps" % steps if first is None else "step %d (%d vs %d, A's top-2 gap %.4f)" % first))
