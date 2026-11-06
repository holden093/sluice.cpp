#!/usr/bin/env python3
"""Per-layer divergence between two --dump-layers files of one prompt batch.

Usage: layer_diff.py a.layers b.layers n_prompt_tokens [n_layers]
"""
import array
import math
import sys

D = 2048
a = array.array("f")
b = array.array("f")
a.frombytes(open(sys.argv[1], "rb").read())
b.frombytes(open(sys.argv[2], "rb").read())
n = int(sys.argv[3])
n_layers = int(sys.argv[4]) if len(sys.argv) > 4 else 40

print("layer  min_cos    max_abs_diff  rms_ref   rel_err")
for il in range(n_layers):
    rows = n if il < n_layers - 1 else 1
    base = il * n
    worst, mx, se, sr = 1.0, 0.0, 0.0, 0.0
    for r in range(rows):
        x = a[(base + r) * D:(base + r + 1) * D]
        y = b[(base + r) * D:(base + r + 1) * D]
        dot = sum(p * q for p, q in zip(x, y))
        nx = math.sqrt(sum(p * p for p in x))
        ny = math.sqrt(sum(q * q for q in y))
        worst = min(worst, dot / (nx * ny))
        mx = max(mx, max(abs(p - q) for p, q in zip(x, y)))
        se += sum((p - q) ** 2 for p, q in zip(x, y))
        sr += sum(q * q for q in y)
    print(f"{il:5d}  {worst:.6f}   {mx:10.5f}  {math.sqrt(sr / (rows * D)):8.4f}  {math.sqrt(se / sr):.5f}")
