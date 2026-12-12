#!/usr/bin/env python3
"""Compares two --dump-logits files of the same generation, one with drafting and one without (tests/test_q4_draft_tiny.sh).

usage: q4_tiny_logit_cmp.py BASE.logits TEST.logits N_VOCAB LIMIT
The i-th vector of each file is the logits at the same position (the run with drafting writes the rows of its verify batches in position order). The first min(n) vectors are compared:
the top token must be equal and 1 - cosine at most LIMIT. Prints the number of vectors, the maximum 1 - cosine and where; exit status 1 on a difference. A file may be longer than the
other by the last rows (the last round of a drafting run decodes up to its rejection)."""
import array
import math
import sys


def load(path, v):
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    if len(a) % v:
        sys.exit("%s: %d floats are not a whole number of vectors of %d" % (path, len(a), v))
    return a


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    v, limit = int(sys.argv[3]), float(sys.argv[4])
    a, b = load(sys.argv[1], v), load(sys.argv[2], v)
    n = min(len(a), len(b)) // v
    if abs(len(a) - len(b)) // v > 70:
        sys.exit("FAIL: %d and %d vectors" % (len(a) // v, len(b) // v))
    worst, at, bad = 0.0, 0, []
    for i in range(n):
        x, y = a[i * v:(i + 1) * v], b[i * v:(i + 1) * v]
        d = sum(p * q for p, q in zip(x, y))
        nx, ny = math.sqrt(sum(p * p for p in x)), math.sqrt(sum(q * q for q in y))
        dev = 1 - d / (nx * ny)
        if dev > worst:
            worst, at = dev, i
        if max(range(v), key=x.__getitem__) != max(range(v), key=y.__getitem__) or dev > limit:
            bad.append(i)
    print("%d vectors compared, maximum 1 - cosine %.3e at position %d, %d beyond the limit %g or with another top token%s" % (n, worst, at, len(bad), limit, (": " + str(bad[:10])) if bad else ""))
    return 1 if bad or n < 1 else 0


sys.exit(main())
