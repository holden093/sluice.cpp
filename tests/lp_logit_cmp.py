#!/usr/bin/env python3
"""LP-B12: compares two --dump-logits files of the same prompt (tests/test_lp_hybrid_tiny.sh): the CPU's own and the run that went on with the device's selection or attention.

usage: lp_logit_cmp.py BASE.logits TEST.logits N_VOCAB [LIMIT]
The i-th vector of each file is the logits of the i-th decode (the prompt's batches, then the generated tokens). Every vector must have the same top token, and 1 - cosine at most LIMIT
(default 1e-3: the two runs differ by the device's selection at near ties and its summation order). Prints the number of vectors, the maximum 1 - cosine and where; exit status 1 on a difference."""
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
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    v = int(sys.argv[3])
    limit = float(sys.argv[4]) if len(sys.argv) == 5 else 1e-3
    a, b = load(sys.argv[1], v), load(sys.argv[2], v)
    if len(a) != len(b):
        sys.exit("FAIL: %d and %d vectors" % (len(a) // v, len(b) // v))
    n = len(a) // v
    worst, at, bad = 0.0, 0, []
    for i in range(n):
        x, y = a[i * v:(i + 1) * v], b[i * v:(i + 1) * v]
        d = sum(p * q for p, q in zip(x, y))
        dev = 1 - d / (math.sqrt(sum(p * p for p in x)) * math.sqrt(sum(q * q for q in y)))
        if dev > worst:
            worst, at = dev, i
        if max(range(v), key=x.__getitem__) != max(range(v), key=y.__getitem__) or dev > limit:
            bad.append(i)
    print("%d vectors compared, maximum 1 - cosine %.3e at vector %d, %d beyond the limit %g or with another top token%s" % (n, worst, at, len(bad), limit, (": " + str(bad[:10])) if bad else ""))
    return 1 if bad or n < 1 else 0


sys.exit(main())
