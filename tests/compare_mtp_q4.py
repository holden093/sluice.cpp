#!/usr/bin/env python3
"""Checks sluice's qwen4exp MTP head dump against llama.cpp's, with llama.cpp's own untiled run as the noise gauge (Q4.7, rule of docs/dev/testing.md).

Usage: compare_mtp_q4.py <sluice dump> <reference dump> <noise dump> [<noise dump> ...]

Each dump holds, for each generated token, 3 draft steps of logits[248320] then the head's residual h[8192] (4 streams of 2048). The deviation of a record is
1 - cosine to the reference's, for the logits and for h. The rule is the one of the other Qwen4 comparisons, on the 12 records: the median and the maximum of each
deviation may be at most 2 times the worst noise dump's plus 1e-6, and the head's top token must equal the reference's in at least as many records as it does for the noise
(the noise is not the reference: a near-tie of two logits flips a top token in every run), and for the first step of every token, which is the trunk's own next token, in as
many as the noise's. Prints the table and PASS or FAIL.
"""
import array
import math
import sys

V, W = 248320, 8192
REC = V + W
FACTOR, FLOOR = 2.0, 1e-6


def load(path):
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    if len(a) % REC:
        raise SystemExit("FAIL: %s is not a whole number of records" % path)
    return a


def cos(x, y):
    d = sum(p * q for p, q in zip(x, y))
    nx, ny = sum(p * p for p in x), sum(q * q for q in y)
    return d / math.sqrt(nx * ny) if nx and ny else 0.0


def argmax(x):
    return max(range(len(x)), key=x.__getitem__)


def metrics(a, ref):
    if len(a) != len(ref):
        raise SystemExit("FAIL: %d values against %d" % (len(a), len(ref)))
    dl, dh, top, top0 = [], [], 0, 0
    for i in range(len(a) // REC):
        la, lb = a[i * REC:i * REC + V], ref[i * REC:i * REC + V]
        ha, hb = a[i * REC + V:(i + 1) * REC], ref[i * REC + V:(i + 1) * REC]
        dl.append(1 - cos(la, lb))
        dh.append(1 - cos(ha, hb))
        same = argmax(la) == argmax(lb)
        top += same
        top0 += same and i % 3 == 0
    s = sorted
    return {"dl_med": s(dl)[len(dl) // 2], "dl_max": max(dl), "dh_med": s(dh)[len(dh) // 2], "dh_max": max(dh), "top": top, "top0": top0, "n": len(dl)}


def main():
    eng, ref = load(sys.argv[1]), load(sys.argv[2])
    noises = [metrics(load(p), ref) for p in sys.argv[3:]]
    e = metrics(eng, ref)
    ok = True
    print("%-22s %12s %12s %12s" % ("", "sluice", "noise (worst)", "limit"))
    for k in ("dl_med", "dl_max", "dh_med", "dh_max"):
        worst = max(n[k] for n in noises)
        limit = FACTOR * worst + FLOOR
        good = e[k] <= limit
        ok &= good
        print("%-22s %12.3e %12.3e %12.3e  %s" % (k.replace("dl", "logit 1-cos").replace("dh", "h 1-cos").replace("_", " "), e[k], worst, limit, "ok" if good else "FAIL"))
    for k, what in (("top", "top token equal"), ("top0", "step-0 top equal")):
        lo = min(n[k] for n in noises)
        good = e[k] >= lo
        ok &= good
        print("%-22s %12d %12d %12d  %s  (of %d records)" % (what, e[k], lo, lo, "ok" if good else "FAIL", e["n"]))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


sys.exit(main())
