#!/usr/bin/env python3
"""Checks sluice's qwen4exp MTP head dump against llama.cpp's, with llama.cpp's own untiled run as the noise gauge (Q4.7, rule of docs/dev/testing.md).

Usage: compare_mtp_q4.py [--exempt PROMPT,TOKEN,REF,GOT,BOUND --trunk SLUICE_LOGITS REF_LOGITS] <sluice dump> <reference dump> <noise dump> [<noise dump> ...]

--exempt accepts one measured record and nothing else (docs/dev/testing.md, "One exempted MTP record"): only when the reference dump is PROMPT.mtp, and at step 0 of generated token TOKEN,
the run may pick GOT where the reference picks REF, only while GOT is the reference's second choice there, its margin over GOT is below BOUND, and the trunk's next token is the same in both runs (--trunk: the logits of
each trunk, one vector per generated token). The record then counts as equal in the two top-token checks; no limit changes. Any other flip fails as before.

Each dump holds, for each generated token, 3 draft steps of logits[248320] then the head's residual h[8192] (4 streams of 2048). The deviation of a record is
1 - cosine to the reference's, for the logits and for h. The rule is the one of the other Qwen4 comparisons, on the 12 records: the median and the maximum of each
deviation may be at most 2 times the worst noise dump's plus 1e-6, and the head's top token must equal the reference's in at least as many records as it does for the noise
(the noise is not the reference: a near-tie of two logits flips a top token in every run), and for the first step of every token, which is the trunk's own next token, in as
many as the noise's. Prints the table and PASS or FAIL.
"""
import array
import math
import os
import sys

V, W = int(os.environ.get("Q4_MTP_V", 248320)), int(os.environ.get("Q4_MTP_W", 8192))  # tests/test_q4_tiny.sh sets both for the tiny model
REC = V + W
FACTOR, FLOOR = float(os.environ.get("Q4_MTP_FACTOR", 2.0)), 1e-6  # Q4_MTP_FACTOR: a factor set by measurement for one run (docs/dev/testing.md, rule 5(b)); tests/test_q4_tiny.sh
TOP_MARGIN = float(os.environ.get("Q4_MTP_TOP_MARGIN", 0))  # the share of records by which a top-token count may fall below the noise's: rule 3's margin (0.05) for the tiny model's 96 records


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


def exempted(i, got, want, ref_logits, rule):
    if not rule:
        return False
    token, ref_top, my_top, bound, trunk_mine, trunk_ref = rule
    if i != 3 * token or want != ref_top or got != my_top:
        return False
    second = max((k for k in range(len(ref_logits)) if k != want), key=ref_logits.__getitem__)
    margin = ref_logits[want] - ref_logits[got]
    if got != second or not margin < bound or argmax(trunk_mine[token * V:(token + 1) * V]) != argmax(trunk_ref[token * V:(token + 1) * V]):
        return False
    print("exempted: token %d step 0, %d where the reference picks %d by %.3f (docs/dev/testing.md)" % (token, got, want, margin))
    return True


def metrics(a, ref, rule=None):
    if len(a) != len(ref):
        raise SystemExit("FAIL: %d values against %d" % (len(a), len(ref)))
    dl, dh, top, top0 = [], [], 0, 0
    for i in range(len(a) // REC):
        la, lb = a[i * REC:i * REC + V], ref[i * REC:i * REC + V]
        ha, hb = a[i * REC + V:(i + 1) * REC], ref[i * REC + V:(i + 1) * REC]
        dl.append(1 - cos(la, lb))
        dh.append(1 - cos(ha, hb))
        got, want = argmax(la), argmax(lb)
        same = got == want or exempted(i, got, want, lb, rule)
        top += same
        top0 += same and i % 3 == 0
    s = sorted
    return {"dl_med": s(dl)[len(dl) // 2], "dl_max": max(dl), "dh_med": s(dh)[len(dh) // 2], "dh_max": max(dh), "top": top, "top0": top0, "n": len(dl)}


def main():
    args, rule = sys.argv[1:], None
    if args[0] == "--exempt":
        prompt, token, ref_top, my_top, bound = args[1].split(",")
        if args[2] != "--trunk":
            raise SystemExit("FAIL: --exempt needs --trunk SLUICE_LOGITS REF_LOGITS")
        trunks = []
        for path in args[3:5]:
            a = array.array("f")
            with open(path, "rb") as f:
                a.frombytes(f.read())
            trunks.append(a)
        rule = (int(token), int(ref_top), int(my_top), float(bound), trunks[0], trunks[1])
        args = args[5:]
        if os.path.basename(args[1]) != prompt + ".mtp":  # the rule is for one prompt's dump
            rule = None
    eng, ref = load(args[0]), load(args[1])
    noises = [metrics(load(p), ref) for p in args[2:]]
    e = metrics(eng, ref, rule)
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
        lo -= int(TOP_MARGIN * e["n"])
        good = e[k] >= lo
        ok &= good
        print("%-22s %12d %12d %12d  %s  (of %d records)" % (what, e[k], lo, lo, "ok" if good else "FAIL", e["n"]))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


sys.exit(main())
