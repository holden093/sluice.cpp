#!/usr/bin/env python3
"""Checks engine MTP head dumps against llama.cpp, with llama.cpp as its own noise gauge.

Usage: compare_mtp.py <engine dump> <reference dump> <noise dump>

Each dump holds, for each generated token, 3 draft steps of logits then h. Margins match
compare_logits.py: results cannot be exact, so the engine must be about as close to
llama.cpp as llama.cpp is to itself.
"""
import array
import math
import sys

N_VOCAB = 248320
N_EMBD = 2048
RECORD = N_VOCAB + N_EMBD
MARGIN_H_COS = 0.005
MARGIN_LOGIT_COS = 0.002


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def load(path):
    data = array.array("f")
    with open(path, "rb") as f:
        data.frombytes(f.read())
    return data


def metrics(a, b):
    if len(a) != len(b):
        raise SystemExit(f"FAIL: lengths differ, {len(a)} and {len(b)}")
    logit_cos, h_cos, top = 1.0, 1.0, 0
    n = len(a) // RECORD
    for i in range(n):
        la, lb = a[i * RECORD:i * RECORD + N_VOCAB], b[i * RECORD:i * RECORD + N_VOCAB]
        logit_cos = min(logit_cos, cosine(la, lb))
        h_cos = min(h_cos, cosine(a[i * RECORD + N_VOCAB:(i + 1) * RECORD], b[i * RECORD + N_VOCAB:(i + 1) * RECORD]))
        top += max(range(N_VOCAB), key=la.__getitem__) == max(range(N_VOCAB), key=lb.__getitem__)
    return {"logit": logit_cos, "h": h_cos, "top": top / n, "n": n}


def main():
    eng, ref, noise = load(sys.argv[1]), load(sys.argv[2]), load(sys.argv[3])
    e = metrics(eng, ref)
    n = metrics(noise, ref)
    print(f"{'':16}{'engine':>10}{'noise floor':>13}")
    print(f"{'min h cos':16}{e['h']:10.6f}{n['h']:13.6f}")
    print(f"{'min logit cos':16}{e['logit']:10.6f}{n['logit']:13.6f}")
    print(f"{'top token match':16}{e['top']:10.4f}{n['top']:13.4f}  ({e['n']} steps)")
    ok = e["h"] >= n["h"] - MARGIN_H_COS and e["logit"] >= n["logit"] - MARGIN_LOGIT_COS and e["top"] >= n["top"]
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
