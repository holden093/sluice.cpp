#!/usr/bin/env python3
"""Check engine dumps against llama.cpp, using llama.cpp as its own noise gauge.

Usage: compare_logits.py <engine prefix> <reference prefix> <noise prefix>

The reference prefix is a normal llama.cpp run. The noise prefix is llama.cpp
with GGML_CPU_TILED_MM=0, which computes the same model through other kernels.

Exact equality is impossible. Float noise near 1e-7 can flip one 8-bit rounding
step when an activation is quantized, and that grows through the layers and
changes close routing decisions. So the engine passes when it is about as close
to llama.cpp as llama.cpp is to itself, and picks the same top token.

Each prefix names .logits, .layers and .experts files of raw little-endian values.
"""
import array
import math
import sys

# The dumps carry no dimensions, so the model's are named here: the defaults are Qwen3.6-35B-A3B (the model the reference test runs); another model sets
# SLUICE_N_VOCAB, SLUICE_N_EMBD and SLUICE_N_ROUTED (experts per token). The thresholds below do not depend on them.
import os

N_VOCAB = int(os.environ.get("SLUICE_N_VOCAB", 248320))
N_EMBD = int(os.environ.get("SLUICE_N_EMBD", 2048))
N_ROUTED = int(os.environ.get("SLUICE_N_ROUTED", 8))

# Allowed shortfall against the measured noise floor.
MARGIN_ROUTING = 0.05
MARGIN_LAYER_COS = 0.005
MARGIN_LOGIT_COS = 0.002


def load(path, code):
    data = array.array(code)
    with open(path, "rb") as f:
        data.frombytes(f.read())
    return data


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def metrics(prefix, ref):
    a, b = load(prefix + ".experts", "i"), load(ref + ".experts", "i")
    if len(a) != len(b):
        raise SystemExit(f"FAIL: {prefix} experts length {len(a)} differs from {len(b)}")
    groups = len(a) // N_ROUTED
    same = sum(set(a[i * N_ROUTED:(i + 1) * N_ROUTED]) == set(b[i * N_ROUTED:(i + 1) * N_ROUTED]) for i in range(groups))

    a, b = load(prefix + ".layers", "f"), load(ref + ".layers", "f")
    if len(a) != len(b):
        raise SystemExit(f"FAIL: {prefix} layers length {len(a)} differs from {len(b)}")
    layer_cos = min(cosine(a[i:i + N_EMBD], b[i:i + N_EMBD]) for i in range(0, len(a), N_EMBD))

    a, b = load(prefix + ".logits", "f"), load(ref + ".logits", "f")
    if len(a) != len(b):
        raise SystemExit(f"FAIL: {prefix} logits length {len(a)} differs from {len(b)}")
    steps = len(a) // N_VOCAB
    logit_cos = 1.0
    top_same = 0
    for s in range(steps):
        la = a[s * N_VOCAB:(s + 1) * N_VOCAB]
        lb = b[s * N_VOCAB:(s + 1) * N_VOCAB]
        logit_cos = min(logit_cos, cosine(la, lb))
        top_same += max(range(N_VOCAB), key=la.__getitem__) == max(range(N_VOCAB), key=lb.__getitem__)
    return {"routing": same / groups, "layer_cos": layer_cos, "logit_cos": logit_cos, "top": top_same / steps, "steps": steps}


def main():
    eng, ref, noise = sys.argv[1:4]
    e = metrics(eng, ref)
    n = metrics(noise, ref)
    print(f"{'':16}{'engine':>10}{'noise floor':>13}")
    print(f"{'routing match':16}{e['routing']:10.4f}{n['routing']:13.4f}")
    print(f"{'min layer cos':16}{e['layer_cos']:10.6f}{n['layer_cos']:13.6f}")
    print(f"{'min logit cos':16}{e['logit_cos']:10.6f}{n['logit_cos']:13.6f}")
    print(f"{'top token match':16}{e['top']:10.4f}{n['top']:13.4f}  ({e['steps']} steps)")
    ok = (e["routing"] >= n["routing"] - MARGIN_ROUTING
          and e["layer_cos"] >= n["layer_cos"] - MARGIN_LAYER_COS
          and e["logit_cos"] >= n["logit_cos"] - MARGIN_LOGIT_COS
          and e["top"] >= n["top"])
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
