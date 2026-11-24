#!/usr/bin/env python3
"""Model-free check of tools/regress.py verdict() and tools/memwatch.py (synthetic numbers). Run: python3 -I tests/test_regress.py"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import memwatch  # noqa: E402
import regress  # noqa: E402


def m(med, lo=None, hi=None):
    return {"median": med, "min": lo if lo is not None else med, "max": hi if hi is not None else med}


cases = [
    ("gen", m(22.0, 21.9, 22.1), m(22.0, 21.9, 22.1), "PASS"),
    ("gen", m(22.0, 21.9, 22.1), m(22.0 * 0.97, 21.0, 22.0), "PASS"),
    ("gen", m(22.0 * 0.95, 21, 21), m(22.0), "WARN"),
    ("gen", m(22.0 * 0.93, 20.5, 20.5), m(22.0), "FAIL"),
    ("gen", m(22.0 * 0.93, 18, 23), m(22.0), "PASS"),  # the reps' own range is 23%: noise
    ("gen", m(22.0 * 0.975, 21.5, 21.5), m(22.0), "PASS"),  # -2.5%, floor 6%: between band/3 (2%) and band/2 (3%), still PASS
    ("gen", m(22.0 * 0.969, 21.3, 21.3), m(22.0), "WARN"),  # -3.1%: just beyond band/2
    ("prefill", m(650 * 0.88), m(650), "WARN"),
    ("prefill", m(650 * 0.80), m(650), "FAIL"),
    ("prefill", m(650 * 1.2), m(650), "PASS (faster)"),
]
bad = 0
for kind, cur, ref, want in cases:
    got = regress.verdict(kind, cur, ref)[0]
    if got != want:
        bad += 1
        print(f"BAD {kind} {cur} vs {ref}: {got}, want {want}")

# power limit: equal -> FAIL stays FAIL; different or changing -> WARN, which is not a FAIL (exit code 0)
ref_pl = (25, 30)
for readings, kind in (([(25, 30)] * 4, None), ([(25, 30), (24.5, 30)], None), ([(20, 30)] * 4, "differs"), ([(25, 30), (20, 30)], "changed"),
                       ([(25, 25)] * 4, "differs")):
    got, why = regress.power_check(ref_pl, readings)
    if got != kind:
        bad += 1
        print("BAD power_check", readings, got, why, "want", kind)
    word = regress.power_word("FAIL (loaded run: repeat)", why)
    want_fail = kind is None
    if word.startswith("FAIL") != want_fail or (not want_fail and not word.startswith("WARN (power limit")):
        bad += 1
        print("BAD power_word", kind, word)
if regress.effective_pl({"pl1_msr_w": 35, "pl2_msr_w": 37, "pl1_mmio_w": 20, "pl2_mmio_w": 37}) != (20, 37):
    bad += 1
    print("BAD effective_pl is not the lower zone")

# memwatch: a limit above any MemAvailable fires and calls kill() once; a limit of 0 never fires
hits = []
w = memwatch.Watch(lambda: hits.append(1), 1e6)
time.sleep(1.6)
r = w.stop()
if not (r["fired"] and len(hits) == 1):
    bad += 1
    print("BAD memwatch did not fire once:", r, hits)
w = memwatch.Watch(lambda: hits.append(2), 0.0)
time.sleep(1.1)
r = w.stop()
if r["fired"] or r["samples"] < 2:
    bad += 1
    print("BAD memwatch fired or did not sample at limit 0:", r)
print("regress/memwatch checks:", "FAILED" if bad else "ok")
sys.exit(1 if bad else 0)
