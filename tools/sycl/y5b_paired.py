#!/usr/bin/env python3
"""Paired A/B of y5a_ab.sh output files: python3 -I y5b_paired.py LABEL_A LABEL_B FILE... ; pairs the k-th run of A and B in each file
(the lines alternate A, B per repetition), prints per-pair tok/s, the median ratio B/A, a 10000-resample bootstrap 95% CI of the median log ratio
and a sign-flip permutation p-value of the mean log ratio."""
import math, random, re, statistics, sys
a, b = sys.argv[1], sys.argv[2]
va, vb, loads = {}, {}, []
for fn in sys.argv[3:]:
    for line in open(fn):
        m = re.match(r"(\S+) r(\d+) .*\(([\d.]+) tok/s\) load ([\d.]+)", line)
        if not m: continue
        lab, r, t, ld = m.group(1), (fn, int(m.group(2))), float(m.group(3)), float(m.group(4))
        (va if lab == a else vb if lab == b else {})[r] = t
        loads.append(ld)
keys = sorted(set(va) & set(vb))
lr = [math.log(vb[k] / va[k]) for k in keys]
rng = random.Random(1)
boot = sorted(statistics.median(rng.choices(lr, k=len(lr))) for _ in range(10000))
obs = statistics.mean(lr)
perm = sum(abs(statistics.mean([x * rng.choice((-1, 1)) for x in lr])) >= abs(obs) for _ in range(20000)) / 20000
print("%d pairs; %s median %.1f, %s median %.1f tok/s; median ratio %.3f; bootstrap 95%% CI of median ratio [%.3f, %.3f]; permutation p %.3f; load range %.1f-%.1f (loaded > 3)" % (
    len(keys), a, statistics.median(va[k] for k in keys), b, statistics.median(vb[k] for k in keys), math.exp(statistics.median(lr)), math.exp(boot[250]), math.exp(boot[9750]), perm, min(loads), max(loads)))
