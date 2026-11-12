#!/usr/bin/env python3
"""Y3a per-prompt / per-token estimate. Reads the Vulkan profiles (y3a_clock_timing.py vk runs) and the SYCL table (y3a_clock_timing.py sycl,
saved as sycl-table-<tags>.md) of a clock session directory and prints, per kernel class, the Vulkan GPU time of a 1314-token prompt and of a
decode token, the SYCL time of the same calls (per-shape times of the harness x the engine's call counts) and the totals.
Usage: y3a_summary.py <clock dir> <tag>...   (tags of sessions holding sycl, vk-prompt, vk-prompt5 and vk-decode runs)"""
import os, re, statistics, sys

clock, tags = sys.argv[1], sys.argv[2:]

def vk(path):
    t = open(path).read()
    m = re.search(r"gpu profile over (\d+) decodes", t)
    n = int(m.group(1))
    d = {}
    for l in t[m.end():].splitlines():
        r = re.match(r"(?:[\d.]+ )?\s*(\w+)\s+([\d.]+) ms\s+[\d.]+%\s+([\d.]+) runs", l)
        if r:
            d[r.group(1)] = (float(r.group(2)) * n, float(r.group(3)) * n)
    return n, d

def prompt_split(a, b):
    """The 2 prompt decodes and the per-token decode, from a run with 1 and one with 5 generated tokens (scout-9's method)."""
    na, da = vk(a)
    nb, db = vk(b)
    out = {}
    for k in set(da) | set(db):
        x, y = da.get(k, (0, 0)), db.get(k, (0, 0))
        tok = ((y[0] - x[0]) / (nb - na), (y[1] - x[1]) / (nb - na))
        pr = ((x[0] - tok[0] * (na - 2)) / 2, (x[1] - tok[1] * (na - 2)) / 2)
        out[k] = (pr, tok)
    return out

vkp, vkd = {}, {}
for tag in tags:
    a, b = os.path.join(clock, "vk-prompt-%s-1.err" % tag), os.path.join(clock, "vk-prompt5-%s-2.err" % tag)
    if os.path.exists(a) and os.path.exists(b):
        vkp[tag] = prompt_split(a, b)
    f = os.path.join(clock, "vk-decode-%s-3.err" % tag)
    if os.path.exists(f):
        n, d = vk(f)
        vkd[tag] = {k: (ms / n, runs / n) for k, (ms, runs) in d.items()}

rows = {}
for line in open(os.path.join(clock, "sycl-table-%s.md" % "".join(tags))):
    p = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(p) == 8 and p[0] != "kernel" and not p[0].startswith("-"):
        vals = {}
        for st, i in (("full", 2), ("throttled", 4), ("mixed", 6)):
            if p[i] != "-":
                vals[st] = float(p[i])
        rows[p[1]] = vals

def t(name):
    v = rows[name]
    for st in ("full", "mixed", "throttled"):
        if st in v:
            return v[st]

def sycl_calls(n):
    s = "n=%d" % n
    g = lambda name: t("%s %s default" % (name, s))
    r = {}
    # rmsnorm: the 30 L2 norms of q and k are part of conv; the gated norm includes silu(z); the output norm is one row
    r["rmsnorm"] = 40 * g("rmsnorm attn D") + 40 * g("rmsnorm post +residual") + 30 * g("rmsnorm gated ssm *silu(z)") + 10 * g("rmsnorm q_norm strided") + \
        10 * g("rmsnorm k_norm in place") + t("rmsnorm attn D n=1 default")
    r["conv"] = 30 * g("conv+silu+L2 (K=4)")
    # ew: beta and gamma (the z silu is in the gated norm), attention gate, routed and shared activations
    r["ew"] = 30 * 2 * g("ew op3 gamma") + 10 * t("attn gate +q8_0 %s unfused ew only" % s) + 40 * g("ew op1 routed hidden") + 40 * g("ew op1 shared hidden")
    r["gdn"] = 30 * g("gdn")
    r["route"] = 40 * g("route")
    r["combine"] = 40 * g("combine")
    r["rope"] = 10 * g("rope")
    return {k: v / 1000.0 for k, v in r.items()}

sp, sd = sycl_calls(1314), sycl_calls(1)
print("Vulkan: ENGINE_GPU_PROFILE kernel sums (tags %s); prompt = 1314 tokens, from the 1-token and 5-token runs; decode = 60-token run (clock mixed)." % ", ".join(tags))
print("SYCL: harness time per shape x the engine's call counts, 'full' clock state when seen, else 'mixed'.")
print("| class | Vulkan prompt ms, best run (runs) | SYCL prompt ms | Vulkan decode ms/token | SYCL decode ms/token |")
print("|---|---|---|---|---|")
tv = ts = tvd = tsd = 0.0
for c in ["rmsnorm", "ew", "conv", "gdn", "route", "combine", "rope"]:
    keys = ["gdn", "gdn2"] if c == "gdn" else [c]
    pv = []
    for tag, s in vkp.items():
        pv.append((sum(s.get(k, ((0, 0), (0, 0)))[0][0] for k in keys), sum(s.get(k, ((0, 0), (0, 0)))[0][1] for k in keys)))
    pvm = min(x[0] for x in pv)  # best run: one Vulkan gdn2 run in three took 5-8x as long (scout-9's A2 outlier, cause unknown)
    dv = statistics.median([sum(v.get(k, (0, 0))[0] for k in keys) for v in vkd.values()])
    print("| %s | %.1f (%.0f) | %.1f | %.2f | %.2f |" % (c, pvm, statistics.median([x[1] for x in pv]), sp[c], dv, sd[c]))
    tv += pvm; ts += sp[c]; tvd += dv; tsd += sd[c]
print("| total | %.1f | %.1f | %.2f | %.2f |" % (tv, ts, tvd, tsd))
for tag, s in vkp.items():
    print("# %s: gdn2 prompt %.1f ms, rmsnorm %.1f, ew %.1f, conv %.1f, combine %.1f, route %.1f, rope %.1f" % (tag, *(sum(s.get(k, ((0, 0), (0, 0)))[0][0] for k in kk) for kk in (["gdn2"], ["rmsnorm"], ["ew"], ["conv"], ["combine"], ["route"], ["rope"]))))
