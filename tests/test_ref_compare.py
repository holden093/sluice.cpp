#!/usr/bin/env python3
"""Unit test of tools/ref_compare.cpp on small synthetic ref_dump outputs (no model, no llama.cpp).

Usage: test_ref_compare.py <ref_compare binary> <work dir>

The dumps have 3 layers, 2 residual streams of 4 values, 6 vocabulary entries, 2 routed experts, a prompt of 5 tokens and one generated token. A layer record
is [n_embd=4, streams=2, tokens] as ref_dump writes the Qwen4 residual: per token, per stream, n_embd floats. What is checked: the numbers the tool prints for a
dump with known differences (cosine, KL, top token, routing groups), the verdict (PASS and FAIL, the exit status, --cut, --noise given twice), and that dumps
made with other ubatch sizes line up (tokens by position, the cropped last layer from the end).
"""
import math
import os
import re
import struct
import subprocess
import sys

NV, NE, NR, ST, NL = 6, 4, 3, 2, 3
tool, work = sys.argv[1], sys.argv[2]
os.makedirs(work, exist_ok=True)


def lcg(seed):
    x = seed * 2654435761 % 2**32
    while True:
        x = (x * 1664525 + 1013904223) % 2**32
        yield x / 2**32 - 0.5


def vec(layer, tok):  # the reference's residual of one token at one layer: 2 streams of 4 values
    g = lcg(100 * layer + tok + 1)
    return [next(g) for _ in range(NE * ST)]


def experts(layer, tok):
    return [(layer + tok) % 8, (layer + tok) % 8 + 8, (layer + tok) % 8 + 16]


def logits(pos):
    g = lcg(7000 + pos)
    return [next(g) * 4 for _ in range(NV)]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def write(prefix, calls, vec_fn, exp_fn, logit_fn, crop_last=False, npos=2):
    """calls: tokens per decode call; crop_last: the last layer of the prompt calls keeps only the final token (as the graph does for the rows without output)."""
    lay, idx, exp = bytearray(), [], bytearray()
    first = 0
    for ci, n in enumerate(calls):
        last_prompt = ci == len(calls) - 2
        for layer in range(NL):
            toks = list(range(first, first + n))
            if crop_last and layer == NL - 1 and not (ci == len(calls) - 1):
                toks = toks[-1:] if last_prompt else []
            if not toks:
                continue
            for t in toks:
                lay += struct.pack("<%df" % (NE * ST), *vec_fn(layer, t))
                exp += struct.pack("<%di" % NR, *exp_fn(layer, t))
            idx.append("l_last-%d %d %d %d 1" % (layer, NE, ST, len(toks)))
        first += n
    open(prefix + ".layers", "wb").write(lay)
    open(prefix + ".layers.idx", "w").write("\n".join(idx) + "\n")
    open(prefix + ".experts", "wb").write(exp)
    open(prefix + ".logits", "wb").write(b"".join(struct.pack("<%df" % NV, *logit_fn(p)) for p in range(npos)))


def run(a, b, *opts):
    r = subprocess.run([tool, a, b, str(NV), str(NE), str(NR), "--streams", str(ST), *opts], capture_output=True, text=True)
    return r.returncode, r.stdout


def need(cond, msg, out=""):
    if not cond:
        print("FAIL:", msg)
        print(out)
        sys.exit(1)


ref = os.path.join(work, "ref")
same = os.path.join(work, "same")
pert = os.path.join(work, "pert")
split = os.path.join(work, "split")

# The perturbed dump: layer 1 token 3 orthogonal to the reference's (cosine 0); routing: layer 2 token 0 differs by one expert, token 1 by two; logits: position 0
# is the reference's (all equal) with one entry raised by ln 5, position 1 has its top token moved.
def vec_p(layer, tok):
    if layer == 1 and tok == 3:
        return [1, 0, 0, 0, 1, 0, 0, 0]
    return vec(layer, tok)


def exp_p(layer, tok):
    e = experts(layer, tok)
    if layer == 2 and tok == 0:
        return [e[0], e[1], 99]  # one differs
    if layer == 2 and tok == 1:
        return [e[0], 98, 99]    # two differ
    if layer == 2 and tok == 2:
        return [97, 98, 99]      # three differ
    return experts(layer, tok)


def logit_ref(pos):
    return [0.0] * NV if pos == 0 else [0.0, 5.0, 0.0, 0.0, 0.0, 0.0]


def logit_p(pos):
    return [math.log(5), 0, 0, 0, 0, 0] if pos == 0 else [0.0, 0.0, 3.0, 0.0, 0.0, 0.0]


def vec_ref2(layer, tok):  # the reference's residual: layer 1 token 3 is orthogonal to the perturbed dump's
    return [0, 1, 0, 0, 0, 1, 0, 0] if (layer == 1 and tok == 3) else vec(layer, tok)


write(ref, [5, 1], vec_ref2, experts, logit_ref)
write(same, [5, 1], vec_ref2, experts, logit_ref)
write(pert, [5, 1], vec_p, exp_p, logit_p)


def kl(ref_logits, test_logits):
    r = [f32(x) for x in ref_logits]
    t = [f32(x) for x in test_logits]
    zr = sum(math.exp(x) for x in r)
    zt = sum(math.exp(x) for x in t)
    return sum(math.exp(a) / zr * (math.log(math.exp(a) / zr) - math.log(math.exp(b) / zt)) for a, b in zip(r, t))


# identical dumps
rc, out = run(same, ref)
need(rc == 0 and "routing match   1.0000" in out and "top token match 1.0000" in out, "identical dumps", out)
need(re.search(r"per position: KL median 0.000e\+00 max 0.000e\+00", out), "identical dumps: KL is 0", out)

# the perturbed dump: numbers
rc, out = run(pert, ref)
need(rc == 0, "report without --noise exits 0", out)
m = re.search(r"^  L1 +(\d+) ([\d.]+) ([\d.]+) ([\d.]+)", out.split("per-token layer table")[1], re.M)
need(m and m.group(1) == "6" and float(m.group(2)) == 0.0 and float(m.group(3)) == 0.0 and float(m.group(4)) > 0.9999,
     "layer 1: 6 tokens, minimum cosine 0, p1 = minimum for fewer than 101 tokens, median 1", out)
need(re.search(r"^  L0 +6 1.000000 1.000000 1.000000", out.split("per-token layer table")[1], re.M), "layer 0 identical", out)
need(re.search(r"^  L1 .* 3 1$", out.split("per-token layer table")[1], re.M), "layer 1: the minimum is at token 3, one token below 0.9", out)
need(re.search(r"^  L0 .* 0 0$", out.split("per-token layer table")[1], re.M), "layer 0: no token below 0.9", out)
need("top token match 0.5000 (2 steps)" in out, "top token: one of two positions", out)
k0, k1 = kl(logit_ref(0), logit_p(0)), kl(logit_ref(1), logit_p(1))
m = re.search(r"per position: KL median ([\d.e+-]+) max ([\d.e+-]+);", out)
need(m and abs(float(m.group(2)) - max(k0, k1)) < 2e-3 * max(k0, k1) and abs(float(m.group(1)) - max(k0, k1)) < 2e-3 * max(k0, k1), "KL median and max of 2 positions (the larger one)", out)
need("routing groups by differing experts: 0:15 1:1 2:1 3:1" in out, "routing: 15 same, one group each with 1, 2 and 3 experts differing", out)
need("routing at most one differing 0.8889" in out and "L2 0.667" in out, "routing share (16 of 18; layer 2: 4 of 6), by layer", out)

# verdicts
rc, out = run(same, ref, "--noise", same)
need(rc == 0 and out.rstrip().endswith("PASS"), "identical against identical noise passes", out)
rc, out = run(pert, ref, "--noise", same)
need(rc == 1 and out.rstrip().endswith("FAIL") and re.search(r"layer 1 p1 deviation +1\.0000e\+00 .* FAIL", out) and re.search(r"layer 1 median deviation .* ok", out), "perturbed dump fails against zero noise: the p1 deviation is 1, the median one is 0", out)
rc, out = run(pert, ref, "--noise", pert)
need(rc == 0 and out.rstrip().endswith("PASS"), "a dump is as good as itself as noise", out)
rc, out = run(pert, ref, "--noise", same, "--noise", pert)
need(rc == 0, "two noise dumps: the worse one counts", out)
rc, out = run(pert, ref, "--noise", same, "--cut", "0")
need(rc == 1 and "layer 1 p1 deviation" not in out and "layer 0 p1 deviation" in out, "--cut 0 judges layer 0 only (the logits still fail)", out)
rc, out = run(pert, ref, "--noise", same, "--factor", "1e9", "--floor", "10", "--margin", "1")
need(rc == 0, "a large factor and floor let it pass", out)

# other ubatch sizes: the same data in other calls, the last layer cropped to the final token of the prompt call
write(split, [2, 3, 1], vec_ref2, experts, logit_ref, crop_last=True)
rc, out = run(split, ref, "--noise", split)
need(rc == 0 and "routing match   1.0000" in out, "split dump: same routing", out)
need("min logit cos   1.000000" in out, "split dump: logits equal", out)
tab = out.split("per-token layer table")[1]
need(re.search(r"^  L2 +2 1.000000", tab, re.M), "cropped last layer: 2 tokens, lined up from the end, cosine 1", out)
need(re.search(r"^  L0 +6 ", tab, re.M), "uncropped layers keep 6 tokens", out)
# ---- each verdict check on its own -------------------------------------------------------------------------------------------------------------------------
# For every check of the verdict one pair (test dump, noise dump) against a reference makes that check FAIL and nothing else: the FAIL lines of the output are
# exactly that check's, the exit status is 1, and the same noise with an unperturbed test passes (so the failure is the perturbation's). Three logit positions,
# so that "median" and "max" over the positions differ. The reference's top token is a near tie (2e-4 apart), so swapping it changes the top token and almost
# nothing else; a constant added to every logit of a position changes the logit cosine and not the softmax (KL 0): that is how the noise gets a large cosine
# deviation without a KL, and a bump of one logit does the opposite.
NP = 3


def lg_ref(pos):
    return [0.5, 0.5002, 0.1, 0.0, -0.1, 0.2]


def lg_shift(positions, c, base=lg_ref):
    return lambda pos: [x + c for x in base(pos)] if pos in positions else base(pos)


def lg_bump(positions, d, base=lg_ref):
    return lambda pos: [x + (d if i == 3 else 0.0) for i, x in enumerate(base(pos))] if pos in positions else base(pos)


def lg_swap_top(positions):
    return lambda pos: [0.5002, 0.5] + lg_ref(pos)[2:] if pos in positions else lg_ref(pos)


def lg_compose(*fns):  # position by position: the first function that changes the position wins
    def f(pos):
        for g in fns:
            if g(pos) != lg_ref(pos):
                return g(pos)
        return lg_ref(pos)
    return f


def vec_scaled1(layer, tok):  # layer 1: stream 0 of every token 20% larger: a small deviation of every token
    v = vec(layer, tok)
    return [x * 1.2 for x in v[:NE]] + v[NE:] if layer == 1 else v


def vec_orth1(layer, tok):  # layer 1 token 3 replaced: a large deviation of one token
    return [1, 0, 0, 0, 1, 0, 0, 0] if layer == 1 and tok == 3 else vec(layer, tok)


def exp_break(places):  # the groups (layer, token) that differ by two experts
    def f(layer, tok):
        e = experts(layer, tok)
        return [97, 98, e[2]] if (layer, tok) in places else e
    return f


cases_dir = os.path.join(work, "cases")
os.makedirs(cases_dir, exist_ok=True)
ref3 = os.path.join(cases_dir, "ref3")
write(ref3, [5, 1], vec, experts, lg_ref, npos=NP)
check_re = re.compile(r"^  (.+?) +[\d.]+e[+-]\d+ +limit +[\d.]+e[+-]\d+ +FAIL$", re.M)
n_cases = 0


def case(name, failing, test, noise, opts=()):
    """test, noise: (vec_fn, exp_fn, logit_fn). The verdict of test against ref3 with noise must fail exactly the check named failing (a prefix of its label)."""
    global n_cases
    t, n = os.path.join(cases_dir, name + "_t"), os.path.join(cases_dir, name + "_n")
    write(t, [5, 1], *test, npos=NP)
    write(n, [5, 1], *noise, npos=NP)
    rc, out = run(t, ref3, "--noise", n, *opts)
    fails = check_re.findall(out)
    need(rc == 1 and out.rstrip().endswith("FAIL"), name + ": the verdict is FAIL with exit status 1", out)
    need(len(fails) == 1 and fails[0].startswith(failing), "%s: only the check '%s' fails, got %s" % (name, failing, fails), out)
    rc, out = run(n, ref3, "--noise", n, *opts)  # control: the noise judged against itself passes with the same options
    need(rc == 0 and not check_re.findall(out), name + ": control (noise against itself) passes", out)
    n_cases += 1


BASE = (vec, experts, lg_ref)
case("layer_median", "layer 1 median deviation", (vec_scaled1, experts, lg_ref), (vec_orth1, experts, lg_ref))
case("layer_p1", "layer 1 p1 deviation", (vec_orth1, experts, lg_ref), BASE)
case("layer_routing", "layer 0 routing share", (vec, exp_break({(0, 0)}), lg_ref), BASE, ("--margin", "0.1"))
case("routing_overall", "routing share with <= 1 differing", (vec, exp_break({(1, 0), (2, 0)}), lg_ref), BASE, ("--cut", "0"))
case("kl_median", "KL median", (vec, experts, lg_bump({0, 1}, 0.05)), (vec, experts, lg_compose(lg_bump({2}, 3.0), lg_shift({0, 1}, 0.5))))
case("kl_max", "KL max", (vec, experts, lg_bump({0}, 0.05)), (vec, experts, lg_shift({0, 1, 2}, 0.5)))
case("dl_median", "1-logit cosine median", (vec, experts, lg_shift({0, 1}, 0.3)), (vec, experts, lg_shift({2}, 3.0)))
case("dl_max", "1-logit cosine max", (vec, experts, lg_shift({0}, 0.3)), BASE)
case("top_token", "top token share", (vec, experts, lg_swap_top({0})), BASE)
# --layers-only: no .logits file is read and no output check is in the verdict; the layer limits and the per-layer routing share still are. Copies of ref, same and pert
# without their logits files: the perturbed dump fails on its layer, the identical one passes, and nothing mentions KL or the top token.
import shutil
lo_dir = os.path.join(work, "layers_only")
os.makedirs(lo_dir, exist_ok=True)
lo = {}
for nm, src in (("ref", ref), ("same", same), ("pert", pert)):
    lo[nm] = os.path.join(lo_dir, nm)
    for ext in (".layers", ".layers.idx", ".experts"):
        shutil.copy(src + ext, lo[nm] + ext)
rc, out = run(lo["same"], lo["ref"], "--noise", lo["same"], "--layers-only")
need(rc == 0 and out.rstrip().endswith("PASS") and "KL" not in out.split("--- verdict")[1] and "top token" not in out.split("--- verdict")[1], "--layers-only: identical dumps pass without logits files, no output check in the verdict", out)
rc, out = run(lo["pert"], lo["ref"], "--noise", lo["same"], "--layers-only")
need(rc == 1 and out.rstrip().endswith("FAIL") and re.search(r"layer 1 p1 deviation +1\.0000e\+00 .* FAIL", out) and "KL" not in out.split("--- verdict")[1], "--layers-only: a layer over its limit fails", out)
rc, out = run(lo["pert"], lo["ref"], "--noise", lo["same"], "--layers-only", "--cut", "0")
need(rc == 0 and out.rstrip().endswith("PASS") and "layer 1 p1 deviation" not in out and "layer 0 p1 deviation" in out, "--layers-only --cut 0 judges layer 0 only (the perturbation is in layer 1, and the logits are not judged: PASS)", out)
n_cases += 3

# Q4.12k-b2: --exempt LAYER:TOKEN:REF:TEST leaves one token of one layer out of that layer's per-token cosines, and only when the expert REF of the reference is TEST in the tested dump there.
# --allow "CHECK=FACTOR" replaces the factor of the one named check; 8 and above, and a name that no check has, are refused (exit status 2).
def exp_swap(places):  # at (layer, token) the first expert is 99
    def f(layer, tok):
        e = experts(layer, tok)
        return [99, e[1], e[2]] if (layer, tok) in places else e
    return f


def vec_orth(places):
    def f(layer, tok):
        return [1, 0, 0, 0, 1, 0, 0, 0] if (layer, tok) in places else vec(layer, tok)
    return f


def vec_eps(eps):  # layer 1: every token turned a little (the deviation grows as eps squared)
    def f(layer, tok):
        g = lcg(999)
        return [x + (eps * next(g) if layer == 1 else 0) for x in vec(layer, tok)]
    return f


def verdict(name, test, noise, opts):
    t, n = os.path.join(cases_dir, name + "_t"), os.path.join(cases_dir, name + "_n")
    write(t, [5, 1], *test, npos=NP)
    write(n, [5, 1], *noise, npos=NP)
    rc, out = run(t, ref3, "--noise", n, *opts)
    return rc, check_re.findall(out), out


ref_exp = experts(1, 3)[0]
one = (vec_orth({(1, 3)}), exp_swap({(1, 3)}), lg_ref)
ex = ("--exempt", "1:3:%d:99" % ref_exp)
rc, fails, out = verdict("ex_none", one, BASE, ())
need(rc == 1 and fails == ["layer 1 p1 deviation"], "without --exempt the one deviating token fails layer 1 p1", out)
rc, fails, out = verdict("ex_one", one, BASE, ex)
need(rc == 0 and not fails and "exempted: layer 1 token 3" in out, "--exempt leaves that token out: PASS, and the output says so", out)
rc, fails, out = verdict("ex_second", (vec_orth({(1, 3), (1, 1)}), exp_swap({(1, 3)}), lg_ref), BASE, ex)
need(rc == 1 and fails == ["layer 1 p1 deviation"], "a second deviating token of the same layer still fails", out)
rc, fails, out = verdict("ex_experts", one, BASE, ("--exempt", "1:3:%d:98" % ref_exp))
need(rc == 1 and fails == ["layer 1 p1 deviation"] and "exemption not applied" in out, "another expert swap than the recorded one is not exempted", out)
rc, fails, out = verdict("ex_noswap", (vec_orth({(1, 3)}), experts, lg_ref), BASE, ex)
need(rc == 1 and fails == ["layer 1 p1 deviation"], "a deviation without the recorded swap is not exempted", out)
rc, fails, out = verdict("ex_layer", one, BASE, ("--exempt", "0:3:%d:99" % experts(0, 3)[0]))
need(rc == 1 and fails == ["layer 1 p1 deviation"], "an exemption of another layer changes nothing", out)
rc, fails, out = verdict("ex_token", one, BASE, ("--exempt", "1:1:%d:99" % ref_exp))
need(rc == 1 and fails == ["layer 1 p1 deviation"], "the recorded swap at another token than the exempted one is not left out", out)
n_cases += 7

small, noisy = (vec_eps(0.03), experts, lg_ref), (vec_eps(0.015), experts, lg_ref)
rc, fails, out = verdict("al_none", small, noisy, ())
need(rc == 1 and sorted(fails) == ["layer 1 median deviation", "layer 1 p1 deviation"], "four times the noise fails both checks of layer 1 at factor 2", out)
rc, fails, out = verdict("al_both", small, noisy, ("--allow", "layer 1 median deviation=6", "--allow", "layer 1 p1 deviation=6"))
need(rc == 0 and not fails and "allowed factor 6" in out, "--allow raises the factor of the named checks", out)
rc, fails, out = verdict("al_one", small, noisy, ("--allow", "layer 1 p1 deviation=6"))
need(rc == 1 and fails == ["layer 1 median deviation"], "--allow leaves every other check at the run's factor", out)
rc, fails, out = verdict("al_low", small, noisy, ("--allow", "layer 1 median deviation=3", "--allow", "layer 1 p1 deviation=3"))
need(rc == 1 and len(fails) == 2, "an allowed factor below the measured ratio still fails", out)
for bad in ("layer 1 p1 deviation=8", "layer 1 p1 deviation=162", "layer 1 p2 deviation=6"):
    rc, _, out = verdict("al_bad", small, noisy, ("--allow", bad))
    need(rc == 2, "--allow %r is refused with exit status 2 (got %d)" % (bad, rc), out)
n_cases += 5

# Q4.12k-b2 round 4: LAYER:TOKEN:REF:TEST:LAST leaves the token out of layers LAYER to LAST, the swap being checked at LAYER only (the downstream of one router near tie).
# --supported "CHECK=RATIO" is a bounded floor: the named check passes up to RATIO times its limit.
def vec_orth_at(places):  # like vec_orth, for places in any layer
    def f(layer, tok):
        return [0, 0, 1, 0, 0, 0, 1, 0] if (layer, tok) in places else vec(layer, tok)
    return f


swap0 = exp_swap({(0, 3)})
down = (vec_orth_at({(0, 3), (1, 3)}), swap0, lg_ref)
ex_down = ("--exempt", "0:3:%d:99:1" % experts(0, 3)[0])
rc, fails, out = verdict("down_none", down, BASE, ())
need(rc == 1 and fails == ["layer 0 p1 deviation", "layer 1 p1 deviation"], "without the exemption the token fails in both layers", out)
rc, fails, out = verdict("down_both", down, BASE, ex_down)
need(rc == 0 and not fails and "exempted: layer 1 token 3" in out, "the range leaves the token out of the later layer too", out)
rc, fails, out = verdict("down_only0", down, BASE, ("--exempt", "0:3:%d:99" % experts(0, 3)[0]))
need(rc == 1 and fails == ["layer 1 p1 deviation"], "without a last layer only the swap's own layer is exempted", out)
rc, fails, out = verdict("down_beyond", (vec_orth_at({(0, 3), (1, 3), (2, 3)}), swap0, lg_ref), BASE, ex_down)
need(rc == 1 and fails == ["layer 2 p1 deviation"], "the layer after the last one is judged", out)
rc, fails, out = verdict("down_other", (vec_orth_at({(0, 3), (1, 3), (1, 1)}), swap0, lg_ref), BASE, ex_down)
need(rc == 1 and fails == ["layer 1 p1 deviation"], "another token of a layer in the range still fails", out)
rc, fails, out = verdict("down_noswap", (vec_orth_at({(0, 3), (1, 3)}), experts, lg_ref), BASE, ex_down)
need(rc == 1 and fails == ["layer 0 p1 deviation", "layer 1 p1 deviation"], "without the swap at the first layer nothing is left out in any layer", out)
rc, _, out = verdict("down_bad", down, BASE, ("--exempt", "1:3:4:99:0"))
need(rc == 2, "a last layer before the first is refused (got %d)" % rc, out)
n_cases += 7

rc, fails, out = verdict("sup_none", small, noisy, ("--allow", "layer 1 median deviation=6"))
ratio = None
m = re.search(r"layer 1 p1 deviation +([\d.]+e[+-]\d+) +limit +([\d.]+e[+-]\d+) +FAIL", out)
need(rc == 1 and fails == ["layer 1 p1 deviation"] and m, "the p1 check is the one left failing", out)
ratio = float(m.group(1)) / float(m.group(2))
base = ("--allow", "layer 1 median deviation=6", "--supported")
rc, fails, out = verdict("sup_ok", small, noisy, base + ("layer 1 p1 deviation=%.3f" % (ratio * 1.05),))
need(rc == 0 and not fails and "SUPPORTED floor" in out, "a supported floor above the measured ratio passes and is printed", out)
rc, fails, out = verdict("sup_low", small, noisy, base + ("layer 1 p1 deviation=%.3f" % (ratio * 0.95),))
need(rc == 1 and fails == ["layer 1 p1 deviation"], "a measured value past the floor fails", out)
rc, fails, out = verdict("sup_one", small, noisy, ("--supported", "layer 1 p1 deviation=%.3f" % (ratio * 1.05)))
need(rc == 1 and fails == ["layer 1 median deviation"], "a supported floor covers the named check only", out)
for bad in ("layer 1 p1 deviation=8", "layer 1 p1 deviation=1", "layer 1 p3 deviation=4", "layer 1 routing share <= 1 differing=2"):
    rc, _, out = verdict("sup_bad", small, noisy, ("--supported", bad))
    need(rc == 2, "--supported %r is refused with exit status 2 (got %d)" % (bad, rc), out)
n_cases += 7

print("ref_compare: %d verdict checks, each failing alone" % n_cases)
print("ref_compare: PASS")
