#!/usr/bin/env python3
"""Q4.12k-a: the stub run (test first), one mutant per type of src/sycl/qdecode.h, round 2's mutants of the dpas scheme (the one-dpas shortcut for the per-16 types,
a wrong mask) and of every grid table of src/tables.c (one wrong row each), plus the previous golden set (no cover blocks) against the table mutants. Each runs on a
disposable copy in EV/mut/, compiled with the test's own flags, and must make test_qdecode fail. The copy is deleted after its log is saved.
usage: qdecode_mutants.py REPO EV [OLD_GOLDEN.bin]   (with OLD_GOLDEN the table mutants are also run against that file and reported as "survives" or "caught")"""
import os, re, shutil, subprocess, sys
repo, ev = sys.argv[1], sys.argv[2]
old_golden = sys.argv[3] if len(sys.argv) > 3 else None
hdr = open(f"{repo}/src/sycl/qdecode.h").read()
tab = open(f"{repo}/src/tables.c").read()
M = {
 "Q4_K": ("m = (sc[s + 4] >> 4) | ((sc[s] >> 6) << 4);", "m = (sc[s + 4] >> 3) | ((sc[s] >> 6) << 4);"),
 "IQ3_S": ("o->q[8 * l + 4 + j] = (int8_t)((sg[l] >> (j + 4)) & 1 ? -v2 : v2);", "o->q[8 * l + 4 + j] = (int8_t)v2;"),
 "IQ3_XXS": ("const int sg = t->ksigns[(aux >> (7 * l)) & 127u];", "const int sg = t->ksigns[(aux >> (6 * l)) & 127u];"),
 "IQ2_XXS": ("t->iq2xxs[(a0 >> (8 * l)) & 255u]", "t->iq2xxs[(a0 >> (8 * l)) & 127u]"),
 "IQ2_XS": ("o->isc[1] = (int16_t)(2 * (sc >> 4) + 1);\n    o->dscale = qd_f16(qd_rd16(b)) * 0.125f;\n    qd_zero_min(o);\n}\n\n// IQ2_S", "o->isc[1] = (int16_t)(2 * (sc >> 4));\n    o->dscale = qd_f16(qd_rd16(b)) * 0.125f;\n    qd_zero_min(o);\n}\n\n// IQ2_S"),
 "IQ2_S": ("(((int)qh[s] << (8 - 2 * l)) & 0x300)", "(((int)qh[s] << (8 - 2 * l)) & 0x100)"),
 "IQ1_S": ("(qh & 0x8000u) != 0, o->q + 8 * l);", "(qh & 0x4000u) != 0, o->q + 8 * l);"),
 "IQ1_M": ("qd_iq1_group(t->iq1s[i3], (qh[1] & 0x80) != 0, o->q + 24);", "qd_iq1_group(t->iq1s[i3], (qh[1] & 0x40) != 0, o->q + 24);"),
 # round 2: the dpas scheme
 "dpas_one_for_split": ("return type == QD_IQ2_XS || type == QD_IQ2_S || type == QD_IQ1_M;", "return 0;"),
 "dpas_one_for_IQ2_S": ("return type == QD_IQ2_XS || type == QD_IQ2_S || type == QD_IQ1_M;", "return type == QD_IQ2_XS || type == QD_IQ1_M;"),
 "dpas_one_for_IQ1_M": ("return type == QD_IQ2_XS || type == QD_IQ2_S || type == QD_IQ1_M;", "return type == QD_IQ2_XS || type == QD_IQ2_S;"),
 "dpas_mask_wrong": ("am[i] = (i >> 4) == h ? a[i] : (int8_t)0;", "am[i] = (i >> 4) == 0 ? a[i] : (int8_t)0;"),
 "dpas_mask_off_by_one": ("am[i] = (i >> 4) == h ? a[i] : (int8_t)0;", "am[i] = ((i + 1) >> 4) == h ? a[i] : (int8_t)0;"),
}
def table_rows(name):
    m = re.search(r"const (uint\d+_t) " + name + r"\[(\d+)\] = \{(.*?)\};", tab, re.S)
    return m
TABLES = {"iq2xxs_grid": 100, "iq2xs_grid": 400, "iq2s_grid": 700, "iq1s_grid": 1500, "iq3xxs_grid": 200, "iq3s_grid": 300, "ksigns_iq2xs": 77}
def mut_table(name, idx):
    m = table_rows(name)
    body = m.group(3)
    toks = list(re.finditer(r"0x[0-9a-fA-F]+|\d+", body))
    t = toks[idx]
    v = t.group(0)
    nv = str(int(v) ^ 1) if not v.startswith("0x") else "0x" + format(int(toks[(idx + 1) % len(toks)].group(0), 16) if toks[(idx + 1) % len(toks)].group(0) != v else 0, "0%dx" % len(v[2:]))
    nbody = body[:t.start()] + nv + body[t.end():]
    return tab[:m.start(3)] + nbody + tab[m.end(3):]
def run(name, text, tables_text=None, golden=None, tag=""):
    d = f"{ev}/mut/{name}{tag}"
    os.makedirs(f"{d}/sycl", exist_ok=True)
    open(f"{d}/sycl/qdecode.h", "w").write(text)
    tc = f"{repo}/src/tables.c"
    if tables_text is not None:
        open(f"{d}/tables.c", "w").write(tables_text)
        tc = f"{d}/tables.c"
    exe = f"{d}/test"
    cc = subprocess.run(["gcc", "-O3", "-march=native", "-ffp-contract=off", f"-I{d}", f"-I{repo}/src", f"-I{repo}/tests", "-o", exe, f"{repo}/tests/test_qdecode.c", tc, f"{repo}/src/quant_iq1s.c", "-lm"], capture_output=True, text=True)
    out = cc.stdout + cc.stderr
    if cc.returncode:
        rc = -1
    else:
        r = subprocess.run([exe, golden or f"{repo}/tests/data/qdecode_blocks.bin"], capture_output=True, text=True)
        out += r.stdout + r.stderr
        rc = r.returncode
    open(f"{ev}/mutant-{name}{tag}.log", "w").write(out + f"exit code {rc}\n")
    shutil.rmtree(d)
    return rc, out
results = {}
# the stub: every decoder returns zeros
stub = re.sub(r"switch \(type\) \{\n        case QD_Q4_K: qd_decode_q4_k.*?        default:", "switch (type) {\n        default:", hdr, flags=re.S)
assert stub != hdr
results["stub"] = run("stub", stub)
for name, (a, b) in M.items():
    assert hdr.count(a) == 1, (name, hdr.count(a))
    results[name] = run(name, hdr.replace(a, b))
for name, idx in TABLES.items():
    results["table_" + name] = run("table_" + name, hdr, mut_table(name, idx))
    if old_golden:
        results["table_" + name + "_OLDGOLDEN"] = run("table_" + name, hdr, mut_table(name, idx), old_golden, "_oldgolden")
shutil.rmtree(f"{ev}/mut", ignore_errors=True)
ok = True
for k, (rc, out) in results.items():
    first = next((l for l in out.splitlines() if l.startswith("FAIL")), "(no FAIL line)")
    print(f"{k:28s} exit {rc}  {first[:110]}")
    if rc == 0 and not k.endswith("_OLDGOLDEN"):
        ok = False
sys.exit(0 if ok else 1)
