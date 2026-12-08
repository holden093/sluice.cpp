#!/usr/bin/env python3
"""The one exemption of tests/compare_mtp_q4.py (docs/dev/testing.md, "One exempted MTP record"), on synthetic dumps, one row per condition. In every row but the first and the
exact one, all conditions hold except the one the row names, so removing that condition from the script makes the row pass and this test fail.
usage: test_mtp_exempt.py WORK_DIR [compare_mtp_q4.py]   (the second argument is for mutation runs)"""
import array
import os
import subprocess
import sys

V, W, N = 248320, 8192, 12
REC = V + W
work = sys.argv[1]
script = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare_mtp_q4.py")
RULE = "p1314,0,369,579,0.25"


def dump(path, records, perturb=False):
    """N records; record i holds the logits {token: value} of records[i]."""
    a = array.array("f", bytes(4 * REC * N))
    for i, values in enumerate(records):
        for token, value in values.items():
            a[i * REC + token] = value
        a[i * REC + V] = 1.0  # a residual that is not all zeros
    if perturb:  # the noise sample moves logits (so the cosine limits leave room for a flipped near tie) without changing any top token
        a[5 * REC + 7] = 5.0
    with open(path, "wb") as f:
        a.tofile(f)


def trunk(path, top):
    """The trunk's logits of 4 generated tokens, each preferring top."""
    a = array.array("f", bytes(4 * V * 4))
    for t in range(4):
        a[t * V + top] = 1.0
    with open(path, "wb") as f:
        a.tofile(f)


def near_tie(first=369, second=579, margin=0.2, third=None):
    values = {first: 10.0 + margin, second: 10.0}
    if third:  # `second` becomes the third choice
        values[third] = 10.0 + margin - 0.1
    return values


# name, expected exit, changes to the reference (record: logits), what sluice picks instead (record: token), reference file name, sluice's trunk top, rule. sluice's record is the
# reference's with the picked token just above its top, so the logit cosines stay inside their limits and only the top-token checks decide.
ROWS = [
    ("without the rule the flip fails", 1, {}, {0: 579}, "p1314.mtp", 369, None),
    ("the exact record passes", 0, {}, {0: 579}, "p1314.mtp", 369, RULE),
    ("wrong prompt", 1, {}, {0: 579}, "p37.mtp", 369, RULE),
    ("wrong step: the same flip at step 1 of the token", 1, {1: near_tie()}, {1: 579}, "p1314.mtp", 369, RULE),
    ("wrong record index: the same flip at step 0 of the next token", 1, {3: near_tie()}, {3: 579}, "p1314.mtp", 369, RULE),
    ("the reference's top is another token", 1, {0: near_tie(first=370)}, {0: 579}, "p1314.mtp", 369, RULE),
    ("sluice picks another token than the rule's", 1, {0: near_tie(second=777)}, {0: 777}, "p1314.mtp", 369, RULE),
    ("the rule's token is not the reference's runner-up", 1, {0: near_tie(third=777)}, {0: 579}, "p1314.mtp", 369, RULE),
    ("margin of 0.25 or more", 1, {0: near_tie(margin=0.3)}, {0: 579}, "p1314.mtp", 369, RULE),
    ("the trunk's step-0 top changed", 1, {}, {0: 579}, "p1314.mtp", 579, RULE),
    ("a second flip beside the exempted one", 1, {}, {0: 579, 3: 203}, "p1314.mtp", 369, RULE),
]

failed = 0
for number, (what, want, ref_changes, run_picks, ref_name, my_trunk, rule) in enumerate(ROWS):
    d = os.path.join(work, str(number))
    os.makedirs(d, exist_ok=True)
    records = [{100 + i: 10.2, 200 + i: 10.0} for i in range(N)]
    records[0] = near_tie()
    records = [ref_changes.get(i, r) for i, r in enumerate(records)]
    ref, noise, eng = os.path.join(d, ref_name), os.path.join(d, "noise.mtp"), os.path.join(d, "eng.mtp")
    dump(ref, records)
    dump(noise, records, perturb=True)
    dump(eng, [{**r, run_picks[i]: max(r.values()) + 0.001} if i in run_picks else r for i, r in enumerate(records)])
    trunk(os.path.join(d, "ref.logits"), 369)
    trunk(os.path.join(d, "eng.logits"), my_trunk)
    args = ["--exempt", rule, "--trunk", os.path.join(d, "eng.logits"), os.path.join(d, "ref.logits")] if rule else []
    r = subprocess.run([sys.executable, "-I", script, *args, eng, ref, noise], capture_output=True, text=True)
    # a verdict, not a crash, with the four cosine checks passing: the verdict then rests on the top tokens
    cosines = [line for line in r.stdout.splitlines() if "1-cos" in line]
    ok = r.returncode == want and r.stdout.rstrip().endswith("PASS" if want == 0 else "FAIL") and len(cosines) == 4 and all(line.endswith("ok") for line in cosines)
    failed += not ok
    print(("ok  " if ok else "FAIL"), what, "(exit %d)" % r.returncode, "" if ok else (r.stdout + r.stderr).strip().split("\n")[-1])
    for path in (ref, noise, eng):
        os.remove(path)
print("mtp_exempt: PASS" if not failed else "mtp_exempt: %d FAILED" % failed)
sys.exit(1 if failed else 0)
