#!/usr/bin/env python3
"""LP-B0: tools/sel_compare.py on made-up selections and scores (no model): identical picks, a swap at a near tie, a swap at an exact tie, a swap far from the boundary, a
count that differs, and the verdict rule. usage: test_sel_compare.py <repo>"""
import os
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(sys.argv[1], "tools"))
import sel_compare as S  # noqa: E402

K = 4
fails = []


def check(ok, what):
    if not ok:
        fails.append(what)
        print("FAIL:", what)


def write_sel(path, records):
    with open(path, "wb") as f:
        for layer, pos, blocks in records:
            f.write(struct.pack("<3i", layer, pos, len(blocks)) + struct.pack("<%di" % len(blocks), *sorted(blocks)))


def write_scores(path, rows):
    with open(path, "wb") as f:
        for layer, pos, sc in rows:
            f.write(struct.pack("<3i", layer, pos, len(sc)) + np.asarray(sc, "<f4").tobytes())


d = tempfile.mkdtemp()
base = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5], dtype=np.float32)
rows, a, b = [], [], []
# pos 40: identical picks {0,1,2,3}
rows.append((3, 40, base)); a.append((3, 40, [0, 1, 2, 3])); b.append((3, 40, [0, 1, 2, 3]))
# pos 41: near tie: blocks 3 (6.0) and 4 (5.999999) differ in the picks; the boundary is 6.0
s = base.copy(); s[4] = 5.9999995
rows.append((3, 41, s)); a.append((3, 41, [0, 1, 2, 3])); b.append((3, 41, [0, 1, 2, 4]))
# pos 42: exact tie: blocks 3 and 4 both 6.0, the picks differ
s = base.copy(); s[4] = 6.0
rows.append((3, 42, s)); a.append((3, 42, [0, 1, 2, 3])); b.append((3, 42, [0, 1, 2, 4]))
# pos 43: a far swap: block 8 (1.0) instead of 3 (6.0)
rows.append((3, 43, base)); a.append((3, 43, [0, 1, 2, 3])); b.append((3, 43, [0, 1, 2, 8]))
# pos 44: identical picks but an exact tie sits at the boundary (3 and 4 both 6.0)
s = base.copy(); s[4] = 6.0
rows.append((3, 44, s)); a.append((3, 44, [0, 1, 2, 3])); b.append((3, 44, [0, 1, 2, 3]))
write_sel(d + "/a.sel", a); write_sel(d + "/b.sel", b); write_scores(d + "/a.scores", rows)

r = S.compare(S.load_sel(d + "/a.sel"), S.load_sel(d + "/b.sel"), K, S.load_scores(d + "/a.scores"), None, eps=1e-6)
check(r["pairs"] == 5, "pairs %r" % r["pairs"])
check(r["identical"] == 2, "identical %r" % r["identical"])
check(r["differ"] == 3, "differ %r" % r["differ"])
check(r["exact_tie_diff"] == 1, "a difference at an exact tie: %r" % r["exact_tie_diff"])
check(r["near_tie_diff"] == 1, "a difference at a near tie: %r" % r["near_tie_diff"])
check(r["unexplained"] == 1, "a far swap is unexplained: %r" % r["unexplained"])
check(r["boundary_ties_ref"] == 2, "exact ties at the boundary of the reference's scores: %r" % r["boundary_ties_ref"])
check(abs(r["mean_overlap"] - (4 + 3 + 3 + 3 + 4) / 20.0) < 1e-12, "mean overlap %r" % r["mean_overlap"])
check(abs(r["min_overlap"] - 0.75) < 1e-12, "min overlap %r" % r["min_overlap"])
# --exact: any set that differs fails, even when every difference sits on a tie
ties = S.compare(S.load_sel(d + "/a.sel"), S.load_sel(d + "/b.sel"), K, S.load_scores(d + "/a.scores"), None, eps=1e-6)
only_ties = dict(ties, unexplained=0)
check(S.verdict(only_ties, 0.0, 0.0)[0], "without --exact, differences at ties pass")
check(not S.verdict(only_ties, 0.0, 0.0, exact=True)[0], "with --exact, differences at ties fail")
same = S.compare(S.load_sel(d + "/a.sel"), S.load_sel(d + "/a.sel"), K, None, None)
check(S.verdict(same, 0.0, 0.0, exact=True)[0], "with --exact, identical dumps pass")
# a pair that the other side lacks, or a different count
r2 = S.compare(S.load_sel(d + "/a.sel"), {}, K, None, None, eps=1e-6)
check(r2["missing"] == 5, "positions that the other dump lacks: %r" % r2["missing"])
# --- a count that differs: the other side picked fewer (or more) blocks than the reference; the set difference is judged like any other
write_sel(d + "/c3.sel", [(3, 40, [0, 1, 2]), (3, 41, [1, 2, 3]), (3, 42, [0, 1, 2, 3, 4])])
write_sel(d + "/c4.sel", [(3, 40, [0, 1, 2, 3]), (3, 41, [0, 1, 2, 3]), (3, 42, [0, 1, 2, 3])])
write_scores(d + "/c4.scores", [(3, 40, base), (3, 41, base), (3, 42, base)])
r = S.compare(S.load_sel(d + "/c4.sel"), S.load_sel(d + "/c3.sel"), K, S.load_scores(d + "/c4.scores"), None, eps=1e-6)
check(r["pairs"] == 3 and r["identical"] == 0 and r["differ"] == 3, "counts differ: not identical (a subset is not the same set): %r" % r)
check(abs(r["mean_overlap"] - (3 + 3 + 4) / 12.0) < 1e-12, "counts differ: overlap is common blocks over k, not over the set sizes: %r" % r["mean_overlap"])
check(r["exact_tie_diff"] == 1 and r["unexplained"] == 2 and r["near_tie_diff"] == 0,
      "counts differ: the missing boundary block (pos 40) is a tie; the missing top block (pos 41) and an extra clearly-out block (pos 42) are not: %r" % r)
check(abs(r["min_overlap"] - 0.75) < 1e-12, "counts differ: min overlap %r" % r["min_overlap"])
r = S.compare(S.load_sel(d + "/c4.sel"), S.load_sel(d + "/c3.sel"), K, None, None)
check(r["unexplained"] == 3, "no scores at all: every difference is unexplained, none is waved through: %r" % r["unexplained"])


# --- the near-tie measure is relative to the largest visible score of the row, so a boundary score of 0 does not make every gap infinite
def one(name, sc, pick_b, eps, other=None):
    write_sel(d + "/%s.a.sel" % name, [(3, 60, [0, 1, 2, 3])])
    write_sel(d + "/%s.b.sel" % name, [(3, 60, pick_b)])
    write_scores(d + "/%s.sc" % name, [(3, 60, sc)])
    return S.compare(S.load_sel(d + "/%s.a.sel" % name), S.load_sel(d + "/%s.b.sel" % name), K, S.load_scores(d + "/%s.sc" % name), other, eps=eps)


s = base.copy(); s[4] = 5.99  # boundary 6.0, largest 9.0: gap 0.01 = 1.11e-3 of the largest, 1.67e-3 of the boundary
check(one("n1", s, [0, 1, 2, 4], 1.5e-3)["near_tie_diff"] == 1, "a gap of 1.11e-3 of the largest score is a near tie at eps 1.5e-3 (relative to the largest, not the boundary)")
r = one("n2", s, [0, 1, 2, 4], 1.0e-3)
check(r["unexplained"] == 1 and r["near_tie_diff"] == 0, "a gap of 1.11e-3 of the largest score is unexplained at eps 1e-3: %r" % r)
check(abs(r["max_rel_gap_differ"] - 0.01 / 9.0) < 1e-6, "the reported gap is relative to the largest score: %r" % r["max_rel_gap_differ"])
zero = np.array([9.0, 8.0, 7.0, 0.0, -1e-7, -1.0, -1.0, -1.0], dtype=np.float32)  # boundary 0.0 (every other head relu-ed away)
r = one("n3", zero, [0, 1, 2, 4], 1e-6)
check(r["near_tie_diff"] == 1 and r["unexplained"] == 0, "a boundary score of 0: a gap of 1e-7 is 1.1e-8 of the largest score, a near tie: %r" % r)
r = one("n4", zero, [0, 1, 2, 5], 1e-6)
check(r["unexplained"] == 1, "a boundary score of 0: a gap of 1.0 is not a near tie: %r" % r)

# --- the two score sources: the better explanation of the two wins; a source that lacks the position or cannot judge it is ignored
far = base.copy(); far[4] = 5.0          # block 4 is 1.0 below the boundary: unexplained at eps 1.5e-3
tie = base.copy(); tie[4] = 6.0          # exact tie
near = base.copy(); near[4] = 5.99       # near at eps 1.5e-3


def two(name, ref_sc, oth_sc, eps):
    write_scores(d + "/%s.o.sc" % name, [(3, 60, oth_sc)] if oth_sc is not None else [(3, 61, base)])
    return one(name, ref_sc, [0, 1, 2, 4], eps, other=S.load_scores(d + "/%s.o.sc" % name))


r = two("t1", far, tie, 1.5e-3)
check(r["exact_tie_diff"] == 1 and r["unexplained"] == 0, "reference scores say unexplained, the other side's say exact tie: exact tie wins: %r" % r)
r = two("t2", tie, far, 1.5e-3)
check(r["exact_tie_diff"] == 1 and r["unexplained"] == 0, "reference scores say exact tie, the other side's say unexplained: exact tie wins: %r" % r)
r = two("t3", near, tie, 1.5e-3)
check(r["exact_tie_diff"] == 1 and r["near_tie_diff"] == 0, "near against exact: exact is the better explanation: %r" % r)
r = two("t4", far, near, 1.5e-3)
check(r["near_tie_diff"] == 1 and r["unexplained"] == 0, "unexplained against near: near wins: %r" % r)
r = two("t5", far, far, 1.5e-3)
check(r["unexplained"] == 1, "both unexplained: unexplained: %r" % r)
r = two("t6", near, None, 1.5e-3)
check(r["near_tie_diff"] == 1 and r["unexplained"] == 0, "the other side has no record for the position: the reference's judgement stands: %r" % r)
r = two("t7", far, np.array([9.0, 8.0, 7.0, 6.0], dtype=np.float32), 1.5e-3)
check(r["unexplained"] == 1, "a source with too few blocks to have a boundary (or to hold the swapped block) cannot judge: %r" % r)
# the other side's scores alone (no reference scores): judged by them
write_scores(d + "/t8.o.sc", [(3, 60, tie)])
write_sel(d + "/t8.a.sel", [(3, 60, [0, 1, 2, 3])])
write_sel(d + "/t8.b.sel", [(3, 60, [0, 1, 2, 4])])
r = S.compare(S.load_sel(d + "/t8.a.sel"), S.load_sel(d + "/t8.b.sel"), K, None, S.load_scores(d + "/t8.o.sc"), eps=1e-6)
check(r["exact_tie_diff"] == 1 and r["boundary_ties_ref"] == 0, "scores of the other side only: judged by them, boundary ties of the reference not counted: %r" % r)

# --- the oracle's .npy scores (tools/tiny/longsel.py): float32 [T, n_blocks], row t is valid for blocks < (t + 1) // block
T, NB, BLK = 64, 16, 4
for layer in (3, 7):
    m = np.full((T, NB), 100.0, dtype=np.float32)   # the invisible columns hold a huge value that must never be seen
    for t in range(T):
        nv = (t + 1) // BLK
        m[t, :nv] = np.arange(nv, 0, -1, dtype=np.float32) * (1.0 + layer)
    np.save(d + "/o.scores.L%d.npy" % layer, m)
npy = S.load_scores(d + "/o.scores", BLK)
for t in range(40, 49):
    sc = npy.get((3, t))
    nv = (t + 1) // BLK
    check(sc is not None and len(sc) == nv, "npy row %d: %d visible blocks, got %r" % (t, nv, None if sc is None else len(sc)))
    check(sc is not None and len(sc) == nv and float(np.max(sc)) == float(nv) * 4.0, "npy row %d: the invisible 100.0 columns are not visible" % t)
check(npy.get((7, 43)) is not None and float(npy.get((7, 43))[0]) == 11.0 * 8.0, "npy layer 7 row 43 comes from its own file")
check(npy.get((5, 43)) is None, "npy: a layer with no file has no scores")
check(npy.get((3, T)) is None and npy.get((3, T + 10)) is None, "npy: a position past the rows has no scores")
check(npy.get((3, 0)) is not None and len(npy.get((3, 0))) == 0, "npy: position 0 sees no block yet")
# end to end through compare(): at position 43 the row has 11 visible blocks, scores 44, 40, ..., 4; block 10 (4.0) is far below the 8th (block 7, 16.0)
write_sel(d + "/np.a.sel", [(3, 43, [0, 1, 2, 3, 4, 5, 6, 7])])
write_sel(d + "/np.b.sel", [(3, 43, [0, 1, 2, 3, 4, 5, 6, 10])])
r = S.compare(S.load_sel(d + "/np.a.sel"), S.load_sel(d + "/np.b.sel"), 8, npy, None, eps=1e-6)
check(r["differ"] == 1 and r["unexplained"] == 1, "npy end to end: block 10 is visible at position 43 and is far from the boundary: %r" % r)
write_sel(d + "/np2.a.sel", [(3, 43, [0, 1, 2, 3, 4, 5, 6, 7])])
write_sel(d + "/np2.b.sel", [(3, 43, [0, 1, 2, 3, 4, 5, 6, 8])])
r = S.compare(S.load_sel(d + "/np2.a.sel"), S.load_sel(d + "/np2.b.sel"), 8, npy, None, eps=0.3)
check(r["differ"] == 1 and r["near_tie_diff"] == 1, "npy end to end: blocks 7 and 8 differ by 4.0 on a largest score of 44.0 (9%%): a near tie at eps 0.3: %r" % r)

# the verdict rule: the mean overlap not below the reference noise minus a margin, and no unexplained difference
check(S.verdict(r, noise_mean_overlap=0.9, margin=0.02)[0] is False, "a far swap fails the verdict")
ok = {"pairs": 10, "identical": 8, "differ": 2, "exact_tie_diff": 1, "near_tie_diff": 1, "unexplained": 0, "mean_overlap": 0.95, "min_overlap": 0.75, "missing": 0}
check(S.verdict(ok, noise_mean_overlap=0.95, margin=0.02)[0] is True, "tie-explained differences pass")
check(S.verdict(dict(ok, mean_overlap=0.90), noise_mean_overlap=0.95, margin=0.02)[0] is False, "an overlap below the noise minus the margin fails")
check(S.verdict(dict(ok, unexplained=1), noise_mean_overlap=0.95, margin=0.02)[0] is False, "an unexplained difference fails even with a good overlap")
check(S.verdict(dict(ok, missing=1), noise_mean_overlap=0.95, margin=0.02)[0] is False, "a missing position fails")
print("%d failures" % len(fails))
sys.exit(1 if fails else 0)
