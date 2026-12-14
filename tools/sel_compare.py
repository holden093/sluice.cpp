#!/usr/bin/env python3
"""LP-B0: the selection comparison of the indexer's top-k (the R9-style harness for the GPU step B1): two dumps of the picked blocks of every sparse (layer, position),
as SLUICE_TEST_DUMP_IDX writes them (int32 layer, position, count, the blocks) or the oracle's `.sel`, compared per position.

usage: sel_compare.py REF.sel OTHER.sel [--ref-scores S] [--other-scores S] [--k 8] [--eps 1e-5] [--block 4] [--noise-mean-overlap X --margin M] [--exact] [--json F]
  S is a file of score records (SLUICE_TEST_DUMP_IDX_SCORES: int32 layer, position, number of visible blocks, the float32 scores) or the prefix of the oracle's
  `.scores.L<layer>.npy` files (tools/tiny/longsel.py: float32 [T, n_blocks], row t valid for blocks < (t + 1) // block).

Per pair (layer, position) of REF:
  overlap     |A and B| / k
  identical   the same set
  A difference is explained by the scores (those of REF, else of OTHER; the better explanation of the two when both are given) when every block of the symmetric difference
  sits on the boundary: with thr the k-th largest visible score, `exact tie` if its score equals thr exactly (a float tie: the sets can differ by the tie rule alone),
  `near tie` if it is within eps of thr (relative to the LARGEST visible score of the row), else `unexplained` (a block that is clearly in or out was swapped: a bug, not noise).
  boundary_ties_ref   the pairs where the k-th and (k+1)-th largest visible scores of REF are exactly equal (whatever the picks)
verdict(result, noise_mean_overlap, margin): passes when no position is missing, no difference is unexplained and the mean overlap is not below the noise (the overlap of the
two reference implementations of the same step, for instance the oracle against sluice's CPU) minus the margin. With --exact (two implementations of the same tie rule: sluice's CPU
against its GPU) every set must also be identical. The rule and its evidence: docs/roadmap/epic-evidence/Q4/longprompt/b0/."""
import argparse
import glob
import json
import os
import re
import struct
import sys

import numpy as np


def load_sel(path):
    """(layer, position) -> numpy array of the picked blocks"""
    data = open(path, "rb").read()
    out, i = {}, 0
    while i < len(data):
        layer, pos, n = struct.unpack_from("<3i", data, i)
        i += 12
        out[(layer, pos)] = np.frombuffer(data, dtype="<i4", count=n, offset=i).copy()
        i += 4 * n
    return out


class _NpyScores:
    def __init__(self, prefix, block):
        self.rows = {}
        self.block = block
        for p in glob.glob(prefix + ".L*.npy"):
            self.rows[int(re.search(r"\.L(\d+)\.npy$", p).group(1))] = np.load(p, mmap_mode="r")

    def get(self, key):
        layer, pos = key
        if layer not in self.rows or pos >= self.rows[layer].shape[0]:
            return None
        return np.asarray(self.rows[layer][pos, :(pos + 1) // self.block], dtype=np.float32)


class _RecScores:
    def __init__(self, path):
        data = open(path, "rb").read()
        self.d, i = {}, 0
        while i < len(data):
            layer, pos, nv = struct.unpack_from("<3i", data, i)
            i += 12
            self.d[(layer, pos)] = np.frombuffer(data, dtype="<f4", count=nv, offset=i).copy()
            i += 4 * nv

    def get(self, key):
        return self.d.get(key)


def load_scores(path, block=4):
    if path is None:
        return None
    if os.path.isfile(path):
        return _RecScores(path)
    return _NpyScores(path, block)


def _boundary(sc, k):
    """the k-th and (k+1)-th largest of the visible scores, or None when there are not k + 1"""
    if sc is None or len(sc) <= k:
        return None
    top = np.partition(sc, len(sc) - k - 1)[len(sc) - k - 1:]
    top.sort()
    return float(top[1]), float(top[0])  # k-th largest, (k+1)-th largest


def _explain(diff_blocks, sc, k, eps):
    """'exact', 'near' or 'unexplained' for the blocks of a difference, by the scores sc; None if they cannot judge"""
    b = _boundary(sc, k)
    if b is None:
        return None
    thr = b[0]
    gaps = [abs(float(sc[x]) - thr) for x in diff_blocks if x < len(sc)]
    if len(gaps) != len(diff_blocks):
        return None
    if all(g == 0.0 for g in gaps):
        return "exact", 0.0
    rel = max(gaps) / max(abs(float(np.max(sc))), 1e-30)  # relative to the largest score of the row: the k-th can be 0 (every score under it relu-ed away)
    return ("near" if rel <= eps else "unexplained"), rel


def compare(ref, other, k, ref_scores, other_scores, eps=1e-5):
    r = {"pairs": 0, "identical": 0, "differ": 0, "exact_tie_diff": 0, "near_tie_diff": 0, "unexplained": 0, "missing": 0, "boundary_ties_ref": 0,
         "mean_overlap": 0.0, "min_overlap": 1.0, "max_rel_gap_differ": 0.0, "differ_rel_gaps": []}
    total = 0.0
    for key in sorted(ref):
        a = ref[key]
        r["pairs"] += 1
        if ref_scores is not None:
            sc = ref_scores.get(key)
            bd = _boundary(sc, k) if sc is not None else None
            if bd is not None and bd[0] == bd[1]:
                r["boundary_ties_ref"] += 1
        if key not in other:
            r["missing"] += 1
            r["min_overlap"] = 0.0
            continue
        b = other[key]
        sa, sb = set(a.tolist()), set(b.tolist())
        ov = len(sa & sb) / float(k)
        total += ov
        r["min_overlap"] = min(r["min_overlap"], ov)
        if sa == sb:
            r["identical"] += 1
            continue
        r["differ"] += 1
        diff = sorted(sa ^ sb)
        verdicts = []
        for src in (ref_scores, other_scores):
            if src is None:
                continue
            sc = src.get(key)
            if sc is not None:
                e = _explain(diff, sc, k, eps)
                if e:
                    verdicts.append(e)
        order = {"exact": 0, "near": 1, "unexplained": 2}
        best = min(verdicts, key=lambda v: order[v[0]]) if verdicts else ("unexplained", float("inf"))
        if best[0] == "exact":
            r["exact_tie_diff"] += 1
        elif best[0] == "near":
            r["near_tie_diff"] += 1
        else:
            r["unexplained"] += 1
        if best[1] != float("inf"):
            r["differ_rel_gaps"].append(best[1])
            r["max_rel_gap_differ"] = max(r["max_rel_gap_differ"], best[1])
    done = r["pairs"] - r["missing"]
    r["mean_overlap"] = total / done / 1.0 if done else 0.0
    if not r["pairs"]:
        r["min_overlap"] = 0.0
    return r


def verdict(r, noise_mean_overlap, margin, exact=False):
    """(passed, why)"""
    if r["missing"]:
        return False, "%d positions missing from the other dump" % r["missing"]
    if exact and r["differ"]:
        return False, "%d pairs differ and the two sides must be identical" % r["differ"]
    if r["unexplained"]:
        return False, "%d differences are not explained by a tie at the boundary" % r["unexplained"]
    if r["mean_overlap"] < noise_mean_overlap - margin:
        return False, "mean overlap %.4f is below the noise %.4f minus the margin %.4f" % (r["mean_overlap"], noise_mean_overlap, margin)
    return True, "mean overlap %.4f, %d of %d pairs differ, all at the boundary" % (r["mean_overlap"], r["differ"], r["pairs"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("other")
    ap.add_argument("--ref-scores")
    ap.add_argument("--other-scores")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--noise-mean-overlap", type=float)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    r = compare(load_sel(a.ref), load_sel(a.other), a.k, load_scores(a.ref_scores, a.block), load_scores(a.other_scores, a.block), a.eps)
    gaps = r.pop("differ_rel_gaps")
    print("pairs %d  identical %d (%.4f)  differ %d: exact tie %d, near tie %d, unexplained %d  missing %d  mean overlap %.5f  min overlap %.3f  boundary exact ties (ref) %d  max rel gap of a difference %.3g" % (
        r["pairs"], r["identical"], r["identical"] / max(r["pairs"], 1), r["differ"], r["exact_tie_diff"], r["near_tie_diff"], r["unexplained"], r["missing"],
        r["mean_overlap"], r["min_overlap"], r["boundary_ties_ref"], r["max_rel_gap_differ"]))
    if a.json:
        json.dump(dict(r, rel_gaps=gaps), open(a.json, "w"))
    if a.noise_mean_overlap is not None or a.exact:
        ok, why = verdict(r, a.noise_mean_overlap or 0.0, a.margin, a.exact)
        print("verdict:", "PASS" if ok else "FAIL", "-", why)
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
