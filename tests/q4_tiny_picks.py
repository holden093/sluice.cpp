#!/usr/bin/env python3
"""The blocks the indexer picks, sluice against the oracle (tests/test_q4_tiny.sh).

usage: q4_tiny_picks.py ORACLE.sel SLUICE.sel LLAMA_PICKS.txt
ORACLE.sel and SLUICE.sel hold, for every sparse (layer, position), int32 layer, position, count and the picked blocks in ascending order (tools/tiny/q4tiny.py and
SLUICE_TEST_DUMP_IDX). LLAMA_PICKS.txt has llama.cpp's own agreement with the oracle on the same pairs, a line for each build (default, without llamafile, without the repacked
kernels): the share of pairs with the same set and the mean overlap (blocks in common / blocks picked), written by tools/tiny/make_tiny.sh; the least counts. The rule is the one of q4_forward_8k (docs/dev/testing.md, "The indexer tests"): sluice's share and mean
overlap must be at least the reference builds' minimum minus 0.005; a flipped block is a near tie of two scores that the arithmetic of each runtime decides. Both sets of pairs must be the same."""
import struct
import sys

MARGIN = 0.005


def read(path):
    b = open(path, "rb").read()
    i, out = 0, {}
    while i < len(b):
        layer, pos, n = struct.unpack_from("<3i", b, i)
        i += 12
        out[(layer, pos)] = frozenset(struct.unpack_from("<%di" % n, b, i))
        i += 4 * n
    return out


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    oracle, mine = read(sys.argv[1]), read(sys.argv[2])
    rows = [[float(x) for x in line.split()] for line in open(sys.argv[3]) if line.strip()]
    ref_share, ref_overlap = min(r[0] for r in rows), min(r[1] for r in rows)  # the least agreeing of llama.cpp's builds with the oracle
    if set(oracle) != set(mine):
        print("FAIL: sluice picks blocks for %d (layer, position) pairs, the oracle for %d (%d in common)" % (len(mine), len(oracle), len(set(oracle) & set(mine))))
        sys.exit(1)
    same = sum(oracle[k] == mine[k] for k in oracle) / len(oracle)
    overlap = sum(len(oracle[k] & mine[k]) / len(oracle[k]) for k in oracle) / len(oracle)
    ok = same >= ref_share - MARGIN and overlap >= ref_overlap - MARGIN
    print("picked blocks over %d pairs: same set %.4f (llama.cpp %.4f), mean overlap %.5f (llama.cpp %.5f): %s" % (len(oracle), same, ref_share, overlap, ref_overlap, "ok" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


main()
