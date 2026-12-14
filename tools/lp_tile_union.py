#!/usr/bin/env python3
"""LP-B12: how much work does a prompt tile that shares one block list (the UNION of its tokens' picks, each token masking the blocks it did not pick) do, against one list a token (TQ = 1)?

usage: lp_tile_union.py REFDUMP_PREFIX K BLOCK [TILE ...]     (needs numpy)
REFDUMP_PREFIX.tensors / .tensors.idx are the llama.cpp reference's dump of the indexer scores (records indexer_score-<layer> [n_pool, tokens]; the 8K prompt of
docs/roadmap/epic-evidence/Q4/oracle/). For every layer and every run of TILE consecutive sparse tokens it takes each token's K best visible blocks (score descending, block id ascending at ties:
the selection of the device) and reports the mean size of the union (blocks), its ratio to K, and the work ratio of the union kernel to the per-token kernel: (tile tokens x union blocks) /
(sum of the tokens' picks) = union / K, because the per-token kernel reads K blocks a token and the tile kernel reads the union for every token of the tile. Also the mean overlap of two
consecutive tokens' picks. Default tiles: 8 16 32 64 128 256."""
import sys

import numpy as np


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    prefix, k, block = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    tiles = [int(a) for a in sys.argv[4:]] or [8, 16, 32, 64, 128, 256]
    recs = []
    for line in open(prefix + ".tensors.idx"):
        f = line.split()
        if f[0].startswith("indexer_score-"):
            recs.append((int(f[0].split("-")[1]), int(f[1]), int(f[2]), int(f[6])))
    dat = open(prefix + ".tensors", "rb")
    picks = {}   # layer -> list of (pos, set)
    next_pos = {}
    for layer, n_pool, n_tok, off in recs:
        dat.seek(off)
        a = np.frombuffer(dat.read(n_pool * n_tok * 4), dtype="<f4").reshape(n_tok, n_pool)
        for t in range(n_tok):
            pos = next_pos.get(layer, 0) + t
            nv = (pos + 1) // block
            if nv <= k:
                continue
            row = a[t, :nv]
            order = np.argsort(-row, kind="stable")[:k]
            picks.setdefault(layer, []).append((pos, frozenset(order.tolist())))
        next_pos[layer] = next_pos.get(layer, 0) + n_tok
    total = sum(len(v) for v in picks.values())
    print("%d layers, %d sparse (layer, position) pairs, K = %d" % (len(picks), total, k))
    ov = []
    for layer, lst in picks.items():
        for (p0, s0), (p1, s1) in zip(lst, lst[1:]):
            if p1 == p0 + 1:
                ov.append(len(s0 & s1) / k)
    print("mean overlap of two consecutive tokens' picks: %.3f (min %.3f)" % (np.mean(ov), np.min(ov)))
    print("%6s %12s %10s %10s" % ("tile", "mean union", "union / K", "tiles"))
    for T in tiles:
        un = []
        for layer, lst in picks.items():
            for i in range(0, len(lst) - T + 1, T):
                run = lst[i:i + T]
                if run[-1][0] - run[0][0] != T - 1:
                    continue
                u = set()
                for _, s in run:
                    u |= s
                un.append(len(u))
        print("%6d %12.1f %10.2f %10d" % (T, np.mean(un), np.mean(un) / k, len(un)))


main()
