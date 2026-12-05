#!/usr/bin/env python3
"""Writes PREFIX.layers.idx for a sluice --dump-layers file of a qwen4exp run, the file ref_compare needs next to the dump.

usage: q4_layers_idx.py PREFIX N_LAYER N_EMBD CALLS
CALLS is the decode calls in order as TOKENS[:OUTPUT_ROWS] separated by commas (e.g. 37,1,1: a 37-token prompt, then two single-token decodes). Every call
writes one record per layer, `l_last-L N_EMBD STREAMS TOKENS 1`; the last layer keeps the output rows only (the reference's graph crops the rest, and so does
sluice). The size of the dump must match the calls exactly, else the script fails."""
import os
import sys


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    prefix, n_layer, n_embd, calls = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    streams = 4
    lines, total = [], 0
    for call in calls.split(","):
        toks, _, out = call.partition(":")
        toks = int(toks)
        out = int(out) if out else 1
        for il in range(n_layer):
            rows = out if il == n_layer - 1 else toks
            lines.append("l_last-%d %d %d %d 1" % (il, n_embd, streams, rows))
            total += rows * streams * n_embd * 4
    size = os.path.getsize(prefix + ".layers")
    if size != total:
        sys.exit("the dump has %d bytes, the calls %s need %d" % (size, calls, total))
    with open(prefix + ".layers.idx", "w") as f:
        f.write("\n".join(lines) + "\n")


main()
