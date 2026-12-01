#!/usr/bin/env python3
"""Builds a hot list (E5.6) from routing traces: profiles/<arch>.hotlist, the experts the cache is filled with at start of an interactive run (--preload-hot).

Usage: make_hotlist.py OUT.hotlist trace.experts [more traces]

Traces: SLUICE_TEST_TRACE_EXPERTS=FILE (an -i session) or --dump-experts FILE, both with SLUICE_TEST_TRACE_MARKS=1 (see tools/sim_hot.py). Per trace, every (layer, expert)
is counted once per decode that routed to it, the counts are scaled to a maximum of 64, the traces are added and the sum is scaled to a maximum of 64 again: no one trace
(a long prompt has more decodes than a short session) outweighs the others. Lines "layer expert count", highest count first; a '# layers N experts M' line says what the list is for.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_hot  # noqa: E402


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    traces = {os.path.basename(p): sim_hot.load(p) for p in paths}
    hot = sim_hot.hot_list(dict(traces, **{"": []}), "")  # every trace counts: hot_list skips only the (empty) trace named ""
    ranked = sorted(hot.items(), key=lambda kv: (-kv[1], kv[0]))
    with open(out, "w") as f:
        f.write(f"# layers {sim_hot.N_LAYER} experts {sim_hot.N_EXPERT}\n")
        f.write("# sluice hot list: the experts most used across code, prose, Italian and maths sessions and 1,314 / 8,192-token prompts; made by tools/make_hotlist.py from %d traces\n" % len(paths))
        for (il, e), c in ranked:
            f.write(f"{il} {e} {c}\n")
    print(f"{out}: {len(ranked)} experts of {sim_hot.N_LAYER * sim_hot.N_EXPERT}, counts {ranked[-1][1]}..{ranked[0][1]}")


main()
