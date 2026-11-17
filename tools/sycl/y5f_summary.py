#!/usr/bin/env python3
"""Y5f: summary of tools/sycl/y5f_paired.py runs. Usage: y5f_summary.py SPEEDDIR   (cell directories with runs.jsonl). Per cell: medians of base (HEAD f088d76) and new, the per-pair differences, and the
pairs split by the GPU clock median (both runs of a pair at 1,950 MHz) and the load average at the start of the pair's runs (1 minute, below / at or above 10)."""
import json, os, statistics, sys

def med(v):
    return statistics.median(v) if v else float("nan")

for cell in sorted(os.listdir(sys.argv[1])):
    f = os.path.join(sys.argv[1], cell, "runs.jsonl")
    if not os.path.exists(f):
        continue
    recs = [json.loads(l) for l in open(f)]
    pairs = {}
    for r in recs:
        pairs.setdefault(r["pair"], {})[r["which"]] = r
    print("== %s (%d pairs)" % (cell, len(pairs)))
    for key, unit in (("gen_tok_s", "generation tok/s"), ("prompt_tok_s", "prompt tok/s")):
        b = [p["base"][key] for p in pairs.values() if "base" in p and key in p["base"]]
        n = [p["new"][key] for p in pairs.values() if "new" in p and key in p["new"]]
        d = [p["new"][key] - p["base"][key] for p in pairs.values() if "base" in p and "new" in p and key in p["base"] and key in p["new"]]
        print("  %-18s base median %.2f, new median %.2f, per-pair difference median %+.2f (min %+.2f max %+.2f; new faster in %d of %d)" % (unit, med(b), med(n), med(d), min(d), max(d), sum(x > 0 for x in d), len(d)))
        for name, sel in (("clock 1950 both", lambda p: p["base"].get("clk_median") == 1950 and p["new"].get("clk_median") == 1950),
                          ("clock not 1950 in a run", lambda p: not (p["base"].get("clk_median") == 1950 and p["new"].get("clk_median") == 1950)),
                          ("load < 10", lambda p: float(p["base"]["load_start"][0]) < 10 and float(p["new"]["load_start"][0]) < 10),
                          ("load >= 10", lambda p: float(p["base"]["load_start"][0]) >= 10 or float(p["new"]["load_start"][0]) >= 10)):
            ps = [p for p in pairs.values() if "base" in p and "new" in p and key in p["base"] and key in p["new"] and sel(p)]
            if ps:
                print("      %-24s %d pairs: base median %.2f, new median %.2f, difference median %+.2f" % (name, len(ps), med([p["base"][key] for p in ps]), med([p["new"][key] for p in ps]), med([p["new"][key] - p["base"][key] for p in ps])))
