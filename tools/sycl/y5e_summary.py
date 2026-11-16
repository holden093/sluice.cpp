#!/usr/bin/env python3
"""Y5e: one table row per cell of y5e_paired.py runs. Usage: y5e_summary.py SPEEDDIR   (reads SPEEDDIR/*/runs.jsonl)
Columns: cell, pairs (runs of the new build), generation tok/s median (min-max) of base and new, acceptance of the new build, rounds, prompt tok/s medians, GPU clock
median range, load average (1 min) at start range."""
import glob, json, os, statistics, sys

def med(v): return statistics.median(v) if v else float("nan")

for p in sorted(glob.glob(os.path.join(sys.argv[1], "*", "runs.jsonl"))):
    cell = os.path.basename(os.path.dirname(p))
    if cell.endswith("-cmp"):
        continue
    r = [json.loads(l) for l in open(p)]
    cols = []
    for w in ("base", "new"):
        x = [a for a in r if a["which"] == w and "gen_tok_s" in a]
        cols.append("%s %.2f (%.2f-%.2f) n=%d" % (w, med([a["gen_tok_s"] for a in x]), min([a["gen_tok_s"] for a in x] or [0]), max([a["gen_tok_s"] for a in x] or [0]), len(x)) if x else "%s -" % w)
    n = [a for a in r if a["which"] == "new"]
    acc = "acc %.1f%% %d rounds" % (100 * statistics.mean(a["accepted"] / a["drafted"] for a in n), med([a["rounds"] for a in n])) if n and n[0].get("drafted") else "no drafts"
    pr = " / ".join("%s %.0f" % (w, med([a["prompt_tok_s"] for a in r if a["which"] == w and "prompt_tok_s" in a])) for w in ("base", "new") if any(a["which"] == w for a in r))
    clk = [a["clk_median"] for a in r if "clk_median" in a]
    ld = [float(a["load_start"][0]) for a in r]
    print("%-22s %s | %s | %s | prompt tok/s %s | clock %d-%d MHz | load(1m) %.1f-%.1f | adp1 %s" % (cell, cols[0], cols[1], acc, pr, min(clk), max(clk), min(ld), max(ld), "".join(sorted({a["adp1"] for a in r}))))
