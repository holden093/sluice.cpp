#!/usr/bin/env python3
"""Summarizes OUTDIR/*/runs.jsonl of y5d_paired.py: per cell and build the median, min and max of the generation and prompt tok/s, the paired
differences (new - base within a pair), the median GPU clock and the load average range. Usage: y5d_summary.py OUTDIR"""
import json, os, statistics, sys

def main():
    root = sys.argv[1]
    for cell in sorted(os.listdir(root)):
        p = os.path.join(root, cell, "runs.jsonl")
        if not os.path.exists(p):
            continue
        recs = [json.loads(l) for l in open(p)]
        print("== %s (%d runs, ADP1/online %s)" % (cell, len(recs), sorted({r["adp1"] for r in recs})))
        for w in ("base", "new"):
            rs = [r for r in recs if r["which"] == w and r["rc"] == 0]
            g = [r["gen_tok_s"] for r in rs if "gen_tok_s" in r]
            q = [r["prompt_tok_s"] for r in rs if "prompt_tok_s" in r]
            ld = [float(r["load_start"][0]) for r in rs] + [float(r["load_end"][0]) for r in rs]
            clk = [r["clk_median"] for r in rs if "clk_median" in r]
            reasons = {}
            for r in rs:
                for k, v in r["throttle_reasons"].items():
                    reasons[k] = reasons.get(k, 0) + v
            print("  %-4s gen tok/s median %.2f min %.2f max %.2f | prompt tok/s median %.1f min %.1f max %.1f | load1 %.1f-%.1f | clock median %s MHz | throttle samples %s" %
                  (w, statistics.median(g), min(g), max(g), statistics.median(q), min(q), max(q), min(ld), max(ld), statistics.median(clk), reasons))
        pairs = {}
        for r in recs:
            pairs.setdefault(r["pair"], {})[r["which"]] = r
        dg = [v["new"]["gen_tok_s"] - v["base"]["gen_tok_s"] for v in pairs.values() if "new" in v and "base" in v and "gen_tok_s" in v["new"] and "gen_tok_s" in v["base"]]
        dq = [v["new"]["prompt_tok_s"] / v["base"]["prompt_tok_s"] - 1 for v in pairs.values() if "new" in v and "base" in v and "prompt_tok_s" in v["new"] and "prompt_tok_s" in v["base"]]
        if dg:
            print("  paired gen difference (new - base) tok/s: median %+.2f min %+.2f max %+.2f; paired prompt ratio -1: median %+.1f%% min %+.1f%% max %+.1f%%" %
                  (statistics.median(dg), min(dg), max(dg), 100 * statistics.median(dq), 100 * min(dq), 100 * max(dq)))

main()
