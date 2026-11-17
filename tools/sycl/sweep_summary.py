#!/usr/bin/env python3
"""Y5s: prints the sweep table per limit and cache from a results directory (non-root).
Usage: sweep_summary.py RESDIR [--cell CELL]
Columns (median over the unprobed repetitions): tok/s (prompt tok/s for prefill cells, generation tok/s for gen cells and code), W and J/tok of the
PHASE the cell measures (prompt phase for the prefill cells, generation phase for gen1314, gen8k, code; package power of the MSR zone from the
energy_uj counter between the engine's own phase boundaries, load and warm-up excluded), Wrun (whole-process average, load and warm-up included), pkg temp max, GPU clock median (MHz),
RSS max (MiB), and from the probed run of the same limit/cache (gen1314 or long): tick lateness p50/p99 (ms), compile p50 (s), memory-touch p99 (s).
The probe-off lines give the same probes with the engine off, per limit."""
import csv, os, statistics, sys

def load(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []

def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None

def med(rows, k):
    v = [x for x in (f(r.get(k)) for r in rows) if x is not None]
    return statistics.median(v) if v else None

def fmt(v, d=1):
    return "-" if v is None else ("%.*f" % (d, v))

def main():
    res = sys.argv[1]
    only = sys.argv[sys.argv.index("--cell") + 1] if "--cell" in sys.argv else None
    rows = [dict(r, kind="prefill") for r in load(res + "/prefill.csv")] + [dict(r, kind="gen") for r in load(res + "/gen.csv")]
    probed = load(res + "/prefill_probe.csv") + load(res + "/gen_probe.csv")
    off = {r["limit"]: r for r in load(res + "/probe_off.csv")}
    keys = []
    for r in rows:
        k = (r["limit"], r["cache"])
        if k not in keys:
            keys.append(k)
    limits = []
    for l, _ in keys:
        if l not in limits:
            limits.append(l)
    for l in limits:
        o = off.get(l)
        print("\n=== limit %s" % l + ("   [engine off: tick p50/p99 %s/%s ms, compile p50 %s s, touch p50 %s s]" % (
            fmt(f(o["tick_late_ms_p50"]), 2), fmt(f(o["tick_late_ms_p99"]), 2), fmt(f(o["compile_s_p50"]), 2), fmt(f(o["touch_s_p50"]), 2)) if o else ""))
        print("%-7s %-9s %7s %6s %7s %6s %6s %6s %6s | %-s" % ("cache", "cell", "tok/s", "W", "J/tok", "Wrun", "C max", "MHz", "RSS", "probes (tick p50/p99 ms, compile p50 s, touch p99 s)"))
        for lim, cache in [k for k in keys if k[0] == l]:
            for cell in ["long", "longcold", "real8k", "gen1314", "gen8k", "code"]:
                if only and cell != only:
                    continue
                g = [r for r in rows if (r["limit"], r["cache"], r["cell"]) == (lim, cache, cell) and r["rc"] == "0" and r["probe"] == "0"]
                if not g:
                    continue
                metric = "gen_tok_s" if g[0]["kind"] == "gen" else "prompt_tok_s"
                p = [r for r in probed if (r["limit"], r["cache"], r["cell"]) == (lim, cache, cell) and r["rc"] == "0"]
                ptxt = "-"
                if p:
                    ptxt = "%s/%s  %s  %s" % (fmt(med(p, "probe_tick_late_ms_p50"), 2), fmt(med(p, "probe_tick_late_ms_p99"), 2), fmt(med(p, "probe_compile_s_p50"), 2), fmt(med(p, "probe_touch_s_p99"), 2))
                ph = "gen" if g[0]["kind"] == "gen" else "prompt"
                print("%-7s %-9s %7s %6s %7s %6s %6s %6s %6s | %s  (n=%d)" % (cache, cell, fmt(med(g, metric)), fmt(med(g, ph + "_w")), fmt(med(g, "j_tok_" + ph), 2), fmt(med(g, "avg_w_msr")),
                      fmt(med(g, "temp_max_c"), 0), fmt(med(g, "clk_median"), 0), fmt(med(g, "rss_max_mib"), 0), ptxt, len(g)))
    bad = [r for r in rows if r["rc"] != "0"]
    if bad:
        print("\n%d run(s) with a non-zero exit: %s" % (len(bad), ", ".join("%s/%s/%s" % (r["limit"], r["cache"], r["cell"]) for r in bad)))

main()
