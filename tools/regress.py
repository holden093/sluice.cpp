#!/usr/bin/env python3
"""Quick speed-regression check (about 5 minutes, GPU path).

Usage: python3 -I tools/regress.py [--reps N] [--force] [--write-ref] [--ref FILE] [--no-memwatch]
Run it inside the model lock and a capped scope (docs/runbook.md section 9). Settings are the
sweep's cells (tools/sycl/sweep_cell.py): -c 131072 -b 2048, --cache-mib 8192, --draft-max 0,
greedy, 128 generated tokens, warm (--warm-tokens 1442 on the 1,314-token prompt, 8320 on the
real 8K ids). Each run gives two numbers, so two settings give four metrics:
  prefill_1314 (warm prompt tok/s), gen_1314 (generation after it),
  prefill_real8k, gen_8k.
The settings alternate (tools/bench.py run_matrix), >= 3 reps. Verdict per metric:
  PASS  no drop beyond half the band, WARN a drop between half the band and the band,
  FAIL  a drop beyond the band. The band is the largest of the documented noise rule
        (15% prefill, 6% generation, docs/runbook.md section 11) and the relative range
        (max-min)/median of this run's reps and of the reference's reps.
With SLUICE_BASE=<binary> every setting also runs with that binary and the verdict compares the
two (paired: the same drift hits both); the stored reference is then only printed.
--write-ref stores the medians, ranges and the conditions (commit, settings, power, load,
temperature, AC state, date) in tools/regress_ref.json. Every run is watched by tools/memwatch.py (kills it when
MemAvailable stays below 3 GiB; --no-memwatch turns that off). Exit 0 unless a metric FAILs (exit 1);
exit 2: not started (load > 2 without --force, missing file, power)."""
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import bench  # noqa: E402

REF_FILE = os.path.join(HERE, "regress_ref.json")
REAL8K_SHA = "32524210452794ab2a891a38738553900464f4d87b160e9caf7716a884637dd3"
MAX_LOAD = 2.0
FLOOR = {"prefill": 0.15, "gen": 0.06}  # the documented noise rule (results.md Y5s, runbook section 11)
# metric -> (setting label, bench.parse key, kind)
METRICS = {
    "prefill_1314": ("long", "prompt_tps", "prefill"),
    "gen_1314": ("long", "gen_tps", "gen"),
    "prefill_real8k": ("real8k", "prompt_tps", "prefill"),
    "gen_8k": ("real8k", "gen_tps", "gen"),
}


def rd(path):
    try:
        return open(path).read().strip()
    except OSError:
        return None


def power_state():
    """PL1/PL2 in watts of both RAPL zones (read only), AC state, battery."""
    d = {}
    for key, zone in (("msr", "intel-rapl:0"), ("mmio", "intel-rapl-mmio:0")):
        for name, c in (("pl1", 0), ("pl2", 1)):
            v = rd(f"/sys/class/powercap/{zone}/constraint_{c}_power_limit_uw")
            d[f"{name}_{key}_w"] = int(v) // 1000000 if v and v.isdigit() else None
    d["ac_online"] = bench.ac_online()
    d["battery"] = f"{bench.battery()}% {bench.battery_status()}"
    return d


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def real8k_status():
    """(path, 'ok' | 'missing' | 'differs'). The ids file is not in git."""
    path = os.path.join(REPO, bench.REAL8K)
    if not os.path.exists(path):
        return path, "missing"
    return path, "ok" if sha256(path) == REAL8K_SHA else "differs"


REAL8K_HELP = """build/igpu/real8k.ids is missing. It is not in git: 8,192 real token ids (a prompt made of the
README, plan, results and model.c text of Phase 9), sha256 %s. Restore it from a backup of
build/igpu. If it is lost: tokenize a real text of at least 8,192 tokens with
  build/sluice -m MODEL -f TEXT --dump-tokens build/igpu/real8k.full.ids
keep the first 8,192 ids (head -n 8192) as build/igpu/real8k.ids, and rewrite the reference with
--write-ref (numbers from a different prompt are not comparable to the old reference).""" % REAL8K_SHA


def settings(real8k):
    extra = ["--draft-max", 0]
    out = [("long", bench.engine_cmd("long", 128, 8192, 131072, 2048, ["--warm-tokens", 1442] + extra, True), None)]
    if real8k:
        out.append(("real8k", bench.engine_cmd(real8k, 128, 8192, 131072, 2048, ["--warm-tokens", 8320] + extra, True), None))
    return out


def summarize_metric(rows):
    vals = [r for r in rows]
    med = statistics.median(vals)
    return {"median": round(med, 3), "min": round(min(vals), 3), "max": round(max(vals), 3), "n": len(vals),
            "values": [round(v, 3) for v in vals]}


def band_of(kind, *stats):
    """Largest of the documented floor and the relative ranges of the given {median,min,max} dicts."""
    b = FLOOR[kind]
    for s in stats:
        if s and s["median"] > 0:
            b = max(b, (s["max"] - s["min"]) / s["median"])
    return b


def verdict(kind, cur, other):
    """Compares cur with other (reference or base): (word, relative change, band)."""
    delta = cur["median"] / other["median"] - 1
    band = band_of(kind, cur, other)
    if delta <= -band:
        return "FAIL", delta, band
    if delta <= -band / 2:
        return "WARN", delta, band
    return ("PASS (faster)" if delta >= band else "PASS"), delta, band


PL_TOL_W = 1  # a power limit within this many watts of the reference's counts as equal


def effective_pl(power):
    """(PL1, PL2) in watts from a power_state() dict: the lower of the two zones, None when unreadable."""
    out = []
    for n in ("pl1", "pl2"):
        vals = [power.get(f"{n}_{z}_w") for z in ("msr", "mmio") if power.get(f"{n}_{z}_w") is not None]
        out.append(min(vals) if vals else None)
    return tuple(out)


def power_check(ref_pl, run_readings):
    """ref_pl: (PL1, PL2) of the reference. run_readings: list of (PL1, PL2) read before and after every measured run.
    Returns (None, '') when the limits are equal within PL_TOL_W and constant during the run, else ('differs' | 'changed', text)."""
    for i, name in enumerate(("PL1", "PL2")):
        seen = [r[i] for r in run_readings if r[i] is not None]
        if not seen:
            continue
        if max(seen) - min(seen) > PL_TOL_W:
            return "changed", f"power limit changed during the run: {name} {min(seen)}-{max(seen)} W"
        if ref_pl[i] is not None and abs(statistics.median(seen) - ref_pl[i]) > PL_TOL_W:
            return "differs", f"power limit differs: ref {name} {ref_pl[i]} W, run {name} {statistics.median(seen):g} W"
    return None, ""


def power_word(word, why):
    """A would-be FAIL under a different or changing power limit is a WARN, not a regression verdict."""
    if why and word.startswith("FAIL"):
        return "WARN (%s; not a regression verdict)" % why + word[len("FAIL"):]
    return word


def pl_readings(rows):
    """The (PL1, PL2) read before each run followed by those read after each run, from the run records."""
    return [(r["pl1_before_w"], r["pl2_before_w"]) for r in rows] + [(r["pl1_after_w"], r["pl2_after_w"]) for r in rows]


def main():
    argv = sys.argv[1:]
    reps = int(argv[argv.index("--reps") + 1]) if "--reps" in argv else 3
    ref_path = argv[argv.index("--ref") + 1] if "--ref" in argv else REF_FILE
    force, write_ref = "--force" in argv, "--write-ref" in argv
    if "--no-memwatch" in argv:
        os.environ["BENCH_MEMWATCH"] = "0"  # read by tools/bench.py run_one
    if reps < 3:
        print("regress: --reps must be at least 3", file=sys.stderr)
        return 2
    base = os.environ.get("SLUICE_BASE", "")
    load = os.getloadavg()[0]
    if load > MAX_LOAD:
        top = subprocess.run(["ps", "-eo", "pcpu,args", "--sort=-pcpu"], capture_output=True, text=True).stdout.splitlines()[1:4]
        msg = f"load average {load:.1f} > {MAX_LOAD:g} before start; heaviest: " + " | ".join(l.strip()[:80] for l in top)
        if not force:
            print(f"regress: refused: {msg}\nwait for a quiet machine (--force runs anyway and marks the result loaded; a reference written that way says so)", file=sys.stderr)
            return 2
        print(f"regress: WARNING: {msg}; the verdicts are marked loaded", file=sys.stderr)
    r8_path, r8 = real8k_status()
    if r8 == "missing":
        print("regress: " + REAL8K_HELP, file=sys.stderr)
        if write_ref:
            return 2
        print("regress: running the 1,314-token metrics only (real 8K metrics SKIPPED)", file=sys.stderr)
    elif r8 == "differs":
        print(f"regress: WARNING: {bench.REAL8K} differs from the reference ids (sha256 {REAL8K_SHA[:12]}...); the real 8K numbers are not comparable to the stored reference", file=sys.stderr)
    for path in (bench.SLUICE, base):
        if path and not os.path.exists(path):
            print(f"regress: no such binary: {path}", file=sys.stderr)
            return 2
    ref = json.load(open(ref_path)) if os.path.exists(ref_path) else None
    power_before = power_state()
    t0 = time.time()
    results = bench.run_matrix("regress", settings(bench.REAL8K if r8 != "missing" else None), reps,
                               ["prompt_tps", "gen_tps", "first_token", "rss"])
    wall = time.time() - t0
    cur, basem = {}, {}
    for name, (label, key, kind) in METRICS.items():
        if label in results:
            cur[name] = summarize_metric([r[key] for r in results[label]])
        if label + " (base)" in results:
            basem[name] = summarize_metric([r[key] for r in results[label + " (base)"]])
    rows = [r for rs in results.values() for r in rs if not r["label"].endswith("(base)")]
    readings = pl_readings(rows)
    cond = {
        "pl_readings_w": readings,
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "commit": subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "dirty": bool(subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()),
        "binary_sha256": sha256(bench.SLUICE), "model": bench.MODEL, "real8k_sha256": REAL8K_SHA if r8 == "ok" else None,
        "settings": "-c 131072 -b 2048 --cache-mib 8192 --draft-max 0 --temp 0 --ignore-eos -n 128, warm 1442 / 8320 tokens, GPU path",
        "reps": reps, "power_before": power_before, "power_after": power_state(),
        "load_start": round(load, 2), "load_per_run": [round(r["load"], 2) for r in rows],
        "temp_c_per_run": [round(r["temp"]) for r in rows], "ac_online": sorted({r["ac_online"] for r in rows}),
        "wall_s": round(wall), "loaded": load > MAX_LOAD,
    }
    print("\nconditions:", json.dumps({k: cond[k] for k in ("commit", "dirty", "power_before", "load_start", "load_per_run", "temp_c_per_run", "ac_online")}))
    if write_ref:
        with open(ref_path, "w") as f:
            json.dump({"conditions": cond, "metrics": cur}, f, indent=1)
            f.write("\n")
        print(f"regress: wrote {ref_path}")
        return 0
    pl_kind, pl_why = power_check(effective_pl(ref["conditions"]["power_before"]), readings) if ref and not base else (None, "")
    print("power limits (effective PL1, PL2 W) read before and after each run:", sorted(set(readings), key=str),
          "; reference:", effective_pl(ref["conditions"]["power_before"]) if ref else None, ("; " + pl_why) if pl_why else "")
    worst = "PASS"
    print("\n| Metric | This run (median, range) | " + ("Base (median, range)" if base else "Reference") + " | Change | Band | Verdict |")
    print("|---|---|---|---|---|---|")
    for name, (label, key, kind) in METRICS.items():
        if name not in cur:
            print(f"| {name} | n/a | n/a | n/a | n/a | SKIPPED (no real8k.ids) |")
            continue
        other = basem.get(name) if base else (ref["metrics"].get(name) if ref else None)
        if not other:
            print(f"| {name} | {cur[name]['median']:.2f} ({cur[name]['min']:.2f}-{cur[name]['max']:.2f}) | none | n/a | n/a | NO REFERENCE |")
            continue
        word, delta, band = verdict(kind, cur[name], other)
        ref_loaded = bool(ref and ref["conditions"].get("loaded")) and not base
        if cond["loaded"] or ref_loaded:
            word += " (loaded %s: repeat on a quiet machine before trusting it)" % ("run and reference" if cond["loaded"] and ref_loaded else "run" if cond["loaded"] else "reference")
        if not base:
            word = power_word(word, pl_why)
        if r8 == "differs" and label == "real8k" and not base:
            word = "WARN (different real8k.ids)" if word.startswith("PASS") else word
        if word.startswith("FAIL"):
            worst = "FAIL"
        print(f"| {name} | {cur[name]['median']:.2f} ({cur[name]['min']:.2f}-{cur[name]['max']:.2f}) | {other['median']:.2f} ({other['min']:.2f}-{other['max']:.2f}) | {delta * 100:+.1f}% | {band * 100:.0f}% | {word} |")
    if ref and not base:
        rc = ref["conditions"]
        diffs = [k for k in ("pl1_msr_w", "pl2_msr_w", "pl1_mmio_w", "pl2_mmio_w") if rc["power_before"].get(k) != power_before.get(k)]
        print(f"reference: commit {rc['commit']}, {rc['date']}, load {rc['load_start']}, power {rc['power_before']}" +
              (f"; POWER LIMITS DIFFER from now ({', '.join(diffs)}): a drop may be the cap, not the code" if diffs else ""))
    print(f"wall {wall:.0f} s, {reps} reps. Raw records: {bench.OUT}/regress.jsonl")
    return 1 if worst == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
