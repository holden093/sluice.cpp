#!/usr/bin/env python3
"""Runs benchmark settings under the plan's measurement rules.

Usage: python3 -I tools/bench.py <experiment> [reps] [args]

Settings alternate round by round. Each run records load average and package
temperature. Raw output goes to build/bench/<experiment>.jsonl, and the summary
prints the median and range of each metric.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memwatch  # noqa: E402

MODEL = os.environ.get("MODEL", "models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
SLUICE = os.environ.get("SLUICE", "build/sluice")
REF = "build/ref_dump"
BENCH = "tests/data/bench"
OUT = os.environ.get("BENCH_OUT", "build/bench")


def battery():
    try:
        return int(open("/sys/class/power_supply/BAT0/capacity").read())
    except OSError:
        return -1


def battery_status():
    try:
        return open("/sys/class/power_supply/BAT0/status").read().strip()
    except OSError:
        return "unknown"


def ac_online():
    try:
        return int(open("/sys/class/power_supply/ADP1/online").read())
    except (OSError, ValueError):
        return -1


def check_power(context):
    """Stop if the charger is out or the battery is draining (plan, Measurement rules)."""
    if ac_online() == 0 or battery_status() == "Discharging":
        raise SystemExit(f"power: AC online={ac_online()}, battery {battery()}% {battery_status()}, stopped at {context}")


def power_limits():
    """Effective PL1 and PL2 in watts: the lower of the two RAPL zones (the hardware applies the lower), None when unreadable."""
    out = []
    for c in (0, 1):
        vals = []
        for zone in ("intel-rapl:0", "intel-rapl-mmio:0"):
            try:
                vals.append(int(open(f"/sys/class/powercap/{zone}/constraint_{c}_power_limit_uw").read()) // 1000000)
            except (OSError, ValueError):
                pass
        out.append(min(vals) if vals else None)
    return tuple(out)


def package_temp():
    base = "/sys/class/thermal"
    for z in sorted(os.listdir(base)):
        try:
            if open(f"{base}/{z}/type").read().strip() == "x86_pkg_temp":
                return int(open(f"{base}/{z}/temp").read()) / 1000
        except OSError:
            pass
    return 0.0


def isolated_env():
    """The environment every run gets: an empty XDG_CONFIG_HOME, so a user's ~/.config/sluice/config cannot change what is measured, even for a
    binary that predates --no-config (the commands also carry --no-config)."""
    d = os.path.abspath(f"{OUT}/xdg-empty")
    os.makedirs(d, exist_ok=True)
    return {"XDG_CONFIG_HOME": d}


def with_binary(path, cmd):
    """cmd run by another (older) binary: it may not know --no-config, the isolated environment covers it."""
    return [path] + [a for a in cmd[1:] if a != "--no-config"]


def ensure_ids(name):
    """Token ids of a bench prompt, or a first-N slice written as name@N.
    An explicit path ending in .ids is used as it stands, and must exist."""
    if name.endswith(".ids"):
        if not os.path.exists(name):
            raise SystemExit(f"missing ids file: {name}")
        return name
    os.makedirs(OUT, exist_ok=True)
    base, _, count = name.partition("@")
    path = f"{OUT}/{name}.ids"
    if not os.path.exists(path):
        src = f"{OUT}/{base}.full.ids"
        if not os.path.exists(src):
            subprocess.run([SLUICE, "--no-config", "-m", MODEL, "-f", f"{BENCH}/{base}.txt", "--dump-tokens", src], check=True, env={**os.environ, **isolated_env()})
        ids = open(src).read().split()
        if count:
            ids = ids[: int(count)]
        with open(path, "w") as f:
            f.write("\n".join(ids) + "\n")
    return path


def engine_cmd(prompt, n=300, cache=8192, ctx=4096, ubatch=512, extra=(), ignore_eos=False):
    cmd = [SLUICE, "--no-config", "-m", MODEL, "--tokens", ensure_ids(prompt), "-n", str(n), "--temp", "0", "-c", str(ctx),
           "-b", str(ubatch), "--cache-mib", str(cache), "--stats"]
    if ignore_eos:
        cmd.append("--ignore-eos")
    return cmd + [str(x) for x in extra]


def ref_cmd(prompt, n=300, ubatch=512):
    return [REF, MODEL, ensure_ids(prompt), str(n), str(ubatch), f"{OUT}/ref_unused"]


NUM = r"([-\d.]+)"
PATTERNS = {
    "prompt_toks": rf"^prompt\s+{NUM} tokens in",
    "prompt_s": rf"^prompt\s+\d+ tokens in {NUM} s",
    "prompt_tps": rf"^prompt\s+\d+ tokens in [\d.]+ s \({NUM} tok/s",
    "gen_toks": rf"^generation\s+{NUM} tokens in",
    "gen_tps": rf"^generation\s+\d+ tokens in [\d.]+ s \({NUM} tok/s",
    "prompt_hit": rf"^prompt\s+hit rate {NUM}%",
    "prompt_gib": rf"^prompt\s+hit rate [\d.]+%, {NUM} GiB",
    "prompt_io": rf"^prompt\s+hit rate [\d.]+%, [\d.]+ GiB read, {NUM} s",
    "gen_hit": rf"^generation\s+hit rate {NUM}%",
    "gen_gib": rf"^generation\s+hit rate [\d.]+%, {NUM} GiB",
    "gen_io": rf"^generation\s+hit rate [\d.]+%, [\d.]+ GiB read, {NUM} s",
    "rss": rf"^peak rss\s+{NUM} GiB",
    "ref_prompt_tps": rf"^ref prompt \d+ tokens in [\d.]+ s \({NUM} tok/s",
    "ref_gen_tps": rf"generation \d+ tokens in [\d.]+ s \({NUM} tok/s",
    "first_token": rf"^first token\s+{NUM} s",
    "reused": rf"^prompt cache reused {NUM} of",
    "pc_gib": rf"^prompt cache reused \d+ of \d+ tokens, wrote {NUM} GiB",
    "pc_write_s": rf"^prompt cache reused \d+ of \d+ tokens, wrote [\d.]+ GiB in {NUM} s",
    "preload_gib": rf"^preload\s+{NUM} GiB",
    "preload_s": rf"^preload\s+[\d.]+ GiB in {NUM} s",
    "gov_low": rf"^governor\s+target [\d.]+ GiB, cache now [\d.]+ GiB, lowest {NUM} GiB",
    "gov_shrinks": rf"^governor.*, {NUM} shrinks",
    "drafted": rf"^draft\s+{NUM} drafted",
    "accepted": rf"^draft\s+\d+ drafted, {NUM} accepted",
}
STAGES = ["embed", "routing", "experts", "shared", "deltanet", "attention", "lm_head", "mtp head", "io", "gpu", "sampling", "other",
          "(gdn update)", "(attn scan)", "(pool wake)", "(pool wait)"]


def parse(text):
    r = {}
    for k, pat in PATTERNS.items():
        m = re.search(pat, text, re.M)
        if m:
            r[k] = float(m.group(1))
    for st in STAGES:
        m = re.search(rf"^\s+{re.escape(st)}\s+([\d.-]+)\s+[\d.-]+%\s+([\d.-]+)\s+[\d.-]+%\s+([\d.-]+)", text, re.M)
        if m:
            r[f"p:{st}"] = float(m.group(1))
            r[f"g:{st}"] = float(m.group(2))
            r[f"gms:{st}"] = float(m.group(3))
    m = re.search(r"workers busy ([\d.]+)%; generation \d+ runs, workers busy ([\d.]+)%", text)
    if m:
        r["busy_p"], r["busy_g"] = float(m.group(1)), float(m.group(2))
    return r


def run_one(cmd, env=None):
    # wait4 gives this child's own peak RSS, for engines that do not report it.
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    err_path = f"{OUT}/last.err"
    with open(err_path, "w") as err, open(os.devnull, "w") as null:
        p = subprocess.Popen(cmd, stdout=null, stderr=err, env={**os.environ, **(env or {}), **isolated_env()})
        # MemAvailable watchdog (tools/memwatch.py): kills this run below 3 GiB; BENCH_MEMWATCH=0 turns it off
        w = memwatch.Watch(p.kill, float(os.environ.get("BENCH_MEMWATCH_GIB", "3"))) if os.environ.get("BENCH_MEMWATCH", "1") != "0" else None
        _, status, ru = os.wait4(p.pid, 0)
        mw = w.stop() if w else None
    text = open(err_path, errors="replace").read()
    if mw and mw["fired"]:
        raise SystemExit(f"memwatch fired at {mw['fired_at_gib']} GiB MemAvailable: {' '.join(cmd)}")
    if status:
        raise SystemExit(f"failed ({status}): {' '.join(cmd)}\n{text[-2000:]}")
    r = parse(text)
    if mw:
        r["memavail_min_gib"] = mw["avail_min_gib"]
    r["child_rss"] = ru.ru_maxrss / (1 << 20)
    return r, "", time.time() - t0


def run_matrix(name, settings, reps, keys):
    """settings: list of (label, cmd, env) or (label, cmd, env, extras). Alternates
    through them, reps rounds. With SLUICE_BASE=<path>, each engine setting also runs
    once per rep with that binary, labelled "<label> (base)". A setting stays next to
    its (base) copy, but the order within the pair alternates by rep (even reps run
    the current binary first, odd reps the base), so a first-run penalty cannot
    always fall on one binary."""
    os.makedirs(OUT, exist_ok=True)
    base = os.environ.get("SLUICE_BASE", "")
    pairs = []
    for s in settings:
        if base and s[1][0] == SLUICE:
            pairs.append([s, (s[0] + " (base)", with_binary(base, s[1]), *s[2:])])
        else:
            pairs.append([s])
    check_power(f"before {name}")
    results = {s[0]: [] for pair in pairs for s in pair}
    with open(f"{OUT}/{name}.jsonl", "a") as log:
        for rep in range(reps):
            for pair in pairs:
                for s in (pair if rep % 2 == 0 else pair[::-1]):
                    label, cmd, env = s[0], s[1], s[2]
                    extras = s[3] if len(s) > 3 else {}
                    load, temp = os.getloadavg()[0], package_temp()
                    pl_before = power_limits()
                    t_start = time.time()
                    r, _, wall = run_one(cmd, env)
                    r.update(extras, t_start=t_start, t_end=time.time())
                    r.update(pl1_before_w=pl_before[0], pl2_before_w=pl_before[1], pl1_after_w=power_limits()[0], pl2_after_w=power_limits()[1])
                    r.update(label=label, rep=rep, load=load, temp=temp, wall=wall, battery=battery(),
                             ac_online=ac_online(), battery_status=battery_status())
                    results[label].append(r)
                    log.write(json.dumps(r) + "\n")
                    log.flush()
                    brief = " ".join(f"{k}={r[k]:g}" for k in keys if k in r)
                    print(f"[{rep}] {label}: batt {r['battery']} load {load:.1f} temp {temp:.0f}C wall {wall:.0f}s {brief}", file=sys.stderr, flush=True)
                    check_power(f"{name} rep {rep} {label}")
    summarize(results, keys)
    return results


def med_range(vals):
    return f"{statistics.median(vals):.2f} ({min(vals):.2f}-{max(vals):.2f})"


def summarize(results, keys):
    print("| Setting | Load | Temp | " + " | ".join(keys) + " |")
    print("|---|---|---|" + "---|" * len(keys))
    for label, rows in results.items():
        cells = [med_range([r[k] for r in rows]) if all(k in r for r in rows) else "n/a" for k in keys]
        load = statistics.median(r["load"] for r in rows)
        temp = statistics.median(r["temp"] for r in rows)
        print(f"| {label} | {load:.1f} | {temp:.0f} | " + " | ".join(cells) + " |")


REF_ENV = {"REF_NO_DUMP": "1"}


def exp_batch(reps):
    # 150 prompt tokens per batch size. The engine warms with the same tokens first;
    # llama.cpp has a warm page cache from its previous rounds.
    settings = []
    for b in (1, 2, 3, 4, 8):
        settings.append((f"llama b={b}", ref_cmd("long@150", 0, b), REF_ENV))
        settings.append((f"engine b={b}", engine_cmd("long@150", 0, 16000, 4096, b, ["--warm-tokens", 150]), None))
    run_matrix("batch", settings, reps, ["ref_prompt_tps", "prompt_tps", "prompt_hit", "prompt_io", "p:experts", "p:attention", "p:deltanet", "p:shared", "p:routing", "p:(pool wait)"])


def exp_context(reps):
    settings = []
    only = [int(x) for x in sys.argv[3:]]  # optional: only these context sizes (E5.8)
    for ctx in [c for c in (1024, 8192, 32768, 65536, 131072) if not only or c in only]:
        settings.append((f"ctx {ctx}", engine_cmd("code", 60, 8192, ctx + 512, 512,
                         ["--warm-tokens", 200, "--bench-fill-context", ctx], True), None))
    run_matrix("context", settings, reps, ["gen_tps", "gen_hit", "gms:attention", "gms:(attn scan)", "gms:experts", "gms:deltanet", "gms:lm_head", "gms:sampling", "gms:io", "gms:(pool wait)", "rss"])


def exp_stages(reps):
    # Realistic work: stop at end of turn. Cold start, then the same prompt warmed.
    settings = []
    for p in ("code", "prose", "agent"):
        settings.append((f"{p} cold", engine_cmd(p, 300, 8192, 8192), None))
        settings.append((f"{p} warm", engine_cmd(p, 300, 8192, 8192, 512, ["--warm-tokens", 500]), None))
    run_matrix("stages", settings, reps, ["prompt_toks", "prompt_tps", "gen_toks", "gen_tps", "gen_hit", "busy_g",
                                          "gms:routing", "gms:experts", "gms:shared", "gms:deltanet", "gms:attention", "gms:lm_head", "gms:io", "gms:sampling", "gms:other", "gms:(pool wait)", "gms:(pool wake)"])


def exp_reuse(reps):
    # One final message changes between runs. Each process starts with an empty expert cache.
    pc = f"{OUT}/reuse.pc"
    seed = engine_cmd("agent", 16, 8192, 8192, 512, ["--prompt-cache", pc])
    settings = [
        ("no cache", engine_cmd("agent2", 16, 8192, 8192), None),
        ("seed run", ["bash", "-c", f'rm -f {pc}; exec "$@"', "_"] + seed, None),
        ("cached", engine_cmd("agent2", 16, 8192, 8192, 512, ["--prompt-cache", pc]), None),
    ]
    run_matrix("reuse", settings, reps, ["first_token", "prompt_s", "prompt_toks", "reused", "pc_gib", "pc_write_s", "gen_tps", "gen_hit"])
    os.remove(pc)


def exp_preload(reps):
    # Counts come from one pass over code, prose and agent. natural is held out of training.
    counts = f"{OUT}/preload.counts"
    if os.path.exists(counts):
        os.remove(counts)
    for p in ("code", "prose", "agent"):
        run_one(engine_cmd(p, 300, 8192, 8192, 512, ["--expert-counts", counts]))
    settings = []
    for p in ("code", "prose", "natural"):
        settings.append((f"{p} cold", engine_cmd(p, 300, 8192, 8192), None))
        settings.append((f"{p} preload", engine_cmd(p, 300, 8192, 8192, 512, ["--expert-counts", f"{OUT}/preload_run.counts", "--preload-mib", 6144]), None))
    # Each run must start from the trained counts, not the ones the previous run updated.
    settings = [(l, (["bash", "-c", f'cp {counts} {OUT}/preload_run.counts; exec "$@"', "_"] + c) if "preload" in l else c, e) for l, c, e in settings]
    run_matrix("preload", settings, reps, ["first_token", "gen_toks", "gen_tps", "gen_io", "gen_gib", "gen_hit", "prompt_io", "preload_s", "preload_gib", "rss"])


def exp_preload_full(reps):
    # Uses the counts trained by exp_preload. The preload budget equals the cache.
    counts = f"{OUT}/preload.counts"
    settings = []
    for p in ("code", "prose", "natural"):
        for cache in (8192, 16000):
            settings.append((f"{p} {cache} cold", engine_cmd(p, 300, cache, 8192), None))
            settings.append((f"{p} {cache} preload", ["bash", "-c", f'cp {counts} {OUT}/preload_run.counts; exec "$@"', "_"]
                             + engine_cmd(p, 300, cache, 8192, 512, ["--expert-counts", f"{OUT}/preload_run.counts", "--preload-mib", cache]), None))
    run_matrix("preload_full", settings, reps, ["first_token", "gen_tps", "gen_io", "gen_gib", "gen_hit", "prompt_io", "preload_s", "preload_gib", "rss"])


def exp_long(reps):
    # Prompt throughput, long prompt, warm, against an older binary at build-base/b/sluice.
    cmd = engine_cmd("long", 1, 16000, 4096, 512, ["--warm-tokens", 1314], True)
    run_matrix("long", [("base", with_binary("build-base/b/sluice", cmd), None), ("current", cmd, None)], reps,
               ["prompt_tps", "p:experts", "p:deltanet", "p:attention", "p:shared", "p:routing", "p:(pool wait)"])


def exp_ctx_compare(reps):
    settings = []
    for ctx in (8192, 32768, 131072):
        cmd = engine_cmd("code", 40, 8192, ctx + 512, 512, ["--warm-tokens", 200, "--bench-fill-context", ctx], True)
        settings.append((f"base {ctx}", with_binary("build-base/b/sluice", cmd), None))
        settings.append((f"current {ctx}", cmd, None))
    run_matrix("ctx_compare", settings, reps, ["gen_tps", "gms:attention", "gms:(attn scan)", "gms:(pool wait)"])


def exp_prompt_io(reps):
    settings = []
    for cache in (2048, 4096, 8192):
        for ub in (512, 1024, 2048):
            settings.append((f"cache {cache} b={ub}", engine_cmd("long", 1, cache, 4096, ub, [], True), None))
    run_matrix("prompt_io", settings, reps, ["prompt_s", "prompt_io", "prompt_gib", "prompt_hit", "prompt_tps", "rss"])


def exp_sweep(reps):
    # Largest context under the 16 GiB target. KV is filled with copies, so timing only.
    settings = []
    for ctx in (8192, 16384, 32768, 65536, 98304, 131072):
        settings.append((f"ctx {ctx}", engine_cmd("code", 60, 8192, ctx + 512, 512,
                         ["--mem-target-gib", 16, "--warm-tokens", 200, "--bench-fill-context", ctx], True), None))
    run_matrix("sweep", settings, reps, ["gen_tps", "gen_hit", "gen_io", "rss", "gov_low", "gov_shrinks", "gms:attention"])


def exp_mtp(reps):
    settings = []
    for p in ("code", "prose"):
        for cache in (8192, 4096):
            for warm in (False, True):
                extra0 = ["--warm-tokens", 500] if warm else []
                for d in (0, 1, 2, 3):
                    extra = extra0 + (["--draft-max", d] if d else [])
                    settings.append((f"{p} {cache} {'warm' if warm else 'cold'} d={d}", engine_cmd(p, 300, cache, 8192, 512, extra), None))
    run_matrix("mtp", settings, reps, ["gen_toks", "gen_tps", "drafted", "accepted", "gen_hit", "gms:mtp head", "rss"])


def exp_final(reps):
    # The plan's baseline tables. Long prompt: past end of turn, so both engines do identical work.
    settings = [("llama long", ref_cmd("long", 300), REF_ENV)]
    for cache in (16000, 8192, 4096, 2048):
        settings.append((f"engine long {cache}", engine_cmd("long", 300, cache, 4096, 512, [], True), None))
    # Natural prompts, also past end of turn for identical work, from a fresh process.
    for p in ("code", "prose", "natural"):
        settings.append((f"llama {p}", ref_cmd(p, 300), REF_ENV))
        settings.append((f"engine {p} 16000", engine_cmd(p, 300, 16000, 8192, 512, [], True), None))
        settings.append((f"engine {p} 8192", engine_cmd(p, 300, 8192, 8192, 512, [], True), None))
    run_matrix("final", settings, reps, ["ref_prompt_tps", "ref_gen_tps", "prompt_tps", "gen_tps", "gen_hit", "child_rss", "first_token"])


def exp_compare(reps):
    # Generation against an older binary at build-base/b/sluice, same settings, warm.
    cmd = engine_cmd("code", 100, 8192, 4096, 512, ["--warm-tokens", 200], True)
    run_matrix("compare", [("base", with_binary("build-base/b/sluice", cmd), None), ("current", cmd, None)], reps, ["gen_tps", "gen_hit", "prompt_tps"])


REAL8K = "build/igpu/real8k.ids"  # 8,192 real ids (Phase 9); fixed, do not regenerate


def exp_prefill(reps):
    # Phase 10 Step 1: GPU prefill baseline. Warm and cold follow the "GPU backend"
    # numbers in results.md (the "gpu 3" run): the same prompt ids, warm decodes them
    # once first with --warm-tokens, cold runs a new process with an empty expert
    # cache. Each at -c 131072, -b 2048, 16 generated tokens, with a fixed 8 GiB cache
    # and with the governor on --mem-target-gib 16. SLUICE_BASE alternates two engine
    # binaries. Extra arguments on the command line filter settings by label substring.
    filt = sys.argv[3:]
    settings = []
    for label, ids, warm in (("long warm", "long", ["--warm-tokens", 1314]),
                             ("long cold", "long", []),
                             ("real8k warm", REAL8K, ["--warm-tokens", 8192]),
                             ("real8k cold", REAL8K, [])):
        for cache, extra, gov in (("cache 8192 fixed", [], {"gov_low": 8.0}),
                                  ("governor 16", ["--mem-target-gib", 16], {})):
            cmd = engine_cmd(ids, 16, 8192, 131072, 2048, warm + extra, True)
            settings.append((f"{label} {cache}", cmd, None, gov))
    if filt:
        settings = [s for s in settings if all(f in s[0] for f in filt)]
        if not settings:
            raise SystemExit("no prefill setting matches: " + " ".join(filt))
    run_matrix("prefill", settings, reps, ["prompt_toks", "prompt_tps", "first_token", "prompt_hit",
                                           "prompt_gib", "prompt_io", "p:io", "p:gpu", "rss", "gov_low", "gov_shrinks"])


def exp_gpu(reps):
    # CPU against --gpu, same settings, alternated. Generation at filled contexts, the long
    # prompt warm, and the short prompts cold to end of turn. Extra arguments on the command
    # line filter settings by label substring (e.g. "gpu" leaves out the cpu runs).
    filt = sys.argv[3:]
    settings = []
    for ctx in (8192, 32768, 131072):
        cmd = engine_cmd("code", 60, 8192, ctx + 512, 512, ["--mem-target-gib", 16, "--warm-tokens", 200, "--bench-fill-context", ctx], True)
        settings += [(f"cpu gen {ctx}", cmd + ["--cpu"], None), (f"gpu gen {ctx}", cmd, None)]
    cmd = engine_cmd("long", 1, 8192, 4096, 512, ["--warm-tokens", 1314], True)
    settings += [("cpu long prompt", cmd + ["--cpu"], None), ("gpu long prompt", cmd, None)]
    for p in ("code", "prose", "natural"):
        cmd = engine_cmd(p, 300, 8192, 8192)
        settings += [(f"cpu {p}", cmd + ["--cpu"], None), (f"gpu {p}", cmd, None)]
    if filt:
        settings = [s for s in settings if all(f in s[0] for f in filt)]
        if not settings:
            raise SystemExit("no gpu setting matches: " + " ".join(filt))
    run_matrix("gpu", settings, reps, ["prompt_toks", "prompt_tps", "gen_toks", "gen_tps", "gen_hit", "first_token", "rss", "child_rss"])


if __name__ == "__main__":
    fn = globals().get("exp_" + sys.argv[1]) if len(sys.argv) > 1 else None
    if not fn:
        raise SystemExit("experiments: " + ", ".join(k[4:] for k in globals() if k.startswith("exp_")))
    args = sys.argv[2:] or ["3"]
    fn(int(args[0]))
