#!/usr/bin/env python3
"""Y5f paired speed and byte-identity runs of two engine binaries (base, new), alternated in one session (copied from y5d_paired.py).
Usage: y5e_paired.py OUTDIR CELL MODE DRAFT PAIRS [--cmp]
  CELL: long (1,314 prompt), real8k, fill32k, code, prose (the 32-token scout prompts, 232 warm tokens, 200 generated)
  MODE: greedy | t10 (temp 1.0 top-p 0.95 top-k 20, thinking general) | t06 (temp 0.6 top-p 0.95 top-k 20, thinking coding) | t07 (temp 0.7 top-p 0.8 top-k 20, non-thinking);
        no presence penalty (not implemented in src/sampler.c)
  DRAFT: --draft-max N
  (the Y5d text continues:)
  PAIRS: pairs of runs; pair i runs base first when i is even, new first when odd (so a drift in load or clock hits both alike).
  --cmp: also dump the logits of every step (greedy 128 tokens) and compare stdout and logits byte for byte (one pair; logits kept as sha256 only).
Each run: ADP1/online, load average at start and end, the GPU clock (act_freq) and throttle reasons sampled every 50 ms by a thread of this
script, the engine's stdout and stderr, exit code, tok/s of the prompt and of the generation. Raw files go to OUTDIR/CELL/, a line per run to
OUTDIR/CELL/runs.jsonl. Binaries: build/y5d/engine-base (the tree before Y5d) and build/sluice (the Y5d tree). Exact PIDs only: the
engine is a child of this script and nothing else is signalled."""
import hashlib, json, os, statistics, subprocess, sys, threading, time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = os.path.join(REPO, "models", "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
BIN = {"base": os.environ.get("Y5F_BASE") or os.path.join(REPO, "build", "y5f", "engine-head"), "new": os.path.join(REPO, "build", "sluice")}
MODES = {"greedy": ["--temp", "0"], "t10": ["--temp", "1.0", "--top-p", "0.95", "--top-k", "20"], "t06": ["--temp", "0.6", "--top-p", "0.95", "--top-k", "20"],
         "t07": ["--temp", "0.7", "--top-p", "0.8", "--top-k", "20"]}
# no user config file in a measurement: a missing XDG_CONFIG_HOME directory means no file (the old binaries predate --no-config, the new one also gets the flag)
ENV = dict(os.environ, LD_LIBRARY_PATH="/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib", XDG_CONFIG_HOME="/nonexistent-sluice-config")
FREQ = "/sys/class/drm/card1/device/tile0/gt0/freq0"
CELLS = {  # ids file, warm tokens, extra args, tokens to generate
    "long": ("build/bench/long.ids", 1442, [], 128),
    "real8k": ("build/igpu/real8k.ids", 8320, [], 128),
    "longcold": ("build/bench/long.ids", 0, [], 128),
    "fill32k": ("build/bench/long.ids", 1442, ["--bench-fill-context", "32768"], 128),
    "fill131k": ("build/bench/long.ids", 1442, ["--bench-fill-context", "130900"], 128),
    "code": ("build/bench/code.ids", 232, ["-c", "8192"], 200),
    "prose": ("build/bench/prose.ids", 232, ["-c", "8192"], 200),
}

def rd(p):
    try:
        return open(p).read().strip()
    except OSError:
        return "?"

def one(out, cell, mode, draft, which, tag, cmp):
    ids, warm, extra, n = CELLS[cell]
    ctx = [] if "-c" in extra else ["-c", "131072", "-b", "2048"]
    args = [BIN[which]] + (["--no-config"] if which == "new" else []) + ["-m", MODEL, "--tokens", os.path.join(REPO, ids), "--warm-tokens", str(warm), "-n", str(n)] + MODES[mode] + ctx + [
            "--cache-mib", "8192", "--stats", "--ignore-eos", "--draft-max", str(draft)] + extra + os.environ.get("Y5F_EXTRA", "").split()
    logits = os.path.join(out, tag + ".logits")
    if cmp:
        args += ["--dump-logits", logits]
    samples, stop = [], threading.Event()
    def sample():
        while not stop.is_set():
            samples.append((rd(FREQ + "/act_freq"), rd(FREQ + "/throttle/reasons")))
            time.sleep(0.05)
    rec = {"cell": cell, "which": which, "tag": tag, "adp1": rd("/sys/class/power_supply/ADP1/online"), "load_start": rd("/proc/loadavg").split()[:3]}
    th = threading.Thread(target=sample)
    th.start()
    t0 = time.time()
    with open(os.path.join(out, tag + ".out"), "wb") as fo, open(os.path.join(out, tag + ".err"), "wb") as fe:
        rc = subprocess.run(args, cwd=REPO, env=ENV, stdout=fo, stderr=fe).returncode
    stop.set()
    th.join()
    rec.update(rc=rc, wall_s=round(time.time() - t0, 1), load_end=rd("/proc/loadavg").split()[:3])
    fr = [int(a) for a, _ in samples if a.isdigit()]
    if fr:
        rec.update(clk_median=statistics.median(fr), clk_min=min(fr), clk_max=max(fr))
    rs = {}
    for _, r in samples:
        rs[r] = rs.get(r, 0) + 1
    rec["throttle_reasons"] = rs
    err = open(os.path.join(out, tag + ".err"), errors="replace").read()
    for line in err.splitlines():
        w = line.split()
        if line.startswith("draft ") and "acceptance" in line:
            rec["drafted"], rec["accepted"], rec["rounds"] = int(w[1]), int(w[3]), int(w[5])
        if line.startswith("prompt ") and "tok/s" in line and len(w) > 6:
            rec["prompt_s"], rec["prompt_toks"] = float(w[4]), int(w[1])
            rec["prompt_tok_s"] = float(w[6].strip("("))
        if line.startswith("generation ") and "tok/s" in line and len(w) > 6:
            rec["gen_s"] = float(w[4])
            rec["gen_tok_s"] = float(w[6].strip("("))
    rec["stdout_sha256"] = hashlib.sha256(open(os.path.join(out, tag + ".out"), "rb").read()).hexdigest()
    if cmp and os.path.exists(logits):
        h = hashlib.sha256()
        with open(logits, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        rec["logits_sha256"] = h.hexdigest()
        rec["logits_bytes"] = os.path.getsize(logits)
    return rec

def main():
    outdir, cell, mode, draft, pairs = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    cmp = "--cmp" in sys.argv
    out = os.path.join(outdir, "%s-%s-d%d" % (cell, mode, draft) + ("-cmp" if cmp else "") + os.environ.get("Y5F_TAG", ""))
    os.makedirs(out, exist_ok=True)
    recs = []
    for i in range(pairs):
        for which in (("new",) if os.environ.get("Y5F_ONLY") == "new" else ("base", "new") if i % 2 == 0 else ("new", "base")):
            time.sleep(10)
            rec = one(out, cell, mode, draft, which, "%s-%d" % (which, i + 1), cmp)
            rec.update(mode=mode, draft=draft)
            rec["pair"] = i + 1
            recs.append(rec)
            with open(os.path.join(out, "runs.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps({k: rec.get(k) for k in ("which", "pair", "rc", "gen_tok_s", "prompt_tok_s", "clk_median", "load_start", "load_end")}), flush=True)
        if cmp:
            for which in ("base", "new"):
                p = os.path.join(out, "%s-%d.logits" % (which, i + 1))
                if os.path.exists(p):
                    os.remove(p)  # kept as sha256 in runs.jsonl
    for which in ("base", "new"):
        if which not in [r["which"] for r in recs]:
            continue
        v = [r["gen_tok_s"] for r in recs if r["which"] == which and "gen_tok_s" in r]
        p = [r["prompt_tok_s"] for r in recs if r["which"] == which and "prompt_tok_s" in r]
        if v:
            print("%s %s: generation tok/s median %.2f (min %.2f max %.2f) over %d; prompt tok/s median %.1f" % (cell, which, statistics.median(v), min(v), max(v), len(v), statistics.median(p) if p else 0))
    if cmp:
        by = {w: [r for r in recs if r["which"] == w] for w in ("base", "new")}
        same_out = by["base"][0]["stdout_sha256"] == by["new"][0]["stdout_sha256"]
        same_log = by["base"][0].get("logits_sha256") == by["new"][0].get("logits_sha256") and by["base"][0].get("logits_sha256") is not None
        print("%s: stdout identical %s, logits identical %s (%s bytes)" % (cell, same_out, same_log, by["base"][0].get("logits_bytes")))

if __name__ == "__main__":
    main()
