#!/usr/bin/env python3
"""Tool-reliability measurement (docs/history/2026-11-epic/results.md, the section on tool calling).
Usage: python3 -I tools/tools_reliability.py SLUICE MODEL OUTDIR [PRESET] [TASKS.json]
       python3 -I tools/tools_reliability.py --rescore OUTDIR [TASKS.json]   (scores the saved outputs again, no model)
Runs every task of tools/tools_tasks.json as one piped `sluice -i --tools auto` session (a fresh process per task, the repository as the tools root) and records, per task:
  tool    : the first call is a tool the task file lists as sensible
  syntax  : no call was malformed (no 'error: malformed tool call' result)
  path    : a path= or pattern= argument of some call contains one of the task's expected path fragments (the text of a search is not a path and does not count)
  stops   : the last pass has no call and at most 8 calls were made
  answer  : the final answer matches the task's regular expression
  tokens, wall seconds. The raw output of every task stays in OUTDIR. Model runs go through the lock and a capped scope (flock/systemd-run), as everything else."""
import json, os, re, subprocess, sys, time

rescore = sys.argv[1] == "--rescore"
if rescore:
    outdir = sys.argv[2]
    tasks = json.load(open(sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools_tasks.json")))
    walls = {r["id"]: r["wall_s"] for r in json.load(open(os.path.join(outdir, "summary.json")))}
else:
    sluice, model, outdir = sys.argv[1:4]
    preset = sys.argv[4] if len(sys.argv) > 4 else "coder"
    tasks = json.load(open(sys.argv[5] if len(sys.argv) > 5 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools_tasks.json")))
repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(outdir, exist_ok=True)
rows = []
for t in tasks:
    if rescore:
        out, err, wall, rc = open(os.path.join(outdir, t["id"] + ".out")).read(), open(os.path.join(outdir, t["id"] + ".err")).read(), walls[t["id"]], 0
    else:
        cmd = ["flock", os.path.join(repo, "build/model-run.lock"), "systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=16G", "-p", "MemorySwapMax=0", "timeout", "1800",
               sluice, "--no-config", "-m", model, "-i", "-P", preset, "--tools", "auto", "--tools-root", repo, "-c", "32768", "--cache-mib", "4096", "--stats", "--seed", "1"]
        t0 = time.time()
        # a user's config file must not change the measurement: --no-config, and an empty XDG_CONFIG_HOME for an older binary
        xdg_empty = os.path.abspath(os.path.join(outdir, "xdg-empty"))
        os.makedirs(xdg_empty, exist_ok=True)
        r = subprocess.run(cmd, input=(t["prompt"] + "\n").encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2400, env=dict(os.environ, XDG_CONFIG_HOME=xdg_empty, SLUICE_TEST_REPL="1"))
        wall, rc = time.time() - t0, r.returncode
        out, err = r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")
        open(os.path.join(outdir, t["id"] + ".out"), "w").write(out)
        open(os.path.join(outdir, t["id"] + ".err"), "w").write(err)
    calls = re.findall(r"^\[tool \d+\] (\w+)(?: (.*))?$", out, re.M)
    calls = [(n, a) for n, a in calls if n not in ("ran", "error", "refused", "not")]
    results = re.findall(r"^\[tool \d+\] (ran|error|refused|not allowed by the user):", out, re.M)
    malformed = "error: malformed tool call" in out
    first_ok = bool(calls) and calls[0][0] in t["tools"]
    pathargs = [v for n, a in calls for k, v in re.findall(r"\b(path|pattern)=(\S+)", a or "")]
    path_ok = any(p in v for v in pathargs for p in t["paths"])
    pieces = re.split(r"^\[tool \d+\] [^\n]*$", out, flags=re.M)
    final = re.sub(r"\[thinking\].*?\[/thinking\]", "", pieces[-1], flags=re.S).strip() if pieces else ""
    # the answer is the text after the last result: the calls of that pass would be in it as raw <tool_call> text
    stops = bool(final) and "<tool_call>" not in final and len(calls) <= 8
    answer = bool(re.search(t["answer"], final))
    gen = sum(int(m) for m in re.findall(r"generated (\d+) tokens", err))
    rows.append({"id": t["id"], "calls": len(calls), "tools": [n for n, a in calls], "tool": first_ok, "syntax": not malformed, "path": path_ok, "stops": stops, "answer": answer, "tokens": gen, "wall_s": round(wall, 1), "exit": rc})
    print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(os.path.join(outdir, "summary_rescored.json" if rescore else "summary.json"), "w"), indent=1)
n = len(rows)
for k in ("tool", "syntax", "path", "stops", "answer"):
    print("%-7s %d/%d" % (k, sum(1 for r in rows if r[k]), n))
print("tokens  median %d, mean %.0f; wall median %.0f s, mean %.0f s; calls mean %.1f" % (sorted(r["tokens"] for r in rows)[n // 2], sum(r["tokens"] for r in rows) / n,
      sorted(r["wall_s"] for r in rows)[n // 2], sum(r["wall_s"] for r in rows) / n, sum(r["calls"] for r in rows) / n))
