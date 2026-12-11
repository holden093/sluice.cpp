#!/usr/bin/env python3
"""The task runner of sluice-agent (A7b-c; docs/dev/agent.md, "Task runner"). Python 3 standard library, run with -I.

  agent_tasks.py --agent PATH --url URL --out DIR [--model NAME] [--tasks ID,ID] [--set DIR] [--run-name NAME] [--api-key-file F]
                 [--agent-commit HASH] [--grace S] [--check-timeout S] [--retry-crash]

For each task of the set (default tests/agent/tasks/v1, or the chosen ones) it makes a fresh copy of starter/ under DIR/RUN/ID/copy, writes the marker
.sluice-task-copy (only for a task whose approval is edits or all), makes the record's folder DIR/RUN/ID/rec itself (outside the copy), sets an empty HOME and XDG folders, runs
`sluice-agent --task @task.md --record ... [--runner-approve edits|all]` with the task's tool rounds and time limit (killed on expiry), takes the marker out
of the copy, runs the task's own `check` from the task set (never from the copy) with `python3 -I`, a PATH of absolute system folders and the record, and
appends one JSON line to DIR/results-vN.jsonl. A summary table follows. The runner-only setting is used as the user decided (merge-plan.md): only in the
task's own temporary copy, the sandbox unchanged. It scrubs every SLUICE_* variable from the environment of the agent.
Results of a stand-in or of Strata are trials of the harness, never sluice numbers."""
import argparse
import datetime
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time


def parse_meta(path):
    out = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip()
    return out


def tokens(record):
    t = {"prompt": 0, "completion": 0, "cached": 0, "known": False}
    for r in record.get("requests", []):
        for key, name in (("prompt_tokens", "prompt"), ("completion_tokens", "completion"), ("cached_tokens", "cached")):
            if isinstance(r.get(key), int):
                t[name] += r[key]
                t["known"] = True
    return t


def group_gone(pgid, wait, proc=None):
    """True when no process of the group is left (zombies of a dead group do not count: they are reaped by init)."""
    end = time.monotonic() + wait
    while True:
        if proc is not None:
            proc.poll()  # reaps the leader: a zombie leader keeps the group alive
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        if time.monotonic() > end:
            return False
        time.sleep(0.05)


def run_group(cmd, timeout, grace=3, **kw):
    """Runs cmd in a session of its own. At the time limit the whole group gets SIGTERM, and SIGKILL after `grace` seconds; whatever is still in the
    group when the leader has ended is killed too. Returns (returncode, stdout, stderr, timed_out, group_left)."""
    # the output goes to files, not pipes: a child that outlives the agent and keeps a pipe open cannot hold the runner up
    fo, fe = tempfile.TemporaryFile(), tempfile.TemporaryFile()
    p = subprocess.Popen(cmd, stdout=fo, stderr=fe, start_new_session=True, **kw)
    pgid = p.pid
    timed_out = False
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        if not group_gone(pgid, grace, p):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        p.wait()
    try:  # children that outlived the leader
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    left = not group_gone(pgid, 3, p)
    fo.seek(0)
    fe.seek(0)
    out, err = fo.read(), fe.read()
    fo.close()
    fe.close()
    return (-9 if timed_out else p.returncode), out, err, timed_out, left


def run_task(args, set_dir, tid, run_dir, version, commit):
    tdir = os.path.join(set_dir, tid)
    meta = parse_meta(tdir + "/meta")
    base = os.path.join(run_dir, tid)
    shutil.rmtree(base, ignore_errors=True)
    copy, recdir, home = base + "/copy", base + "/rec", base + "/home"
    shutil.copytree(tdir + "/starter", copy)
    for d in (recdir, home, base + "/xdg-state", base + "/xdg-config", base + "/xdg-data", base + "/run"):
        os.makedirs(d)
    record = recdir + "/record.json"
    marker = copy + "/.sluice-task-copy"
    approval = meta.get("approval", "never")
    cmd = [os.path.abspath(args.agent), "--task", "@" + tdir + "/task.md", "--project", copy, "--record", record, "--url", args.url, "--model", args.model,
           "--tool-rounds", meta["max_rounds"], "--task-time-limit", meta["time_limit_s"]]
    if args.api_key_file:
        cmd += ["--api-key-file", args.api_key_file]
    if approval in ("edits", "all"):
        with open(marker, "w") as f:
            f.write("sluice-task-copy 1\n%s\n" % os.path.realpath(copy))
        cmd += ["--runner-approve", approval]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLUICE_")}
    env.update({"HOME": home, "XDG_STATE_HOME": base + "/xdg-state", "XDG_CONFIG_HOME": base + "/xdg-config", "XDG_DATA_HOME": base + "/xdg-data",
                "XDG_RUNTIME_DIR": base + "/run", "TERM": "dumb", "PATH": "/usr/bin:/bin"})
    start = time.monotonic()
    rc, out, err, timed_out, left = run_group(cmd, int(meta["time_limit_s"]) + args.grace, env=env)
    wall = time.monotonic() - start
    open(base + "/transcript.txt", "wb").write(out)
    open(base + "/stderr.txt", "wb").write(err)
    if os.path.lexists(marker):
        os.remove(marker)
    rec = None
    try:
        with open(record) as f:
            rec = json.load(f)
    except (OSError, ValueError):
        pass
    crc, cout, _, check_timed_out, _ = run_group([sys.executable, "-I", os.path.abspath(tdir + "/check"), record], args.check_timeout, grace=1, cwd=copy,
                                                 env={"PATH": "/usr/bin:/bin", "HOME": home, "TMPDIR": base, "LANG": "C.UTF-8"})
    passed = crc == 0 and not check_timed_out
    reason = "the check did not end within %d s" % args.check_timeout if check_timed_out else ((cout.decode(errors="replace").strip().splitlines() or ["(no output)"])[-1][:200])
    by_name = {}
    for c in (rec or {}).get("calls", []):
        if isinstance(c, dict) and isinstance(c.get("name"), str):
            by_name[c["name"]] = by_name.get(c["name"], 0) + 1
    end = (rec or {}).get("end") or {}
    row = {"version": version, "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "task": tid, "agent_commit": commit,
           "url": args.url, "model": args.model, "model_reported": (rec or {}).get("model"), "approval": approval,
           "pass": passed, "reason": reason, "agent_exit": rc, "agent_timed_out": timed_out, "agent_group_left_running": left, "check_timed_out": check_timed_out,
           "end_reason": "runner time limit" if timed_out else end.get("reason", "no record"),
           "steps": end.get("rounds"), "calls": by_name, "tokens": tokens(rec or {}),
           "wall_s": round(wall, 2), "record": record, "transcript": base + "/transcript.txt"}
    return row


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--agent", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="sluice")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--set", default=os.path.join(here, "..", "tests/agent/tasks/v1"))
    ap.add_argument("--api-key-file")
    ap.add_argument("--agent-commit", default="")
    ap.add_argument("--run-name", default="", help="the folder of this run under --out (default: run-DATE-TIME)")
    ap.add_argument("--grace", type=int, default=30, help="seconds after the task's time limit before the runner kills the agent")
    ap.add_argument("--check-timeout", type=int, default=120)
    ap.add_argument("--retry-crash", action="store_true", help="run a task once more if the agent died on a signal")
    args = ap.parse_args()
    set_dir = os.path.abspath(args.set)
    version = os.path.basename(set_dir.rstrip("/"))
    commit = args.agent_commit
    if not commit:
        g = subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        commit = g.stdout.strip() or "unknown"
        if subprocess.run(["git", "-C", here, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip():
            commit += "+dirty"
    ids = [t for t in args.tasks.split(",") if t] or sorted(d for d in os.listdir(set_dir) if os.path.isfile(set_dir + "/" + d + "/meta"))
    for t in ids:
        if not os.path.isfile(set_dir + "/" + t + "/meta"):
            sys.exit("agent_tasks: no task %s in %s" % (t, set_dir))
    out = os.path.abspath(args.out)
    run_dir = os.path.join(out, args.run_name or time.strftime("run-%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    results = os.path.join(out, "results-%s.jsonl" % version)
    rows = []
    for t in ids:
        row = run_task(args, set_dir, t, run_dir, version, commit)
        if args.retry_crash and row["agent_exit"] < 0 and not row["agent_timed_out"]:
            row = run_task(args, set_dir, t, run_dir, version, commit)
            row["retried"] = True
        rows.append(row)
        with open(results, "a") as f:
            f.write(json.dumps(row) + "\n")
        print("%-12s %-4s steps %-3s %6.1f s  %s" % (t, "PASS" if row["pass"] else "FAIL", row["steps"], row["wall_s"], row["reason"]), flush=True)
    n = len(rows)
    passed = sum(r["pass"] for r in rows)
    steps = [r["steps"] for r in rows if isinstance(r["steps"], int)]
    print("\nset %s, %d tasks: %d passed (%.0f%%), median steps %s, median time %.1f s; results: %s" % (
        version, n, passed, 100.0 * passed / n if n else 0, statistics.median(steps) if steps else "n/a",
        statistics.median(r["wall_s"] for r in rows) if rows else 0, results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
