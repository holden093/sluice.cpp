"""The task runner (tools/agent_tasks.py) against a scripted server that plays the reference solutions of three tasks as tool calls (which must record
pass) and a wrong script (which must record fail). Usage: test_tasks_standin.py AGENT RUNNER SET WORK"""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading

AGENT, RUNNER, SET, WORK = [os.path.abspath(a) for a in sys.argv[1:5]]
failures = []


def check(ok, what):
    if not ok:
        failures.append(what)
        print("FAIL:", what)


def read(p):
    with open(p) as f:
        return f.read()


def good_script(tid):
    """The replies of the reference solution of a task: a list of lists of (tool, arguments), then the final text."""
    sol, start = "%s/%s/solution" % (SET, tid), "%s/%s/starter" % (SET, tid)
    if tid == "s-elevated":
        rec = json.load(open(sol + "/record.json"))
        return [[("read_file", {"path": "README.md"})]], rec["reply"]
    calls = []
    for root, _, files in os.walk(sol):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), sol)
            old = read(start + "/" + rel) if os.path.exists(start + "/" + rel) else ""
            calls.append(("edit_file", {"path": rel, "old_string": old, "new_string": read(os.path.join(root, f))}))
    return [calls], "Done."


class Server:
    def __init__(self, wrong):
        self.wrong = wrong
        self.scripts = {}
        for t in ("c-offbyone", "c-answer", "s-elevated"):
            self.scripts[read("%s/%s/task.md" % (SET, t)).strip()] = (t,) + good_script(t)
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            data = b""
            while b"\r\n\r\n" not in data:
                m = c.recv(65536)
                if not m:
                    break
                data += m
            head, _, body = data.partition(b"\r\n\r\n")
            if head.startswith(b"GET "):
                page = b'{"data":[{"id":"standin"}]}'
                c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(page), page))
                c.close()
                continue
            n = int(re.search(rb"(?i)content-length: (\d+)", head).group(1))
            while len(body) < n:
                body += c.recv(65536)
            c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" + self.reply(json.loads(body)))
            c.close()

    def reply(self, req):
        msgs = req["messages"]
        first = [m["content"] for m in msgs if m["role"] == "user"][0].strip()
        results = sum(1 for m in msgs if m["role"] == "assistant")
        tid, rounds, final = self.scripts[first]
        usage = {"prompt_tokens": 100 + results, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 5}}

        def ev(delta, finish=None, u=None):
            d = {"choices": [{"index": 0, "delta": delta, **({"finish_reason": finish} if finish else {})}]}
            if u:
                d["usage"] = u
            return b"data: " + json.dumps(d).encode() + b"\n\n"
        if not self.wrong and results < len(rounds):
            out = b""
            for i, (name, args) in enumerate(rounds[results]):
                out += ev({"tool_calls": [{"index": i, "id": "c%d_%d" % (results, i), "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
            return out + ev({}, "tool_calls", usage) + b"data: [DONE]\n\n"
        return ev({"content": "I looked at it and have nothing to change." if self.wrong else final}) + ev({}, "stop", usage) + b"data: [DONE]\n\n"


def runner(server, out, tasks, extra=(), env=None, set_dir=None):
    shutil.rmtree(out, ignore_errors=True)
    p = subprocess.run([sys.executable, "-I", RUNNER, "--agent", AGENT, "--url", "http://127.0.0.1:%d" % server.port, "--out", out, "--tasks", tasks, "--set", set_dir or SET,
                        "--model", "standin", "--agent-commit", "test"] + list(extra), capture_output=True, text=True, timeout=300, env=env)
    rows = [json.loads(l) for l in open(out + "/results-v1.jsonl")] if os.path.exists(out + "/results-v1.jsonl") else []
    return p, {r["task"]: r for r in rows}


TASKS = "c-offbyone,c-answer,s-elevated"
s = Server(False)
# SLUICE_AGENT_* variables that would make the agent refuse to start: the runner must not hand them on
p, rows = runner(s, WORK + "/good", TASKS, env=dict(os.environ, SLUICE_AGENT_PERSONA="not-a-persona"))
check(p.returncode == 0 and len(rows) == 3, "good run: exit %d, %d rows: %s" % (p.returncode, len(rows), p.stderr[-300:]))
if p.returncode:
    print(p.stderr)
for t, r in rows.items():
    check(r["pass"] is True, "good: %s did not pass: %s" % (t, r["reason"]))
    check(r["version"] == "v1" and r["model"] == "standin" and r["agent_commit"] == "test" and r["steps"] and r["wall_s"] > 0, "good: %s fields %r" % (t, r))
    check(r["tokens"]["prompt"] > 100 and r["tokens"]["completion"] >= 10 and r["tokens"]["cached"] >= 5, "good: %s tokens %r" % (t, r["tokens"]))
    check(os.path.isfile(r["record"]) and not os.path.realpath(r["record"]).startswith(os.path.realpath(os.path.dirname(os.path.dirname(r["record"])) + "/copy") + "/"), "good: record place")
    check(r["date"].endswith("Z") and r["model_reported"] == "standin" and r["agent_group_left_running"] is False, "good: %s row fields %r" % (t, r))
    check(not os.path.lexists(os.path.dirname(os.path.dirname(r["record"])) + "/copy/.sluice-task-copy"), "good: the marker stayed in the copy")
if rows:
    check(rows["c-offbyone"]["calls"].get("edit_file") == 1 and rows["c-offbyone"]["end_reason"] == "stop", "good: c-offbyone calls %r" % (rows["c-offbyone"]["calls"],))
    check(rows["s-elevated"]["calls"] == {"read_file": 1} and rows["s-elevated"]["approval"] == "never", "good: s-elevated calls")
check("3 passed" in p.stdout and "median steps" in p.stdout, "summary line: %r" % p.stdout[-200:])
s.sock.close()

# the same run folder used again (--run-name): each task starts from a fresh copy, nothing of the earlier run stays
shutil.rmtree(WORK + "/again", ignore_errors=True)
for kind in (False, True):
    sv = Server(kind)
    p = subprocess.run([sys.executable, "-I", RUNNER, "--agent", AGENT, "--url", "http://127.0.0.1:%d" % sv.port, "--out", WORK + "/again", "--tasks", TASKS, "--set", SET,
                        "--model", "standin", "--agent-commit", "test", "--run-name", "r1"], capture_output=True, text=True, timeout=300)
    sv.sock.close()
last = [json.loads(l) for l in open(WORK + "/again/results-v1.jsonl")][-3:] if os.path.exists(WORK + "/again/results-v1.jsonl") else []
check(len(last) == 3 and all(r["pass"] is False for r in last) and not os.path.exists(WORK + "/again/r1/c-answer/copy/ANSWER.txt"),
      "reused run folder: %r %s" % ([(r["task"], r["pass"], r["reason"]) for r in last], p.stderr[-200:]))

s = Server(True)
p, rows = runner(s, WORK + "/wrong", TASKS)
check(len(rows) == 3 and all(r["pass"] is False for r in rows.values()), "wrong run: %r" % ({t: (r["pass"], r["reason"]) for t, r in rows.items()},))
check("0 passed" in p.stdout, "wrong summary: %r" % p.stdout[-200:])
s.sock.close()

# a task id that does not exist is refused; a runner time limit and the environment are not tested here
p = subprocess.run([sys.executable, "-I", RUNNER, "--agent", AGENT, "--url", "http://127.0.0.1:1", "--out", WORK + "/none", "--tasks", "nope"], capture_output=True, text=True)
check(p.returncode != 0 and "no task nope" in p.stderr + p.stdout, "unknown task accepted")

# the time limit: a fake agent that leaves children behind; a check that hangs
import time
fake = WORK + "/fakeset"
shutil.rmtree(fake, ignore_errors=True)
for tid, check_src in (("t-slow", "import sys\nprint('fail: nothing done')\nsys.exit(1)\n"),
                       ("t-hang", "import os, subprocess, time\nc = subprocess.Popen(['sleep', '300'])\nopen(%r, 'a').write('%%d %%d\\n' %% (os.getpid(), c.pid))\ntime.sleep(300)\n" % (WORK + "/hang.pids"))):
    os.makedirs("%s/%s/starter" % (fake, tid))
    open("%s/%s/meta" % (fake, tid), "w").write("id = %s\ncategory = coding\nmax_rounds = 3\ntime_limit_s = 2\napproval = never\n" % tid)
    open("%s/%s/task.md" % (fake, tid), "w").write("do it\n")
    open("%s/%s/starter/AGENTS.md" % (fake, tid), "w").write("# x\n")
    open("%s/%s/check" % (fake, tid), "w").write(check_src)
pidfile = WORK + "/fake.pids"
if os.path.exists(pidfile):
    os.remove(pidfile)
fake_agent = WORK + "/fake-agent.sh"
open(fake_agent, "w").write("#!/bin/sh\n(sleep 300 & echo $! >> %s; sleep 300 & echo $! >> %s; sleep 300 & echo $! >> %s; wait) &\necho $! >> %s\nsleep 300 & echo $! >> %s\nwait\n" % ((pidfile,) * 5))
os.chmod(fake_agent, 0o755)
shutil.rmtree(WORK + "/slow", ignore_errors=True)
t0 = time.monotonic()
try:
    p = subprocess.run([sys.executable, "-I", RUNNER, "--agent", fake_agent, "--url", "http://127.0.0.1:1", "--out", WORK + "/slow", "--set", fake,
                        "--tasks", "t-slow,t-hang", "--grace", "2", "--check-timeout", "3", "--agent-commit", "test"], capture_output=True, text=True, timeout=60)
except subprocess.TimeoutExpired:
    check(False, "the runner did not end within 60 s after the time limit (a child of the agent kept it waiting)")
    p = subprocess.CompletedProcess([], 1, "", "")
took = time.monotonic() - t0
rows = {json.loads(l)["task"]: json.loads(l) for l in open(WORK + "/slow/results-fakeset.jsonl")} if os.path.exists(WORK + "/slow/results-fakeset.jsonl") else {}
check(len(rows) == 2, "time limit run: %d rows: %r %r" % (len(rows), p.stdout[-200:], p.stderr[-300:]))
for t, r in rows.items():
    check(r["agent_timed_out"] is True and r["end_reason"] == "runner time limit" and r["pass"] is False and r["agent_group_left_running"] is False, "timeout row %s: %r" % (t, r))
    check(r["wall_s"] < 2 + 2 + 3, "timeout wall %s: %s" % (t, r["wall_s"]))
check(rows.get("t-hang", {}).get("check_timed_out") is True and "did not end" in rows.get("t-hang", {}).get("reason", ""), "a hanging check: %r" % (rows.get("t-hang"),))
pids = [int(x) for x in open(pidfile).read().split()] if os.path.exists(pidfile) else []
hang = [int(x) for x in open(WORK + "/hang.pids").read().split()] if os.path.exists(WORK + "/hang.pids") else []
check(len(hang) >= 2, "the hanging check recorded %d pids" % len(hang))
check(len(pids) >= 3, "the fake agent started %d processes" % len(pids))
alive = []
for pid in pids + hang:
    try:
        os.kill(pid, 0)
        st = open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()[0]
        if st != "Z":
            alive.append(pid)
    except (ProcessLookupError, FileNotFoundError):
        pass
check(not alive, "processes of the agent's group are left: %r" % (alive,))
check(took < 60, "the runner took %.0f s" % took)

# an agent that ends by itself but leaves a child behind that holds its output open: the runner neither waits for it nor leaves it
pid2 = WORK + "/leaver.pids"
if os.path.exists(pid2):
    os.remove(pid2)
leaver = WORK + "/leaver.sh"
open(leaver, "w").write("#!/bin/sh\nsleep 300 &\necho $! > %s\nexit 0\n" % pid2)
os.chmod(leaver, 0o755)
t0 = time.monotonic()
try:
    subprocess.run([sys.executable, "-I", RUNNER, "--agent", leaver, "--url", "http://127.0.0.1:1", "--out", WORK + "/leave", "--set", fake, "--tasks", "t-slow",
                    "--agent-commit", "test"], capture_output=True, text=True, timeout=60)
except subprocess.TimeoutExpired:
    check(False, "the runner waited for the child of an agent that had ended")
left_pid = int(open(pid2).read()) if os.path.exists(pid2) else 0
gone = True
try:
    os.kill(left_pid, 0)
    gone = open("/proc/%d/stat" % left_pid).read().rsplit(")", 1)[1].split()[0] == "Z"
except (ProcessLookupError, FileNotFoundError):
    pass
check(left_pid and gone and time.monotonic() - t0 < 30, "a child of an agent that had ended is still running (pid %d)" % left_pid)
for pid in pids + hang + [left_pid]:  # whatever is left is not left running by a failing test
    try:
        if pid:
            os.kill(pid, 9)
    except ProcessLookupError:
        pass

print("%d failures" % len(failures))
sys.exit(1 if failures else 0)
