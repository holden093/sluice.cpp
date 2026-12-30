#!/usr/bin/env python3
"""Drafting at the end of the context: a verify batch never passes it (docs/dev/testing.md, "draft_room").

usage: test_draft_room.py SLUICE SLUICE_SERVER MAKE_SYNTH WORKDIR [case ...]   (cases: oneshot chat server)

The room of a draft batch is computed from model_context_reach: -c here, on the CPU; on the GPU (Qwen4 drafts there since Q4.9f), the attention's reach (the GPU cases are q4_gpu_draft_tiny's). Each of the three draft loops
(main.c, chat.c, bridge/engine_real.c) is driven to the end of a small context on the synthetic models; a batch that ignores the room ends the program with "context full".
SLUICE_TEST_LAUNCHER is put before every program.
"""
import http.client
import json
import os
import shlex
import signal
import subprocess
import sys

CTX = 128
DRAFT = "4"

cli, server_bin, make_synth, work = sys.argv[1:5]
cases = sys.argv[5:] or ["oneshot", "chat", "server"]
os.makedirs(work + "/xdg", exist_ok=True)
launcher = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
env = dict(os.environ, XDG_CONFIG_HOME=work + "/xdg")
made = subprocess.run(launcher + [make_synth, work], capture_output=True, text=True, env=env, check=True).stdout.split()
models = [("qwen4exp", made[0]), ("qwen4exp-single", made[2])]  # both with a draft head
failures = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what, flush=True)
    if not cond:
        failures.append(what)


def common(model):
    return ["-m", model, "--cpu", "--no-config", "--cache-mib", "64", "-c", str(CTX), "-b", "64", "-t", "2", "--draft-max", DRAFT]


def run(model, args, stdin="", extra=None):
    p = subprocess.run(launcher + [cli] + common(model) + args, input=stdin.encode(), capture_output=True, env=dict(env, **(extra or {})), timeout=600)
    err = p.stderr.decode(errors="replace")
    print("--- rc %d, stderr:\n%s---" % (p.returncode, "".join(l for l in err.splitlines(True) if "mlock2" not in l)[-1200:]), flush=True)
    return p.returncode, err


def oneshot(name, model):
    rc, err = run(model, ["-p", "hello", "-n", "500", "--ignore-eos", "--temp", "0", "--stats"])
    check(rc == 0 and "context full at %d tokens" % CTX in err, "oneshot %s: the reply stops at the end of the context (status %d)" % (name, rc))
    check(" drafted" in err and " 0 drafted" not in err, "oneshot %s: the head drafted" % name)


def chat(name, model):
    rc, err = run(model, ["-i", "--think", "off", "--ignore-eos", "-n", "500", "--temp", "0"], "hi\n/quit\n", {"SLUICE_TEST_REPL": "1"})
    check(rc == 0 and "context full at %d tokens" % CTX in err, "chat %s: the reply stops at the end of the context and the session goes on (status %d)" % (name, rc))


def server(name, model):
    reply = work + "/reply.txt"
    with open(reply, "w") as f:
        f.write("0123456789 " * 60)
    log = open(work + "/server-%s.log" % name, "w")
    p = subprocess.Popen(launcher + [server_bin] + common(model) + ["--port", "0", "--mem-target-gib", "0", "--idle-release", "0"], stdout=subprocess.PIPE, stderr=log, text=True,
                         env=dict(env, SLUICE_TEST_SERVER_REPLY=reply), start_new_session=True)
    try:
        line = p.stdout.readline()
        if not line.startswith("listening "):
            check(False, "server %s: did not start" % name)
            return
        port = int(line.split()[1])

        def request(method, path, body=None):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
            c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())

        try:
            for n in (1, 2):
                st, d = request("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 500, "temperature": 0, "reasoning_effort": "off"})
                finish = d["choices"][0]["finish_reason"] if st == 200 else d
                used = request("GET", "/v1/sluice/status")[1]["context"]["used"]
                check(st == 200 and finish == "length" and CTX - 8 <= used <= CTX, "server %s, request %d: 'length' at the end of the context (status %d, %r, used %s)" % (name, n, st, finish, used))
            drafted = request("GET", "/v1/sluice/status")[1]["drafting"]["drafted"]
            check(drafted > 0, "server %s: the head drafted" % name)
        except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
            check(False, "server %s: %s: %s" % (name, type(e).__name__, e))
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        log.close()
        with open(log.name, errors="replace") as f:
            print("--- server log:\n%s---" % "".join(l for l in f if "mlock2" not in l)[-1200:], flush=True)


for case in cases:
    for name, model in models:
        {"oneshot": oneshot, "chat": chat, "server": server}[case](name, model)
print("%d failures" % len(failures))
sys.exit(1 if failures else 0)
