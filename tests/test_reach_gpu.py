#!/usr/bin/env python3
"""A turn that reaches the GPU's dense attention limit stops cleanly when the sparse selection is off (SLUICE_GPU_SPARSE=0), and by default the limit is the context (docs/dev/testing.md, "gpu_reach").

usage: test_reach_gpu.py SLUICE_CPUDEV SERVER_CPUDEV TINY_GGUF WORKDIR [case ...]   (cases: oneshot chat server status)

The programs run the GPU backend on the OpenCL CPU device (cmake/gpu_reach.cmake). The tiny Qwen4 has indexer_budget 32 and compress ratio 4, so the GPU attends at most
32 + 4 - 1 = 35 tokens of context (2,051 for the real model). Since the long-prompt step (LP-B3) the sparse path is on by default for a context past that reach, so the stop is the behaviour of
SLUICE_GPU_SPARSE=0 (every case but `status` sets it) and `status` also checks that the default limit is the context (-c). SLUICE_TEST_LAUNCHER is put before every program (Intel SDE on a machine without AVX-VNNI-INT8).
"""
import http.client
import json
import os
import shlex
import signal
import subprocess
import sys

REACH = 35
WHY = "at most %d tokens" % REACH
CTX = "256"

cli, server_bin, model, work = sys.argv[1:5]
cases = sys.argv[5:] or ["oneshot", "chat", "server", "status"]
os.makedirs(work + "/xdg", exist_ok=True)
launcher = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
env = dict(os.environ, XDG_CONFIG_HOME=work + "/xdg", ONEAPI_DEVICE_SELECTOR="opencl:cpu", SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=work + "/sycl-cache", SLUICE_GPU_SPARSE="0")
# -b 1: a multi-row batch runs joint_matrix kernels, which the CPU device cannot build
COMMON = ["-m", model, "--no-config", "-c", CTX, "-t", "2", "-b", "1", "--draft-max", "0"]  # undrafted: a verify batch is more than one row (drafting across the reach is q4_gpu_draft_tiny)
failures = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what, flush=True)
    if not cond:
        failures.append(what)


def shown(text):
    return "".join(line for line in text.splitlines(True) if "mlock2" not in line)[-3000:]


def run(args, stdin="", extra=None):
    p = subprocess.run(launcher + [cli] + COMMON + args, input=stdin.encode(), capture_output=True, env=dict(env, **(extra or {})), timeout=1500)
    err = p.stderr.decode(errors="replace")
    if "skipped: no OpenCL CPU device" in err:
        print("skipped: no OpenCL CPU device")
        sys.exit(77)
    print("--- rc %d, stderr:\n%s---" % (p.returncode, shown(err)), flush=True)
    return p.returncode, p.stdout.decode(errors="replace"), err


def oneshot():
    rc, out, err = run(["-p", "hi", "-n", "60", "--ignore-eos", "--temp", "0"])
    check(rc == 0, "oneshot: a generation past the limit ends with status 0")
    check("generation stopped" in err and WHY in err, "oneshot: the reason is printed")
    check(bool(out.strip()), "oneshot: the text up to the limit is printed")


def chat():
    # one session: the first reply stops at the limit, the second turn does not fit and is refused, and after /reset a turn is served again
    rc, out, err = run(["-i", "--think", "off", "--ignore-eos", "-n", "60", "--temp", "0", "--stats"], "hi\nhi\n/reset\nhi\n/quit\n", {"SLUICE_TEST_REPL": "1"})
    check(rc == 0, "chat: the session ends by /quit with status 0")
    check(err.count("the reply stopped: the GPU") == 2 and WHY in err, "chat: both served replies stop with the reason")
    check("does not fit" in err, "chat: the turn that does not fit is refused with the reason")
    check(err.count("context now %d/%s" % (REACH, CTX)) == 2, "chat: each served turn leaves exactly %d tokens in the context" % REACH)


class Server:
    def __init__(self, extra=(), sparse="0"):
        reply = work + "/reply.txt"
        with open(reply, "w") as f:
            f.write("0123456789 " * 40)
        self.log = open(work + "/server.log", "w+")
        args = [server_bin] + COMMON + ["--port", "0", "--mem-target-gib", "0", "--idle-release", "0", "--preload-hot", "off", "--grow-background", "off"] + list(extra)
        senv = dict(env, SLUICE_TEST_SERVER_REPLY=reply)
        if sparse is None:
            del senv["SLUICE_GPU_SPARSE"]  # the default: on for a context past the reach
        self.p = subprocess.Popen(launcher + args, stdout=subprocess.PIPE, stderr=self.log, text=True, env=senv, start_new_session=True)
        line = self.p.stdout.readline()
        if not line.startswith("listening "):
            sys.exit("server did not start: " + self.text())
        self.port = int(line.split()[1])

    def text(self):
        self.log.flush()
        self.log.seek(0)
        return shown(self.log.read())

    def request(self, method, path, body=None, anthropic=True):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        headers = {"Content-Type": "application/json"}
        if anthropic:
            headers["anthropic-version"] = "2023-06-01"
        c.request(method, path, None if body is None else json.dumps(body), headers)
        r = c.getresponse()
        return r.status, r.read().decode()

    def context(self):
        return json.loads(self.request("GET", "/v1/sluice/status")[1])["context"]

    def used(self):
        return self.context()["used"]

    def stop(self):
        if self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGKILL)
        self.p.wait()


def events(data):
    return [json.loads(line[6:]) for line in data.splitlines() if line.startswith("data: {")]


# both return (status, body, finish, detail, prompt + completion tokens)
def openai(s, stream, n):
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": n, "temperature": 0, "stream": stream, "reasoning_effort": "off"}
    if stream:
        body["stream_options"] = {"include_usage": True}
    st, data = s.request("POST", "/v1/chat/completions", body)
    if st != 200:
        return st, data, None, None, 0
    if stream:
        ev = events(data)
        last = [c for e in ev for c in e.get("choices", []) if c.get("finish_reason")]
        usage = [e["usage"] for e in ev if e.get("usage")]
        c, u = (last[0] if last else {}), (usage[0] if usage else {})
    else:
        d = json.loads(data)
        c, u = d["choices"][0], d["usage"]
    return st, data, c.get("finish_reason"), c.get("sluice_finish_detail"), u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)


def anthropic(s, stream, n):
    st, data = s.request("POST", "/v1/messages", {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": n, "temperature": 0, "stream": stream,
                                                  "thinking": {"type": "disabled"}})
    if st != 200:
        return st, data, None, None, 0
    if stream:
        d = [e for e in events(data) if e.get("type") == "message_delta"]
        delta, u = (d[0]["delta"], d[0]["usage"]) if d else ({}, {})
    else:
        delta = json.loads(data)
        u = delta["usage"]
    total = u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0) + u.get("output_tokens", 0)
    return st, data, delta.get("stop_reason"), delta.get("sluice_finish_detail"), total


# a prompt that fits the limit but leaves no room for the turn's end (2 tokens here): an empty answer ends with the reason, and the turn end is not decoded past the limit
def edge(s):
    for k in range(1, 40):
        messages = [{"role": "user", "content": "hi" + " a" * k}]
        st, data = s.request("POST", "/v1/messages/count_tokens", {"model": "m", "messages": messages, "thinking": {"type": "disabled"}})
        n = json.loads(data)["input_tokens"]
        if n >= REACH - 1:
            break
    check(n in (REACH - 1, REACH), "server: a prompt of %d or %d tokens for the edge case (got %d)" % (REACH - 1, REACH, n))
    st, data = s.request("POST", "/v1/messages", {"model": "m", "messages": messages, "max_tokens": 20, "temperature": 0, "thinking": {"type": "disabled"}})
    d = json.loads(data)
    check(st == 200 and d.get("stop_reason") == "max_tokens" and WHY in d.get("sluice_finish_detail", "") and d["usage"]["output_tokens"] == 0,
          "server: a prompt at the limit gets an empty answer with the reason (status %d, %s)" % (st, data[:300]))
    check(s.p.poll() is None and s.used() == n, "server: the slot then holds the prompt only")


def server():
    s = Server()
    try:
        for api, fn, length in (("openai", openai, "length"), ("anthropic", anthropic, "max_tokens")):
            for stream in (False, True):
                name = "server %s %s" % (api, "stream" if stream else "whole")
                try:
                    st, data, finish, detail, total = fn(s, stream, 200)
                    check(st == 200 and finish == length, "%s: finish %r at the limit (status %d, got %r)" % (name, length, st, finish))
                    check(detail is not None and WHY in detail, "%s: the reason is in the answer (got %r)" % (name, detail))
                    used = s.used()
                    check(used == REACH and 0 < used - total <= 3, "%s: the slot holds prompt, answer and turn end, %d tokens (used %s, usage %s)" % (name, REACH, used, total))
                    st, data, finish, detail, total = fn(s, stream, 2)
                    check(st == 200 and finish == length and detail is None, "%s: the next request is served, without a reason (status %d, %r, %r)" % (name, st, finish, detail))
                except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
                    check(False, "%s: %s: %s" % (name, type(e).__name__, e))
        if s.p.poll() is None:
            st, data = s.request("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi " * 60}], "max_tokens": 2, "reasoning_effort": "off"})
            check(st == 400 and "context_full" in data and WHY in data, "server: a prompt past the limit is refused with the reason, before the slot is touched (status %d, %s)" % (st, data[:300]))
            edge(s)
            check("stopped in the answer after" in s.text(), "server: the log says where the answer stopped")
        check(s.p.poll() is None, "server: the server is still running")
        print("--- server log:\n%s---" % s.text())
    finally:
        s.stop()


# what a client is told the context holds: the GPU's limit where it is smaller than -c (only with the sparse selection off), else -c. sluice-agent takes its /compact threshold from /v1/models (meta.n_ctx).
def status():
    for path, extra, sparse, limit in (("GPU, SLUICE_GPU_SPARSE=0", (), "0", REACH), ("GPU, default", (), None, int(CTX)), ("CPU", ("--cpu",), "0", int(CTX))):
        s = Server(extra, sparse)
        try:
            c = s.context()
            check(c.get("limit") == limit, "status %s: context.limit is %d (got %r)" % (path, limit, c.get("limit")))
            check(c.get("configured") == int(CTX), "status %s: context.configured is -c (got %r)" % (path, c.get("configured")))
            n = json.loads(s.request("GET", "/v1/models", anthropic=False)[1])["data"][0]["meta"]["n_ctx"]
            check(n == limit, "status %s: meta.n_ctx of /v1/models is %d (got %r)" % (path, limit, n))
            m = json.loads(s.request("GET", "/v1/models")[1])["data"][0]["max_input_tokens"]
            check(m == limit, "status %s: max_input_tokens of the Anthropic list is %d (got %r)" % (path, limit, m))
        finally:
            s.stop()


for case in cases:
    try:
        {"oneshot": oneshot, "chat": chat, "server": server, "status": status}[case]()
    except (OSError, http.client.HTTPException) as e:
        check(False, "%s: %s: %s" % (case, type(e).__name__, e))
print("%d failures" % len(failures))
sys.exit(1 if failures else 0)
