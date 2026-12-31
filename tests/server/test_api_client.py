#!/usr/bin/env python3
"""Conformance of the server (with the stand-in engine) to docs/dev/server-api.md, over TCP and the Unix socket.

Usage: test_api_client.py <test_api_main binary> <work dir>
"""
import http.client
import json
import os
import re
import select
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time

LAUNCHER = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
SOCK = "run/sluice/server.sock"


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=10)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def check(ok, what):
    if not ok:
        raise AssertionError(what)


class Server:
    def __init__(self, binary, *args):
        self.log = []
        self.p = subprocess.Popen(LAUNCHER + [binary, "--port", "0", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if not select.select([self.p.stdout], [], [], 10)[0]:
            self.p.kill()
            raise AssertionError("no start line")
        line = self.p.stdout.readline()
        if not line.startswith("listening "):
            self.p.kill()
            raise AssertionError("did not start: %r %r" % (line, self.p.communicate()[1]))
        self.port = int(line.split()[1])
        self.reader = threading.Thread(target=lambda: self.log.extend(self.p.stderr), daemon=True)
        self.reader.start()

    def tcp(self):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)

    def unix(self):
        return UnixConnection(SOCK)

    def wait_log(self, text, seconds=5):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            for line in list(self.log):
                if text in line:
                    return line
            time.sleep(0.005)
        raise AssertionError("no %r in the log: %r" % (text, self.log[-10:]))

    def stop(self):
        self.p.send_signal(signal.SIGTERM)
        try:
            check(self.p.wait(timeout=10) == 0, "exit %r: %r" % (self.p.returncode, self.log[-30:]))
        finally:
            if self.p.poll() is None:
                self.p.kill()
            self.reader.join(5)


def get(conn, path, method="GET"):
    conn.request(method, path)
    r = conn.getresponse()
    return r.status, dict(r.getheaders()), r.read()


def post(conn, body, path="/v1/chat/completions"):
    conn.request("POST", path, body=body if isinstance(body, (bytes, str)) else json.dumps(body),
                 headers={"Content-Type": "application/json"})


def ask(conn, text, **extra):
    post(conn, {"messages": [{"role": "user", "content": text}], **extra})


def answer(conn):
    r = conn.getresponse()
    data = r.read()
    return r.status, dict(r.getheaders()), json.loads(data)


def error_of(body, kind):
    e = body["error"]
    check(e["type"] == kind and e["message"] and e["hint"], "error shape %r" % body)
    return e


def events(conn, text, **extra):
    """The data payloads of a streamed answer, with the framing checked."""
    ask(conn, text, stream=True, **extra)
    r = conn.getresponse()
    check(r.status == 200 and r.getheader("Content-Type") == "text/event-stream", "stream headers %d" % r.status)
    raw = r.read().decode()
    check(raw.endswith("\n\n"), "the stream ends at an event boundary: %r" % raw[-50:])
    out = []
    for block in raw[:-2].split("\n\n"):
        if block.startswith(":"):
            continue
        check(block.startswith("data: ") and "\n" not in block, "one data line per event: %r" % block)
        out.append(block[6:])
    return out


def chunks_of(payloads, model="sluice"):
    check(payloads[-1] == "[DONE]", "[DONE] last: %r" % payloads[-1])
    chunks = [json.loads(p) for p in payloads[:-1]]
    for c in chunks:
        check(c["object"] == "chat.completion.chunk" and c["id"] == chunks[0]["id"] and c["id"].startswith("chatcmpl-"),
              "chunk id and object %r" % c)
        check(c["model"] == model and isinstance(c["created"], int), "chunk model %r" % c)
    body = [c for c in chunks if c["choices"]]
    check(body[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}, "the first delta is the role")
    for c in body[:-1]:
        check(c["choices"][0]["finish_reason"] is None and c["choices"][0]["index"] == 0, "no early finish")
    return chunks, [c["choices"][0]["delta"] for c in body], body[-1]["choices"][0]["finish_reason"]


def usage_ok(u):
    check(u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"], "usage total %r" % u)
    check(u["prompt_tokens"] > 0 and u["prompt_tokens_details"]["cached_tokens"] >= 0, "usage %r" % u)
    return u


def test_basic_endpoints(s, make):
    conn = make()
    status, _, body = get(conn, "/health")
    check(status == 200 and json.loads(body) == {"status": "ok", "state": "ready"}, "health %r" % body)
    status, _, body = get(conn, "/health?x=1", "HEAD")
    check(status == 200 and body == b"", "HEAD health")
    status, _, body = get(conn, "/v1/models")
    data = json.loads(body)
    check(status == 200 and data["object"] == "list", "models")
    ids = [m["id"] for m in data["data"]]
    check(ids[0] == "sluice" and "sluice:planner" in ids and len(ids) == len(set(ids)), "model ids %r" % ids)
    check(all(m["object"] == "model" and m["owned_by"] == "sluice" for m in data["data"]), "model objects")
    created = {m.get("created") for m in data["data"]}
    check(len(created) == 1 and type(next(iter(created))) is int and 0 <= time.time() - next(iter(created)) < 3600,
          "created: the server's start, in seconds %r" % created)
    meta = data["data"][0]["meta"]
    check(meta["file"] and meta["quantization"] and meta["sha256"] is None and meta["n_ctx"] > 0, "meta %r" % meta)
    status, _, body = get(conn, "/v1/sluice/status")
    st = json.loads(body)
    check(status == 200 and st["api_version"] == 1 and st["state"] == "ready" and st["queue"] == {"waiting": 0},
          "status %r" % st)
    check(st["model"]["file"] == meta["file"] and st["context"]["limit"] == meta["n_ctx"], "status model")
    check(st["context"]["configured"] == st["context"]["limit"], "status context %r" % st["context"])  # the stand-in has no GPU: the whole context is usable
    check(st["speed"]["generation_last"] > 0 and "generation_live" not in st["speed"], "status speed")
    check(st["expert_cache"]["phase"] == "steady" and st["expert_cache"]["events"][0]["kind"] == "grow", "status cache")
    check(st["memory"]["available_bytes"] > 0 and "cgroup_limit_bytes" not in st["memory"], "status memory")
    check(st["gpu"]["throttled"] is False and st["thinking"]["levels"] and "drafting" not in st, "status gpu, thinking")

    for path, method, allow in [("/health", "POST", "GET, HEAD"), ("/v1/models", "DELETE", "GET, HEAD"),
                                ("/v1/chat/completions", "GET", "POST"), ("/v1/sluice/events", "HEAD", "GET")]:
        status, headers, body = get(conn, path, method)
        check(status == 405 and headers["Allow"] == allow, "405 for %s %s: %d" % (method, path, status))
        if method != "HEAD":
            error_of(json.loads(body), "method_not_allowed")
    for path in ["/v1/completions", "/metrics/x", "/v1/sluice/cancel", "/health/x"]:
        status, _, body = get(conn, path)
        check(status == 404, "404 for %s" % path)
        error_of(json.loads(body), "not_found")


def test_answers(s, make):
    conn = make()
    ask(conn, "hello there")
    status, headers, body = answer(conn)
    check(status == 200 and headers["Content-Type"] == "application/json", "answer status")
    check(body["object"] == "chat.completion" and body["model"] == "sluice" and body["id"].startswith("chatcmpl-"), "answer")
    choice = body["choices"][0]
    check(choice["message"] == {"role": "assistant", "content": "You said: hello there"} and
          choice["finish_reason"] == "stop" and choice["index"] == 0, "message %r" % choice)
    usage_ok(body["usage"])

    chunks, deltas, finish = chunks_of(events(conn, "hello there"))
    check("".join(d.get("content", "") for d in deltas) == "You said: hello there" and finish == "stop", "streamed text")
    check(len(deltas) > 3 and all("usage" not in c for c in chunks), "several pieces, no usage unasked")
    chunks, _, _ = chunks_of(events(conn, "hello there", stream_options={"include_usage": True}))
    check(chunks[-1]["choices"] == [] and all("usage" in c and c["usage"] is None for c in chunks[:-1]),
          "usage null, then the usage in the last chunk %r" % chunks[0])
    usage_ok(chunks[-1]["usage"])
    check(chunks[-2]["choices"][0]["finish_reason"] == "stop", "the usage chunk comes after the finish")
    check(chunks[-1]["usage"]["completion_tokens"] > 0 and "cached_tokens" in chunks[-1]["usage"]["prompt_tokens_details"],
          "usage fields")
    chunks, _, _ = chunks_of(events(conn, "hello there", stream_options={"include_usage": False}))
    check(all("usage" not in c and c["choices"] for c in chunks), "no usage chunk when false")

    ask(conn, "stub:reasoning", model="sluice:planner")
    status, _, body = answer(conn)
    m = body["choices"][0]["message"]
    check(m["reasoning_content"] and m["reasoning"] == m["reasoning_content"] and m["content"], "reasoning %r" % m)
    check(body["model"] == "sluice:planner", "the preset is named")
    _, deltas, finish = chunks_of(events(conn, "stub:reasoning", preset="planner"), model="sluice:planner")
    kinds = ["r" if "reasoning_content" in d else "c" for d in deltas[1:] if d]
    check(kinds == sorted(kinds, reverse=True) and "r" in kinds and "c" in kinds, "thinking before the answer %r" % kinds)
    check(all(d["reasoning"] == d["reasoning_content"] for d in deltas if "reasoning_content" in d), "both fields")
    check("".join(d.get("content", "") for d in deltas) == m["content"], "same answer streamed")

    tools = [{"type": "function", "function": {"name": "list_dir", "parameters": {"type": "object"}}}]
    ask(conn, "stub:tool", tools=tools)
    status, _, body = answer(conn)
    choice = body["choices"][0]
    call = choice["message"]["tool_calls"][0]
    check(choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None, "tool finish %r" % choice)
    check(call["id"] and call["type"] == "function" and call["function"]["name"] == "list_dir", "call %r" % call)
    check(json.loads(call["function"]["arguments"]) == {"path": "src/main.c"}, "arguments")
    _, deltas, finish = chunks_of(events(conn, "stub:tool", tools=tools))
    parts = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
    check(finish == "tool_calls" and len(parts) == 2, "two tool deltas")
    check(parts[0]["index"] == 0 and parts[0]["type"] == "function" and parts[0]["id"] and
          parts[0]["function"]["name"] == "list_dir", "first tool delta %r" % parts[0])
    check(set(parts[1]) == {"index", "function"} and set(parts[1]["function"]) == {"arguments"}, "later delta %r" % parts[1])
    check("".join(p["function"]["arguments"] for p in parts) == call["function"]["arguments"], "joined arguments")

    ask(conn, "stub:slow=9,1", max_tokens=3)
    status, _, body = answer(conn)
    check(body["choices"][0]["finish_reason"] == "length" and body["usage"]["completion_tokens"] == 3, "length")
    ask(conn, "one STOP two", stop=["STOP"])
    status, _, body = answer(conn)
    check(body["choices"][0]["message"]["content"] == "You said: one " and
          body["choices"][0]["finish_reason"] == "stop", "stop %r" % body)

    ask(conn, "stub:request", temperature=0.5, top_k=3, top_p=0.9, min_p=0.1, presence_penalty=1, seed=42,
        max_completion_tokens=100, reasoning_effort="low", chat_template_kwargs={"enable_thinking": False},
        stop="zzz", tools=tools, model="sluice:coder", something_new=True)
    status, _, body = answer(conn)
    got = json.loads(body["choices"][0]["message"]["content"])
    check(got == {"messages": 1, "preset": "coder", "reasoning_effort": "low", "enable_thinking": 0, "temperature": 0.5,
                  "top_p": 0.9, "top_k": 3, "min_p": 0.1, "presence_penalty": 1, "seed": 42, "max_tokens": 100,
                  "stop": ["zzz"], "tools": tools}, "the engine got %r" % got)


def test_tools(s, make):
    tools = [{"type": "function", "function": {"name": "list_dir", "parameters": {"type": "object"}}},
             {"type": "function", "function": {"name": "read_file"}}]
    user = {"role": "user", "content": "stub:two_tools"}
    conn = make()
    post(conn, {"messages": [user], "tools": tools})
    choice = answer(conn)[2]["choices"][0]
    message = choice["message"]
    calls = message["tool_calls"]
    check(choice["finish_reason"] == "tool_calls" and message["content"] is None and len(calls) == 2, "two calls %r" % choice)
    check([c["function"]["name"] for c in calls] == ["list_dir", "read_file"] and calls[0]["id"] != calls[1]["id"],
          "names and ids %r" % calls)

    post(conn, {"messages": [user], "tools": tools, "stream": True})
    r = conn.getresponse()
    raw = r.read().decode()
    chunks = [json.loads(x[6:]) for x in raw.split("\n\n")[:-1] if x != "data: [DONE]"]
    parts = [c["choices"][0]["delta"]["tool_calls"][0] for c in chunks
             if c["choices"] and "tool_calls" in c["choices"][0]["delta"]]
    check(sorted({p["index"] for p in parts}) == [0, 1] and len(parts) == 4, "indices %r" % parts)
    joined = {}
    for p in parts:
        j = joined.setdefault(p["index"], {"arguments": ""})
        j["arguments"] += p["function"]["arguments"]
        for key in ("id", "type"):
            if key in p:
                check(key not in j, "%s sent twice" % key)
                j[key] = p[key]
        if "name" in p["function"]:
            j["name"] = p["function"]["name"]
    for i, call in enumerate(calls):
        check(joined[i] == {"id": call["id"], "type": "function", "name": call["function"]["name"],
                            "arguments": call["function"]["arguments"]}, "joined call %d: %r" % (i, joined[i]))

    # the history back, as received, with one result for each call
    history = [user, message] + [{"role": "tool", "tool_call_id": c["id"], "content": "result%d" % i}
                                 for i, c in enumerate(calls)]
    post(conn, {"messages": history, "tools": tools})
    status, _, body = answer(conn)
    check(status == 200 and body["choices"][0]["message"]["content"] == "The tool said: result0 | result1" and
          body["choices"][0]["finish_reason"] == "stop", "round trip %r" % body)
    _, deltas, finish = chunks_of(events_of(conn, {"messages": history, "tools": tools}))
    check("".join(d.get("content", "") for d in deltas) == "The tool said: result0 | result1" and finish == "stop",
          "streamed round trip")

    def named(name):
        return {"type": "function", "function": {"name": name}}

    def called(request):
        post(conn, request)
        status, _, body = answer(conn)
        check(status == 200, "%d for %r" % (status, body))
        choice = body["choices"][0]
        names = [c["function"]["name"] for c in choice["message"].get("tool_calls", [])]
        check(choice["finish_reason"] == ("tool_calls" if names else "stop"), "finish %r" % choice)
        return names

    plain = {"messages": [{"role": "user", "content": "just talk"}], "tools": tools}
    wants = {"messages": [{"role": "user", "content": "stub:two_tools"}], "tools": tools}
    check(called(plain) == [] and called(dict(plain, tool_choice="auto")) == [], "auto: the model decides")
    check(called(dict(wants, tool_choice="auto")) == ["list_dir", "read_file"], "auto: calls")
    check(called(dict(wants, tool_choice="none")) == [], "none: no call, though the model would")
    check(called(dict(plain, tool_choice="required")) == ["list_dir"], "required: the first tool")
    check(called(dict(plain, tool_choice=named("read_file"))) == ["read_file"], "named")
    check(called(dict(wants, tool_choice=named("read_file"))) == ["read_file"], "named: only that one")
    check(called({"messages": history, "tools": tools, "tool_choice": "required"}) == ["list_dir", "read_file"], "required after results: a call again")
    _, deltas, finish = chunks_of(events_of(conn, dict(plain, tool_choice=named("read_file"))))
    first = next(d["tool_calls"][0] for d in deltas if "tool_calls" in d)
    check(finish == "tool_calls" and first["function"]["name"] == "read_file", "named, streamed")
    chunks = [json.loads(x) for x in events_of(conn, dict(wants, stream_options={"include_usage": True}))[:-1]]
    check(all(c["usage"] is None for c in chunks[:-1]) and chunks[-1]["usage"]["completion_tokens"] > 0 and
          len(chunks) > 5, "usage null on tool deltas too")

    for extra in ({"tools": tools + tools[:1]}, {"tool_choice": named("nothing")}, {"tool_choice": "required", "tools": []},
                  {"messages": [user, {"role": "tool", "tool_call_id": "nobody", "content": "x"}]}):
        post(conn, dict({"messages": [user], "tools": tools}, **extra))
        status, _, body = answer(conn)
        check(status == 400, "400 for %r" % extra)
        error_of(body, "invalid_request")


def events_of(conn, request):
    post(conn, dict(request, stream=True))
    raw = conn.getresponse().read().decode()
    return [x[6:] for x in raw.split("\n\n") if x.startswith("data: ")]


def test_errors(s, make):
    conn = make()
    for body in ["{", "{}", json.dumps({"messages": [{"role": "user"}]}),
                 json.dumps({"messages": [{"role": "user", "content": "x"}], "tool_choice": "required"})]:
        post(conn, body)
        status, _, got = answer(conn)
        check(status == 400, "400 for %r" % body)
        error_of(got, "invalid_request")
    for stream in (False, True):
        for text, status_want, kind in [("stub:error", 500, "server_error"), ("stub:context_full", 400, "context_full")]:
            ask(conn, text, stream=stream)
            status, _, got = answer(conn)
            check(status == status_want, "%s gives %d" % (text, status))
            error_of(got, kind)
    payloads = events(conn, "stub:late_error")
    check("[DONE]" not in payloads, "no [DONE] after an error")
    error_of(json.loads(payloads[-1]), "server_error")
    check(len(payloads) == 3, "role, one piece, the error: %r" % payloads)
    ask(conn, "stub:late_error")
    status, _, got = answer(conn)
    check(status == 500, "late error without a stream")
    error_of(got, "server_error")
    ask(conn, "after the errors")
    check(answer(conn)[0] == 200, "the slot is free again")

    big = make()
    try:
        post(big, b'{"messages":[{"role":"user","content":"' + b"a" * (32 << 20) + b'"}]}')
    except BrokenPipeError:
        pass
    status, _, got = answer(big)
    check(status == 413, "oversized body %d" % status)
    error_of(got, "too_large")


def test_default_body_cap(s):
    """Exact 32 MiB body is accepted; 32 MiB + 1 byte chunked is 413; server stays healthy."""
    cap = 32 * 1024 * 1024
    head = b'{"messages":[{"role":"user","content":"ok"}]}'
    exact = head + b" " * (cap - len(head))
    conn = s.tcp()
    post(conn, exact)
    status, _, body = answer(conn)
    check(status == 200 and body["choices"][0]["message"]["content"] == "You said: ok",
          "exact 32 MiB status %d" % status)
    del exact

    def gen_over_chunked():
        block = b"a" * 65536
        sent = 0
        while sent < cap:
            yield block
            sent += len(block)
        yield b"x"

    c = s.tcp()
    try:
        c.request("POST", "/v1/chat/completions", body=gen_over_chunked(),
                  headers={"Content-Type": "application/json"}, encode_chunked=True)
    except (BrokenPipeError, ConnectionResetError):
        pass
    status, _, got = answer(c)
    check(status == 413, "chunked 32 MiB + 1 status %d" % status)
    error_of(got, "too_large")
    check(get(s.tcp(), "/health")[0] == 200, "health after 413")


def test_absolute_form(s):
    for target in ["http://evil.example/health", "http://localhost/health", "health"]:
        c = socket.create_connection(("127.0.0.1", s.port), timeout=5)
        c.sendall(("GET %s HTTP/1.1\r\nHost: localhost\r\n\r\n" % target).encode())
        data = b""
        while True:
            piece = c.recv(4096)
            if not piece:
                break
            data += piece
        c.close()
        check(data.startswith(b"HTTP/1.1 400 "), "%s: %r" % (target, data[:40]))


def test_browser_rules(s, make):
    """A web page can send a simple POST to localhost without asking first; these rules stop it, on TCP only."""
    tcp = not isinstance(make(), UnixConnection)
    tag = "browser-" + make.__name__
    chat = "/v1/chat/completions"

    def send(headers, text, method="POST", path=chat):
        conn = make()
        body = json.dumps({"messages": [{"role": "user", "content": text}]}) if method == "POST" else None
        conn.request(method, path, body=body, headers=headers)
        r = conn.getresponse()
        data = r.read()
        check(not [h for h, _ in r.getheaders() if h.lower().startswith("access-control-")], "a CORS header was sent")
        return r.status, data

    def expect(want, headers, text, **kw):
        status, data = send(headers, text, **kw)
        want = want if tcp else 200
        check(status == want, "%r gives %d, expected %d" % (headers, status, want))
        if status != 200 and kw.get("method") != "OPTIONS":
            error_of(json.loads(data), "invalid_request")

    for kind in [None, "text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x",
                 "application/jsonx", "text/plain; application/json", "application/json, text/plain",
                 "application/json; boundary=x"]:
        expect(415, {"Content-Type": kind} if kind else {}, "refused-" + tag)
    for kind in ["application/json", "Application/JSON; charset=utf-8", 'application/json ;charset="UTF-8"']:
        expect(200, {"Content-Type": kind}, "taken-" + tag)
    json_type = {"Content-Type": "application/json"}
    expect(403, dict(json_type, Origin="http://evil.example"), "refused-" + tag)
    expect(200, dict(json_type, Origin="http://localhost:3000"), "taken-" + tag)
    if tcp:
        check(send({"Origin": "http://evil.example"}, "", method="GET", path="/health")[0] == 403, "foreign GET")
        preflight = {"Origin": "http://evil.example", "Access-Control-Request-Method": "POST",
                     "Access-Control-Request-Headers": "content-type"}
        check(send(preflight, "", method="OPTIONS")[0] == 403, "foreign preflight")
        check(send(dict(preflight, Origin="http://localhost:1"), "", method="OPTIONS")[0] == 405, "local preflight")
        time.sleep(0.05)
        check(not [x for x in s.log if "refused-" + tag in x], "a refused request reached the engine")


SAMPLE = re.compile(r'^([a-z_]+)(?:\{([^}]*)\})? (\d+(?:\.\d+)?)$')


def metrics(conn, headers={}):
    """GET /metrics, parsed: {(name, labels): value}, with the format checked."""
    conn.request("GET", "/metrics", headers=headers)
    r = conn.getresponse()
    body = r.read().decode()
    check(r.status == 200 and r.getheader("Content-Type").startswith("text/plain; version=0.0.4"), "metrics %d" % r.status)
    check(body.endswith("\n"), "a final newline")
    types, helps, out = {}, set(), {}
    for line in body[:-1].split("\n"):
        if line.startswith("# HELP "):
            parts = line.split(" ", 3)
            check(len(parts) == 4 and parts[2] not in helps and parts[3], "HELP %r" % line)
            helps.add(parts[2])
        elif line.startswith("# TYPE "):
            _, _, name, kind = line.split(" ")
            check(name not in types and kind in ("counter", "gauge"), "TYPE %r" % line)
            check(kind != "counter" or name.endswith("_total"), "counter name %r" % name)
            types[name] = kind
        else:
            m = SAMPLE.match(line)
            check(m and m.group(1) in types, "sample without a TYPE: %r" % line)
            labels = tuple(sorted(re.findall(r'([a-z_]+)="([^"]*)"', m.group(2) or "")))
            check((m.group(1), labels) not in out, "twice: %r" % line)
            raw_val = m.group(3)
            out[m.group(1), labels] = float(raw_val) if "." in raw_val else int(raw_val)
    check(helps == set(types), "HELP/TYPE mismatch: %r vs %r" % (helps, set(types)))
    return out


def test_metrics(s, make):
    def value(m, name, **labels):
        return m.get((name, tuple(sorted(labels.items()))), 0)

    def requests(m, endpoint, code):
        return value(m, "sluice_requests_total", endpoint=endpoint, code=str(code))

    conn = make()
    ask(conn, "count these words")  # the slot holds this prompt and its answer from here
    answer(conn)
    before = metrics(make())
    ask(conn, "count these words")
    usage = answer(conn)[2]["usage"]
    # the same prompt again: all but its last token is reused (the stand-in can cut its state to any length)
    check(usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"] - 1, "identical prompt %r" % usage)
    ask(conn, "hello", stream=True)
    conn.getresponse().read()
    get(make(), "/nowhere/%d" % 7)
    post(conn, "{")
    check(answer(conn)[0] == 400, "400")
    after = metrics(make())
    delta = lambda f, *a, **k: f(after, *a, **k) - f(before, *a, **k)
    chat = "/v1/chat/completions"
    check(delta(requests, chat, 200) == 2 and delta(requests, chat, 400) == 1, "chat counts")
    check(delta(requests, "other", 404) == 1 and delta(requests, "/metrics", 200) == 1, "other counts")
    check(delta(value, "sluice_generated_tokens_total") > usage["completion_tokens"], "generated tokens")
    check(delta(value, "sluice_prompt_tokens_total") > usage["prompt_tokens"], "prompt tokens")
    # what the metric counts: the first request's cached tokens, and for "hello" (streamed, no usage shown) what it shares with the slot
    # of "count these words": the template's first three tokens (the begin, the thinking and the user role: the OpenAI default thinks)
    check(delta(value, "sluice_cached_tokens_total") == usage["prompt_tokens_details"]["cached_tokens"] + 3, "cached tokens of the first two")
    # the engine reports what it reused: the whole slot of the first answer (its prompt and its answer, one token per byte
    # and an end token in the stand-in) when the second request extends it, and the metric counts that number
    ask(conn, "a long enough first message")
    first = answer(conn)[2]
    reply = first["choices"][0]["message"]["content"]
    mid = metrics(make())
    post(conn, {"messages": [{"role": "user", "content": "a long enough first message"},
                             {"role": "assistant", "content": reply}, {"role": "user", "content": "more"}]})
    cached = answer(conn)[2]["usage"]["prompt_tokens_details"]["cached_tokens"]
    last = metrics(make())
    check(cached == first["usage"]["prompt_tokens"] + len(reply) + 1 and
          value(last, "sluice_cached_tokens_total") - value(mid, "sluice_cached_tokens_total") == cached,
          "cached tokens %d" % cached)
    check(value(last, "sluice_queue_length") == 0 and value(last, "sluice_active_streams", kind="chat") == 0, "idle")
    states = {k[1][0][1]: v for k, v in last.items() if k[0] == "sluice_engine_state"}
    check(states == {"starting": 0, "loading": 0, "ready": 1, "busy": 0, "cache_released": 0}, "state %r" % states)

    # Enriched metrics: cache counters grow, hit rate is a 0..1 ratio, unavailable metrics are omitted.
    check(value(last, "sluice_expert_cache_size_bytes") == 8589934592, "cache size metric")
    check(value(last, "sluice_expert_cache_target_bytes") == 8589934592, "cache target metric")
    check(value(last, "sluice_expert_cache_size_bytes_peak") == 8589934592, "cache size peak metric")
    hr = value(last, "sluice_expert_cache_hit_rate")
    check((("sluice_expert_cache_hit_rate", ()) in last) and 0.0 <= hr <= 1.0, "hit rate ratio %r" % hr)
    check(delta(value, "sluice_expert_cache_hits_total") > 0, "cache hits grew")
    check(delta(value, "sluice_expert_cache_misses_total") > 0, "cache misses grew")
    check(delta(value, "sluice_expert_cache_nvme_read_bytes_total") > 0, "cache nvme bytes grew")
    check(value(last, "sluice_decode_tokens_per_second") > 0, "decode tok/s metric")
    check(value(last, "sluice_prompt_tokens_per_second") > 0, "prompt tok/s metric")
    check(value(last, "sluice_context_used_tokens") > 0, "context used metric")
    check(value(last, "sluice_context_limit_tokens") > 0, "context limit metric")
    check(value(last, "sluice_memory_available_bytes") > 0, "mem available metric")
    check(value(last, "sluice_gpu_clock_mhz") == 1850, "gpu clock metric")
    check(("sluice_gpu_throttled", ()) in last and value(last, "sluice_gpu_throttled") == 0, "gpu throttled metric")
    for absent in ("sluice_governor_shrinks_total", "sluice_governor_grows_total",
                   "sluice_draft_offered_total", "sluice_draft_accepted_total"):
        check((absent, ()) not in last, "unavailable metric emitted: %s" % absent)

    # Monotonic context peak: a shorter prompt lowers current usage without lowering the peak.
    ask(conn, "x" * 200)
    answer(conn)
    m_long = metrics(make())
    ctx_long = value(m_long, "sluice_context_used_tokens")
    ctx_peak = value(m_long, "sluice_context_used_tokens_peak")
    check(ctx_peak >= ctx_long and ctx_long > 100, "long context %r peak %r" % (ctx_long, ctx_peak))
    ask(conn, "hi")
    answer(conn)
    m_short = metrics(make())
    check(value(m_short, "sluice_context_used_tokens") < ctx_long, "context shrank on shorter prompt")
    check(value(m_short, "sluice_context_used_tokens_peak") >= ctx_peak, "context peak stayed monotonic")

    running, waiting_one, watcher = make(), make(), make()
    ask(running, "stub:forever metrics-" + make.__name__, stream=True)
    r = running.getresponse()
    check(r.read1(100), "streaming")
    ask(waiting_one, "queued")
    until(lambda: waiting(s) == 1, "queued")
    watcher.request("GET", "/v1/sluice/events")
    check(watcher.getresponse().status == 200, "events")
    m = metrics(make())
    check(value(m, "sluice_queue_length") == 1, "queue length")
    check(value(m, "sluice_queue_length_peak") >= 1, "queue length peak while busy")
    check(value(m, "sluice_active_streams", kind="chat") == 1 and value(m, "sluice_active_streams", kind="events") == 1,
          "active streams %r" % m)
    check(value(m, "sluice_engine_state", state="busy") == 1, "busy")
    watcher.sock.shutdown(socket.SHUT_RDWR)
    watcher.close()
    r.close()
    running.close()
    check(answer(waiting_one)[0] == 200, "the queued one")
    until(lambda: value(metrics(make()), "sluice_active_streams", kind="events") == 0, "events stream not gone")
    after_drain = metrics(make())
    check(value(after_drain, "sluice_queue_length") == 0, "queue drained")
    check(value(after_drain, "sluice_queue_length_peak") >= 1, "queue length peak stayed monotonic after drain")


KEY = "k-9f2c1a7e5b-secret"


def test_key_and_bind(binary):
    with open("key", "w") as f:
        f.write(KEY + "\n")
    s = Server(binary, "--unix", SOCK, "--api-key-file", "key")
    try:
        replies = []

        def call(conn, method, path, headers={}, body=None):
            conn.request(method, path, body=body, headers=headers)
            r = conn.getresponse()
            data = r.read()
            replies.append(data + str(r.getheaders()).encode())
            return r.status, data

        good = {"Authorization": "Bearer " + KEY}
        chat = json.dumps({"messages": [{"role": "user", "content": "keyed"}]})
        json_type = {"Content-Type": "application/json"}
        check(call(s.tcp(), "GET", "/health")[0] == 200, "/health needs no key")
        for web_path in ("/", "/web/app.js", "/web/fonts/geist-latin-wght.woff2", "/web/fonts/geist-mono-latin-wght.woff2"):
            status, _ = call(s.tcp(), "GET", web_path)
            check(status == 200, "%s shell loads without key: %d" % (web_path, status))
        for method, path, body in [("GET", "/v1/models", None), ("GET", "/v1/sluice/status", None), ("GET", "/metrics", None),
                                   ("GET", "/v1/sluice/events", None), ("GET", "/v1/sluice/experts", None),
                                   ("GET", "/v1/sluice/experts/stream", None), ("POST", "/v1/chat/completions", chat),
                                   ("GET", "/nowhere", None)]:
            for auth in ({}, {"Authorization": "Bearer " + KEY[:-1] + "x"}):
                status, data = call(s.tcp(), method, path, dict(json_type, **auth), body)
                check(status == 401, "%s %s without the key: %d" % (method, path, status))
                error_of(json.loads(data), "authentication")
        check(call(s.tcp(), "GET", "/v1/models", good)[0] == 200, "the key opens")
        check(call(s.tcp(), "POST", "/v1/chat/completions", dict(json_type, **good), chat)[0] == 200, "chat with the key")
        check(call(s.unix(), "POST", "/v1/chat/completions", json_type, chat)[0] == 200, "the socket needs no key")
        message = json.dumps({"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "keyed"}]})
        versioned = dict(json_type, **{"anthropic-version": "2023-06-01"})
        for auth, want in [({"x-api-key": KEY}, 200), ({"Authorization": "Bearer " + KEY}, 200),
                           ({"x-api-key": "wrong", "Authorization": "Bearer " + KEY}, 200), ({}, 401),
                           ({"x-api-key": KEY[:-1]}, 401), ({"x-api-key": "Bearer " + KEY}, 401)]:
            status, data = call(s.tcp(), "POST", "/v1/messages", dict(versioned, **auth), message)
            check(status == want, "%r on /v1/messages: %d" % (sorted(auth), status))
            if status == 401:
                anthropic_error(json.loads(data), "authentication_error")
        check(call(s.unix(), "POST", "/v1/messages", versioned, message)[0] == 200, "messages over the socket")
        for path, method, body in [("/v1/messages/count_tokens", "POST", message), ("/v1/models", "GET", None)]:
            check(call(s.tcp(), method, path, dict(versioned, **{"x-api-key": KEY}), body)[0] == 200, path + " with the key")
            status, data = call(s.tcp(), method, path, versioned, body)
            check(status == 401, path + " without the key: %d" % status)
            anthropic_error(json.loads(data), "authentication_error")
            check(call(s.unix(), method, path, versioned, body)[0] == 200, path + " over the socket")
        status, data = call(s.tcp(), "POST", "/v1/messages/count_tokens",
                            dict(versioned, Origin="http://evil.example", **{"x-api-key": KEY}), message)
        check(status == 403, "browser rule on count_tokens %d" % status)
        m = metrics(s.tcp(), good)
        check(m["sluice_requests_total", (("code", "401"), ("endpoint", "/v1/models"))] == 3, "401 counted %r" % m)
        replies.append(str(m).encode())
        s.stop()
        check(not any(KEY[:-1].encode() in x for x in replies), "the key came back in an answer")
        check(not any(KEY[:-1] in line for line in s.log), "the key is in the log: %r" % s.log)
        check(not any("warning" in line for line in s.log), "a warning on loopback")
    finally:
        if s.p.poll() is None:
            s.p.kill()

    # No test may listen beyond loopback without a key, not even with a broken server. 192.0.2.1 is reserved for
    # documentation (RFC 5737) and belongs to no machine: binding it fails, so nothing listens whatever the server does.
    def run(*args):
        p = subprocess.run(LAUNCHER + [binary, "--port", "0", "--host", "192.0.2.1", *args], capture_output=True, text=True, timeout=10)
        check(p.returncode == 1, "started on 192.0.2.1: %r" % p.stdout)
        return p.stderr

    said = run()
    check("allow_open_bind" in said and "API key" in said and "cannot listen" not in said, "refusal: %r" % said)
    said = run("--allow-open-bind", "1")  # past the refusal, to the bind that fails
    check("cannot listen" in said and "allow_open_bind" not in said, "override: %r" % said)

    # The real start on every address, with a key, stopped as soon as the warning is there.
    s = Server(binary, "--host", "0.0.0.0", "--api-key-file", "key")
    try:
        line = s.wait_log("warning:")
        s.stop()
        check(sum("warning:" in x for x in s.log) == 1, "one warning")
        check("0.0.0.0" in line and "Set an API key" not in line and KEY not in line, "warning %r" % line)
    finally:
        if s.p.poll() is None:
            s.p.kill()


VERSION = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "anthropic")


def shape(v):
    if isinstance(v, dict):
        return {k: shape(x) for k, x in v.items()}
    if isinstance(v, list):
        return [shape(x) for x in v]
    return type(v).__name__


def message_post(conn, text, headers=VERSION, **extra):
    body = {"model": "claude-test-1", "max_tokens": 100, "messages": [{"role": "user", "content": text}], **extra}
    conn.request("POST", "/v1/messages", json.dumps(body), headers)


def message_events(raw):
    """[(event name, data)] with the framing checked; comment lines are skipped."""
    check(raw.endswith("\n\n"), "stream cut off")
    out = []
    for block in raw[:-2].split("\n\n"):
        if block.startswith(":"):
            continue
        lines = block.split("\n")
        check(len(lines) == 2 and lines[0].startswith("event: ") and lines[1].startswith("data: "), "event %r" % block)
        data = json.loads(lines[1][6:])
        check(data["type"] == lines[0][7:], "the event name is the type: %r" % block)
        out.append((lines[0][7:], data))
    return out


def anthropic_error(body, kind):
    with open(os.path.join(EXAMPLES, "error.json")) as f:
        check(shape(json.load(f)) == shape(body), "error shape %r" % body)
    check(body["type"] == "error" and body["error"]["type"] == kind and body["error"]["message"] and
          body["request_id"].startswith("req_"), "expected %s: %r" % (kind, body))


def test_messages(s, make):
    conn = make()
    message_post(conn, "hello there")
    status, headers, body = answer(conn)
    check(status == 200 and headers["request-id"].startswith("req_"), "message %d %r" % (status, headers))
    with open(os.path.join(EXAMPLES, "message.json")) as f:
        example = json.load(f)
    plain = json.loads(json.dumps(body))
    check(plain["usage"].pop("cache_read_input_tokens") == 0 and plain["usage"].pop("cache_creation_input_tokens") == 0,
          "cache fields %r" % body)
    check(shape(plain) == shape(example), "message shape %r" % body)
    check(body["id"].startswith("msg_") and body["model"] == "claude-test-1" and body["stop_reason"] == "end_turn" and
          body["content"] == [{"type": "text", "text": "You said: hello there"}], "message %r" % body)
    usage = body["usage"]
    message_post(conn, "hello there")
    check(answer(conn)[2]["id"] != body["id"], "unique ids")

    message_post(conn, "hello there", stream=True)
    r = conn.getresponse()
    check(r.status == 200 and r.getheader("Content-Type") == "text/event-stream" and r.getheader("request-id"), "stream")
    events = message_events(r.read().decode())
    with open(os.path.join(EXAMPLES, "stream.sse")) as f:
        reference = message_events(f.read())
    collapse = lambda ev: [n for i, (n, _) in enumerate(ev) if not i or ev[i - 1][0] != n]
    check(collapse(events) == collapse(reference), "event order %r" % collapse(events))
    for name, data in events:
        want = json.loads(json.dumps(next(d for n, d in reference if n == name)))
        got = json.loads(json.dumps(data))
        for u in (got.get("usage"), got.get("message", {}).get("usage")):
            if u is not None:  # fields the reference documents beside the basic example
                for key in ("cache_read_input_tokens", "cache_creation_input_tokens"):
                    u.pop(key, None)
                if name == "message_delta":
                    u.pop("input_tokens", None)
        check(shape(got) == shape(want), "%s shape %r" % (name, data))
    start = events[0][1]["message"]
    # the same prompt as the first answer's, now reused in part (the slot holds it): input_tokens is the rest, and the two add up to the prompt
    check(start["content"] == [] and start["stop_reason"] is None and
          start["usage"]["input_tokens"] + start["usage"]["cache_read_input_tokens"] == usage["input_tokens"] + usage["cache_read_input_tokens"]
          and start["model"] == "claude-test-1", "message_start %r" % start)
    text = "".join(d["delta"]["text"] for n, d in events if n == "content_block_delta")
    check(text == "You said: hello there", "streamed text %r" % text)
    delta = events[-2][1]
    check(delta["delta"] == {"stop_reason": "end_turn", "stop_sequence": None} and
          delta["usage"]["output_tokens"] == usage["output_tokens"], "message_delta %r" % delta)

    for stream in (False, True):
        message_post(conn, "stub:slow=9,1", max_tokens=3, stream=stream)
        r = conn.getresponse()
        raw = r.read().decode()
        got = message_events(raw)[-2][1]["delta"] if stream else json.loads(raw)
        check(got["stop_reason"] == "max_tokens" and got["stop_sequence"] is None, "max_tokens %r" % got)
        message_post(conn, "one STOP two", stop_sequences=["nothing", "STOP"], stream=stream)
        raw = conn.getresponse().read().decode()
        got = message_events(raw)[-2][1]["delta"] if stream else json.loads(raw)
        check(got["stop_reason"] == "stop_sequence" and got["stop_sequence"] == "STOP", "stop sequence %r" % got)
    # cached tokens are not counted twice: input_tokens is the rest of the prompt. The second request extends the first one's slot
    message_post(conn, "x", system="a long enough system prompt to be reused here")
    first = answer(conn)[2]
    reply = first["content"][0]["text"]
    message_post(conn, None, system="a long enough system prompt to be reused here",
                 messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": reply}, {"role": "user", "content": "y"}])
    u = answer(conn)[2]["usage"]
    slot = first["usage"]["input_tokens"] + first["usage"]["cache_read_input_tokens"] + len(reply) + 1
    check(u["cache_read_input_tokens"] == slot and u["input_tokens"] > 0, "cache read %r, wanted %d" % (u, slot))
    # the stand-in thinks first: the thinking is not in the answer (thinking blocks come later)
    message_post(conn, "stub:reasoning", stream=True)
    events = message_events(conn.getresponse().read().decode())
    check("".join(d["delta"]["text"] for n, d in events if n == "content_block_delta") == "Here is the answer.", "thinking")
    message_post(conn, "stub:slow=0,0")
    body = answer(conn)[2]
    check(body["content"] == [] and body["stop_reason"] == "end_turn", "empty answer %r" % body)


def test_message_errors(s, make):
    tcp = not isinstance(make(), UnixConnection)
    conn = make()

    def refused(status_want, kind, method="POST", path="/v1/messages", body=None, headers=VERSION):
        c = make()
        data = body if body is not None else json.dumps({"model": "m", "max_tokens": 5,
                                                          "messages": [{"role": "user", "content": "x"}]})
        try:
            c.request(method, path, data if method == "POST" else None, headers)
        except BrokenPipeError:
            pass
        status, headers_got, got = answer(c)
        check(status == status_want, "%s %s: %d %r, expected %d" % (method, path, status, got, status_want))
        anthropic_error(got, kind)
        check(headers_got["request-id"] == got["request_id"], "request-id %r" % headers_got)
        return got

    refused(400, "invalid_request_error", body="{")
    got = refused(400, "invalid_request_error", body=json.dumps({"max_tokens": 5, "messages": []}))
    check("model" in got["error"]["message"], "missing model %r" % got)
    refused(400, "invalid_request_error", body=json.dumps({"model": "m", "max_tokens": "5", "messages": []}))
    refused(405, "invalid_request_error", method="GET")
    refused(404, "not_found_error", path="/v1/messages/batches")
    refused(413, "request_too_large", body="x" * (32 << 20 | 1))
    if tcp:
        refused(415, "invalid_request_error", headers=dict(VERSION, **{"Content-Type": "text/plain"}))
        refused(403, "permission_error", headers=dict(VERSION, Origin="http://evil.example"))
    for stream in (False, True):
        for text, status_want, kind in [("stub:error", 500, "api_error"), ("stub:context_full", 400, "invalid_request_error")]:
            message_post(conn, text, stream=stream)
            status, _, got = answer(conn)
            check(status == status_want, "%s: %d" % (text, status))
            anthropic_error(got, kind)
    message_post(conn, "stub:late_error", stream=True)
    events = message_events(conn.getresponse().read().decode())
    check([n for n, _ in events][-1] == "error" and events[-1][1]["error"]["type"] == "api_error" and
          "message_stop" not in [n for n, _ in events], "mid-stream error %r" % events)


def test_message_leniency(s, make):
    """Real clients send fields and versions that sluice does not know: they are served."""
    name = "zz_new_" + make.__name__
    conn = make()
    for headers in (VERSION, dict(VERSION, **{"anthropic-beta": "x-2030"})):
        message_post(conn, "hi", headers=headers, **{name: {"a": 1}, "output_config": {"effort": "max", "format": {}}})
        status, _, body = answer(conn)
        check(status == 200 and body["content"][0]["text"] == "You said: hi", "unknown field %d %r" % (status, body))
    s.wait_log(name)
    # the sampling fields reach the engine, also for the version that removed them, and without any version
    for headers in (dict(VERSION, **{"anthropic-version": "2026-10-21"}), {"Content-Type": "application/json"}):
        message_post(conn, "stub:request", headers=headers, temperature=0.5, top_p=0.25, top_k=7)
        status, _, body = answer(conn)
        check(status == 200, "sampling %d %r" % (status, body))
        got = json.loads(body["content"][0]["text"])
        check((got["temperature"], got["top_p"], got["top_k"]) == (0.5, 0.25, 7), "sampling applied %r" % got)
    time.sleep(0.1)
    lines = [x for x in s.log if name in x]
    check(len(lines) == 1 and "ignored" in lines[0], "logged once: %r" % lines)


def test_ignored_field_log(binary):
    """Names from a client cannot forge log lines or fill the log."""
    s = Server(binary)
    try:
        conn = s.tcp()
        message_post(conn, "x", **{"a\nwarning: forged\x1b[2J\u009b": 1, "b" * 500: 1})
        check(answer(conn)[0] == 200, "odd names")
        for i in range(100):
            message_post(conn, "x", **{"field%d" % i: 1, "field0": 1})
            check(answer(conn)[0] == 200, "many names")
        s.stop()
        lines = [x for x in s.log if "ignored" in x]
        check(any("a?warning: forged?[2J??" in x for x in lines), "sanitised %r" % lines[:2])
        check(not any(x.startswith("warning:") for x in s.log), "a forged line")
        check(len(lines) == 65 and "no further names" in lines[-1], "at most 64 names: %d %r" % (len(lines), lines[-1:]))
        check(max(map(len, lines)) < 200, "long names are cut")
    finally:
        if s.p.poll() is None:
            s.p.kill()


MESSAGE_TOOLS = [{"name": "list_dir", "description": "d", "input_schema": {"type": "object"}},
                 {"name": "read_file", "input_schema": {"type": "object"}}]


def example(name):
    with open(os.path.join(EXAMPLES, name)) as f:
        return message_events(f.read())


def outline(events):
    """The events with their block or delta type, neighbours of one kind folded; ping left out."""
    out = []
    for name, d in events:
        kind = d.get("content_block", d.get("delta", {})).get("type")
        item = "%s:%s" % (name, kind) if kind else name
        if name != "ping" and (not out or out[-1] != item):
            out.append(item)
    return out


def blocks_of(events):
    """The content of a streamed message, as the documentation says to put it together."""
    blocks = []
    for name, d in events:
        if name == "content_block_start":
            check(d["index"] == len(blocks), "block index %r" % d)
            blocks.append(dict(d["content_block"], _open=True, _json=""))
        elif name == "content_block_delta":
            b, delta = blocks[d["index"]], d["delta"]
            check(b["_open"] and d["index"] == len(blocks) - 1, "a delta for a closed block")
            if delta["type"] == "text_delta":
                b["text"] += delta["text"]
            elif delta["type"] == "thinking_delta":
                check(not b["signature"], "thinking after the signature")
                b["thinking"] += delta["thinking"]
            elif delta["type"] == "signature_delta":
                b["signature"] += delta["signature"]
            else:
                check(delta["type"] == "input_json_delta" and b["type"] == "tool_use", "delta %r" % delta)
                b["_json"] += delta["partial_json"]
        elif name == "content_block_stop":
            check(blocks[d["index"]]["_open"], "stopped twice")
            blocks[d["index"]]["_open"] = False
    for b in blocks:
        check(not b.pop("_open"), "a block left open")
        raw = b.pop("_json")
        if b["type"] == "tool_use":
            check(b["input"] == {}, "input starts empty")
            b["input"] = json.loads(raw)
    return blocks


def test_message_tools(s, make):
    conn = make()

    def ask_message(text, **extra):
        message_post(conn, text, **extra)
        status, _, body = answer(conn)
        check(status == 200, "%d %r" % (status, body))
        return body

    def stream_message(text=None, **extra):
        message_post(conn, text, stream=True, **extra)
        r = conn.getresponse()
        check(r.status == 200, "stream %d" % r.status)
        return message_events(r.read().decode())

    body = ask_message("stub:say_tool", tools=MESSAGE_TOOLS)
    check(body["stop_reason"] == "tool_use" and [b["type"] for b in body["content"]] == ["text", "tool_use"], "%r" % body)
    call = body["content"][1]
    check(set(call) == {"type", "id", "name", "input"} and call["id"].startswith("toolu_") and call["name"] == "list_dir" and
          call["input"] == {"path": "src/main.c"}, "tool_use %r" % call)
    events = stream_message("stub:say_tool", tools=MESSAGE_TOOLS)
    check(outline(events) == outline(example("tool_stream.sse")), "tool stream %r" % outline(events))
    content = blocks_of(events)
    check(content[1]["id"].startswith("toolu_") and content[1]["id"] != call["id"], "a new id for a new answer")
    content[1]["id"] = call["id"]
    check(content == body["content"], "streamed blocks %r" % content)
    check(events[-2][1]["delta"]["stop_reason"] == "tool_use", "stop reason")
    for name, d in events:
        if name.startswith("content_block"):
            kind = d.get("content_block", d.get("delta", {})).get("type")
            want = next(w for n, w in example("tool_stream.sse") if n == name and
                        w.get("content_block", w.get("delta", {})).get("type") == kind)
            check(shape(d) == shape(want), "%s shape %r" % (name, d))

    two = ask_message("stub:two_tools", tools=MESSAGE_TOOLS)
    check([b["name"] for b in two["content"]] == ["list_dir", "read_file"] and two["content"][0]["id"] != two["content"][1]["id"],
          "two calls %r" % two)
    one = ask_message("stub:two_tools", tools=MESSAGE_TOOLS, tool_choice={"type": "auto", "disable_parallel_tool_use": True})
    check([b["type"] for b in one["content"]] == ["tool_use"], "one call %r" % one)
    check(ask_message("hi", tools=MESSAGE_TOOLS, tool_choice={"type": "any"})["content"][0]["name"] == "list_dir", "any")
    named = ask_message("hi", tools=MESSAGE_TOOLS, tool_choice={"type": "tool", "name": "read_file"})
    check(named["content"][0]["name"] == "read_file", "tool %r" % named)
    none = ask_message("stub:tool", tools=MESSAGE_TOOLS, tool_choice={"type": "none"})
    check([b["type"] for b in none["content"]] == ["text"] and none["stop_reason"] == "end_turn", "none %r" % none)

    # the round trip: the answer back as it came, with the results
    messages = [{"role": "user", "content": "stub:two_tools"}, {"role": "assistant", "content": two["content"]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": b["id"], "content": "r%d" % i}
                                             for i, b in enumerate(two["content"])]}]
    back = ask_message(None, messages=messages, tools=MESSAGE_TOOLS)
    check(back["content"] == [{"type": "text", "text": "The tool said: r0 | r1"}] and back["stop_reason"] == "end_turn",
          "round trip %r" % back)

    bad = ask_message
    message_post(conn, "stub:bad_tool", tools=MESSAGE_TOOLS)
    status, _, got = answer(conn)
    check(status == 500, "a call whose input is no object: %d %r" % (status, got))
    anthropic_error(got, "api_error")


def test_message_dropped_tools(s, make):
    conn = make()
    tag = make.__name__
    server = [{"type": "web_search_%s" % tag, "name": "web_search"}, {"type": "computer_%s" % tag, "name": "computer"}]
    for _ in range(2):
        message_post(conn, "stub:tool", tools=server + MESSAGE_TOOLS)
        status, _, body = answer(conn)
        check(status == 200 and body["content"][0]["name"] == "list_dir", "the other tools serve: %d %r" % (status, body))
        for choice in ({"type": "tool", "name": "web_search"}, {"type": "any"}):
            message_post(conn, "hi", tools=server, tool_choice=choice)
            status, _, body = answer(conn)
            check(status == 200 and [b["type"] for b in body["content"]] == ["text"], "fallback %d %r" % (status, body))
    s.wait_log("computer_" + tag)
    time.sleep(0.1)
    for word in ("web_search_" + tag, "computer_" + tag):
        lines = [x for x in s.log if word in x]
        check(len(lines) == 1 and "dropped" in lines[0], "logged once: %r" % lines)
    for word in ('"web_search"', '"any"'):
        lines = [x for x in s.log if word in x and "tool_choice" in x]
        check(len(lines) == 1 and "auto" in lines[0], "fallback logged once: %r" % lines)


def test_message_thinking(s, make):
    conn = make()
    thinking = {"type": "enabled", "budget_tokens": 1024}
    message_post(conn, "stub:reasoning", thinking=thinking)
    body = answer(conn)[2]
    check([b["type"] for b in body["content"]] == ["thinking", "text"], "blocks %r" % body)
    block = body["content"][0]
    check(set(block) == {"type", "thinking", "signature"} and block["thinking"] == "The user wants an answer." and
          block["signature"].startswith("sluice"), "thinking %r" % block)
    message_post(conn, "stub:reasoning", thinking={"type": "adaptive"}, stream=True)
    events = message_events(conn.getresponse().read().decode())
    check(outline(events) == outline(example("thinking_stream.sse")), "thinking stream %r" % outline(events))
    streamed = blocks_of(events)
    check(streamed[0]["thinking"] == block["thinking"] and streamed[0]["signature"].startswith("sluice") and
          streamed[1]["text"] == body["content"][1]["text"], "streamed %r" % streamed)
    for thinking_off in ({"type": "disabled"}, None):
        for stream in (False, True):
            extra = {"thinking": thinking_off} if thinking_off else {}
            message_post(conn, "stub:reasoning", stream=stream, **extra)
            raw = conn.getresponse().read().decode()
            content = blocks_of(message_events(raw)) if stream else json.loads(raw)["content"]
            check([b["type"] for b in content] == ["text"], "thinking off %r %r" % (thinking_off, content))
    # without the field the model does not think: nothing hidden eats max_tokens
    for extra in ({}, {"thinking": {"type": "disabled"}}):
        message_post(conn, "stub:reasoning", max_tokens=4, **extra)
        plain = answer(conn)[2]
        check(plain["content"] == [{"type": "text", "text": "Here is the answer."}] and plain["stop_reason"] == "end_turn"
              and plain["usage"]["output_tokens"] == 4, "no hidden thinking %r %r" % (extra, plain))
    message_post(conn, "stub:reasoning", max_tokens=4, thinking=thinking)
    check(answer(conn)[2]["stop_reason"] == "max_tokens", "asked for, the thinking counts")
    ask(conn, "stub:reasoning")  # the OpenAI path keeps the server's default
    check(answer(conn)[2]["choices"][0]["message"].get("reasoning_content"), "OpenAI default thinking")
    message_post(conn, "stub:request", thinking={"type": "enabled", "budget_tokens": 20000})
    got = json.loads(answer(conn)[2]["content"][-1]["text"])
    check(got["reasoning_effort"] == "xhigh" and got["enable_thinking"] == 1, "mapping %r" % got)
    # the thinking comes back in the history and is accepted
    message_post(conn, None, thinking=thinking,
                 messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": body["content"]},
                           {"role": "user", "content": "again"}])
    check(answer(conn)[0] == 200, "thinking in the history")


def test_message_prefill(s, make):
    conn = make()
    for stream in (False, True):
        message_post(conn, None, stream=stream, thinking={"type": "adaptive"},
                     messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Well, "}])
        raw = conn.getresponse().read().decode()
        content = blocks_of(message_events(raw)) if stream else json.loads(raw)["content"]
        check(content == [{"type": "text", "text": "and so on."}], "only the continuation %r" % content)
    message_post(conn, None, messages=[{"role": "user", "content": "stub:request"}, {"role": "assistant", "content": "{"}])
    got = json.loads(answer(conn)[2]["content"][0]["text"])
    check(got["prefill"] == "{" and got["messages"] == 1, "the engine got %r" % got)


def test_version_log(s, make):
    conn = make()
    value = "2031-01-0%d" % (1 + isinstance(conn, UnixConnection))
    for _ in range(2):
        message_post(conn, "x", headers=dict(VERSION, **{"anthropic-version": value}))
        check(answer(conn)[0] == 200, "version")
    s.wait_log(value)
    time.sleep(0.1)
    lines = [x for x in s.log if value in x]
    check(len(lines) == 1 and "anthropic-version" in lines[0], "logged once: %r" % lines)


def test_context_clamp(binary):
    """max_tokens beyond the context is cut to what fits; the usage says what happened."""
    s = Server(binary, "--context", "60")
    try:
        conn = s.tcp()
        for stream in (False, True):
            message_post(conn, "stub:forever", max_tokens=100000, stream=stream)
            raw = conn.getresponse().read().decode()
            if stream:
                d = message_events(raw)[-2][1]
                reason, usage = d["delta"]["stop_reason"], d["usage"]
            else:
                body = json.loads(raw)
                reason, usage = body["stop_reason"], body["usage"]
            used = usage["input_tokens"] + usage["cache_read_input_tokens"] + usage["output_tokens"]
            check(reason == "max_tokens" and used == 60 and 0 < usage["output_tokens"] < 60, "clamp %s %r" % (reason, usage))
        message_post(conn, "x" * 400)
        status, _, got = answer(conn)
        check(status == 400, "a prompt that does not fit: %d" % status)
        anthropic_error(got, "invalid_request_error")
        ask(conn, "x" * 400)  # the OpenAI form: the message names the limit and the request's size
        status, _, got = answer(conn)
        check(status == 400, "over the limit: %d" % status)
        message = error_of(got, "context_full")["message"]
        size = re.search(r"this request has (\d+) tokens", message)
        check(size is not None and int(size.group(1)) > 60 and "at most 60 tokens" in message, "limit and size: %r" % message)
        s.stop()
    finally:
        if s.p.poll() is None:
            s.p.kill()


def test_count_tokens(s, make):
    conn = make()

    def count(headers=VERSION, path="/v1/messages/count_tokens", **body):
        body.setdefault("model", "claude-x")
        body.setdefault("messages", [{"role": "user", "content": "hello there!"}])
        conn.request("POST", path, json.dumps(body), headers)
        status, got_headers, got = answer(conn)
        check(status == 200 and set(got) == {"input_tokens"} and got["input_tokens"] > 0 and
              got_headers["request-id"].startswith("req_"), "count %d %r" % (status, got))
        return got["input_tokens"]

    plain = count()
    check(plain == 16 and count() == 16, "the stand-in's count: %d" % plain)  # its own tokens: BOS, user, 12 bytes, end, the answer's role
    check(count(path="/v1/messages/count_tokens?beta=true", unknown_field=1, temperature=1) == 16, "leniency")
    check(count(system="abcd") == 22, "system")  # a system message: its role, 4 bytes, its end
    with_tools = count(tools=MESSAGE_TOOLS)
    check(with_tools > plain and count(tools=MESSAGE_TOOLS) == with_tools and
          count(tools=MESSAGE_TOOLS, tool_choice={"type": "none"}) == plain, "tools %d" % with_tools)
    check(count(thinking={"type": "enabled", "budget_tokens": 2000}) > plain and count(thinking={"type": "disabled"}) == plain,
          "thinking")
    history = [{"role": "user", "content": "q"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "t",
               "name": "list_dir", "input": {"path": "a long enough path"}}]},
               {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "ok"}]}]
    check(count(messages=history) > count(messages=history[:1]), "history")
    # what is counted is what an answer then reports
    for extra in ({}, {"tools": MESSAGE_TOOLS}, {"system": "abcd"}):
        n = count(**extra)
        message_post(conn, "hello there!", **extra)
        u = answer(conn)[2]["usage"]
        check(u["input_tokens"] + u["cache_read_input_tokens"] == n, "count %d, usage %r" % (n, u))
    conn.request("POST", "/v1/messages/count_tokens", "{}", VERSION)
    status, _, got = answer(conn)
    check(status == 400, "count of nothing %d" % status)
    anthropic_error(got, "invalid_request_error")
    conn.request("GET", "/v1/messages/count_tokens")
    status, headers, got = answer(conn)
    check(status == 405 and headers["Allow"] == "POST", "method %d" % status)

    # it does not wait for the slot or the queue
    running = make()
    message_post(running, "stub:forever count-" + make.__name__, stream=True)
    r = running.getresponse()
    check(r.read1(100), "streaming")
    queued = []
    for i in range(4):
        c = make()
        message_post(c, "queued")
        queued.append(c)
        until(lambda: waiting(s) == i + 1, "queued")
    start = time.monotonic()
    check(count() == 16 and time.monotonic() - start < 1, "counting waited")
    check(waiting(s) == 4, "counting took a place")
    r.close()
    running.close()
    for c in queued:
        check(answer(c)[0] == 200, "queued")


def count_post(conn, text, headers=VERSION, **extra):
    body = {"model": "claude-test-1", "messages": [{"role": "user", "content": text}], **extra}
    conn.request("POST", "/v1/messages/count_tokens", json.dumps(body), headers)


def test_slow_count(s, make):
    tag = make.__name__
    slow = make()
    start = time.monotonic()
    count_post(slow, "stub:slow_count=1500 " + tag)
    time.sleep(0.2)
    # the other connections go on: a status request, and a whole generation while the count is still running
    check(get(make(), "/health")[0] == 200 and time.monotonic() - start < 1, "health waited for the count")
    c = make()
    message_post(c, "stub:two_tools " + tag, tools=MESSAGE_TOOLS, stream=True)
    r = c.getresponse()
    check("message_stop" in r.read().decode() and time.monotonic() - start < 1.2, "a turn waited for the count")
    status, _, got = answer(slow)
    check(status == 200 and got["input_tokens"] > 0 and time.monotonic() - start >= 1.4, "slow count %d %r" % (status, got))

    # a client that leaves while it is counted
    gone = make()
    count_post(gone, "stub:slow_count=200 gone-" + tag)
    time.sleep(0.05)
    gone.close()
    c = make()
    count_post(c, "after")
    check(answer(c)[0] == 200, "count after a client left")

    count_post(c, "stub:fail_count")
    status, _, got = answer(c)
    check(status == 500, "failed count %d" % status)
    anthropic_error(got, "api_error")

    # only so many wait to be counted
    many = [make() for _ in range(8)]
    count_post(many[0], "stub:slow_count=1000")  # the stand-in counts in order: the others wait behind this one
    time.sleep(0.1)
    for m in many[1:]:
        count_post(m, "behind")
    time.sleep(0.2)
    extra = make()
    count_post(extra, "one too many")
    status, headers, got = answer(extra)
    check(status == 429 and "Retry-After" in headers, "ninth count %d %r" % (status, got))
    anthropic_error(got, "rate_limit_error")
    for m in many:
        check(answer(m)[0] == 200, "waiting count")


def test_count_log(s, make):
    tag = make.__name__
    conn = make()
    count_post(conn, "x", headers=dict(VERSION, **{"anthropic-version": "version_count_" + tag}),
               tools=[{"type": "search_count_" + tag, "name": "w"}], tool_choice={"type": "tool", "name": "w"},
               **{"field_count_" + tag: 1})
    check(answer(conn)[0] == 200, "count")
    for word in ("version_count_" + tag, "search_count_" + tag, "field_count_" + tag):
        line = s.wait_log(word)
        check("on /v1/messages/count_tokens " in line, "the endpoint in %r" % line)
    message_post(conn, "x", **{"field_message_" + tag: 1})
    answer(conn)
    line = s.wait_log("field_message_" + tag)
    check("on /v1/messages " in line, "the endpoint in %r" % line)


def test_model_names(s, make):
    conn = make()
    for name, shown in [("gpt-4o", "sluice"), ("claude-opus-5-5", "sluice"), ("sluice:planner", "sluice:planner")]:
        ask(conn, "x", model=name)
        status, _, body = answer(conn)
        check(status == 200 and body["model"] == shown, "OpenAI %s: %d %r" % (name, status, body.get("model")))
        message_post(conn, "stub:request", model=name)
        status, _, body = answer(conn)
        check(status == 200 and body["model"] == name, "Anthropic echoes %s: %r" % (name, body.get("model")))
        got = json.loads(body["content"][0]["text"])
        check(got.get("preset") == ("planner" if name == "sluice:planner" else None), "preset of %s: %r" % (name, got))

    # a preset that is asked for by name must exist
    ask(conn, "x", model="sluice:nope")
    status, _, body = answer(conn)
    check(status == 400, "OpenAI unknown preset %d %r" % (status, body))
    error_of(body, "invalid_request")
    check("planner, coder" in body["error"]["message"], "the presets are listed: %r" % body)
    for path in ("/v1/messages", "/v1/messages/count_tokens"):
        conn.request("POST", path, json.dumps({"model": "sluice:nope", "max_tokens": 9,
                                               "messages": [{"role": "user", "content": "x"}]}), VERSION)
        status, _, body = answer(conn)
        check(status == 400, "%s unknown preset %d %r" % (path, status, body))
        anthropic_error(body, "invalid_request_error")
        check("planner, coder" in body["error"]["message"], "the presets are listed: %r" % body)

    openai = json.loads(get(make(), "/v1/models")[2])
    check(openai["object"] == "list" and "owned_by" in openai["data"][0], "OpenAI shape without the header")
    conn.request("GET", "/v1/models?limit=1000", headers={"anthropic-version": "2023-06-01"})
    status, headers, body = answer(conn)
    check(status == 200 and headers["request-id"].startswith("req_"), "models %d" % status)
    check(set(body) == {"data", "first_id", "last_id", "has_more"} and body["has_more"] is False, "list %r" % list(body))
    ids = [m["id"] for m in body["data"]]
    check(ids == [m["id"] for m in openai["data"]] and body["first_id"] == ids[0] and body["last_id"] == ids[-1], "ids %r" % ids)
    for m in body["data"]:
        check(m["type"] == "model" and m["display_name"] and m["max_input_tokens"] == openai["data"][0]["meta"]["n_ctx"],
              "model %r" % m)
        check(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", m["created_at"]), "created_at %r" % m["created_at"])
    conn.request("POST", "/v1/models", "{}", {"anthropic-version": "2023-06-01"})
    status, _, body = answer(conn)
    check(status == 405, "405")
    anthropic_error(body, "invalid_request_error")


def test_message_cancel_and_queue(s, make):
    running = make()
    tag = "msg-" + make.__name__
    message_post(running, "stub:forever " + tag, stream=True)
    r = running.getresponse()
    check(r.read1(100), "streaming")
    queued = []
    for i in range(4):
        c = make()
        message_post(c, "m%d %s" % (i, tag))
        queued.append(c)
        until(lambda: waiting(s) == i + 1, "queued")
    extra = make()
    message_post(extra, "one too many")
    status, headers, got = answer(extra)
    check(status == 429 and int(headers["Retry-After"]) >= 1, "full queue %d" % status)
    anthropic_error(got, "rate_limit_error")
    r.close()
    running.close()
    s.wait_log("cancel stub:forever " + tag)
    for i, c in enumerate(queued):
        status, _, body = answer(c)
        check(status == 200 and body["content"][0]["text"] == "You said: m%d %s" % (i, tag), "queued %d" % i)


def waiting(s):
    return json.loads(get(s.unix(), "/v1/sluice/status")[2])["queue"]["waiting"]


def until(condition, what, seconds=5):
    end = time.monotonic() + seconds
    while not condition():
        check(time.monotonic() < end, what)
        time.sleep(0.01)


def test_queue_and_cancel(s, make, tag):
    running = make()
    ask(running, "stub:forever " + tag, stream=True)
    r = running.getresponse()
    check(r.read1(100), "the running request streams")
    s.wait_log("start stub:forever " + tag)
    health = json.loads(get(make(), "/health")[2])
    check(health["state"] == "busy", "busy %r" % health)
    check(json.loads(get(make(), "/v1/sluice/status")[2])["state"] == "busy", "status busy")

    queued = []
    for i in range(4):
        c = make()
        ask(c, "q%d %s" % (i, tag))
        queued.append(c)
        until(lambda: waiting(s) == i + 1, "request %d did not queue" % i)
    extra = make()
    ask(extra, "fifth " + tag)
    status, headers, body = answer(extra)
    check(status == 429 and int(headers["Retry-After"]) >= 1, "the fifth waiting request: %d" % status)
    error_of(body, "busy")

    queued[1].close()  # a queued client leaves
    until(lambda: waiting(s) == 3, "the closed request stayed in the queue")

    r.close()  # the running client leaves
    running.close()
    line = s.wait_log("cancel stub:forever " + tag)
    for i in (0, 2, 3):
        status, _, body = answer(queued[i])
        check(status == 200 and body["choices"][0]["message"]["content"] == "You said: q%d %s" % (i, tag), "queued %d" % i)
    log = [x.strip() for x in s.log if tag in x and x.startswith("start ")]
    check(log == ["start stub:forever " + tag, "start q0 " + tag, "start q2 " + tag, "start q3 " + tag],
          "first in, first out, without the closed one: %r %r" % (log, line))
    check(waiting(s) == 0, "empty queue")


def test_refused_start(s, make):
    """The engine does not take a request: the client is told, and the slot goes to the next one."""
    for stream in (False, True):
        conn = make()
        ask(conn, "stub:refuse_start", stream=stream)
        status, _, body = answer(conn)
        check(status == 500, "refused start gives %d" % status)
        error_of(body, "server_error")
        ask(conn, "after a refusal")
        check(answer(conn)[0] == 200, "the slot is free after a refusal")

    # from the queue: two refused ones in a row, then one that runs
    tag = "refuse-" + make.__name__
    running = make()
    ask(running, "stub:forever " + tag)
    s.wait_log("start stub:forever " + tag)
    queued = []
    for i, text in enumerate(["stub:refuse_start", "stub:refuse_start", "next " + tag]):
        c = make()
        ask(c, text)
        queued.append(c)
        until(lambda: waiting(s) == i + 1, "not queued")
    running.close()
    for c in queued[:2]:
        status, _, body = answer(c)
        check(status == 500, "queued refused start gives %d" % status)
        error_of(body, "server_error")
    status, _, body = answer(queued[2])
    check(status == 200 and body["choices"][0]["message"]["content"] == "You said: next " + tag, "the next one runs")
    check(waiting(s) == 0 and json.loads(get(make(), "/health")[2])["state"] == "ready", "idle again")


def test_cancel_within_a_piece(s, make):
    for stream in (True, False):
        c = make()
        text = "stub:slow=100,200 piece-%d-%s" % (stream, make.__name__)
        ask(c, text, stream=stream)
        s.wait_log("start " + text)
        if stream:
            r = c.getresponse()
            seen = b""
            while seen.count(b'"content"') < 2:
                seen += r.read1(4096)
            r.close()
        else:
            time.sleep(0.5)
        c.close()
        line = s.wait_log("cancel " + text, seconds=2)
        pieces = int(line.rsplit(" ", 1)[1])
        check(pieces <= 4, "cancelled late: %r" % line)


def test_events(s, make):
    c = make()
    c.request("GET", "/v1/sluice/events")
    r = c.getresponse()
    check(r.status == 200 and r.getheader("Content-Type") == "text/event-stream", "events headers")
    got, buf, stop = [], [b""], threading.Event()

    def read():
        while not stop.is_set():
            try:
                piece = r.read1(4096)
            except (OSError, ValueError, http.client.HTTPException):
                return
            if not piece:
                return
            buf[0] += piece
            while b"\n\n" in buf[0]:
                block, buf[0] = buf[0].split(b"\n\n", 1)
                if block.startswith(b"data: "):
                    got.append((time.monotonic(), json.loads(block[6:])))

    t = threading.Thread(target=read, daemon=True)
    t.start()
    until(lambda: got, "no status at connect", 1)
    check(got[0][1]["state"] == "ready" and got[0][1]["api_version"] == 1, "first event")
    time.sleep(0.8)
    check(len(got) == 1, "no event without a change: %d" % len(got))

    worker = make()
    ask(worker, "stub:slow=100,20 events-" + make.__name__)  # the context grows all the time for 2 s
    check(answer(worker)[0] == 200, "worker")
    until(lambda: got[-1][1]["state"] == "ready", "no event for the end")
    check(any(e["state"] == "busy" for _, e in got), "no busy event")
    changes = got[1:]
    check(5 <= len(changes) <= 11, "about 4 a second over 2 s: %d" % len(changes))
    gaps = [b[0] - a[0] for a, b in zip(changes, changes[1:])]
    span = changes[-1][0] - changes[0][0]
    check((len(changes) - 1) / span <= 4.2, "rate %.2f/s" % ((len(changes) - 1) / span))
    check(min(gaps) > 0.15, "events %r apart" % min(gaps))
    check(all(a[1] != b[1] for a, b in zip(got, got[1:])), "an unchanged status was sent")

    others = []
    for i in range(7):
        o = make()
        o.request("GET", "/v1/sluice/events")
        check(o.getresponse().status == 200, "subscriber %d" % (i + 2))
        others.append(o)
    status, _, body = get(make(), "/v1/sluice/events")
    check(status == 429, "the ninth subscriber: %d" % status)
    error_of(json.loads(body), "busy")
    for o in others:
        o.sock.shutdown(socket.SHUT_RDWR) if o.sock else None
        o.close()
    stop.set()
    c.sock.shutdown(socket.SHUT_RDWR)  # wakes the reading thread, which must end before the response is closed
    t.join(5)
    check(not t.is_alive(), "the reader did not end")
    r.close()
    c.close()

    def free():
        n = make()
        n.request("GET", "/v1/sluice/events")
        ok = n.getresponse().status == 200
        n.close()
        return ok

    until(free, "closed subscribers keep their places")


def test_experts(s, make):
    conn = make()
    status, headers, body = get(conn, "/v1/sluice/experts")
    check(status == 200 and headers["Content-Type"] == "application/json", "experts GET %d" % status)
    ex = json.loads(body)
    check(ex["api_version"] == 1 and ex["available"] is True, "experts header %r" % list(ex))
    nl, ne = ex["n_layers"], ex["n_experts"]
    total = nl * ne
    check(nl == 40 and ne == 256 and total == 10240, "experts dims %dx%d" % (nl, ne))
    check(ex["slots_used"] == 5120 and ex["slots_total"] == 5301, "experts slots")
    tier = ex["tier"]
    check(isinstance(tier, str) and len(tier) == total and set(tier).issubset({"0", "1", "2", "3"}), "experts tier")
    check(ex["ram_experts"] == tier.count("0") and ex["nvme_experts"] == tier.count("1")
          and ex["prefetched_experts"] == tier.count("2") and ex["pinned_experts"] == tier.count("3"),
          "experts tier counts")
    check(ex["ram_experts"] + ex["nvme_experts"] + ex["prefetched_experts"] + ex["pinned_experts"] == total,
          "experts tier sum")
    check(len(ex["routed"]) == total and len(ex["misses"]) == total, "experts array lens")
    check(all(type(v) is int and v >= 0 for v in ex["routed"]), "experts routed ints")
    check(all(type(v) is int and v >= 0 for v in ex["misses"]), "experts misses ints")
    check(ex["routed_total"] == sum(ex["routed"]) and ex["misses_total"] == sum(ex["misses"]), "experts sums")
    check(ex["routed_total"] > 0, "experts routed delta positive")

    status, _, body = get(conn, "/v1/sluice/experts", "HEAD")
    check(status == 200 and body == b"", "HEAD experts")
    status, headers, body = get(conn, "/v1/sluice/experts", "POST")
    check(status == 405 and headers["Allow"] == "GET, HEAD", "POST experts 405: %d" % status)
    error_of(json.loads(body), "method_not_allowed")
    status, headers, body = get(conn, "/v1/sluice/experts/stream", "HEAD")
    check(status == 405 and headers["Allow"] == "GET", "HEAD experts/stream 405: %d" % status)
    status, headers, body = get(conn, "/v1/sluice/experts/stream", "POST")
    check(status == 405 and headers["Allow"] == "GET", "POST experts/stream 405: %d" % status)

    # SSE stream receives JSON frames, updates active_streams{kind="experts"}, and caps at 8 subscribers.
    c = make()
    c.request("GET", "/v1/sluice/experts/stream")
    r = c.getresponse()
    check(r.status == 200 and r.getheader("Content-Type") == "text/event-stream", "experts stream headers")
    got, buf, stop, bad_frame = [], [b""], threading.Event(), []

    def read():
        while not stop.is_set():
            try:
                piece = r.read1(16384)
            except (OSError, ValueError, http.client.HTTPException):
                return
            if not piece:
                return
            buf[0] += piece
            while b"\n\n" in buf[0]:
                block, buf[0] = buf[0].split(b"\n\n", 1)
                if block.startswith(b":"):
                    continue
                if not block.startswith(b"data: ") or b"\n" in block:
                    bad_frame.append(block[:80])
                    continue
                got.append(json.loads(block[6:]))

    t = threading.Thread(target=read, daemon=True)
    t.start()
    until(lambda: len(got) >= 2, "no expert SSE frames", 2)
    check(not bad_frame, "malformed expert SSE frame: %r" % bad_frame)
    check(got[0]["api_version"] == 1 and got[0]["available"] is True and got[1]["routed_total"] > 0, "expert SSE payload")
    check(got[0]["n_layers"] == nl and got[0]["n_experts"] == ne and len(got[0]["tier"]) == total, "expert SSE dims")
    check(len(got[0]["routed"]) == total and len(got[0]["misses"]) == total, "expert SSE arrays")
    m = metrics(make())
    check(m.get(("sluice_active_streams", (("kind", "experts"),)), 0) == 1, "active experts stream metric")

    others = []
    for i in range(7):
        o = make()
        o.request("GET", "/v1/sluice/experts/stream")
        check(o.getresponse().status == 200, "expert subscriber %d" % (i + 2))
        others.append(o)
    status, _, body = get(make(), "/v1/sluice/experts/stream")
    check(status == 429, "ninth expert subscriber: %d" % status)
    error_of(json.loads(body), "busy")
    check(metrics(make()).get(("sluice_active_streams", (("kind", "experts"),)), 0) == 8, "8 active expert streams")

    for o in others:
        o.sock.shutdown(socket.SHUT_RDWR) if o.sock else None
        o.close()
    stop.set()
    c.sock.shutdown(socket.SHUT_RDWR)
    t.join(5)
    check(not t.is_alive(), "expert reader did not end")
    r.close()
    c.close()
    until(lambda: metrics(make()).get(("sluice_active_streams", (("kind", "experts"),)), 0) == 0,
          "closed expert streams keep their places")


WEB_CSP = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:"


def test_web_console(s, make):
    conn = make()
    status, headers, body = get(conn, "/")
    check(status == 200 and headers["Content-Type"] == "text/html; charset=utf-8", "GET / %d %r" % (status, headers))
    check(headers.get("Content-Security-Policy") == WEB_CSP, "CSP %r" % headers.get("Content-Security-Policy"))
    check(headers.get("X-Content-Type-Options") == "nosniff", "nosniff %r" % headers)
    check(headers.get("Cache-Control") == "no-cache", "cache-control %r" % headers)
    check(b"<html" in body.lower(), "HTML body missing")

    status, headers, body = get(conn, "/", "HEAD")
    check(status == 200 and body == b"" and headers.get("Content-Security-Policy") == WEB_CSP, "HEAD /")

    for path, ctype in [
        ("/web/app.css", "text/css; charset=utf-8"),
        ("/web/md.js", "application/javascript; charset=utf-8"),
        ("/web/app.js", "application/javascript; charset=utf-8"),
        ("/web/fonts/geist-latin-wght.woff2", "font/woff2"),
        ("/web/fonts/geist-mono-latin-wght.woff2", "font/woff2"),
        ("/web/fonts/OFL.txt", "text/plain; charset=utf-8"),
    ]:
        status, headers, body = get(conn, path)
        check(status == 200 and headers["Content-Type"] == ctype and len(body) > 0, "%s: %d %r" % (path, status, headers))
        check(headers.get("Content-Security-Policy") == WEB_CSP, "%s CSP" % path)
        check(headers.get("X-Content-Type-Options") == "nosniff", "%s nosniff" % path)
        check(headers.get("Cache-Control") == "no-cache", "%s cache-control" % path)
        if path in ("/web/app.css", "/web/md.js", "/web/app.js", "/web/fonts/geist-latin-wght.woff2"):
            hs, hh, hb = get(conn, path, "HEAD")
            check(hs == 200 and hb == b"" and hh["Content-Type"] == ctype, "HEAD %s: %d" % (path, hs))
            check(hh.get("Content-Security-Policy") == WEB_CSP, "HEAD %s CSP" % path)

    for qpath, qtype in (("/?tab=experts", "text/html; charset=utf-8"), ("/web/app.js?v=1", "application/javascript; charset=utf-8")):
        status, headers, body = get(conn, qpath)
        check(status == 200 and headers["Content-Type"] == qtype and len(body) > 0, "%s: %d" % (qpath, status))

    for path, method in (("/", "POST"), ("/web/app.js", "POST"), ("/web/md.js", "DELETE"), ("/web/app.css", "PUT")):
        status, headers, body = get(conn, path, method)
        check(status == 405 and headers.get("Allow") == "GET, HEAD", "%s %s: %d" % (method, path, status))
        error_of(json.loads(body), "method_not_allowed")

    for bad in ("/web/", "/web/missing.js", "/web/../secret", "/web/%2e%2e/etc/passwd", "/web/..\\x",
                "/web/" + "a" * 130 + ".js"):
        status, _, body = get(conn, bad)
        check(status == 404, "%s: %d" % (bad, status))

    if not isinstance(make(), UnixConnection):
        conn = make()
        conn.request("GET", "/", headers={"Host": "evil.example"})
        r = conn.getresponse()
        r.read()
        check(r.status == 421, "GET / bad Host: %d" % r.status)
        conn = make()
        conn.request("GET", "/", headers={"Origin": "http://evil.example"})
        r = conn.getresponse()
        r.read()
        check(r.status == 403, "GET / bad Origin: %d" % r.status)


def test_web_disabled(binary):
    with open("key-noweb", "w") as f:
        f.write(KEY + "\n")
    s = Server(binary, "--no-web", "1")
    try:
        for path in ("/", "/web/app.js", "/web/fonts/geist-latin-wght.woff2"):
            status, _, _ = get(s.tcp(), path)
            check(status == 404, "--no-web %s: %d" % (path, status))
        s.stop()
    finally:
        if s.p.poll() is None:
            s.p.kill()

    s = Server(binary, "--no-web", "1", "--api-key-file", "key-noweb")
    try:
        status, _, _ = get(s.tcp(), "/")
        check(status == 401, "--no-web + key GET /: %d" % status)
        s.stop()
    finally:
        if s.p.poll() is None:
            s.p.kill()


def main():
    binary, work = os.path.abspath(sys.argv[1]), sys.argv[2]
    os.makedirs(work, exist_ok=True)
    os.chdir(work)
    os.makedirs("run", mode=0o700, exist_ok=True)

    s = Server(binary, "--unix", SOCK)
    try:
        def tcp():
            return s.tcp()

        def unix():
            return s.unix()

        for make in (tcp, unix):
            for test in (test_basic_endpoints, test_web_console, test_browser_rules, test_answers, test_tools, test_errors, test_refused_start, test_cancel_within_a_piece, test_events, test_experts, test_metrics,
                         test_messages, test_message_errors, test_message_leniency, test_message_tools, test_message_dropped_tools,
                         test_message_thinking, test_message_prefill, test_version_log,
                         test_count_tokens, test_model_names, test_slow_count, test_count_log,
                         test_message_cancel_and_queue):
                test(s, make)
                print("ok   %s %s" % (make.__name__, test.__name__), flush=True)
            test_queue_and_cancel(s, make, "queue-" + make.__name__)
            print("ok   %s test_queue_and_cancel" % make.__name__, flush=True)
        test_absolute_form(s)
        print("ok   absolute-form refused")
        test_default_body_cap(s)
        print("ok   default 32 MiB body cap")
        # a clean exit with a turn running and one waiting
        a, b = s.tcp(), s.tcp()
        ask(a, "stub:forever at-exit")
        s.wait_log("start stub:forever at-exit")
        ask(b, "queued at-exit")
        until(lambda: waiting(s) == 1, "queued at exit")
        s.stop()
        print("ok   exit while busy")
    finally:
        if s.p.poll() is None:
            s.p.kill()

    s = Server(binary, "--unix", SOCK, "--queue", "0", "--load-ms", "700")
    try:
        status, _, body = get(s.tcp(), "/health")
        check(status == 503, "loading health %d" % status)
        error_of(json.loads(body), "loading")
        c = s.tcp()
        ask(c, "too early")
        status, _, got = answer(c)
        check(status == 503, "loading chat")
        error_of(got, "loading")
        c = s.tcp()
        c.request("POST", "/v1/messages/count_tokens", json.dumps({"model": "m", "messages": [{"role": "user", "content": "x"}]}), VERSION)
        status, _, got = answer(c)
        check(status == 529, "counting while loading %d" % status)
        c = s.tcp()
        message_post(c, "too early")
        status, _, got = answer(c)
        check(status == 529, "loading messages %d" % status)
        anthropic_error(got, "overloaded_error")
        check(json.loads(get(s.tcp(), "/v1/sluice/status")[2])["state"] == "loading", "loading status")
        until(lambda: get(s.tcp(), "/health")[0] == 200, "never ready")
        a, b = s.tcp(), s.tcp()
        ask(a, "stub:slow=5,50 first")
        s.wait_log("start stub:slow=5,50 first")
        ask(b, "second")
        status, _, got = answer(b)
        check(status == 429, "--queue 0 refuses while busy: %d" % status)
        check(answer(a)[0] == 200, "the first finishes")
        s.stop()
        print("ok   loading and queue 0")
    finally:
        if s.p.poll() is None:
            s.p.kill()

    test_context_clamp(binary)
    print("ok   context clamp")
    test_ignored_field_log(binary)
    print("ok   ignored field log")
    test_key_and_bind(binary)
    print("ok   api key and bind")
    test_web_disabled(binary)
    print("ok   web disabled")


if __name__ == "__main__":
    main()
