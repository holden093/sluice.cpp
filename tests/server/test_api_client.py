#!/usr/bin/env python3
"""Conformance of the server (with the stand-in engine) to docs/dev/server-api.md, over TCP and the Unix socket.

Usage: test_api_client.py <test_api_main binary> <work dir>
"""
import http.client
import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time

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
        self.p = subprocess.Popen([binary, "--port", "0", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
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
    for path in ["/", "/v1/completions", "/metrics/x", "/v1/sluice/cancel", "/health/x"]:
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
        post(big, b'{"messages":[{"role":"user","content":"' + b"a" * (8 << 20) + b'"}]}')
    except BrokenPipeError:
        pass
    status, _, got = answer(big)
    check(status == 413, "oversized body %d" % status)
    error_of(got, "too_large")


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


SAMPLE = re.compile(r'^([a-z_]+)(?:\{([^}]*)\})? (\d+)$')


def metrics(conn, headers={}):
    """GET /metrics, parsed: {(name, labels): value}, with the format checked."""
    conn.request("GET", "/metrics", headers=headers)
    r = conn.getresponse()
    body = r.read().decode()
    check(r.status == 200 and r.getheader("Content-Type").startswith("text/plain; version=0.0.4"), "metrics %d" % r.status)
    check(body.endswith("\n"), "a final newline")
    types, out = {}, {}
    for line in body[:-1].split("\n"):
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split(" ")
            check(name not in types and kind in ("counter", "gauge"), "TYPE %r" % line)
            check(kind != "counter" or name.endswith("_total"), "counter name %r" % name)
            types[name] = kind
        elif not line.startswith("# HELP "):
            m = SAMPLE.match(line)
            check(m and m.group(1) in types, "sample without a TYPE: %r" % line)
            labels = tuple(sorted(re.findall(r'([a-z_]+)="([^"]*)"', m.group(2) or "")))
            check((m.group(1), labels) not in out, "twice: %r" % line)
            out[m.group(1), labels] = int(m.group(3))
    return out


def test_metrics(s, make):
    def value(m, name, **labels):
        return m.get((name, tuple(sorted(labels.items()))), 0)

    def requests(m, endpoint, code):
        return value(m, "sluice_requests_total", endpoint=endpoint, code=str(code))

    before = metrics(make())
    conn = make()
    ask(conn, "count these words")
    usage = answer(conn)[2]["usage"]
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
    check(delta(value, "sluice_cached_tokens_total") == 0, "one message, nothing cached")
    post(conn, {"messages": [{"role": "user", "content": "a long enough first message"},
                             {"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}]})
    cached = answer(conn)[2]["usage"]["prompt_tokens_details"]["cached_tokens"]
    last = metrics(make())
    check(cached > 0 and value(last, "sluice_cached_tokens_total") - value(after, "sluice_cached_tokens_total") == cached,
          "cached tokens")
    check(value(last, "sluice_queue_length") == 0 and value(last, "sluice_active_streams", kind="chat") == 0, "idle")
    states = {k[1][0][1]: v for k, v in last.items() if k[0] == "sluice_engine_state"}
    check(states == {"starting": 0, "loading": 0, "ready": 1, "busy": 0, "cache_released": 0}, "state %r" % states)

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
    check(value(m, "sluice_active_streams", kind="chat") == 1 and value(m, "sluice_active_streams", kind="events") == 1,
          "active streams %r" % m)
    check(value(m, "sluice_engine_state", state="busy") == 1, "busy")
    watcher.sock.shutdown(socket.SHUT_RDWR)
    watcher.close()
    r.close()
    running.close()
    check(answer(waiting_one)[0] == 200, "the queued one")
    until(lambda: value(metrics(make()), "sluice_active_streams", kind="events") == 0, "events stream not gone")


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
        for method, path, body in [("GET", "/v1/models", None), ("GET", "/v1/sluice/status", None), ("GET", "/metrics", None),
                                   ("GET", "/v1/sluice/events", None), ("POST", "/v1/chat/completions", chat),
                                   ("GET", "/nowhere", None)]:
            for auth in ({}, {"Authorization": "Bearer " + KEY[:-1] + "x"}):
                status, data = call(s.tcp(), method, path, dict(json_type, **auth), body)
                check(status == 401, "%s %s without the key: %d" % (method, path, status))
                error_of(json.loads(data), "authentication")
        check(call(s.tcp(), "GET", "/v1/models", good)[0] == 200, "the key opens")
        check(call(s.tcp(), "POST", "/v1/chat/completions", dict(json_type, **good), chat)[0] == 200, "chat with the key")
        check(call(s.unix(), "POST", "/v1/chat/completions", json_type, chat)[0] == 200, "the socket needs no key")
        m = metrics(s.tcp(), good)
        check(m["sluice_requests_total", (("code", "401"), ("endpoint", "/v1/models"))] == 2, "401 counted %r" % m)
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
        p = subprocess.run([binary, "--port", "0", "--host", "192.0.2.1", *args], capture_output=True, text=True, timeout=10)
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
            for test in (test_basic_endpoints, test_browser_rules, test_answers, test_tools, test_errors, test_refused_start, test_cancel_within_a_piece, test_events, test_metrics):
                test(s, make)
                print("ok   %s %s" % (make.__name__, test.__name__), flush=True)
            test_queue_and_cancel(s, make, "queue-" + make.__name__)
            print("ok   %s test_queue_and_cancel" % make.__name__, flush=True)
        test_absolute_form(s)
        print("ok   absolute-form refused")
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

    test_key_and_bind(binary)
    print("ok   api key and bind")


if __name__ == "__main__":
    main()
