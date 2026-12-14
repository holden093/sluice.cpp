#!/usr/bin/env python3
"""Load and soak test of a running server of the API in docs/dev/server-api.md (how to run it: docs/dev/server.md).

A few clients send a seeded random mix of requests for --duration seconds, over TCP, the Unix socket or both. The run
fails on an unexpected status, a broken stream, a dead server, or (with --pid or --spawn) a leak.

The leak rule, as in tools/soak.py: at regular checkpoints the clients pause until the server is idle, and its VmRSS,
open descriptors and threads are read. The first checkpoint is warm-up, the second the baseline, and each later one must
have VmRSS <= baseline + --rss-bound-mib (16) and no more descriptors or threads than the baseline.

--stub adds words that only the stand-in engine understands (long replies on demand, forced failures) and checks its
fixed answers. Without it the requests are ordinary ones, for any engine.

Usage: python3 -I tools/server_soak.py [--host H --port P] [--unix PATH] [--pid N] [--duration S] [--stub] [--out FILE]
       python3 -I tools/server_soak.py --spawn build-server/test_api_main --stub --duration 120
"""
import argparse
import collections
import http.client
import json
import os
import random
import select
import signal
import socket
import subprocess
import sys
import threading
import time

CHAT = "/v1/chat/completions"
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
         {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]


def judge(checkpoints, bound_mib):
    """The leak rule on checkpoints of {t, rss_kib, fds, threads}; returns the failures."""
    if len(checkpoints) < 3:
        return ["need three checkpoints (warm-up, baseline, one to check): raise --duration or lower --checkpoint"]
    base, fails = checkpoints[1], []
    for c in checkpoints[2:]:
        if c["rss_kib"] > base["rss_kib"] + bound_mib * 1024:
            fails.append("rss: %.1f MiB at %d s, baseline %.1f MiB (+%g allowed)" %
                         (c["rss_kib"] / 1024, c["t"], base["rss_kib"] / 1024, bound_mib))
        for key in ("fds", "threads"):
            if c[key] > base[key]:
                fails.append("%s: %d at %d s, baseline %d" % (key, c[key], c["t"], base[key]))
    return fails


class Unexpected(Exception):
    pass


def need(ok, what):
    if not ok:
        raise Unexpected(what)


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class Gate:
    """Many ordinary requests at once, or one holder alone (a burst or a checkpoint); the holder goes first."""

    def __init__(self):
        self.lock = threading.Condition()
        self.inside = 0
        self.alone = False

    def enter(self):
        with self.lock:
            self.lock.wait_for(lambda: not self.alone)
            self.inside += 1

    def leave(self):
        with self.lock:
            self.inside -= 1
            self.lock.notify_all()

    def hold(self):
        with self.lock:
            self.lock.wait_for(lambda: not self.alone)
            self.alone = True
            self.lock.wait_for(lambda: not self.inside)

    def release(self):
        with self.lock:
            self.alone = False
            self.lock.notify_all()


class Soak:
    def __init__(self, a, key):
        self.a, self.key = a, key
        self.gate = Gate()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.statuses = collections.Counter()
        self.latency = collections.defaultdict(list)
        self.failures = []
        self.events_seen = 0

    # ---- one request

    def connect(self, rng, tcp_only=False):
        """(connection, is it TCP)"""
        ways = (["tcp"] if self.a.port else []) + (["unix"] if self.a.unix and not tcp_only else [])
        if rng.choice(ways) == "tcp":
            return http.client.HTTPConnection(self.a.host, self.a.port, timeout=self.a.timeout), True
        return UnixConnection(self.a.unix, self.a.timeout), False

    def headers(self, tcp, extra=None):
        h = {"Content-Type": "application/json"}
        if tcp and self.key:
            h["Authorization"] = "Bearer " + self.key
        h.update(extra or {})
        return h

    def count(self, kind, status):
        with self.lock:
            self.statuses["%s %s" % (kind, status)] += 1

    def call(self, rng, kind, method, path, body=None, extra=None, want=200, how=None):
        conn, tcp = how or self.connect(rng)
        try:
            data = body if body is None or isinstance(body, (bytes, str)) else json.dumps(body)
            try:
                conn.request(method, path, data, self.headers(tcp, extra))
            except (BrokenPipeError, ConnectionResetError):
                pass  # refused while the body was still being sent; the answer is there to read
            r = conn.getresponse()
            raw = r.read()
        finally:
            conn.close()
        self.count(kind, r.status)
        need(r.status == want, "%s: status %d, expected %d: %.200r" % (kind, r.status, want, raw))
        if r.status >= 400:
            e = json.loads(raw)["error"]
            need(e["type"] and e["message"] and e["hint"], "%s: error shape %r" % (kind, e))
        return r, raw

    def chat(self, rng, kind, messages, **extra):
        _, raw = self.call(rng, kind, "POST", CHAT, dict({"messages": messages}, **extra))
        body = json.loads(raw)
        need(body["object"] == "chat.completion" and len(body["choices"]) == 1, "%s: %r" % (kind, body))
        u = body["usage"]
        need(u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"], "%s: usage %r" % (kind, u))
        return body["choices"][0]

    def stream(self, rng, kind, messages, error=False, **extra):
        """A streamed answer, with its framing checked; returns (content, reasoning, tool calls, finish reason)."""
        r, raw = self.call(rng, kind, "POST", CHAT, dict({"messages": messages, "stream": True}, **extra))
        need(r.getheader("Content-Type") == "text/event-stream", kind + ": not a stream")
        text = raw.decode()
        need(text.endswith("\n\n"), kind + ": the stream is cut off")
        data = []
        for block in text[:-2].split("\n\n"):
            if block.startswith(":"):
                continue
            need(block.startswith("data: ") and "\n" not in block, "%s: bad event %r" % (kind, block[:100]))
            data.append(block[6:])
        if error:
            need(data and "[DONE]" not in data and "error" in json.loads(data[-1]), "%s: no error line" % kind)
            return None
        need(data and data[-1] == "[DONE]" and "[DONE]" not in data[:-1], kind + ": [DONE] is not the end")
        chunks = [json.loads(x) for x in data[:-1]]
        need(len({c["id"] for c in chunks}) == 1, kind + ": several ids")
        if (extra.get("stream_options") or {}).get("include_usage"):
            last = chunks.pop()
            need(last["choices"] == [] and last["usage"]["total_tokens"] > 0, "%s: usage chunk %r" % (kind, last))
            need(all("usage" in c and c["usage"] is None for c in chunks), kind + ": usage must be null before the end")
        else:
            need(all("usage" not in c for c in chunks), kind + ": usage not asked for")
        need(chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}, kind + ": first delta")
        content, reasoning, calls, finish = "", "", {}, None
        for c in chunks:
            need(finish is None, kind + ": data after the finish")
            choice = c["choices"][0]
            d, finish = choice["delta"], choice["finish_reason"]
            content += d.get("content", "")
            reasoning += d.get("reasoning_content", "")
            for t in d.get("tool_calls", []):
                if t["index"] not in calls:  # only the first delta of a call has its id and name
                    calls[t["index"]] = {"id": t["id"], "type": "function",
                                         "function": {"name": t["function"]["name"], "arguments": ""}}
                calls[t["index"]]["function"]["arguments"] += t["function"]["arguments"]
        need(finish is not None, kind + ": no finish reason")
        return content, reasoning, [calls[i] for i in sorted(calls)], finish

    # ---- the mix

    def say(self, rng):
        text = "Reply with one short sentence about the number %d." % rng.randrange(10000)
        return [{"role": "user", "content": text}]

    def op_chat(self, rng):
        messages = self.say(rng)
        c = self.chat(rng, "chat", messages, max_tokens=64)
        need(c["finish_reason"] in ("stop", "length") and c["message"]["content"] is not None, "chat: %r" % c)
        if self.a.stub:
            need(c["message"]["content"] == "You said: " + messages[0]["content"], "chat: content %r" % c)

    def op_stream(self, rng):
        messages = self.say(rng)
        usage = rng.random() < 0.5
        content, _, _, finish = self.stream(rng, "stream_usage" if usage else "stream", messages, max_tokens=64,
                                            stream_options={"include_usage": usage})
        need(finish in ("stop", "length"), "stream: " + finish)
        if self.a.stub:
            need(content == "You said: " + messages[0]["content"], "stream: content %r" % content)

    def op_reasoning(self, rng):
        messages = [{"role": "user", "content": "stub:reasoning" if self.a.stub else "What is 17 + 25? Think briefly."}]
        if rng.random() < 0.5:
            _, reasoning, _, _ = self.stream(rng, "reasoning_stream", messages, reasoning_effort="low", max_tokens=256)
        else:
            reasoning = self.chat(rng, "reasoning", messages, reasoning_effort="low", max_tokens=256)["message"].get(
                "reasoning_content", "")
        need(reasoning or not self.a.stub, "reasoning: none")

    def op_tool(self, rng):
        two = self.a.stub and rng.random() < 0.5
        messages = [{"role": "user", "content": "stub:two_tools" if two else "What is the weather in Rome?"}]
        choice = rng.choice(["required", {"type": "function", "function": {"name": "get_weather"}}])
        extra = {"tools": TOOLS, "tool_choice": choice, "max_tokens": 256}
        if rng.random() < 0.5:
            _, _, calls, finish = self.stream(rng, "tool_stream", messages,
                                              stream_options={"include_usage": rng.random() < 0.5}, **extra)
            message = {"role": "assistant", "content": None, "tool_calls": calls}
        else:
            c = self.chat(rng, "tool", messages, **extra)
            message, finish = c["message"], c["finish_reason"]
            calls = message.get("tool_calls", [])
        need(finish == "tool_calls" and calls, "tool: no call (%s)" % finish)
        for call in calls:
            need(call["id"] and call["function"]["name"] in ("get_weather", "read_file"), "tool: call %r" % call)
            json.loads(call["function"]["arguments"])
        if rng.random() < 0.6:  # the round trip
            history = messages + [message] + [{"role": "tool", "tool_call_id": c["id"], "content": "18 C"} for c in calls]
            back = self.chat(rng, "tool_result", history, tools=TOOLS, tool_choice="none", max_tokens=128)
            need(not back["message"].get("tool_calls"), "tool_result: a call although none was asked")
            if self.a.stub:
                need(back["message"]["content"].startswith("The tool said: 18 C"), "tool_result: %r" % back)

    def op_models(self, rng):
        _, raw = self.call(rng, "models", "GET", "/v1/models")
        need(json.loads(raw)["data"][0]["object"] == "model", "models")

    def op_health(self, rng):
        _, raw = self.call(rng, "health", "GET", "/health")
        need(json.loads(raw)["state"] in ("ready", "busy"), "health %r" % raw)

    def op_status(self, rng):
        _, raw = self.call(rng, "status", "GET", "/v1/sluice/status")
        need(json.loads(raw)["api_version"] == 1, "status")

    def op_metrics(self, rng):
        _, raw = self.call(rng, "metrics", "GET", "/metrics")
        need(b"sluice_queue_length " in raw, "metrics")

    def op_disconnect(self, rng):
        """Reads the start of a streamed answer and leaves."""
        text = "stub:forever" if self.a.stub else "Count from 1 to 200, one number per line."
        conn, tcp = self.connect(rng)
        try:
            conn.request("POST", CHAT, json.dumps({"messages": [{"role": "user", "content": text}], "stream": True,
                                                   "max_tokens": 2048}), self.headers(tcp))
            sock = conn.sock
            r = conn.getresponse()
            self.count("disconnect", r.status)
            need(r.status == 200, "disconnect: status %d" % r.status)
            seen = b""
            while seen.count(b"data: ") < rng.randrange(1, 4):
                piece = r.read1(4096)
                if not piece:
                    break
                seen += piece
            need(seen.startswith((b"data: ", b":")), "disconnect: %r" % seen[:80])
            if sock:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass  # the answer had already ended and the server closed first
            r.close()
        finally:
            conn.close()

    def op_malformed(self, rng):
        ok = {"messages": [{"role": "user", "content": "x"}]}
        cases = [("POST", CHAT, "{", None, 400), ("POST", CHAT, {}, None, 400),
                 ("POST", CHAT, dict(ok, temperature="warm"), None, 400),
                 ("POST", CHAT, dict(ok, tools=TOOLS + TOOLS[:1]), None, 400),
                 ("GET", "/nothing", None, None, 404), ("DELETE", "/v1/models", None, None, 405)]
        method, path, body, extra, want = rng.choice(cases)
        self.call(rng, "malformed", method, path, body, extra, want)
        if self.a.port:  # rules of TCP only
            extra, want = rng.choice([({"Content-Type": "text/plain"}, 415), ({"Origin": "http://evil.example"}, 403)])
            self.call(rng, "browser_rule", "POST", CHAT, ok, extra, want, how=self.connect(rng, tcp_only=True))

    def op_oversized(self, rng):
        if rng.random() < 0.5:
            body = b'{"messages":[{"role":"user","content":"' + b"a" * (8 << 20) + b'"}]}'
            self.call(rng, "oversized_body", "POST", CHAT, body, want=413)
        else:
            self.call(rng, "oversized_header", "GET", "/health", extra={"X-Long": "a" * 17000}, want=431)

    def op_engine_error(self, rng):
        """The stand-in's failures."""
        pick = rng.randrange(3)
        if pick == 2:
            self.stream(rng, "late_error", [{"role": "user", "content": "stub:late_error"}], error=True)
        else:
            word, want = [("stub:error", 500), ("stub:context_full", 400)][pick]
            self.call(rng, "engine_error", "POST", CHAT, {"messages": [{"role": "user", "content": word}]}, want=want)

    def op_burst(self, rng):
        """Alone: more requests at once than the slot and the queue hold."""
        text = "stub:slow=10,30" if self.a.stub else "Count from 1 to 30."
        results, n = [], self.a.queue + 4

        def one(seed):
            conn, tcp = self.connect(random.Random(seed))
            try:
                conn.request("POST", CHAT, json.dumps({"messages": [{"role": "user", "content": text}],
                                                       "max_tokens": 32}), self.headers(tcp))
                r = conn.getresponse()
                results.append((r.status, r.getheader("Retry-After"), r.read()))
            except (OSError, http.client.HTTPException) as e:
                results.append((0, None, repr(e).encode()))
            finally:
                conn.close()

        self.idle(rng)
        threads = [threading.Thread(target=one, args=(rng.random(),)) for _ in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for status, retry, raw in results:
            self.count("burst", status)
            need(status in (200, 429), "burst: status %d %.200r" % (status, raw))
            if status == 429:
                need(retry and json.loads(raw)["error"]["type"] == "busy", "burst: 429 shape %r" % raw)
        got = collections.Counter(s for s, _, _ in results)
        need(got[429] >= 1 and got[200] >= self.a.queue + 1, "burst of %d: %r" % (n, dict(got)))

    # ---- threads

    def idle(self, rng):
        end = time.monotonic() + 60
        while True:
            conn, tcp = self.connect(rng)
            try:
                conn.request("GET", "/v1/sluice/status", headers=self.headers(tcp))
                s = json.loads(conn.getresponse().read())
            finally:
                conn.close()
            if s["state"] in ("ready", "cache_released") and s["queue"]["waiting"] == 0:
                return
            need(time.monotonic() < end, "the server does not become idle: %r" % s)
            time.sleep(0.05)

    def fail(self, what):
        with self.lock:
            self.failures.append(what)
            if len(self.failures) >= 10:
                self.stop.set()

    def worker(self, number):
        rng = random.Random("%d/%d" % (self.a.seed, number))
        mix = [("chat", 15), ("stream", 18), ("reasoning", 10), ("tool", 20), ("models", 4), ("health", 4), ("status", 4),
               ("metrics", 3), ("disconnect", 8), ("malformed", 6), ("oversized", 1), ("burst", 1)]
        if self.a.stub:
            mix.append(("engine_error", 3))
        names, weights = zip(*mix)
        while not self.stop.is_set():
            name = rng.choices(names, weights)[0]
            alone = name == "burst"
            self.gate.hold() if alone else self.gate.enter()
            start = time.monotonic()
            try:
                if not self.stop.is_set():
                    getattr(self, "op_" + name)(rng)
                    with self.lock:
                        self.latency[name].append(time.monotonic() - start)
            except Unexpected as e:
                self.fail(str(e))
            except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError) as e:
                self.fail("%s: %r" % (name, e))
                time.sleep(0.2)
            finally:
                self.gate.release() if alone else self.gate.leave()

    def subscriber(self):
        """Holds one status stream open for the whole run."""
        rng = random.Random(self.a.seed)
        while not self.stop.is_set():
            conn, tcp = self.connect(rng)
            try:
                conn.request("GET", "/v1/sluice/events", headers=self.headers(tcp))
                r = conn.getresponse()
                need(r.status == 200, "events: status %d" % r.status)
                self.count("events", r.status)
                buf = b""
                while not self.stop.is_set():
                    piece = r.read1(65536)
                    need(piece, "events: the stream ended")
                    buf += piece
                    while b"\n\n" in buf:
                        block, buf = buf.split(b"\n\n", 1)
                        if block.startswith(b"data: "):
                            need(json.loads(block[6:])["api_version"] == 1, "events: %r" % block)
                            self.events_seen += 1
                        else:
                            need(block.startswith(b":"), "events: %r" % block)
            except (Unexpected, OSError, http.client.HTTPException, ValueError, KeyError) as e:
                if not self.stop.is_set():
                    self.fail("events: %s" % e)
                    time.sleep(1)
            finally:
                conn.close()


def proc_sample(pid):
    """VmRSS, descriptors and threads of the server; None if it is gone."""
    try:
        with open("/proc/%d/status" % pid) as f:
            fields = dict(line.split(":", 1) for line in f)
        if fields["State"].split()[0] == "Z":
            return None
        return {"rss_kib": int(fields["VmRSS"].split()[0]), "threads": int(fields["Threads"]),
                "fds": len(os.listdir("/proc/%d/fd" % pid))}
    except (OSError, KeyError):
        return None


def percentiles(values):
    v = sorted(values)
    at = lambda q: round(1000 * v[min(len(v) - 1, int(q * len(v)))], 1)
    return {"count": len(v), "p50_ms": at(0.5), "p95_ms": at(0.95), "p99_ms": at(0.99), "max_ms": at(1.0)}


def run(a, key, child):
    soak = Soak(a, key)
    pid = child.pid if child else a.pid
    every = a.checkpoint or max(10.0, min(60.0, a.duration / 10))
    rng = random.Random(a.seed)
    threads = [threading.Thread(target=soak.worker, args=(i,), daemon=True) for i in range(a.workers)]
    watcher = threading.Thread(target=soak.subscriber, daemon=True)
    start = time.monotonic()
    watcher.start()
    for t in threads:
        t.start()
    checkpoints, samples = [], []
    next_check, next_sample, next_line = start + every, start, start + 60

    def checkpoint():
        soak.gate.hold()
        try:
            soak.idle(rng)
            time.sleep(1.5)  # the server closes finished connections within a second
            s = proc_sample(pid) if pid else None
            if pid and s is None:
                soak.fail("the server process is gone")
                soak.stop.set()
            elif s:
                checkpoints.append(dict(t=round(time.monotonic() - start), **s))
        except (Unexpected, OSError, http.client.HTTPException, ValueError) as e:
            soak.fail("checkpoint: %s" % e)
            soak.stop.set()
        finally:
            soak.gate.release()

    while not soak.stop.is_set() and time.monotonic() - start < a.duration:
        time.sleep(0.2)
        now = time.monotonic()
        if now >= next_sample:
            next_sample = now + 5
            if pid:
                s = proc_sample(pid)
                if s is None:
                    soak.fail("the server process is gone")
                    soak.stop.set()
                else:
                    samples.append(dict(t=round(now - start), **s))
        if now >= next_line:
            next_line += 60
            with soak.lock:
                total = sum(soak.statuses.values())
                busy = sum(n for k, n in soak.statuses.items() if k.endswith(" 429"))
                last = samples[-1] if samples else {}
                print("%d min: %d responses, %d of them 429, %d failures, rss %s KiB, fds %s, threads %s" %
                      ((now - start) / 60, total, busy, len(soak.failures), last.get("rss_kib"), last.get("fds"),
                       last.get("threads")), flush=True)
        if now >= next_check:
            checkpoint()
            next_check = time.monotonic() + every
    if not soak.stop.is_set():
        checkpoint()
    soak.stop.set()
    for t in threads:
        t.join(a.timeout + 10)
        if t.is_alive():
            soak.fail("a client did not finish")
    seconds = time.monotonic() - start
    if child:
        child.send_signal(signal.SIGTERM)
        try:
            if child.wait(20) != 0:
                soak.fail("the server ended with status %d" % child.returncode)
        except subprocess.TimeoutExpired:
            soak.fail("the server did not stop")
            child.kill()
    failures = list(soak.failures)
    if pid:
        failures += judge(checkpoints, a.rss_bound_mib)
    return {
        "ok": not failures, "failures": failures, "seconds": round(seconds), "seed": a.seed, "workers": a.workers,
        "stub": a.stub, "leak_rule": "checkpoint 2 is the baseline; later VmRSS <= baseline + %g MiB, descriptors and "
        "threads <= baseline" % a.rss_bound_mib if pid else "not checked: no --pid or --spawn",
        "responses": sum(soak.statuses.values()), "statuses": dict(sorted(soak.statuses.items())),
        "latency": {k: percentiles(v) for k, v in sorted(soak.latency.items())}, "events_received": soak.events_seen,
        "checkpoints": checkpoints, "samples": samples,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, help="TCP port of the server")
    p.add_argument("--unix", help="Unix socket of the server")
    p.add_argument("--api-key-file", help="the key is its first line")
    p.add_argument("--pid", type=int, help="the server's process, for the leak rule")
    p.add_argument("--spawn", help="start this stand-in test program (test_api_main) and test it")
    p.add_argument("--work", default="server_soak_work", help="directory for the socket of --spawn")
    p.add_argument("--duration", type=float, default=120, help="seconds")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=3, help="clients at once; at most --queue + 1")
    p.add_argument("--queue", type=int, default=4, help="the server's queue length")
    p.add_argument("--checkpoint", type=float, help="seconds between checkpoints (default: duration/10, 10 to 60)")
    p.add_argument("--rss-bound-mib", type=float, default=16)
    p.add_argument("--timeout", type=float, default=120, help="seconds for one request")
    p.add_argument("--stub", action="store_true", help="the server runs the stand-in engine")
    p.add_argument("--out", help="write the summary JSON here")
    a = p.parse_args()
    if not (a.port or a.unix or a.spawn):
        p.error("give --port, --unix or --spawn")
    if a.workers < 1 or a.workers > a.queue + 1:
        p.error("--workers must be 1 to --queue + 1, or ordinary requests are refused with 429")
    key = None
    if a.api_key_file:
        with open(a.api_key_file) as f:
            key = f.readline().rstrip("\r\n")
    child = None
    try:
        if a.spawn:
            binary = os.path.abspath(a.spawn)
            os.makedirs(a.work, exist_ok=True)
            if a.out:
                a.out = os.path.abspath(a.out)
            os.chdir(a.work)
            os.makedirs("run", mode=0o700, exist_ok=True)
            a.unix = "run/sluice/server.sock"
            child = subprocess.Popen([binary, "--port", "0", "--unix", a.unix, "--queue", str(a.queue)],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            if not select.select([child.stdout], [], [], 10)[0]:
                print("the server did not start", file=sys.stderr)
                return 1
            a.port = int(child.stdout.readline().split()[1])
        summary = run(a, key, child)
    finally:
        if child and child.poll() is None:
            child.kill()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("ok", "seconds", "responses", "events_received", "failures")}))
    if summary["checkpoints"]:
        print("checkpoints:", " ".join("%d:%d/%d/%d" % (c["t"], c["rss_kib"], c["fds"], c["threads"])
                                       for c in summary["checkpoints"]), "(s:rssKiB/fds/threads)")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
