#!/usr/bin/env python3
"""The framing of our answers against answers recorded from a real server (tests/server/fixtures/strata/).

Content differs, so shapes are compared: which fields there are, their types, the kinds of the stream events and their
order. The known differences are listed in the fixtures' README.md and removed here, each where it applies.

Usage: test_fixtures.py <test_api_main binary> <fixture dir>
"""
import http.client
import json
import os
import select
import shlex
import signal
import subprocess
import sys

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def check(ok, what):
    if not ok:
        raise AssertionError(what)


def shape(v):
    if isinstance(v, dict):
        return {k: shape(x) for k, x in v.items()}
    if isinstance(v, list):
        return [shape(x) for x in v]
    return type(v).__name__


def recorded(directory, name):
    with open(os.path.join(directory, name + ".response"), "rb") as f:
        head, body = f.read().split(b"\r\n\r\n", 1)
    check(head.startswith(b"HTTP/1.0 200") or head.startswith(b"HTTP/1.1 200"), name + ": status")
    return head.decode(), body.decode()


def events(raw):
    """The data payloads, up to and including [DONE]; only comment lines may follow it."""
    out = []
    for block in raw.split("\n\n"):
        if not block or block.startswith(":"):
            continue
        check(block.startswith("data: ") and "\n" not in block, "one data line per event: %r" % block)
        check(not out or out[-1] != "[DONE]", "data after [DONE]")
        out.append(block[6:])
    check(out and out[-1] == "[DONE]", "no [DONE]")
    return [json.loads(x) for x in out[:-1]]


def strip(chunk, theirs):
    """Takes out the known differences."""
    chunk = json.loads(json.dumps(chunk))
    if theirs:
        chunk.pop("timings", None)  # Strata's own extension
        if chunk.get("usage") is not None:
            chunk["usage"].pop("completion_tokens_details", None)  # counted by Strata, not by our engine interface
    for choice in chunk["choices"]:
        for part in ("delta", "message"):
            if part in choice and not theirs:
                if "reasoning_content" in choice[part]:  # we send the same text twice, for other clients
                    check(choice[part].pop("reasoning") == choice[part]["reasoning_content"], "reasoning twice")
    return chunk


def kind(chunk):
    if not chunk["choices"]:
        return "usage"
    c = chunk["choices"][0]
    if c["finish_reason"]:
        return "finish:" + c["finish_reason"]
    d = c["delta"]
    for k in ("role", "reasoning_content", "tool_calls", "content"):
        if k in d:
            return k
    return "empty"


def collapse(kinds):
    return [k for i, k in enumerate(kinds) if not i or kinds[i - 1] != k]


def compare_stream(name, theirs, ours, asked_usage):
    theirs = [strip(c, True) for c in theirs]
    ours = [strip(c, False) for c in ours]
    if asked_usage:  # OpenAI: every chunk but the last has "usage": null. Strata leaves the field out.
        for c in ours[:-1]:
            check(c.pop("usage", 0) is None, "%s: no usage null in %r" % (name, c))
    if not asked_usage:  # Strata then puts the usage on the last chunk, unasked; OpenAI and we do not
        theirs[-1].pop("usage", None)
    a, b = collapse([kind(c) for c in theirs]), collapse([kind(c) for c in ours])
    check(a == b, "%s: events %r, ours %r" % (name, a, b))
    for k in dict.fromkeys(a):
        want = shape(next(c for c in theirs if kind(c) == k))
        got = [c for c in ours if kind(c) == k]
        if k != "tool_calls":
            for c in got:
                check(shape(c) == want, "%s: %s chunk %r, ours %r" % (name, k, want, shape(c)))
            continue
        # the first delta of a call has the recorded shape; later ones only add arguments
        seen = set()
        for c in got:
            call = c["choices"][0]["delta"]["tool_calls"]
            check(len(call) == 1 and isinstance(call[0].get("index"), int), "%s: tool delta %r" % (name, call))
            if call[0]["index"] not in seen:
                seen.add(call[0]["index"])
                check(shape(c) == want, "%s: first tool delta %r, ours %r" % (name, want, shape(c)))
            else:
                check(shape(call[0]) == {"index": "int", "function": {"arguments": "str"}},
                      "%s: later tool delta %r" % (name, call[0]))
    check(theirs[0]["choices"][0]["delta"] == ours[0]["choices"][0]["delta"], "%s: the first delta %r, ours %r" %
          (name, theirs[0]["choices"][0]["delta"], ours[0]["choices"][0]["delta"]))
    check(len({c["id"] for c in ours}) == 1 and len({c["id"] for c in theirs}) == 1, name + ": one id")


def main():
    binary, fixtures = sys.argv[1], sys.argv[2]
    launcher = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
    p = subprocess.Popen(launcher + [binary, "--port", "0"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        check(select.select([p.stdout], [], [], 10)[0], "no start line")
        port = int(p.stdout.readline().split()[1])

        def ask(name, text):
            """Our answer to the recorded request, with the user message replaced by a word for the stand-in."""
            with open(os.path.join(fixtures, name + ".request.json")) as f:
                body = json.load(f)
            body["messages"][-1]["content"] = text
            del body["model"]
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = conn.getresponse()
            data = r.read().decode()
            check(r.status == 200, "%s: %d %s" % (name, r.status, data))
            return r.getheader("Content-Type"), data, body

        for name, text in [("stream", "stub:reasoning"), ("reasoning", "stub:reasoning"),
                           ("tool_stream", "stub:reasoning stub:tool")]:
            head, raw = recorded(fixtures, name)
            ctype, ours, body = ask(name, text)
            check("Content-Type: text/event-stream" in head and ctype == "text/event-stream", name + ": type")
            compare_stream(name, events(raw), events(ours), "stream_options" in body)
            print("ok   " + name, flush=True)

        for name, text in [("plain", "stub:reasoning"), ("tool", "stub:reasoning stub:tool")]:
            head, raw = recorded(fixtures, name)
            ctype, ours, _ = ask(name, text)
            check("Content-Type: application/json" in head and ctype == "application/json", name + ": type")
            a, b = strip(json.loads(raw), True), strip(json.loads(ours), False)
            check(shape(a) == shape(b), "%s: %r, ours %r" % (name, shape(a), shape(b)))
            check(a["object"] == b["object"] and a["choices"][0]["finish_reason"] == b["choices"][0]["finish_reason"],
                  name + ": object and finish")
            print("ok   " + name, flush=True)
    finally:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(10)
        finally:
            if p.poll() is None:
                p.kill()


if __name__ == "__main__":
    main()
