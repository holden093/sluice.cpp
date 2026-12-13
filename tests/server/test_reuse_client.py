#!/usr/bin/env python3
"""Prefix reuse at the endpoints (docs/dev/server-api.md, "Prompt reuse"), against the stand-in engine, over both APIs, streamed and not,
with each capability of the engine (--trim any, points, none).

The stand-in's tokens, which these numbers rely on: one token per byte, a begin token, a thinking token when thinking is on (the
OpenAI API's default; the Anthropic API's default is off), and for each message a role token, its bytes and an end token; then the
role token of the answer. So a prompt of messages m has len = h + sum(len(m) + 2) + 1 tokens, with h = 2 (OpenAI) or 1 (Anthropic).
The answer to a plain message "x" is "You said: x" and one end token.

Usage: test_reuse_client.py <test_api_main binary> <work dir>
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_api_client import VERSION, Server, answer, check, get, message_events, until  # noqa: E402

TRIMS = ("any", "points", "none")


def user(text):
    return {"role": "user", "content": text}


def assistant(text, reasoning=None):
    m = {"role": "assistant", "content": text}
    if reasoning:
        m["reasoning"] = reasoning
    return m


def system(text):
    return {"role": "system", "content": text}


def tokens(messages, h):
    """The prompt's length in the stand-in's tokens (messages with content only, and no reasoning)."""
    return h + sum(len(m["content"]) + 2 for m in messages) + 1


def generated(text, reasoning=""):
    """The tokens the stand-in feeds back for an answer: its thinking, its text and the end."""
    return (2 + len(reasoning) if reasoning else 0) + len(text) + 1


class Result:
    def __init__(self, status, prompt=None, cached=None, text="", reasoning="", body=None):
        self.status, self.prompt, self.cached, self.text, self.reasoning, self.body = status, prompt, cached, text, reasoning, body


class Chat:
    """One API, streamed or not, against one server."""

    def __init__(self, server, api, stream):
        self.s, self.api, self.stream = server, api, stream
        self.h = 2 if api == "openai" else 1

    def body(self, messages, **extra):
        msgs = [m for m in messages if m["role"] != "system"]
        sys_ = [m["content"] for m in messages if m["role"] == "system"]
        if self.api == "openai":
            out = []
            for m in messages:
                m = dict(m)
                if "reasoning" in m:
                    m["reasoning_content"] = m.pop("reasoning")
                out.append(m)
            body = {"messages": out, "stream": self.stream, **extra}
            if self.stream:
                body["stream_options"] = {"include_usage": True}
            return "/v1/chat/completions", body, {"Content-Type": "application/json"}
        body = {"model": "claude-test-1", "max_tokens": 1000, "messages": msgs, "stream": self.stream, **extra}
        if sys_:
            body["system"] = sys_[0]
        return "/v1/messages", body, VERSION

    def post(self, messages, **extra):
        conn = self.s.tcp()
        path, body, headers = self.body(messages, **extra)
        conn.request("POST", path, json.dumps(body), headers)
        return conn

    def read(self, conn):
        r = conn.getresponse()
        raw = r.read().decode()
        if r.status != 200:
            return Result(r.status, body=json.loads(raw))
        if self.api == "openai" and not self.stream:
            b = json.loads(raw)
            m = b["choices"][0]["message"]
            u = b["usage"]
            return Result(200, u["prompt_tokens"], u["prompt_tokens_details"]["cached_tokens"], m.get("content") or "",
                          m.get("reasoning_content") or "", b)
        if self.api == "openai":
            text = reasoning = ""
            usage = None
            for block in raw.split("\n\n"):
                if not block.startswith("data: ") or block == "data: [DONE]":
                    continue
                c = json.loads(block[6:])
                if c.get("usage"):
                    usage = c["usage"]
                for ch in c["choices"]:
                    text += ch["delta"].get("content") or ""
                    reasoning += ch["delta"].get("reasoning_content") or ""
            check(usage is not None, "no usage in the stream")
            return Result(200, usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"], text, reasoning)
        if not self.stream:
            b = json.loads(raw)
            u = b["usage"]
            return Result(200, u["input_tokens"] + u["cache_read_input_tokens"], u["cache_read_input_tokens"],
                          "".join(x["text"] for x in b["content"] if x["type"] == "text"), "", b)
        events = message_events(raw)
        u = events[0][1]["message"]["usage"]
        text = "".join(d["delta"]["text"] for n, d in events if n == "content_block_delta" and d["delta"]["type"] == "text_delta")
        return Result(200, u["input_tokens"] + u["cache_read_input_tokens"], u["cache_read_input_tokens"], text)

    def ask(self, messages, **extra):
        r = self.read(self.post(messages, **extra))
        check(r.status == 200, "status %d %r" % (r.status, r.body))
        return r

    def thinking_flipped(self):
        """extra fields that flip the default thinking setting"""
        if self.api == "openai":
            return {"chat_template_kwargs": {"enable_thinking": False}}
        return {"thinking": {"type": "enabled", "budget_tokens": 2000}}


def status_of(s):
    st, _, body = get(s.tcp(), "/v1/sluice/status")
    check(st == 200, "status %d" % st)
    return json.loads(body)


def settle(s):
    until(lambda: status_of(s)["state"] == "ready" and status_of(s)["queue"]["waiting"] == 0, "the server never became idle", 10)


def with_server(binary, trim, work, fn):
    s = Server(binary, "--trim", trim)
    try:
        fn(s)
    finally:
        s.stop()


def expect_hit(trim, any_, points, none=0):
    return {"any": any_, "points": points, "none": none}[trim]


# ---------------------------------------------------------------------------------------------------------------- the scenarios

def sc_extend(s, trim, chat):
    u1, u2, u3 = user("alpha question"), user("beta"), user("gamma")
    r1 = chat.ask([u1])
    n1 = tokens([u1], chat.h)
    check(r1.prompt == n1 and r1.cached == 0, "first request %d %d, wanted %d 0" % (r1.prompt, r1.cached, n1))
    check(r1.text == "You said: alpha question", "answer %r" % r1.text)
    s1 = n1 + generated(r1.text)
    settle(s)
    check(status_of(s)["context"]["used"] == s1, "context.used is the slot length: %r, wanted %d" % (status_of(s)["context"], s1))
    # extends the whole slot: everything is reused, with every capability
    h2 = [u1, assistant(r1.text), u2]
    r2 = chat.ask(h2)
    n2 = tokens(h2, chat.h)
    check(r2.prompt == n2 and r2.cached == s1, "extend: prompt %d cached %d, wanted %d %d" % (r2.prompt, r2.cached, n2, s1))
    s2 = n2 + generated(r2.text)
    h3 = h2 + [assistant(r2.text), u3]
    r3 = chat.ask(h3)
    check(r3.cached == s2 and r3.prompt == tokens(h3, chat.h), "extend again: cached %d, wanted %d" % (r3.cached, s2))
    if chat.api == "anthropic":  # what is counted is what the answer then reports
        conn = s.tcp()
        body = {"model": "claude-test-1", "messages": h3}
        conn.request("POST", "/v1/messages/count_tokens", json.dumps(body), VERSION)
        st, _, got = answer(conn)
        check(st == 200 and got["input_tokens"] == r3.prompt, "count %r, usage prompt %d" % (got, r3.prompt))


def sc_diverge(s, trim, chat):
    u1 = user("alpha question")
    r1 = chat.ask([u1])
    n1 = tokens([u1], chat.h)
    # the same history with another answer: what is shared is the whole first prompt (with the answer's role token)
    r2 = chat.ask([u1, assistant("zzz different"), user("x")])
    want = expect_hit(trim, n1, n1 - 1)
    check(r2.cached == want, "diverge at the answer, %s: cached %d, wanted %d" % (trim, r2.cached, want))
    # in the middle of the first message: the shared part is the template's head and the bytes before the difference
    chat.ask([u1])  # the slot is the first prompt's again
    r3 = chat.ask([user("alpha qXestion")])
    shared = chat.h + 1 + len("alpha q")  # begin, thinking, role, bytes
    want = expect_hit(trim, shared, chat.h)  # the point is the first message's start
    check(r3.cached == want, "diverge in the first message, %s: cached %d, wanted %d" % (trim, r3.cached, want))
    # nothing shared but the template's head
    r4 = chat.ask([user("bravo")])
    want = expect_hit(trim, chat.h + 1, chat.h)
    check(r4.cached == want, "different message, %s: cached %d, wanted %d" % (trim, r4.cached, want))


def sc_identical(s, trim, chat):
    u1 = user("alpha question")
    r1 = chat.ask([u1])
    n1 = tokens([u1], chat.h)
    r2 = chat.ask([u1])
    want = expect_hit(trim, n1 - 1, n1 - 1)  # one token is always processed
    check(r2.prompt == n1 and r2.cached == want, "identical, %s: prompt %d cached %d, wanted %d %d" % (trim, r2.prompt, r2.cached, n1, want))
    # sampling does not matter: a temperature change is a hit
    extra = {"temperature": 0.2, "top_p": 0.5}
    r3 = chat.ask([u1], **extra)
    check(r3.cached == want, "a temperature change is a hit: cached %d, wanted %d" % (r3.cached, want))


def sc_thinking_flip(s, trim, chat):
    u1 = user("alpha question")
    chat.ask([u1])
    r2 = chat.ask([u1], **chat.thinking_flipped())
    check(r2.cached == 0, "a thinking flip is a miss: cached %d" % r2.cached)
    r3 = chat.ask([u1])
    check(r3.cached == 0, "and flipped back: cached %d" % r3.cached)
    r4 = chat.ask([u1])
    check(r4.cached > 0 or trim == "none", "the same setting again is a hit: cached %d" % r4.cached)


def sc_alternate(s, trim, chat):
    a, b = [user("alpha question")], [user("bravo question")]
    r = chat.ask(a)
    check(r.cached == 0, "the first request: cached %d" % r.cached)
    head = expect_hit(trim, chat.h + 1, chat.h)  # only the template's head is shared: a hit of those few tokens under any and points, a miss under none
    for i, msgs in enumerate((b, a, b, a)):
        r = chat.ask(msgs)
        check(r.cached == head, "alternating %d, %s: cached %d, wanted %d" % (i, trim, r.cached, head))
    # the same client twice in a row does hit: the record was replaced by it
    r = chat.ask(a)
    r = chat.ask(a)
    check(r.cached == expect_hit(trim, tokens(a, chat.h) - 1, tokens(a, chat.h) - 1), "after alternating, the same prompt hits: %d" % r.cached)


def sc_shared_system(s, trim, chat):
    sp = "You are a careful assistant."
    a = [system(sp), user("alpha")]
    b = [system(sp), user("bravo")]
    chat.ask(a)
    r = chat.ask(b)
    # shared: begin, thinking, the system message whole, and the role of the user message; its start is a point
    want = expect_hit(trim, chat.h + len(sp) + 3, chat.h + len(sp) + 2)
    check(r.prompt == tokens(b, chat.h) and r.cached == want, "shared system prompt, %s: prompt %d cached %d, wanted %d" % (trim, r.prompt, r.cached, want))


def sc_cancel_in_prompt(s, trim, chat):
    text = "stub:slow_prompt=40 " + "x" * 120
    conn = chat.post([user(text)])
    time.sleep(0.12)
    conn.close()  # the client leaves in the middle of the prompt
    settle(s)
    used = status_of(s)["context"]["used"]
    n = tokens([user(text)], chat.h)
    check(used >= 16 and used < n and used % 16 == 0, "the consistent slot: whole batches, %d of %d" % (used, n))
    r = chat.ask([user(text)])
    check(r.cached == used and r.prompt == n, "the same request again reuses the reported slot: cached %d, wanted %d" % (r.cached, used))


def sc_fail_prompt_retry(s, trim, chat):
    pad = "p" * 60
    # with no record, the core cannot tell what state the failed turn left, so it keeps none: the retry starts over
    r = chat.read(chat.post([user(pad + " stub:fail_prompt")]))
    check(r.status == 500, "the failed prompt: %d" % r.status)
    settle(s)
    r = chat.ask([user(pad + " fine")])
    check(r.cached == 0, "no record before the failure: the retry starts over: cached %d" % r.cached)
    # with a record of the same state, the report of the failed turn is exact: the first batch that it computed is reused
    chat.ask([user("zzz")])
    r = chat.read(chat.post([user(pad + " stub:fail_prompt")]))
    check(r.status == 500, "the failed prompt again: %d" % r.status)
    settle(s)
    # what is kept of the record ("zzz" and its answer) and then one batch of 16: any cuts at the template's head and the role (h + 1),
    # points restores the start of the message (h), none starts over
    used = status_of(s)["context"]["used"]
    want = {"any": chat.h + 1 + 16, "points": chat.h + 16, "none": 16}[trim]
    check(used == want, "the failure left %d tokens, wanted %d" % (used, want))
    r = chat.ask([user(pad + " fine")])
    check(r.cached == used, "the retry reuses what the failed turn computed: cached %d, wanted %d" % (r.cached, used))


def sc_render_differs(s, trim, chat):
    if chat.api != "openai":
        return  # the thinking comes back as reasoning_content only in the OpenAI form here
    u1, u2 = user("stub:reasoning one"), user("two")
    r1 = chat.ask([u1])
    check(r1.reasoning and r1.text == "Here is the answer.", "the stand-in thinks first: %r %r" % (r1.reasoning, r1.text))
    n1 = tokens([u1], chat.h)
    s1 = n1 + generated(r1.text, r1.reasoning)
    # the answer comes back as it was generated: the whole slot is reused
    r2 = chat.ask([u1, assistant(r1.text, r1.reasoning), u2])
    check(r2.cached == s1, "thinking sent back: cached %d, wanted %d" % (r2.cached, s1))
    # a template that drops earlier thinking (render_differs): the prompts diverge at that message, and reuse stops there
    chat.ask([u1])
    r3 = chat.ask([u1, assistant(r1.text + " stub:render_differs", r1.reasoning), u2])
    want = expect_hit(trim, n1, n1 - 1)
    check(r3.cached == want, "render_differs, %s: cached %d, wanted %d" % (trim, r3.cached, want))


def sc_forget_point(s, trim, chat):
    # the point that the core plans to restore is gone (stub:forget_point): the engine starts over, and the answer says what was reused
    u1 = user("alpha question")
    chat.ask([u1])
    n1 = tokens([u1], chat.h)
    r = chat.ask([u1, assistant("zzz different"), user("x stub:forget_point")])
    want = expect_hit(trim, n1, 0)  # a cut (any) is not a restore: only a restore finds its point gone
    check(r.cached == want, "forget_point, %s: cached %d, wanted %d (the number comes from the engine, not from the plan)" % (trim, r.cached, want))


def sc_client_leaves_before_tokens(s, trim, chat):
    # the first request is still being tokenized when its client leaves: no turn is started for it, and the next one runs
    gone = chat.post([user("stub:slow_tokenize=400 gone")])
    time.sleep(0.1)
    queued = chat.post([user("next")])
    gone.close()
    r = chat.read(queued)
    check(r.status == 200 and r.text == "You said: next", "the next request after a client that left: %r" % r.status)
    check(not any("start stub:slow_tokenize" in line for line in s.log), "a turn was started for the client that left: %r" % s.log[-5:])


def sc_tokenize_error(s, trim, chat):
    # the engine cannot tokenize the request: its error ends the job, and the next request runs
    r = chat.read(chat.post([user("stub:fail_count one")]))
    check(r.status == 500, "tokenization error: %d" % r.status)
    err = r.body["error"] if chat.api == "openai" else r.body["error"]
    check(err["message"], "the engine's message: %r" % r.body)
    r = chat.ask([user("two")])
    check(r.text == "You said: two", "after the error: %r" % r.text)


# ---- the state key: the engine's own part of it (a reloaded model, profile or template) changes between two requests

def set_key(path, text):
    with open(path, "w") as f:
        f.write(text + "\n")


def key_server(binary, trim, work, *args):
    path = os.path.join(work, "key")
    set_key(path, "a")
    return Server(binary, "--trim", trim, "--key-file", path, *args), path


def no_fallback(s, what):
    time.sleep(0.1)
    check(not any("fallback" in line for line in s.log),
          "%s: the core must decide to start over itself, not rely on the engine's check: %r" % (what, [l for l in s.log if "fallback" in l]))


def key_change(binary, work, trim, api):
    s, path = key_server(binary, trim, work)
    try:
        chat = Chat(s, api, False)
        u1, u2, u3 = user("alpha question"), user("beta"), user("gamma")
        r1 = chat.ask([u1])
        s1 = tokens([u1], chat.h) + generated(r1.text)
        h2 = [u1, assistant(r1.text), u2]
        r2 = chat.ask(h2)
        check(r2.cached == s1, "the same key: cached %d, wanted %d" % (r2.cached, s1))
        # the engine's key changes: the core itself starts over (the key that ENG_TOKENS gives), whatever the tokens say
        set_key(path, "b")
        s2 = tokens(h2, chat.h) + generated(r2.text)
        h3 = h2 + [assistant(r2.text), u3]
        r3 = chat.ask(h3)
        check(r3.cached == 0 and r3.prompt == tokens(h3, chat.h), "another key: cached %d, wanted 0" % r3.cached)
        no_fallback(s, "another key")
        # and under the new key the slot is reused again
        h4 = h3 + [assistant(r3.text), user("delta")]
        r4 = chat.ask(h4)
        check(r4.cached == tokens(h3, chat.h) + generated(r3.text), "the new key's slot: cached %d" % r4.cached)
        no_fallback(s, "the new key")
    finally:
        s.stop()


def error_under_another_key(binary, work, trim, api):
    s, path = key_server(binary, trim, work, "--context", "80")
    try:
        chat = Chat(s, api, False)
        u1 = user("alpha question")
        r1 = chat.ask([u1])
        set_key(path, "b")
        # a prompt that does not fit: the engine leaves its state (built under the key a) alone, and says so
        r2 = chat.read(chat.post([u1, assistant(r1.text), user("q" * 200)]))
        check(r2.status == 400, "a prompt that does not fit: %d" % r2.status)
        settle(s)
        # the core must not claim that state for the key b: the next request, which extends it under b, starts over by itself
        r3 = chat.ask([u1, assistant(r1.text), user("again")])
        check(r3.cached == 0, "after an error under another key: cached %d, wanted 0" % r3.cached)
        no_fallback(s, "after an error under another key")
    finally:
        s.stop()


SCENARIOS = [sc_extend, sc_diverge, sc_identical, sc_thinking_flip, sc_alternate, sc_shared_system, sc_cancel_in_prompt,
             sc_fail_prompt_retry, sc_render_differs, sc_forget_point, sc_client_leaves_before_tokens, sc_tokenize_error]


def main():
    binary, work = os.path.abspath(sys.argv[1]), sys.argv[2]
    os.makedirs(work, exist_ok=True)
    os.chdir(work)
    for trim in TRIMS:
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                for sc in SCENARIOS:
                    def run(s, sc=sc, api=api, stream=stream):
                        sc(s, trim, Chat(s, api, stream))
                    with_server(binary, trim, work, run)
                print("ok   %-6s %-9s %s" % (trim, api, "streamed" if stream else "whole"), flush=True)
        for api in ("openai", "anthropic"):
            key_change(binary, work, trim, api)
            error_under_another_key(binary, work, trim, api)
            print("ok   %-6s %-9s the state key" % (trim, api), flush=True)
    print("ok")


if __name__ == "__main__":
    main()
