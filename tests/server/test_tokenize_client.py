#!/usr/bin/env python3
"""SV1: tokenization off the engine worker and the per-request prompt cap (docs/dev/server-api.md, "Limits of a prompt"), against the stand-in engine,
over both APIs, streamed and not.

The stand-in tokenizes on threads of its own (stub:slow_tokenize=MS slows one tokenization), and its tokens are one per byte of the rendering (see
test_reuse_client.py). The scenarios:
  small_not_delayed   a request that tokenizes for 1.5 s does not hold up a small one sent after it: the small one is answered in under 0.7 s
  overlap_with_turn   a request tokenizes while a turn runs, and starts as soon as the turn ends (the times do not add up)
  cap_bytes           a prompt over the byte cap is refused 413 before tokenizing (no engine line, the slot untouched, the next request reuses it)
  cap_tokens          a prompt over the token cap is refused 413 after tokenizing, and one over the context limit 400 context_full without a turn
  count_tokens        both caps hold for POST /v1/messages/count_tokens (Anthropic only)
  reorder_key         a request tokenized slowly under one key is overtaken by one under another key that changes the slot: no wrong reuse
  cancel_tokenizing   a client that leaves while its request is tokenized starts no turn, and the clients that left are bounded (429)
Usage: test_tokenize_client.py <test_api_main binary> <work dir>
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_api_client import VERSION, Server, check, until  # noqa: E402
from test_reuse_client import Chat, settle, status_of, tokens, user  # noqa: E402

SLOW = 1500  # ms of the slow tokenization
BOUND = 0.7  # seconds: what a small request may wait behind it


def error_ok(chat, r, status, openai_type):
    check(r.status == status, "status %d, wanted %d: %r" % (r.status, status, r.body))
    e = r.body["error"]
    if chat.api == "openai":
        check(e["type"] == openai_type and e["message"] and e["hint"], "error shape %r" % r.body)
    else:
        check(r.body.get("type") == "error" and e["message"], "error shape %r" % r.body)
        if status == 413:
            check(e["type"] == "request_too_large", "type %r" % e)


def starts(s):
    return [line for line in s.log if line.startswith("start ")]


def reached(s, word, marker):
    """the stand-in's log lines of a tokenization (word 'tokenize') or a count ('count') of a request with this marker in its message"""
    return [line for line in s.log if line.startswith(word + " ") and marker in line]


# the over-cap prompts carry stub:slow_tokenize / stub:slow_count of 3 s: refused after being tokenized (or counted), the answer would come
# 3 s late, and the stand-in would have logged the tokenization. Refused before, it comes at once and the log has no such line.
OVER = 3000
FAST = 1.0


def sc_small_not_delayed(s, chat):
    big = chat.post([user("stub:slow_tokenize=%d big" % SLOW)])
    t0 = time.monotonic()
    time.sleep(0.1)
    small = chat.post([user("hello")])
    r = chat.read(small)
    waited = time.monotonic() - t0
    check(r.status == 200 and r.text == "You said: hello", "the small request: %r %r" % (r.status, r.text))
    check(waited < BOUND, "the small request waited %.2f s behind a request that tokenizes for %.1f s (bound %.1f)" % (waited, SLOW / 1000, BOUND))
    rb = chat.read(big)
    total = time.monotonic() - t0
    check(rb.status == 200 and rb.text.startswith("You said: stub:slow_tokenize"), "the big request: %r %r" % (rb.status, rb.text))
    check(total >= SLOW / 1000 * 0.9, "the big request answered after %.2f s: it did not tokenize" % total)


def sc_overlap_with_turn(s, chat):
    running = chat.post([user("stub:slow=20,100 run")])  # a turn of about 2 s
    until(lambda: any("start stub:slow=20" in line for line in s.log), "the turn did not start")
    t0 = time.monotonic()
    big = chat.post([user("stub:slow_tokenize=%d big" % SLOW)])
    r = chat.read(running)
    ended = time.monotonic() - t0
    check(r.status == 200, "the running turn: %r" % r.status)
    rb = chat.read(big)
    total = time.monotonic() - t0
    check(rb.status == 200, "the big request: %r" % rb.status)
    # the tokenization of the big request ran during the turn: it is answered right after the turn ends, not a tokenization later
    check(total < ended + 0.5, "the big request needed %.2f s after the turn ended at %.2f s: its tokenization did not overlap the turn" % (total - ended, ended))


def sc_cap_bytes(s, chat):
    u1 = user("alpha question")
    r1 = chat.ask([u1])
    settle(s)
    used = status_of(s)["context"]["used"]
    n_starts = len(starts(s))
    t0 = time.monotonic()
    r = chat.read(chat.post([user("stub:slow_tokenize=3000 overbytes " + "x" * OVER)]))
    took = time.monotonic() - t0
    error_ok(chat, r, 413, "too_large")
    check(took < FAST, "the refusal over the byte cap took %.2f s: the prompt was tokenized first" % took)
    time.sleep(0.2)
    check(not reached(s, "tokenize", "overbytes"), "a prompt over the byte cap reached the tokenizer: %r" % reached(s, "tokenize", "overbytes"))
    check(len(starts(s)) == n_starts, "a turn started for a prompt over the byte cap: %r" % s.log[-3:])
    settle(s)
    check(status_of(s)["context"]["used"] == used, "the slot changed: %r, wanted %d" % (status_of(s)["context"], used))
    # the slot is still there: the next request extends it
    h = [u1, {"role": "assistant", "content": r1.text}, user("beta")]
    r2 = chat.ask(h)
    check(r2.cached == used, "after the refusal cached %d, wanted %d" % (r2.cached, used))
    # the cap counts every part of the prompt: a long tool schema is refused too
    if chat.api == "openai":
        conn = s.tcp()
        body = {"messages": [user("stub:slow_tokenize=3000 overtools")], "tools": [{"type": "function", "function": {"name": "f", "description": "d" * 3000, "parameters": {"type": "object"}}}]}
        t0 = time.monotonic()
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        check(resp.status == 413, "a tool description over the cap: %d" % resp.status)
        check(time.monotonic() - t0 < FAST, "the tools were tokenized before the refusal")
        time.sleep(0.2)
        check(not reached(s, "tokenize", "overtools"), "a tool description over the cap reached the tokenizer")


def sc_cap_tokens(s, chat):
    n_starts = len(starts(s))
    r = chat.read(chat.post([user("y" * 80)]))  # about 85 tokens, over the cap of 60, under the byte cap
    error_ok(chat, r, 413, "too_large")
    check(len(starts(s)) == n_starts, "a turn started for a prompt over the token cap")
    ok = chat.ask([user("short")])
    check(ok.text == "You said: short", "a prompt under the cap: %r" % ok.text)


def sc_context(s, chat):
    # no token cap given: the engine's context limit (100 here) is the cap, and the core refuses before it starts a turn
    n_starts = len(starts(s))
    r = chat.read(chat.post([user("z" * 150)]))
    error_ok(chat, r, 400, "context_full")
    check(len(starts(s)) == n_starts, "a turn started for a prompt over the context limit")
    ok = chat.ask([user("short")])
    check(ok.status == 200, "a prompt under the limit")


def count(s, body):
    conn = s.tcp()
    conn.request("POST", "/v1/messages/count_tokens", json.dumps(body), VERSION)
    r = conn.getresponse()
    return r.status, json.loads(r.read())


def sc_count_tokens(s, kind_of_cap):
    msg = lambda text: {"model": "claude-test-1", "messages": [{"role": "user", "content": text}]}  # noqa: E731
    st, b = count(s, msg("fine"))
    check(st == 200 and b["input_tokens"] == tokens([user("fine")], 1), "count under the caps: %d %r" % (st, b))
    if kind_of_cap == "bytes":  # refused before the count is asked for: at once, and the stand-in never sees it
        t0 = time.monotonic()
        st, b = count(s, msg("stub:slow_count=3000 overcount " + "w" * OVER))
        check(time.monotonic() - t0 < FAST, "the refusal over the byte cap of count_tokens took %.2f s: it was counted first" % (time.monotonic() - t0))
        time.sleep(0.2)
        check(not reached(s, "count", "overcount"), "a count over the byte cap reached the engine")
    else:  # the token cap needs the count
        st, b = count(s, msg("w" * 80))
    check(st == 413 and b["error"]["type"] == "request_too_large", "count over the %s cap: %d %r" % (kind_of_cap, st, b))


def sc_cancel_tokenizing(s, chat):
    n_starts = len(starts(s))
    gone = chat.post([user("stub:slow_tokenize=800 gone")])
    time.sleep(0.1)
    gone.close()
    ok = chat.read(chat.post([user("next")]))
    check(ok.status == 200 and ok.text == "You said: next", "the request after the client that left: %r" % ok.status)
    check(not any("stub:slow_tokenize" in line for line in starts(s)), "a turn started for the client that left")
    settle(s)
    # clients that leave while they are tokenized stay bounded: the core takes at most queue + 1 + 8 tokenizations, then 429
    refused = 0
    for i in range(40):
        conn = s.tcp()
        path, body, headers = chat.body([user("stub:slow_tokenize=600 leave %d" % i)])
        conn.request("POST", path, json.dumps(body), headers)
        conn.sock.settimeout(0.05)
        try:
            resp = conn.getresponse()
            refused += resp.status == 429
            resp.read()
        except OSError:
            pass
        conn.close()
    check(refused > 0, "no 429 for 40 requests that leave while they are tokenized")
    until(lambda: status_of(s)["queue"]["waiting"] == 0 and status_of(s)["state"] == "ready", "the server never became idle", 15)
    # the tokenizations of the clients that left still run (the engine's pool); the server takes new requests again when they are done
    end = time.monotonic() + 15
    while True:
        ok = chat.read(chat.post([user("after")]))
        if ok.status != 429 or time.monotonic() > end:
            break
        time.sleep(0.2)
    check(ok.status == 200 and ok.text == "You said: after", "the request after the clients that left: %r" % ok.status)


def set_key(path, text):
    with open(path, "w") as f:
        f.write(text + "\n")


def sc_reorder_key(binary, api, stream, change_key):
    """A request that is tokenized slowly (key a) is overtaken by one tokenized under key b that changes the slot; the key is a again when the
    first starts, so only the core's own rule (a resume only under the key of the slot) keeps it from a wrong reuse. Also with one key."""
    path = os.path.join(os.getcwd(), "key-%s-%s-%d" % (api, stream, change_key))
    set_key(path, "a")
    s = Server(binary, "--trim", "any", "--key-file", path)
    try:
        chat = Chat(s, api, stream)
        u1 = user("alpha question that is long enough")
        r1 = chat.ask([u1])
        settle(s)
        hist = [u1, {"role": "assistant", "content": r1.text}]
        run = chat.post(hist + [user("stub:slow=10,100 run")])  # a turn of about 1 s
        until(lambda: any("start stub:slow=10" in line for line in s.log), "the running turn did not start")
        a = chat.post(hist + [user("stub:slow_tokenize=1800 gamma")])  # its key is read when the tokenization ends, about 1.8 s
        time.sleep(0.1)
        if change_key:
            set_key(path, "b")
        b = chat.post(hist + [user("beta")])
        time.sleep(0.3)  # b is tokenized under key b
        if change_key:
            set_key(path, "a")
        r_run, r_b = chat.read(run), chat.read(b)
        t_b = time.monotonic()
        r_a = chat.read(a)
        check(r_run.status == r_b.status == r_a.status == 200, "statuses %r %r %r" % (r_run.status, r_b.status, r_a.status))
        check(t_b < time.monotonic(), "b was not answered before a")
        order = [line for line in starts(s) if "beta" in line or "slow_tokenize" in line]
        check("beta" in order[0], "b did not start before a: %r" % order)
        if change_key:
            check(r_a.cached == 0, "a was tokenized under key a after b (key b) changed the slot: cached %r, wanted 0 (a wrong reuse)" % r_a.cached)
            check(r_b.cached == 0, "b under key b after the turn under key a: cached %r, wanted 0" % r_b.cached)
        else:
            check(r_a.cached > 0, "one key: a shares the history with b's slot, cached %r" % r_a.cached)
        check(not [line for line in s.log if "fallback" in line], "fallback lines: the core must decide itself: %r" % [line for line in s.log if "fallback" in line])
    finally:
        s.stop()


FAILED = []


def one(binary, name, fn, chat_args, *server_args):
    """runs one scenario on a server of its own; a failure is recorded and the others still run"""
    s = Server(binary, *server_args)
    try:
        try:
            fn(s, Chat(s, *chat_args)) if chat_args else fn(s)
        finally:
            s.stop()
        print("ok   %s" % name, flush=True)
    except (AssertionError, OSError, KeyError, ValueError) as e:
        FAILED.append(name)
        print("FAIL %s: %s" % (name, e), flush=True)


def main():
    binary, work = os.path.abspath(sys.argv[1]), sys.argv[2]
    os.makedirs(work, exist_ok=True)
    os.chdir(work)
    for api in ("openai", "anthropic"):
        for stream in (False, True):
            tag = "%s %s" % (api, "streamed" if stream else "whole")
            one(binary, "small_not_delayed %s" % tag, sc_small_not_delayed, (api, stream), "--queue", "4")
            one(binary, "overlap_with_turn %s" % tag, sc_overlap_with_turn, (api, stream), "--queue", "4")
            one(binary, "cap_bytes %s" % tag, sc_cap_bytes, (api, stream), "--max-prompt-bytes", "2000")
            one(binary, "cap_tokens %s" % tag, sc_cap_tokens, (api, stream), "--max-prompt-tokens", "60")
            one(binary, "context %s" % tag, sc_context, (api, stream), "--context", "100")
            one(binary, "cancel_tokenizing %s" % tag, sc_cancel_tokenizing, (api, stream), "--queue", "4")
    for api in ("openai", "anthropic"):
        for stream in (False, True):
            for change in (True, False):
                name = "reorder_key %s %s %s" % (api, "streamed" if stream else "whole", "key changes" if change else "one key")
                try:
                    sc_reorder_key(binary, api, stream, change)
                    print("ok   %s" % name, flush=True)
                except (AssertionError, OSError, KeyError, ValueError) as e:
                    FAILED.append(name)
                    print("FAIL %s: %s" % (name, e), flush=True)
    one(binary, "count_tokens bytes", lambda s: sc_count_tokens(s, "bytes"), None, "--max-prompt-bytes", "2000")
    one(binary, "count_tokens tokens", lambda s: sc_count_tokens(s, "tokens"), None, "--max-prompt-tokens", "60")
    if FAILED:
        print("%d scenarios failed: %s" % (len(FAILED), ", ".join(FAILED)))
        sys.exit(1)
    print("ok")


if __name__ == "__main__":
    main()
