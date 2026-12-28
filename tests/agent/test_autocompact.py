"""Automatic compaction under a pseudo-terminal (docs/dev/agent.md, "Compacting"). A long session against the stand-in server
with a small context, through a proxy that records requests and answers; and a scripted server for the length stop, the tool
rounds and the off switch. Usage: test_autocompact.py AGENT SERVER WORK"""
import glob
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ui import AGENT, LAUNCHER, SERVER, WORK, Session, check  # noqa: E402
from test_tools import Scripted, make_project, read  # noqa: E402

INSTRUCTION = "AUTO-MARK: write the summary now."
SYSTEM = "You are the auto compaction test."
HEAD = "[sluice-agent] Summary of the earlier part"
CONTEXT = 16000


class Proxy:
    """Passes each connection to the stand-in server and keeps the chat requests with what was answered."""

    def __init__(self, backend):
        self.backend = backend
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        self.chats = []  # (request, answer bytes)
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self.serve, args=(c,), daemon=True).start()

    def serve(self, c):
        data = b""
        while b"\r\n\r\n" not in data:
            piece = c.recv(65536)
            if not piece:
                return c.close()
            data += piece
        head, body = data.split(b"\r\n\r\n", 1)
        n = re.search(rb"(?i)content-length: (\d+)", head)
        while n and len(body) < int(n.group(1)):
            body += c.recv(65536)
        chat = head.startswith(b"POST ")
        if chat:
            entry = [json.loads(body), b""]
            self.chats.append(entry)
        s = socket.create_connection(("127.0.0.1", self.backend))
        head = re.sub(rb"(?i)\r\nhost: [^\r]*", b"\r\nHost: 127.0.0.1:%d" % self.backend, head)
        head = re.sub(rb"(?i)\r\nconnection: [^\r]*", b"", head) + b"\r\nConnection: close"
        s.sendall(head + b"\r\n\r\n" + body)
        while True:
            try:
                piece = s.recv(65536)
            except OSError:
                break
            if not piece:
                break
            if chat:
                entry[1] += piece
            try:
                c.sendall(piece)
            except OSError:
                break
        s.close()
        c.close()


def finish_of(answer):
    got = re.findall(rb'"finish_reason":"(\w+)"', answer)
    return got[-1].decode() if got else None


def cached_of(answer):
    got = re.findall(rb'"cached_tokens":(\d+)', answer)
    return int(got[-1]) if got else -1


def is_summary(request):
    return request["messages"][-1]["content"] == INSTRUCTION


def paired(messages):
    ok, pending = True, []
    for m in messages:
        if m["role"] == "tool":
            ok &= m["tool_call_id"] in pending
            if m["tool_call_id"] in pending:
                pending.remove(m["tool_call_id"])
        else:
            ok &= not pending
            pending = [c["id"] for c in m.get("tool_calls", [])]
    return ok and not pending


def events(kind, data):
    return data.count(kind)


# ---- the scripted server: usage, length stops

mode = {"cut": 0, "usage": None, "detail": None, "completion": 3, "summary": "SUMMARY-TEXT short.", "plain_usage": None, "full": 0}


def event(delta, finish=None, **more):
    choice = dict({"index": 0, "delta": delta}, **more)
    if finish:
        choice["finish_reason"] = finish
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"


def usage(prompt, completion):
    return b"data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}).encode() + b"\n\n"


def reply(self, request):
    last = request["messages"][-1]
    if mode["full"]:  # the conversation is over the server's reach: a summary is cut, any other request is refused
        if is_summary(request):
            return event({"content": "half a summ"}, "length") + b"data: [DONE]\n\n"
        body = json.dumps({"error": {"type": "context_full", "message": "The conversation is longer than the model can read: the GPU attends at most 2051 tokens; "
                                     "this request has 2100.", "hint": "Start a new conversation or shorten the history."}}).encode()
        return b"HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(body), body)
    if is_summary(request):
        return event({"content": mode["summary"]}, "stop") + b"data: [DONE]\n\n"
    word = [m["content"] for m in request["messages"] if m["role"] == "user"][-1]
    if word.startswith("cut") and last["role"] == "user" and mode["cut"]:
        mode["cut"] -= 1
        more = {"sluice_finish_detail": mode["detail"]} if mode["detail"] else {}
        return (event({"content": "PARTIAL-ANSWER"}) + event({}, "length", **more) + usage(5000, mode["completion"])
                + b"data: [DONE]\n\n")
    if word.startswith("tools") and last["role"] != "tool":
        args = json.dumps({"path": "notes.txt", "why": "look"})
        out = event({"tool_calls": [{"index": 0, "id": "call%d" % len(self.requests), "type": "function",
                                     "function": {"name": "read_file", "arguments": args}}]}) + event({}, "tool_calls")
        if mode["usage"]:
            out += usage(*mode["usage"])
        return out + b"data: [DONE]\n\n"
    more = usage(*mode["plain_usage"]) if mode["plain_usage"] else b""
    return event({"content": "plain answer"}) + event({}, "stop") + more + b"data: [DONE]\n\n"


Scripted.reply = reply


def words(s):
    """The screen as one line: a note is wrapped at the width."""
    return " ".join(s.screen().text().split())


def W(name, size=600):
    return name + " " + "w" * size


def main():
    project = make_project()
    live, servers = [], []
    folder = WORK + "/prompts"
    os.makedirs(folder)
    with open(folder + "/scripted.prompt", "w") as f:
        f.write("[system]\n%s\n[compact]\n%s\n" % (SYSTEM, INSTRUCTION))
    os.makedirs(WORK + "/home", exist_ok=True)

    def start(port, *args, env=None):
        e = {"HOME": WORK + "/home", "SLUICE_AGENT_PERSONA": "none", "SLUICE_AGENT_PROMPT_DIR": folder,
             "XDG_STATE_HOME": WORK + "/state-%d" % len(live)}
        e.update(env or {})
        s = Session("--url", "http://127.0.0.1:%d" % port, "--project", project, "--model", "scripted", "--approval-delay", "0",
                    *args, rows=40, cols=110, env=e)
        live.append(s)
        s.sees("Ask anything")
        return s

    def leave(s):
        s.send("\x15\x04")
        s.finish(0)

    def settle(s, requests):
        """Waits until no new request has come for a second."""
        end, n, since = time.time() + 30, len(requests()), time.time()
        while time.time() < end and time.time() - since < 1.0:
            s.pump(0.05)
            if len(requests()) != n:
                n, since = len(requests()), time.time()

    def turn(s, word, requests):
        first = len(requests())
        s.send(word + "\r")
        end = time.time() + 30
        while len(requests()) == first and time.time() < end:
            s.pump(0.05)
        check(len(requests()) > first, "no request for %r:\n%s" % (word[:40], s.screen().text()))
        settle(s, requests)
        return requests()[first:]

    def stand_in():
        with socket.socket() as t:
            t.bind(("127.0.0.1", 0))
            port = t.getsockname()[1]
        p = subprocess.Popen(LAUNCHER + [SERVER, "--port", str(port), "--context", str(CONTEXT), "--trim", "points", "--max-points", "60"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        servers.append(p)
        end = time.time() + 10
        while time.time() < end:
            try:
                socket.create_connection(("127.0.0.1", port), 0.2).close()
                return Proxy(port)
            except OSError:
                time.sleep(0.05)
        raise AssertionError("the stand-in did not start")

    try:
        # ---- a long session against the stand-in with a small context: never a length stop, never a refusal
        proxy = stand_in()
        s = start(proxy.port)
        chats = lambda: proxy.chats
        shown = 0
        for i in range(14):
            turn(s, "turn%d %s" % (i, "x " * 700), chats)
            shown += "Conversation compacted" in words(s)
        for request, answer in proxy.chats:
            check(answer.startswith(b"HTTP/1.1 200") and finish_of(answer) == "stop",
                  "a request was not answered to its end: %r %r" % (finish_of(answer), answer[:300]))
        summaries = [i for i, (r, _) in enumerate(proxy.chats) if is_summary(r)]
        check(len(summaries) >= 3, "compacted %d times" % len(summaries))
        check(shown >= 1, "the notice: " + s.screen().text())
        first = proxy.chats[0][0]
        for i, (r, _) in enumerate(proxy.chats):
            check(r["messages"][0] == first["messages"][0] and r["messages"][0]["role"] == "system"
                  and r.get("tools") == first.get("tools") and r.get("tools"), "system prompt and tools in request %d" % i)
        fixed = len(first["messages"][0]["content"]) + len(json.dumps(first["tools"], separators=(",", ":")))
        for i in summaries:
            check(i + 1 < len(proxy.chats), "a summary comes before the request that needs it, not after it")
            after, answer = proxy.chats[i + 1]
            check(after["messages"][1]["content"].startswith(HEAD), "the request after a summary holds it")
            # the first restore point (the end of the system turn) still matches
            check(cached_of(answer) >= fixed, "cached %d of a fixed part of about %d" % (cached_of(answer), fixed))
        saved = [json.loads(l) for p in glob.glob(WORK + "/state-0/sluice/agent/sessions/*.jsonl") for l in open(p)]
        check(len([e for e in saved if e["t"] == "compact"]) == len(summaries), "the session records each")
        leave(s)

        # ---- the off switch, by flag and by variable: the same session runs into the limit
        for name, args, env in (("flag", ("--auto-compact-at", "0"), {}), ("variable", (), {"SLUICE_AGENT_AUTO_COMPACT_AT": "0"})):
            proxy = stand_in()
            s = start(proxy.port, *args, env=env)
            for i in range(6):
                turn(s, "turn%d %s" % (i, "x " * 700), lambda: proxy.chats)
            check(not [1 for r, _ in proxy.chats if is_summary(r)], "%s: compacted although off" % name)
            check([1 for _, a in proxy.chats if not a.startswith(b"HTTP/1.1 200") or finish_of(a) == "length"],
                  "%s: the session does not reach the limit, so the test shows nothing" % name)
            leave(s)

        # ---- the scripted server: the threshold, seen from the server's usage
        server = Scripted()
        reqs = lambda: server.requests
        server.model_fields = {"meta": {"n_ctx": 10000}}
        s = start(server.port)
        turn(s, W("one"), reqs)
        turn(s, W("two"), reqs)
        check(not [r for r in server.requests if is_summary(r)], "compacted far below the share")
        # the usage of a tool round says that the context is nearly full: the next request of the same turn compacts first,
        # and keeps the turn in progress whole
        mode["usage"] = (7900, 100)
        got = turn(s, W("tools-mid"), reqs)
        mode["usage"] = None
        check([is_summary(r) for r in got] == [False, True, False], "round, summary, round: %r" % [is_summary(r) for r in got])
        last = got[-1]["messages"]
        check(last[1]["content"].startswith(HEAD) and last[-1]["role"] == "tool" and last[-2]["tool_calls"] and paired(last[1:])
              and any(m["content"] == W("tools-mid") for m in last), "the turn in progress is whole: %r" % [m["role"] for m in last])
        check("Conversation compacted" in words(s) and re.search(r"Conversation compacted: \S+ -> \S+ tokens", words(s)),
              "the notice: " + s.screen().text())
        leave(s)

        # ---- the share is a setting; --max-tokens is the room for the answer
        for name, args, compacts in (("default", (), False), ("share", ("--auto-compact-at", "20"), True),
                                     ("max-tokens", ("--max-tokens", "7000"), True)):
            server.model_fields = {"context_length": 10000}
            s = start(server.port, *args)
            sent = []
            for w in ("m1", "m2", "m3"):
                sent += turn(s, W(w, 3700), reqs)
            check(any(is_summary(r) for r in sent) == compacts, "%s: compacted %r" % (name, not compacts))
            leave(s)
        p = subprocess.run(LAUNCHER + [AGENT, "--once", "x", "--url", "http://127.0.0.1:9", "--auto-compact-at", "100"], capture_output=True, timeout=10)
        check(p.returncode == 2 and b"--auto-compact-at" in p.stderr, "100: %r" % p)
        p = subprocess.run(LAUNCHER + [AGENT, "--once", "x", "--url", "http://127.0.0.1:9"], capture_output=True, timeout=10,
                           env=dict(os.environ, SLUICE_AGENT_AUTO_COMPACT_AT="x"))
        check(p.returncode == 2 and b"SLUICE_AGENT_AUTO_COMPACT_AT" in p.stderr, "x: %r" % p)

        # ---- a length stop by the limit: one compaction, one retry, without the cut reply
        server.model_fields = {"context_length": 10000}
        s = start(server.port)
        turn(s, W("a"), reqs)
        turn(s, W("b"), reqs)
        mode.update(cut=1, detail="the GPU attends at most 2051 tokens")
        got = turn(s, "cut now", reqs)
        check([is_summary(r) for r in got] == [False, True, False], "turn, summary, retry: %r" % [is_summary(r) for r in got])
        check(got[2]["messages"][-1] == {"role": "user", "content": "cut now"} and "PARTIAL-ANSWER" not in json.dumps(got[2])
              and got[2]["messages"][1]["content"].startswith(HEAD), "the retry: %r" % got[2]["messages"])
        screen = words(s)
        check("context limit" in screen and "2051" in screen and "asking again" in screen, "the reason: " + screen)
        # the server cuts every time: no loop
        turn(s, W("c"), reqs)
        mode.update(cut=50, detail=None)
        got = turn(s, "cut always", reqs)
        check([is_summary(r) for r in got] == [False, True, False], "one retry only: %d requests" % len(got))
        check("context limit" in words(s), "the second stop is shown: " + words(s))
        mode["cut"] = 0
        turn(s, "goes on", reqs)
        check(server.requests[-1]["messages"][-1]["content"] == "goes on", "the session goes on")
        leave(s)
        # nothing to compact: the reason, one request
        s = start(server.port)
        mode.update(cut=1, detail=None)
        got = turn(s, "cut first", reqs)
        check(len(got) == 1 and "context limit" in words(s) and "nothing to compact" in words(s),
              "nothing to compact: %d %s" % (len(got), words(s)))
        leave(s)
        # a compaction that fails is not tried again in the turn, whether it failed before the request or after the cut
        for name, before, want in (("failed before the request", (7900, 100), [True, False]), ("failed after the cut", None, [False, True])):
            s = start(server.port, env={"SLUICE_AGENT_PERSONA": "gideon"})
            turn(s, W("a"), reqs)
            mode["plain_usage"] = before
            turn(s, W("b"), reqs)
            mode.update(plain_usage=None, summary="", cut=1, detail="the GPU attends at most 2051 tokens")
            got = turn(s, "cut now", reqs)
            mode.update(summary="SUMMARY-TEXT short.", cut=0, detail=None)
            check([is_summary(r) for r in got] == want, "%s: %r" % (name, [is_summary(r) for r in got]))
            screen = words(s)
            check("Automatic compaction failed" in screen and "asking again" not in screen, "%s: %s" % (name, screen))
            check("2051" in screen and "nothing is asked again" in screen and "/compact" in screen and "new session" in screen
                  and "--persona none" in screen and "larger context" in screen, "%s: what happens and what to do: %s" % (name, screen))
            turn(s, "after that", reqs)
            check(server.requests[-1]["messages"][-1]["content"] == "after that", "%s: the session goes on" % name)
            leave(s)
        # over the reach for good (M1+2): the compaction fails once and is not tried again, every turn is one request that says so, the server's reason shows once and what to do with it
        s = start(server.port, env={"SLUICE_AGENT_PERSONA": "gideon"})
        turn(s, W("a"), reqs)
        mode["plain_usage"] = (7900, 100)
        turn(s, W("b"), reqs)
        mode.update(plain_usage=None, full=1)
        got = turn(s, "over one", reqs)
        check([is_summary(r) for r in got] == [True, False], "summary, then the request: %r" % [is_summary(r) for r in got])
        screen = words(s)
        check("this request has 2100" in screen and "/compact" in screen and "new session" in screen and "--persona none" in screen,
              "the reason and what to do: " + screen)
        for word in ("over two", "over three"):
            got = turn(s, word, reqs)
            check([is_summary(r) for r in got] == [False], "%s: the compaction is not tried again: %r" % (word, [is_summary(r) for r in got]))
        screen = words(s)
        check(screen.count("this request has 2100") == 1 and "still too long" in screen.lower(), "the server's reason once: " + screen)
        # once a request goes through, compaction is tried again when it is needed
        mode["full"] = 0
        mode["plain_usage"] = (7900, 100)
        turn(s, "fits again", reqs)
        mode["plain_usage"] = None
        got = turn(s, "over the share", reqs)
        check([is_summary(r) for r in got] == [True, False], "compaction is back: %r" % [is_summary(r) for r in got])
        leave(s)
        # off: the reason, no retry
        s = start(server.port, "--auto-compact-at", "0")
        turn(s, W("a"), reqs)
        turn(s, W("b"), reqs)
        turn(s, W("c"), reqs)
        mode.update(cut=1)
        got = turn(s, "cut off", reqs)
        check(len(got) == 1 and "context limit" in words(s) and "/compact" in words(s), "off: " + words(s))
        leave(s)
        # a cut by --max-tokens is no matter of the limit
        s = start(server.port, "--max-tokens", "3")
        turn(s, W("a"), reqs)
        turn(s, W("b"), reqs)
        mode.update(cut=1, completion=3)
        got = turn(s, "cut max", reqs)
        check(len(got) == 1 and "cut at the token limit" in words(s) and "context limit" not in words(s),
              "max tokens: %d %s" % (len(got), words(s)))
        leave(s)
        server.sock.close()
    finally:
        for s in live:
            s.close()
        for p in servers:
            p.kill()
    print("ok")


if __name__ == "__main__":
    main()
