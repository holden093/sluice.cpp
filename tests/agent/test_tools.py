"""The tool loop and the cards of read and search, under a pseudo-terminal, against a scripted server of the test (which
records every request) and against the stand-in server. Usage: test_tools.py AGENT SERVER WORK [CAPTURES]"""
import json
import os
import re
import shutil
import socket
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ui import AGENT, LAUNCHER, WORK, Server, Session, capture, check  # noqa: E402  (the same arguments)

OUTSIDE_TEXT = "outside-content-7391"
SECRET_TEXT = "secret-content-5528"


class Scripted:
    """The reply depends on the last user message: SCRIPT[word] is the list of calls of the first reply; after the results
    it says "done after N results". A word in ALWAYS is answered with its calls every time."""

    SCRIPT = {}
    ALWAYS = ("loop",)

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        self.requests = []
        self.model_fields = {}  # more of what the model list says about the first model (the context, say)
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            data = b""
            while b"\r\n\r\n" not in data:
                data += c.recv(65536)
            head, body = data.split(b"\r\n\r\n", 1)
            if head.startswith(b"GET "):
                page = {"data": [dict({"id": "scripted"}, **self.model_fields)]} if head.startswith(b"GET /v1/models") else {}
                page = json.dumps(page).encode()
                c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s"
                          % (len(page), page))
            else:
                length = int(re.search(rb"(?i)content-length: (\d+)", head).group(1))
                while len(body) < length:
                    body += c.recv(65536)
                request = json.loads(body.decode("utf-8"))
                self.requests.append(request)
                out = self.reply(request)
                if not out.startswith(b"HTTP/"):  # a reply that is a whole HTTP answer (an error) is sent as it is
                    out = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" + out
                c.sendall(out)
            c.close()

    def reply(self, request):
        messages = request["messages"]
        word = [m["content"] for m in messages if m["role"] == "user"][-1]
        results = 0
        while messages[-1 - results]["role"] == "tool":
            results += 1
        def event(delta, finish=None):
            choice = {"index": 0, "delta": delta}
            if finish:
                choice["finish_reason"] = finish
            return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"
        if word in self.SCRIPT and (not results or word in self.ALWAYS):
            n = len(self.requests)
            out = event({"reasoning_content": "I will look."}) + event({"content": "Looking."})
            for i, (name, arguments) in enumerate(self.SCRIPT[word]):
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments)
                half = len(arguments) // 2
                out += event({"tool_calls": [{"index": i, "id": "c%d_%d" % (n, i), "type": "function",
                                              "function": {"name": name, "arguments": arguments[:half]}}]})
                out += event({"tool_calls": [{"index": i, "function": {"arguments": arguments[half:]}}]})
            return out + event({}, "length" if word == "cut" else "tool_calls") + b"data: [DONE]\n\n"
        text = "done after %d results" % results if results else "plain answer"
        return event({"content": text}) + event({}, "stop") + b"data: [DONE]\n\n"

    def results(self, request=-1):
        """The tool messages at the end of a request, as {call id: content}, with the check that every call of every
        assistant message has exactly one."""
        messages = self.requests[request]["messages"]
        asked = [c["id"] for m in messages if m["role"] == "assistant" for c in m.get("tool_calls", [])]
        got = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
        check(asked == got, "calls %r, results %r" % (asked, got))
        tail = []
        for m in reversed(messages):
            if m["role"] == "user" and tail:
                break
            if m["role"] == "tool":
                tail.append(m)
        return [m["content"] for m in reversed(tail)]


def make_project():
    project = WORK + "/project"
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(project + "/src")
    os.makedirs(project + "/docs")
    files = {"notes.txt": "alpha\nbravo needle\ncharlie\ndelta needle\necho\n",
             "src/main.c": "int main(void) { return 0; }\n",
             "server.pem": SECRET_TEXT + " needle\n",
             ".env": SECRET_TEXT + "\n",
             ".hidden": "hidden needle\n",
             ".bash_history": SECRET_TEXT + "\n", ".zsh_history": SECRET_TEXT + "\n", "fish_history": SECRET_TEXT + "\n",
             ".python_history": SECRET_TEXT + "\n", ".lesshst": SECRET_TEXT + "\n", ".mysql_history": SECRET_TEXT + "\n",
             ".psql_history": SECRET_TEXT + "\n",
             "long.txt": "".join("line %d of many\n" % i for i in range(1, 101)),
             "evil.txt": "E\x1b[2JV\x1b]0;owned\x07I‮L\n"}
    for name, text in files.items():
        with open(project + "/" + name, "w") as f:
            f.write(text)
    with open(project + "/late.bin", "wb") as f:  # text at the start, bytes that are no UTF-8 far behind
        f.write(b"fine\n" * 3000 + b"bad \xff\xfe bytes\n")
    with open(WORK + "/outside.txt", "w") as f:
        f.write(OUTSIDE_TEXT + "\n")
    os.symlink(WORK + "/outside.txt", project + "/link.txt")
    return project


def read(path, **more):
    return ("read_file", dict(path=path, **more))


Scripted.SCRIPT = {
    "read": [read("notes.txt", start_line=2, max_lines="2")],
    "search": [("search", {"text": "needle"})],
    "refused": [read("server.pem"), read(".env"), read("server.pem", start_line=1), ("search", {"text": "needle", "path": ".env"})],
    "history": [read(h) for h in (".bash_history", ".zsh_history", "fish_history", ".python_history", ".lesshst",
                                  ".mysql_history", ".psql_history")] + [("search", {"text": "secret-content", "path": "fish_history"})],
    "outside": [read("../outside.txt"), read(WORK + "/outside.txt"), read("link.txt"),
                ("search", {"text": "outside", "path": ".."})],
    "malformed": [("read_file", "{oops"), ("read_file", "[1]"), ("read_file", {"path": ["a"]}),
                  ("read_file", {"path": "notes.txt\x00.pem"}), ("format_disk", {}), ("read_file", {}),
                  ("run_command", {}), ("e\x1b[2Jvil", {})],
    "loop": [read("src/main.c")],
    # the second is answered without a child process: only the check between the calls can cancel it
    "two": [read("notes.txt"), ("format_disk", {})],
    "long": [read("long.txt", max_lines=100)],
    "evil": [read("evil.txt")],
    "late": [read("late.bin", start_line=2999, max_lines=3)],
    "cut": [read("notes.txt")],
}


def main():
    project = make_project()
    server = Scripted()
    sessions = []

    def start(*args, port=None, rows=30, cols=90, **kw):
        s = Session("--url", "http://127.0.0.1:%d" % (port or server.port), "--project", project, *args, rows=rows,
                    cols=cols, **kw)
        sessions.append(s)
        s.sees("Gideon")
        return s

    def say(s, word, answer):
        s.send(word + "\r")
        return s.sees(answer)

    def leave(s):
        s.send("\x15\x04")
        s.finish(0)

    try:
        # ---- a read card; what the model gets back
        s = start()
        sc = say(s, "read", "done after 1 results")
        tools = server.requests[0]["tools"]
        check([t["function"]["name"] for t in tools] == ["read_file", "search", "view_image", "edit_file", "run_command"]
              and all(t["type"] == "function" and t["function"]["parameters"]["type"] == "object" for t in tools),
              "the tools sent: %r" % tools)
        check(re.search("▸ ✓ Read notes.txt \\(lines 2–3\\) · \\d+ ms", sc.text()), sc.text())
        check("bravo" not in sc.text() and "Looking." in sc.text(), "a card starts folded: " + sc.text())
        assistant = server.requests[1]["messages"][2]  # after the system prompt
        check(assistant["role"] == "assistant" and assistant["content"] == "Looking."
              and assistant["reasoning_content"] == "I will look."
              and json.loads(assistant["tool_calls"][0]["function"]["arguments"])["path"] == "notes.txt"
              and assistant["tool_calls"][0]["id"] == "c1_0", "the call sent back: %r" % assistant)
        result = server.results()
        check(result == ["2: bravo needle\n3: charlie\n\n[cut: the file goes on after line 3; ask again with start_line=4]"],
              "the result sent back: %r" % result)
        capture("11-read-card", sc)
        s.send("\r")  # Enter on an empty box opens the card
        sc = s.sees("bravo needle")
        check("▾ ✓ Read notes.txt" in sc.text(), sc.text())
        capture("12-read-open", sc)
        s.send("\r")
        s.until(lambda sc: "bravo needle" not in sc.text(), "Enter closes the card")
        s.send("\x14")  # Ctrl+T: all that folds
        sc = s.sees("bravo needle")
        check("I will look." in sc.text(), "thinking too")
        s.send("\x14")
        s.until(lambda sc: "bravo needle" not in sc.text(), "Ctrl+T folds")
        s.send("\x1b")
        time.sleep(0.15)
        s.send("t")
        s.sees("bravo needle")
        s.send("t")
        s.until(lambda sc: "bravo needle" not in sc.text(), "t folds")
        row = [i for i, line in enumerate(s.screen().lines()) if "Read notes.txt" in line][0] + 1
        click = "\x1b[<0;5;%dM\x1b[<0;5;%dm" % (row, row)
        s.send(click)
        sc = s.sees("bravo needle")
        check("I will look." not in sc.text(), "a click opens that card only")
        s.send(click)
        s.until(lambda sc: "bravo needle" not in sc.text(), "a second click")
        # the conversation goes on, with the calls and results in it
        say(s, "hello", "plain answer")
        check(len(server.results()) == 1 and server.requests[-1]["messages"][-2]["content"] == "done after 1 results",
              "history: %r" % server.requests[-1]["messages"])
        leave(s)

        # ---- a search card; secrets and hidden files are not in it
        s = start()
        sc = say(s, "search", "done after 1 results")
        check('▸ ✓ Search "needle" · 2 matches' in sc.text(), sc.text())
        result = server.results()[0]
        check("notes.txt:2: bravo needle" in result and SECRET_TEXT not in result and "hidden needle" not in result, result)
        capture("13-search-card", sc)
        leave(s)

        # ---- secret and hidden files, and what is outside the project
        for word, count, shown in (("refused", 4, "✗ Read server.pem"), ("history", 8, "✗ Read .bash_history"),
                                   ("outside", 4, "✗ Read ../outside.txt")):
            s = start()
            sc = say(s, word, "done after %d results" % count)
            check(shown in sc.text() and "✓" not in sc.text(), sc.text())
            results = server.results()
            check(len(results) == count and all(r.startswith("error: ") for r in results), "%s: %r" % (word, results))
            everything = json.dumps(server.requests[-1])
            check(SECRET_TEXT not in everything and OUTSIDE_TEXT not in everything and "hidden needle" not in everything,
                  "%s: content got out" % word)
            check(("secret" in results[0]) if word in ("refused", "history") else ("outside" in results[0]), results[0])
            if word == "history":
                check(all("secret" in r for r in results), "every history file is secret: %r" % results)
            s.send("\x14")
            sc = s.sees("error: ")
            check(SECRET_TEXT.encode() not in s.out and OUTSIDE_TEXT.encode() not in s.out, "content on the screen")
            capture("14-%s" % word, sc)
            leave(s)

        # ---- malformed calls, unknown tools, and the tools that are not there yet
        s = start(rows=40)
        sc = say(s, "malformed", "done after 8 results")
        results = server.results()
        want = ["JSON", "JSON object", "text or a number", "text or a number", "unknown tool 'format_disk'", "needs a path",
                "needs a command", "unknown tool"]
        check(len(results) == len(want) and all(r.startswith("error: ") and w in r for r, w in zip(results, want)),
              "malformed: %r" % results)
        check(not os.path.exists(project + "/made-by-the-model"), "a command ran")
        with open(project + "/notes.txt") as f:
            check(f.read().startswith("alpha"), "a file was edited")
        check(b"\x1b[2Jvil" not in s.out and "✗ format_disk" in sc.text(), sc.text())
        capture("15-malformed", sc)
        leave(s)

        # ---- the limit of tool rounds
        for args, env, rounds in (((), {"SLUICE_AGENT_TOOL_ROUNDS": "2"}, 2), (("--tool-rounds", "3"),
                                  {"SLUICE_AGENT_TOOL_ROUNDS": "2"}, 3), ((), {}, 20)):
            s = start(*args, env=env, rows=60)
            before = len(server.requests)
            sc = say(s, "loop", "limit of %d tool rounds" % rounds)
            s.pump(0.5)
            check(len(server.requests) - before == rounds + 1, "%d requests for a limit of %d"
                  % (len(server.requests) - before, rounds))
            check("not run" in sc.text(), "the card of the call that was not run: " + sc.text())
            say(s, "hello", "plain answer")
            messages = server.requests[-1]["messages"]
            last = [m for m in messages if m["role"] == "tool"][-1]["content"]
            check("limit" in last and last.startswith("error: "), "after the limit: %r" % last)
            server.results()
            if rounds == 3:
                capture("16-limit", s.screen())
            leave(s)
        for bad in ("0", "x", "100000"):
            import subprocess
            p = subprocess.run(LAUNCHER + [AGENT, "--tool-rounds", bad, "--once", "x"], capture_output=True, timeout=10)
            check(p.returncode == 2, "--tool-rounds %s: %r" % (bad, p))

        # ---- Ctrl+C while a tool runs: it is killed, the second is not run, nothing more is sent
        s = start(env={"SLUICE_TEST_TOOLS_PAUSE_US": "30000000"})
        before = len(server.requests)
        s.send("two\r")
        s.sees("Looking.")
        s.pump(0.5)
        check(len(server.requests) - before == 1 and "Read notes.txt" not in s.screen().text(), "the call is still running")
        s.send("\x03")
        s.sees("(stopped)", 5)
        with open("/proc/%d/task/%d/children" % (s.p.pid, s.p.pid)) as f:
            check(not f.read().split(), "the tool's process is left over")
        sc = s.screen()
        check(sc.text().count("cancelled") >= 2 and "Ask anything" in sc.text(), sc.text())
        s.pump(0.5)
        check(len(server.requests) - before == 1, "sent after Ctrl+C")
        say(s, "hello", "plain answer")
        results = [m["content"] for m in server.requests[-1]["messages"] if m["role"] == "tool"]
        check(len(results) == 2 and all("cancelled" in r for r in results), "after Ctrl+C: %r" % results)
        leave(s)

        # ---- calls of a reply that was cut are not run
        s = start()
        before = len(server.requests)
        say(s, "cut", "cut at the token limit")
        s.pump(0.3)
        check(len(server.requests) - before == 1 and "Read notes.txt" not in s.screen().text(), s.screen().text())
        say(s, "hello", "plain answer")
        check(not [m for m in server.requests[-1]["messages"] if m.get("tool_calls")], "a cut call was kept")
        leave(s)

        # ---- long and hostile content in an open card; bytes that are no UTF-8
        s = start(rows=60)
        say(s, "long", "done after 1 results")
        s.send("\r")
        sc = s.sees("more lines are not shown")
        check("40: line 40 of many" in sc.text() and "41: line 41 of many" not in sc.text()
              and "100: line 100 of many" in server.results()[0], sc.text())
        capture("17-long", sc)
        leave(s)
        s = start()
        say(s, "evil", "done after 1 results")
        s.send("\r")
        sc = s.sees("E�[2JV")
        check(b"\x1b[2JV" not in s.out and b"owned\x07" not in s.out and "‮".encode() not in s.out, "bytes of the file")
        leave(s)
        s = start()
        say(s, "late", "done after 1 results")
        check("�" in server.results()[0] and "fine" in server.results()[0], repr(server.results()))
        leave(s)

        # ---- ASCII and no colour
        s = start("--ascii")
        sc = say(s, "read", "done after 1 results")
        check(re.search(r"> \[ok\] Read notes.txt \(lines 2-3\) - \d+ ms", sc.text()), sc.text())
        say(s, "outside", "done after 4 results")
        check("> [x] Read ../outside.txt" in s.screen().text(), s.screen().text())
        capture("18-ascii-cards", s.screen())
        leave(s)
        check(all(b < 128 for b in s.out), "not ASCII")
        s = start(env={"NO_COLOR": "1"})
        sc = say(s, "read", "done after 1 results")
        check("▸ [OK] Read notes.txt" in sc.text(), sc.text())
        sc = say(s, "outside", "done after 4 results")
        check("▸ [ERR] Read ../outside.txt" in sc.text() and b"38;" not in s.out, sc.text())
        capture("19-no-colour-cards", sc)
        leave(s)

        # ---- the stand-in server: it accepts what is sent back, also after a call with broken arguments
        stand_in = Server()
        try:
            s = start(port=stand_in.port)
            sc = say(s, "stub:tool", "The tool said: 1: int main")
            check("Read src/main.c (lines 1–1)" in sc.text(), sc.text())
            say(s, "stub:two_tools", "The tool said: 1: int main")
            s.sees("search needs a text")
            say(s, "stub:bad_tool", "The tool said: error: ")
            check("cannot" not in s.screen().text().lower().split("the tool said")[0][-200:], s.screen().text())
            say(s, "again", "You said: again")
            capture("20-stand-in", s.screen())
            leave(s)
        finally:
            stand_in.stop()
    finally:
        for s in sessions:
            s.close()
        server.sock.close()
    print("ok")


if __name__ == "__main__":
    main()
