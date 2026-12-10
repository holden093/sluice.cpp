"""Sessions and the input history under a pseudo-terminal, against a scripted server of the test that records every request.
Usage: test_session.py AGENT SERVER WORK"""
import glob
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ui import AGENT, WORK, Session, check  # noqa: E402
from test_tools import Scripted, make_project, read  # noqa: E402

PAUSE = "30000000"  # microseconds: a tool call that stays where the test kills the program
Scripted.SCRIPT = {
    "edit": [("edit_file", {"path": "notes.txt", "old_string": "alpha", "new_string": "ALPHA", "why": "a capital"})],
    "slow": [read("notes.txt")],
}


_reply = Scripted.reply


def _reply_or_silence(self, request):
    word = [m["content"] for m in request["messages"] if m["role"] == "user"][-1]
    if word == "silent":  # a reply that ends with nothing in it
        return b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    return _reply(self, request)


Scripted.reply = _reply_or_silence


class Hang:
    """Takes a chat request and never answers it."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        self.posts = 0
        self.held = []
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
            if data.startswith(b"GET "):
                page = json.dumps({"data": [{"id": "scripted"}]}).encode()
                c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(page), page))
                c.close()
            else:
                self.posts += 1
                self.held.append(c)


def mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def events(path):
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def main():
    project = make_project()
    state = WORK + "/state"
    sessions = state + "/sluice/agent/sessions"
    server = Scripted()
    hang = Hang()
    live = []

    def start(*args, port=None, env=None, state_dir=None, project_dir=None):
        e = {"XDG_STATE_HOME": state_dir or state, "HOME": WORK + "/home"}
        e.update(env or {})
        s = Session("--url", "http://127.0.0.1:%d" % (port or server.port), "--project", project_dir or project, "--model",
                    "scripted", "--approval-delay", "0", *args, rows=40, cols=110, env=e)
        live.append(s)
        return s

    def leave(s):
        s.send("\x15\x04")
        s.finish(0)

    def files():
        return sorted(glob.glob(sessions + "/*.jsonl"))

    def refused(*args, **kw):
        s = start(*args, **kw)
        for _ in range(200):
            s.pump(0.05)
            if s.p.poll() is not None:
                break
        s.pump(0.2)
        check(s.p.poll() == 2, "exit status %r: %r" % (s.p.poll(), s.out[-300:]))
        return s.out.decode("utf-8", "replace")

    def asked(s, first):
        """Waits until the server has the request that a message makes, and the answer to it is on the screen."""
        end = time.time() + 15
        while len(server.requests) <= first and time.time() < end:
            s.pump(0.05)
        check(len(server.requests) > first, "no request")
        s.pump(0.6)

    def roles(request):
        return [m["role"] for m in request["messages"]]

    try:
        os.makedirs(WORK + "/home", exist_ok=True)
        # ---- a conversation is saved as it goes
        s = start()
        s.sees("Gideon")
        s.send("hello\r")
        s.sees("plain answer")
        found = files()
        check(len(found) == 1, "one session file: %r" % found)
        check(mode(sessions) == 0o700 and mode(os.path.dirname(sessions)) == 0o700 and mode(found[0]) == 0o600,
              "modes %o %o %o" % (mode(sessions), mode(os.path.dirname(sessions)), mode(found[0])))
        ev = events(found[0])
        check([e["t"] for e in ev] == ["start", "msg", "msg"], "events: %r" % ev)
        check(ev[0]["project"] == project and ev[0]["model"] == "scripted" and "default.prompt" in ev[0]["prompt"], ev[0])
        check((ev[1]["role"], ev[1]["content"]) == ("user", "hello") and (ev[2]["role"], ev[2]["content"]) == ("assistant", "plain answer"), ev)
        leave(s)
        sid = os.path.basename(found[0])[:-len(".jsonl")]
        check(not glob.glob(project + "/**/*.jsonl", recursive=True), "a session file inside the project")

        # ---- resume the latest: the screen, the server's view, the note
        first = len(server.requests)
        s = start("--resume")
        sc = s.sees("Resumed session")
        check("hello" in sc.text() and "plain answer" in sc.text(), "the conversation is back: " + sc.text())
        check("can't be undone with /undo" in sc.text(), sc.text())
        s.send("again\r")
        asked(s, first)
        r = server.requests[first]
        check(roles(r) == ["system", "user", "assistant", "user"] and r["messages"][1]["content"] == "hello"
              and r["messages"][3]["content"] == "again", "the restored conversation: %r" % roles(r))
        check(roles(r).count("system") == 1 and r["messages"][0]["role"] == "system", "the prompt first, once")
        leave(s)
        check(files() == found and len([e for e in events(found[0]) if e["t"] == "start"]) == 1, "one file, one start")
        check(len([e for e in events(found[0]) if e["t"] == "msg"]) == 4, events(found[0]))

        # ---- the same by id; what cannot be resumed
        first = len(server.requests)
        s = start("--resume", sid)
        s.sees("Resumed session")
        s.send("third\r")
        asked(s, first)
        check(roles(server.requests[first]) == ["system", "user", "assistant", "user", "assistant", "user"], roles(server.requests[first]))
        leave(s)
        said = refused("--resume", "no-such-session")
        check("no-such-session" in said, said)
        other = WORK + "/other-project"
        os.makedirs(other)
        s = start(project_dir=other)
        s.sees("Gideon")
        s.send("elsewhere\r")
        s.sees("plain answer")
        leave(s)
        other_id = [os.path.basename(f)[:-6] for f in files() if os.path.basename(f)[:-6] != sid][0]
        said = refused("--resume", other_id)
        check("another project" in said, said)
        said = refused("--resume", "../x")
        check("../x" in said or "no session" in said, said)

        # ---- /sessions
        s = start("--resume")
        s.sees("Resumed session")
        s.send("/sessions\r")
        sc = s.sees(sid)
        check("hello" in sc.text() and "3 turns" in sc.text() and other_id not in sc.text(), sc.text())
        s.send("q")
        s.send("\x15\x04")
        s.finish(0)

        # ---- a crash in the middle of a turn: the program is killed while the server has not answered
        before = set(files())
        s = start(port=hang.port)
        s.sees("Gideon")
        s.send("stall\r")
        end = time.time() + 10
        while not hang.posts and time.time() < end:
            s.pump(0.05)
        check(hang.posts == 1, "the request did not arrive")
        os.kill(s.p.pid, 9)
        s.pump(0.3)
        crashed = [f for f in files() if f not in before]
        check(len(crashed) == 1 and [e["t"] for e in events(crashed[0])] == ["start", "msg"], "the crashed session: %r" % crashed)
        crashed_id = os.path.basename(crashed[0])[:-6]
        first = len(server.requests)
        s = start("--resume", crashed_id)
        sc = s.sees("Resumed session")
        check("stall" in sc.text(), sc.text())
        s.send("again\r")
        asked(s, first)
        r = server.requests[first]
        check(roles(r) == ["system", "user", "user"] and [m["content"] for m in r["messages"][1:]] == ["stall", "again"], roles(r))
        leave(s)

        # ... and in the middle of a tool call: the call has no result; the model is told, and the server gets a whole conversation
        before = set(files())
        s = start(env={"SLUICE_TEST_TOOLS_PAUSE_US": PAUSE})
        s.sees("Gideon")
        s.send("slow\r")
        s.sees("Looking.")
        s.pump(0.5)
        os.kill(s.p.pid, 9)
        s.pump(0.3)
        crashed = [f for f in files() if f not in before]
        check(len(crashed) == 1, crashed)
        first = len(server.requests)
        s = start("--resume", os.path.basename(crashed[0])[:-6])
        s.sees("Resumed session")
        s.send("after\r")
        asked(s, first)
        r = server.requests[first]
        check(roles(r) == ["system", "user", "assistant", "tool", "user"], roles(r))
        ids = [c["id"] for c in r["messages"][2]["tool_calls"]]
        check(r["messages"][3]["tool_call_id"] == ids[0] and r["messages"][3]["content"].startswith("error: ")
              and "interrupted" in r["messages"][3]["content"], r["messages"][3])
        leave(s)
        resumed = events(crashed[0])
        check([e["t"] for e in resumed].count("msg") == 5, "the answer to the dangling call is in the file: %r" % [e["t"] for e in resumed])

        # ---- a turn that got no answer is taken back, in the file too
        before = set(files())
        s = start()
        s.sees("Gideon")
        first = len(server.requests)
        s.send("silent\r")
        asked(s, first)
        first = len(server.requests)
        s.send("kept\r")
        asked(s, first)
        check(roles(server.requests[first]) == ["system", "user"] and server.requests[first]["messages"][1]["content"] == "kept",
              "the turn without an answer stays out: %r" % roles(server.requests[first]))
        leave(s)
        silent = [f for f in files() if f not in before][0]
        check("pop" in [e["t"] for e in events(silent)], [e["t"] for e in events(silent)])
        first = len(server.requests)
        s = start("--resume", os.path.basename(silent)[:-6])
        s.sees("Resumed session")
        s.send("next\r")
        asked(s, first)
        r = server.requests[first]
        check([m["content"] for m in r["messages"] if m["role"] == "user"] == ["kept", "next"], r["messages"])
        leave(s)

        # ---- an approved edit: the change log is back after a resume, the undo store is not
        before = set(files())
        s = start()
        s.sees("Gideon")
        s.send("edit\r")
        s.sees("Edit a file")
        s.send("a")
        s.sees("done after 1 results")
        leave(s)
        check(open(project + "/notes.txt").read().startswith("ALPHA"), "the edit was not written")
        edited = [f for f in files() if f not in before][0]
        kinds = [e["t"] for e in events(edited)]
        check("approval" in kinds and "change" in kinds, kinds)
        s = start("--resume", os.path.basename(edited)[:-6])
        s.sees("Resumed session")
        s.send("/changes\r")
        sc = s.sees("notes.txt")
        check("edited" in sc.text() and "earlier session" in sc.text(), sc.text())
        s.send("q")
        s.send("/undo\r")
        sc = s.sees("nothing to undo in this session")
        leave(s)
        check(open(project + "/notes.txt").read().startswith("ALPHA"), "an undo of an earlier session must not happen")

        # ---- input history: walked, whole, searched, deduplicated, kept
        state2 = WORK + "/state2"
        s = start(state_dir=state2)
        s.sees("Gideon")
        for text in ("one\r", "\x1b[200~two\nlines\x1b[201~\r", "three\r"):
            first = len(server.requests)
            s.send(text)
            asked(s, first)
        leave(s)
        hist = glob.glob(state2 + "/sluice/agent/history/*")
        check(len(hist) == 1 and mode(hist[0]) == 0o600 and mode(os.path.dirname(hist[0])) == 0o700, "history file: %r" % hist)
        check([json.loads(l) for l in open(hist[0])] == ["one", "two\nlines", "three"], open(hist[0]).read())
        s = start(state_dir=state2)
        s.sees("Gideon")
        s.send("\x1b[A")
        sc = s.screen()
        box = sc.text().split("\n")
        check(any(l.startswith("› three") for l in box), "Up: three\n" + sc.text())
        s.send("\x1b[A")
        sc = s.screen().text()
        check(re.search(r"› two\n\s*lines", sc), "Up: the two lines whole\n" + sc)
        s.send("\x1b[A")
        check(any(l.startswith("› one") for l in s.screen().text().split("\n")), "Up: one")
        s.send("\x1b[B")
        check(re.search(r"› two\n\s*lines", s.screen().text()), "Down: back to two lines")
        s.send("\x15")
        # Ctrl+R: a search; Esc gives the box back
        s.send("\x12")
        s.send("tw")
        sc = s.screen().text()
        check(re.search(r"› two\n\s*lines", sc) and "history" in sc.lower(), "Ctrl+R tw\n" + sc)
        s.send("\x1b")
        s.pump(0.3)
        check(not re.search(r"› two", s.screen().text()), "Esc leaves the box as it was")
        s.send("\x12")
        s.send("o")
        check(re.search(r"› two\n\s*lines", s.screen().text()), "the newest with an o")
        s.send("\x12")
        check(any(l.startswith("› one") for l in s.screen().text().split("\n")), "Ctrl+R again: older")
        s.send("\r")  # takes it
        check(any(l.startswith("› one") for l in s.screen().text().split("\n")) and s.p.poll() is None, "Enter takes the match")
        s.send("\r")  # sends it
        s.sees("plain answer")
        s.pump(0.5)
        leave(s)
        check([json.loads(l) for l in open(hist[0])] == ["two\nlines", "three", "one"], "deduplicated, the newest last: %r" % open(hist[0]).read())

        # ---- a state folder inside the project is refused, and the chat goes on
        s = start(env={"XDG_STATE_HOME": project + "/.st"}, state_dir=project + "/.st")
        sc = s.sees("not saved")
        check("inside the project" in sc.text(), sc.text())
        s.send("hi\r")
        s.sees("plain answer")
        leave(s)
        check(not os.path.exists(project + "/.st/sluice"), "something was saved in the project")

        # ---- HOME is the place when XDG_STATE_HOME is not set
        homeless = WORK + "/home2"
        os.makedirs(homeless)
        s = start(env={"XDG_STATE_HOME": "", "HOME": homeless})
        s.sees("Gideon")
        s.send("hi\r")
        s.sees("plain answer")
        leave(s)
        check(len(glob.glob(homeless + "/.local/state/sluice/agent/sessions/*.jsonl")) == 1, "the fallback place")

        # ---- a state folder that is a link into the project is inside the project
        os.makedirs(project + "/linked-state", exist_ok=True)
        os.symlink(project + "/linked-state", WORK + "/state-link")
        s = start(env={"XDG_STATE_HOME": WORK + "/state-link"}, state_dir=WORK + "/state-link")
        sc = s.sees("not saved")
        check("inside the project" in sc.text(), sc.text())
        s.send("hi\r")
        s.sees("plain answer")
        leave(s)
        check(os.listdir(project + "/linked-state") == [], "something was saved in the project through a link")

        # ---- a resume makes a loosened file and its folders private again
        os.chmod(found[0], 0o644)
        os.chmod(sessions, 0o755)
        s = start("--resume", sid)
        s.sees("Resumed session")
        check(mode(found[0]) == 0o600 and mode(sessions) == 0o700, "modes after a resume: %o %o" % (mode(found[0]), mode(sessions)))
        leave(s)

        # ---- a cut last line is skipped, and the screen says so
        with open(found[0], "a") as f:
            f.write('{"t":"msg","role":"user","content":"cut off in the mi')
        first = len(server.requests)
        s = start("--resume", sid)
        sc = s.sees("Resumed session")
        check("could not be read" in sc.text() and "skipped" in sc.text(), "a note about the cut line: " + sc.text())
        check(sc.text().count("could not be read") == 1, "the note is shown once: " + sc.text())
        check(sid + ".jsonl" in sc.text(), "the note names the file: " + sc.text())
        s.send("whole\r")
        asked(s, first)
        check("cut off" not in json.dumps(server.requests[first]), "the cut text reached the server")
        leave(s)
        check(open(found[0]).read().count("cut off in the mi") == 1 and all(
            l.endswith("}") for l in open(found[0]).read().splitlines()[-2:]), "the next event was glued to the cut line")
    finally:
        for s in live:
            s.close()
        server.sock.close()
        hang.sock.close()
    print("ok")


if __name__ == "__main__":
    main()
