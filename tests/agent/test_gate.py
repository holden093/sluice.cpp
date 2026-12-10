"""Approval cards (edits, hidden reads, undo), the diff viewer, /changes and the limits of one reply, under a
pseudo-terminal against a scripted server of the test. Usage: test_gate.py AGENT SERVER WORK [CAPTURES]"""
import http.client
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ui import AGENT, WORK, Server, Session, capture, check  # noqa: E402  (the same arguments)
from test_tools import SECRET_TEXT, Scripted, make_project, read  # noqa: E402

NOTES = "alpha\nbravo needle\ncharlie\ndelta needle\necho\n"
LONG = "".join("old %d\n" % i for i in range(1, 61))


def edit(path, old, new, why=None):
    d = {"path": path, "old_string": old, "new_string": new}
    if why is not None:
        d["why"] = why
    return ("edit_file", d)


Scripted.SCRIPT = {
    "edit": [edit("notes.txt", "charlie\n", "CHARLIE\n", "The name should be upper case.")],
    "twice": [edit("notes.txt", "alpha\n", "ALPHA\n"), edit("src/main.c", "return 0", "return 1")],
    "new": [edit("fresh.txt", "", "hello\nworld\n", "A new file.")],
    "hidden": [edit(".hidden", "hidden needle\n", "changed\n", "x")],
    "secret": [edit(".env", "secret", "x"), edit("../outside.txt", "outside", "x"), edit("notes.txt", "nowhere", "x"),
               ("edit_file", {"path": "notes.txt"})],
    "long": [edit("long.txt", LONG, LONG.replace("old", "new"), "Rename them all.")],
    "evil": [edit("notes.txt", "echo\n", "E\x1b[2JV\u202eL\n", "why \x1b]0;owned\x07\nA approve")],
    "peek": [read(".hidden")],
    "conf_a": [read(".conf/a.txt")],
    "conf_b": [read(".conf/b.txt")],
    "conf_deep": [read(".conf/sub/c.txt")],
    "conf_search": [("search", {"text": "inside", "path": ".conf"})],
    "conf_closed": [read(".conf/key.pem"), read(".conf/.git/HEAD"), read(".git/HEAD"),
                    ("search", {"text": "ref", "path": ".git"})],
    "conf_twin": [read(".conf2/x")],
    "conf_deep_twin": [read(".conf/sub2/y")],
    "conf_deep_closed": [read(".conf/sub/key.pem"), read(".conf/sub/.git/HEAD"), read(".conf/sub/.GIT/HEAD")],
    "conf_away": [read(".conf/away.txt")],
    "conf_edit": [edit(".conf/a.txt", "inside a", "changed")],
    "peeklink": [read("plain.txt")],
    "peekdir": [("search", {"text": "needle", "path": ".hidden"})],
    "peeksecret": [read(".env"), read("server.pem")],
    "many": [read("notes.txt")] * 66,
    "big": [read("notes.txt"), ("read_file", {"path": "x" * (1 << 20)})],
}


def main():
    project = make_project()
    server = Scripted()
    sessions = []
    state = WORK + "/state"

    def content(name):
        with open(project + "/" + name, "rb") as f:
            return f.read().decode()

    def reset():
        for name, text in (("notes.txt", NOTES), ("long.txt", LONG), (".hidden", "hidden needle\n")):
            with open(project + "/" + name, "w") as f:
                f.write(text)

    def start(*args, rows=30, cols=90, env=None):
        reset()
        env = dict({"XDG_STATE_HOME": state}, **(env or {}))
        s = Session("--url", "http://127.0.0.1:%d" % server.port, "--project", project, *args, rows=rows, cols=cols,
                    env=env)
        sessions.append(s)
        s.sees("Gideon" if cols >= 68 else "[LOCAL]")
        return s

    def ask(s, word, wait=0.8):
        """Sends a message and waits until its card is up and takes keys."""
        s.send(word + "\r")
        s.sees("[R] reject")
        s.pump(wait)
        return s.screen()

    def leave(s):
        s.send("\x15\x04")
        s.finish(0)

    def last_result():
        return server.results()[-1]

    try:
        # ---- the card; nothing is written before the yes; the wait after the card appears
        s = start(env={"COLORTERM": "truecolor"})
        before = len(server.requests)
        s.send("edit\r")
        sc = s.sees("[R] reject")
        time.sleep(0.1)
        s.send("a")  # too early
        s.pump(1.0)
        check(content("notes.txt") == NOTES and "[R] reject" in s.screen().text(), "approved within the wait")
        check(len(server.requests) - before == 1, "a result was sent before the answer")
        text = s.screen().text()
        for want in ("Edit a file", "File: notes.txt", "Why: The name should be upper case.", "-charlie", "+CHARLIE",
                     " bravo needle", "[A] approve and write", "[N] reject with a note", "[d] diff"):
            check(want in text, "not on the card: %r\n%s" % (want, text))
        check(s.screen().lines()[-2].strip() == "\u203a", "ignored keys went into the box: " + text)
        check(b"38;2;224;169;109" in s.out and b"38;2;224;122;122" in s.out and b"38;2;127;176;136" in s.out, "colours")
        capture("21-edit-card", s.screen())
        s.send("\r\x1b[200~a\x1b[201~xyz")  # Enter, a paste and other keys are no yes
        s.pump(0.5)
        check(content("notes.txt") == NOTES, "approved by Enter or a paste")
        s.send("a")
        sc = s.sees("done after 1 results")
        check(content("notes.txt") == NOTES.replace("charlie", "CHARLIE"), content("notes.txt"))
        check("\u25b8 \u2713 Wrote notes.txt (+1 / -1 lines \u00b7 /undo to revert)" in sc.text()
              and "[R] reject" not in sc.text(), sc.text())
        check(last_result().startswith("Wrote notes.txt (+1 -1"), last_result())
        capture("22-wrote", sc)
        s.send("\r")  # the card opens to the diff
        s.sees("+CHARLIE")
        leave(s)

        # ---- reject, and reject with a note
        s = start()
        ask(s, "edit")
        s.send("R")
        sc = s.sees("done after 1 results")
        check(content("notes.txt") == NOTES and "\u2717 Rejected notes.txt" in sc.text(), sc.text())
        check(last_result().startswith("error: the user rejected") and "nothing was written" in last_result(), last_result())
        ask(s, "edit")
        s.send("n")
        s.sees("Enter send the note")
        s.send("not this one")
        s.send("\x1b")
        s.until(lambda sc: "[R] reject" in sc.text() and "Enter send the note" not in sc.text(), "Esc leaves the note")
        s.send("n")
        s.sees("Enter send the note")
        s.send("use a \x1b[200~constant\ninstead\x1b[201~")
        s.sees("use a constant instead")
        capture("23-note", s.screen())
        s.send("\r")
        sc = s.sees("done after 1 results")
        check("\u2717 Rejected notes.txt \u00b7 use a constant instead" in sc.text() and content("notes.txt") == NOTES,
              sc.text())
        check("The user says: use a constant instead" in last_result(), last_result())
        check(sc.lines()[-2].strip() == "\u203a", "the note stayed in the box")
        # Ctrl+C on a card: nothing is written, nothing more is sent, also at once
        s.send("twice\r")
        s.sees("[R] reject")
        before = len(server.requests)
        s.send("\x03")
        s.sees("(stopped)")
        s.pump(0.5)
        check(content("notes.txt") == NOTES and "return 0" in content("src/main.c") and len(server.requests) == before,
              "after Ctrl+C")
        s.send("hello\r")
        s.sees("plain answer")
        results = [m["content"] for m in server.requests[-1]["messages"] if m["role"] == "tool"][-2:]
        check(all("cancelled" in r for r in results), "after Ctrl+C: %r" % results)
        leave(s)

        # ---- keys that were typed before the card appeared never answer it, even without the wait
        s = start("--approval-delay", "0", env={"SLUICE_TEST_AGENT_PAUSE_BEFORE_CARD_MS": "1500"})
        s.send("edit\r")
        s.sees("Looking.")
        time.sleep(0.4)
        s.send("a")
        s.send("A")
        s.sees("[R] reject")
        s.pump(0.7)
        check(content("notes.txt") == NOTES and "[R] reject" in s.screen().text(), "a key typed before the card approved it")
        s.send("a")
        s.sees("done after 1 results")
        check(content("notes.txt") != NOTES, "not written")
        leave(s)

        # ---- the setting of the wait
        s = start(env={"SLUICE_AGENT_APPROVAL_DELAY": "3000"})
        s.send("edit\r")
        s.sees("[R] reject")
        time.sleep(1.2)
        s.send("a")
        s.pump(0.5)
        check(content("notes.txt") == NOTES, "the longer wait")
        s.pump(1.6)
        s.send("a")
        s.sees("done after 1 results")
        leave(s)
        for bad in ("-1", "x", "10001"):
            p = subprocess.run([AGENT, "--approval-delay", bad, "--once", "x"], capture_output=True, timeout=10)
            check(p.returncode == 2, "--approval-delay %s: %r" % (bad, p))

        # ---- the full diff
        s = start(rows=24)
        ask(s, "long")
        check("more lines of the change are not shown" in s.screen().text() and "File: long.txt" in s.screen().text()
              and "[R] reject" in s.screen().text(), "a long change on a card:\n" + s.screen().text())
        capture("24-long-card", s.screen())
        s.send("d")
        sc = s.sees("q back")
        check("-old 1" in sc.text() and "+new 60" not in sc.text(), sc.text())
        s.send("a")
        s.send("r")
        s.pump(0.3)
        check(content("long.txt") == LONG and "q back" in s.screen().text(), "answered from the viewer")
        for _ in range(8):
            s.send("\x1b[6~")
        sc = s.sees("+new 60")
        capture("25-viewer", sc)
        s.send("\x1b[5~")
        s.send("\x1b[A")
        s.send("q")
        s.until(lambda sc: "[R] reject" in sc.text() and "q back" not in sc.text(), "q goes back")
        s.send("r")
        s.sees("done after 1 results")
        leave(s)

        # ---- the file changes while the card is up
        s = start()
        ask(s, "edit")
        with open(project + "/notes.txt", "a") as f:
            f.write("someone else\n")
        s.send("a")
        sc = s.sees("done after 1 results")
        check(content("notes.txt") == NOTES + "someone else\n" and "\u2717 Edit notes.txt" in sc.text()
              and "changed since it was read" in sc.text().replace("\n  ", " "), sc.text())
        check("changed since it was read" in last_result(), last_result())
        capture("26-stale", sc)
        leave(s)

        # ---- new and hidden files; what is never written gets no card
        s = start()
        sc = ask(s, "new")
        check("Create a file" in sc.text() and "File: fresh.txt (new file)" in sc.text(), sc.text())
        s.send("a")
        s.sees("done after 1 results")
        check(content("fresh.txt") == "hello\nworld\n", "new file")
        sc = ask(s, "hidden")
        check("File: .hidden (hidden file)" in sc.text(), sc.text())
        s.send("a")
        s.sees("done after 1 results")
        check(content(".hidden") == "changed\n", "hidden file")
        before = len(server.requests)
        s.send("secret\r")
        s.sees("done after 4 results")
        check(len(server.requests) - before == 2 and "[R] reject" not in s.screen().text(), "a card for what is refused")
        r = server.results()
        check("secret" in r[0] and "outside" in r[1] and "0 matches" in r[2] and "old_string" in r[3], repr(r))
        os.remove(project + "/fresh.txt")
        leave(s)

        # ---- /changes, Ctrl+G and /undo
        s = start()
        s.send("/undo\r")
        s.sees("nothing to undo")
        s.send("\x07")
        s.sees("No file has been changed")
        s.send("q")
        s.until(lambda sc: "No file has been changed" not in sc.text(), "q closes the list")
        for word in ("new", "edit"):
            before = len(server.requests)
            ask(s, word)
            s.send("a")
            # The text "done after 1 results" of the turn before is still on the screen, so it says nothing: the turn is over when
            # the server has had its two requests and the box is free again. A message sent earlier would be taken while the turn
            # is ending, and the box keeps what it holds.
            s.until(lambda sc: len(server.requests) >= before + 2 and "Ctrl+C stop" not in sc.text()
                    and "Waiting for your answer" not in sc.text() and "done after 1 results" in sc.text(), "the turn is over")
        s.send("/changes\r")
        sc = s.sees("q back")
        check(re.search(r"created +fresh.txt +\+2 -0 +\d\d:\d\d:\d\d", sc.text())
              and re.search(r"edited +notes.txt +\+1 -1 +\d\d:\d\d:\d\d", sc.text()), sc.text())
        capture("27-changes", sc)
        s.send("q")
        s.until(lambda sc: "q back" not in sc.text(), "closed")
        s.send("/undo\r")
        s.sees("[R] reject")
        s.pump(0.8)
        sc = s.screen()
        check("Undo a change" in sc.text() and "File: notes.txt" in sc.text() and "[N]" not in sc.text(), sc.text())
        capture("28-undo-card", sc)
        s.send("r")
        s.sees("Not undone")
        check(content("notes.txt") != NOTES, "undone despite the no")
        s.send("/undo\r")
        s.sees("[R] reject")
        time.sleep(0.1)
        s.send("a")
        s.pump(0.5)
        check(content("notes.txt") != NOTES, "undo approved within the wait")
        s.pump(0.3)
        s.send("a")
        s.sees("\u2713 Reverted notes.txt")
        check(content("notes.txt") == NOTES, content("notes.txt"))
        s.send("\x07")
        s.sees("(undone)")
        s.send("\x1b")
        s.until(lambda sc: "q back" not in sc.text(), "Esc closes the list")
        with open(project + "/fresh.txt", "a") as f:
            f.write("mine\n")
        s.send("/undo\r")
        s.sees("[R] reject")
        s.pump(0.8)
        s.send("a")
        sc = s.sees("has changed since")
        check(content("fresh.txt") == "hello\nworld\nmine\n" and "\u2717 Undo fresh.txt" in sc.text(), sc.text())
        before = len(server.requests)
        s.send("hello\r")
        s.until(lambda sc: len(server.requests) > before, "sent")
        told = [m["content"] for m in server.requests[-1]["messages"]
                if m["role"] == "user" and m["content"].startswith("[sluice-agent]")]
        check(len(told) == 1 and "notes.txt" in told[0] and "fresh.txt" not in told[0], "after a refused undo: %r" % told)
        s.sees("plain answer")
        os.remove(project + "/fresh.txt")
        leave(s)

        # ---- hidden files are read after a yes; secret ones never
        s = start()
        before = len(server.requests)
        sc = ask(s, "peek")
        check("Read a hidden file" in sc.text() and "File: .hidden" in sc.text() and "[A] approve" in sc.text()
              and "[d]" not in sc.text() and len(server.requests) - before == 1, sc.text())
        capture("29-hidden-read", sc)
        s.send("a")
        sc = s.sees("done after 1 results")
        check("hidden needle" in last_result() and "\u2713 Read .hidden (lines 1\u20131)" in sc.text(), sc.text())
        ask(s, "peek")
        s.send("r")
        s.sees("done after 1 results")
        check("rejected" in last_result() and "hidden needle" not in last_result(), last_result())
        os.symlink(".hidden", project + "/plain.txt")
        sc = ask(s, "peeklink")
        check("File: plain.txt, which leads to .hidden" in sc.text(), "a link to a hidden file:\n" + sc.text())
        s.send("r")
        s.sees("done after 1 results")
        os.remove(project + "/plain.txt")
        ask(s, "peekdir")
        s.send("a")
        s.sees("done after 1 results")
        check("hidden needle" in last_result(), last_result())
        s.send("peeksecret\r")
        s.sees("done after 2 results")
        check("[R] reject" not in s.screen().text() and all("secret" in r for r in server.results())
              and SECRET_TEXT not in json.dumps(server.requests[-1]), repr(server.results()))
        leave(s)

        # ---- a yes is for one file; F allows the hidden folder for the session
        for name, text in ((".conf/a.txt", "inside a\n"), (".conf/b.txt", "inside b\n"), (".conf/sub/c.txt", "inside c\n"),
                           (".conf/key.pem", SECRET_TEXT + " inside\n"), (".conf/.git/HEAD", "ref: inside\n"),
                           (".git/HEAD", "ref: main\n"), (".other/x", "elsewhere\n")):
            os.makedirs(os.path.dirname(project + "/" + name), exist_ok=True)
            with open(project + "/" + name, "w") as f:
                f.write(text)
        os.symlink("../.other/x", project + "/.conf/away.txt")

        def runs(s, word, count=1):
            """No card: the calls run and the reply comes."""
            before = len(server.requests)
            s.send(word + "\r")
            s.until(lambda sc: len(server.requests) == before + 2 or "[R] reject" in sc.text(), word)
            check("[R] reject" not in s.screen().text(), "%s asked:\n%s" % (word, s.screen().text()))
            s.pump(0.2)
            return server.results()[-count:]

        s = start(rows=40)
        sc = ask(s, "conf_a")
        check("Folder: .conf/" in sc.text() and "[F] allow this hidden folder for this session" in sc.text()
              and "[A] approve once" in sc.text(), sc.text())
        capture("32-hidden-folder-card", sc)
        s.send("a")
        s.sees("done after 1 results")
        check("inside a" in last_result(), last_result())
        for word in ("conf_a", "conf_b", "conf_search"):  # the yes was for that once
            ask(s, word)
            s.send("a" if word == "conf_search" else "r")
            s.sees("done after 1 results")
        check("a.txt:1: inside a" in last_result() and SECRET_TEXT not in last_result() and "ref:" not in last_result(),
              last_result())
        ask(s, "conf_b")  # and the search's yes did not open the folder either
        s.send("r")
        s.sees("done after 1 results")
        # .git is never read, with or without a yes
        out = runs(s, "conf_closed", 4)
        check(all(r.startswith("error: ") for r in out) and "secret" in out[0] and all(".git" in r for r in out[1:]),
              repr(out))
        # F
        ask(s, "conf_a")
        s.send("F")
        s.sees("done after 1 results")
        check("inside a" in last_result(), last_result())
        s.sees("until you quit")
        for word, want in (("conf_b", "inside b"), ("conf_deep", "inside c"), ("conf_a", "inside a"),
                           ("conf_search", "b.txt:1: inside b")):
            out = runs(s, word)[0]
            check(want in out and SECRET_TEXT not in out, "%s after F: %r" % (word, out))
        out = runs(s, "conf_closed", 4)
        check(all(r.startswith("error: ") for r in out) and "secret files are never read" in out[0]
              and SECRET_TEXT not in json.dumps(server.requests[-1]), repr(out))
        for word in ("conf_away", "conf_edit", "peek"):  # leading elsewhere, writing, and other hidden files still ask
            sc = ask(s, word)
            check(("[F]" not in sc.text()) == (word != "conf_away"), "%s:\n%s" % (word, sc.text()))
            s.send("f" if word == "peek" else "r")
            if word == "peek":  # no folder to allow: F is no answer
                s.pump(0.4)
                check("[R] reject" in s.screen().text(), "F answered a card without it")
                s.send("r")
            s.sees("done after 1 results")
        s.send("\x07")
        sc = s.sees("q back")
        check(re.search(r"allowed +\.conf/ .*\d\d:\d\d:\d\d", sc.text()), "the grant in /changes:\n" + sc.text())
        capture("33-changes-grant", sc)
        s.send("q")
        leave(s)
        for name, text in ((".conf2/x", "inside twin\n"), (".conf/sub2/y", "inside twin\n"),
                           (".conf/sub/key.pem", SECRET_TEXT + "\n"), (".conf/sub/.git/HEAD", "ref: inside\n"),
                           (".conf/sub/.GIT/HEAD", "ref: inside\n")):
            os.makedirs(os.path.dirname(project + "/" + name), exist_ok=True)
            with open(project + "/" + name, "w") as f:
                f.write(text)
        s = start(rows=40)  # a new session has no grant
        ask(s, "conf_b")
        s.send("r")
        s.sees("done after 1 results")
        # a grant of .conf does not reach .conf2, whose name only begins the same
        ask(s, "conf_a")
        s.send("f")
        s.sees("done after 1 results")
        sc = ask(s, "conf_twin")
        check("Folder: .conf2/" in sc.text(), sc.text())
        s.send("r")
        s.sees("done after 1 results")
        leave(s)
        # a grant is of the file's own folder: not of its parent, not of a sibling
        s = start(rows=40)
        sc = ask(s, "conf_deep")
        check("Folder: .conf/sub/" in sc.text(), sc.text())
        s.send("f")
        s.sees("done after 1 results")
        check("inside c" in runs(s, "conf_deep")[0], "the granted folder")
        for word in ("conf_a", "conf_search", "conf_deep_twin"):
            ask(s, word)
            s.send("r")
            s.sees("done after 1 results")
            check("rejected" in last_result(), "%s after a grant of .conf/sub: %r" % (word, last_result()))
        out = runs(s, "conf_deep_closed", 3)
        check("secret files are never read" in out[0] and all(".git are never read" in r for r in out[1:])
              and SECRET_TEXT not in json.dumps(server.requests[-1]), "inside a granted folder: %r" % out)
        s.send("\x07")
        sc = s.sees("q back")
        check(re.search(r"allowed +\.conf/sub/ ", sc.text()) and not re.search(r"allowed +\.conf/ ", sc.text()), sc.text())
        s.send("q")
        leave(s)

        # ---- the model is told of an undo, once
        def notes(request=-1):
            return [m["content"] for m in server.requests[request]["messages"]
                    if m["role"] == "user" and m["content"].startswith("[sluice-agent]")]

        s = start(rows=60)
        ask(s, "edit")
        s.send("a")
        s.sees("done after 1 results")
        ask(s, "new")
        s.send("a")
        s.sees("done after 1 results")

        def undo(key):
            s.send("/undo\r")
            s.sees("[R] reject")
            s.pump(0.8)
            s.send(key)
            s.until(lambda sc: "[R] reject" not in sc.text(), "the undo card closes")

        undo("r")
        s.send("hello\r")
        s.sees("plain answer")
        check(notes() == [], "a note after a rejected undo: %r" % notes())
        undo("a")
        undo("a")
        before = len(server.requests)
        s.send("again\r")
        s.until(lambda sc: len(server.requests) > before, "sent")
        got = notes()
        check(len(got) == 2 and "fresh.txt" in got[0] and "removed" in got[0] and "notes.txt" in got[1]
              and "earlier content" in got[1], repr(got))
        messages = server.requests[-1]["messages"]
        check(messages[-1]["content"] == "again" and messages[-2]["content"] == got[1], "the order: %r" % messages[-3:])
        s.send("more\r")
        s.until(lambda sc: len(server.requests) > before + 1, "sent")
        check(notes() == got, "the notes are not there exactly once: %r" % notes())
        leave(s)
        # the stand-in server takes two user messages in a row
        stand_in = Server()
        try:
            c = http.client.HTTPConnection("127.0.0.1", stand_in.port, timeout=10)
            c.request("POST", "/v1/chat/completions", json.dumps({"model": "sluice", "messages": [
                {"role": "user", "content": "[sluice-agent] a note"}, {"role": "user", "content": "hello"}]}),
                {"Content-Type": "application/json"})
            r = c.getresponse()
            body = r.read()
            check(r.status == 200 and b"You said: hello" in body, "two user messages: %d %r" % (r.status, body[:300]))
        finally:
            stand_in.stop()

        # ---- more than 64 calls, or over 1 MiB of arguments: none runs, and the model is told
        s = start(rows=100)
        s.send("many\r")
        s.sees("done after 64 results", 20)
        r = server.results()
        check(all(x.startswith("error: not run: the reply asked for more than 64 tool calls (66)") for x in r)
              and "read_file, read_file" in r[0], r[0])
        s.sees("more than 64 tool calls")
        s.send("big\r")
        s.sees("done after 2 results", 20)
        r = server.results()
        check(all(x.startswith("error: not run: ") and "call 2 (read_file)" in x and "1 MiB" in x for x in r), repr(r)[:300])
        check(len(json.dumps(server.requests[-1])) < 200000, "the megabyte was sent back")
        leave(s)

        # ---- no colour, ASCII, a narrow window; text of the model cannot draw
        s = start(env={"NO_COLOR": "1"})
        sc = ask(s, "edit")
        check("[ACTION REQUIRED] Edit a file" in sc.text() and "[- 1] [+ 1]" in sc.text() and b"38;" not in s.out
              and re.search(rb"\x1b\[0;1;7m *\[ACTION REQUIRED\]|\x1b\[0;1;7m\[ACTION REQUIRED\]", s.out), sc.text())
        capture("30-no-colour-card", sc)
        s.send("r")
        s.sees("done after 1 results")
        leave(s)
        s = start("--ascii", cols=50, rows=40)
        sc = ask(s, "edit")
        lines = [line.strip(" |") for line in sc.lines()]
        check("[A] approve and write" in lines and "[R] reject" in lines and "[d] diff" in lines,
              "stacked buttons:\n" + sc.text())
        capture("31-narrow-ascii-card", sc)
        s.send("r")
        s.sees("done after 1 results")
        leave(s)
        check(all(b < 128 for b in s.out), "not ASCII")
        s = start()
        sc = ask(s, "evil")
        check("E\ufffd[2JV" in sc.text() and b"\x1b[2JV" not in s.out and b"owned\x07" not in s.out
              and "\u202e".encode() not in s.out, sc.text())
        frame = [line for line in sc.lines() if "why" in line]
        check(frame and all(line.startswith("\u2502") for line in frame), "the reason stays in the frame: %r" % frame)
        s.send("r")
        s.sees("done after 1 results")
        leave(s)
    finally:
        for s in sessions:
            s.close()
        server.sock.close()
    print("ok")


main()
