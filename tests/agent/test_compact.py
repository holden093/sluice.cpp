"""/compact under a pseudo-terminal, against a scripted server of the test that records every request and answers the request for
a summary as the test says. Usage: test_compact.py AGENT SERVER WORK MODELS (MODELS: src/agent/models)"""
import glob
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODELS = sys.argv.pop(4)
from test_ui import AGENT, LAUNCHER, WORK, Session, check  # noqa: E402
from test_tools import Scripted, make_project, read  # noqa: E402

MARK = "COMPACT-MARK"
INSTRUCTION = MARK + ": write the summary now."
SUMMARY = "SUMMARY-TEXT: the user asked for three things and one file was changed."
mode = {"v": "ok"}

Scripted.SCRIPT = {
    "read": [read("notes.txt", start_line=2, max_lines="2")],
    "two": [read("notes.txt"), read("hello.txt")],
    "edit": [("edit_file", {"path": "notes.txt", "old_string": "alpha", "new_string": "ALPHA", "why": "a capital"})],
}
_reply = Scripted.reply


def sse(text, finish="stop"):
    delta = {"content": text} if text is not None else {}
    return (b"data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}).encode() + b"\n\n" + b"data: "
            + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}).encode() + b"\n\ndata: [DONE]\n\n")


def reply(self, request):
    last = request["messages"][-1]
    if last["role"] == "user" and last["content"] in INSTRUCTIONS:  # the request for a summary
        m = mode["v"]
        if m == "ok":
            return sse(SUMMARY)
        if m == "empty":
            return sse("  \n ")
        if m == "big":
            return sse("x" * 20000)
        if m == "length":
            return sse(SUMMARY, "length")
        if m == "error":
            return b""
    return _reply(self, request)


Scripted.reply = reply


def W(name):
    """A message of some size: a summary of a few small ones would not be shorter than they are, and is refused."""
    return name + " " + "w" * 300


def paired(messages):
    """Every result follows the message that asked for it, every call has its result, nothing else comes between."""
    ok = True
    pending = []
    for m in messages:
        if m["role"] == "tool":
            ok &= m["tool_call_id"] in pending
            if m["tool_call_id"] in pending:
                pending.remove(m["tool_call_id"])
        else:
            ok &= not pending
            pending = [c["id"] for c in m.get("tool_calls", [])]
    return ok and not pending


def shipped_compact():
    text = open(MODELS + "/default.prompt").read()
    if "\n[compact]\n" not in text:
        return ""
    return text.split("\n[compact]\n", 1)[1].split("\n[", 1)[0].strip("\n")


INSTRUCTIONS = {INSTRUCTION, shipped_compact()} - {""}


def main():
    project = make_project()
    server = Scripted()
    live = []
    folder = WORK + "/prompts"
    os.makedirs(folder)
    with open(folder + "/scripted.prompt", "w") as f:
        f.write("[system]\nYou are the compaction test.\n[compact]\n%s\n" % INSTRUCTION)
    with open(folder + "/nocompact.prompt", "w") as f:
        f.write("[system]\nA prompt without an instruction for /compact.\n")
    state = WORK + "/state"

    def start(*args, env=None, model="scripted", prompt_dir=folder):
        e = {"XDG_STATE_HOME": state, "HOME": WORK + "/home", "SLUICE_AGENT_PERSONA": "none"}
        if prompt_dir:
            e["SLUICE_AGENT_PROMPT_DIR"] = prompt_dir
        e.update(env or {})
        s = Session("--url", "http://127.0.0.1:%d" % server.port, "--project", project, "--model", model, "--approval-delay", "0",
                    *args, rows=40, cols=110, env=e)
        live.append(s)
        return s

    def leave(s):
        s.send("\x15\x04")
        s.finish(0)

    def turn(s, word, requests=1):
        first = len(server.requests)
        s.send(word + "\r")
        end = time.time() + 20
        while len(server.requests) < first + requests and time.time() < end:
            s.pump(0.05)
        check(len(server.requests) >= first + requests, "the requests of %r did not come" % word)
        s.pump(0.6)

    def contents(request):
        return [(m["role"], m["content"]) for m in request["messages"]]

    def compacted_card(s, turns):
        return s.until(lambda sc: re.search(r"Compacted %d turns into a summary \([0-9.]+K? -> [0-9.]+K? tokens\)" % turns, sc.text()),
                       "the card of the compaction")

    os.makedirs(WORK + "/home", exist_ok=True)
    # the decoy: a valid prompt file with another instruction, in the folder where a lookup that wanders to the home folder's
    # ~/.config would find it (HOME is this one; the isolated XDG_CONFIG_HOME is empty)
    os.makedirs(WORK + "/home/.config/sluice/agent", exist_ok=True)
    with open(WORK + "/home/.config/sluice/agent/compact-decoy.prompt", "w") as f:
        f.write("[system]\nDECOY system.\n[compact]\nDECOY: the instruction of the user's own folder.\n")
    try:
        # ---- a conversation of five turns, with an approved edit and calls in it
        s = start()
        s.sees("Agent")
        s.send("edit\r")
        s.sees("Edit a file")
        s.send("a")
        end = time.time() + 20
        while len(server.requests) < 2 and time.time() < end:
            s.pump(0.05)
        s.pump(0.8)
        turn(s, "first")
        turn(s, "two", 2)
        turn(s, "last")
        before = len(server.requests)
        s.send("/compact\r")
        sc = compacted_card(s, 2)
        s.pump(0.3)
        check(len(server.requests) == before + 1, "one request for the summary")
        r = server.requests[before]
        check(r.get("tools") and r["tools"] == server.requests[0]["tools"], "the tools of every request are in the request for a summary")
        check([m["role"] for m in r["messages"]][0] == "system" and [m["role"] for m in r["messages"]].count("system") == 1
              and r["messages"][0]["content"] == "You are the compaction test.", "the system prompt first and once in the request")
        check(r["messages"][-1] == {"role": "user", "content": INSTRUCTION}, "the instruction from the prompt file: %r" % r["messages"][-1])
        check([c for c in contents(r)[1:-1] if c[0] == "user"] == [("user", "edit"), ("user", "first")]
              and "two" not in [c[1] for c in contents(r)], "the older part, and only it, is sent: %r" % contents(r))
        check(paired(r["messages"][1:-1]), "the pairs of the older part")
        check(SUMMARY not in sc.text(), "the summary is folded")
        with open(WORK + "/capture-compacted-card.txt", "w") as f:  # for the record of the step
            f.write(sc.text() + "\n")
        s.send("\r")  # Enter on an empty box opens the lowest card
        sc = s.sees("SUMMARY-TEXT")
        with open(WORK + "/capture-compacted-card-open.txt", "w") as f:
            f.write(sc.text() + "\n")
        s.send("\r")
        # the next turn: system, the summary, the last two turns, the new message
        turn(s, "after")
        r = server.requests[-1]
        before_resume = contents(r)
        roles = [m["role"] for m in r["messages"]]
        check(roles[0] == "system" and roles.count("system") == 1, "the system prompt first and once after the compaction: %r" % roles)
        check(r["messages"][1]["role"] == "user" and r["messages"][1]["content"].startswith("[sluice-agent]")
              and SUMMARY in r["messages"][1]["content"] and sum(SUMMARY in m["content"] for m in r["messages"]) == 1,
              "the summary as one marked message: %r" % r["messages"][1])
        users = [m["content"] for m in r["messages"] if m["role"] == "user"]
        check(users[1:] == ["two", "last", "after"], "the last two turns are kept: %r" % users)
        check(paired(r["messages"][1:]) and sum(len(m.get("tool_calls", [])) for m in r["messages"]) == 2,
              "the pair of calls of the kept turn is whole: %r" % roles)
        check(not [c for c in contents(r) if c[1] in ("edit", "first")], "nothing of the summarised turns is left")
        # /changes and /undo are the agent's own state: they are as they were
        s.send("/changes\r")
        sc = s.sees("q back")
        check("edited" in sc.text() and "notes.txt" in sc.text(), "/changes after /compact: " + sc.text())
        s.send("q")
        s.until(lambda sc: "q back" not in sc.text(), "closed")
        s.send("/undo\r")
        s.sees("Undo a change")
        s.send("a")
        s.until(lambda sc: "Reverted" in sc.text(), "the undo goes through")
        check(open(project + "/notes.txt").read().startswith("alpha"), "the undo gave the file back")
        sessions = glob.glob(state + "/sluice/agent/sessions/*.jsonl")
        events = [json.loads(l) for l in open(sessions[0])]
        compact = [e for e in events if e["t"] == "compact"]
        check(len(compact) == 1 and compact[0]["summary"] == SUMMARY and compact[0]["turns"] == 2, "the session file records it: %r" % compact)
        leave(s)

        # ---- a resume restores the compacted conversation, the changes too
        s = start("--resume")
        sc = s.sees("Resumed session")
        s.pump(0.5)
        check(re.search(r"Compacted 2 turns", s.screen().text()), "the card is back: " + s.screen().text())
        s.send("/changes\r")
        sc = s.sees("q back")
        check("earlier session" in sc.text() and "notes.txt" in sc.text(), "/changes after a resume: " + sc.text())
        s.send("q")
        turn(s, "again")
        r = server.requests[-1]
        users = [m["content"] for m in r["messages"] if m["role"] == "user"]
        check(contents(r)[:len(before_resume)] == before_resume, "the resumed conversation is, message for message, the one before: %r\n%r" % (contents(r), before_resume))
        check(r["messages"][1]["content"].startswith("[sluice-agent]") and SUMMARY in r["messages"][1]["content"]
              and users[1:] == ["two", "last", "after", "again"] and [m["role"] for m in r["messages"]].count("system") == 1
              and paired(r["messages"][1:]) and r["messages"][0]["role"] == "system",
              "the resumed conversation is the compacted one: %r" % contents(r))
        leave(s)

        # ---- nothing to compact when the turns are few
        s = start(env={"XDG_STATE_HOME": WORK + "/state-few"})
        s.sees("Agent")
        turn(s, "one")
        turn(s, "two-turns")
        before = len(server.requests)
        s.send("/compact\r")
        sc = s.sees("Nothing to compact")
        s.pump(0.3)
        check(len(server.requests) == before, "no request when there is nothing to compact")
        # --compact-keep: the number of turns kept as they are
        leave(s)
        s = start("--compact-keep", "1", env={"XDG_STATE_HOME": WORK + "/state-keep"})
        s.sees("Agent")
        for w in ("a1", "a2", "a3"):
            turn(s, W(w))
        s.send("/compact\r")
        compacted_card(s, 2)
        turn(s, W("a4"))
        r = server.requests[-1]
        check([m["content"] for m in r["messages"] if m["role"] == "user"][1:] == [W("a3"), W("a4")], "--compact-keep 1: " + str(contents(r)))
        leave(s)

        # ---- a summary that fails leaves the conversation as it was, and says why
        s = start(env={"XDG_STATE_HOME": WORK + "/state-fail"})
        s.sees("Agent")
        for w in ("f1", "f2", "f3"):
            turn(s, W(w))
        for m, why in (("empty", "empty"), ("big", "16384"), ("length", "token limit"), ("error", "")):
            mode["v"] = m
            before = len(server.requests)
            s.send("/compact\r")
            end = time.time() + 15
            while "failed" not in s.screen().text() and time.time() < end:
                s.pump(0.1)
            s.pump(0.3)
            sc = s.screen().text()
            check("failed" in sc and "unchanged" in sc and why in sc and "Compacted" not in sc, "mode %s: %s" % (m, sc))
            turn(s, W("after-" + m))
            users = [x["content"] for x in server.requests[-1]["messages"] if x["role"] == "user"]
            check(users[:3] == [W("f1"), W("f2"), W("f3")], "a failed /compact changes nothing (%s): %r" % (m, users))
        mode["v"] = "ok"
        s.send("/compact\r")
        compacted_card(s, 5)  # f1 f2 f3 and the after-turns, but the last two
        leave(s)

        # ---- the offer: a note at the share of the context, nothing compacted by itself
        s = start("--auto-compact-at", "0", "--compact-keep", "1", "--context-tokens", "6000", "--compact-at", "50", env={"XDG_STATE_HOME": WORK + "/state-offer"})
        s.sees("Agent")
        offer_from = len(server.requests)
        turn(s, "small")
        turn(s, "small too")
        check("/compact" not in s.screen().text(), "no offer below the share: " + s.screen().text())
        long_text = "word " * 2400
        turn(s, long_text)
        sc = s.screen().text()
        check(sc.count("makes it shorter") == 1 and "/compact" in sc, "the offer: " + sc)
        turn(s, "more")
        turn(s, "and more")
        sc = s.screen().text()
        check(sc.count("makes it shorter") == 1 and "Compacted" not in sc, "the offer once, nothing compacted: " + sc)
        users = [m["content"] for m in server.requests[-1]["messages"] if m["role"] == "user"]
        check(users == ["small", "small too", long_text, "more", "and more"], "the conversation is whole: %r" % [u[:20] for u in users])
        check(not [r for r in server.requests[offer_from:] if r["messages"][-1]["content"] == INSTRUCTION], "a summary was asked for by itself")
        leave(s)
        s = start("--auto-compact-at", "0", "--compact-keep", "1", "--context-tokens", "8000", env={"XDG_STATE_HOME": WORK + "/state-default-at"})
        s.sees("Agent")
        turn(s, long_text)
        check("makes it shorter" not in s.screen().text(), "the default share is not reached by one long message: " + s.screen().text())
        turn(s, long_text)
        check(s.screen().text().count("makes it shorter") == 1, "the default share (75%) is reached by two: " + s.screen().text())
        leave(s)
        s = start("--auto-compact-at", "0", "--compact-keep", "1", "--context-tokens", "6000", "--compact-at", "0", env={"XDG_STATE_HOME": WORK + "/state-never"})
        s.sees("Agent")
        turn(s, long_text)
        turn(s, long_text)
        check("makes it shorter" not in s.screen().text(), "--compact-at 0 never offers")
        leave(s)

        # ---- a summary that is shorter than the conversation, but not shorter than the part that it replaces, is refused
        s = start("--auto-compact-at", "0", "--compact-keep", "1", env={"XDG_STATE_HOME": WORK + "/state-edge"})
        s.sees("Agent")
        turn(s, "x")
        turn(s, "k" * 3000)
        mode["v"] = "ok"
        s.send("/compact\r")
        end = time.time() + 15
        while "failed" not in s.screen().text() and time.time() < end:
            s.pump(0.1)
        sc = s.screen().text()
        check("would not make the conversation shorter" in sc and "Compacted" not in sc, "the edge: " + sc)
        leave(s)

        # ---- the context from the server's model list: believed in a sane range, else ignored with a note, and --context-tokens
        long_text = "word " * 2400
        rows = [("absent", {}, False, False), ("zero", {"context_length": 0}, False, True), ("negative", {"context_length": -5}, False, True),
                ("huge", {"context_length": 9000000000000000000}, False, True), ("max int", {"max_model_len": 9223372036854775807}, False, True),
                ("above int64", {"context_length": 18446744073709551615}, False, True),
                ("small", {"context_length": 255}, False, True), ("not a number", {"context_length": "big"}, False, False),
                ("a float", {"context_length": 6000.5}, False, False), ("normal", {"context_length": 6000}, True, False),
                ("other name", {"max_model_len": 6000}, True, False), ("in meta", {"meta": {"n_ctx": 6000}}, True, False)]
        for name, fields, offer, said in rows:
            server.model_fields = fields
            s = start("--auto-compact-at", "0", "--compact-keep", "1", "--compact-at", "50", env={"XDG_STATE_HOME": WORK + "/state-list-" + name.replace(" ", "")})
            s.sees("Agent")
            s.pump(0.5)
            at_start = s.screen().text()  # the note about the list is at the top, before the long message scrolls it away
            turn(s, "small")
            turn(s, long_text)
            sc = s.screen().text()
            check(("makes it shorter" in sc) == offer, "%s: the offer: %s" % (name, sc[-600:]))
            check(("cannot be used" in at_start) == said, "%s: the note: %s" % (name, at_start[:900]))
            leave(s)
        server.model_fields = {"context_length": 9000000000000000000}
        s = start("--auto-compact-at", "0", "--compact-keep", "1", "--compact-at", "50", "--context-tokens", "6000", env={"XDG_STATE_HOME": WORK + "/state-list-over"})
        s.sees("Agent")
        s.pump(0.5)
        at_start = s.screen().text()
        turn(s, "small")
        turn(s, long_text)
        sc = s.screen().text()
        check("makes it shorter" in sc and "cannot be used" not in at_start, "--context-tokens wins over a list that cannot be used: " + sc[-600:])
        leave(s)
        # --context-tokens wins over a list that can be used, whichever way they differ
        for fields, flag, offer in (({"context_length": 6000}, "16000000", False), ({"context_length": 16000000}, "6000", True)):
            server.model_fields = fields
            s = start("--auto-compact-at", "0", "--compact-keep", "1", "--compact-at", "50", "--context-tokens", flag, env={"XDG_STATE_HOME": WORK + "/state-wins-" + flag})
            s.sees("Agent")
            turn(s, "small")
            turn(s, long_text)
            check(("makes it shorter" in s.screen().text()) == offer, "--context-tokens %s over a list %r: %s" % (flag, fields, s.screen().text()[-400:]))
            leave(s)
        server.model_fields = {}
        for bad in ("0", "255", "16000001", "-1", "x"):
            p = subprocess.run(LAUNCHER + [AGENT, "--once", "x", "--url", "http://127.0.0.1:9", "--context-tokens", bad], capture_output=True, timeout=10)
            check(p.returncode == 2, "--context-tokens %s: %r" % (bad, p))
        for good in ("256", "16000000"):
            p = subprocess.run(LAUNCHER + [AGENT, "--once", "x", "--url", "http://127.0.0.1:9", "--context-tokens", good], capture_output=True, timeout=10)
            check(p.returncode == 3, "--context-tokens %s: %r" % (good, p))

        # ---- the instruction is the one of the prompt file: of the model's file, else of the shipped one, never of the user's folder
        for model, dir_, want in (("compact-decoy", None, shipped_compact()), ("nocompact", folder, shipped_compact()),
                                  ("scripted", folder, INSTRUCTION)):
            s = start("--compact-keep", "1", model=model, prompt_dir=dir_, env={"XDG_STATE_HOME": WORK + "/state-" + model})
            s.sees("Agent")
            for w in ("i1", "i2"):
                turn(s, w)
            before = len(server.requests)
            mode["v"] = "ok"
            s.send("/compact\r")
            end = time.time() + 15
            while len(server.requests) <= before and time.time() < end:
                s.pump(0.05)
            r = server.requests[before]
            check(r["messages"][-1]["role"] == "user" and r["messages"][-1]["content"] == want and "DECOY" not in json.dumps(r),
                  "%s: the instruction: %r" % (model, r["messages"][-1]["content"][:80]))
            # two tiny turns: a summary is not shorter than what it sums up, and is refused
            end = time.time() + 15
            while "failed" not in s.screen().text() and time.time() < end:
                s.pump(0.1)
            check("would not make the conversation shorter" in s.screen().text(), "%s: a summary that does not shrink: %s" % (model, s.screen().text()))
            leave(s)
    finally:
        for s in live:
            s.close()
        server.sock.close()
    print("ok")


if __name__ == "__main__":
    main()
