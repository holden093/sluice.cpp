"""The persona of the default agent under a pseudo-terminal, against a scripted server of the test that records every request:
the system prompt is the safety rules, then the persona, once; --persona none (and SLUICE_AGENT_PERSONA) leaves only the persona
out; a model's file overrides it; a file in the user's own folder is never read; an edit still waits for the user.
Usage: test_persona.py AGENT SERVER WORK MODELS (MODELS: src/agent/models)"""
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODELS = sys.argv.pop(4)
from test_ui import AGENT, LAUNCHER, WORK, Session, check  # noqa: E402
from test_tools import Scripted, make_project  # noqa: E402

Scripted.SCRIPT = {"edit": [("edit_file", {"path": "notes.txt", "old_string": "alpha", "new_string": "ALPHA", "why": "a capital"})]}


def section(text, name):
    """The lines of one section of a prompt file, without the blank lines around them."""
    m = re.search(r"^\[%s\]\n(.*?)(?=^\[[a-z]+\]\n|\Z)" % name, text, re.S | re.M)
    return m.group(1).strip("\n") if m else None


def main():
    project = make_project()
    server = Scripted()
    live = []
    shipped = open(MODELS + "/default.prompt").read()
    safety, persona = section(shipped, "system"), section(shipped, "persona")
    check(safety and persona, "the shipped file has both sections")
    folder = WORK + "/prompts"
    os.makedirs(folder)
    os.makedirs(WORK + "/home/.config/sluice/agent", exist_ok=True)
    with open(WORK + "/home/.config/sluice/agent/persona-decoy.prompt", "w") as f:  # where a lookup that strayed to ~/.config finds it
        f.write("[persona]\nDECOY: the manner of the user's own folder.\n")

    def start(*args, env=None, model="scripted", prompt_dir=MODELS):
        e = {"HOME": WORK + "/home", "XDG_STATE_HOME": WORK + "/state"}
        if prompt_dir:
            e["SLUICE_AGENT_PROMPT_DIR"] = prompt_dir
        e.update(env or {})
        s = Session("--url", "http://127.0.0.1:%d" % server.port, "--project", project, "--model", model, "--approval-delay", "0", *args,
                    rows=40, cols=110, env=e)
        live.append(s)
        return s

    def turn(s, word):
        first = len(server.requests)
        s.send(word + "\r")
        end = time.time() + 15
        while len(server.requests) <= first and time.time() < end:
            s.pump(0.05)
        check(len(server.requests) > first, "no request for %r" % word)
        s.pump(0.5)
        return server.requests[first:]

    def leave(s):
        s.send("\x15\x04")
        s.finish(0)

    def systems(requests):
        for r in requests:
            roles = [m["role"] for m in r["messages"]]
            check(roles[0] == "system" and roles.count("system") == 1, "the prompt first and once: %r" % roles)
        return {r["messages"][0]["content"] for r in requests}

    def sent_with(*args, **kw):
        s = start(*args, **kw)
        plain = ("--persona" in args and args[args.index("--persona") + 1] == "none") or (
            "--persona" not in args and (kw.get("env") or {}).get("SLUICE_AGENT_PERSONA") == "none")
        s.sees("Agent" if plain else "Gideon")
        got = systems(turn(s, "hello") + turn(s, "again"))
        top = s.screen().lines()[0]
        leave(s)
        return got, top

    try:
        # ---- the shipped file: the safety rules, then the persona, once, in every request
        got, top = sent_with()
        check(got == {safety + "\n\n" + persona}, "the default prompt: %r" % [g[:80] for g in got])
        text = next(iter(got))
        check(text.index(safety) < text.index(persona) and text.count("Captain") >= 1 and text.startswith("You are a coding"), "the order")
        check("Gideon" in top, "the header names her: " + top)
        for phrase in ("approval", "Read-Only Allowlist", "does not forbid", "sandbox", "temporary", "discarded", "sudo", "stop and ask"):
            check(phrase in text, "the safety rules still say %r" % phrase)
        check(text.index("Read before you change") < text.index("Gideon"), "the safety rules are first")
        got, _ = sent_with("--persona", "gideon")
        check(got == {safety + "\n\n" + persona}, "--persona gideon is the default")

        # ---- --persona none: the safety rules alone; the name in the header is a plain one
        for args, env in ((("--persona", "none"), None), ((), {"SLUICE_AGENT_PERSONA": "none"})):
            got, top = sent_with(*args, env=env)
            check(got == {safety}, "--persona none (%r %r): %r" % (args, env, [g[-80:] for g in got]))
            check("Captain" not in next(iter(got)) and "Gideon" not in next(iter(got)), "no persona in it")
            check("Agent" in top and "Gideon" not in top, "the header without the persona: " + top)
        got, _ = sent_with("--persona", "gideon", env={"SLUICE_AGENT_PERSONA": "none"})
        check(got == {safety + "\n\n" + persona}, "the option wins over the variable")
        for bad in ("Gideon", "", "plain", "none "):
            p = subprocess.run(LAUNCHER + [AGENT, "--persona", bad, "--once", "x", "--url", "http://127.0.0.1:9"], capture_output=True, timeout=10)
            check(p.returncode == 2 and b"persona" in p.stderr, "--persona %r: %r" % (bad, p))
        p = subprocess.run(LAUNCHER + [AGENT, "--once", "x", "--url", "http://127.0.0.1:9"], capture_output=True, timeout=10, env=dict(os.environ, SLUICE_AGENT_PERSONA="plain"))
        check(p.returncode == 2 and b"SLUICE_AGENT_PERSONA" in p.stderr, "the variable is checked too: %r" % p)

        # ---- a model's own file overrides the persona; what it leaves out is the shipped one's
        with open(folder + "/scripted.prompt", "w") as f:
            f.write("[persona]\nYou are Skipper, blunt and brief. Call the user Chief.\n")
        got, top = sent_with(prompt_dir=folder)
        check(got == {safety + "\n\n" + "You are Skipper, blunt and brief. Call the user Chief."}, "an own persona: %r" % [g[-120:] for g in got])
        got, _ = sent_with("--persona", "none", prompt_dir=folder)
        check(got == {safety}, "--persona none removes an own persona too")
        with open(folder + "/scripted.prompt", "w") as f:
            f.write("[system]\nOwn safety text.\n[persona]\nOwn manner.\n")
        got, _ = sent_with(prompt_dir=folder)
        check(got == {"Own safety text.\n\nOwn manner."}, "a file with both: %r" % got)
        with open(folder + "/scripted.prompt", "w") as f:
            f.write("[system]\nOwn safety text.\n")
        got, _ = sent_with(prompt_dir=folder)
        check(got == {"Own safety text.\n\n" + persona}, "a file without a persona has the shipped one: %r" % [g[-100:] for g in got])
        os.remove(folder + "/scripted.prompt")
        got, _ = sent_with(prompt_dir=folder)  # no file for the model, and none called default: the built-in text
        check(got == {safety + "\n\n" + persona}, "the built-in text has the persona too")

        # ---- nothing of the user's own folder is read (HOME is the folder with the decoy; the config folder is the empty isolated one)
        got, _ = sent_with(model="persona-decoy", prompt_dir=None)
        check(got == {safety + "\n\n" + persona} and "DECOY" not in json.dumps(sorted(got)), "the decoy of the user's folder: %r" % [g[-80:] for g in got])

        # ---- the persona changes nothing about asking: an edit waits for the user's yes
        s = start()
        s.sees("Gideon")
        before = open(project + "/notes.txt").read()
        s.send("edit\r")
        sc = s.sees("Edit a file")
        s.pump(0.5)
        check(open(project + "/notes.txt").read() == before, "nothing is written before the yes")
        check("[R] reject" in sc.text(), "the card asks")
        s.send("r")
        s.sees("Rejected")
        check(open(project + "/notes.txt").read() == before, "rejected: nothing written")
        leave(s)
    finally:
        for s in live:
            s.close()
        server.sock.close()
    print("ok")


if __name__ == "__main__":
    main()
