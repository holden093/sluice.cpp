"""The system prompt under a pseudo-terminal, against a scripted server of the test that records every request: sent first,
once, in every request; from the shipped file, a file of the model, or one named; a missing file and the note; a malformed
file refused. Usage: test_prompt.py AGENT SERVER WORK MODELS (MODELS: src/agent/models)"""
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODELS = sys.argv.pop(4)  # the same arguments as the other tests; the fourth is the folder of the shipped files
from test_ui import AGENT, LAUNCHER, WORK, Session, check  # noqa: E402
from test_tools import Scripted, make_project, read  # noqa: E402

Scripted.SCRIPT = {"read": [read("notes.txt", start_line=2, max_lines="2")], "two": [read("notes.txt"), read("hello.txt")]}


def shipped(path):
    """The prompt of a file, the way the format says: the text below [system], without the blank lines around it."""
    text = open(path).read()
    return text.split("\n[system]\n", 1)[1].split("\n[persona]\n")[0].split("\n[compact]\n")[0].strip("\n")


def systems(server, first=0):
    """The system messages of every request from `first` on, with the check that there is exactly one and it is first."""
    found = []
    for request in server.requests[first:]:
        roles = [m["role"] for m in request["messages"]]
        check(roles[0] == "system" and roles.count("system") == 1, "the roles: %r" % roles)
        found.append(request["messages"][0]["content"])
    return found


def main():
    project = make_project()
    server = Scripted()
    sessions = []
    folder = WORK + "/prompts"
    empty = WORK + "/empty"
    for d in (folder, empty):
        os.makedirs(d)

    def start(*args, env=None, model=None):
        s = Session("--url", "http://127.0.0.1:%d" % server.port, "--project", project, "--model", model or "scripted", *args,
                    rows=30, cols=100, env=dict({"SLUICE_AGENT_PERSONA": "none"}, **(env or {})))  # what is sent is the safety text alone
        sessions.append(s)
        return s

    def bad(*args, env=None, model="scripted"):
        s = start(*args, env=env, model=model)
        for _ in range(200):
            s.pump(0.05)
            if s.p.poll() is not None:
                break
        s.pump(0.2)
        check(s.p.poll() == 2, "exit status %r: %r" % (s.p.poll(), s.out[-300:]))
        check(b"Agent" not in s.out and b"[?1049h" not in s.out, "the screen was shown")
        return s.out.decode("utf-8", "replace")

    def put(name, text):
        path = folder + "/" + name
        with open(path, "wb") as f:
            f.write(text if isinstance(text, bytes) else text.encode())
        return path

    try:
        default = shipped(MODELS + "/default.prompt")
        # ---- the shipped prompt: first in every request of a turn that has three, once, and the same each time
        s = start(env={"SLUICE_AGENT_PROMPT_DIR": MODELS})
        s.sees("Agent")
        s.send("read\r")
        s.sees("done after 1 results")
        s.send("hello\r")
        s.sees("plain answer")
        found = systems(server)
        check(len(found) == 3 and set(found) == {default}, "the shipped prompt: %d, %r" % (len(found), found[:1]))
        for must in ("run_command", "edit_file", "Read-Only Allowlist", "does not forbid", "sudo", "discarded"):
            check(must in found[0], "the prompt says nothing of %r" % must)
        check("shipped" not in s.screen().text() and "built-in" not in s.screen().text(), "a note without a reason")
        s.send("\x15\x04")
        s.finish(0)

        # ---- the folder is looked in without the variable: the source tree's file, no note
        first = len(server.requests)
        s = start()
        s.sees("Agent")
        s.send("hello\r")
        s.sees("plain answer")
        check(systems(server, first) == [default] and "built-in" not in s.screen().text(), "the default lookup")
        s.send("\x15\x04")
        s.finish(0)

        # ---- a file of the model; the model name is the one the server's list gives or --model says
        put("scripted.prompt", "# for the test model\n[system]\nYou are the test prompt.\nSecond line.\n")
        put("default.prompt", "[system]\nThe folder's default.\n")
        first = len(server.requests)
        s = start(env={"SLUICE_AGENT_PROMPT_DIR": folder})
        s.sees("Agent")
        s.send("two\r")
        s.sees("done after 2 results")
        check(systems(server, first) == ["You are the test prompt.\nSecond line."] * 2, "the model's file")
        s.send("\x15\x04")
        s.finish(0)
        first = len(server.requests)
        s = start(env={"SLUICE_AGENT_PROMPT_DIR": folder}, model="another")
        s.sees("Agent")
        s.send("hello\r")
        s.sees("plain answer")
        check(systems(server, first) == ["The folder's default."], "the folder's default")
        s.send("\x15\x04")
        s.finish(0)

        # ---- the user's own folder is looked in before the program's: by XDG_CONFIG_HOME, else by HOME
        for env, where in (({"XDG_CONFIG_HOME": WORK + "/xdgb"}, WORK + "/xdgb/sluice/agent"),
                           ({"XDG_CONFIG_HOME": "", "HOME": WORK + "/homeb"}, WORK + "/homeb/.config/sluice/agent")):
            os.makedirs(where)
            with open(where + "/scripted.prompt", "w") as f:
                f.write("[system]\nFrom the user's folder.\n")
            first = len(server.requests)
            s = start(env=env)
            s.sees("Agent")
            s.send("hello\r")
            s.sees("plain answer")
            check(systems(server, first) == ["From the user's folder."], "the user's folder: %r" % (env,))
            s.send("\x15\x04")
            s.finish(0)

        # ---- the file the user names wins
        named = put("named.prompt", "[system]\nNamed one.\n")
        first = len(server.requests)
        s = start("--prompt", named, env={"SLUICE_AGENT_PROMPT_DIR": folder})
        s.sees("Agent")
        s.send("hello\r")
        s.sees("plain answer")
        check(systems(server, first) == ["Named one."], "--prompt")
        s.send("\x15\x04")
        s.finish(0)

        # ---- nothing found: the built-in copy of the shipped file, and one line that says so
        first = len(server.requests)
        s = start(env={"SLUICE_AGENT_PROMPT_DIR": empty})
        sc = s.sees("built-in")
        check(re.search(r"no prompt file for scripted.*built-in", sc.text()), sc.text())
        s.send("hello\r")
        s.sees("plain answer")
        check(systems(server, first) == [default], "the built-in prompt is the shipped one")
        check(s.screen().text().count("no prompt file") == 1, "the note is shown once")
        s.send("\x15\x04")
        s.finish(0)

        # ---- malformed: refused with the file, the line and the reason; the server is not asked
        before = len(server.requests)
        cases = [("empty.prompt", "", "no [system] section"), ("none.prompt", "# nothing\n", "no [system] section"),
                 ("two.prompt", "[system]\na\n[system]\nb\n", "line 3"), ("other.prompt", "[system]\na\n[tools]\nb\n", "[tools]"),
                 ("lead.prompt", "text first\n[system]\na\n", "line 1"), ("blank.prompt", "[system]\n\n", "empty"),
                 ("ctl.prompt", "[system]\na\x1b[2Jb\n", "control character"), ("utf.prompt", b"[system]\na\xffb\n", "UTF-8"),
                 ("big.prompt", "[system]\n" + "a" * 20000, "16384")]
        for name, text, why in cases:
            path = put(name, text)
            said = bad("--prompt", path)
            check(name in said and why in said, "%s: %r" % (name, said[-300:]))
            put("scripted.prompt", text)  # the same file as the one of the model
            said = bad(env={"SLUICE_AGENT_PROMPT_DIR": folder})
            check("scripted.prompt" in said and why in said, "%s as the model's file: %r" % (name, said[-300:]))
        # a file that is not there, or a folder, that the user named
        said = bad("--prompt", folder + "/nothing.prompt")
        check("nothing.prompt" in said and "No such file" in said, said)
        said = bad("--prompt", folder)
        check(folder in said, said)
        # the same with --once, which sends a prompt only when one is named
        p = subprocess.run(LAUNCHER + [AGENT, "--once", "x", "--prompt", folder + "/ctl.prompt"], capture_output=True, timeout=10)
        check(p.returncode == 2 and b"ctl.prompt" in p.stderr and b"control character" in p.stderr, repr(p))
        check(len(server.requests) == before, "the server was asked for a refused prompt")
        p = subprocess.run(LAUNCHER + [AGENT, "--once", "x", "--url", "http://127.0.0.1:%d" % server.port, "--model", "scripted",
                            "--prompt", named], capture_output=True, timeout=30, env=dict(os.environ, SLUICE_AGENT_PERSONA="none"))
        check(p.returncode == 0 and server.requests[-1]["messages"][0] == {"role": "system", "content": "Named one."}
              and [m["role"] for m in server.requests[-1]["messages"]] == ["system", "user"], repr(p))
        p = subprocess.run(LAUNCHER + [AGENT, "--once", "x", "--url", "http://127.0.0.1:%d" % server.port, "--model", "scripted"],
                           capture_output=True, timeout=30, env=dict(os.environ, SLUICE_AGENT_PROMPT_DIR=folder))
        check(p.returncode == 0 and [m["role"] for m in server.requests[-1]["messages"]] == ["user"],
              "--once without --prompt sends none: %r" % server.requests[-1]["messages"])
    finally:
        for s in sessions:
            s.close()
        server.sock.close()
    print("ok")


if __name__ == "__main__":
    main()
