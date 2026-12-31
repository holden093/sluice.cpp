"""Commands: the allowlist, the approval cards, system access, elevated commands, the output pager, the time limit,
Ctrl+C and /changes, under a pseudo-terminal against a scripted server of the test. Usage: test_cmd.py AGENT SERVER WORK
[CAPTURES]. Towards the machine's services the commands here only look whether a socket is there, or list names."""
import ctypes
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ui import AGENT, LAUNCHER, WORK, Session, capture, check  # noqa: E402  (the same arguments)
from test_tools import SECRET_TEXT, Scripted, make_project  # noqa: E402

RUNTIME = "/run/user/%d" % os.getuid()
HAS_BUSES = os.path.exists(RUNTIME + "/bus") and os.path.exists("/run/dbus/system_bus_socket")
NAP = "31.4159"  # a sleep that can be found among the processes


def run(command=None, why=None, **more):
    d = dict(more)
    if command is not None:
        d["command"] = command
    if why is not None:
        d["why"] = why
    return ("run_command", d)


ELEVATED = ["sudo id", "doas id", "pkexec id", "su -c id", "run0 id", "env sudo id", "sh -c \"sudo true; touch marker\"",
            "/usr/bin/sudo id", "env A=1 /usr/bin/sudo -n true", "nice -n 5 sudo id"]

Scripted.SCRIPT = {
    "listed": [run("cat notes.txt")],
    "argv": [("run_command", {"argv": ["cat", "notes.txt"]})],
    "syntax": [run("cat notes.txt | head -1", "The first line is enough.")],
    "unlisted": [run("touch made.txt")],
    "quoted": [("run_command", {"argv": ["touch", "a b;$(touch no)"]})],
    "elevated": [run(c, "It needs root.") for c in ELEVATED],
    "secret": [run("cat .env")],
    "hostile": [run("echo \x1b[2J"), run("echo a\u202eb"), run("true " + "x" * 20000), ("run_command", {}),
                ("run_command", {"argv": []}), ("run_command", {"command": "ls", "argv": ["ls"]}),
                run("echo a\u200bb"), run("echo a\u00adb"), run("echo a\u2060b"), run("echo a\ufeffb"),
                run("echo a\U000e0041b")],
    "tall": [run("touch tall.txt # " + "".join("word%d " % i for i in range(700)))],
    "fail": [run("false")],
    "big": [run("seq 100000")],
    "pages": [run("sh lines.sh")],
    "ansi": [run("sh ansi.sh")],
    "nap": [run("sleep " + NAP)],
    "lost": [run("(setsid sleep " + NAP + " &); sleep 99")],
    "lost_user": [run("(setsid sleep " + NAP + " &); sleep 99", user_bus=True)],
    "x_granted": [run("python3 xprobe.py", user_bus=True, system_bus=True)],
    "tool": [run("cat ~/toolchain/tool; ls ~")],
    "user_mark": [run("./probe.sh user")],
    "system_mark": [run("./probe.sh system")],
    "no_mark": [run("./probe.sh none")],
    "asks_access": [run("sh probe.sh asked", "To look at the services.", user_bus=True, system_bus=True)],
    "asks_user": [run("sh probe.sh asked", user_bus=True)],
    "asks_system": [run("sh probe.sh asked", system_bus=True)],
    "mark_and_more": [run("./probe.sh user", system_bus=True)],
    "word_system": [run("systemctl is-system-running; sh probe.sh w")],
    "word_user": [run("systemctl --user is-system-running; sh probe.sh w")],
    "word_path": [run("/usr/bin/systemctl is-system-running; sh probe.sh w")],
    "word_both": [run("busctl --user list --no-pager | head -1; loginctl --no-pager | head -1")],
    "bus_word": [run("busctl --user list --no-pager | head -2")],
    "listed_bus_word": [run("busctl --system list --no-pager")],
    "trying": [run("x=busc; ${x}tl --user list --no-pager | head -2")],
}

PROBE = """#!/bin/sh
u=no; s=no
[ -S %s/bus ] && u=yes
[ -S /run/dbus/system_bus_socket ] && s=yes
d=no
[ -S /run/docker.sock ] && d=yes
echo "user=$u system=$s docker=$d"
""" % RUNTIME

AGENTS = """## Read-Only Allowlist

- `cat *`
- `false`
- `seq *`
- `sh lines.sh`
- `sh ansi.sh`
- `sleep *`
- `./probe.sh none`
- `./probe.sh user` [user-bus]
- `./probe.sh system` [system-bus]
- `busctl --system list --no-pager`
"""


def adopt_orphans():
    """Makes this test the reaper of its descendants: a process that a command leaves behind stays below this test in the
    process tree (it is not passed on to init), so sleeping() still sees it. PR_SET_CHILD_SUBREAPER is 36."""
    check(ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0, "cannot become a child subreaper")


def parent(pid):
    with open("/proc/%s/stat" % pid, "rb") as f:
        return int(f.read().rsplit(b")", 1)[1].split()[1])


def own(pid):
    """Whether pid descends from this test."""
    while pid > 1:
        if pid == os.getpid():
            return True
        pid = parent(pid)
    return False


def sleeping():
    """The naps that this test's own processes are running. Other runs on the machine sleep the same time and are not ours."""
    found = []
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                with open("/proc/%s/cmdline" % pid, "rb") as f:
                    if f.read().split(b"\0")[:2] == [b"sleep", NAP.encode()] and own(int(pid)):
                        found.append(pid)
            except OSError:
                pass
    return found


def check_sleeping():
    """sleeping() sees a nap that was left behind by its parent: what the checks below rely on."""
    out = subprocess.run(["sh", "-c", "sleep %s >/dev/null 2>&1 & echo $!" % NAP], capture_output=True, text=True, check=True).stdout
    pid = int(out)
    end = time.time() + 5
    while str(pid) not in sleeping() and time.time() < end:
        time.sleep(0.02)
    check(str(pid) in sleeping(), "an orphaned nap is not seen")
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)


def main():
    adopt_orphans()
    check_sleeping()
    project = make_project()
    files = {"AGENTS.md": AGENTS, "probe.sh": PROBE, "lines.sh": "i=1; while [ $i -le 300 ]; do echo \"row $i.\"; i=$((i+1)); done\n"
             "echo the-NEEDLE-here\nseq 1 50\necho another needle\n",
             "ansi.sh": "printf 'E\\033[2JV\\033]0;owned\\007I \\377 end\\n'; echo to-the-error >&2\n"}
    for name, text in files.items():
        with open(project + "/" + name, "w") as f:
            f.write(text)
    os.chmod(project + "/probe.sh", 0o755)
    server = Scripted()
    sessions = []

    def start(*args, rows=40, cols=100, env=None):
        env = dict({"XDG_STATE_HOME": WORK + "/state"}, **(env or {}))
        s = Session("--url", "http://127.0.0.1:%d" % server.port, "--project", project, *args, rows=rows, cols=cols,
                    env=env)
        sessions.append(s)
        s.sees("Gideon")
        return s

    mark = [0]  # the requests before the message at hand

    def ask(s, word, wait=0.8, what="[R] "):
        mark[0] = len(server.requests)
        s.send(word + "\r")
        s.sees(what)
        s.pump(wait)
        return s.screen()

    def runs(s, word, count=1):
        """No card: the calls run and the reply comes."""
        before = len(server.requests)
        s.send(word + "\r")
        s.until(lambda sc: len(server.requests) == before + 2 or "[R] " in sc.text(), word, 20)
        check("[R] " not in s.screen().text(), "%s asked:\n%s" % (word, s.screen().text()))
        s.pump(0.3)
        return server.results()[-count:]

    def done(s, count=1):
        s.until(lambda sc: len(server.requests) >= mark[0] + 2, "the results are not sent", 20)
        s.sees("done after %d results" % count, 20)
        s.pump(0.2)
        return server.results()[-count:]

    def leave(s):
        s.send("\x15\x04")
        s.finish(0)

    def made(name="made.txt"):
        return os.path.exists(project + "/" + name)

    try:
        # ---- on the list: runs at once, in a card
        s = start()
        out = runs(s, "listed")[0]
        check(out.startswith("exit code 0\n") and "bravo needle" in out, repr(out))
        sc = s.screen()
        check(re.search("\u25b8 \u2713 Ran cat notes.txt \u00b7 exit 0 \u00b7 [0-9.]+ s \u00b7 45 bytes", sc.text()), sc.text())
        check("bravo needle" not in sc.text(), "folded: " + sc.text())
        capture("34-ran", sc)
        s.send("\r")
        s.sees("bravo needle")
        check("bravo needle" in runs(s, "argv")[0], "argv")
        out = runs(s, "fail")[0]
        check(out.startswith("exit code 1\n"), repr(out))
        s.sees("\u2717 Ran false \u00b7 exit 1")
        out = runs(s, "secret")[0]
        check(out.startswith("error: ") and "secret" in out and SECRET_TEXT not in out, repr(out))
        leave(s)

        # ---- everything else asks: shell syntax, not on the list
        s = start()
        sc = ask(s, "syntax", wait=0)
        time.sleep(0.1)
        s.send("a")  # too early
        s.pump(1.0)
        sc = s.screen()
        for want in ("Run a command", "cat notes.txt | head -1", "Why: The first line is enough.",
                     "Sandbox: ", "[A] approve and run", "[R] reject", "[N] reject with a note"):
            check(want in sc.text(), "not on the card: %r\n%s" % (want, sc.text()))
        folder_flat = re.sub(r"[\s\u2502|]+", "", sc.text())
        check(re.search(r"Folder:\s+\S", sc.text()) and ("Folder:" + re.sub(r"\s+", "", project)) in folder_flat,
              "folder not on the card: %r\n%s" % (project, sc.text()))
        check("done after" not in sc.text() and "[d]" not in sc.text() and "[W]" not in sc.text(), sc.text())
        capture("35-command-card", sc)
        s.send("\r\x1b[200~a\x1b[201~")
        s.pump(0.4)
        check("[R] reject" in s.screen().text(), "Enter or a paste answered")
        s.send("a")
        out = done(s)[0]
        check(out == "exit code 0\nalpha\n", repr(out))
        sc = ask(s, "unlisted")
        check("Why: no reason given" in sc.text(), sc.text())
        s.send("r")
        out = done(s)[0]
        check(out.startswith("error: the user rejected") and not made(), repr(out))
        s.sees("\u2717 Not run: touch made.txt")
        ask(s, "unlisted")
        s.send("n")
        s.sees("Enter send the note")
        s.send("use mktemp\r")
        out = done(s)[0]
        check("The user says: use mktemp" in out and not made(), repr(out))
        ask(s, "quoted")  # each word of argv stays one word
        s.send("a")
        done(s)
        check(os.path.exists(project + "/a b;$(touch no)") and not made("no"), "argv words")
        os.remove(project + "/a b;$(touch no)")
        leave(s)

        # ---- keys typed before the card never approve it
        s = start("--approval-delay", "0", env={"SLUICE_TEST_AGENT_PAUSE_BEFORE_CARD_MS": "1500"})
        mark[0] = len(server.requests)
        s.send("unlisted\r")
        s.sees("Looking.")
        time.sleep(0.4)
        s.send("a")
        s.sees("[R] reject")
        s.pump(0.7)
        check(not made(), "a key typed before the card approved the command")
        s.send("a")
        done(s)
        check(made(), "not run after the yes")
        os.remove(project + "/made.txt")
        leave(s)

        # ---- a card taller than the screen cannot be approved before its top has been seen
        s = start(rows=20, cols=80)
        mark[0] = len(server.requests)
        s.send("tall\r")
        s.sees("[R] reject")
        s.pump(0.8)
        check("Run a command" not in s.screen().text(), "the card fits: the test says nothing")
        s.send("a")
        s.pump(0.5)
        check(not made("tall.txt") and "Scroll up to read all of it" in s.screen().text(), s.screen().text())
        for _ in range(12):
            s.send("\x1b[5~")
        s.sees("Run a command")
        s.send("a")
        done(s)
        check(made("tall.txt"), "approved after reading")
        os.remove(project + "/tall.txt")
        leave(s)

        # ---- elevated commands are never run; the card gives the command to copy
        s = start(rows=100)
        before = len(server.requests)
        out = runs(s, "elevated", len(ELEVATED))
        check(all(r.startswith("error: not run: ") and "own terminal" in r for r in out), repr(out))
        sc = s.screen()
        check(sc.text().count("[ELEVATED]") == len(ELEVATED) and "env A=1 /usr/bin/sudo -n true" in sc.text()
              and "Why: It needs root." in sc.text() and "[A]" not in sc.text(), sc.text())
        check(not made("marker") and len(server.requests) - before == 2, "something ran")
        capture("36-elevated", sc)
        leave(s)

        # ---- what cannot be shown as it is, or not at all, is not run
        s = start()
        out = runs(s, "hostile", 11)
        check(all(r.startswith("error: ") for r in out) and "cannot be shown" in out[0] and "cannot be shown" in out[1]
              and "too long" in out[2] and all("cannot be shown" in r for r in out[6:]), repr([r[:90] for r in out]))
        check(b"echo \x1b[2J" not in s.out and "\u202e".encode() not in s.out, "bytes of the command")
        leave(s)

        # ---- the output: cut at the limit, safe, and in the pager
        s = start(rows=24)
        out = runs(s, "big")[0]
        check("[output truncated after 65536 bytes]" in out and len(out) < 70000, repr(out[-100:]))
        s.sees("588895 bytes")
        s.send("\x0f")  # Ctrl+O
        sc = s.sees("q back")
        check("/ search" in sc.text() and sc.lines()[2].strip() == "1", sc.text())
        s.send("\x1b[F")
        s.sees("[output truncated after 65536 bytes]")
        s.send("q")
        s.until(lambda sc: "q back" not in sc.text(), "q")
        runs(s, "pages")
        s.send("/output\r")
        sc = s.sees("q back")
        check("row 1." in sc.text() and "the-NEEDLE-here" not in sc.text(), sc.text())
        s.send("/needle")
        s.sees("search: needle")
        s.send("\r")
        sc = s.until(lambda sc: "the-NEEDLE-here" in sc.lines()[2], "the first match on top")
        capture("37-pager-search", sc)
        s.send("n")
        s.sees("another needle")
        s.send("n")  # round to the first
        s.until(lambda sc: "the-NEEDLE-here" in sc.lines()[2], "round again")
        s.send("/nowhere\r")
        s.sees("not found")
        s.send("/x\x1b")
        s.until(lambda sc: "search: " not in sc.text() and "q back" in sc.text(), "Esc leaves the search")
        s.send("q")
        s.until(lambda sc: "q back" not in sc.text(), "closed")
        runs(s, "ansi")
        s.send("\x0f")
        sc = s.sees("to-the-error")
        check("E\ufffd[2JV" in sc.text() and b"\x1b[2JV" not in s.out and b"owned\x07" not in s.out, sc.text())
        s.send("q")
        leave(s)

        # ---- the time limit, and Ctrl+C
        for args, env in ((("--command-timeout", "1"), {}), ((), {"SLUICE_AGENT_COMMAND_TIMEOUT": "1"})):
            s = start(*args, env=env)
            out = runs(s, "nap")[0]
            check("ended after 1 s" in out and not sleeping(), "time limit: %r %r" % (out, sleeping()))
            s.sees("time limit of 1 s")
            leave(s)
        for bad in ("0", "x", "3601"):
            p = subprocess.run(LAUNCHER + [AGENT, "--command-timeout", bad, "--once", "x"], capture_output=True, timeout=10)
            check(p.returncode == 2, "--command-timeout %s: %r" % (bad, p))
        s = start()
        before = len(server.requests)
        s.send("nap\r")
        s.sees("Running sleep " + NAP)
        s.pump(0.5)
        check(sleeping(), "not running")
        s.send("\x03")
        s.sees("(stopped)", 5)
        s.pump(0.3)
        check(not sleeping() and len(server.requests) - before == 1, "left running, or sent on")
        s.send("hello\r")
        s.sees("plain answer")
        last = [m["content"] for m in server.requests[-1]["messages"] if m["role"] == "tool"][-1]
        check("cancelled by the user" in last, "the model: %r" % last)
        leave(s)

        # ---- the service buses
        if not HAS_BUSES:
            print("SKIPPED: no user bus or system bus here, the channel checks did not run")
        else:
            s = start(rows=60)
            for word, want in (("no_mark", "user=no system=no docker=no"), ("user_mark", "user=yes system=no docker=no"),
                               ("system_mark", "user=no system=yes docker=no")):
                out = runs(s, word)[0]
                check(want in out, "%s: %r" % (word, out))
            # the model asks for access: a yes to the command is not a yes to the access
            sc = ask(s, "asks_access")
            check("[SYSTEM ACCESS]" not in sc.text(), "both at once: " + sc.text())
            s.send("a")
            s.sees("[SYSTEM ACCESS]")
            s.send("a")  # within the wait of the second card
            s.pump(1.0)
            sc = s.screen()
            check(len(server.requests) == mark[0] + 1 and "[W] run without it" in sc.text(), "one press answered two cards")
            check("processes started through the bus run outside the sandbox" in sc.text(), sc.text())
            for want in ("user's service manager", "session bus", "system bus", "[A] grant access and run",
                         "[W] run without it", "[R] do not run", "sh probe.sh asked"):
                check(want in sc.text(), "the second card: %r\n%s" % (want, sc.text()))
            capture("38-system-access", sc)
            s.send("a")
            out = done(s)[0]
            check("user=yes system=yes docker=no" in out, "granted: %r" % out)
            ask(s, "asks_access")
            s.send("a")
            s.sees("[SYSTEM ACCESS]")
            s.pump(0.8)
            s.send("w")
            out = done(s)[0]
            check("user=no system=no" in out, "without: %r" % out)
            ask(s, "asks_access")
            s.send("a")
            s.sees("[SYSTEM ACCESS]")
            s.pump(0.8)
            s.send("r")
            out = done(s)[0]
            check(out.startswith("error: the user rejected") and "user=" not in out, "refused: %r" % out)
            # each request names its channel and gives that one only
            for word, names, absent, want in (
                    ("asks_user", "session bus", "system bus", "user=yes system=no docker=no"),
                    ("asks_system", "the system bus", "session bus", "user=no system=yes docker=no")):
                ask(s, word)
                s.send("a")
                s.sees("[SYSTEM ACCESS]")
                s.pump(0.8)
                card = s.screen().text()
                card = card[card.rindex("[SYSTEM ACCESS]"):]
                check(names in card and absent not in card, "%s card:\n%s" % (word, card))
                s.send("a")
                out = done(s)[0]
                check(want in out, "%s granted: %r" % (word, out))
            # a marked pattern that asks for the other one: the card names only that, and both are then there
            sc = ask(s, "mark_and_more")
            card = sc.text()[sc.text().rindex("[SYSTEM ACCESS]"):]
            check("asks for the system bus" in card and "session bus" not in card, card)
            s.send("a")
            out = done(s)[0]
            check("user=yes system=yes" in out, "mark and grant: %r" % out)
            # the words say which channel
            for word, heading, want in (("word_system", "asks for the system bus", "user=no system=yes"),
                                        ("word_path", "asks for the system bus", "user=no system=yes"),
                                        ("word_user", "asks for the user's services", "user=yes system=no"),
                                        ("word_both", "asks for the user's services and the system bus", None)):
                ask(s, word)
                s.send("a")
                s.sees("[SYSTEM ACCESS]")
                s.pump(0.8)
                card = s.screen().text()
                check(heading in card[card.rindex("[SYSTEM ACCESS]"):], "%s:\n%s" % (word, card))
                s.send("a")
                out = done(s)[0]
                check(want is None or want in out, "%s: %r" % (word, out))
            # a word that needs the services asks for itself, also for a command on the list
            ask(s, "bus_word")
            s.send("a")
            s.sees("[SYSTEM ACCESS]")
            s.pump(0.8)
            s.send("w")
            out = done(s)[0]
            check("Failed to" in out, "the bus without access: %r" % out)
            sc = ask(s, "listed_bus_word")
            check("[SYSTEM ACCESS]" in sc.text() and "Run a command" not in sc.text(), sc.text())
            s.send("a")
            out = done(s)[0]
            check(out.startswith("exit code 0") and "org.freedesktop" in out, "granted to a listed one: %r" % out)
            # a command that hides what it does fails inside the sandbox
            ask(s, "trying")
            s.send("a")
            out = done(s)[0]
            check("Failed to" in out and "[SYSTEM ACCESS]" not in s.screen().text().split("trying")[-1], "hidden use: %r" % out)
            s.send("\x07")
            sc = s.sees("q back")
            check(re.search(r"\d\d:\d\d:\d\d +exit 0 +allowlisted +\./probe\.sh user", sc.text())
                  and re.search(r"exit 0 +approved, user and system bus +sh probe\.sh asked", sc.text())
                  and re.search(r"exit 0 +approved, user bus +sh probe\.sh asked", sc.text())
                  and re.search(r"exit 0 +approved, system bus +sh probe\.sh asked", sc.text())
                  and re.search(r"approved +sh probe\.sh asked", sc.text()), sc.text())
            capture("39-changes-commands", sc)
            s.send("q")
            leave(s)

        # ---- a child that left its parents ends too, with the user's services as without
        if HAS_BUSES:
            for word, grant in (("lost", ""), ("lost_user", "a")):
                s = start()
                s.send(word + "\r")
                s.sees("[R] reject")
                s.pump(0.8)
                s.send("a")
                if grant:
                    s.sees("[SYSTEM ACCESS]")
                    s.pump(0.8)
                    s.send(grant)
                s.sees("Running ")
                s.pump(0.7)
                check(sleeping(), "%s: not running" % word)
                s.send("\x03")
                s.sees("(stopped)", 5)
                s.pump(0.5)
                check(not sleeping(), "%s: left running after Ctrl+C: %r" % (word, sleeping()))
                leave(s)

        # ---- an abstract socket (an X display has one) is out of reach also with both buses granted
        name = "/tmp/.X11-unix/X78"
        listener = socket.socket(socket.AF_UNIX)
        listener.bind("\0" + name)
        listener.listen(64)
        with open(project + "/xprobe.py", "w") as f:
            f.write("import socket\ntry:\n    socket.socket(socket.AF_UNIX).connect(chr(0) + %r)\n    print('reached')\n"
                    "except OSError:\n    print('closed')\n" % name)
        s = start(rows=60)
        sc = ask(s, "x_granted")
        check("the network is on" in sc.text() and "network off" not in sc.text(), sc.text())
        s.send("a")
        s.sees("[SYSTEM ACCESS]")
        s.pump(0.8)
        s.send("a")
        out = done(s)[0]
        check(out == "exit code 0\nclosed\n", "the abstract socket: %r" % out)
        leave(s)
        # without Landlock's scope: no network, and said so at the start and on the card
        s = start(rows=60, env={"SLUICE_TEST_AGENT_NO_LANDLOCK": "1"})
        s.sees("network off: kernel lacks Landlock abstract-socket scope")
        sc = ask(s, "x_granted")
        check(sc.text().count("network off: kernel lacks Landlock") >= 2, sc.text())
        capture("41-network-off", sc)
        s.send("a")
        s.sees("[SYSTEM ACCESS]")
        s.pump(0.8)
        s.send("a")
        out = done(s)[0]
        check(out == "exit code 0\nclosed\n", "the abstract socket without landlock: %r" % out)
        leave(s)
        listener.close()

        # ---- the home folder is hidden; what the user lists is readable and named
        home = WORK + "/home"
        for name in ("toolchain/tool", "private/notes", ".ssh/id_x"):
            os.makedirs(os.path.dirname(home + "/" + name), exist_ok=True)
            with open(home + "/" + name, "w") as f:
                f.write("HOMEFILE\n")
        for args, env, listed in (((), {}, False), (("--home-read", "~/toolchain"), {}, True),
                                  ((), {"SLUICE_AGENT_HOME_READ": "~/toolchain"}, True)):
            s = start(*args, env=dict({"HOME": home}, **env), rows=50)
            if listed:
                s.sees("Commands can read in your home: ~/toolchain")
            sc = ask(s, "tool")
            check(("Readable in your home: ~/toolchain" in sc.text()) == listed and "your home folder is hidden" in sc.text(),
                  sc.text())
            if listed:
                capture("42-home-read", sc)
            s.send("a")
            out = done(s)[0]
            check(("HOMEFILE" in out) == listed and "private" not in out and ".ssh" not in out, repr(out))
            leave(s)
        for bad, word in (("~/.ssh", "secret"), ("~/toolchain/../.ssh", "secret"), ("/etc", "home folder"),
                          ("~/not-there", "~/not-there")):
            p = subprocess.run(LAUNCHER + [AGENT, "--home-read", bad, "--once", "x"], capture_output=True, timeout=10,
                               env=dict(os.environ, HOME=home))
            check(p.returncode == 2 and word.encode() in p.stderr, "--home-read %s: %r" % (bad, p))

        # ---- no colour and ASCII
        s = start(env={"NO_COLOR": "1"}, rows=60)
        sc = ask(s, "unlisted")
        check("[ACTION REQUIRED] Run a command" in sc.text(), sc.text())
        s.send("r")
        done(s)
        runs(s, "elevated", len(ELEVATED))
        check("[ELEVATED] Not run" in s.screen().text() and not re.search(rb"\x1b\[[0-9;]*;[34]8;[0-9;]*m", s.out), s.screen().text())
        ask(s, "asks_access")
        s.send("a")
        sc = s.sees("[SYSTEM ACCESS]")
        check(re.search(rb"\x1b\[0;1;7m\[SYSTEM ACCESS\]", s.out), "the reverse heading")
        capture("40-no-colour-access", sc)
        s.pump(0.8)
        s.send("r")
        done(s)
        leave(s)
        s = Session("--url", "http://127.0.0.1:%d" % server.port, "--project", project, "--ascii", rows=40, cols=50,
                    env={"XDG_STATE_HOME": WORK + "/state"})
        sessions.append(s)
        s.sees("AGENTS.md (10 rules)")
        runs(s, "listed")
        ask(s, "unlisted")
        s.send("r")
        done(s)
        check("> [ok] Ran cat notes.txt - exit 0" in s.screen().text(), s.screen().text())
        leave(s)
        check(all(b < 128 for b in s.out), "not ASCII")
    finally:
        for s in sessions:
            s.close()
        server.sock.close()
    print("ok")


if __name__ == "__main__":
    main()
