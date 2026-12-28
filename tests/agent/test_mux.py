"""The chat screen inside tmux or GNU screen, in detached sessions, against the stand-in server.
Usage: test_mux.py AGENT SERVER WORK tmux|screen [CAPTURES]. Exit 77 (skipped) if that program is not there."""
import fcntl
import atexit
import os
import tempfile
import pty
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import termios
import threading
import time

AGENT, SERVER, WORK = (os.path.abspath(a) for a in sys.argv[1:4])
# Unix sockets of tmux and screen go in a short folder of their own: their path is at most 107 bytes, and WORK is often longer
SOCKDIR = tempfile.mkdtemp(prefix="sa-", dir=os.environ.get("XDG_RUNTIME_DIR") or "/tmp")
atexit.register(shutil.rmtree, SOCKDIR, True)
WHICH = sys.argv[4]
CAPTURES = sys.argv[5] if len(sys.argv) > 5 else None
DARK_256, DARK_TRUE = b"48;5;233", b"48;2;20;22;25"


def check(ok, what):
    if not ok:
        raise AssertionError(what)


def backgrounds(shown):
    """For each row of a coloured capture, the set of background settings of its cells (the codes carry over rows)."""
    rows, bg = [], b""
    for line in shown.split(b"\n"):
        seen = set()
        for part in re.split(rb"(\x1b\[[0-9;]*m)", line):
            m = re.fullmatch(rb"\x1b\[([0-9;]*)m", part)
            if not m:
                if part:
                    seen.add(bg)
                continue
            codes = m.group(1).split(b";")
            i = 0
            while i < len(codes):
                if codes[i] in (b"38", b"48"):
                    n = 5 if codes[i + 1] == b"2" else 3
                    if codes[i] == b"48":
                        bg = b";".join(codes[i:i + n])
                    i += n
                    continue
                if codes[i] in (b"", b"0", b"49"):
                    bg = b""
                i += 1
        rows.append(seen)
    return rows


def capture(name, text):
    if CAPTURES:
        with open(os.path.join(CAPTURES, name + ".txt"), "w") as f:
            f.write(text)


def until(read, condition, what, seconds=10):
    end = time.monotonic() + seconds
    while True:
        got = read()
        if condition(got):
            return got
        check(time.monotonic() < end, "%s:\n%s" % (what, got))
        time.sleep(0.05)


# what runs in the pane: a shell that shows whether the screen and the terminal modes come back
SCRIPT = """#!/bin/sh
echo SHELL-BEFORE
stty -g > "$1.before"
shift_to=$1
shift
"$@"
echo "SHELL-AFTER $?"
stty -g > "$shift_to.after"
exec sleep 60
"""


def command(name, port, colorterm=None, extra=()):
    env = ["env", "-u", "NO_COLOR", "-u", "COLORTERM", "-u", "COLORFGBG", "-u", "LC_ALL", "-u", "LC_CTYPE",
           "-u", "SLUICE_AGENT_THEME", "LANG=C.UTF-8", "XDG_STATE_HOME=" + WORK + "/state"]
    if colorterm:
        env.append("COLORTERM=" + colorterm)
    return ["sh", WORK + "/run.sh", WORK + "/" + name, *env, AGENT, *extra, "--url", "http://127.0.0.1:%d" % port,
            "--project", WORK + "/project"]


def modes_back(name):
    until(lambda: os.path.exists(WORK + "/" + name + ".after") and os.path.getsize(WORK + "/" + name + ".after"),
          bool, "no end of the shell script")
    with open(WORK + "/" + name + ".before") as a, open(WORK + "/" + name + ".after") as b:
        check(a.read() == b.read(), "terminal modes not restored in " + name)


class Tmux:
    def __init__(self):
        self.sock = SOCKDIR + "/tm"
        with open(WORK + "/tmux.conf", "w") as f:
            f.write("set -g default-terminal tmux-256color\n")

    def run(self, *args):
        p = subprocess.run(["tmux", "-u", "-S", self.sock, "-f", WORK + "/tmux.conf", *args], capture_output=True,
                           timeout=20, env=dict(os.environ, LANG="C.UTF-8"))
        check(p.returncode == 0, "tmux %r: %r" % (args, p.stderr))
        return p.stdout

    def start(self, name, cmd):
        self.run("new-session", "-d", "-s", name, "-x", "90", "-y", "24", *cmd)
        self.name = name

    def text(self):
        return self.run("capture-pane", "-p", "-t", self.name).decode()

    def coloured(self):
        return self.run("capture-pane", "-p", "-e", "-N", "-t", self.name)

    def flag(self, name):
        return self.run("display-message", "-p", "-t", self.name, "#{%s}" % name).strip()

    def keys(self, *keys):
        self.run("send-keys", "-t", self.name, *keys)

    def type(self, text):
        self.run("send-keys", "-t", self.name, "-l", text)

    def sees(self, word, seconds=10):
        return until(self.text, lambda t: word in t, "no %r in the pane" % word, seconds)

    def stop(self):
        subprocess.run(["tmux", "-S", self.sock, "kill-server"], capture_output=True, timeout=20)


def tmux(port):
    t = Tmux()
    try:
        t.start("a", command("tmux-a", port))
        t.sees("Gideon")
        check(t.flag("alternate_on") == b"1", "default UI uses fixed-viewport alternate screen")
        # TERM=tmux-256color without COLORTERM: transparent background (no opaque DARK_256 canvas on empty rows)
        shown = t.coloured()
        check(DARK_256 not in shown and b"48;2;" not in shown, "unexpected opaque background: %r" % shown[:300])
        check(backgrounds(shown)[8] in (set(), {b""}), "an empty row should be transparent: %r" % backgrounds(shown)[8])
        t.type("hello from tmux")
        t.keys("Enter")
        t.sees("You said: hello from tmux")
        t.type("stub:reasoning")
        t.keys("Enter")
        t.sees("Here is the answer.")
        check("\u25b8 Thought" in t.text() and "The user wants" not in t.text(), t.text())
        t.keys("C-t")
        t.sees("The user wants an answer.")
        t.keys("C-t")
        until(t.text, lambda s: "The user wants" not in s, "Ctrl+T folds")
        t.keys("Escape")
        time.sleep(0.4)
        t.keys("t")
        t.sees("The user wants an answer.")
        t.keys("t")
        until(t.text, lambda s: "The user wants" not in s, "Esc t folds")
        t.keys("M-t")
        t.sees("The user wants an answer.")
        t.keys("M-t")
        until(t.text, lambda s: "The user wants" not in s, "Alt+t folds")
        t.keys("Escape", "t")  # no pause between them
        t.sees("The user wants an answer.")
        t.keys("Escape", "t")
        until(t.text, lambda s: "The user wants" not in s, "a quick Esc t folds")
        t.type("first")  # any other key goes back to typing; Alt+Enter is a new line
        t.keys("M-Enter")
        t.type("second")
        t.sees("  second")
        check("first" in t.text(), "typed")
        capture("9-tmux", t.text())
        t.keys("C-u")
        t.run("resize-window", "-t", "a", "-x", "60", "-y", "18")
        sc = until(t.text, lambda s: "Gideon" in s.split("\n")[0] and "project" in s.split("\n")[0], "narrow")
        check(all(len(line) <= 60 for line in sc.split("\n")), sc)
        capture("9-tmux-narrow", sc)
        t.run("resize-window", "-t", "a", "-x", "90", "-y", "24")
        until(t.text, lambda s: "Gideon" in s.split("\n")[0], "wide again")
        t.keys("C-u")
        t.keys("C-d")
        sc = t.sees("SHELL-AFTER 0")
        check("hello from tmux" not in sc and "Gideon" not in sc, "default UI restores clean terminal on exit:\n" + sc)
        check(t.flag("alternate_on") == b"0" and t.flag("mouse_any_flag") == b"0" and t.flag("cursor_flag") == b"1",
              "modes of the pane were left on")
        modes_back("tmux-a")
        t.start("b", command("tmux-b", port, "truecolor", ("--main-screen",)))
        t.sees("Gideon")
        check(t.flag("alternate_on") == b"0", "--main-screen must not enter alternate screen")
        shown = t.coloured()
        check(b"48;2;25;39;58" in shown and DARK_TRUE not in shown and DARK_256 not in shown, "truecolour transparent surface with COLORTERM: %r" % shown[:300])
        t.type("hello main")
        t.keys("Enter")
        t.sees("You said: hello main")
        t.keys("C-d")
        sc = t.sees("SHELL-AFTER 0")
        check("hello main" in sc and "Ask anything" not in sc, "--main-screen keeps conversation and clears dock:\n" + sc)
    finally:
        t.stop()
    print("tmux ok")


class Screen:
    def __init__(self):
        os.makedirs(SOCKDIR + "/scr", mode=0o700, exist_ok=True)
        os.chmod(SOCKDIR + "/scr", 0o700)
        with open(WORK + "/screenrc", "w") as f:
            f.write("term screen-256color\naltscreen on\ndefutf8 on\nlogfile %s/screen.log\nlogfile flush 0\n" % WORK)
        self.env = dict(os.environ, SCREENDIR=SOCKDIR + "/scr", LANG="C.UTF-8")

    def run(self, *args):
        p = subprocess.run(["screen", "-S", "agent", *args], capture_output=True, timeout=20, env=self.env, cwd=WORK)
        return p.returncode

    def start(self, cmd):
        if os.path.exists(WORK + "/screen.log"):
            os.unlink(WORK + "/screen.log")
        p = subprocess.run(["screen", "-U", "-c", WORK + "/screenrc", "-L", "-dmS", "agent", *cmd], capture_output=True,
                           timeout=20, env=self.env, cwd=WORK)
        check(p.returncode == 0, "screen: %r %r" % (p.stdout, p.stderr))

    def text(self):
        path = WORK + "/hard"
        if os.path.exists(path):
            os.unlink(path)
        self.run("-p", "0", "-X", "hardcopy", path)
        for _ in range(100):
            if os.path.exists(path) and os.path.getsize(path):
                with open(path, "rb") as f:
                    return f.read().decode("utf-8", "replace")
            time.sleep(0.02)
        return ""

    def keys(self, data):
        check(self.run("-p", "0", "-X", "stuff", data) == 0, "stuff")

    def raw(self):
        """What the program wrote."""
        with open(WORK + "/screen.log", "rb") as f:
            return f.read()

    def sees(self, word, seconds=10):
        return until(self.text, lambda t: word in t, "no %r on the screen window" % word, seconds)

    def stop(self):
        self.run("-X", "quit")


class Client:
    """A screen client attached on a pseudo-terminal: what a user would see, and the only way to resize the window
    (a detached screen does not resize it)."""

    def __init__(self, screen):
        self.master, self.slave = pty.openpty()
        self.size(24, 80)
        self.out = b""
        self.p = subprocess.Popen(["screen", "-U", "-S", "agent", "-d", "-r"], stdin=self.slave, stdout=self.slave,
                                  stderr=self.slave, env=dict(screen.env, TERM="xterm"), cwd=WORK, start_new_session=True,
                                  preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0))
        threading.Thread(target=self.drain, daemon=True).start()

    def drain(self):
        while True:
            try:
                data = os.read(self.master, 65536)
            except OSError:
                return
            if not data:
                return
            self.out += data

    def size(self, rows, cols):
        fcntl.ioctl(self.slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def resize(self, rows, cols):
        self.size(rows, cols)
        os.kill(self.p.pid, signal.SIGWINCH)

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
        self.p.wait(10)
        os.close(self.slave)


def screen(port):
    s = Screen()
    client = None
    try:
        s.start(command("screen-a", port))
        s.sees("Gideon")
        client = Client(s)
        until(lambda: client.out, lambda o: "Gideon".encode() in o, "the attached screen shows nothing")
        # a hardcopy keeps only the low byte of a character, so the characters are looked for in what the client gets
        until(lambda: client.out, lambda o: "\u2500\u2500".encode() in o, "no UTF-8 in screen's display")
        s.keys("hello from screen\r")
        s.sees("You said: hello from screen")
        s.keys("stub:reasoning\r")
        s.sees("Here is the answer.")
        check("The user wants" not in s.text(), "folded")
        s.keys("\x14")
        s.sees("The user wants an answer.")
        s.keys("\x14")
        until(s.text, lambda t: "The user wants" not in t, "Ctrl+T folds")
        s.keys("\x1b")
        time.sleep(0.6)
        s.keys("t")
        s.sees("The user wants an answer.")
        s.keys("t")
        until(s.text, lambda t: "The user wants" not in t, "Esc t folds")
        s.keys("\x1bt")  # Alt+t, or Esc and t with no pause
        s.sees("The user wants an answer.")
        s.keys("\x1bt")
        until(s.text, lambda t: "The user wants" not in t, "Alt+t folds")
        capture("10-screen", s.text())
        s.keys("x")  # back to typing
        s.keys("\x15")
        client.resize(18, 60)
        sc = until(s.text, lambda t: "Gideon" in t.split("\n")[0] and "project" in t.split("\n")[0], "narrow")
        check(all(len(line) <= 60 for line in sc.split("\n")), sc)
        s.keys("\x04")
        sc = s.sees("SHELL-AFTER 0")
        # screen 4.09 did not bring the earlier lines back after the window had been resized: only that nothing of the
        # program stays is checked here, and the whole restore below, without a resize
        check("hello from screen" not in sc and "Gideon" not in sc, "the program's screen stays:\n" + sc)
        modes_back("screen-a")
        client.close()
        client = None
        # TERM=screen-256color without COLORTERM: the 256 colours (transparent prose, tinted input)
        out = s.raw()
        check(b"48;5;236" in out and DARK_256 not in out and b"48;2;" not in out, "colours without COLORTERM")
        s.stop()
        time.sleep(0.3)
        s.start(command("screen-b", port, "truecolor"))
        s.sees("Gideon")
        until(s.raw, lambda o: b"48;2;25;39;58" in o, "truecolour with COLORTERM")
        s.keys("\x04")
        sc = s.sees("SHELL-AFTER 0")
        check("SHELL-BEFORE" in sc and "Gideon" not in sc, "the window is not as before:\n" + sc)
        modes_back("screen-b")
    finally:
        if client:
            client.close()
        s.stop()
    print("screen ok")


def main():
    case = {"tmux": tmux, "screen": screen}[WHICH]
    if not shutil.which(WHICH):
        print("SKIPPED: %s is not installed" % WHICH)
        sys.exit(77)
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK + "/project")
    with open(WORK + "/run.sh", "w") as f:
        f.write(SCRIPT)
    server = subprocess.Popen([SERVER, "--port", "0"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        check(select.select([server.stdout], [], [], 10)[0], "no start line")
        case(int(server.stdout.readline().split()[1]))
    finally:
        server.terminate()
        server.wait(10)


main()
