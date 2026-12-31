"""The chat screen under a pseudo-terminal, against the stand-in server. Usage: test_ui.py AGENT SERVER WORK [CAPTURES]"""
import base64
import codecs
import fcntl
import json
import os
import pty
import re
import select
import shlex
import signal
import socket
import struct
import subprocess
import sys
import termios
import threading
import time

AGENT, SERVER, WORK = (os.path.abspath(a) for a in sys.argv[1:4])
LAUNCHER = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
CAPTURES = sys.argv[4] if len(sys.argv) > 4 else None
ROWS, COLS = 20, 72


def check(ok, what):
    if not ok:
        raise AssertionError(what)


class Screen:
    """VT100 terminal emulator covering both main-screen differential rendering and alternate-screen modals."""

    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols
        self.main_g = [[" "] * cols for _ in range(rows)]
        self.alt_g = [[" "] * cols for _ in range(rows)]
        self.in_alt = False
        self.g = self.main_g
        self.x = self.y = 0
        self.main_xy = (0, 0)
        self.alt_xy = (0, 0)
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.state, self.par = 0, ""

    def _scroll_up(self):
        self.g.pop(0)
        self.g.append([" "] * self.cols)

    def feed(self, data):
        for ch in self.dec.decode(data):
            if self.state == 1:
                if ch == "[":
                    self.state = 2
                    self.par = ""
                elif ch == "]":
                    self.state = 3  # OSC (e.g. OSC 52 clipboard)
                else:
                    self.state = 0
            elif self.state == 2:
                if "@" <= ch <= "~":
                    self.state = 0
                    self.control(ch, self.par)
                else:
                    self.par += ch
            elif self.state == 3:
                if ch == "\x07":
                    self.state = 0
            elif ch == "\x1b":
                self.state = 1
            elif ch == "\r":
                self.x = 0
            elif ch == "\n":
                if self.y + 1 < self.rows:
                    self.y += 1
                else:
                    self._scroll_up()
            elif ch >= " ":
                if self.x < self.cols and self.y < self.rows:
                    self.g[self.y][self.x] = ch
                    wide = ord(ch) >= 0x2e80 and ch != "\ufffd"
                    if wide and self.x + 1 < self.cols:
                        self.g[self.y][self.x + 1] = ""
                    self.x += 2 if wide else 1

    def control(self, ch, par):
        if par.startswith("?"):
            mode = par[1:]
            if mode == "1049" and ch == "h" and not self.in_alt:
                self.main_xy = (self.x, self.y)
                self.in_alt = True
                self.g = self.alt_g
                self.x = self.y = 0
            elif mode == "1049" and ch == "l" and self.in_alt:
                self.alt_xy = (self.x, self.y)
                self.in_alt = False
                self.g = self.main_g
                self.x, self.y = self.main_xy
            return
        nums = [int(v) if v else 0 for v in par.split(";")]
        n = nums[0] if nums and nums[0] else 1
        if ch == "H":
            self.y = min(max(nums[0], 1) - 1, self.rows - 1)
            self.x = min((max(nums[1], 1) if len(nums) > 1 else 1) - 1, self.cols - 1)
        elif ch == "A":
            self.y = max(0, self.y - n)
        elif ch == "B":
            self.y = min(self.rows - 1, self.y + n)
        elif ch == "C":
            self.x = min(self.cols - 1, self.x + n)
        elif ch == "D":
            self.x = max(0, self.x - n)
        elif ch == "G":
            self.x = min(self.cols - 1, max(0, n - 1))
        elif ch == "K" and self.y < self.rows:
            p = nums[0] if nums else 0
            if p == 2:
                self.g[self.y] = [" "] * self.cols
            elif p == 0:
                for i in range(self.x, self.cols):
                    self.g[self.y][i] = " "
            elif p == 1:
                for i in range(0, min(self.x + 1, self.cols)):
                    self.g[self.y][i] = " "
        elif ch == "J":
            p = nums[0] if nums else 0
            if p in (2, 3):
                self.g[:] = [[" "] * self.cols for _ in range(self.rows)]
            elif p == 0:
                for i in range(self.x, self.cols):
                    self.g[self.y][i] = " "
                for r in range(self.y + 1, self.rows):
                    self.g[r] = [" "] * self.cols

    def lines(self):
        return ["".join(r).rstrip() for r in self.g]

    def text(self):
        return "\n".join(self.lines())

class Session:
    def __init__(self, *args, rows=ROWS, cols=COLS, env=None):
        self.master, self.slave = pty.openpty()
        self.size(rows, cols)
        self.before = termios.tcgetattr(self.slave)
        self.out = b""
        base = {k: v for k, v in os.environ.items() if k not in ("NO_COLOR", "COLORTERM", "COLORFGBG", "LC_ALL",
                                                                 "LC_CTYPE", "SLUICE_AGENT_THEME")}
        Session.count = getattr(Session, "count", 0) + 1
        base.update(TERM="xterm", LANG="C.UTF-8", SLUICE_AGENT_NO_SYS_CLIPBOARD="1",
                    XDG_STATE_HOME="%s/session-state-%d" % (WORK, Session.count))  # one for each session

        base.update(env or {})
        self.p = subprocess.Popen(LAUNCHER + [AGENT, *args], stdin=self.slave, stdout=self.slave, stderr=self.slave,
                                  env=base, start_new_session=True,
                                  preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0))

    def size(self, rows, cols):
        self.rows, self.cols = rows, cols
        fcntl.ioctl(self.slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def resize(self, rows, cols):
        self.size(rows, cols)
        os.kill(self.p.pid, signal.SIGWINCH)

    def pump(self, seconds=0.05):
        end = time.monotonic() + seconds
        while True:
            if select.select([self.master], [], [], max(0, end - time.monotonic()))[0]:
                try:
                    self.out += os.read(self.master, 65536)
                except OSError:
                    return
            if time.monotonic() >= end:
                return

    def screen(self):
        """What the terminal shows after all complete frames so far (supports differential updates)."""
        end = self.out.rfind(b"\x1b[?2026l")
        sc = Screen(self.rows, self.cols)
        if end >= 0:
            sc.feed(self.out[:end + 8])
        return sc

    def until(self, condition, what, seconds=10):
        end = time.monotonic() + seconds
        while True:
            self.pump(0.03)
            if condition(self.screen()):
                return self.screen()
            check(time.monotonic() < end and self.p.poll() is None,
                  "%s (exit %r):\n%s\n--- %r" % (what, self.p.poll(), self.screen().text(), self.out[-300:]))

    def sees(self, text, seconds=10):
        return self.until(lambda s: text in s.text(), "no %r on the screen" % text, seconds)

    def send(self, data):
        os.write(self.master, data.encode() if isinstance(data, str) else data)
        self.pump(0.05)

    def finish(self, code=0):
        end = time.monotonic() + 10
        while self.p.poll() is None and time.monotonic() < end:
            self.pump(0.05)
        self.pump(0.2)
        check(self.p.poll() == code, "exit status %r, wanted %r: %r" % (self.p.poll(), code, self.out[-300:]))
        self.restored()

    def restored(self):
        # the terminal is as it was: line mode, no alternate screen, no mouse reports, no bracketed paste, a cursor
        check(termios.tcgetattr(self.slave) == self.before, "terminal modes were not restored")
        for on, off in ((b"\x1b[?1049h", b"\x1b[?1049l"), (b"\x1b[?2004h", b"\x1b[?2004l"), (b"\x1b[?1000h", b"\x1b[?1000l"), (b"\x1b[?1002h", b"\x1b[?1002l")):
            if self.out.rfind(on) >= 0:
                check(self.out.rfind(off) > self.out.rfind(on), "%r was left on" % on)
        check(self.out.rfind(b"\x1b[?25h") > self.out.rfind(b"\x1b[?25l"), "the cursor was left hidden")

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
        os.close(self.master)
        os.close(self.slave)


def capture(name, screen):
    if CAPTURES:
        with open(os.path.join(CAPTURES, name + ".txt"), "w") as f:
            f.write(screen.text() + "\n")


class Server:
    def __init__(self, *args):
        self.log = []
        self.p = subprocess.Popen(LAUNCHER + [SERVER, "--port", "0", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        check(select.select([self.p.stdout], [], [], 10)[0], "no start line")
        self.port = int(self.p.stdout.readline().split()[1])
        threading.Thread(target=lambda: self.log.extend(self.p.stderr), daemon=True).start()

    def wait_log(self, text, seconds=5):
        end = time.monotonic() + seconds
        while not any(text in line for line in list(self.log)):
            check(time.monotonic() < end, "no %r in the server's log: %r" % (text, self.log[-8:]))
            time.sleep(0.01)

    def stop(self):
        self.p.terminate()
        self.p.wait(10)


class Hostile:
    """A server that says what the stand-in cannot: control sequences, direction marks and bytes that are not UTF-8."""

    EVIL = "A\x1b[2JB\x1b]0;owned\x07C\u009b31mD‮E⁦F\rG\x00H\x7fI"

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        self.turn = 0
        self.models = json.dumps({"data": [{"id": "model " + self.EVIL}]}).encode()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            head = b""
            while b"\r\n\r\n" not in head:
                head += c.recv(65536)
            if head.startswith(b"GET /v1/models"):
                self.page(c, self.models)
            elif head.startswith(b"GET "):
                self.page(c, json.dumps({"context": {"used": 1, "limit": 2}, "thinking": {"default": "lvl\x1b[31m"}}).encode())
            else:
                self.turn += 1
                delta = lambda **d: b"data: " + json.dumps({"choices": [{"index": 0, "delta": d}]}).encode() + b"\n\n"
                if self.turn == 1:
                    body = delta(reasoning_content="think " + self.EVIL) + delta(content="reply " + self.EVIL) + \
                        b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
                else:  # raw bytes that are no UTF-8, and no JSON at all
                    body = b'data: {"choices":[{"delta":{"content":"bad \xff\xfe \x1b[2J \x9b"}}]}\n\n'
                c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" + body)
                c.close()

    def page(self, c, body):
        c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
        c.close()


def hostile(project, sessions):
    server = Hostile()
    s = Session("--url", "http://127.0.0.1:%d" % server.port, "--project", project, cols=120)
    sessions.append(s)
    s.sees("model A")
    s.send("go\r")
    sc = s.sees("reply A")
    s.send("\x14")
    sc = s.sees("think A")
    s.send("again\r")
    sc = s.sees("cannot read")
    shown = "A�[2JB�]0;owned�C�31mD�E�F�G�H�I"
    # the model id is a C string: it ends at the NUL byte
    for where in ("model " + shown.split("G")[0] + "G", "think " + shown, "reply " + shown):
        check(where in sc.text(), "not shown safely: %r in\n%s" % (where, sc.text()))
    capture("6-hostile", sc)
    s.send("\x04")
    s.finish(0)
    # nothing of it reached the terminal as it was sent
    s.out.decode("utf-8")
    check(s.out.count(b"\x1b[2J") == 1, "a clear-screen of the server's")
    for bad in (b"\x1b]", b"\x07", b"\xc2\x9b", b"\xe2\x80\xae", b"\xe2\x81\xa6", b"\x00", b"\x7f", b"owned\x07", b"\x1b[31m"):
        check(bad not in s.out, "reached the terminal: %r" % bad)
    server.sock.close()


def themes(start, project, sessions):
    codes = {"dark": b"48;2;25;39;58", "light": b"48;2;234;238;244"}
    s = start(env={"COLORTERM": "truecolor"})
    s.sees("Gideon")
    check(codes["dark"] in s.out and codes["light"] not in s.out, "dark by default")
    check(b"48;2;20;22;25" not in s.out and b"48;2;247;246;242" not in s.out, "no opaque canvas background")
    for name, other in (("light", "dark"), ("dark", "light")):
        before = len(s.out)
        s.send("/theme %s\r" % name)
        s.until(lambda sc: codes[name] in s.out[before:], "/theme %s" % name)
        s.pump(0.2)
        check(codes[other] not in s.out[s.out.rfind(b"\x1b[?2026h"):], "the old palette stays")
    s.send("/theme pink\r")
    s.sees("dark, light or auto")
    s.send("\x04")
    s.finish(0)
    # the setting, auto with COLORFGBG, 256 colours, and the flag before the setting
    for args, env, want in (((), {"SLUICE_AGENT_THEME": "light", "COLORTERM": "24bit"}, codes["light"]),
                            (("--theme", "auto"), {"COLORFGBG": "0;15"}, b"48;5;254"),
                            (("--theme", "auto"), {"COLORFGBG": "15;0"}, b"48;5;236"),
                            (("--theme", "dark"), {"SLUICE_AGENT_THEME": "light"}, b"48;5;236")):
        s = start(*args, env=env)
        s.sees("Gideon")
        check(want in s.out, "%r %r: no %r" % (args, env, want))
        s.send("\x04")
        s.finish(0)
    p = subprocess.run(LAUNCHER + [AGENT, "--theme", "pink", "--once", "x"], capture_output=True, timeout=10)
    check(p.returncode == 2 and b"dark, light or auto" in p.stderr, "bad theme: %r" % p)

    # no colour: no colour code at all, notes tagged
    s = start(env={"NO_COLOR": "1", "COLORTERM": "truecolor"})
    s.sees("Gideon")
    s.send("stub:error\r")
    s.sees("[ERR] ")
    for code in (b"38;2;", b"48;2;", b"38;5;", b"48;5;", b"\x1b[0;3", b"\x1b[0;2m"):
        check(code not in s.out, "colour despite NO_COLOR: %r" % code)
    capture("7-no-colour", s.screen())
    s.send("\x04")
    s.finish(0)
    # ASCII by flag and by locale
    for args, env in ((("--ascii",), {}), ((), {"LANG": "C"})):
        s = start(*args, env=env)
        s.sees("Gideon")
        s.send("stub:reasoning\r")
        s.sees("> Thought - 2 tokens")
        s.send("\x14")
        s.sees("v Thought")
        s.send("hello\r")
        s.sees("You said: hello")
        capture("8-ascii", s.screen())
        s.send("\x04")
        s.finish(0)
        check(all(b < 128 for b in s.out), "not ASCII: %r" % [s.out[i - 20:i + 10] for i, b in enumerate(s.out) if b >= 128][:3])


def unreadable_rules(server, sessions):
    for kind, reason in (("denied", "Permission denied"), ("folder", "it is not a file")):
        project = WORK + "/rules-" + kind
        os.makedirs(project, exist_ok=True)
        path = project + "/AGENTS.md"
        if kind == "folder":
            os.makedirs(path, exist_ok=True)
        else:
            if os.path.exists(path):
                os.chmod(path, 0o600)
            with open(path, "w") as f:
                f.write("## Read-Only Allowlist\n- `ls`\n")
            os.chmod(path, 0)
        s = Session("--url", "http://127.0.0.1:%d" % server.port, "--project", project, cols=120)
        sessions.append(s)
        sc = s.sees("Gideon")
        check("AGENTS.md unreadable" in sc.lines()[0] and "AGENTS.md: " + reason in sc.text()
              and "no AGENTS.md" not in sc.text(), sc.text())
        s.send("\x04")
        s.finish(0)


def bad_model_id(project, sessions):
    """A model list with bytes that are no UTF-8: the model is left out, and no byte of it reaches the terminal."""
    server = Hostile()
    server.models = b'{"data":[{"id":"m\xff\xfe\x1b]0;owned\x07\x9b"}]}'
    s = Session("--url", "http://127.0.0.1:%d" % server.port, "--project", project, cols=100)
    sessions.append(s)
    sc = s.sees("Gideon")
    s.sees("ctx 1/2 (50%)")
    server.turn = 1
    s.send("again\r")
    s.sees("cannot read")
    s.send("\x04")
    s.finish(0)
    s.out.decode("utf-8")
    check(b"owned" not in s.out and b"\x1b]" not in s.out and b"\x07" not in s.out, "bytes of the model id")
    server.sock.close()


def main():
    project = WORK + "/project"
    os.makedirs(project, exist_ok=True)
    with open(project + "/AGENTS.md", "w") as f:
        f.write("## Read-Only Allowlist\n- `ls`\n- `git status`\n")
    server = Server()
    sessions = []

    def start(*args, **kw):
        s = Session("--url", "http://127.0.0.1:%d" % server.port, "--project", project, *args, **kw)
        sessions.append(s)
        return s

    try:
        s = start()
        sc = s.sees("Gideon")
        s.sees("dec 10.9 tok/s")
        sc = s.screen()
        L = sc.lines()
        check("Gideon" in L[0] and "sluice" in L[0] and "AGENTS.md (2 rules)" in L[0] and "[LOCAL]" not in L[0], "header 1: %r" % L[0])
        check("dec 10.9 tok/s" in sc.text() and "ctx " in sc.text(), "footer: %r" % sc.text())
        check(b"\x1b[?1049h" in s.out and not termios.tcgetattr(s.slave)[3] & termios.ICANON, "default UI uses fixed-viewport alternate screen")
        check(b"48;2;20;22;25" not in s.out and b"48;5;233" not in s.out, "default UI must not paint opaque canvas background")
        check(b"\x1b[?1000h" in s.out and b"\x1b[?1002h" in s.out and b"\x1b[?1006h" in s.out, "mouse capture on by default on fixed screen")
        capture("1-start", sc)

        s.send("hello there\r")
        s.sees("You said: hello there")
        sc = s.sees("hello there")
        check("› hello there" in sc.text(), "the user's message")

        # thinking is folded; Esc then t, Ctrl+T and a click unfold it
        s.send("stub:reasoning\r")
        sc = s.sees("Here is the answer.")
        check("▸ Thought · 2 tokens" in sc.text() and "The user wants" not in sc.text(), "folded: %s" % sc.text())
        capture("2-folded", sc)
        s.send("\x1b")
        time.sleep(0.15)
        s.send("t")
        sc = s.sees("The user wants an answer.")
        check("▾ Thought" in sc.text(), "unfolded")
        capture("3-unfolded", sc)
        s.send("t")
        s.until(lambda sc: "The user wants" not in sc.text(), "folded again")
        s.send("\x14")
        s.sees("The user wants an answer.")
        s.send("\x14")
        s.until(lambda sc: "The user wants" not in sc.text(), "Ctrl+T folds")
        # Alt+t, which is also what Esc and t with no pause between them send, does what Ctrl+T does
        s.send("\x1bt")
        s.sees("The user wants an answer.")
        s.send("\x1bt")
        s.until(lambda sc: "The user wants" not in sc.text(), "Alt+t folds")
        s.send("\x1b")  # the two bytes in two reads, closer together than the wait after Esc
        time.sleep(0.01)
        s.send("t")
        s.sees("The user wants an answer.")
        s.send("\x1bt")
        s.until(lambda sc: "The user wants" not in sc.text(), "Alt+t folds again")
        s.send("\x1b[200~pasted\x1bttext\x1b[201~")  # in a paste it is no key
        sc = s.sees("pasted")
        check("The user wants" not in sc.text(), "a paste toggled the thinking: %s" % sc.text())
        s.send("\x15")
        # typing, also a message that begins with t, goes into the box
        s.send("the t key types")
        s.sees("› the t key types")
        s.send("\x15")

        # the conversation goes with the next message
        s.send("stub:request\r")
        s.sees("run_command")  # the end of the echoed request, which holds the tools too
        s.resize(60, COLS)  # its start is far up
        s.until(lambda sc: '"messages":' in sc.text().replace("\n", ""), "request")
        s.resize(ROWS, COLS)
        s.send("\x1b[F")

        # Ctrl+C stops a streaming reply, and the server stops
        s.send("stub:forever ui\r")
        s.sees("more more")
        check("Ctrl+C stop" in s.screen().text(), "hint while streaming")
        s.send("typed meanwhile")
        s.sees("› typed meanwhile")
        s.send("\x03")
        server.wait_log("cancel stub:forever ui")
        s.sees("(stopped)")
        s.sees("› typed meanwhile")
        s.send("\x15")

        # history: Up in an empty box, further back, and down again
        s.send("\x1b[A")
        s.sees("› stub:forever ui")
        s.send("\x1b[A")
        s.sees("› stub:request")
        s.send("\x1b[B")
        s.sees("› stub:forever ui")
        s.send("\x1b[B")
        s.until(lambda sc: [l for l in sc.lines() if l.strip()][-3].strip() in ("›", "› Ask anything… (/help)"), "an empty box again")

        # Alt+Enter is a new line; a paste keeps its lines and sends nothing by itself
        s.send("first\x1b\rsecond")
        s.sees("  second")
        s.send("\x15\x1b[200~pasted one\r\npasted \x1b[2Jtwo\x1b[201~")
        sc = s.sees("pasted one")
        check("two" in sc.text() and "You said: pasted" not in sc.text(), "paste: %s" % sc.text())
        s.send("\x15")

        # scrolling
        s.send("stub:slow=40,1\r")
        s.sees("t39")
        s.send("\x1b[H")
        s.until(lambda sc: "› hello there" in sc.text() and "below" in sc.text(), "Home")
        s.send("\x1b[F")
        s.until(lambda sc: "t39" in sc.text() and "below" not in sc.text(), "End")
        s.send("\x1b[5~")
        s.until(lambda sc: "below" in sc.text(), "PgUp")
        s.send("\x1b[6~")
        s.until(lambda sc: "below" not in sc.text(), "PgDn")

        # a new size: everything is laid out again
        before = len(s.out)
        s.resize(14, 40)
        sc = s.until(lambda sc: "t39" in sc.text() and sc.lines()[-1] and len(s.out) > before, "resize")
        check(len(sc.lines()) == 14 and all(len(line) <= 40 for line in sc.lines()), sc.text())
        capture("4-small", sc)
        s.resize(ROWS, COLS)
        s.sees("t39")

        # wide characters arrive whole
        s.send("\x1b[200~x\x1b[201~")
        s.send("\x15wide 日本語\r")
        s.sees("You said: wide 日本語")

        # errors are shown in the conversation, and the program goes on
        s.send("stub:error\r")
        s.sees("The stand-in engine failed as asked.")
        s.send("still here\r")
        s.sees("You said: still here")
        capture("5-conversation", s.screen())
        s.send("/nothing\r")
        s.sees("unknown command")
        s.send("/quit\r")
        s.finish(0)

        # Ctrl+D leaves only with an empty box and no reply coming; else it deletes the character under the cursor
        s = start()
        s.sees("Gideon")
        check("/copy" in [l for l in s.screen().lines() if l.strip()][-1], "hint: %r" % s.screen().lines())
        s.send("abc\x1b[D\x1b[D")
        s.until(lambda sc: [l for l in sc.lines() if l.strip()][-3] == "\u203a abc", "typed")
        check("Enter send" in [l for l in s.screen().lines() if l.strip()][-1], "hint with text in the box: %r" % s.screen().lines())
        s.send("\x04")
        s.until(lambda sc: [l for l in sc.lines() if l.strip()][-3] == "\u203a ac", "Ctrl+D deletes")
        s.send("\x15stub:forever bye\r")
        s.sees("more")
        s.send("\x04")
        time.sleep(0.3)
        s.pump(0.2)
        check(s.p.poll() is None and "Ctrl+C stop" in [l for l in s.screen().lines() if l.strip()][-1], "Ctrl+D during a reply")
        s.send("xy\x1b[D\x04")
        s.until(lambda sc: [l for l in sc.lines() if l.strip()][-3] == "\u203a x", "Ctrl+D during a reply deletes")
        s.send("\x15\x03")
        server.wait_log("cancel stub:forever bye")
        s.sees("(stopped)")
        s.send("\x04")
        s.finish(0)

        # at 80 columns the whole idle hint that is shown fits; at the smallest width no ellipsis cut happens
        for rows, cols in ((ROWS, 80), (8, 20)):
            s = start(rows=rows, cols=cols)
            s.until(lambda sc: any(x in [l for l in sc.lines() if l.strip()][-1] for x in ("Ctrl+T think", "/help")),
                    "the hint at %d columns" % cols)
            check("\u2026" not in [l for l in s.screen().lines() if l.strip()][-1], "a cut hint: %r" % s.screen().lines()[-1])
            s.send("\x04")
            s.finish(0)

        # a new size while the reply is stalled: drawn again at once, without new text
        s = start()
        s.sees("Gideon")
        s.send("stub:slow=2,6000\r")
        s.sees("Ctrl+C stop")
        time.sleep(0.3)
        s.resize(12, 40)
        s.until(lambda sc: "Gideon" in sc.lines()[0] and "Ctrl+C stop" in sc.text(), "resize during a stalled reply", 3)
        check("t0" not in s.screen().text(), "the reply was not stalled")
        s.send("\x03")
        s.sees("(stopped)")
        s.send("\x04")
        s.finish(0)

        # killed the moment it has entered the alternate screen: the terminal is restored all the same
        s = start(env={"SLUICE_TEST_AGENT_KILL_ON_ENTER": "1"})
        end = time.monotonic() + 10
        while s.p.poll() is None and time.monotonic() < end:
            s.pump(0.05)
        s.pump(0.3)
        check(s.p.poll() == -signal.SIGTERM and b"\x1b[?1049h" in s.out, "not killed on entering: %r" % s.p.poll())
        s.restored()

        hostile(project, sessions)
        bad_model_id(project, sessions)
        unreadable_rules(server, sessions)
        themes(start, project, sessions)

        # killed: the terminal is still restored
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGSEGV):
            s = start()
            s.sees("Gideon")
            os.kill(s.p.pid, sig)
            end = time.monotonic() + 10
            while s.p.poll() is None and time.monotonic() < end:
                s.pump(0.05)
            s.pump(0.3)
            check(s.p.poll() is not None, "still running after %r" % sig)
            s.restored()

        # Default fixed screen enables wheel, click-to-fold, and drag-select-to-copy (OSC 52).
        s = start()
        s.sees("Gideon")
        check(b"\x1b[?1000h" in s.out and b"\x1b[?1002h" in s.out and b"\x1b[?1006h" in s.out, "no mouse reporting by default")
        s.send("stub:reasoning\r")
        sc = s.sees("▸ Thought · 2 tokens")
        row = [i for i, line in enumerate(sc.lines()) if "▸ Thought" in line][0] + 1
        s.send("\x1b[<0;3;%dM\x1b[<0;3;%dm" % (row, row))
        s.sees("The user wants an answer.")
        s.send("\x1b[<0;3;%dM\x1b[<0;3;%dm" % (row, row))
        s.until(lambda sc: "The user wants" not in sc.text(), "a second click folds")
        # Drag-select "Here is the answer." and verify OSC 52 clipboard output + toast.
        arow = [i for i, line in enumerate(s.screen().lines()) if "Here is the answer." in line][0] + 1
        before = len(s.out)
        s.send("\x1b[<0;1;%dM\x1b[<32;19;%dM\x1b[<0;19;%dm" % (arow, arow, arow))
        s.sees("copied ")
        check(b"\x1b]52;c;" in s.out[before:], "drag-select did not emit OSC 52")
        s.send("stub:slow=200,1\r")
        s.sees("t199")
        s.send("\x1b[<64;5;5M")
        s.until(lambda sc: "below" in sc.text(), "wheel up")
        s.send("\x1b[<65;5;5M")
        s.until(lambda sc: "below" not in sc.text(), "wheel down")
        s.send("\x04")
        s.finish(0)

        s = start("--no-mouse")
        s.sees("Gideon")
        check(b"\x1b[?1000h" not in s.out, "mouse reporting despite --no-mouse")
        s.send("\x04")
        s.finish(0)

        s = start("--main-screen")
        s.sees("Gideon")
        check(b"\x1b[?1000h" not in s.out and b"\x1b[?1049h" not in s.out, "--main-screen leaves mouse and alt-screen off")
        s.send("stub:slow=200,1\r")  # fill scrollback so total_rows > pane_height
        s.sees("t199")
        s.send("\x0b")  # Ctrl+K opens status drawer in alt-screen modal view
        s.sees("Server status")
        s.send("\x1b[6~")  # PgDn scrolls drawer (modal_top) without clearing chat follow
        s.send("\x1b[5~")  # PgUp back to top (must not clear u->v.follow)
        mark = len(s.out)
        s.send("\x0b")  # Ctrl+K closes drawer
        s.until(lambda sc: "Server status" not in sc.text(), "--main-screen Ctrl+K drawer closed")
        check(b"\x1b[?1049l" in s.out[mark:], "--main-screen Ctrl+K + PgUp must exit alt-screen on close (follow stayed on)")
        s.send("\x04")
        s.finish(0)

        # UX: /copy (empty refusal, reply, code block, index, out-of-range), /help, paste tabs & slash cmd,
        # editor keys (Ctrl+A/E/W/U/Y/Z, Alt+B/F/D/BS, Ctrl+Left/Right), and autocomplete (/ and @file)
        with open(project + "/.env", "w") as f:
            f.write("SECRET=topsecret\n")
        with open(project + "/note.txt", "w") as f:
            f.write("hello\n")
        os.makedirs(project + "/.git", exist_ok=True)
        with open(project + "/.git/config", "w") as f:
            f.write("[core]\n")
        s = start()
        s.sees("Gideon")
        # /copy on empty conversation
        s.send("/copy\r")
        s.sees("nothing to copy")
        # /help modal
        s.send("/help\r")
        s.sees("/copy [N|code]")
        s.send("\x1b[6~")  # PgDn to see keybindings & --mouse
        sc = s.sees("Ctrl+Z")
        s.send("\x1b[F")   # End
        sc = s.sees("--mouse")
        s.send("q")
        s.until(lambda sc: "Help (q or Esc closes)" not in sc.text(), "help closed")
        # /copy last reply emits valid OSC 52
        before = len(s.out)
        s.send("alpha beta\r")
        s.sees("You said: alpha beta")
        s.send("/copy\r")
        s.sees("copied 20 bytes (OSC 52 only — install wl-copy/xclip)")
        m = re.search(rb"\x1b\]52;c;([A-Za-z0-9+/=]+)\x07", s.out[before:])
        check(m is not None and base64.b64decode(m.group(1)) == b"You said: alpha beta", "OSC 52 reply mismatch")
        # /copy code extracts fenced block
        before = len(s.out)
        s.send("here\x1b\r```c\x1b\rint x = 7;\x1b\r```\r")
        s.sees("int x = 7;")
        s.send("/copy code\r")
        s.sees("copied 10 bytes (OSC 52 only — install wl-copy/xclip)")
        m = re.search(rb"\x1b\]52;c;([A-Za-z0-9+/=]+)\x07", s.out[before:])
        check(m is not None and base64.b64decode(m.group(1)) == b"int x = 7;", "OSC 52 code mismatch")
        # /copy N and out-of-range refusal
        before = len(s.out)
        s.send("/copy 1\r")
        s.sees("copied ")
        m = re.search(rb"\x1b\]52;c;([A-Za-z0-9+/=]+)\x07", s.out[before:])
        check(m is not None, "no OSC 52 for /copy 1")
        s.send("/copy 999\r")
        s.sees("no such entry")
        # bracketed paste preserves tab, handles CRLF, ignores /quit inside paste
        s.send("\x1b[200~/quit\r\n\tindented\x1b[201~")
        s.sees("indented")
        s.sees("2 lines")
        check(s.p.poll() is None, "pasted /quit exited agent")
        s.send("\r")
        s.sees("You said: /quit")
        # editor ergonomics: Ctrl+A/E, Ctrl+W, Ctrl+Y, Ctrl+Z, Alt+B/F/D/Backspace, Ctrl+Left/Right
        s.send("one two three")
        s.send("\x17")  # Ctrl+W kills "three"
        s.until(lambda sc: [l for l in sc.lines() if l.strip()][-3].strip() == "› one two", "Ctrl+W")
        s.send("\x19")  # Ctrl+Y yanks "three"
        s.until(lambda sc: [l for l in sc.lines() if l.strip()][-3].strip() == "› one two three", "Ctrl+Y")
        s.send("\x1a")  # Ctrl+Z undoes yank
        s.until(lambda sc: [l for l in sc.lines() if l.strip()][-3].strip() == "› one two", "Ctrl+Z")
        s.send("\x01\x1b" + "d")  # Ctrl+A then Alt+D kills "one"
        s.until(lambda sc: [l for l in sc.lines() if l.strip()][-3].strip() == "›  two", "Ctrl+A Alt+D")
        s.send("\x05\x1b\x7f")  # Ctrl+E then Alt+Backspace kills "two"
        s.until(lambda sc: [l for l in sc.lines() if l.strip()][-3].strip() in ("›", "› Ask anything… (/help)"), "Alt+Backspace")
        s.send("hello world")
        s.send("\x1b[1;5D\x1b[1;5D")  # Ctrl+Left x2 to start of "hello"
        s.send("X")
        s.until(lambda sc: "Xhello world" in [l for l in sc.lines() if l.strip()][-3], "Ctrl+Left")
        s.send("\x1b[1;5C ")  # Ctrl+Right past "hello"
        s.until(lambda sc: "Xhello  world" in [l for l in sc.lines() if l.strip()][-3], "Ctrl+Right")
        s.send("\x15")  # Ctrl+U kills to start ("Xhello "), leaving " world"
        s.until(lambda sc: [l for l in sc.lines() if l.strip()][-3].rstrip() == "›  world", "Ctrl+U mid-line")
        s.send("\x19")  # Ctrl+Y restores "Xhello "
        s.until(lambda sc: "Xhello  world" in [l for l in sc.lines() if l.strip()][-3], "Ctrl+Y after Ctrl+U")
        s.send("\x05\x15")  # Ctrl+E then Ctrl+U clears full line
        s.until(lambda sc: [l for l in sc.lines() if l.strip()][-3].strip() in ("›", "› Ask anything… (/help)"), "Ctrl+E Ctrl+U cleared")
        # autocomplete: '/' command popup, Tab completes, Esc dismisses
        s.send("/co")
        sc = s.sees("Tab accept")
        check("/copy" in sc.text() and "/compact" in sc.text(), "slash popup: " + sc.text())
        s.send("\x1b[B")  # Down selects second item
        s.send("\t")      # Tab accepts
        s.until(lambda sc: [l for l in sc.lines() if l.strip()][-3].strip() in ("› /copy", "› /compact"), "Tab completed slash cmd")
        s.send("\x15")
        # autocomplete: '@' file popup excludes .env and .git
        s.send("@")
        sc = s.sees("note.txt")
        check(".env" not in sc.text() and ".git" not in sc.text(), "secret leaked in @ popup: " + sc.text())
        s.send("\x1b")
        time.sleep(0.15)
        s.until(lambda sc: "Tab accept" not in sc.text(), "Esc dismissed popup")
        s.send("\x15\x04")
        s.finish(0)

        s = Session("--url", "http://192.0.2.1:9", "--allow-remote", "--project", project, "--timeout", "1")
        sessions.append(s)
        sc = s.sees("Cannot connect", 20)
        check("[REMOTE]" in sc.lines()[0], "remote badge: %r" % sc.lines()[0])
        s.send("\x04")
        s.finish(0)

        # not a terminal, or one that cannot do it: said, not tried
        p = subprocess.run(LAUNCHER + [AGENT], stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        check(p.returncode == 2 and b"--once" in p.stderr, "no terminal: %r" % p)
        master, slave = pty.openpty()
        p = subprocess.run(LAUNCHER + [AGENT, "--url", "http://127.0.0.1:%d" % server.port], stdin=slave, stdout=slave,
                           stderr=subprocess.PIPE, timeout=10, env=dict(os.environ, TERM="dumb"))
        check(p.returncode == 2 and b"terminal" in p.stderr, "dumb terminal: %r" % p)
        os.close(master)
        os.close(slave)
    finally:
        for s in sessions:
            s.close()
        server.stop()
    print("ok")


if __name__ == "__main__":
    main()
