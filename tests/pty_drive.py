"""Drives `sluice -i` under a pseudo-terminal for tests/test_interactive.sh.
Usage: python3 -I tests/pty_drive.py SCENARIO SLUICE MODEL OUTDIR
Scenarios: ed_keys, ed_paste, ed_thresh, ed_slash, ed_slash_short, ed_ctl, ed_cmd_mixed, ed_reset, ed_file, ed_resize, ed_pipe_stdin, ed_restore:MODE (quit eof ctrlc sigterm sighup die), bar, sigint_reply, sigint_coder, sigint_prompt, sigterm, sighup, status_off, dumb, winch, warn90, die, prefill_int. Prints "name: PASS" or "name: FAIL (why)"; exit 0 when it passed."""
import codecs, fcntl, os, pty, select, signal, struct, subprocess, sys, termios, time

scenario, sluice, model, outdir = sys.argv[1:5]
ROWS, COLS = 24, 80
SET_REGION = b"\x1b[1;%dr" % (ROWS - 1)
RESTORE = b"\x1b[0m\x1b[r\x1b[%d;1H\x1b[2K" % ROWS


def spawn(extra, env_extra=None):
    env = dict(os.environ, TERM="xterm", SLUICE_PROFILE_DIR=os.environ.get("SLUICE_PROFILE_DIR", ""))
    if not env["SLUICE_PROFILE_DIR"]:
        del env["SLUICE_PROFILE_DIR"]
    env.update(env_extra or {})
    argv = [sluice, "-m", model, "-i", "-P", "chat", "--temp", "0", "-c", "4096", "--cache-mib", "4096"] + extra
    pid, fd = pty.fork()
    if pid == 0:
        fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
        os.execve(sluice, argv, env)
    return pid, fd


class Session:
    def __init__(self, extra, env_extra=None):
        self.pid, self.fd = spawn(extra, env_extra)
        self.out = b""
        self.status = None

    def pump(self, timeout):
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r:
            return True
        try:
            data = os.read(self.fd, 65536)
        except OSError:
            return False
        if not data:
            return False
        self.out += data
        return True

    def wait_for(self, needle, timeout=180, start=0):
        end = time.time() + timeout
        while time.time() < end:
            if needle in self.out[start:]:
                return True
            if not self.pump(0.2):
                return needle in self.out[start:]
        return False

    def send(self, data):
        os.write(self.fd, data)

    def finish(self, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            self.pump(0.1)
            pid, st = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                while self.pump(0.05):
                    pass
                self.status = st
                return st
        os.kill(self.pid, signal.SIGKILL)
        os.waitpid(self.pid, 0)
        return None


def result(ok, why=""):
    print("%s: %s" % (scenario, "PASS" if ok else "FAIL (%s)" % why))
    sys.exit(0 if ok else 1)


def ready(s):
    return s.wait_for(b"/help lists") and s.wait_for(b"> ")


def has_reset(s):
    return s.out.rstrip().endswith(RESTORE) or RESTORE in s.out


# ---- editor tests (I1b): a small terminal emulator for the screen, key names, helpers
LEFT, RIGHT, UP, DOWN, HOME, END, DEL = b"\x1b[D", b"\x1b[C", b"\x1b[A", b"\x1b[B", b"\x1b[H", b"\x1b[F", b"\x1b[3~"
ALT_ENTER, BS, ENTER = b"\x1b\r", b"\x7f", b"\r"
PASTE_ON, PASTE_OFF = b"\x1b[?2004h", b"\x1b[?2004l"
EXTRA = ["-n", "2", "--stats", "--think", "off"]


class Screen:
    """Just enough of a terminal to read what the editor drew: autowrap with the pending state, CR LF BS, CUU CUD CUF CUB CHA CUP, EL ED, DECSTBM, save and restore."""
    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols
        self.g = [[" "] * cols for _ in range(rows)]
        self.cx = self.cy = 0
        self.pend = False
        self.top, self.bot = 0, rows - 1
        self.saved = (0, 0)
        self.dec = codecs.getincrementaldecoder("utf-8")("ignore")
        self.st, self.par = 0, ""

    def resize(self, rows, cols):
        self.g = [(r + [" "] * cols)[:cols] for r in self.g][:rows] + [[" "] * cols for _ in range(max(0, rows - len(self.g)))]
        self.rows, self.cols, self.top, self.bot = rows, cols, 0, rows - 1
        self.cx, self.cy = min(self.cx, cols - 1), min(self.cy, rows - 1)

    def lf(self):
        if self.cy == self.bot:
            del self.g[self.top]
            self.g.insert(self.bot, [" "] * self.cols)
        elif self.cy < self.rows - 1:
            self.cy += 1

    def put(self, ch):
        if self.pend:
            self.cx = 0
            self.lf()
            self.pend = False
        self.g[self.cy][self.cx] = ch
        if self.cx == self.cols - 1:
            self.pend = True
        else:
            self.cx += 1

    def feed(self, data):
        for ch in self.dec.decode(data):
            self.one(ch)

    def one(self, ch):
        if self.st == 1:
            self.st = 0
            if ch == "[": self.st, self.par = 2, ""
            elif ch == "]": self.st = 3
            elif ch == "7": self.saved = (self.cx, self.cy)
            elif ch == "8": self.cx, self.cy = self.saved; self.pend = False
            return
        if self.st == 3:
            if ch in "\x07\x9c": self.st = 0
            return
        if self.st == 2:
            if "\x40" <= ch <= "\x7e": self.st = 0; self.csi(self.par, ch)
            else: self.par += ch
            return
        if ch == "\x1b": self.st = 1
        elif ch == "\r": self.cx = 0; self.pend = False
        elif ch == "\n": self.lf(); self.pend = False
        elif ch == "\b": self.cx = max(0, self.cx - 1); self.pend = False
        elif ch >= " ": self.put(ch)

    def csi(self, par, f):
        if par.startswith("?"): return
        a = [int(x) if x else 0 for x in par.split(";")] if par else []
        n = a[0] if a and a[0] else 1
        self.pend = False if f in "ABCDGH" else self.pend
        if f == "A": self.cy = max(self.top if self.cy >= self.top else 0, self.cy - n)
        elif f == "B": self.cy = min(self.bot if self.cy <= self.bot else self.rows - 1, self.cy + n)
        elif f == "C": self.cx = min(self.cols - 1, self.cx + n)
        elif f == "D": self.cx = max(0, self.cx - n)
        elif f == "G": self.cx = min(self.cols - 1, max(0, n - 1))
        elif f == "H": self.cy = min(self.rows - 1, max(0, (a[0] if a and a[0] else 1) - 1)); self.cx = min(self.cols - 1, max(0, (a[1] if len(a) > 1 and a[1] else 1) - 1))
        elif f == "K":
            k = a[0] if a else 0
            lo, hi = (self.cx, self.cols) if k == 0 else (0, self.cols)
            for i in range(lo, hi): self.g[self.cy][i] = " "
        elif f == "J":
            k = a[0] if a else 0
            rows = range(self.cy, self.rows) if k == 0 else range(self.rows)
            for r in rows:
                for i in range(self.cols):
                    if not (k == 0 and r == self.cy and i < self.cx): self.g[r][i] = " "
        elif f == "r":
            self.top, self.bot = (a[0] - 1, a[1] - 1) if len(a) >= 2 else (0, self.rows - 1)
            self.cx = self.cy = 0

    def lines(self):
        return ["".join(r).rstrip() for r in self.g]


def screen_of(s, rows=ROWS, cols=COLS):
    sc = Screen(rows, cols)
    sc.feed(s.out)
    return sc


def settle(s, quiet=0.4, timeout=20):
    end = time.time() + timeout
    last = len(s.out)
    t = time.time()
    while time.time() < end:
        s.pump(0.1)
        if len(s.out) != last:
            last, t = len(s.out), time.time()
        elif time.time() - t >= quiet:
            return


def await_prompt(s, start):
    ok = s.wait_for(b"\r> ", start=start, timeout=240)
    settle(s, 0.2)
    return ok


def send_turn(s, keys, n_turn):
    """Types keys + Enter and waits for the stats line of turn n_turn and the next prompt."""
    mark = len(s.out)
    s.send(keys + ENTER)
    if not s.wait_for(b"turn %d:" % n_turn, start=mark, timeout=240): return False
    return await_prompt(s, s.out.index(b"turn %d:" % n_turn, mark))


def send_cmd(s, line, expect):
    mark = len(s.out)
    s.send(line + ENTER)
    if not s.wait_for(expect, start=mark, timeout=60): return False
    return await_prompt(s, mark + s.out[mark:].index(expect))


def sanitize(raw):
    t = raw.decode("utf-8", "ignore").replace("\r\n", "\n").replace("\r", "\n")
    return "".join(c for c in t if (c in "\n\t" or ord(c) >= 32) and ord(c) != 0x7f and not 0x80 <= ord(c) <= 0x9f)


def label(n, text):
    lines = text.count("\n") + (0 if text.endswith("\n") else 1)
    return "[pasted #%d · %s chars · %s lines]" % (n, format(len(text), ","), format(lines, ","))


def mk_text(n_lines, total, tag):
    body = total - (n_lines - 1)
    base, extra = divmod(body, n_lines)
    out = []
    for i in range(n_lines):
        w = base + (1 if i < extra else 0)
        out.append((("%s%02d-" % (tag, i)) + "abcdefghij" * 10)[:w])
    t = "\n".join(out)
    assert len(t) == total
    return t


def send_paste(s, raw, chunk=500):
    data = b"\x1b[200~" + raw + b"\x1b[201~"
    for i in range(0, len(data), chunk):
        s.send(data[i:i + chunk])
        s.pump(0.02)


def piped_script(events):
    """events: ('msg', text) or ('cmd', line) -> the stdin of the equivalent piped session."""
    out = ""
    for kind, t in events:
        if kind == "cmd": out += t + "\n"
        elif "\n" in t: out += '"""\n' + t + '\n"""\n'
        else: out += t + "\n"
    return out


def save_case(name, events):
    open(os.path.join(outdir, "ed_%s.piped" % name), "w").write(piped_script(events))


def ids_path(name):
    return os.path.join(outdir, "ed_%s.pty.ids" % name)


def editor_session(name, extra=None, env=None):
    e = dict(env or {}, SLUICE_TEST_DUMP_HISTORY=ids_path(name))
    return Session(EXTRA + (extra or []), e)


def tc_flags(fd):
    return termios.tcgetattr(fd)[3]


COOKED = termios.ICANON | termios.ECHO | termios.ISIG


def restored(s, why, rows=ROWS):
    """After the process ended: cooked mode again, bracketed paste last switched off, the bar restored. Returns a list of problems."""
    bad = []
    try:
        fl = tc_flags(s.fd)
        if fl & COOKED != COOKED: bad.append("terminal still raw (lflag %#x)" % fl)
    except termios.error as e:
        bad.append("tcgetattr: %s" % e)
    if s.out.rfind(PASTE_ON) < 0: bad.append("bracketed paste was never switched on")
    if s.out.rfind(PASTE_OFF) < s.out.rfind(PASTE_ON): bad.append("bracketed paste not switched off at the end")
    if not s.out.endswith(b"\x1b[0m\x1b[r\x1b[%d;1H\x1b[2K" % rows): bad.append("bar not restored: %r" % s.out[-50:])
    return bad


if scenario == "bar":
    s = Session(["-n", "6", "--stats"])
    if not ready(s): result(False, "no prompt")
    mark = len(s.out)
    s.send(b"Say hi.\r")
    if not s.wait_for(b"tok/s", start=mark): result(False, "no bar with a rate")
    s.wait_for(b"> ", start=mark + 20)
    s.send(b"/quit\r")
    st = s.finish()
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: result(False, "exit %r" % st)
    why = []
    if SET_REGION not in s.out: why.append("no scroll region set")
    if (b"\x1b[%d;1H\x1b[7m" % ROWS) not in s.out: why.append("no bar on the last line")
    if b"ctx " not in s.out or b"GiB" not in s.out: why.append("no ctx or memory field")
    if not s.out.endswith(RESTORE): why.append("not restored at the end: %r" % s.out[-60:])
    result(not why, "; ".join(why))

elif scenario == "sigint_reply":
    s = Session(["--ignore-eos", "-n", "4000", "--stats"])
    if not ready(s): result(False, "no prompt")
    mark = len(s.out)
    s.send(b"Write a very long story about a lighthouse.\r")
    if not s.wait_for(b"tok/s", start=mark + 50): result(False, "no live rate in the bar")
    time.sleep(2)
    s.send(b"\x03")
    if not s.wait_for(b"(interrupted)", timeout=120, start=mark): result(False, "no (interrupted) after Ctrl-C")
    mark2 = len(s.out)
    if not s.wait_for(b"> ", start=mark2 - 200): result(False, "no prompt after Ctrl-C")
    s.send(b"/quit\r")
    st = s.finish()
    ok = st is not None and os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0
    if not ok: result(False, "did not return to the prompt and quit cleanly: %r" % st)
    if b"stop interrupted" not in s.out: result(False, "stats line lacks 'stop interrupted'")
    result(s.out.endswith(RESTORE), "terminal not restored")

elif scenario == "sigint_coder":
    # Ctrl-C during a drafted reply (-P coder): back at the prompt, the next turn runs on a consistent context and its reply is not garbage
    s = Session(["-P", "coder", "--ignore-eos", "-n", "600", "--stats"])
    if not ready(s): result(False, "no prompt")
    mark = len(s.out)
    s.send(b"Write a very long story about a lighthouse.\r")
    if not s.wait_for(b"tok/s", start=mark + 50): result(False, "no live rate in the bar")
    time.sleep(2)
    s.send(b"\x03")
    if not s.wait_for(b"(interrupted)", timeout=120, start=mark): result(False, "no (interrupted) after Ctrl-C")
    if not s.wait_for(b"> ", start=len(s.out) - 200): result(False, "no prompt after Ctrl-C")
    mark2 = len(s.out)
    s.send(b"/think off\r")
    time.sleep(1)
    s.send(b"Reply with the single word: pong\r")
    if not s.wait_for(b"turn 2:", timeout=180, start=mark2): result(False, "the turn after the interrupt did not complete")
    s.send(b"/quit\r")
    st = s.finish()
    ok = st is not None and os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0
    if not ok: result(False, "did not quit cleanly: %r" % st)
    result(b"stop interrupted" in s.out and s.out.endswith(RESTORE), "no 'stop interrupted' or terminal not restored")

elif scenario == "sigint_prompt":
    s = Session([])
    if not ready(s): result(False, "no prompt")
    s.send(b"\x03")
    if not s.wait_for(b"press Ctrl-C again"): result(False, "no hint after the first Ctrl-C")
    if s.status is not None: result(False, "exited on the first Ctrl-C")
    s.send(b"\x03")
    st = s.finish()
    ok = st is not None and os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0
    if not ok: result(False, "no clean exit after the second Ctrl-C: %r" % st)
    result(s.out.endswith(RESTORE), "terminal not restored")

elif scenario in ("sigterm", "sighup"):
    s = Session([])
    if not ready(s): result(False, "no prompt")
    sig = signal.SIGTERM if scenario == "sigterm" else signal.SIGHUP
    os.kill(s.pid, sig)
    st = s.finish()
    if st is None or not os.WIFSIGNALED(st) or os.WTERMSIG(st) != sig: result(False, "not killed by the signal: %r" % st)
    result(s.out.endswith(RESTORE), "terminal not restored: %r" % s.out[-60:])

elif scenario in ("status_off", "dumb"):
    extra = ["-n", "4"] + (["--status", "off"] if scenario == "status_off" else [])
    s = Session(extra, {"TERM": "dumb"} if scenario == "dumb" else None)
    if not s.wait_for(b"/help lists") or not s.wait_for(b"> "): result(False, "no prompt")
    s.send(b"Say hi.\r")
    s.wait_for(b"> ", start=len(s.out) + 1, timeout=60)
    time.sleep(3)
    s.send(b"/quit\r")
    st = s.finish()
    if st is None or not os.WIFEXITED(st): result(False, "no clean exit")
    result(b"\x1b" not in s.out, "escape sequences in the output: %r" % s.out[s.out.index(b"\x1b"):][:40] if b"\x1b" in s.out else "")

elif scenario == "winch":
    s = Session([])
    if not ready(s): result(False, "no prompt")
    fcntl.ioctl(s.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    os.kill(s.pid, signal.SIGWINCH)
    ok = s.wait_for(b"\x1b[1;29r", timeout=20)
    s.send(b"/quit\r")
    s.finish()
    result(ok and s.out.endswith(b"\x1b[0m\x1b[r\x1b[30;1H\x1b[2K"), "no new scroll region or wrong restore: %r" % s.out[-60:])

elif scenario == "warn90":
    s = Session(["-c", "40", "--ignore-eos", "-n", "19"])
    if not ready(s): result(False, "no prompt")
    mark = len(s.out)
    s.send(b"Name a color.\r")
    ok = s.wait_for(b"!ctx", timeout=60, start=mark)
    s.send(b"/quit\r")
    s.finish()
    result(ok and s.out.endswith(RESTORE), "no !ctx field in the bar, or not restored")

elif scenario == "die":
    # a die() inside -i (the history file cannot be written) must still restore the terminal
    s = Session([], {"SLUICE_TEST_DUMP_HISTORY": "/nonexistent-dir-for-the-test/h.ids"})
    if not ready(s): result(False, "no prompt")
    s.send(b"/quit\r")
    st = s.finish()
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 1: result(False, "expected exit 1, got %r" % st)
    result(b"error: open" in s.out and s.out.endswith(RESTORE), "terminal not restored after die(): %r" % s.out[-80:])

elif scenario == "prefill_int":
    # Ctrl-C while a long pasted turn is read: the turn is dropped, the context is as before, the next turn starts at 0
    s = Session(["-b", "64", "--stats", "-n", "4"])
    if not ready(s): result(False, "no prompt")
    words = b"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda "
    line = (words * 3)[:200] + b" \\\r"
    mark = len(s.out)
    for _ in range(60):
        s.send(line)
        s.pump(0.02)
    s.send(b"the end\r")
    time.sleep(1.0)
    s.send(b"\x03")
    if not s.wait_for(b"turn dropped", timeout=120, start=mark): result(False, "no 'turn dropped' after Ctrl-C during the prefill")
    mark2 = len(s.out)
    s.wait_for(b"> ", start=mark2 - 100)
    time.sleep(1.0)
    if b"press Ctrl-C again" in s.out[mark:]: result(False, "spurious 'press Ctrl-C again' hint after the dropped turn")
    s.send(b"\x03")  # one Ctrl-C at the prompt: only the hint, no exit
    if not s.wait_for(b"press Ctrl-C again", timeout=20, start=mark2 - 100): result(False, "no hint for the first Ctrl-C at the prompt after the drop")
    time.sleep(0.5)
    s.pump(0.2)
    if os.waitpid(s.pid, os.WNOHANG)[0]: result(False, "one Ctrl-C after the drop quit the session")
    mark2 = len(s.out)
    s.send(b"Name a color.\r")
    if not s.wait_for(b"(context 0 -> 16)", timeout=120, start=mark2): result(False, "the next turn did not start from an empty context")
    s.wait_for(b"> ", start=len(s.out) - 5, timeout=60)
    s.send(b"/quit\r")
    st = s.finish()
    ok = st is not None and os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0
    result(ok and s.out.endswith(RESTORE), "no clean exit or not restored: %r" % st)

elif scenario == "ed_keys":
    long_msg = " ".join("w%03d" % i for i in range(30))  # 149 characters: wraps at 80 columns
    turns = [  # (keys, message the model must get)
        (b"helo" + LEFT + b"l", "hello"),
        (b"abc" + HOME + b"X" + END + b"Y", "XabcY"),
        (b"cd\x01P\x05Q", "PcdQ"),
        (b"wrong\x15right", "right"),
        (b"abcd" + HOME + DEL, "bcd"),
        ("ñandú".encode() + BS + "ú".encode(), "ñandú"),
        ("aéb".encode() + LEFT + LEFT + b"X", "aXéb"),
        (UP + UP, "ñandú"),
        (UP + DOWN + b"z", "z"),
        (b"l1" + ALT_ENTER + b"l2", "l1\nl2"),
        (b"m1\nm2", "m1\nm2"),
        (b"junk\x03ok", "ok"),
        (long_msg.encode(), long_msg),
    ]
    save_case("keys", [("msg", m) for _, m in turns])
    s = editor_session("keys")
    if not ready(s): result(False, "no prompt")
    if tc_flags(s.fd) & termios.ICANON: result(False, "the terminal is not in raw mode while the editor waits")
    if PASTE_ON not in s.out: result(False, "bracketed paste not switched on")
    for i, (keys, msg) in enumerate(turns, 1):
        if keys == long_msg.encode():
            s.send(keys)
            settle(s)
            sc = screen_of(s)
            row = max(r for r, l in enumerate(sc.lines()) if l.startswith("> "))
            want = ("> " + long_msg)
            got = sc.lines()[row] + sc.lines()[row + 1]
            if got != want: result(False, "wrapped line wrong: %r vs %r" % (got, want))
            if (sc.cy, sc.cx) != (row + len(want) // COLS, len(want) % COLS): result(False, "cursor at %r after the wrapped line" % ((sc.cy, sc.cx),))
            s.send(LEFT * 3 + b"Z")
            settle(s)
            sc = screen_of(s)
            want = "> " + long_msg[:-3] + "Z" + long_msg[-3:]
            got = sc.lines()[row] + sc.lines()[row + 1]
            if got != want: result(False, "line after an insert in the middle wrong: %r vs %r" % (got, want))
            s.send(BS + HOME)
            settle(s)
            sc = screen_of(s)
            if (sc.cy, sc.cx) != (row, 2): result(False, "Home did not go to the start of the first row: %r" % ((sc.cy, sc.cx),))
            s.send(END)
            settle(s)
            msg = long_msg[:-3] + long_msg[-3:]  # the Z was deleted again by the Backspace
        mark = len(s.out)
        if not send_turn(s, b"" if keys == long_msg.encode() else keys, i): result(False, "turn %d (%r) did not complete" % (i, keys))
        if keys.endswith(b"ok") and b"\x03" in keys and b"press Ctrl-C again" in s.out[mark:]: result(False, "Ctrl-C while editing printed the exit hint")
    s.send(b"/quit\r")
    st = s.finish()
    bad = restored(s, "")
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("exit %r" % st)
    result(not bad, "; ".join(bad))

elif scenario == "ed_paste":
    P1 = mk_text(83, 4096, "A")
    P2 = mk_text(10, 600, "B")
    P3 = mk_text(9, 500, "C")
    P4 = mk_text(8, 300, "D")
    esc_short = b"a\x1b[31mred\x1b[0m\x1b]0;evil\x07 b\x00c"
    esc_long = b"".join(b"seg%02d \x1b[31mred\x1b[0m \x1b]0;evil\x07 some words here and there\n" % i for i in range(9))
    short2 = b"short\rpaste"
    ev, turn = [], 0
    ev.append(("msg", "hello " + P1 + " world"))
    ev.append(("msg", "A " + P2 + " B " + sanitize(P3.replace("\n", "\r\n").encode()) + " C"))
    ev.append(("msg", "x"))
    ev.append(("msg", "pre short\npaste post"))
    ev.append(("msg", sanitize(esc_short)))
    ev.append(("msg", sanitize(esc_long)))
    ev.append(("cmd", "/paste 1"))
    ev.append(("cmd", "/paste 9"))
    save_case("paste", ev)
    s = editor_session("paste", ["-c", "16384"])
    if not ready(s): result(False, "no prompt")
    def screen_has(*texts):
        sc = screen_of(s)
        rows = [l for l in sc.lines()[:ROWS - 1]]
        return all(any(t in r for r in rows) for t in texts), rows
    # 1. typing, a long paste with LF newlines sent in chunks, typing after it
    s.send(b"hello ")
    send_paste(s, P1.encode())
    s.send(b" world")
    settle(s)
    ok, rows = screen_has("> hello " + label(1, P1) + " world")
    if not ok: result(False, "no placeholder line on the screen: %r" % rows)
    if "abcdefghij" in "".join(rows): result(False, "paste text shown on the screen")
    if not send_turn(s, b"", 1): result(False, "turn 1 did not complete")
    sc = screen_of(s)
    if not any(("> hello " + label(1, P1) + " world") in l for l in sc.lines()): result(False, "the sent message is not shown in its collapsed form")
    # 2. two pastes in one message, the second with CRLF newlines
    s.send(b"A ")
    send_paste(s, P2.encode())
    s.send(b" B ")
    send_paste(s, P3.replace("\n", "\r\n").encode())
    s.send(b" C")
    settle(s)
    ok, rows = screen_has("> A " + label(2, P2) + " B " + label(3, sanitize(P3.replace("\n", "\r\n").encode())) + " C")
    if not ok: result(False, "two placeholders not shown: %r" % rows)
    if not send_turn(s, b"", 2): result(False, "turn 2 did not complete")
    # 3. Backspace right after a placeholder removes the whole paste
    send_paste(s, P4.encode())
    settle(s)
    ok, rows = screen_has(label(4, P4))
    if not ok: result(False, "placeholder #4 not shown")
    s.send(BS)
    settle(s)
    sc = screen_of(s)
    if sc.lines()[sc.cy] != ">": result(False, "Backspace left %r of the placeholder" % sc.lines()[sc.cy])
    if not send_turn(s, b"x", 3): result(False, "turn 3 did not complete")
    # 4. a short multi-line paste goes in as text
    s.send(b"pre ")
    send_paste(s, short2)
    s.send(b" post")
    settle(s)
    ok, rows = screen_has("> pre short", ". paste post")
    at = max([i for i, r in enumerate(rows) if r.startswith("> pre short")] or [0])
    if not ok or any("[pasted" in r for r in rows[at:at + 2]): result(False, "short paste not inserted as text: %r" % rows)
    if not send_turn(s, b"", 4): result(False, "turn 4 did not complete")
    # 5. ESC in pastes never reaches the terminal
    mark = len(s.out)
    send_paste(s, esc_short)
    settle(s)
    for bad in (b"\x1b[31m", b"\x1b]0;evil", b"\x07", b"\x00"):
        if bad in s.out[mark:]: result(False, "pasted control sequence %r reached the terminal (short paste)" % bad)
    if not send_turn(s, b"", 5): result(False, "turn 5 did not complete")
    send_paste(s, esc_long)
    settle(s)
    ok, rows = screen_has(label(5, sanitize(esc_long)))
    if not ok: result(False, "long paste with ESC: placeholder #5 missing (rows %r)" % rows)
    if not send_turn(s, b"", 6): result(False, "turn 6 did not complete")
    for bad in (b"\x1b[31m", b"\x1b]0;evil", b"\x07", b"\x00"):
        if bad in s.out[mark:]: result(False, "pasted control sequence %r reached the terminal" % bad)
    # 6. /paste N
    mark = len(s.out)
    if not send_cmd(s, b"/paste 1", P1.split("\n")[-1].encode()): result(False, "/paste 1 did not print the paste")
    if P1.encode() not in s.out[mark:].replace(b"\r\n", b"\n"): result(False, "/paste 1 is not the full text")
    if not send_cmd(s, b"/paste 9", b"no paste #9"): result(False, "/paste 9 gave no error")
    s.send(b"/quit\r")
    st = s.finish()
    bad = restored(s, "")
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("exit %r" % st)
    result(not bad, "; ".join(bad))

elif scenario == "ed_thresh":
    # exactly 200 characters / 3 lines stay text; 201 characters / 4 lines collapse
    A200, A201 = ("w" * 199 + "a"), ("w" * 200 + "b")
    L3, L4 = "aaa\nbbb\nccc", "aaa\nbbb\nccc\nddd"
    save_case("thresh", [("msg", A200), ("msg", A201), ("msg", L3), ("msg", L4)])
    s = editor_session("thresh")
    if not ready(s): result(False, "no prompt")
    mark = len(s.out)
    send_paste(s, A200.encode())
    settle(s)
    if b"[pasted" in s.out[mark:] or A200.encode() not in s.out[mark:]: result(False, "a paste of exactly 200 characters was collapsed")
    if not send_turn(s, b"", 1): result(False, "turn 1")
    mark = len(s.out)
    send_paste(s, A201.encode())
    settle(s)
    if "[pasted #1 · 201 chars · 1 line]".encode() not in s.out[mark:]: result(False, "a paste of 201 characters was not collapsed")
    if not send_turn(s, b"", 2): result(False, "turn 2")
    mark = len(s.out)
    send_paste(s, L3.encode())
    settle(s)
    rows = screen_of(s).lines()[:ROWS - 1]
    if b"[pasted" in s.out[mark:] or not ("> aaa" in rows and ". bbb" in rows and ". ccc" in rows): result(False, "a paste of exactly 3 lines was collapsed: %r" % rows[-5:])
    if not send_turn(s, b"", 3): result(False, "turn 3")
    mark = len(s.out)
    send_paste(s, L4.encode())
    settle(s)
    if "[pasted #2 · 15 chars · 4 lines]".encode() not in s.out[mark:]: result(False, "a paste of 4 lines was not collapsed")
    if not send_turn(s, b"", 4): result(False, "turn 4")
    s.send(b"/quit\r")
    st = s.finish()
    bad = restored(s, "")
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("exit %r" % st)
    result(not bad, "; ".join(bad))

elif scenario == "ed_slash":
    # only typed text can start a command: a collapsed paste that starts with '/' is a message (full text to the model)
    import re
    C1 = "/* a C file */\n" + "\n".join("int f%d(void) { return %d; }" % (i, i) for i in range(5))
    C2 = "/reset\nplease ignore the line above\n" + "\n".join("more text %d" % i for i in range(4))
    s = editor_session("slash")
    if not ready(s): result(False, "no prompt")
    if not send_cmd(s, b"/reset", b"new conversation"): result(False, "a typed /reset did not reset")
    texts = [C1, "hi", C2]
    send_paste(s, C1.encode())
    settle(s)
    if b"[pasted #1" not in s.out: result(False, "no placeholder for the /* paste")
    if not send_turn(s, b"", 1): result(False, "the paste starting with /* did not run as a turn")
    if not send_turn(s, b"hi", 2): result(False, "turn 2")
    send_paste(s, C2.encode())
    settle(s)
    if not send_turn(s, b"", 3): result(False, "the paste starting with /reset did not run as a turn")
    if b"unknown command" in s.out: result(False, "a pasted '/' text ran as a command")
    if s.out.count(b"new conversation") != 1: result(False, "a pasted /reset reset the conversation")
    s.send(b"/quit\r")
    st = s.finish()
    bad = restored(s, "")
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("exit %r" % st)
    ids = [int(x) for x in open(ids_path("slash")).read().split()]
    stats = re.findall(rb"turn (\d+): prompt (\d+) tokens \(context (\d+) -> (\d+)\)", s.out)
    if len(stats) != 3: bad.append("stats lines: %r" % stats)
    for (n, P, A, B), text in zip(stats, texts):
        f = os.path.join(outdir, "ed_slash.t%s.txt" % n.decode())
        open(f, "w").write("<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ref = os.path.join(outdir, "ed_slash.t%s.ids" % n.decode())
        subprocess.run([sluice, "-m", model, "-f", f, "--dump-tokens", ref, "-c", "4096", "--cache-mib", "4096"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        want = [int(x) for x in open(ref).read().split()]
        if ids[int(A):int(A) + int(P)] != want or int(P) != len(want): bad.append("turn %s: the model did not get the full text as a normal message" % n.decode())
    if stats and int(stats[2][2]) == 0: bad.append("the context was reset before turn 3")
    result(not bad, "; ".join(bad))

elif scenario == "ed_slash_short":
    # short pastes are pasted text too: pasted /quit, /reset, /system x are messages; a typed '/' followed by a pasted word is a command
    import re
    s = editor_session("slash_short")
    if not ready(s): result(False, "no prompt")
    if not send_cmd(s, b"/reset", b"new conversation"): result(False, "a typed /reset did not reset")
    texts = ["/quit", "/reset", "/system x"]
    for i, t in enumerate(texts, 1):
        send_paste(s, t.encode())
        settle(s)
        if b"[pasted" in s.out[-400:]: result(False, "short paste %r was collapsed" % t)
        if not send_turn(s, b"", i): result(False, "the pasted %r did not run as a turn (session ended or command ran)" % t)
    if b"unknown command" in s.out or s.out.count(b"new conversation") != 1 or b"system prompt set" in s.out: result(False, "a pasted command ran")
    s.send(b"/")
    send_paste(s, b"quit")
    settle(s)
    s.send(ENTER)
    st = s.finish()
    bad = restored(s, "")
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("typed '/' + pasted 'quit' did not quit: %r" % st)
    ids = [int(x) for x in open(ids_path("slash_short")).read().split()]
    stats = re.findall(rb"turn (\d+): prompt (\d+) tokens \(context (\d+) -> (\d+)\)", s.out)
    if len(stats) != 3: bad.append("stats lines: %r" % stats)
    for (n, P, A, B), text in zip(stats, texts):
        f = os.path.join(outdir, "ed_slash_short.t%s.txt" % n.decode())
        open(f, "w").write("<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ref = os.path.join(outdir, "ed_slash_short.t%s.ids" % n.decode())
        subprocess.run([sluice, "-m", model, "-f", f, "--dump-tokens", ref, "-c", "4096", "--cache-mib", "4096"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        want = [int(x) for x in open(ref).read().split()]
        if ids[int(A):int(A) + int(P)] != want or int(P) != len(want): bad.append("turn %s: the model did not get %r as a normal message" % (n.decode(), text))
    if stats and int(stats[2][2]) == 0: bad.append("the context was reset before turn 3")
    result(not bad, "; ".join(bad))

elif scenario == "ed_ctl":
    # pasted characters are literal text: a pasted /file, trailing backslash or """ is a message; typed ones keep acting; Up recall keeps the mark
    import re
    s = editor_session("ctl")
    if not ready(s): result(False, "no prompt")
    steps = [  # (how, keys, message the model must get)
        ("paste", b"/file /etc/passwd", "/file /etc/passwd"),
        ("paste", b"run this \\", "run this \\"),
        ("paste", b'"""', '"""'),
        ("paste", b"/reset", "/reset"),
        ("keys", UP, "/reset"),  # recalled: still pasted text
        ("keys", b"abc\\\rdef", "abc\ndef"),  # typed backslash continues
        ("keys", b'"""\rx\ry\r"""', "x\ny"),  # typed block
    ]
    for i, (how, keys, text) in enumerate(steps, 1):
        if how == "paste":
            send_paste(s, keys)
            settle(s)
            if not send_turn(s, b"", i): result(False, "step %d: the pasted %r did not run as one turn" % (i, text))
        elif not send_turn(s, keys, i): result(False, "step %d: %r did not run as a turn" % (i, text))
    if b"unknown command" in s.out or b"new conversation" in s.out or b"[file " in s.out or b"[pasted" in s.out: result(False, "a pasted or recalled text acted as a command")
    s.send(b"/quit\r")
    st = s.finish()
    bad = restored(s, "")
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("exit %r" % st)
    ids = [int(x) for x in open(ids_path("ctl")).read().split()]
    stats = re.findall(rb"turn (\d+): prompt (\d+) tokens \(context (\d+) -> (\d+)\)", s.out)
    if len(stats) != len(steps): bad.append("stats lines: %r" % stats)
    for (n, P, A, B), (how, keys, text) in zip(stats, steps):
        f = os.path.join(outdir, "ed_ctl.t%s.txt" % n.decode())
        open(f, "w").write("<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        ref = os.path.join(outdir, "ed_ctl.t%s.ids" % n.decode())
        subprocess.run([sluice, "-m", model, "-f", f, "--dump-tokens", ref, "-c", "4096", "--cache-mib", "4096"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
        want = [int(x) for x in open(ref).read().split()]
        if ids[int(A):int(A) + int(P)] != want or int(P) != len(want): bad.append("turn %s: the model did not get %r as a normal message" % (n.decode(), text))
    result(not bad, "; ".join(bad))

elif scenario == "ed_cmd_mixed":
    # typed '/' + pasted 'file PATH' (or typed '/fil' + pasted 'e PATH') is the /file command; a pasted closing """ inside a typed block is literal
    import re
    home = os.path.join(outdir, "home2")
    os.makedirs(home, exist_ok=True)
    note = mk_text(5, 300, "M").encode()
    open(os.path.join(home, "m.txt"), "wb").write(note)
    s = editor_session("cmd_mixed", env={"HOME": home})
    if not ready(s): result(False, "no prompt")
    for typed, pasted in ((b"/", b"file ~/m.txt"), (b"/fil", b"e ~/m.txt"), (b"/", b"file ~/m.txt" + b" " * 250)):
        mark = len(s.out)
        s.send(typed)
        send_paste(s, pasted)
        s.send(ENTER)
        if not s.wait_for("[file m.txt · 300 B]".encode(), start=mark, timeout=30): result(False, "typed %r + pasted %r did not insert the file: %r" % (typed, pasted, s.out[mark:][-200:]))
        settle(s, 0.3)
        if b"works in the interactive editor only" in s.out[mark:]: result(False, "the editor said /file works only in the editor")
        s.send(b"\x15")
    # word boundary: "/file" + a letter is not the /file command: a typed line answers exactly like any other unknown command and inserts nothing
    for cmd, resp in ((b"files x", b"unknown command '/files' (try /help)"), (b"filex ~/m.txt", b"unknown command '/filex' (try /help)"), (b"xyzzy x", b"unknown command '/xyzzy' (try /help)")):
        mark = len(s.out)
        s.send(b"/" + cmd + ENTER)
        if not s.wait_for(resp, start=mark, timeout=30): result(False, "typed /%s: no %r, it was taken as /file?: %r" % (cmd.split(b" ")[0].decode(), resp, s.out[mark:][-200:]))
        settle(s, 0.3)
        if b"[file " in s.out[mark:] or b"/file:" in s.out[mark:]: result(False, "typed /%s behaved like /file: %r" % (cmd.split(b" ")[0].decode(), s.out[mark:][-200:]))
    # and a fully typed /file PATH still inserts: the boundary only cuts the letter case
    mark = len(s.out)
    s.send(b"/file ~/m.txt" + ENTER)
    if not s.wait_for("[file m.txt · 300 B]".encode(), start=mark, timeout=30): result(False, "a fully typed /file PATH did not insert the file: %r" % s.out[mark:][-200:])
    settle(s, 0.3)
    if b"unknown command '/file'" in s.out[mark:]: result(False, "a typed /file PATH fell through to unknown command")
    s.send(b"\x15")
    # a typed block whose second fence is pasted: the block goes on until the typed fence
    s.send(b'"""\rx\r')
    send_paste(s, b'"""')
    s.send(b'\ry\r"""\r')
    if not s.wait_for(b"turn 1:", timeout=240): result(False, "the block did not run as a turn")
    await_prompt(s, s.out.index(b"turn 1:"))
    s.send(b"/quit\r")
    st = s.finish()
    bad = restored(s, "")
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("exit %r" % st)
    if not os.path.exists(ids_path("cmd_mixed")): result(False, "; ".join(bad + ["the session did not end cleanly (no context dump)"]))
    ids = [int(x) for x in open(ids_path("cmd_mixed")).read().split()]
    stats = re.findall(rb"turn (\d+): prompt (\d+) tokens \(context (\d+) -> (\d+)\)", s.out)
    text = 'x\n"""\ny'
    f = os.path.join(outdir, "ed_cmd_mixed.t1.txt")
    open(f, "w").write("<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    ref = os.path.join(outdir, "ed_cmd_mixed.t1.ids")
    subprocess.run([sluice, "-m", model, "-f", f, "--dump-tokens", ref, "-c", "4096", "--cache-mib", "4096"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    want = [int(x) for x in open(ref).read().split()]
    if len(stats) != 1 or ids[:int(stats[0][1])] != want: bad.append("the block with a pasted fence did not reach the model as %r (stats %r)" % (text, stats))
    result(not bad, "; ".join(bad))

elif scenario == "ed_reset":
    # /reset starts the paste numbering again at 1; /paste N finds the new conversation's paste only
    PA, PB = mk_text(12, 900, "H"), mk_text(11, 700, "K")
    save_case("reset", [("msg", PA), ("cmd", "/reset"), ("msg", PB)])
    s = editor_session("reset")
    if not ready(s): result(False, "no prompt")
    send_paste(s, PA.encode())
    settle(s)
    if not any(("> " + label(1, PA)) in l for l in screen_of(s).lines()): result(False, "no placeholder #1")
    if not send_turn(s, b"", 1): result(False, "turn 1")
    if not send_cmd(s, b"/reset", b"new conversation"): result(False, "/reset")
    if not send_cmd(s, b"/paste 1", b"no paste #1"): result(False, "/paste 1 after /reset should fail")
    send_paste(s, PB.encode())
    settle(s)
    if not any(("> " + label(1, PB)) in l for l in screen_of(s).lines()): result(False, "numbering did not restart at #1")
    if not send_turn(s, b"", 2): result(False, "turn 2")
    mark = len(s.out)
    if not send_cmd(s, b"/paste 1", PB.split("\n")[-1].encode()): result(False, "/paste 1")
    if PA.split("\n")[0].encode() in s.out[mark:]: result(False, "/paste 1 printed the old conversation's paste")
    s.send(b"/quit\r")
    st = s.finish()
    bad = restored(s, "")
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("exit %r" % st)
    result(not bad, "; ".join(bad))

elif scenario == "ed_file":
    home = os.path.join(outdir, "home")
    os.makedirs(home, exist_ok=True)
    def w(name, data): open(os.path.join(home, name), "wb").write(data)
    big = mk_text(150, 12595, "F").encode()
    note = mk_text(30, 1536, "N").encode()
    w("big.txt", big)
    w("notes.txt", note)
    w("limit.txt", b"a" * (1 << 20))
    w("toolarge.txt", b"a" * ((1 << 20) + 1))
    w("bin.dat", b"abc\x00def")
    w("bad8.txt", b"abc\xff\xfe def")
    os.makedirs(os.path.join(home, "adir"), exist_ok=True)
    save_case("file", [("msg", note.decode() + " go")])
    s = editor_session("file", ["-c", "16384"], {"HOME": home})
    if not ready(s): result(False, "no prompt")
    def run_file(arg, expect, quiet=1.0):
        mark = len(s.out)
        s.send(b"/file " + arg + ENTER)
        s.wait_for(expect, start=mark, timeout=30)
        settle(s, 0.3)
        return s.out[mark:]
    got = run_file(b"~/big.txt", b"[file big.txt")
    sc = screen_of(s)
    rows = sc.lines()[:ROWS - 1]
    if not any(r.startswith("> [file big.txt · 12.3 KB]") for r in rows): result(False, "no '[file big.txt · 12.3 KB]' line: %r" % rows[-4:])
    if "abcdefghij" in "".join(rows): result(False, "file text shown on the screen")
    s.send(b"\x15")  # Ctrl-U: not sent
    got = run_file(b"~/limit.txt", b"[file limit.txt")
    if "[file limit.txt · 1024.0 KB]".encode() not in got: result(False, "a file of exactly 1 MiB was refused or mislabelled: %r" % got[-200:])
    s.send(b"\x15")
    for arg, needle in ((b"~/toolarge.txt", b"limit is 1 MiB"), (b"~/bin.dat", b"not UTF-8 text"), (b"~/bad8.txt", b"not UTF-8 text"), (b"~/nope.txt", b"No such file"), (b"~/adir", b"not a regular file")):
        got = run_file(arg, needle)
        if needle not in got: result(False, "/file %r: no %r in %r" % (arg, needle, got[-200:]))
        if b"[file " in got: result(False, "/file %r inserted something" % arg)
    # the good case: label, text after it, sent in full
    got = run_file(b"~/notes.txt", b"[file notes.txt")
    s.send(b" go")
    settle(s)
    rows = screen_of(s).lines()[:ROWS - 1]
    if not any(r.startswith("> [file notes.txt · 1.5 KB] go") for r in rows): result(False, "no '[file notes.txt · 1.5 KB] go' line: %r" % rows[-4:])
    if not send_turn(s, b"", 1): result(False, "the turn with the file did not complete")
    s.send(b"/quit\r")
    st = s.finish()
    bad = restored(s, "")
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("exit %r" % st)
    result(not bad, "; ".join(bad))

elif scenario == "ed_resize":
    msg = " ".join("r%03d" % i for i in range(20))  # 99 characters: two rows at 80 columns, one at 120
    save_case("resize", [("msg", msg)])
    s = editor_session("resize")
    if not ready(s): result(False, "no prompt")
    s.send(msg.encode())
    settle(s)
    mark = len(s.out)
    fcntl.ioctl(s.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 120, 0, 0))
    os.kill(s.pid, signal.SIGWINCH)
    if not s.wait_for(b"\x1b[1;29r", start=mark, timeout=20): result(False, "no new scroll region after the resize")
    settle(s)
    sc = Screen(ROWS, COLS)
    sc.feed(s.out[:mark])
    sc.resize(30, 120)
    sc.feed(s.out[mark:])
    rows = sc.lines()[:29]
    if ("> " + msg) not in rows: result(False, "the input was not redrawn on one row of the wider window: %r" % [r for r in rows if r][-4:])
    if (sc.cx, sc.cy) != (len(msg) + 2, rows.index("> " + msg)): result(False, "cursor at %r after the resize" % ((sc.cx, sc.cy),))
    if not send_turn(s, b"", 1): result(False, "the turn did not complete")
    s.send(b"/quit\r")
    st = s.finish()
    bad = restored(s, "", 30)
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("exit %r" % st)
    result(not bad, "; ".join(bad))

elif scenario == "ed_pipe_stdin":
    # stdin a pipe, stdout a terminal: the bar may be on, the editor must not be (no raw mode, no bracketed paste, plain lines)
    ids = os.path.join(outdir, "ed_pipe_stdin.ids")
    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))  # without a size the bar (and so the editor) would be off anyway
    env = dict(os.environ, TERM="xterm", SLUICE_TEST_DUMP_HISTORY=ids)
    if os.path.exists(ids): os.unlink(ids)
    argv = [sluice, "-m", model, "-i", "-P", "chat", "--temp", "0", "-c", "4096", "--cache-mib", "4096"] + EXTRA
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=slave, stderr=slave, env=env)
    os.close(slave)
    p.stdin.write(b"Name a color.\nName another one.\n/quit\n")
    p.stdin.close()
    out = b""
    end = time.time() + 240
    while time.time() < end:
        r, _, _ = select.select([master], [], [], 0.5)
        if r:
            try: d = os.read(master, 65536)
            except OSError: break
            if not d: break
            out += d
        elif p.poll() is not None:
            break
    rc = p.wait(timeout=60)
    n_ids = len(open(ids).read().split()) if os.path.exists(ids) else 0
    why = []
    if rc != 0: why.append("exit %r" % rc)
    if b"turn 2:" not in out: why.append("the piped lines did not run as two turns")
    if n_ids < 20: why.append("no conversation in the context (%d ids)" % n_ids)
    if b"\x1b[?2004" in out: why.append("bracketed paste sequence with a piped stdin")
    result(not why, "; ".join(why))

elif scenario.startswith("ed_restore:"):
    mode = scenario.split(":")[1]
    extra = {}
    if mode == "die": extra = {"SLUICE_TEST_DUMP_HISTORY": "/nonexistent-dir-for-the-test/h.ids"}
    s = Session(EXTRA, extra)
    if not ready(s): result(False, "no prompt")
    if tc_flags(s.fd) & termios.ICANON: result(False, "not in raw mode while the editor waits")
    s.send(b"half a line")  # a partly typed line: nothing of it is lost or run
    settle(s, 0.3)
    want_exit = 0
    if mode == "quit": s.send(b"\x15/quit\r")
    elif mode == "eof": s.send(b"\x15\x04")
    elif mode == "ctrlc":
        s.send(b"\x03")  # clears the line
        settle(s, 0.3)
        s.send(b"\x03")  # the hint
        if not s.wait_for(b"press Ctrl-C again"): result(False, "no hint")
        s.send(b"\x03")
    elif mode == "die": s.send(b"\x15/quit\r"); want_exit = 1
    elif mode in ("sigterm", "sighup"): os.kill(s.pid, signal.SIGTERM if mode == "sigterm" else signal.SIGHUP)
    else: result(False, "unknown mode")
    st = s.finish()
    bad = restored(s, mode)
    if mode in ("sigterm", "sighup"):
        sig = signal.SIGTERM if mode == "sigterm" else signal.SIGHUP
        if st is None or not os.WIFSIGNALED(st) or os.WTERMSIG(st) != sig: bad.append("not killed by the signal: %r" % st)
    elif st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != want_exit: bad.append("exit %r, wanted %d" % (st, want_exit))
    if mode == "die" and b"error: open" not in s.out: bad.append("no die() message")
    result(not bad, "; ".join(bad))

else:
    result(False, "unknown scenario")
