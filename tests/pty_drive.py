"""Drives `sluice -i` under a pseudo-terminal for tests/test_interactive.sh.
Usage: python3 -I tests/pty_drive.py SCENARIO SLUICE MODEL OUTDIR
Scenarios of the full-screen interface (--tui, the driver starts it instead of -i): tui_dumb, tui_layout, tui_restore:MODE (quit eof ctrlc sigterm sighup segv die), tui_winch, tui_input, tui_scroll, tui_esc, tui_gap, tui_never, tui_keyc0:PREFIX and ed_keyc0:PREFIX (prefix esc, ss3, csi: abc in the box, the prefix, Ctrl-C 20 ms later clears the box on the first press; --tui and -i), tui_paste_cross, tui_ctrlc_drop, tui_ctrlc_keep, tui_equal and tui_equal:think. U2 (a reply fed from a file by the test hook /feed): tui_md, tui_md_stream, tui_think, tui_typed, tui_chips, tui_panels, tui_keyhelp, tui_mouse, tui_stderr, tui_tools:off/auto/ask and ed_tools:auto/ask (/tool and the approval prompt), tui_leak:ctrlc and :sigint (the box after a stale half sequence), tui_smallpanel, tui_reset:cmd and :ctrlr (the pane after a new conversation), tui_utf8 (one-byte pieces), tui_stderr:burst, tui_pollgap (a measurement).
Scenarios: ed_keys, ed_paste, ed_thresh, ed_slash, ed_slash_short, ed_ctl, ed_cmd_mixed, ed_reset, ed_file, ed_resize, ed_pipe_stdin, ed_restore:MODE (quit eof ctrlc sigterm sighup die), ed_width, ed_width_cjk, ed_width_vs_nl, ed_restore_two, bar, sigint_reply, sigint_coder, sigint_prompt, sigterm, sighup, status_off, dumb, winch, warn90, die, prefill_int. Prints "name: PASS" or "name: FAIL (why)"; exit 0 when it passed."""
import codecs, fcntl, os, pty, select, signal, struct, subprocess, sys, termios, time

scenario, sluice, model, outdir = sys.argv[1:5]
ROWS, COLS = 24, 80
FLAG = "--tui" if scenario.startswith("tui") else "-i"
MODEL_ARG = "/nonexistent.gguf" if scenario == "tui_dumb" else model
SESSIONS = []
SET_REGION = b"\x1b[1;%dr" % (ROWS - 1)
RESTORE = b"\x1b[0m\x1b[r\x1b[%d;1H\x1b[2K" % ROWS


def spawn(extra, env_extra=None):
    env = dict(os.environ, TERM="xterm", SLUICE_PROFILE_DIR=os.environ.get("SLUICE_PROFILE_DIR", ""))
    if not env["SLUICE_PROFILE_DIR"]:
        del env["SLUICE_PROFILE_DIR"]
    env.update(env_extra or {})
    argv = [sluice, "-m", MODEL_ARG, FLAG, "-P", "chat", "--temp", "0", "-c", "4096", "--cache-mib", "4096"] + ([] if "--tools" in extra else ["--tools", "off"]) + extra
    if scenario == "tui_config":  # no -m, -P, -c, --cache-mib, --tools: all of it comes from the config file
        argv = [sluice, FLAG, "--config", os.path.join(outdir, "tui.conf")] + extra
    pid, fd = pty.fork()
    if pid == 0:
        fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
        os.execve(sluice, argv, env)
    return pid, fd


class Session:
    def __init__(self, extra, env_extra=None):
        self.pid, self.fd = spawn(extra, env_extra)
        SESSIONS.append(self)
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
    for t in SESSIONS:  # a failed scenario leaves no sluice behind
        try:
            if os.waitpid(t.pid, os.WNOHANG) == (0, 0):
                os.kill(t.pid, signal.SIGKILL)
                os.waitpid(t.pid, 0)
        except (ChildProcessError, ProcessLookupError):
            pass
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
        self.at = [[0] * cols for _ in range(rows)]  # the SGR state of each cell: bold 1, italic 2, reverse 4, dim 8, cyan 16
        self.sg = 0
        self.cx = self.cy = 0
        self.pend = False
        self.top, self.bot = 0, rows - 1
        self.saved = (0, 0)
        self.dec = codecs.getincrementaldecoder("utf-8")("ignore")
        self.st, self.par = 0, ""

    def resize(self, rows, cols):
        self.g = [(r + [" "] * cols)[:cols] for r in self.g][:rows] + [[" "] * cols for _ in range(max(0, rows - len(self.g)))]
        self.at = [(r + [0] * cols)[:cols] for r in self.at][:rows] + [[0] * cols for _ in range(max(0, rows - len(self.at)))]
        self.rows, self.cols, self.top, self.bot = rows, cols, 0, rows - 1
        self.cx, self.cy = min(self.cx, cols - 1), min(self.cy, rows - 1)

    def lf(self):
        if self.cy == self.bot:
            del self.g[self.top]
            self.g.insert(self.bot, [" "] * self.cols)
            del self.at[self.top]
            self.at.insert(self.bot, [0] * self.cols)
        elif self.cy < self.rows - 1:
            self.cy += 1

    def put(self, ch):
        if self.pend:
            self.cx = 0
            self.lf()
            self.pend = False
        self.g[self.cy][self.cx] = ch
        self.at[self.cy][self.cx] = self.sg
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
        if f == "m":
            for x in ([int(v) if v else 0 for v in par.split(";")] if par else [0]):
                if x == 0: self.sg = 0
                elif x == 1: self.sg |= 1
                elif x == 2: self.sg |= 8
                elif x == 3: self.sg |= 2
                elif x == 7: self.sg |= 4
                elif x == 22: self.sg &= ~(1 | 8)
                elif x == 36: self.sg |= 16
                elif x == 39: self.sg &= ~16
            return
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
            for i in range(lo, hi): self.g[self.cy][i] = " "; self.at[self.cy][i] = 0
        elif f == "J":
            k = a[0] if a else 0
            rows = range(self.cy, self.rows) if k == 0 else range(self.rows)
            for r in rows:
                for i in range(self.cols):
                    if not (k == 0 and r == self.cy and i < self.cx): self.g[r][i] = " "; self.at[r][i] = 0
        elif f == "r":
            self.top, self.bot = (a[0] - 1, a[1] - 1) if len(a) >= 2 else (0, self.rows - 1)
            self.cx = self.cy = 0

    def lines(self):
        return ["".join(r).rstrip() for r in self.g]

    def attrs(self, y, x0, x1):
        return set(self.at[y][x0:x1])


def screen_of(s, rows=ROWS, cols=COLS):
    sc = Screen(rows, cols)
    sc.feed(s.out)
    return sc


def wait_stable(read, interval=0.5, timeout=60, s=None):
    """The one wait-until-stable of the pty tests: calls read() (a value: VmLck, a token count, the length of the output, a screen row) until it returns the same value over
    `interval` seconds; returns that value, or None when `timeout` passes first. With a session, its output is read in the meantime. A test that reads a value after a change
    (a release, a regrow, a reply, a redraw) reads it through this, not after a fixed sleep: the first reading after the change may come while it is still going on."""
    end = time.time() + timeout
    v = read()
    t = time.time()
    while time.time() < end:
        if s is not None: s.pump(0.1)
        else: time.sleep(0.1)
        w = read()
        if w != v:
            v, t = w, time.time()
        elif time.time() - t >= interval:
            return v
    return None


def drain(s, seconds):
    """Reads the session's output for `seconds`."""
    end = time.time() + seconds
    while time.time() < end: s.pump(0.05)


def settle(s, quiet=0.4, timeout=20):
    wait_stable(lambda: len(s.out), quiet, timeout, s)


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

elif scenario in ("status_off", "dumb", "status_cfg", "status_cfg_flag"):
    # status_cfg: `status = off` in the config file switches the bar off like --status off; status_cfg_flag: --status on beats the config
    cfgpath = os.path.join(outdir, "status.conf")
    open(cfgpath, "w").write("status = off\n")
    extra = ["-n", "4"] + (["--status", "off"] if scenario == "status_off" else ["--config", cfgpath] + (["--status", "on"] if scenario == "status_cfg_flag" else []) if scenario.startswith("status_cfg") else [])
    s = Session(extra, {"TERM": "dumb"} if scenario == "dumb" else None)
    if not s.wait_for(b"/help lists") or not s.wait_for(b"> "): result(False, "no prompt")
    s.send(b"Say hi.\r")
    s.wait_for(b"> ", start=len(s.out) + 1, timeout=60)
    time.sleep(3)
    s.send(b"/quit\r")
    st = s.finish()
    if st is None or not os.WIFEXITED(st): result(False, "no clean exit")
    if scenario == "status_cfg_flag":
        result(SET_REGION in s.out, "--status on did not beat the config's status = off: no status bar")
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

elif scenario == "ed_width":
    # U1a: a ZWJ sequence is one 2-cell cluster. The editor ends a redraw with ESC [ N G (cursor to column N): prompt 2 + one cluster 2 = column 5.
    import re
    def last_col(buf): return int(re.findall(rb"\x1b\[(\d+)G", buf)[-1])
    s = Session(EXTRA)
    if not ready(s): result(False, "no prompt")
    bad = []
    mark = len(s.out)
    s.send("\U0001F468\u200d\U0001F469".encode())  # man ZWJ woman
    settle(s, 0.3)
    if last_col(s.out[mark:]) != 5: bad.append("family cluster put the cursor at column %d, wanted 5" % last_col(s.out[mark:]))
    mark = len(s.out)
    s.send("\u65e5".encode())  # a wide character after it: 2 more cells
    settle(s, 0.3)
    if last_col(s.out[mark:]) != 7: bad.append("after a wide character the cursor is at column %d, wanted 7" % last_col(s.out[mark:]))
    mark = len(s.out)
    s.send(BS)  # deletes the wide character: back at the end of the cluster
    settle(s, 0.3)
    if last_col(s.out[mark:]) != 5: bad.append("cursor at column %d after deleting the wide character, wanted 5" % last_col(s.out[mark:]))
    s.send(b"\x15/quit\r")
    st = s.finish()
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("exit %r" % st)
    result(not bad, "; ".join(bad))

elif scenario == "ed_width_cjk":
    # U1a round 2: a ZWJ joins only emoji. "a" ZWJ <wide CJK character> keeps the wide character's 2 cells (as at b8ed2e2): prompt 2 + 1 + 0 + 2 = column 6 (CHA 6).
    # An emoji ZWJ <CJK> and a CJK ZWJ <emoji> do not join either.
    import re
    def last_col(buf): return int(re.findall(rb"\x1b\[(\d+)G", buf)[-1])
    s = Session(EXTRA)
    if not ready(s): result(False, "no prompt")
    bad = []
    for text, want in (("a\u200d\u65e5", 6),):
        mark = len(s.out)
        s.send(text.encode())
        settle(s, 0.3)
        if last_col(s.out[mark:]) != want: bad.append("%r: cursor at column %d, wanted %d" % (text, last_col(s.out[mark:]), want))
        s.send(b"\x15")
        settle(s, 0.3)
    for text, want in (("\U0001F468\u200d\u65e5", 7), ("\u65e5\u200d\U0001F469", 7)):  # 2 + 2 + 0 + 2 = 6, CHA 7
        mark = len(s.out)
        s.send(text.encode())
        settle(s, 0.3)
        if last_col(s.out[mark:]) != want: bad.append("%r: cursor at column %d, wanted %d" % (text, last_col(s.out[mark:]), want))
        s.send(b"\x15")
        settle(s, 0.3)
    s.send(b"/quit\r")
    st = s.finish()
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("exit %r" % st)
    result(not bad, "; ".join(bad))

elif scenario == "ed_width_vs_nl":
    # U1a round 3. A variation selector between the emoji and the joiner is transparent: U+1F3F3 U+FE0F U+200D U+1F308 is one 2-cell cluster (prompt 2 + 2 = CHA 5).
    # The cluster state ends at a newline: emoji ZWJ Ctrl-J emoji puts the cursor at CHA 5 on the second row (". " 2 + 2), as at b8ed2e2.
    import re
    def last_col(buf): return int(re.findall(rb"\x1b\[(\d+)G", buf)[-1])
    s = Session(EXTRA)
    if not ready(s): result(False, "no prompt")
    bad = []
    for name, keys, want in (("rainbow flag", "\U0001F3F3\ufe0f\u200d\U0001F308".encode(), 5), ("family with VS", "\U0001F468\ufe0f\u200d\U0001F469".encode(), 5),
                             ("emoji ZWJ newline emoji", "\U0001F468\u200d".encode() + b"\n" + "\U0001F469".encode(), 5)):
        mark = len(s.out)
        s.send(keys)
        settle(s, 0.3)
        if last_col(s.out[mark:]) != want: bad.append("%s: cursor at column %d, wanted %d" % (name, last_col(s.out[mark:]), want))
        s.send(b"\x15")
        settle(s, 0.3)
    s.send(b"/quit\r")
    st = s.finish()
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 0: bad.append("exit %r" % st)
    result(not bad, "; ".join(bad))

elif scenario == "ed_restore_two":
    # U1a: two restores registered with term.c (the test's marker and the bar's scroll region) both run on SIGTERM, in registration order, before the re-raise.
    s = Session(EXTRA, {"SLUICE_TEST_EXTRA_RESTORE": "1"})
    if not ready(s): result(False, "no prompt")
    marker = b"\x1b]0;extra-restore\x07"
    os.kill(s.pid, signal.SIGTERM)
    st = s.finish()
    bad = restored(s, "sigterm")
    if s.out.count(marker) != 1: bad.append("the second restore ran %d times, wanted 1" % s.out.count(marker))
    elif s.out.rfind(RESTORE) < s.out.rfind(marker): bad.append("the restores ran out of order")
    if st is None or not os.WIFSIGNALED(st) or os.WTERMSIG(st) != signal.SIGTERM: bad.append("not killed by SIGTERM: %r" % st)
    result(not bad, "; ".join(bad))

# ---- the full-screen interface (--tui). Its frames place every row with an absolute cursor move, so the Screen above shows what the user sees.
LEAVE = b"\x1b[0m\x1b[?25h\x1b[?1049l"  # --tui-mouse off
LEAVE_MOUSE = b"\x1b[0m\x1b[?25h\x1b[?1006l\x1b[?1000l\x1b[?1049l"  # the default: mouse reporting on, switched off first
ALT_ON = b"\x1b[?1049h"
PGUP, PGDN = b"\x1b[5~", b"\x1b[6~"
BAR_ROW, BOX_ROW, RULE_ROW = ROWS - 1, ROWS - 2, ROWS - 3  # with a one-row input box


# UF fix 2: text from outside (file names, file contents, paths in messages) never reaches the terminal as control bytes
def names_tree(outdir, tag):
    import shutil
    root = os.path.join(outdir, "names_root_" + tag)
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    rb = root.encode()
    # names with an ESC sequence, CR, BEL, invalid UTF-8, a C1 character (valid UTF-8 U+0085): every one holds the word NEEDLE
    for nm in (b"a\x1b[31mred.txt", b"b\rcr.txt", b"c\x07bel.txt", b"d\xffbad.txt", b"e\xc2\x85c1.txt"):
        open(rb + b"/" + nm, "wb").write(b"NEEDLE here\n")
    # a file whose text holds control bytes: ESC sequences, CR, BEL, a C1 character, a tab
    open(os.path.join(root, "ctl.txt"), "wb").write(b"x\x1b[31mREDTEXT\x1b[0m\rCRTEXT\x07BELTEXT\xc2\x85C1TEXT\ttab\nline two\n")
    fdir = os.path.join(root, "fdir")
    os.makedirs(fdir)
    longname = "é" * 40 + ".txt"  # 40 two-byte characters: over the old 63-byte title cut
    widename = "漢" * 30 + ".txt"  # 30 double-width characters (60 cells)
    open(os.path.join(fdir, longname), "w").write("long name file\n")
    open(os.path.join(fdir, widename), "w").write("wide name file\n")
    open(os.path.join(fdir, "evil\nINJECT.txt"), "w").write("newline name file\n")
    return root, fdir, longname, widename


RAW_BAD = (b"\x1b[31mred", b"\x1b[31mREDTEXT", b"b\rcr", b"\rCRTEXT", b"\x07", b"\xff", b"\xc2\x85")



def tui_start(extra=None, env=None):
    s = Session(extra if extra is not None else EXTRA, env)
    if not s.wait_for(b"/help lists the commands", timeout=240): result(False, "no first frame")
    settle(s, 0.5)
    return s


def snap(s):
    """The screen after the last complete frame (a frame starts with ESC[?25l ESC[0m): output read mid-frame would show half-drawn rows."""
    i = s.out.rfind(b"\x1b[?25l\x1b[0m")
    sc = Screen(ROWS, COLS)
    sc.feed(s.out[:i] if i > 0 else s.out)
    return sc


def ctx_of(sc):
    import re
    m = re.search(r"ctx ([\d,]+)/", sc.lines()[ROWS - 1])
    return int(m.group(1).replace(",", "")) if m else -1


def tui_end(s, bad, want_exit=0):
    st = s.finish()
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != want_exit: bad.append("exit %r" % st)
    if b"\x00" in s.out: bad.append("a NUL byte in the output at %d" % s.out.index(b"\x00"))
    return st


def own_cgroup_dir():
    """The directory of the process's own cgroup (cgroup v2), for memory.max and memory.peak. On the host it is /sys/fs/cgroup + the path of /proc/self/cgroup. In a container the
    path can start with /.. (the namespace shows less than the real tree); the real tree is then looked for under /run/host/sys/fs/cgroup (distrobox and toolbox mount it; this is
    test code, sluice itself finds the host tree through /proc/self/mountinfo) by the scope's own directory name, which is unique. None: not found."""
    rel = [l.strip()[3:] for l in open("/proc/self/cgroup") if l.startswith("0::")][0]
    d = "/sys/fs/cgroup" + rel
    if "/.." not in rel and os.path.isfile(d + "/memory.max"): return d
    base = os.path.basename(rel)
    for root, dirs, _ in os.walk("/run/host/sys/fs/cgroup"):
        if base in dirs and os.path.isfile(os.path.join(root, base, "memory.max")): return os.path.join(root, base)
    return None


def skipped_cgroup():
    """The limit test cannot find the cgroup directory: it says SKIPPED (not PASS) and exits 77 (ctest shows a skip)."""
    print("SKIPPED: the cgroup directory of this process was not found (/proc/self/cgroup: %s); the limit test did not run" % open("/proc/self/cgroup").read().strip())
    sys.exit(77)


def vmlck_mib(pid):
    with open("/proc/%d/status" % pid) as f:
        for line in f:
            if line.startswith("VmLck:"): return int(line.split()[1]) // 1024
    return -1


def stable_vmlck(pid, s=None, interval=0.5, timeout=30, read=None):
    """VmLck (MiB) once it has not changed over `interval` seconds (a release or a regrow in flight is over); a value that does not settle fails the scenario with a message.
    read: the reading, a test hook (default vmlck_mib)."""
    read = read or vmlck_mib
    v = wait_stable(lambda: read(pid), interval, timeout, s)
    if v is None: result(False, "VmLck of pid %d did not settle within %d s (last reading %d MiB): a release or a regrow that never ends" % (pid, timeout, read(pid)))
    return v


def wait_vmlck(pid, below=None, above=None, timeout=60):
    """Polls /proc/PID/status until VmLck is below / above a value (MiB); returns it, or None. A drop (below) is returned only once the release has settled (wait_stable)."""
    end = time.time() + timeout
    while time.time() < end:
        v = vmlck_mib(pid)
        if below is not None and v < below:
            return wait_stable(lambda: vmlck_mib(pid), 0.5, max(1.0, end - time.time()))
        if above is not None and v > above: return v
        time.sleep(0.2)
    return None


if scenario in ("helper_selftest", "helper_selftest_moving"):
    # wait_stable on a fake value (no model): it changes at 0.2, 0.4, 0.6 and 0.8 s from the start, then stays. wait_stable(interval 0.5) must return the last value (the one it
    # settles on), not the first reading after the first change; with a timeout shorter than the settling it returns None; stable_vmlck reads a real process (this one).
    t0 = time.time()
    fake = lambda: min(4, int((time.time() - t0) / 0.2))
    v = wait_stable(fake, 0.5, 10)
    bad = []
    if v != 4: bad.append("wait_stable returned %r, the value it settles on is 4" % (v,))
    if time.time() - t0 < 1.2: bad.append("wait_stable returned after %.2f s, before the value had been unchanged for 0.5 s" % (time.time() - t0))
    t0 = time.time()
    if wait_stable(fake, 0.5, 0.6) is not None: bad.append("wait_stable did not time out on a value that was still changing")
    if wait_stable(lambda: 7, 0.3, 5) != 7: bad.append("a constant value is returned")
    # stable_vmlck on a value that never settles fails the scenario (a child run: result() exits) and says why; one that settles returns it
    cnt = [0]
    def moving(pid): cnt[0] += 1; return cnt[0]
    if stable_vmlck(os.getpid(), read=lambda pid: 5, interval=0.2, timeout=3) != 5: bad.append("stable_vmlck did not return a settled value")
    if scenario == "helper_selftest":
        r = subprocess.run([sys.executable, "-I", os.path.abspath(sys.argv[0]), "helper_selftest_moving", "x", "x", outdir], capture_output=True, text=True)
        if r.returncode == 0 or "did not settle" not in r.stdout: bad.append("stable_vmlck on a moving value did not fail with its message (exit %d: %r)" % (r.returncode, r.stdout[-200:]))
    else:
        stable_vmlck(os.getpid(), read=moving, interval=0.5, timeout=1)
    result(not bad, "; ".join(bad))

if scenario == "tui_dumb":
    # TERM=dumb on a real terminal: refused before the model file is opened (the path does not exist and its error never appears)
    s = Session([], {"TERM": "dumb"})
    st = s.finish(timeout=30)
    bad = []
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 1: bad.append("exit %r, wanted 1" % st)
    if b"For one answer use -p TEXT or -f FILE (add --chat for the chat template)" not in s.out: bad.append("no message naming -p/-f: %r" % s.out[-200:])
    if b"nonexistent" in s.out: bad.append("the model file was opened")
    if ALT_ON in s.out: bad.append("alternate screen entered")
    result(not bad, "; ".join(bad))

elif scenario == "tui_config":
    # --tui starts without -m: model, context, cache, sampling, thinking, mouse and tools come from the config file; /settings names it as the source
    open(os.path.join(outdir, "tui.conf"), "w").write("model = %s\ntemp = 0\nctx = 4096\ncache_mib = 4096\nthink = off\ntools = ask\ntools_i = off\ntui_mouse = off\n" % model)
    s = tui_start(["-n", "6"])
    bad = []
    L = screen_of(s).lines()
    if "context 4,096 tokens" not in L[0]: bad.append("no 4,096 context line at the top: %r" % L[0])
    if "ctx 0/4,096" not in L[BAR_ROW]: bad.append("bar %r" % L[BAR_ROW])
    if b"\x1b[?1000h" in s.out or b"\x1b[?1006h" in s.out: bad.append("tui_mouse = off in the config still switched mouse reporting on")
    s.send(b"/settings\r")
    settle(s, 0.5)
    text = "\n".join(screen_of(s).lines())
    if "<- config" not in text or "tui.conf:2" not in text: bad.append("/settings does not name the config file as a source: %r" % text[-400:])
    s.send(b"\x1b")
    settle(s, 0.3)
    # tools = ask is the --tui mode (tools_i = off is the -i mode): a call asks for approval. Mutant tools <-> tools_i: no prompt (auto runs it) 
    mark = len(s.out)
    s.send(b"/tool list_dir path=.\r")
    if not s.wait_for(b"allow this call?", start=mark, timeout=30): bad.append("tools = ask in the config: no approval prompt in --tui")
    s.send(b"n")
    settle(s, 0.8)
    s.send(b"\x1b")
    settle(s, 0.5)
    s.send(b"/quit\r")
    tui_end(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_layout":
    s = tui_start(["-n", "6", "--stats", "--think", "off"])
    bad = []
    sc = screen_of(s)
    L = sc.lines()
    if s.out.count(ALT_ON) != 1: bad.append("alternate screen entered %d times" % s.out.count(ALT_ON))
    if "context 4,096 tokens" not in L[0]: bad.append("no context line at the top: %r" % L[0])
    if "ctx 0/4,096" not in L[BAR_ROW]: bad.append("bar %r" % L[BAR_ROW])
    if not L[RULE_ROW].startswith("─" * 10): bad.append("rule row %r" % L[RULE_ROW])
    if L[BOX_ROW] != ">": bad.append("input row %r" % L[BOX_ROW])
    if (sc.cx, sc.cy) != (2, BOX_ROW): bad.append("cursor at %r" % ((sc.cx, sc.cy),))
    mark = len(s.out)
    s.send(b"Name a color.\r")
    if not s.wait_for(b"turn 1:", start=mark, timeout=240): result(False, "the turn did not complete")
    settle(s, 0.5)
    L = screen_of(s).lines()
    if "> Name a color." not in L: bad.append("the message is not in the conversation: %r" % L[:8])
    i = L.index("> Name a color.") if "> Name a color." in L else 0
    if not L[i + 1].strip(): bad.append("no reply under the message")
    if "gen --" in L[BAR_ROW] or "gen" not in L[BAR_ROW]: bad.append("bar without a rate after a reply: %r" % L[BAR_ROW])
    s.send(b"/quit\r")
    tui_end(s, bad)
    result(not bad, "; ".join(bad))

elif scenario.startswith("tui_restore:"):
    mode = scenario.split(":")[1]
    extra = {"SLUICE_TEST_DUMP_HISTORY": "/nonexistent-dir-for-the-test/h.ids"} if mode == "die" else {}
    s = Session(EXTRA, extra)
    before = termios.tcgetattr(s.fd)[:4]
    if not s.wait_for(b"/help lists the commands", timeout=240): result(False, "no first frame")
    settle(s, 0.5)
    if tc_flags(s.fd) & termios.ICANON: result(False, "not in raw mode while the editor waits")
    s.send(b"half a line")
    settle(s, 0.3)
    want_exit, sig = 0, None
    if mode == "quit": s.send(b"\x15/quit\r")
    elif mode == "eof": s.send(b"\x15\x04")
    elif mode == "ctrlc":
        s.send(b"\x03")  # clears the line
        settle(s, 0.3)
        s.send(b"\x03")  # the hint
        if not s.wait_for(b"press Ctrl-C again"): result(False, "no hint")
        s.send(b"\x03")
    elif mode == "die": s.send(b"\x15/quit\r"); want_exit = 1
    elif mode in ("sigterm", "sighup", "segv"):
        sig = {"sigterm": signal.SIGTERM, "sighup": signal.SIGHUP, "segv": signal.SIGSEGV}[mode]
        os.kill(s.pid, sig)
    else: result(False, "unknown mode")
    st = s.finish()
    bad = []
    after = termios.tcgetattr(s.fd)[:4]
    if after != before: bad.append("terminal modes differ from before the run: %r -> %r" % (before, after))
    if s.out.count(ALT_ON) != 1: bad.append("alternate screen entered %d times" % s.out.count(ALT_ON))
    if mode == "die":  # the message is written on the normal screen, after the alternate screen is left
        if s.out.rfind(b"error: open") < s.out.rfind(b"\x1b[?1049l") or s.out.rfind(b"error: open") < 0: bad.append("the die() message is not on the normal screen: %r" % s.out[-120:])
    elif not s.out.endswith(LEAVE_MOUSE): bad.append("the alternate screen was not left last: %r" % s.out[-50:])
    if s.out.rfind(PASTE_OFF) < s.out.rfind(PASTE_ON) or s.out.rfind(PASTE_ON) < 0: bad.append("bracketed paste not switched off at the end")
    if s.out.rfind(PASTE_OFF) > s.out.rfind(b"\x1b[?1049l"): bad.append("the alternate screen was left before raw mode was undone")
    if sig:
        if st is None or not os.WIFSIGNALED(st) or os.WTERMSIG(st) != sig: bad.append("not killed by the signal: %r" % st)
    elif st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != want_exit: bad.append("exit %r, wanted %d" % (st, want_exit))
    result(not bad, "; ".join(bad))

elif scenario.startswith("tui_gpufail:"):
    # E5.0: a GPU error in the first decode of a --tui session (SLUICE_TEST_SYCL_FAIL=KIND:KERNEL, KIND oor, lost or async): one error naming the kernel and the
    # memory state on the normal screen after the alternate screen is left, the terminal modes as before, exit 1 (a return through exit(), not an abort)
    kind = scenario.split(":")[1]
    s = Session(EXTRA, {"SLUICE_TEST_SYCL_FAIL": "%s:sk_route" % kind})
    before = termios.tcgetattr(s.fd)[:4]
    if not s.wait_for(b"/help lists the commands", timeout=240): result(False, "no first frame")
    settle(s, 0.5)
    s.send(b"hello\r")
    st = s.finish(timeout=240)
    bad = []
    after = termios.tcgetattr(s.fd)[:4]
    if after != before: bad.append("terminal modes differ from before the run: %r -> %r" % (before, after))
    msg = s.out.rfind(b"error: GPU failure")
    if msg < 0: bad.append("no GPU failure message: %r" % s.out[-200:])
    elif msg < s.out.rfind(b"\x1b[?1049l"): bad.append("the message is not on the normal screen")
    for want in (b"sk_route", b"MemAvailable", b"VmRSS", b"VmLck", b"imports"):
        if want not in s.out[max(msg, 0):]: bad.append("message lacks %r" % want)
    if kind == "async" and b"asynchronous" not in s.out[max(msg, 0):]: bad.append("not reported as asynchronous")
    if s.out.count(ALT_ON) != 1: bad.append("alternate screen entered %d times" % s.out.count(ALT_ON))
    if s.out.rfind(PASTE_OFF) < s.out.rfind(PASTE_ON) or s.out.rfind(PASTE_ON) < 0: bad.append("bracketed paste not switched off at the end")
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 1: bad.append("exit %r, wanted a return with status 1 (an abort is a signal)" % (st,))
    result(not bad, "; ".join(bad))

elif scenario == "tui_winch":
    s = tui_start()
    bad = []

    def resized(rows, cols):
        mark = len(s.out)
        fcntl.ioctl(s.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        os.kill(s.pid, signal.SIGWINCH)
        s.wait_for(b"\x1b[", start=mark, timeout=10)
        settle(s, 0.5)
        sc = Screen(rows, cols)
        sc.feed(s.out[mark:])
        return sc, len(s.out) - mark

    for rows, cols in ((30, 100), (12, 40), (24, 80)):
        sc, n = resized(rows, cols)
        L = sc.lines()
        if n == 0: bad.append("%dx%d: nothing was redrawn" % (cols, rows)); continue
        if "ctx" not in L[rows - 1]: bad.append("%dx%d: bar row %r" % (cols, rows, L[rows - 1]))
        if not L[rows - 3].startswith("─" * 10): bad.append("%dx%d: rule row %r" % (cols, rows, L[rows - 3]))
        if L[rows - 2] != ">": bad.append("%dx%d: input row %r" % (cols, rows, L[rows - 2]))
        if (sc.cx, sc.cy) != (2, rows - 2): bad.append("%dx%d: cursor at %r" % (cols, rows, (sc.cx, sc.cy)))
        if "context 4,096 tokens" not in L[0]: bad.append("%dx%d: conversation row 0 %r" % (cols, rows, L[0]))
    s.send(b"l0" + b"".join(ALT_ENTER + b"l%d" % i for i in range(1, 40)))  # a long message: the box grows to half the rows of the current size, whatever the size
    settle(s, 0.4)
    for rows, cols in ((30, 100), (12, 40), (24, 80)):
        sc, n = resized(rows, cols)
        L = sc.lines()
        h = rows - 2 - rows // 2
        if not L[h].startswith("─" * 10): bad.append("%dx%d: with a long message the rule is not at row %d: %r" % (cols, rows, h, L[h]))
        if not L[h + 1].startswith(". l") and not L[h + 1].startswith("> l"): bad.append("%dx%d: no box text under the rule: %r" % (cols, rows, L[h + 1]))
        if sc.cy != rows - 2: bad.append("%dx%d: cursor row %d" % (cols, rows, sc.cy))
    s.send(b"\x15")
    settle(s, 0.4)
    sc, n = resized(5, 19)
    if "terminal too small" not in sc.lines()[0]: bad.append("no 'terminal too small' at 19x5: %r" % sc.lines()[:2])
    sc, n = resized(24, 80)
    if "ctx" not in sc.lines()[23]: bad.append("the layout did not come back after the small window")
    s.send(b"/quit\r")
    tui_end(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_input":
    s = tui_start(["-n", "2", "--stats", "--think", "off"])
    bad = []

    def rows_now(): return screen_of(s).lines()

    s.send(b"a" + ALT_ENTER + b"b")
    settle(s, 0.4)
    L = rows_now()
    if (L[ROWS - 3], L[ROWS - 2]) != ("> a", ". b"): bad.append("a two-line input is not shown as two rows: %r" % L[ROWS - 5:ROWS - 1])
    if not L[ROWS - 4].startswith("─" * 10): bad.append("the rule did not move up: %r" % L[ROWS - 4])
    s.send(b"\x15")
    settle(s, 0.3)
    cap = ROWS // 2  # the box grows up to half the screen rows (12 of 24), then scrolls
    nl = cap + 2
    s.send(b"l0" + b"".join(ALT_ENTER + b"l%d" % i for i in range(1, nl)))
    settle(s, 0.4)
    sc = screen_of(s)
    L = sc.lines()
    h = ROWS - 2 - cap
    if not L[h].startswith("─" * 10): bad.append("the box did not stop growing at %d rows: %r" % (cap, L[h]))
    if (L[h + 1], L[ROWS - 2]) != (". l2", ". l%d" % (nl - 1)): bad.append("the box does not scroll to the cursor row: %r .. %r" % (L[h + 1], L[ROWS - 2]))
    if sc.cy != ROWS - 2: bad.append("cursor row %d" % sc.cy)
    s.send(b"\x15")
    settle(s, 0.3)
    if rows_now()[ROWS - 2] != ">": bad.append("Ctrl-U did not clear the box")
    for line, expect in ((b"/help", b"/stats"), (b"/stats", b"conversation  "), (b"/think show", b"thinking text shown"), (b"/reset", b"new conversation"), (b"/bogus", b"unknown command")):
        mark = len(s.out)
        s.send(line + ENTER)
        if not s.wait_for(expect, start=mark, timeout=30): bad.append("%s: no %r" % (line, expect))
        settle(s, 0.3)
        if line in (b"/help", b"/stats"):  # U2: these two open a panel, which takes the keys until Esc
            s.send(b"\x1b")
            settle(s, 0.4)
    mark = len(s.out)
    s.send(b"/file /nonexistent-dir-for-the-test/x.txt" + ENTER)
    settle(s, 0.5)
    if not any("/file: cannot read '/nonexistent-dir-for-the-test/x.txt'" in r for r in rows_now()): bad.append("the /file error is not in the conversation pane: %r" % rows_now()[-6:])
    big = os.path.join(outdir, "big.txt")
    open(big, "wb").write(b"a" * (1048576 + 1))
    s.send(b"/file " + big.encode() + ENTER)
    settle(s, 0.5)
    if "thelimitis1MiB" not in "".join(rows_now()).replace(" ", ""): bad.append("the over-limit /file message is not in the conversation pane: %r" % rows_now()[-8:])
    os.unlink(big)
    text = mk_text(5, 400, "p")
    mark = len(s.out)
    send_paste(s, text.encode())
    settle(s, 0.4)
    lab = label(1, text)
    if lab not in rows_now()[ROWS - 2]: bad.append("no chip in the box: %r" % rows_now()[ROWS - 2])
    s.send(ENTER)
    if not s.wait_for(b"turn 1:", start=mark, timeout=240): result(False, "the pasted turn did not complete")
    settle(s, 0.5)
    mark = len(s.out)
    s.send(b"/paste 1" + ENTER)
    if not s.wait_for(b"p04-", start=mark, timeout=30): bad.append("/paste 1 did not print the paste")
    settle(s, 0.3)
    s.send(b"\x1b")  # U2: /paste N is a pop-up
    settle(s, 0.4)
    s.send(b"/quit\r")
    tui_end(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_scroll":
    s = tui_start(["--ignore-eos", "-n", "4000", "--think", "off"])
    bad = []
    s.send(b"Write a very long story about a lighthouse.\r")
    end = time.time() + 240
    while time.time() < end and ctx_of(snap(s)) < 700:
        s.pump(0.3)
    if ctx_of(snap(s)) < 700: result(False, "the reply did not stream (ctx %d)" % ctx_of(snap(s)))
    h = ROWS - 3  # the conversation rows; the rule is row h
    def pane(): return snap(s).lines()[:h]
    def view_stable(cond):
        # the key is read once per token (slowly under load): first until the screen shows its effect, then until the view has not changed over 0.4 s
        t_end = time.time() + 20
        while time.time() < t_end and not cond(snap(s).lines()): s.pump(0.1)
        return wait_stable(lambda: tuple(snap(s).lines()[:h]), 0.4, 20, s)
    a = pane()
    if not any(a[h - 3:]) or "scrolled" in snap(s).lines()[h]: result(False, "not following before the test: %r" % a[-2:])
    mark = len(s.out)
    s.send(PGUP)
    view_stable(lambda l: "scrolled, End follows" in l[h])  # scrolled up the view stands still, however slowly the tokens come
    sc1 = snap(s)
    b1 = sc1.lines()[:h]
    if b1 == a: bad.append("PgUp during the reply did not change the view")
    if "scrolled, End follows" not in sc1.lines()[h]: bad.append("no scroll hint in the rule: %r" % sc1.lines()[h])
    c1 = ctx_of(sc1)
    time.sleep(2.0)
    s.pump(0.3)
    sc2 = snap(s)
    if sc2.lines()[:h] != b1: bad.append("the view moved while scrolled up")
    if ctx_of(sc2) <= c1: bad.append("the reply stopped streaming while scrolled (ctx %d -> %d)" % (c1, ctx_of(sc2)))
    s.send(b"\x1b[H")  # Home
    view_stable(lambda l: "context 4,096 tokens" in l[0])
    if "context 4,096 tokens" not in snap(s).lines()[0]: bad.append("Home did not show the start: %r" % snap(s).lines()[0])
    s.send(PGDN)
    view_stable(lambda l: "context 4,096 tokens" not in l[0])
    if "context 4,096 tokens" in snap(s).lines()[0]: bad.append("PgDn did not move down from the start")
    s.send(b"\x1b[F")  # End
    t_end = time.time() + 15
    while time.time() < t_end and "scrolled" in snap(s).lines()[h]: s.pump(0.1)  # following again (the pane moves with the reply: only the rule row is read)
    drain(s, 0.3)
    sc3 = snap(s)
    if "scrolled" in sc3.lines()[h]: bad.append("End did not resume following: %r" % sc3.lines()[h])
    if sc3.lines()[:h] == b1: bad.append("End did not show the newest text")
    s.send(b"\x03")
    if not s.wait_for(b"(interrupted)", timeout=60, start=mark): bad.append("Ctrl-C did not stop the reply")
    settle(s, 0.5)
    s.send(b"/quit\r")
    tui_end(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_esc":
    # a lone Escape during a reply must not block the keys behind it: PgUp still scrolls, Ctrl-C still stops the reply at once
    s = tui_start(["--ignore-eos", "-n", "4000", "--stats", "--think", "off"])
    bad = []
    mark = len(s.out)
    s.send(b"Write a very long story about a lighthouse.\r")
    end = time.time() + 240
    while time.time() < end and ctx_of(snap(s)) < 700:
        s.pump(0.3)
    h = ROWS - 3
    s.send(b"\x1b")
    time.sleep(0.4)
    s.send(PGUP)
    settle(s, 0.5, timeout=2)
    if "scrolled, End follows" not in snap(s).lines()[h]: bad.append("PgUp after a lone ESC did not scroll: %r tail %r" % (snap(s).lines()[h], s.out[-300:]))
    s.send(b"\x1b[F")
    settle(s, 0.5, timeout=2)
    for i in range(8):  # ESC and PgUp 20 ms apart (both are read by one poll): PgUp is not an Alt-key
        s.send(b"\x1b")
        time.sleep(0.02)
        s.send(PGUP)
        t_end = time.time() + 3
        while time.time() < t_end and "scrolled, End follows" not in snap(s).lines()[h]: s.pump(0.1)
        if "scrolled, End follows" not in snap(s).lines()[h]: bad.append("ESC then PgUp 20 ms later did not scroll (try %d)" % i); break
        s.send(b"\x1b[F")
        t_end = time.time() + 3
        while time.time() < t_end and "scrolled" in snap(s).lines()[h]: s.pump(0.1)
    s.send(b"\x1b")
    time.sleep(0.02)
    c0 = ctx_of(snap(s))
    s.send(b"\x03")  # ESC and Ctrl-C 20 ms apart: not Alt-Ctrl-C
    if not s.wait_for(b"(interrupted)", timeout=30, start=mark): result(False, "Ctrl-C 20 ms after a lone ESC did not stop the reply (ctx at Ctrl-C %d)" % c0)
    settle(s, 0.5)
    c1 = ctx_of(screen_of(s))
    if c1 - c0 > 100: bad.append("the reply ran on after Ctrl-C: ctx %d -> %d" % (c0, c1))
    s.send(b"/quit\r")
    tui_end(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_gap":
    # PgUp whose bytes arrive spread out (a slow link) during a reply: the half sequence waits for the rest as long as bytes keep coming
    s = tui_start(["--ignore-eos", "-n", "4000", "--stats", "--think", "off"])
    bad = []
    s.send(b"Write a very long story about a lighthouse.\r")
    end = time.time() + 240
    while time.time() < end and ctx_of(snap(s)) < 700:
        s.pump(0.3)
    h = ROWS - 3
    import threading
    stop = threading.Event()  # the terminal output is drained all the time: a full pty buffer would stall the reply and with it the key polls
    def drain():
        while not stop.is_set(): s.pump(0.02)
    threading.Thread(target=drain, daemon=True).start()
    for gap in (0.03, 0.045):
        lost = 0
        for i in range(10):
            for b in (b"\x1b", b"[", b"5", b"~"):
                s.send(b)
                time.sleep(gap)
            t_end = time.time() + 3
            while time.time() < t_end and "scrolled, End follows" not in snap(s).lines()[h]: time.sleep(0.05)
            if "scrolled, End follows" not in snap(s).lines()[h]: lost += 1
            s.send(b"\x1b[F")
            t_end = time.time() + 3
            while time.time() < t_end and "scrolled" in snap(s).lines()[h]: time.sleep(0.05)
        if lost: bad.append("%d of 10 PgUp with %d ms between its bytes were lost" % (lost, int(gap * 1000)))
    s.send(b"\x03")
    stop.set()
    time.sleep(0.2)
    if not s.wait_for(b"(interrupted)", timeout=40): bad.append("Ctrl-C did not stop the reply")
    settle(s, 0.5)
    s.send(b"/quit\r")
    tui_end(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_never":
    # a key sequence that never completes (ESC [ 5) during a reply: it times out, PgUp afterwards scrolls, Ctrl-C stops the reply; Ctrl-C inside the half sequence acts at once
    s = tui_start(["--ignore-eos", "-n", "4000", "--stats", "--think", "off"])
    bad = []
    h = ROWS - 3
    def stream_to(n):
        end = time.time() + 240
        while time.time() < end and ctx_of(snap(s)) < n: s.pump(0.3)
    def scrolled(): 
        t_end = time.time() + 3
        while time.time() < t_end and "scrolled, End follows" not in snap(s).lines()[h]: s.pump(0.1)
        return "scrolled, End follows" in snap(s).lines()[h]
    # During a reply the keys are read once per token, so the timeout of a half sequence is max(50 ms, one token gap).
    def ended(timeout=30):
        # the turn is over when the box is back to its prompt (a full redraw repaints old "(interrupted)" lines, so the marker text proves nothing about this turn);
        # returns the box row after the output was quiet for 0.5 s, i.e. after the editor replayed the keys held during the reply, or None. Nothing is cleared here.
        t_end = time.time() + timeout
        while time.time() < t_end:
            s.pump(0.1)
            if screen_of(s).lines()[BOX_ROW].startswith(">"):
                settle(s, 0.5)
                return screen_of(s).lines()[BOX_ROW]
        return None
    def clear_box():
        s.send(b"\x15")  # Ctrl-U
        settle(s, 0.3)
    s.send(b"Write a very long story about a lighthouse.\r")
    stream_to(700)
    # a stale half sequence is dropped, so printable bytes typed later during the reply must not complete it into a scroll key
    typed = ""  # the printable bytes sent during the reply: they are held and land in the box when it ends
    for pre, suf, name in ((b"\x1b[5", b"~", "ESC [ 5 then ~"), (b"\x1bO", b"H", "ESC O then H"), (b"\x1b", b"OH", "Escape then OH")):
        for i in range(5):
            drain(s, 0.3)  # the output that came meanwhile is read first: the count below is the count at the key, not an old one
            s.send(pre)
            drain(s, 0.3)  # a sleep does not read the pty: a count taken before it is stale and the wait below would be over at once
            c0 = ctx_of(snap(s))
            t_end = time.time() + 20
            while time.time() < t_end and ctx_of(snap(s)) < c0 + 8: s.pump(0.1)  # several tokens (polls, with a stalled token or two) went by, so the stale drop had its chance
            s.send(suf)
            typed += suf.decode()
            time.sleep(1.0)
            s.pump(0.1)
            if "scrolled" in snap(s).lines()[h]:
                bad.append("%s (0.3 s apart) scrolled the view (try %d): the stale sequence was completed" % (name, i))
                s.send(b"\x1b[F")
                time.sleep(0.5)
                break
    for i in range(5):
        s.send(b"\x1b[5")
        time.sleep(0.3)
        s.send(PGUP)
        if not scrolled(): bad.append("PgUp 0.3 s after a half sequence did not scroll (try %d)" % i); break
        s.send(b"\x1b[F")
        t_end = time.time() + 3
        while time.time() < t_end and "scrolled" in snap(s).lines()[h]: s.pump(0.1)
    for i in range(5):  # ESC O never completed: PgUp 0.3 s later scrolls (the SS3 prefix must not swallow the ESC of PgUp or leak)
        s.send(b"\x1bO")
        time.sleep(0.3)
        s.send(PGUP)
        if not scrolled(): bad.append("PgUp 0.3 s after ESC O did not scroll (try %d)" % i); break
        s.send(b"\x1b[F")
        t_end = time.time() + 3
        while time.time() < t_end and "scrolled" in snap(s).lines()[h]: s.pump(0.1)
    mark = len(s.out)
    s.send(b"\x1b[5")
    time.sleep(0.3)
    s.send(b"\x03")
    box = ended()
    if box is None: result(False, "Ctrl-C 0.3 s after a half sequence did not stop the reply")
    # the box holds exactly the printable bytes typed during the reply: the stale half sequences left nothing of their own (checked before anything clears the box)
    if not bad and box != "> " + typed: bad.append("the box after the reply is %r, wanted %r: a stale half sequence leaked" % (box, "> " + typed))
    clear_box()
    base = ctx_of(screen_of(s))
    mark = len(s.out)
    s.send(b"Write another very long story about a ship.\r")
    stream_to(base + 150)
    s.send(b"\x1b[5")
    time.sleep(0.02)
    s.send(b"\x03")
    box = ended()
    if box is None: bad.append("Ctrl-C 20 ms inside a half sequence did not stop the reply on the first press")
    elif box != ">": bad.append("Ctrl-C 20 ms inside a half sequence left %r in the box" % box)
    for pre, name in ((b"\x1bO", "ESC O"), (b"\x1b", "ESC")):  # Ctrl-C right after a lone prefix stops a reply on the first press
        base = ctx_of(screen_of(s))
        mark = len(s.out)
        s.send(b"Write yet another very long story about a tower.\r")
        stream_to(base + 150)
        s.send(pre)
        time.sleep(0.02)
        s.send(b"\x03")
        box = ended()
        if box is None: bad.append("Ctrl-C 20 ms after %s did not stop the reply on the first press" % name)
        elif box != ">": bad.append("Ctrl-C 20 ms after %s left %r in the box" % (name, box))
    # a half sequence sent during a reply and nothing after it: the box is empty when the reply ends, nothing leaks into the next message
    base = ctx_of(screen_of(s))
    mark = len(s.out)
    s.send(b"Write one more very long story about a bridge.\r")
    stream_to(base + 150)
    s.send(b"\x1b[5")
    time.sleep(0.3)
    os.kill(s.pid, signal.SIGINT)
    box = ended()
    if box is None: bad.append("SIGINT did not end the turn")
    elif box != ">": bad.append("a half sequence left text in the box: %r" % box)
    s.send(b"/quit\r")
    tui_end(s, bad)
    result(not bad, "; ".join(bad))

elif scenario.startswith("tui_keyc0:") or scenario.startswith("ed_keyc0:"):
    # at the prompt: abc in the box, a lone prefix, Ctrl-C 20 ms later: the box is cleared on the first press (then a Ctrl-C on the empty box gives the hint)
    name = scenario.split(":")[1]
    pre = {"esc": b"\x1b", "ss3": b"\x1bO", "csi": b"\x1b[5"}[name]
    if scenario.startswith("tui_"): s = tui_start(["--stats"])
    else:
        s = Session(["--stats"])
        if not ready(s): result(False, "no prompt")
    bad = []
    s.send(b"abc")
    settle(s, 0.3)
    s.send(pre)
    time.sleep(0.02)
    s.send(b"\x03")
    settle(s, 0.5)
    mark = len(s.out)
    s.send(b"\x03")
    if not s.wait_for(b"press Ctrl-C again", timeout=10, start=mark): bad.append("the first Ctrl-C after %s did not clear the box (the second one did not give the hint)" % name)
    if name == "csi":  # a half sequence that never completes is dropped whole after 50 ms: its bytes never become text
        s.send(b"\x15")
        settle(s, 0.3)
        s.send(b"ab\x1b[5")
        time.sleep(0.3)
        s.send(b"x")
        settle(s, 0.5)
        rows = "\n".join(screen_of(s).lines())
        if "abx" not in rows or "[5" in rows: bad.append("a stale half sequence left text or swallowed a key: %r" % [r for r in screen_of(s).lines() if "ab" in r])
    s.send(b"\x15/quit\r")
    s.finish()
    result(not bad, "; ".join(bad))

elif scenario == "tui_paste_cross":
    # a bracketed paste that begins during a reply and ends after it: one literal paste in the box (its CR is not Enter), and Ctrl-C works in the next turn
    s = tui_start(["--ignore-eos", "-n", "4000", "--stats", "--think", "off"])
    bad = []
    mark = len(s.out)
    s.send(b"Write a very long story about a lighthouse.\r")
    end = time.time() + 240
    while time.time() < end and ctx_of(snap(s)) < 120:
        s.pump(0.3)
    s.send(b"\x1b[200~abc\r")
    time.sleep(0.5)
    os.kill(s.pid, signal.SIGINT)  # ends the turn; the paste is still open
    if not s.wait_for(b"(interrupted)", timeout=40, start=mark): result(False, "SIGINT did not end the turn")
    settle(s, 0.5)
    s.send(b"def\x1b[201~")
    settle(s, 0.5)
    L = screen_of(s).lines()
    if (L[ROWS - 3], L[ROWS - 2]) != ("> abc", ". def"): bad.append("the paste is not one literal paste in the box: %r" % L[ROWS - 5:ROWS - 1])
    if b"turn 2:" in s.out: bad.append("the pasted CR sent a message")
    s.send(b"\x15")
    settle(s, 0.3)
    mark = len(s.out)
    base = ctx_of(screen_of(s))
    s.send(b"Write another very long story about a ship.\r")
    end = time.time() + 240
    while time.time() < end and ctx_of(snap(s)) < base + 150:
        s.pump(0.3)
    c0 = ctx_of(snap(s))
    s.send(b"\x03")
    if not s.wait_for(b"turn 2:", timeout=40, start=mark): bad.append("Ctrl-C did not stop the second reply (ctx at Ctrl-C %d)" % c0)
    s.send(b"/quit\r")
    tui_end(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_ctrlc_drop":
    # Ctrl-C (the byte 0x03) during the prefill, before the first reply token: the turn is dropped and the context is as before it (as -i)
    ids = ids_path("tui_drop")
    if os.path.exists(ids): os.unlink(ids)
    s = Session(["-b", "64", "--stats", "-n", "4", "--think", "off"], {"SLUICE_TEST_DUMP_HISTORY": ids})
    if not s.wait_for(b"/help lists the commands", timeout=240): result(False, "no first frame")
    settle(s, 0.5)
    words = b"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda "
    line = (words * 3)[:200] + b" \\\r"
    mark = len(s.out)
    for _ in range(60):
        s.send(line)
        s.pump(0.02)
    s.send(b"the end\r")
    time.sleep(1.0)
    s.send(b"\x03")
    bad = []
    if not s.wait_for(b"turn dropped", timeout=40, start=mark): result(False, "no 'turn dropped' after Ctrl-C during the prefill")
    settle(s, 0.5)
    if b"press Ctrl-C again" in s.out[mark:]: bad.append("a spurious 'press Ctrl-C again' hint")
    s.send(b"/quit\r")
    tui_end(s, bad)
    n_ids = len(open(ids).read().split()) if os.path.exists(ids) else -1
    if n_ids != 0: bad.append("the dropped turn left %d tokens in the context" % n_ids)
    result(not bad, "; ".join(bad))

elif scenario == "tui_ctrlc_keep":
    # Ctrl-C after the first reply token: the partial reply is kept, the turn is closed, the prompt comes back (as -i)
    ids = ids_path("tui_keep")
    if os.path.exists(ids): os.unlink(ids)
    s = Session(["--ignore-eos", "-n", "4000", "--stats", "--think", "off"], {"SLUICE_TEST_DUMP_HISTORY": ids})
    if not s.wait_for(b"/help lists the commands", timeout=240): result(False, "no first frame")
    settle(s, 0.5)
    mark = len(s.out)
    s.send(b"Write a very long story about a lighthouse.\r")
    end = time.time() + 240
    while time.time() < end and ctx_of(snap(s)) < 120:
        s.pump(0.3)
    c = ctx_of(snap(s))
    s.send(b"\x03")
    bad = []
    if not s.wait_for(b"(interrupted)", timeout=40, start=mark): result(False, "Ctrl-C did not stop the reply (ctx %d)" % c)
    if not s.wait_for(b"stop interrupted", timeout=20, start=mark): bad.append("stats line lacks 'stop interrupted'")
    settle(s, 0.5)
    if b"turn dropped" in s.out: bad.append("the turn was dropped")
    L = screen_of(s).lines()  # idle: the whole output, every frame is complete
    if L[BOX_ROW] != ">": bad.append("no prompt after Ctrl-C: %r" % L[BOX_ROW])
    s.send(b"/quit\r")
    tui_end(s, bad)
    n_ids = len(open(ids).read().split()) if os.path.exists(ids) else -1
    if n_ids < c: bad.append("the partial reply was not kept: %d tokens in the context, %d at Ctrl-C" % (n_ids, c))
    result(not bad, "; ".join(bad))

# E5.2: idle release of the expert cache. --idle-release 2 with a 4096 MiB cache: after 2 s of no input VmLck (the kernel's number, not the report's) drops by about the
# cache. Input that is not the start of a message leaves it released (a command line starting with "/" such as /stats, an escape sequence such as Page Up) and /stats says so; the
# first key of a message regrows it (overlapping the typing: the log's "ready N s after it started" is the time since the first key, "waited" is what the prompt waited);
# a key typed and erased, then a second idle period, releases it again (the regrow that was begun but not awaited is completed first); the second answer is byte-identical
# to a run without release, VmLck is back after it, and no piece is imported inside a forward (SLUICE_TEST_ASSERT_NO_IMPORT). tui_idle: --tui under a pty; repl_idle: the -i
# test path with piped input and a pause; repl_idle_gov: the same with the governor (--mem-target-gib 12) and a test cap on what it allows at the regrow (2000 MiB).
elif scenario in ("tui_idle", "repl_idle", "repl_idle_gov"):
    msgs = ["List the numbers from one to five.", "Now list them in French."]
    ids_ref, ids_idle = ids_path(scenario + "_ref"), ids_path(scenario + "_idle")
    for f in (ids_ref, ids_idle):
        if os.path.exists(f): os.unlink(f)
    gov = scenario == "repl_idle_gov"
    cache_flags = ["--mem-target-gib", "12"] if gov else ["--cache-mib", "4096"]
    min_drop = 1500 if gov else 3000
    base = ["-P", "chat", "--temp", "0", "-c", "4096"] + cache_flags + ["-n", "20", "--think", "off", "--tools", "off", "--stats", "--grow-background", "off"]
    bad, info = [], {}
    if scenario == "tui_idle":
        # three turns: typed, a bracketed paste (begins with ESC), the history recall (Up, Enter: begins with ESC); before each of the last two the cache is released
        steps = [("type", msgs[0]), ("type", msgs[1]), ("paste", msgs[1]), ("up", None)]
        def run(idle, ids):
            env = {"SLUICE_TEST_DUMP_HISTORY": ids, "SLUICE_TEST_ASSERT_NO_IMPORT": "1", "SLUICE_TEST_IDLE_LOG": "1"}
            s = Session(["-n", "20", "--stats", "--think", "off", "--grow-background", "off", "--idle-release", str(idle)], env)
            if not s.wait_for(b"/help lists the commands", timeout=240): result(False, "no first frame")
            settle(s, 0.5)
            lck0 = stable_vmlck(s.pid, s)
            r = {"lck0": lck0}
            for i, (how, m) in enumerate(steps):
                if i >= 1 and idle > 0:  # the pause before this turn: the cache is given back
                    r["lck_idle%d" % i] = wait_vmlck(s.pid, below=lck0 - min_drop, timeout=60)
                    if r["lck_idle%d" % i] is None: result(False, "VmLck did not drop before turn %d (%d MiB at the start)" % (i + 1, lck0))
                if i == 1 and idle > 0:
                    r["lck_idle"] = r["lck_idle1"]
                    floor = r["lck_idle"] + 200
                    # a command and a scroll do not regrow, and /stats says the cache is given back
                    mark = len(s.out)
                    s.send(b"/stats\r")
                    if not s.wait_for(b"expert cache  released:", start=mark, timeout=30): bad.append("/stats does not say the cache is released")
                    s.send(b"\x1b")  # closes the /stats panel
                    settle(s, 0.3)
                    s.send(b"\x1b[5~")  # Page Up
                    def peak_for(sec):
                        peak, end = 0, time.time() + sec  # shorter than the idle time: a regrow that started would show (a later release would hide it)
                        while time.time() < end:
                            peak = max(peak, vmlck_mib(s.pid))
                            time.sleep(0.1)
                        return peak
                    pk = peak_for(1.5)
                    if pk > floor: bad.append("a command or a scroll regrew the cache (VmLck peaked at %d MiB, floor %d)" % (pk, r["lck_idle"]))
                    time.sleep(3)  # a second idle period: it stays released
                    if vmlck_mib(s.pid) > floor: bad.append("the cache did not stay released")
                    if b"cache released" not in s.out: bad.append("no 'cache released' mark in the status bar")
                    # an escape sequence split over two reads (ESC | [5~, 20 ms apart: inside the UI's own wait for the rest of a sequence) is not typing
                    s.send(b"\x1b")
                    time.sleep(0.02)
                    s.send(b"[5~")
                    pk = peak_for(1.5)
                    if pk > floor: bad.append("an escape sequence split over two reads regrew the cache (VmLck peaked at %d MiB, floor %d)" % (pk, r["lck_idle"]))
                    time.sleep(2.5)
                    # a key typed and erased starts the regrow; the next idle period gives the cache back again
                    s.send(b"q")
                    r["lck_key"] = wait_vmlck(s.pid, above=lck0 - 600, timeout=60)
                    if r["lck_key"] is None: bad.append("the first key did not regrow the cache")
                    s.send(b"\x15")  # Ctrl-U: the box is empty again
                    r["lck_again"] = wait_vmlck(s.pid, below=lck0 - min_drop, timeout=60)
                    if r["lck_again"] is None: bad.append("a second idle period did not release the regrown cache again")
                mark = len(s.out)
                if how == "type": s.send(m.encode() + ENTER)
                elif how == "paste": s.send(b"\x1b[200~" + m.encode() + b"\x1b[201~" + ENTER)
                else: s.send(b"\x1b[A" + ENTER)  # Up: the last message again
                if not s.wait_for(b"turn %d:" % (i + 1), start=mark, timeout=240):
                    s.finish(timeout=5)
                    result(False, "turn %d (%s) did not complete (the session ended with: %r)" % (i + 1, how, s.out[-400:]))
                settle(s, 0.5)
                r["lck_after%d" % (i + 1)] = stable_vmlck(s.pid, s)
            if idle > 0:  # after the last turn (begun by Up) the cache is given back once more
                r["lck_final"] = wait_vmlck(s.pid, below=lck0 - min_drop, timeout=60)
                if r["lck_final"] is None: bad.append("after the turn begun by Up and Enter the idle release never fired again (VmLck stayed at %d MiB)" % vmlck_mib(s.pid))
            s.send(b"/quit\r")
            tui_end(s, bad)
            return r
        info["ref"], info["idle"] = run(0, ids_ref), run(2, ids_idle)
    else:
        def run(idle, ids):
            env = dict(os.environ, SLUICE_TEST_DUMP_HISTORY=ids, SLUICE_TEST_REPL="1", SLUICE_TEST_IDLE_LOG="1")
            if gov: env["SLUICE_TEST_GOV_EXTRA_MIB"] = "7168"  # while idle another process "took" 7 GiB: the governor's own room rule gives the budget at the regrow; it grows its cache inside decodes by design: no import assertion
            else: env["SLUICE_TEST_ASSERT_NO_IMPORT"] = "1"
            p = subprocess.Popen([sluice, "-m", model, "-i"] + base + ["--idle-release", str(idle)] + (["--preload-hot", "off"] if gov else []), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
            os.set_blocking(p.stderr.fileno(), False)
            err = b""
            def wait_err(needle, timeout=240):
                nonlocal err
                end = time.time() + timeout
                while needle not in err and time.time() < end:
                    select.select([p.stderr], [], [], 0.2)
                    try: err += os.read(p.stderr.fileno(), 65536) or b""
                    except BlockingIOError: pass
                return needle in err
            r = {}
            for i, m in enumerate(msgs):
                if i == 1 and idle > 0:
                    r["lck_idle"] = wait_vmlck(p.pid, below=r["lck0"] - min_drop, timeout=60)
                    if r["lck_idle"] is None: p.kill(); result(False, "VmLck did not drop (%d MiB after turn 1)" % r["lck0"])
                    p.stdin.write(b"/stats\n"); p.stdin.flush()  # a command: no regrow
                    time.sleep(3)
                    if vmlck_mib(p.pid) > r["lck_idle"] + 200: bad.append("a command regrew the cache (VmLck %d MiB, released %d)" % (vmlck_mib(p.pid), r["lck_idle"]))
                    wait_err(b"\x00", 0.5)
                    if b"regrow" in err: bad.append("the regrow began for a command")
                    # the first key of the message starts the regrow, the rest of the line comes 3 s later: the regrow overlaps the typing
                    p.stdin.write(m[:4].encode()); p.stdin.flush()
                    time.sleep(1.2)  # less than the idle time: a longer pause would release the regrown cache again before the Enter
                    r["lck_mid"] = vmlck_mib(p.pid)  # the regrow (begun by the first key) is done or nearly: with the governor it stopped at its cap
                    p.stdin.write(m[4:].encode() + b"\n"); p.stdin.flush()
                else:
                    p.stdin.write(m.encode() + b"\n"); p.stdin.flush()
                if not wait_err(b"turn %d:" % (i + 1)):
                    time.sleep(1); wait_err(b"\x00", 1)
                    p.kill(); result(False, "turn %d did not complete (stderr: %r)" % (i + 1, err[-400:]))
                r["lck_after%d" % (i + 1)] = stable_vmlck(p.pid)
                if i == 0: r["lck0"] = r["lck_after1"]
            p.stdin.close()
            rc = p.wait(timeout=120)
            if rc != 0: bad.append("the -i run (idle %s) exited %d: %s" % (idle, rc, err[-300:]))
            if idle > 0:
                if b"idle: released" not in err: bad.append("no release logged")
                mm = re.search(rb"regrow ready ([0-9.]+) s after it started \(waited ([0-9.]+) s\)", err)
                if not mm: bad.append("no regrow timing logged")
                else:
                    r["ready"], r["waited"] = float(mm.group(1)), float(mm.group(2))
                    if r["ready"] < 1.0 or r["waited"] > r["ready"] - 1.0: bad.append("the regrow clock: ready %.2f s after its first key, waited %.2f s (the key came 1.2 s before the Enter, so the prompt waits at least 1 s less than the regrow took)" % (r["ready"], r["waited"]))
                if gov and b"the governor's no-pressure wait restarted (last pressure 0 s ago)" not in err: bad.append("the governor's no-pressure wait was not restarted by the regrow")
                if gov:
                    mc = re.search(rb"regrow to at most (\d+) MiB", err)
                    if not mc: bad.append("the governor's budget was not applied to the regrow")
                    else:
                        r["budget_mib"] = int(mc.group(1))
                        if r["budget_mib"] > 3500: bad.append("the governor's budget at the regrow is %d MiB: 7 GiB taken while idle should leave it well under 3.5 GiB" % r["budget_mib"])
            return r
        import re
        info["ref"], info["idle"] = run(0, ids_ref), run(2, ids_idle)
    a = open(ids_ref).read().split() if os.path.exists(ids_ref) else []
    b = open(ids_idle).read().split() if os.path.exists(ids_idle) else []
    if len(a) < 40: bad.append("the reference context has only %d tokens" % len(a))
    if a != b: bad.append("the answers differ with the release: %d against %d tokens" % (len(a), len(b)))
    i = info["idle"]
    lck0 = i["lck0"]
    print("VmLck MiB: start %d, idle %s, after turn 2 %d%s" % (lck0, i.get("lck_idle"), i["lck_after2"], ", " + str({k: i[k] for k in ("lck_key", "lck_again", "lck_mid", "lck_final", "budget_mib", "ready", "waited") if k in i}) if len(i) > 4 else ""))
    if i.get("lck_idle") is None or lck0 - i["lck_idle"] < min_drop: bad.append("the release returned only %s MiB" % (lck0 - (i.get("lck_idle") or lck0)))
    if gov and "budget_mib" not in i: bad.append("no governor budget was logged at the regrow")
    elif gov:  # the regrow came back to the governor's budget (its room rule with 7 GiB faked as taken), not to the size before the release (the governor then grows the cache by itself, in the decode)
        if not (500 <= i["lck_mid"] - i["lck_idle"] <= i["budget_mib"] + 300): bad.append("VmLck 1.2 s after the first key is %d MiB, %d MiB above the released %d: the regrow was not capped at the governor's budget of %d MiB" % (i["lck_mid"], i["lck_mid"] - i["lck_idle"], i["lck_idle"], i["budget_mib"]))
    elif any(abs(i["lck_after%d" % k] - lck0) > 128 for k in ((2, 3, 4) if scenario == "tui_idle" else (2,))): bad.append("VmLck after an answer is not back at the start's %d MiB: %s" % (lck0, {k: v for k, v in i.items() if k.startswith("lck_after")}))
    result(not bad, "; ".join(bad))

# E5.4: background growth of the expert cache (start small). tui_grow: --tui under a pty, a 4096 MiB cache, three runs of the same two greedy turns:
#   ref      --grow-background off: the cache is at its full size from the start (its VmLck is the reference);
#   hold     --grow-background on with SLUICE_TEST_GROW_HOLD (the growth is not begun at the start): the UI is ready with a small cache (VmLck a few GiB below the reference),
#            it stays small without input, the first key of the message begins the growth, the turn waits for it (no piece imported inside a forward:
#            SLUICE_TEST_ASSERT_NO_IMPORT kills the process otherwise), and after the turn VmLck is back at the reference;
#   natural  --grow-background on: with no key at all the cache reaches the reference size in the background, then the turns run;
#   rush     --grow-background on, the first message sent at the ready line while the growth is in flight: the forward waits for it (nothing imported inside it);
# all of them give byte-identical context ids. repl_grow_gov: the -i test path with the governor (--mem-target-gib 12) and 7 GiB "taken by another process" (the test cap): the growth
# stops at the governor's budget (the "regrow to at most N MiB" line) and VmLck rises by about that much, not to the full size.
elif scenario in ("tui_grow", "repl_grow_gov"):
    import re
    msgs = ["List the numbers from one to five.", "Now list them in French."]
    bad, info = [], {}
    min_drop = 2500
    if scenario == "tui_grow":
        def run(mode):
            ids = ids_path("grow_" + mode)
            if os.path.exists(ids): os.unlink(ids)
            env = {"SLUICE_TEST_DUMP_HISTORY": ids, "SLUICE_TEST_ASSERT_NO_IMPORT": "1", "SLUICE_TEST_IDLE_LOG": "1"}
            if mode == "hold": env["SLUICE_TEST_GROW_HOLD"] = "1"
            if mode == "rush": env["SLUICE_TEST_PIECE_DELAY_MS"] = "150"  # every piece takes 150 ms more: the growth (64 pieces over 4 threads, 2.4 s more) is still in flight when the message arrives
            gflag = {"ref": ["--grow-background", "off"], "hold": ["--grow-background", "on"]}.get(mode, [])  # natural and rush: the default (on)
            s = Session(["-n", "20", "--stats", "--think", "off"] + gflag, env)
            if not s.wait_for(b"/help lists the commands", timeout=240): result(False, "no first frame (%s)" % mode)
            r = {"ids": ids, "lck_ready": vmlck_mib(s.pid)}
            if mode == "rush":  # the first message at once, while the growth is in flight: the forward waits for it (no import inside it)
                r["lck_target"] = info["ref"]["lck_full"]
            elif mode == "natural":  # no key at all: the cache grows by itself
                r["lck_target"] = info["ref"]["lck_full"]
                r["lck_grown"] = wait_vmlck(s.pid, above=r["lck_target"] - 128, timeout=60)
                if r["lck_grown"] is None: bad.append("natural: with no input the cache did not grow to the reference size (VmLck %d MiB, reference %d)" % (vmlck_mib(s.pid), r["lck_target"]))
            if mode != "rush": settle(s, 0.5)  # (rush: the message goes at the ready line)
            r["lck_full"] = stable_vmlck(s.pid, s)
            if mode == "hold":
                time.sleep(2.5)
                r["lck_hold"] = stable_vmlck(s.pid, s)
                s.send(b"/stats\r")  # a command: not the start of a message, the growth stays held
                if not s.wait_for(b"started small and is growing", timeout=30): bad.append("hold: /stats does not say the cache started small and is growing")
                s.send(b"\x1b")
                settle(s, 0.3)
                if stable_vmlck(s.pid, s) > r["lck_hold"] + 200: bad.append("hold: a command grew the cache")
            for i, m in enumerate(msgs):
                mark = len(s.out)
                s.send(m.encode() + ENTER)
                if not s.wait_for(b"turn %d:" % (i + 1), start=mark, timeout=240):
                    s.finish(timeout=5)
                    result(False, "%s: turn %d did not complete (the session ended with: %r)" % (mode, i + 1, s.out[-400:]))
                settle(s, 0.5)
                r["lck_after%d" % (i + 1)] = stable_vmlck(s.pid, s)
            if mode != "ref":  # the growth is complete: /stats no longer says the cache is growing, and the status bar neither
                s.send(b"/stats\r")
                settle(s, 0.6)
                txt = "\n".join(screen_of(s).lines())
                if "started small" in txt or "cache growing" in txt: bad.append("%s: after the turns /stats or the status bar still says the cache is growing" % mode)
                s.send(b"\x1b")
                settle(s, 0.3)
            s.send(b"/quit\r")
            tui_end(s, bad)
            open(os.path.join(outdir, "grow_%s.out" % mode), "wb").write(s.out)  # the raw session, for the log
            # (the UI keeps stderr until it leaves the alternate screen, so the log lines are in the output only now)
            if mode == "rush" and b"idle: regrow ready" not in s.out: bad.append("rush: the first forward did not wait for a growth in flight (no 'regrow ready' line): the cache did not start small by default")
            return r
        info["ref"] = run("ref")
        info["hold"] = run("hold")
        info["natural"] = run("natural")
        info["rush"] = run("rush")
        ref = info["ref"]["lck_full"]
        h = info["hold"]
        if ref - h["lck_ready"] < min_drop: bad.append("hold: the UI was ready with VmLck %d MiB, only %d MiB below the reference's %d: the cache did not start small" % (h["lck_ready"], ref - h["lck_ready"], ref))
        if h["lck_hold"] > h["lck_ready"] + 200: bad.append("hold: without input the cache grew (%d -> %d MiB)" % (h["lck_ready"], h["lck_hold"]))
        for mode in ("hold", "natural", "rush"):
            if abs(info[mode]["lck_after1"] - ref) > 160 or abs(info[mode]["lck_after2"] - ref) > 160: bad.append("%s: VmLck after the turns (%d, %d MiB) is not the reference's %d MiB" % (mode, info[mode]["lck_after1"], info[mode]["lck_after2"], ref))
        a = open(info["ref"]["ids"]).read().split() if os.path.exists(info["ref"]["ids"]) else []
        if len(a) < 40: bad.append("the reference context has only %d tokens" % len(a))
        for mode in ("hold", "natural", "rush"):
            b = open(info[mode]["ids"]).read().split() if os.path.exists(info[mode]["ids"]) else []
            if a != b: bad.append("%s: the answers differ from the fixed-size run: %d against %d tokens" % (mode, len(b), len(a)))
        print("VmLck MiB: reference %d; hold: ready %d, held %d, after turns %d/%d; natural: ready %d, grown %s, after turns %d/%d; rush: ready %d, after turns %d/%d" % (
            ref, h["lck_ready"], h["lck_hold"], h["lck_after1"], h["lck_after2"], info["natural"]["lck_ready"], info["natural"].get("lck_grown"), info["natural"]["lck_after1"], info["natural"]["lck_after2"], info["rush"]["lck_ready"], info["rush"]["lck_after1"], info["rush"]["lck_after2"]))
    else:
        def gov_run(grow):
            env = dict(os.environ, SLUICE_TEST_REPL="1", SLUICE_TEST_IDLE_LOG="1", SLUICE_TEST_GOV_EXTRA_MIB="7168")  # 7 GiB "taken by another process": the governor's room rule gives the budget
            p = subprocess.Popen([sluice, "-m", model, "-i", "-P", "chat", "--temp", "0", "-c", "4096", "--mem-target-gib", "12", "-n", "20", "--think", "off", "--tools", "off", "--stats",
                                  "--grow-background", grow, "--preload-hot", "off"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
            os.set_blocking(p.stderr.fileno(), False)
            err = b""
            end = time.time() + 240
            while b"/help lists the commands" not in err and time.time() < end:
                select.select([p.stderr], [], [], 0.2)
                try: err += os.read(p.stderr.fileno(), 65536) or b""
                except BlockingIOError: pass
            if b"/help lists the commands" not in err: p.kill(); result(False, "no ready line (%s)" % grow)
            time.sleep(4.0)  # the growth (about 1 s for the budget) is long done; a full-size growth would be too (no input is typed)
            lck = stable_vmlck(p.pid)
            try: err += os.read(p.stderr.fileno(), 65536) or b""
            except BlockingIOError: pass
            p.stdin.write(msgs[0].encode() + b"\n"); p.stdin.flush()
            end = time.time() + 240
            while b"turn 1:" not in err and time.time() < end:
                select.select([p.stderr], [], [], 0.2)
                try: err += os.read(p.stderr.fileno(), 65536) or b""
                except BlockingIOError: pass
            if b"turn 1:" not in err: p.kill(); result(False, "turn 1 did not complete (%s): %r" % (grow, err[-300:]))
            p.stdin.close()
            rc = p.wait(timeout=120)
            if rc != 0: bad.append("the -i run (grow %s) exited %d: %s" % (grow, rc, err[-300:]))
            return lck, err
        base, _ = gov_run("off")  # no start small: the governed cache is made lazily, at the first decode: nothing of it is there yet
        grown, err = gov_run("on")
        mc = re.search(rb"regrow to at most (\d+) MiB started", err)
        if not mc: bad.append("no governor budget was logged for the growth: the cache started small and grew to its full size")
        else:
            budget = int(mc.group(1))
            info["budget"] = budget
            if budget > 3500: bad.append("the governor's budget is %d MiB: 7 GiB taken by another process should leave it well under 3.5 GiB" % budget)
            # Every pool holds at least one layer's experts whatever its share of the budget (memory.md: the governor never goes below them), and since the E5 fix the growth makes the pieces of the third pool
            # (one layer, 512 MiB, its budget cap here only 46 MiB) too, where they used to be made inside the first forward and were not in this count: the window's top is the budget plus that floor.
            if not (budget - 700 <= grown - base <= budget + 300 + 512): bad.append("VmLck rose by %d MiB (%d -> %d) for a budget of %d MiB: the growth did not stop at the governor's budget" % (grown - base, base, grown, budget))
        print("VmLck MiB: without the background growth %d, with it %d, governor's budget at the growth %s" % (base, grown, info.get("budget")))
    result(not bad, "; ".join(bad))

# E5.4: a die() (here the history file cannot be written) right after the ready line, while the background growth is still in flight (every piece takes 150 ms more): the process
# must end with the message and exit 1, not crash (the exit handlers once tore the SYCL runtime down under the allocator threads: exit 139 or "free(): corrupted").
elif scenario in ("grow_die", "grow_die_lock"):
    # A die() (a test thread, SLUICE_TEST_DIE_AFTER_MS) with the background growth in flight: every piece takes 1200 ms more after its import (150 in the lock case), so the allocator threads are inside the
    # runtime's reach when exit() tears it down (exit 139 or "free(): corrupted" before the exit handler of expert_cache.c); the process must end with the message and exit 1.
    # grow_die_lock: an allocator thread holds the cache lock for 20 s from the 30th piece on (SLUICE_TEST_HOLD_PMU_MS): the exit handler gives up on it after 3 s and the process still ends.
    env = dict(os.environ, SLUICE_TEST_REPL="1", SLUICE_TEST_IDLE_LOG="1", SLUICE_TEST_PIECE_DELAY_MS="150" if scenario == "grow_die_lock" else "1200", SLUICE_TEST_DIE_AFTER_MS="1500" if scenario == "grow_die_lock" else "400")
    if scenario == "grow_die_lock": env.update(SLUICE_TEST_HOLD_PMU_MS="20000", SLUICE_TEST_HOLD_PMU_AFTER="30")  # the growth is under way (the 4096 MiB cache starts with about 16 pieces)
    p = subprocess.Popen([sluice, "-m", model, "-i", "-P", "chat", "--temp", "0", "-c", "4096", "--cache-mib", "4096", "--tools", "off"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    os.set_blocking(p.stderr.fileno(), False)
    t0 = time.time()
    try: rc = p.wait(timeout=60)
    except subprocess.TimeoutExpired: p.kill(); result(False, "the process did not end (a hang at exit)")
    dt = time.time() - t0
    err = b""
    try: err += os.read(p.stderr.fileno(), 65536) or b""
    except BlockingIOError: pass
    bad = []
    if rc != 1: bad.append("exit %d, wanted 1 (die)" % rc)
    if b"error: test hook SLUICE_TEST_DIE_AFTER_MS" not in err: bad.append("no die() message: %r" % err[-200:])
    k = err.find(b"error: test hook SLUICE_TEST_DIE_AFTER_MS")
    if scenario == "grow_die" and (k < 0 or b"piece: finished its import after the delay" not in err[k:]): bad.append("the exit did not wait for the pieces in flight: none finished after the die() message")
    if scenario == "grow_die_lock":
        if b"gave up waiting" not in err: bad.append("no 'gave up waiting' line: %r" % err[-300:])
        if dt > 18: bad.append("the exit took %.1f s: it waited for the lock held for 20 s" % dt)
    if b"orrupt" in err or b"Segmentation" in err or b"SYCL import" in err: bad.append("the process crashed or an import failed at exit: %r" % err[-300:])
    result(not bad, "; ".join(bad))

# E5.5: the memory governor is on by default in -i and --tui on the GPU: no flags give its target of 24 GiB (75% of RAM at most), a cache starting at the preset's 8192 MiB (the first
# governor line of SLUICE_GOV_LOG); --mem-target-gib 0 and --cache-mib turn it off; a one-shot run (-p) does not have it.
elif scenario == "default_gov":
    import re
    def run(extra, one_shot=False):
        env = dict(os.environ, SLUICE_TEST_REPL="1", SLUICE_GOV_LOG="1")
        argv = [sluice, "-m", model, "-P", "chat", "--temp", "0", "-c", "4096", "--think", "off"] + (["-p", "List the numbers from one to three."] if one_shot else ["--tools", "off", "-i"]) + extra
        r = subprocess.run(argv, input=b"List the numbers from one to three.\n", stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=600)
        return r.returncode, r.stderr.decode(errors="replace")
    bad = []
    rc, e = run(["-n", "12"])
    m = re.search(r"gov t=\S+ process_mib=\d+ budget_mib=(\d+)", e)
    if rc != 0 or not m: bad.append("default -i: no governor line (exit %d)" % rc)
    elif int(m.group(1)) != 8192: bad.append("default -i: the governor starts at %s MiB, not the preset's 8192" % m.group(1))
    rc, e = run(["-n", "12", "--mem-target-gib", "0"])
    if rc != 0 or "gov t=" in e: bad.append("--mem-target-gib 0 did not turn the governor off")
    rc, e = run(["-n", "12", "--cache-mib", "4096"])
    if rc != 0 or "gov t=" in e: bad.append("--cache-mib did not keep the fixed cache")
    rc, e = run(["-n", "12", "--mem-target-gib", "14"])
    m = re.search(r"gov t=\S+ process_mib=\d+ budget_mib=(\d+)", e)
    if rc != 0 or not m or int(m.group(1)) <= 8192: bad.append("an explicit --mem-target-gib 14 starts at its most, not at 8192: %r" % (m.group(1) if m else None))
    rc, e = run(["-n", "12"], one_shot=True) # a one-shot run (-p) keeps the fixed cache: no governor
    if rc != 0 or "gov t=" in e: bad.append("a one-shot run has the governor (exit %d)" % rc)
    result(not bad, "; ".join(bad))

# E5 fix: with the default governor and no preload no cache piece is made inside a forward, whichever pool: the third pool (the odd-sized layers, which cannot start small) and the pools after an
# idle release that fired before anything was made get their pieces from the background growth (SLUICE_TEST_ASSERT_NO_IMPORT=1 kills the process with "regions were imported inside a forward").
# a: the first message after the growth has run (14 s), no release; b: the first message 3 s after the start, while the growth is still going (--mem-target-gib 12); c: --idle-release 1, the release
# fires during the start, the first message comes 8 s in. -i test path, --preload-hot off, no --cache-mib.
elif scenario == "gov_no_import":
    import re
    def run(extra, delay):
        env = dict(os.environ, SLUICE_TEST_REPL="1", SLUICE_TEST_ASSERT_NO_IMPORT="1")
        argv = [sluice, "-m", model, "-P", "chat", "--temp", "0", "-c", "4096", "--think", "off", "--tools", "off", "-i", "-n", "8", "--stats", "--preload-hot", "off"] + extra
        p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        time.sleep(delay)
        try: p.stdin.write(b"List the numbers from one to three.\n"); p.stdin.close()
        except BrokenPipeError: pass
        try: out, err = p.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            p.kill(); out, err = p.communicate()
        return p.returncode, err.decode(errors="replace")
    bad = []
    for name, extra, delay in (("a (growth done, no release)", ["--idle-release", "0"], 14), ("b (first message during the growth)", ["--mem-target-gib", "12"], 3), ("c (release during the start)", ["--idle-release", "1"], 8)):
        rc, e = run(extra, delay)
        print("case %s: exit %d, %d turn line(s)" % (name, rc, len(re.findall(r"^turn 1:", e, re.M))))
        if "imported inside a forward" in e: bad.append("case %s: a cache piece was imported inside a forward" % name)
        elif rc != 0: bad.append("case %s: exit %d: %s" % (name, rc, e.strip().splitlines()[-1][:160] if e.strip() else ""))
        elif not re.search(r"^turn 1:", e, re.M): bad.append("case %s: no turn completed" % name)
    result(not bad, "; ".join(bad))

# E5.5 round 2: the governor honours the cgroup limit. This scenario runs inside a systemd scope with MemoryMax=12G (tests/test_governor_cgroup.sh starts it so): the default governor (no
# flags) takes its target from memory.max (75% of 12 GiB), five turns of about 1,300 tokens run in it, it is not OOM-killed, the process memory it logs stays under the limit, the
# scope's memory.peak is below memory.max, and the first budgets are below what a 24 GiB target would give.
elif scenario == "cgroup_gov":
    import re
    cg = own_cgroup_dir()
    if cg is None: skipped_cgroup()
    mx = open(cg + "/memory.max").read().strip()
    if mx == "max": result(False, "not in a capped scope (memory.max is max): run tests/test_governor_cgroup.sh")
    limit_mib = int(mx) >> 20
    txt = " ".join(open("src/model.c", errors="replace").read().split())
    msgs = [txt[2000 + 11000 * i:2000 + 11000 * i + 5200] for i in range(5)]
    env = dict(os.environ, SLUICE_TEST_REPL="1", SLUICE_GOV_LOG="1")
    argv = [sluice, "-m", model, "-P", "chat", "--temp", "0", "-c", "8192", "--think", "off", "--tools", "off", "-i", "-n", "8", "--stats"]
    r = subprocess.run(argv, input=("\n".join(msgs) + "\n").encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=900)
    err = r.stderr.decode(errors="replace")
    peak = int(open(cg + "/memory.peak").read()) >> 20
    procs = [int(x) for x in re.findall(r"process_mib=(\d+)", err)]
    bad = []
    mt = re.search(r"gov target_mib=(\d+)", err)
    if not mt: bad.append("no governor target line")
    elif int(mt.group(1)) > 0.76 * limit_mib: bad.append("the default target %s MiB is above 75%% of the cgroup limit of %d MiB" % (mt.group(1), limit_mib))
    if r.returncode != 0: bad.append("exit %d (killed by the OOM killer: %s)" % (r.returncode, "yes" if r.returncode in (-9, 137) else "no"))
    if err.count("turn ") < 5: bad.append("only %d of 5 turns completed" % err.count("turn "))
    if not procs: bad.append("no governor log line")
    elif max(procs) > 0.92 * limit_mib: bad.append("the process reached %d MiB of the %d MiB limit" % (max(procs), limit_mib))
    if peak > 0.97 * limit_mib: bad.append("memory.peak %d MiB is at the limit of %d MiB" % (peak, limit_mib))
    print("cgroup limit %d MiB, memory.peak %d MiB, highest process memory logged %s MiB, %d governor lines, %d turns" % (limit_mib, peak, max(procs) if procs else None, len(procs), err.count("turn ")))
    result(not bad, "; ".join(bad))

# E5.7 round 2: an explicit --mem-target-gib at the size of the cgroup (16 GiB in a 16 GiB scope; the scope's limit is read from its memory.max) is capped to 75% of the limit with one warning
# line, and the session (background growth after 12 s of typing time, then five turns) is not OOM-killed and memory.peak stays under the limit. The log is kept in OUTDIR/cgroup_target.err.
elif scenario == "cgroup_target":
    import re
    cg = own_cgroup_dir()
    if cg is None: skipped_cgroup()
    mx = open(cg + "/memory.max").read().strip()
    if mx == "max": result(False, "not in a capped scope (memory.max is max): run tests/test_governor_cgroup.sh")
    limit_mib = int(mx) >> 20
    txt = " ".join(open("src/model.c", errors="replace").read().split())
    msgs = [txt[2000 + 11000 * i:2000 + 11000 * i + 5200] for i in range(5)]
    env = dict(os.environ, SLUICE_TEST_REPL="1", SLUICE_GOV_LOG="1", SLUICE_TEST_IDLE_LOG="1")
    argv = [sluice, "-m", model, "-P", "chat", "--temp", "0", "-c", "8192", "--think", "off", "--tools", "off", "-i", "-n", "8", "--stats", "--mem-target-gib", str(limit_mib // 1024)]
    errpath = os.path.join(outdir, "cgroup_target.err")
    errf = open(errpath, "wb")  # sluice writes its log into the file itself: an OOM kill of the scope keeps what it said
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, env=env)
    time.sleep(12)  # typing time: the background growth (and the preload) run with no turn
    try:
        p.stdin.write(("\n".join(msgs) + "\n").encode()); p.stdin.close()
    except BrokenPipeError: pass
    try: p.communicate(timeout=900)
    except subprocess.TimeoutExpired:
        p.kill(); p.communicate()
    errf.close()
    err = open(errpath, errors="replace").read()
    peak = int(open(cg + "/memory.peak").read()) >> 20
    procs = [int(x) for x in re.findall(r"process_mib=(\d+)", err)]
    bad = []
    if "warning: --mem-target-gib" not in err or "75%" not in err: bad.append("no warning line about the target above 75% of the cgroup limit")
    mt = re.search(r"gov target_mib=(\d+)", err)
    if not mt: bad.append("no governor target line")
    elif int(mt.group(1)) > 0.76 * limit_mib: bad.append("the target %s MiB is above 75%% of the cgroup limit of %d MiB" % (mt.group(1), limit_mib))
    if p.returncode != 0: bad.append("exit %d (killed by the OOM killer: %s)" % (p.returncode, "yes" if p.returncode in (-9, 137) else "no"))
    if err.count("turn ") < 5: bad.append("only %d of 5 turns completed" % err.count("turn "))
    budgets = [int(x) for x in re.findall(r"budget_mib=(\d+)", err)]
    if not budgets: bad.append("no governor tick line")
    elif min(budgets) < 0.35 * limit_mib: bad.append("the governor's budget fell to %d MiB (limit %d MiB): the room cap counted the cache as zero or the cgroup room wrongly" % (min(budgets), limit_mib))
    if peak > 0.95 * limit_mib: bad.append("memory.peak %d MiB is within 5%% of the limit of %d MiB" % (peak, limit_mib))
    print("cgroup limit %d MiB, memory.peak %d MiB, highest process memory logged %s MiB, %d turns, exit %s" % (limit_mib, peak, max(procs) if procs else None, err.count("turn "), p.returncode))
    result(not bad, "; ".join(bad))

# E5.6: the hot-list preload. repl_preload (the -i test path, SLUICE_TEST_PRELOAD_SYNC: the whole list before the first prompt): with --preload-hot on the cache holds the list's experts before
# the first prompt (/stats: used GiB close to the pool's), with off it is empty, and the context ids of two greedy turns are the same. tui_preload (--tui under a pty): the cache fills by itself while
# nobody types (no key at all), a turn typed at once, while the preload is still going, completes without the preload running inside it (the self-check in main.c dies if it does), and the
# answers are byte-identical to the run without preload.
elif scenario in ("repl_preload", "tui_preload"):
    import re
    msgs = ["List the numbers from one to five.", "Now list them in French."]
    bad, info = [], {}
    used_re = re.compile(r"expert cache\s+([\d.]+) GiB of ([\d.]+) GiB used")

    def used_of(text):
        m = used_re.search(text)
        return (float(m.group(1)), float(m.group(2))) if m else None
    if scenario == "repl_preload":
        def run(mode):
            ids = ids_path("preload_" + mode)
            if os.path.exists(ids): os.unlink(ids)
            env = dict(os.environ, SLUICE_TEST_REPL="1", SLUICE_TEST_DUMP_HISTORY=ids, SLUICE_TEST_IDLE_LOG="1", SLUICE_TEST_PRELOAD_SYNC="1")
            argv = [sluice, "-m", model, "-i", "-P", "chat", "--temp", "0", "-c", "4096", "--cache-mib", "4096", "-n", "20", "--think", "off", "--tools", "off", "--grow-background", "on", "--preload-hot", mode]
            r = subprocess.run(argv, input=("/stats\n" + "\n".join(msgs) + "\n").encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=600)
            if r.returncode != 0: bad.append("%s: exit %d: %s" % (mode, r.returncode, r.stderr[-300:]))
            out = r.stdout.decode(errors="replace")
            used = used_of(out)
            if used is None and "started small and is growing" in out: used = (0.0, 0.0)  # the cache has not grown yet: nothing in it (without the preload nothing waits for the growth)
            return {"ids": ids, "used": used, "err": r.stderr.decode(errors="replace")}
        info["off"], info["on"] = run("off"), run("on")
        u_off, u_on = info["off"]["used"], info["on"]["used"]
        if not u_off or not u_on: bad.append("no 'expert cache X GiB of Y GiB used' line in /stats (%r, %r)" % (u_off, u_on))
        else:
            if u_off[0] > 0.3: bad.append("without the preload the cache holds %.2f GiB before the first prompt" % u_off[0])
            if u_on[0] < 0.9 * u_on[1]: bad.append("with the preload the cache holds %.2f of %.2f GiB before the first prompt" % u_on)
        if "preload:" not in info["on"]["err"]: bad.append("no 'preload:' line in the log")
        if "preload:" in info["off"]["err"]: bad.append("--preload-hot off still preloaded")
        print("expert cache before the first prompt: off %r, on %r" % (u_off, u_on))
    else:
        def run(mode, hurry):
            ids = ids_path("tpreload_%s_%d" % (mode, hurry))
            if os.path.exists(ids): os.unlink(ids)
            env = {"SLUICE_TEST_DUMP_HISTORY": ids, "SLUICE_TEST_ASSERT_NO_IMPORT": "1", "SLUICE_TEST_IDLE_LOG": "1"}
            s = Session(["-n", "20", "--stats", "--think", "off", "--grow-background", "on", "--preload-hot", mode], env)
            if not s.wait_for(b"/help lists the commands", timeout=240): result(False, "no first frame")
            r = {"ids": ids, "used": None}
            if not hurry and mode == "on":  # nobody types: the cache fills by itself; /stats (a command) looks at it
                end = time.time() + 60
                while time.time() < end:
                    time.sleep(2.0)
                    mark = len(s.out)
                    s.send(b"/stats\r")
                    s.wait_for(b"expert cache", start=mark, timeout=30)
                    settle(s, 0.4)
                    r["used"] = used_of("\n".join(screen_of(s).lines()))
                    s.send(b"\x1b")
                    settle(s, 0.3)
                    if r["used"] and r["used"][0] >= 0.9 * r["used"][1]: break
            for i, m in enumerate(msgs):
                mark = len(s.out)
                s.send(m.encode() + ENTER)
                if not s.wait_for(b"turn %d:" % (i + 1), start=mark, timeout=240):
                    s.finish(timeout=5)
                    result(False, "%s: turn %d did not complete (%r)" % (mode, i + 1, s.out[-300:]))
                settle(s, 0.5)
            s.send(b"/quit\r")
            tui_end(s, bad)
            return r
        ref = run("off", 0)
        auto = run("on", 0)
        hurry = run("on", 1)
        if not auto["used"] or auto["used"][0] < 0.9 * auto["used"][1]: bad.append("nobody typing: the cache did not fill from the hot list (%r)" % (auto["used"],))
        a = open(ref["ids"]).read().split() if os.path.exists(ref["ids"]) else []
        if len(a) < 40: bad.append("the reference context has only %d tokens" % len(a))
        for name, r in (("filled by itself", auto), ("hurried", hurry)):
            b = open(r["ids"]).read().split() if os.path.exists(r["ids"]) else []
            if a != b: bad.append("%s: the answers differ from the run without preload (%d against %d tokens)" % (name, len(b), len(a)))
        print("expert cache used with the preload and nobody typing: %r" % (auto["used"],))
    if scenario == "repl_preload":
        a = open(info["off"]["ids"]).read().split() if os.path.exists(info["off"]["ids"]) else []
        b = open(info["on"]["ids"]).read().split() if os.path.exists(info["on"]["ids"]) else []
        if len(a) < 40: bad.append("the reference context has only %d tokens" % len(a))
        if a != b: bad.append("the answers differ with the preload (%d against %d tokens)" % (len(b), len(a)))
    result(not bad, "; ".join(bad))

elif scenario in ("tui_equal", "tui_equal:think"):
    # two greedy turns: the context of --tui holds the same token ids as -i's
    msgs = ["List the numbers from one to five.", "Now list them in French."]
    think = "on" if scenario.endswith(":think") else "off"  # with thinking on the reply goes through the thinking block of the pane
    flags = ["-P", "chat", "--temp", "0", "-c", "4096", "--cache-mib", "4096", "-n", "20" if think == "off" else "60", "--think", think]
    ids_i, ids_t = ids_path("equal_i" + scenario[9:].replace(":", "_")), ids_path("equal_t" + scenario[9:].replace(":", "_"))
    for f in (ids_i, ids_t):
        if os.path.exists(f): os.unlink(f)
    env = dict(os.environ, SLUICE_TEST_DUMP_HISTORY=ids_i)
    r = subprocess.run([sluice, "-m", model, "-i"] + flags, input=("\n".join(msgs) + "\n").encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=600)
    if r.returncode != 0: result(False, "the -i run exited %d" % r.returncode)
    s = Session(["-n", "20" if think == "off" else "60", "--stats", "--think", think], {"SLUICE_TEST_DUMP_HISTORY": ids_t})
    if not s.wait_for(b"/help lists the commands", timeout=240): result(False, "no first frame")
    settle(s, 0.5)
    for i, m in enumerate(msgs):
        mark = len(s.out)
        s.send(m.encode() + ENTER)
        if not s.wait_for(b"turn %d:" % (i + 1), start=mark, timeout=240): result(False, "turn %d did not complete" % (i + 1))
        settle(s, 0.5)
    s.send(b"/quit\r")
    bad = []
    tui_end(s, bad)
    a = open(ids_i).read().split() if os.path.exists(ids_i) else []
    b = open(ids_t).read().split() if os.path.exists(ids_t) else []
    if len(a) < 40: bad.append("the -i context has only %d tokens" % len(a))
    if a != b: bad.append("the contexts differ: -i %d tokens, --tui %d tokens" % (len(a), len(b)))
    result(not bad, "; ".join(bad))

# ---- U2: conversation rendering and panels. A reply is fed from a file (the hook SLUICE_TEST_TUI_FEED and the command /feed; no model needed for the text,
# but the model is loaded as in every tui scenario). Markers in the file: \x01B \x01E begin and end a thinking block, \x01H holds until Ctrl-C, \x01T ends a piece (a token),
# \x01S writes 300 KB to stderr.
import unicodedata
BOLD, ITAL, INV, DIM, CYAN = 1, 2, 4, 8, 16
PANE = ROWS - 3


def cw(ch):
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def wrap(text, width=COLS, hang=0):
    rows, cur, col = [], "", 0
    for ch in text:
        w = cw(ch)
        if col + w > width:
            rows.append(cur)
            cur, col = " " * hang, hang
        cur += ch
        col += w
    rows.append(cur)
    return rows


def feed_start(extra=None, env=None):
    path = os.path.join(outdir, "feed_%s.txt" % scenario.replace(":", "_"))
    e = {"SLUICE_TEST_TUI_FEED": path, "SLUICE_TEST_TUI_FEED_MS": "0"}
    e.update(env or {})
    return tui_start(extra if extra is not None else ["-n", "2", "--think", "off"], e), path


def wait_idle(s, timeout=60):
    """The box is back (cursor shown in the last frame) and the output is quiet."""
    end = time.time() + timeout
    while time.time() < end:
        settle(s, 0.4, timeout=5)
        i = s.out.rfind(b"\x1b[?25l\x1b[0m")
        if i >= 0 and b"\x1b[?25h" in s.out[i:]: return True
    return False


def run_feed(s, path, data, hold=False, timeout=60):
    open(path, "wb").write(data)
    s.send(b"/feed\r")
    if hold:  # the reply is held and the bar redraws every 250 ms, so the output never goes quiet: wait a fixed second
        global HOLD
        HOLD = True
        end = time.time() + 1.2
        while time.time() < end: s.pump(0.05)
        return True
    return wait_idle(s, timeout)


HOLD = False  # a reply is held: the bar redraws all the time, so the last frame may be half written


def shot(s):
    """The screen now: the whole output once it is quiet; while a reply is held, the screen after the last complete frame."""
    return snap(s) if HOLD else screen_of(s)


def pane_of(s):
    sc = shot(s)
    return sc, sc.lines()[:PANE]


def find_row(lines, text, start=0):
    for i in range(start, len(lines)):
        if lines[i] == text: return i
    return -1


def stop_reply(s):
    global HOLD
    HOLD = False
    s.send(b"\x03")
    return wait_idle(s)


def quit_session(s, bad):
    s.send(b"\x15/quit\r")
    tui_end(s, bad)


if scenario == "tui_md":
    # light markdown, rendered while the text streams in one-byte pieces: headings, lists with a hanging indent, code frame without reflow, inline marks, CJK, a fence that closes
    s, path = feed_start(env={"SLUICE_TEST_TUI_FEED_CHUNK": "1"})
    bad = []
    item = "- 日本語の項目日本語の項目日本語の項目日本語の項目日本語の項目 and then a long tail of ordinary words that wraps past the right edge of the pane"
    code = "x = 1  # " + "long " * 20 + "end"
    text = "\n".join(["# Title", "Some **bold** and *ital* and `code` here, 100% plain: 2 * 3 * 4.", "- item one", item, "1. first", "2) second", "```py", code, "```", "after **close** ok", "unclosed **mark and `tick"]) + "\n"
    if not run_feed(s, path, text.encode()): result(False, "the feed did not finish")
    sc, L = pane_of(s)
    i = find_row(L, "> /feed")
    if i < 0: result(False, "no '> /feed' row: %r" % L)
    want = ["Title", "Some bold and ital and code here, 100% plain: 2 * 3 * 4.", "• item one"]
    want += wrap("• " + item[2:], COLS, 2)
    want += ["1. first", "2) second", "┌─ py", ("│ " + code)[:COLS], "└─", "after close ok", "unclosed **mark and `tick"]
    got = L[i + 1:i + 1 + len(want)]
    if got != want: bad.append("rows differ:\n  got  %r\n  want %r" % (got, want))
    else:
        r = i + 1
        def at(row, sub, text_row): return text_row.index(sub)
        if sc.attrs(r, 0, 5) != {BOLD}: bad.append("heading not bold: %r" % sc.attrs(r, 0, 5))
        t = want[1]
        b0, i0, c0 = t.index("bold"), t.index("ital"), t.index("code")
        if sc.attrs(r + 1, b0, b0 + 4) != {BOLD}: bad.append("**bold** attrs %r" % sc.attrs(r + 1, b0, b0 + 4))
        if sc.attrs(r + 1, i0, i0 + 4) != {ITAL}: bad.append("*ital* attrs %r" % sc.attrs(r + 1, i0, i0 + 4))
        if sc.attrs(r + 1, c0, c0 + 4) != {INV}: bad.append("`code` attrs %r" % sc.attrs(r + 1, c0, c0 + 4))
        if sc.attrs(r + 1, 0, b0) != {0}: bad.append("plain text before the marks has attrs %r" % sc.attrs(r + 1, 0, b0))
        n_item = len(wrap("• " + item[2:], COLS, 2))
        if n_item < 2: bad.append("the CJK item did not wrap (%d rows)" % n_item)
        fr = r + 3 + n_item + 2
        if sc.attrs(fr, 0, 5) != {DIM}: bad.append("frame top not dim: %r" % sc.attrs(fr, 0, 5))
        if sc.attrs(fr + 1, 2, 10) != {0} or sc.attrs(fr + 1, 0, 1) != {DIM}: bad.append("code row attrs %r %r" % (sc.attrs(fr + 1, 0, 1), sc.attrs(fr + 1, 2, 10)))
        if sc.attrs(fr + 2, 0, 2) != {DIM}: bad.append("frame bottom not dim")
        cl = fr + 3
        if sc.attrs(cl, 6, 11) != {BOLD}: bad.append("text after the closed fence not rendered as markdown (bold %r)" % sc.attrs(cl, 6, 11))
        if sc.attrs(cl + 1, 0, 10) != {0}: bad.append("an unclosed mark was styled: %r" % sc.attrs(cl + 1, 0, 10))
    # the conversation is untouched: the box is empty, nothing was sent to the model
    if ctx_of(sc) != 0: bad.append("the context changed (%d)" % ctx_of(sc))
    quit_session(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_md_stream":
    # a fence that is not closed yet while the reply streams renders as code (the rest of the text, marks included, stays literal); the held reply is then stopped
    s, path = feed_start()
    bad = []
    run_feed(s, path, b"Intro line\n```c\nint x = 1;\n**not bold yet** and `half\x01H", hold=True)
    sc, L = pane_of(s)
    i = find_row(L, "Intro line")
    if i < 0 or L[i + 1:i + 4] != ["┌─ c", "│ int x = 1;", "│ **not bold yet** and `half"]: bad.append("mid-stream rows: %r" % L[max(i, 0):max(i, 0) + 5])
    elif sc.attrs(i + 3, 2, 8) != {0}: bad.append("code in an unclosed fence has attrs %r" % sc.attrs(i + 3, 2, 8))
    if "└─" in L: bad.append("a closing frame was drawn for an unclosed fence")
    if not stop_reply(s): bad.append("Ctrl-C did not end the held reply")
    sc, L = pane_of(s)
    if "(interrupted)" not in L: bad.append("no (interrupted) after Ctrl-C")
    quit_session(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_think":
    # thinking: its last line live while it streams, one dim line once closed, Ctrl-T shows or hides all of them
    s, path = feed_start()
    bad = []
    run_feed(s, path, b"\x01Bfirst\x01Tsecond line\n\x01Tthird\x01H", hold=True)
    sc, L = pane_of(s)
    i = find_row(L, "▸ thinking · 3 tokens")
    if i < 0: result(False, "no live header: %r" % L)
    if L[i + 1] != "  third": bad.append("last line live: %r" % L[i + 1])
    if sc.attrs(i, 0, 21) != {DIM}: bad.append("header attrs %r" % sc.attrs(i, 0, 21))
    if not stop_reply(s): bad.append("Ctrl-C did not end the held reply")
    sc, L = pane_of(s)
    i = find_row(L, "▸ thinking · 3 tokens")
    if i < 0 or L[i + 1] == "  third": bad.append("a closed block still shows its last line: %r" % L[max(i, 0):max(i, 0) + 3])
    run_feed(s, path, b"\x01Bone\x01Ttwo\x01T\x01Ereply **ok**\n")
    sc, L = pane_of(s)
    j = find_row(L, "▸ thinking · 2 tokens")
    if j < 0 or L[j + 1] != "reply ok": bad.append("collapsed block and reply: %r" % L[max(j, 0):max(j, 0) + 3])
    if "onetwo" in " ".join(L): bad.append("a collapsed block shows its text")
    s.send(b"\x14")  # Ctrl-T
    settle(s, 0.5)
    sc, L = pane_of(s)
    j = find_row(L, "▾ thinking · 2 tokens")
    if j < 0 or L[j + 1] != "  onetwo" or L[j + 2] != "reply ok": bad.append("Ctrl-T did not show the block: %r" % L[max(j, 0):max(j, 0) + 3])
    i = find_row(L, "▾ thinking · 3 tokens")
    if i < 0 or L[i + 1:i + 3] != ["  firstsecond line", "  third"]: bad.append("Ctrl-T did not show the older block: %r" % L[max(i, 0):max(i, 0) + 3])
    s.send(b"\x14")
    settle(s, 0.5)
    sc, L = pane_of(s)
    if find_row(L, "▸ thinking · 2 tokens") < 0 or find_row(L, "▸ thinking · 3 tokens") < 0 or "  onetwo" in L: bad.append("the second Ctrl-T did not hide them: %r" % L)
    quit_session(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_typed":
    # keys typed during a reply are not lost: they wait and land in the box when the reply ends; Home with text typed ahead moves the cursor
    s, path = feed_start()
    bad = []
    run_feed(s, path, b"text\x01H", hold=True)
    s.send(b"ab")
    time.sleep(0.2)
    s.send(b"\x1b[H")
    time.sleep(0.2)
    s.send(b"X")
    time.sleep(0.3)
    if not stop_reply(s): bad.append("Ctrl-C did not end the held reply")
    sc, L = pane_of(s)
    box = shot(s).lines()[BOX_ROW]
    if box != "> Xab": bad.append("the box after the reply: %r (wanted '> Xab')" % box)
    quit_session(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_chips":
    # a long paste and a file are chips in the conversation; /paste N opens the paste in a pop-up that Esc closes
    s, path = feed_start()
    bad = []
    note_path = os.path.join(outdir, "chip_note.txt")
    open(note_path, "w").write("line one\nline two\n")
    s.send(b"/feed ")
    send_paste(s, b"p" * 300)
    settle(s, 0.3)
    s.send(b"\r")
    open(path, "wb").write(b"fed\n")
    wait_idle(s)
    sc, L = pane_of(s)
    chip = "[pasted #1 · 300 chars · 1 line]"
    row = "> /feed " + chip
    i = find_row(L, row)
    if i < 0: result(False, "no chip row: %r" % L)
    if sc.attrs(i, 8, 8 + len(chip)) != {BOLD | CYAN}: bad.append("chip attrs %r" % sc.attrs(i, 8, 8 + len(chip)))
    if "p" * 30 in " ".join(L): bad.append("the paste text is in the conversation")
    s.send(b"/file " + note_path.encode() + b"\r")
    settle(s, 0.4)
    s.send(HOME + b"/feed ")
    settle(s, 0.3)
    s.send(b"\r")
    wait_idle(s)
    sc, L = pane_of(s)
    fchip = "> /feed [file #2 chip_note.txt · 18 B]"  # --tui numbers a file chip like a paste, so /paste 2 and a click open it
    fi = find_row(L, fchip)
    if fi < 0: bad.append("no file chip row: %r" % [r for r in L if "feed" in r])
    s.send(b"/paste 1\r")
    settle(s, 0.6)
    sc = shot(s)
    L = sc.lines()
    top = [r for r in L if r.strip().startswith("┌─ pasted #1")]
    if not top: bad.append("no pop-up: %r" % L[:6])
    elif not any("pppppppppp" in r for r in L): bad.append("the paste is not in the pop-up")
    if b"\x1b[?25h" in s.out[s.out.rfind(b"\x1b[?25l\x1b[0m"):]: bad.append("the cursor is shown while a panel is open")
    s.send(b"\x1b")
    wait_idle(s)
    sc = shot(s)
    L = sc.lines()
    if any(r.strip().startswith("┌─") for r in L): bad.append("the pop-up did not close on Esc")
    if "> /paste 1" not in L[:PANE]: bad.append("the command line is not in the conversation")
    if L[BOX_ROW] != ">" or (sc.cx, sc.cy) != (2, BOX_ROW): bad.append("box/cursor after the pop-up: %r %r" % (L[BOX_ROW], (sc.cx, sc.cy)))
    # the file chip: /paste 2 shows the file's content, and so does a click on its chip; Esc closes
    for how in ("cmd", "click"):
        if how == "cmd": s.send(b"/paste 2\r")
        elif fi >= 0: s.send(b"\x1b[<0;12;%dM\x1b[<0;12;%dm" % (fi + 1, fi + 1))
        else: break
        settle(s, 0.6)
        L = shot(s).lines()
        if not any(r.strip().startswith("┌─ file #2 chip_note.txt") for r in L): bad.append("file chip by %s: no pop-up titled with the file: %r" % (how, L[:6]))
        elif not (any("line one" in r for r in L) and any("line two" in r for r in L)): bad.append("file chip by %s: the file's content is not in the pop-up: %r" % (how, L[:8]))
        s.send(b"\x1b")
        wait_idle(s)
        if any(r.strip().startswith("┌─") for r in shot(s).lines()): bad.append("file chip by %s: Esc did not close the pop-up" % how)
        if how == "cmd":
            sc, L = pane_of(s)
            fi = find_row(L, fchip)
    # a click on the paste chip opens the paste too
    pi = find_row(pane_of(s)[1], row)
    if pi >= 0:
        s.send(b"\x1b[<0;14;%dM\x1b[<0;14;%dm" % (pi + 1, pi + 1))
        settle(s, 0.6)
        if not any(r.strip().startswith("┌─ pasted #1") for r in shot(s).lines()): bad.append("a click on the paste chip did not open it")
        s.send(b"\x1b")
        wait_idle(s)
    quit_session(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_panels":
    # F1 help, Ctrl-P preset picker, /stats, /settings, Ctrl-R confirm: each opens over the conversation and closes with Esc; the screen is the same after
    s, path = feed_start(["-n", "2", "--think", "off", "--stats"])
    bad = []
    def panel_rows(sc):
        return [r for r in sc.lines()[:PANE]]
    def closed_ok(why, before):
        wait_idle(s)
        sc = shot(s)
        L = sc.lines()
        if any(r.strip().startswith("┌─") for r in L): bad.append("%s: the panel did not close" % why)
        if L[BOX_ROW] != ">" or (sc.cx, sc.cy) != (2, BOX_ROW): bad.append("%s: box/cursor after closing: %r %r" % (why, L[BOX_ROW], (sc.cx, sc.cy)))
        return sc
    before = shot(s).lines()[:PANE]
    s.send(b"\x1bOP")  # F1
    settle(s, 0.6)
    L = shot(s).lines()
    if not any(r.strip().startswith("┌─ help") for r in L) or not any("Ctrl-P" in r and "preset" in r for r in L) or not any("/stats" in r for r in L): bad.append("F1 help: %r" % L[:12])
    s.send(b"\x1b")
    sc = closed_ok("help", before)
    if sc.lines()[:PANE] != before: bad.append("help: the conversation changed under the panel")
    s.send(b"\x10")  # Ctrl-P
    settle(s, 0.6)
    sc = shot(s)
    L = sc.lines()
    k = [i for i, r in enumerate(L) if r.strip("│ ").startswith("▶ ")]
    names = [r.strip("│ ").strip() for r in L[:PANE] if r.strip().startswith("│ ")]
    if len(k) != 1 or "▶ chat" not in L[k[0]] or "coder" not in " ".join(names) or "planner" not in " ".join(names): bad.append("picker: %r" % L[:8])
    elif sc.attrs(k[0], 3, 9) != {INV}: bad.append("the selected preset is not highlighted")
    s.send(b"\x1b[A")  # Up: planner
    settle(s, 0.4)
    L = shot(s).lines()
    if not any("▶ planner" in r for r in L): bad.append("Up did not select planner: %r" % L[:8])
    s.send(b"\r")
    wait_idle(s)
    sc = shot(s)
    L = sc.lines()
    if "preset planner for the next turns" not in L[:PANE]: bad.append("the picker did not apply planner: %r" % L[:PANE])
    if "planner," not in L[BAR_ROW]: bad.append("bar after the picker: %r" % L[BAR_ROW])
    s.send(b"\x10\x1b[A\x1b[A\x1b[B\x1b")  # coder, back to planner, Esc: nothing applied
    wait_idle(s)
    if "planner," not in shot(s).lines()[BAR_ROW]: bad.append("Esc in the picker applied a preset: %r" % shot(s).lines()[BAR_ROW])
    s.send(b"/stats\r")
    settle(s, 0.6)
    L = shot(s).lines()
    if not any(r.strip().startswith("┌─ stats") for r in L) or not any("conversation" in r for r in L) or not any("expert cache" in r for r in L): bad.append("/stats panel: %r" % L[:12])
    s.send(b"\x1b")
    closed_ok("stats", None)
    s.send(b"/settings\r")
    settle(s, 0.6)
    L = shot(s).lines()
    txt = " ".join(r.strip("│ ").strip() for r in L[:PANE])
    if not any(r.strip().startswith("┌─ settings") for r in L) or "temp" not in txt or "top_p" not in txt or "<-" not in txt or "preset planner" not in txt: bad.append("/settings panel: %r" % L[:12])
    s.send(b"\x1b")
    closed_ok("settings", None)
    s.send(b"\x12")  # Ctrl-R
    settle(s, 0.5)
    L = shot(s).lines()
    if not any(r.strip().startswith("┌─ reset") for r in L) or not any("y = reset" in r for r in L): bad.append("Ctrl-R confirm: %r" % L[:8])
    s.send(b"n")
    closed_ok("reset n", None)
    if "new conversation" in shot(s).lines()[:PANE]: bad.append("n reset the conversation")
    s.send(b"\x12")
    settle(s, 0.4)
    s.send(b"y")
    closed_ok("reset y", None)
    if "new conversation" not in shot(s).lines()[:PANE]: bad.append("y did not reset the conversation: %r" % shot(s).lines()[:PANE])
    # a panel takes every key: a letter typed with it open does not reach the box
    s.send(b"\x1bOP")
    settle(s, 0.4)
    s.send(b"zz")
    s.send(b"\x1b")
    closed_ok("keys", None)
    if shot(s).lines()[BOX_ROW] != ">": bad.append("keys typed with a panel open reached the box: %r" % shot(s).lines()[BOX_ROW])
    quit_session(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_keyhelp":
    # the one-line key help is under the conversation while the box is empty, and gone while text is typed
    s, path = feed_start()
    bad = []
    L = shot(s).lines()
    if "F1 help" not in L[RULE_ROW] or "Ctrl-P" not in L[RULE_ROW] or "Ctrl-T" not in L[RULE_ROW] or "Ctrl-R" not in L[RULE_ROW]: bad.append("no key help with an empty box: %r" % L[RULE_ROW])
    s.send(b"hi")
    settle(s, 0.4)
    L = shot(s).lines()
    if "F1 help" in L[RULE_ROW] or L[BOX_ROW] != "> hi": bad.append("key help with text in the box: %r %r" % (L[RULE_ROW], L[BOX_ROW]))
    quit_session(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_mouse":
    # the wheel scrolls, a click folds a thinking line, Ctrl-Home/End scroll with text in the box; mouse reporting is on from the start and off on the way out
    s, path = feed_start()
    bad = []
    if s.out.count(b"\x1b[?1000h\x1b[?1006h") != 1: bad.append("mouse reporting not switched on once")
    body = b"".join(b"line %02d\n" % n for n in range(40))
    run_feed(s, path, b"\x01Bt1\x01E" + body)
    sc, L0 = pane_of(s)
    if "line 39" not in L0: bad.append("not following after the feed")
    s.send(b"\x1b[<64;10;5M")
    settle(s, 0.5)
    sc, L1 = pane_of(s)
    if L1 == L0 or "scrolled, End follows" not in sc.lines()[PANE]: bad.append("the wheel up did not scroll: %r" % sc.lines()[PANE])
    for _ in range(3): s.send(b"\x1b[<64;10;5M")
    settle(s, 0.5)
    L2 = pane_of(s)[1]
    s.send(b"\x1b[<65;10;5M")
    settle(s, 0.5)
    L3 = pane_of(s)[1]
    if L3 == L2: bad.append("the wheel down did not scroll")
    for _ in range(20): s.send(b"\x1b[<65;10;5M")
    settle(s, 0.6)
    sc, L4 = pane_of(s)
    if "scrolled" in sc.lines()[PANE] or L4 != L0: bad.append("the wheel down to the end did not resume following")
    s.send(b"abc")
    s.send(b"\x1b[1;5H")  # Ctrl-Home
    settle(s, 0.5)
    sc, L5 = pane_of(s)
    if "context 4,096 tokens" not in L5[0] or shot(s).lines()[BOX_ROW] != "> abc": bad.append("Ctrl-Home with text in the box: %r %r" % (L5[0], shot(s).lines()[BOX_ROW]))
    j = find_row(L5, "▸ thinking · 1 tokens")
    if j < 0: bad.append("no thinking header at the top: %r" % L5)
    else:
        s.send(b"\x1b[<0;5;%dM\x1b[<0;5;%dm" % (j + 1, j + 1))
        settle(s, 0.5)
        L6 = pane_of(s)[1]
        if L6[j] != "▾ thinking · 1 tokens" or L6[j + 1] != "  t1": bad.append("a click did not open the block: %r" % L6[j:j + 2])
        s.send(b"\x1b[<0;5;%dM\x1b[<0;5;%dm" % (j + 1, j + 1))
        settle(s, 0.5)
        if pane_of(s)[1][j] != "▸ thinking · 1 tokens": bad.append("a second click did not close the block")
        s.send(b"\x1b[<0;5;%dM\x1b[<0;5;%dm" % (j + 3, j + 3))  # a click on ordinary text does nothing
        settle(s, 0.4)
        if pane_of(s)[1][j] != "▸ thinking · 1 tokens": bad.append("a click on text changed the block")
    s.send(b"\x1b[1;5F")  # Ctrl-End
    settle(s, 0.5)
    if pane_of(s)[1] != L0: bad.append("Ctrl-End did not follow")
    s.send(b"\x15/quit\r")
    tui_end(s, bad)
    if not s.out.endswith(LEAVE_MOUSE): bad.append("not left with mouse reporting off last: %r" % s.out[-60:])
    if s.out.rfind(b"\x1b[?1000l") < s.out.rfind(b"\x1b[?1000h") or s.out.rfind(b"\x1b[?1006l") < s.out.rfind(b"\x1b[?1006h"): bad.append("mouse reporting not switched off after on")
    # --tui-mouse off: never switched on, the plain leave sequence
    s2 = Session(["-n", "2", "--think", "off", "--tui-mouse", "off"])
    if not s2.wait_for(b"/help lists the commands", timeout=240): result(False, "no first frame (mouse off)")
    settle(s2, 0.5)
    s2.send(b"\x1b[<64;10;5M")
    settle(s2, 0.3)
    s2.send(b"/quit\r")
    tui_end(s2, bad)
    if b"\x1b[?1000h" in s2.out or b"\x1b[?1006h" in s2.out: bad.append("--tui-mouse off still switched mouse reporting on")
    if not s2.out.endswith(LEAVE): bad.append("--tui-mouse off: not left with the plain sequence: %r" % s2.out[-60:])
    result(not bad, "; ".join(bad))

elif scenario == "tui_stderr":
    # the captured stderr is bounded while the session runs and the replay says how much was cut
    s, path = feed_start()
    bad = []
    def memfd_size(pid):
        for fd in os.listdir("/proc/%d/fd" % pid):
            try:
                if "sluice-stderr" in os.readlink("/proc/%d/fd/%s" % (pid, fd)): return os.stat("/proc/%d/fd/%s" % (pid, fd)).st_size
            except OSError:
                pass
        return -1
    run_feed(s, path, b"x\x01S\x01H", hold=True)
    time.sleep(2.5)
    s.pump(0.2)
    size = memfd_size(s.pid)
    if size < 0: bad.append("no stderr capture file found")
    elif size > 80 * 1024: bad.append("the captured stderr is %d bytes after 300 KB were written" % size)
    if not stop_reply(s): bad.append("Ctrl-C did not end the held reply")
    s.send(b"\x15/quit\r")
    tui_end(s, bad)
    out = s.out[s.out.rfind(LEAVE_MOUSE):]
    if b"bytes of earlier error output were cut]" not in out: bad.append("no note about the cut stderr after the screen was left")
    if b"stderr line 299" not in out: bad.append("the newest stderr line is missing")
    if b"stderr line 000" in out: bad.append("the oldest stderr line was kept")
    if len(out) > 100 * 1024: bad.append("the replay is %d bytes" % len(out))
    result(not bad, "; ".join(bad))

elif scenario == "tui_pollgap":
    # measurement (not a limit): the gap between two ticks of the key poll during a real reply
    log = os.path.join(outdir, "pollgap.log")
    s = tui_start(["--ignore-eos", "-n", "150", "--stats", "--think", "off"], {"SLUICE_TEST_POLL_LOG": log})
    bad = []
    mark = len(s.out)
    s.send(b"Write a story about a lighthouse.\r")
    if not s.wait_for(b"turn 1:", start=mark, timeout=240) or not wait_idle(s): bad.append("the turn did not complete")
    s.send(b"\x15/quit\r")
    tui_end(s, bad)
    rows = [l.split() for l in open(log).read().splitlines()] if os.path.exists(log) else []
    for live, name in ((1, "generation"), (0, "prefill and idle")):
        g = sorted(float(a) for a, b in rows if int(b) == live)
        if not g:
            if live: bad.append("no %s ticks logged" % name)
            continue
        pct = lambda p: g[min(len(g) - 1, int(p * len(g)))]
        print("pollgap %s: n=%d p50=%.1f p90=%.1f p99=%.1f max=%.1f ms, over 100 ms: %d, over 300 ms: %d" % (name, len(g), pct(0.5), pct(0.9), pct(0.99), g[-1], sum(1 for v in g if v > 100), sum(1 for v in g if v > 300)))
    result(not bad, "; ".join(bad))

elif scenario in ("tui_leak:ctrlc", "tui_leak:sigint"):
    # a half sequence ESC [ 5 sent during a reply and nothing after it: when the reply ends the box is empty (no byte of the stale sequence was typed). The box is read before anything clears it.
    s, path = feed_start()
    bad = []
    run_feed(s, path, b"text\x01H", hold=True)
    s.send(b"\x1b[5")
    time.sleep(0.4)
    if scenario.endswith("ctrlc"): s.send(b"\x03")
    else: os.kill(s.pid, signal.SIGINT)
    HOLD = False
    if not wait_idle(s): bad.append("the held reply did not end")
    box = shot(s).lines()[BOX_ROW]
    if box != ">": bad.append("box after the reply: %r (wanted '>')" % box)
    quit_session(s, bad)
    result(not bad, "; ".join(bad))

elif scenario in ("tui_reset:cmd", "tui_reset:ctrlr"):
    # a new conversation empties the pane (old messages, replies, stats lines, the start line) and the context counter starts again; the next turn works
    s, feed_path = feed_start(["-n", "6", "--stats", "--think", "off"])
    bad = []
    def turn(msg, n):
        mark = len(s.out)
        s.send(msg + b"\r")
        return s.wait_for(b"turn %d:" % n, start=mark, timeout=240) and wait_idle(s)
    if not (turn(b"Say the word zebra.", 1) and turn(b"Say the word otter.", 2)): result(False, "the turns did not complete")
    old = [r for r in screen_of(s).lines()[:PANE] if r.strip()]
    if not any("zebra" in r for r in old) or not any("otter" in r for r in old) or len(old) < 6: result(False, "no conversation to clear: %r" % old)
    if ctx_of(screen_of(s)) <= 0: bad.append("the context counter did not move")
    # a reply longer than the pane, then the view is scrolled up: the reset must bring the view back to the top of the new conversation, following again
    run_feed(s, feed_path, b"".join(b"fed line %02d\n" % n for n in range(60)))
    s.send(PGUP + PGUP)
    settle(s, 0.5)
    if "scrolled, End follows" not in screen_of(s).lines()[PANE]: bad.append("the pane did not scroll up before the reset: %r" % screen_of(s).lines()[PANE])
    if scenario.endswith("cmd"): s.send(b"/reset\r")
    else:
        s.send(b"\x12")
        settle(s, 0.5)
        s.send(b"y")
    wait_idle(s)
    sc = screen_of(s)
    L = sc.lines()[:PANE]
    left = [r for r in old if r in L]
    if left: bad.append("old rows are still in the pane: %r" % left)
    if "zebra" in " ".join(L) or "otter" in " ".join(L): bad.append("an old message is still in the pane: %r" % L[:6])
    if [r for r in L if r.strip()] != ["new conversation"]: bad.append("the pane after the reset: %r" % [r for r in L if r.strip()])
    if ctx_of(sc) != 0: bad.append("the context counter after the reset is %d" % ctx_of(sc))
    if "scrolled" in sc.lines()[PANE]: bad.append("still scrolled after the reset: %r" % sc.lines()[PANE])
    if L[0] != "new conversation": bad.append("the new conversation does not start at the top of the pane: %r" % L[:3])
    if not turn(b"Say the word fox.", 3): bad.append("the first turn of the new conversation did not complete")
    elif ctx_of(screen_of(s)) <= 0 or not any("fox" in r for r in screen_of(s).lines()[:PANE]): bad.append("the new conversation does not work")
    quit_session(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_utf8":
    # multi-byte characters split at every byte boundary across token callbacks (one byte per piece), in thinking and in the reply, with the think-close tag right after and
    # right before an emoji: nothing is lost or garbled while streaming, after the block closes, and after Ctrl-T folds and unfolds it
    s, path = feed_start(env={"SLUICE_TEST_TUI_FEED_CHUNK": "1"})
    bad = []
    run_feed(s, path, "\x01Bpre 😀 日本</think>\x01E😀 post 日本語 é\n".encode())
    run_feed(s, path, "\x01Ba😀</think>\x01E😀b\n".encode())
    n1, n2 = len("pre 😀 日本</think>".encode()), len("a😀</think>".encode())
    def check(expanded, why):
        L = pane_of(s)[1]
        mark = "▾" if expanded else "▸"
        h1, h2 = find_row(L, "%s thinking · %d tokens" % (mark, n1)), find_row(L, "%s thinking · %d tokens" % (mark, n2))
        if h1 < 0 or h2 < 0: bad.append("%s: headers: %r" % (why, L)); return
        r1 = h1 + 1
        if expanded:
            if L[h1 + 1] != "  pre 😀 日本": bad.append("%s: thinking text 1: %r" % (why, L[h1 + 1]))
            r1 += 1
            if L[h2 + 1] != "  a😀": bad.append("%s: thinking text 2: %r" % (why, L[h2 + 1]))
        if L[r1] != "😀 post 日本語 é": bad.append("%s: reply 1: %r" % (why, L[r1]))
        if "😀b" not in L: bad.append("%s: reply 2 missing: %r" % (why, L))
    check(False, "after the feed")
    s.send(b"\x14")
    settle(s, 0.5)
    check(True, "after Ctrl-T")
    s.send(b"\x14")
    settle(s, 0.5)
    check(False, "after Ctrl-T again")
    quit_session(s, bad)
    result(not bad, "; ".join(bad))

elif scenario == "tui_stderr:burst":
    # another thread writes to stderr all the time while the capture is trimmed: the replay has no NUL bytes (no hole where the file was cut) and the cut is reported
    s, path = feed_start(env={"SLUICE_TEST_TRIM_PAUSE_US": "30000"})
    bad = []
    run_feed(s, path, b"x\x01W\x01H", hold=True)
    def memfd_path(pid):
        for fd in os.listdir("/proc/%d/fd" % pid):
            try:
                if "sluice-stderr" in os.readlink("/proc/%d/fd/%s" % (pid, fd)): return "/proc/%d/fd/%s" % (pid, fd)
            except OSError:
                pass
        return None
    holes, reads = 0, 0
    end = time.time() + 4.5
    while time.time() < end:  # the capture file itself, between the trims (a hole made by a trim stays in it until the next trim)
        s.pump(0.1)
        mp = memfd_path(s.pid)
        if mp:
            try:
                data = open(mp, "rb").read()
            except OSError:
                continue
            reads += 1
            if b"\x00" in data: holes += 1
    if reads < 20: bad.append("the capture file was read only %d times" % reads)
    if holes: bad.append("the capture file had NUL bytes in %d of %d reads" % (holes, reads))
    if not stop_reply(s): bad.append("Ctrl-C did not end the held reply")
    s.send(b"\x15/quit\r")
    tui_end(s, bad)  # also fails on any NUL byte in the output
    out = s.out[s.out.rfind(LEAVE_MOUSE):]
    if b"\x00" in out: bad.append("NUL bytes in the replay")
    if b"bytes of earlier error output were cut]" not in out: bad.append("no note about the cut stderr")
    if b"burst line" not in out: bad.append("no burst line in the replay")
    if len(out) > 100 * 1024: bad.append("the replay is %d bytes" % len(out))
    result(not bad, "; ".join(bad))

elif scenario == "tui_stderr:marks":
    # lines written to stderr by another thread while the trim waits (SLUICE_TEST_TRIM_PAUSE_US holds the window between its first fstat and the dup2 open): every one is in the replay exactly once
    s, path = feed_start(env={"SLUICE_TEST_TRIM_PAUSE_US": "500000"})
    bad = []
    run_feed(s, path, b"x\x01M\x01H", hold=True)
    time.sleep(5.0)  # the filler, the first trim (within a second, then half a second of pause) and 3000 lines at one a millisecond
    s.pump(0.2)
    if not stop_reply(s): bad.append("Ctrl-C did not end the held reply")
    s.send(b"\x15/quit\r")
    tui_end(s, bad)
    import re
    out = s.out[s.out.rfind(LEAVE_MOUSE):]
    seen = {}
    for m in re.finditer(rb"MARKER (\d{5})\n", out.replace(b"\r\n", b"\n")):
        seen[int(m.group(1))] = seen.get(int(m.group(1)), 0) + 1
    missing = [n for n in range(3000) if n not in seen]
    twice = [n for n, c in seen.items() if c != 1]
    if missing: bad.append("%d of 3000 marker lines are missing from the replay (first %r, last %r)" % (len(missing), missing[:3], missing[-3:]))
    if twice: bad.append("%d marker lines appear more than once" % len(twice))
    if b"bytes of earlier error output were cut]" not in out: bad.append("no note about the cut stderr (the trim did not run)")
    result(not bad, "; ".join(bad))

elif scenario == "tui_smallpanel":
    # U3a: a panel opened in a pane under 4 rows is a "terminal too small" line (not an invisible panel that takes the keys); Esc closes it
    s = tui_start()
    bad = []
    fcntl.ioctl(s.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 6, 40, 0, 0))
    os.kill(s.pid, signal.SIGWINCH)
    settle(s, 0.6)
    mark = len(s.out)
    s.send(b"\x1bOP")  # F1
    settle(s, 0.6)
    sc = Screen(6, 40)
    sc.feed(s.out[mark:])
    if "terminal too small - Esc closes" not in sc.lines()[0]: bad.append("no 'terminal too small' line for the panel in a 3-row pane: %r" % sc.lines())
    mark = len(s.out)
    s.send(b"\x1b")
    settle(s, 0.6)
    sc = Screen(6, 40)
    sc.feed(s.out[mark:])
    if "terminal too small" in " ".join(sc.lines()): bad.append("Esc did not close the panel: %r" % sc.lines())
    s.send(b"/quit\r")
    tui_end(s, bad)
    result(not bad, "; ".join(bad))

elif scenario in ("tui_tools:off", "tui_tools:auto", "tui_tools:ask", "ed_tools:auto", "ed_tools:ask"):
    # U3: the tools and their approval in the UIs without a model turn: the user runs them with /tool (the same checks and approval as the model's calls)
    mode = scenario.split(":")[1]
    root = os.path.join(outdir, "tools_root_" + mode)
    import shutil
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, "sub"))
    open(os.path.join(root, "a.txt"), "w").write("alpha\nbeta\ngamma\n")
    open(os.path.join(root, "sub", "b.c"), "w").write("int main(void) { return 0; }\n")
    open(os.path.join(root, ".env"), "w").write("SECRET=1\n")
    os.symlink("/etc", os.path.join(root, "link_out"))
    # secrets and hidden files below the root (the markers show up in a result when something is read that must not be)
    for d, f, tok in ((".git", "config", "TOKEN_GITCFG"), (".git", "HEAD", "TOKEN_HEAD"), (".ssh", "key", "TOKEN_SSH"), ("sub/.ssh", "k2", "TOKEN_SSH2"), (".config/gh", "hosts.yml", "TOKEN_GH"), ("sub", ".env", "TOKEN_NESTED"),
                      ("sub/.git", "config", "TOKEN_NESTED_GIT"), ("sub", "id_rsa", "TOKEN_IDRSA")):
        os.makedirs(os.path.join(root, d), exist_ok=True)
        open(os.path.join(root, d, f), "w").write(tok + "\n")
    open(os.path.join(root, ".envrc"), "w").write("TOKEN_ENVRC\n")
    tui = scenario.startswith("tui_")
    flags = ["--tools", "off" if mode == "off" else ("ask" if mode == "ask" else "auto"), "--tools-root", root, "-n", "2", "--think", "off"]
    bad = []
    if tui: s = tui_start(flags)
    else:
        s = Session(flags)
        if not ready(s): result(False, "no prompt")
    def nap(sec):  # sleep and read the terminal (the screen is what the output says)
        end = time.time() + sec
        while time.time() < end: s.pump(0.05)
    def cmd(line, expect, timeout=30):
        mark = len(s.out)
        s.send(line + ENTER)
        ok = s.wait_for(expect, start=mark, timeout=timeout)
        settle(s, 0.5)
        return ok
    def rows():
        return [r for r in screen_of(s).lines()]
    def esc():
        s.send(b"\x1b")
        settle(s, 0.5)
    def prompt_shown():
        return any("allow this call?" in r for r in rows()) if tui else b"allow this call?" in s.out[-400:]
    if mode == "off":
        mark = len(s.out)
        s.send(b"/tool read_file path=a.txt\r")
        s.wait_for(b"unknown command", start=mark, timeout=30)
        settle(s, 0.5)
        if not any("unknown command '/tool'" in r for r in rows()) and b"unknown command '/tool'" not in s.out[mark:]: bad.append("--tools off: /tool is not an unknown command")
    elif mode == "auto":
        if not cmd(b"/tool read_file path=a.txt", b"[result #1" if tui else b"[tool 1] ran"): bad.append("no result line for an ordinary file")
        if tui:
            if not any("1: alpha" in r for r in rows()): bad.append("the result is not in the panel opened by /tool")
            esc()
            R = rows()
            if not any(r.startswith("▸ tool 1 · read_file path=a.txt") for r in R) or not any("[result #1 · ran · 3 lines" in r for r in R): bad.append("tool lines: %r" % [r for r in R if "tool" in r or "result" in r])
        else:
            if b"1: alpha" not in s.out: bad.append("-i did not print the result of /tool")
        cmd(b"/tool list_dir", b"[result #2" if tui else b"[tool 2] ran")
        txt = "\n".join(rows())
        if "a.txt" not in txt or "sub/" not in txt or ".env" in txt or "hidden or secret entries not listed" not in txt: bad.append("list_dir shows a hidden entry or lacks the note: %r" % rows()[:10])
        if tui: esc()
        # a secret file asks: no, then yes, then always
        s.send(b"/tool read_file path=.env\r")
        nap(1.0)
        if not prompt_shown(): bad.append("no approval prompt for .env: %r" % rows()[-4:])
        s.send(b"n")
        settle(s, 0.8)
        txt = "\n".join(rows()) if tui else s.out.decode("utf-8", "ignore")
        if "not allowed" not in txt and "did not allow" not in txt: bad.append("n did not deny the call")
        if "SECRET=1" in txt: bad.append("the secret was shown after n")
        if tui: esc()
        s.send(b"/tool read_file path=.env\r")
        nap(1.0)
        if not prompt_shown(): bad.append("no second approval prompt")
        s.send(b"y")
        settle(s, 0.8)
        if "SECRET=1" not in ("\n".join(rows()) if tui else s.out.decode("utf-8", "ignore")): bad.append("y did not read the file")
        if tui: esc()
        s.send(b"/tool read_file path=.env\r")
        nap(1.0)
        s.send(b"a")
        settle(s, 0.8)
        if tui: esc()
        mark = len(s.out)
        s.send(b"/tool read_file path=.env\r")
        nap(1.2)
        if prompt_shown() and (b"allow this call?" in s.out[mark:] or tui): bad.append("asked again after always")
        if tui: esc()
        # outside the root: refused whatever is said
        for path in (b"/etc/passwd", b"link_out/passwd", b"../x"):
            mark = len(s.out)
            s.send(b"/tool read_file path=" + path + b"\r")
            nap(1.0)
            if prompt_shown() and b"allow this call?" in s.out[mark:]: bad.append("%s asked instead of being refused" % path)
            txt = "\n".join(rows()) if tui else s.out[mark:].decode("utf-8", "ignore")
            if "refused" not in txt: bad.append("%s was not refused: %r" % (path, txt[-200:]))
            if tui: esc()
        if tui:
            s.send(b"/result 1\r")
            settle(s, 0.8)
            if not any("1: alpha" in r for r in rows()): bad.append("/result 1 does not show the first result")
            esc()
            s.send(b"/result 99\r")
            settle(s, 0.6)
            if not any("no tool result #99" in r for r in rows()): bad.append("/result 99: no message")
    elif mode == "ask":
        s.send(b"/tool read_file path=a.txt\r")
        nap(1.0)
        if not prompt_shown(): bad.append("--tools ask: no prompt for an ordinary file")
        s.send(b"y")
        settle(s, 0.8)
        if "1: alpha" not in ("\n".join(rows()) if tui else s.out.decode("utf-8", "ignore")): bad.append("y did not run the call")
        if tui: esc()
        s.send(b"/tool find_files pattern=*.c\r")
        nap(1.0)
        if not prompt_shown(): bad.append("--tools ask: no prompt for the next call")
        s.send(b"a")
        settle(s, 0.8)
        if tui: esc()
        mark = len(s.out)
        s.send(b"/tool find_files pattern=*.txt\r")
        nap(1.2)
        if b"allow this call?" in s.out[mark:]: bad.append("find_files asked again after always")
        if tui: esc()
        # a yes to a call that asks only because every call asks does not open hidden or secret files (the stricter mode is never the weaker one)
        for line, label in ((b"/tool search text=TOKEN", "search at the root"), (b"/tool list_dir", "list_dir at the root")):
            mark = len(s.out)
            s.send(line + b"\r")
            nap(1.0)
            s.send(b"y")
            nap(1.0)
            txt = "\n".join(rows()) if tui else s.out[mark:].decode("utf-8", "ignore")
            for t in ("TOKEN_GITCFG", "TOKEN_SSH", "TOKEN_GH", "TOKEN_ENVRC", "TOKEN_NESTED", "TOKEN_IDRSA", "TOKEN_HEAD"):
                if t in txt: bad.append("ask mode, y to %s: %s was shown" % (label, t))
            if label.startswith("list_dir") and any(n in txt for n in (".git", ".ssh", ".envrc", ".config", "id_rsa")): bad.append("ask mode, y to list_dir: a hidden or secret name was listed: %r" % txt[-300:])
            if tui: esc()
        s.send(b"/tool search text=TOKEN\r")  # always for search:any, then the same again
        nap(1.0)
        s.send(b"a")
        nap(1.0)
        if tui: esc()
        mark = len(s.out)
        s.send(b"/tool search text=TOKEN\r")
        nap(1.2)
        txt = "\n".join(rows()) if tui else s.out[mark:].decode("utf-8", "ignore")
        if any(t in txt for t in ("TOKEN_GITCFG", "TOKEN_SSH", "TOKEN_GH", "TOKEN_ENVRC", "TOKEN_NESTED", "TOKEN_IDRSA")): bad.append("ask mode, always: a secret was shown")
        if tui: esc()
    if mode == "auto":
        # the same searches in auto mode, and an approved hidden directory: its secrets stay closed
        mark = len(s.out)
        s.send(b"/tool search text=TOKEN\r")
        nap(1.2)
        txt = "\n".join(rows()) if tui else s.out[mark:].decode("utf-8", "ignore")
        if any(t in txt for t in ("TOKEN_GITCFG", "TOKEN_SSH", "TOKEN_GH", "TOKEN_ENVRC", "TOKEN_NESTED", "TOKEN_IDRSA", "TOKEN_HEAD")): bad.append("auto mode: search at the root shows a hidden or secret file")
        if tui: esc()
        s.send(b"/tool search text=TOKEN path=.git\r")
        nap(1.0)
        if not prompt_shown(): bad.append("search in .git: no approval prompt")
        s.send(b"y")
        nap(1.0)
        txt = "\n".join(rows()) if tui else s.out.decode("utf-8", "ignore")[-3000:]
        if "TOKEN_HEAD" not in txt: bad.append("an approved search in .git does not show .git/HEAD")
        if "TOKEN_GITCFG" in txt: bad.append("an approved search in .git shows .git/config")
        if tui: esc()
        s.send(b"/tool list_dir path=.git\r")
        nap(1.0)
        s.send(b"y")
        nap(1.0)
        txt = "\n".join(rows()) if tui else s.out.decode("utf-8", "ignore")[-1500:]
        if "HEAD" not in txt or "config" in txt.replace("[hidden or secret", ""): bad.append("an approved list_dir of .git: HEAD missing or config listed: %r" % txt[-300:])
        if tui: esc()
    if tui:
        s.send(b"\x15/quit\r")
        tui_end(s, bad)
    else:
        s.send(b"/quit\r")
        s.finish()
    result(not bad, "; ".join(bad))

elif scenario in ("tui_tools:e2e", "tui_tools:ctrlc"):
    # the model works out which file defines term_restore with the tools (real model); with :ctrlc Ctrl-C after the first call stops the tool loop
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the project the model looks at, whatever directory the test runs in
    s = tui_start(["--tools", "auto", "--tools-root", repo, "-P", "coder", "-c", "16384", "--think", "on"])
    bad = []
    mark = len(s.out)
    s.send(b"Which file defines the function term_restore? Use the tools to find out, then answer with the path.\r")
    if not s.wait_for(b"generating - Ctrl-C", start=mark, timeout=60): result(False, "the turn did not start")
    if scenario.endswith("e2e"):
        if not wait_idle(s, timeout=900): bad.append("the turn did not end")
        out = s.out.decode("utf-8", "ignore")
        if "▸ tool 1 · " not in out: bad.append("the model called no tool")
        if "[result #1" not in out: bad.append("no result chip")
        tail = "\n".join(screen_of(s).lines()[:ROWS - 3])
        import re
        if not re.search(r"(^|[^/A-Za-z0-9._-])src/term\.c", tail): bad.append("the answer does not name src/term.c: %r" % tail[-300:])
    else:
        end = time.time() + 600
        while time.time() < end and not any(r.startswith("▸ tool ") for r in snap(s).lines()): s.pump(0.2)
        if not any(r.startswith("▸ tool ") for r in snap(s).lines()): result(False, "the model made no tool call")
        mark = len(s.out)
        s.send(b"\x03")
        if not wait_idle(s, timeout=120): bad.append("Ctrl-C did not end the turn")
        n1 = len([r for r in screen_of(s).lines() if r.startswith("▸ tool ")])
        nap_end = time.time() + 12
        while time.time() < nap_end: s.pump(0.1)
        n2 = len([r for r in screen_of(s).lines() if r.startswith("▸ tool ")])
        if n2 != n1: bad.append("the tool loop went on after Ctrl-C (%d -> %d calls)" % (n1, n2))
        if screen_of(s).lines()[BOX_ROW] != ">": bad.append("the box after Ctrl-C: %r" % screen_of(s).lines()[BOX_ROW])
    s.send(b"\x15/quit\r")
    tui_end(s, bad)
    result(not bad, "; ".join(bad))

elif scenario in ("tui_names", "ed_names"):
    tui = scenario == "tui_names"
    root, fdir, longname, widename = names_tree(outdir, scenario)
    flags = ["--tools", "auto", "--tools-root", root, "-n", "2", "--think", "off"]
    bad = []
    if tui: s = tui_start(flags)
    else:
        s = Session(flags)
        if not ready(s): result(False, "no prompt")
    def nap(sec):
        end = time.time() + sec
        while time.time() < end: s.pump(0.05)
    def rows():
        return [r for r in screen_of(s).lines()]
    def esc():
        s.send(b"\x1b")
        settle(s, 0.5)
    def raw_check(mark, what):
        out = s.out[mark:]
        for b in RAW_BAD:
            if b in out: bad.append("%s: raw %r reached the terminal" % (what, b))
        try: out.decode("utf-8")
        except UnicodeDecodeError as e: bad.append("%s: the output is not valid UTF-8 (%s)" % (what, e))
    # 1. tool results that show the names and the contents: list_dir, find_files, search, read_file
    for line, what in ((b"/tool list_dir", "list_dir"), (b"/tool find_files pattern=*.txt", "find_files"), (b"/tool search text=NEEDLE", "search"), (b"/tool read_file path=ctl.txt", "read_file")):
        mark = len(s.out)
        s.send(line + ENTER)
        nap(1.5)
        if tui:  # the result is a chip in the conversation; /result N shows it in a panel
            rn = 1 + ["list_dir", "find_files", "search", "read_file"].index(what)
            s.send(b"\x1b")
            nap(0.6)
            s.send(b"/result %d" % rn + ENTER)
            nap(1.0)
        raw_check(mark, what)
        if tui:
            txt = "\n".join(rows())
            if what == "read_file":
                if " " in txt: pass
                if "�[31mREDTEXT" not in txt: bad.append("read_file: the ESC of the file text is not shown as a placeholder: %r" % txt[-400:])
            esc()
        else:
            txt = s.out[mark:].decode("utf-8", "ignore")
            if what == "read_file" and "�[31mREDTEXT" not in txt: bad.append("read_file: the ESC of the file text is not shown as a placeholder: %r" % txt[-300:])
        if what in ("list_dir", "find_files", "search") and "red.txt" not in txt: bad.append("%s: the name with the ESC sequence is not listed: %r" % (what, txt[-300:]))
    # 2. file chips of names that are long, wide, or hold a newline; /paste N opens them in --tui
    names = [("long", os.path.join(fdir, longname)), ("wide", os.path.join(fdir, widename))]
    for tag, path in names:
        mark = len(s.out)
        s.send(b"/file " + path.encode() + ENTER)
        nap(1.0)
        txt = "\n".join(rows()) if tui else s.out[mark:].decode("utf-8", "ignore")
        if "[file" not in txt: bad.append("%s: no file chip: %r" % (tag, txt[-300:]))
        raw_check(mark, "/file " + tag)
        if tui:
            s.send(b"\x15")
            settle(s, 0.3)
    if tui:
        for n, tag in ((1, "long"), (2, "wide")):
            mark = len(s.out)
            s.send(b"/paste %d" % n + ENTER)
            nap(1.0)
            raw_check(mark, "/paste %d (%s)" % (n, tag))
            L = rows()
            top = [i for i, r in enumerate(L) if "┌─" in r]
            bot = [i for i, r in enumerate(L) if "└─" in r]
            if not top or not bot: bad.append("%s: no panel: %r" % (tag, L[:5]))
            else:
                if not L[top[0]].rstrip().endswith("┐"): bad.append("%s: the top border is broken: %r" % (tag, L[top[0]]))
                if not L[bot[0]].rstrip().endswith("┘"): bad.append("%s: the bottom border is broken: %r" % (tag, L[bot[0]]))
                if tag == "long" and len(L[top[0]].rstrip()) != len(L[bot[0]].rstrip()): bad.append("long: top and bottom border differ in width: %r %r" % (L[top[0]], L[bot[0]]))
                if "long name file" not in "\n".join(L) and tag == "long": bad.append("long: the file's content is not in the panel")
                if "�" in L[top[0]]: bad.append("%s: the title holds a placeholder: %r" % (tag, L[top[0]]))
            esc()
        # a narrow window: the title of the long name is cut to the box, the borders still close
        fcntl.ioctl(s.fd, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, 40, 0, 0))
        os.kill(s.pid, signal.SIGWINCH)
        settle(s, 0.8)
        mark = len(s.out)
        s.send(b"/paste 1" + ENTER)
        nap(1.0)
        raw_check(mark, "/paste 1 at 40 columns")
        sc40 = Screen(ROWS, 40)
        sc40.feed(s.out[s.out.rfind(b"\x1b[2J"):] if b"\x1b[2J" in s.out[mark - 4000:] else s.out)
        L40 = sc40.lines()
        top = [r for r in L40 if "┌─" in r]
        bot = [r for r in L40 if "└─" in r]
        if not top or not bot: bad.append("40 columns: no panel: %r" % L40[:4])
        elif not top[0].rstrip().endswith("┐") or len(top[0].rstrip()) != len(bot[0].rstrip()): bad.append("40 columns: the borders do not close: %r %r" % (top[0], bot[0]))
        esc()
        fcntl.ioctl(s.fd, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
        os.kill(s.pid, signal.SIGWINCH)
        settle(s, 0.8)
        # a file name with a newline (typed with Alt-Enter in the path): the title is one row and nothing lands outside the panel
        mark = len(s.out)
        s.send(b"/file " + os.path.join(fdir, "evil").encode() + ALT_ENTER + b"INJECT.txt" + ENTER)
        nap(1.0)
        raw_check(mark, "/file evil")
        if not any("evil�INJECT.txt" in r for r in rows()): bad.append("the chip of the name with a newline is not one row with a placeholder: %r" % rows()[-5:])
        s.send(b"\x15")
        settle(s, 0.3)
        s.send(b"/paste 3" + ENTER)
        nap(1.0)
        L = rows()
        for r in L:
            if "INJECT" in r and "┌─" not in r and "file" not in r: bad.append("a row outside the panel title shows the injected text: %r" % r)
        top = [r for r in L if "┌─" in r]
        if top and not top[0].rstrip().endswith("┐"): bad.append("evil: the top border is broken: %r" % top[0])
        esc()
        s.send(b"\x15/quit\r")
        tui_end(s, bad)
    else:
        s.send(b"\x15/quit\r")
        s.finish()
    result(not bad, "; ".join(bad))

else:
    result(False, "unknown scenario")
