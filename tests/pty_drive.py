"""Drives `sluice -i` under a pseudo-terminal for tests/test_interactive.sh.
Usage: python3 -I tests/pty_drive.py SCENARIO SLUICE MODEL OUTDIR
Scenarios: bar, sigint_reply, sigint_prompt, sigterm, sighup, status_off, dumb, winch, warn90, die, prefill_int. Prints "name: PASS" or "name: FAIL (why)"; exit 0 when it passed."""
import fcntl, os, pty, select, signal, struct, sys, termios, time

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


if scenario == "bar":
    s = Session(["-n", "6", "--stats"])
    if not ready(s): result(False, "no prompt")
    mark = len(s.out)
    s.send(b"Say hi.\n")
    if not s.wait_for(b"tok/s", start=mark): result(False, "no bar with a rate")
    s.wait_for(b"> ", start=mark + 20)
    s.send(b"/quit\n")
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
    s.send(b"Write a very long story about a lighthouse.\n")
    if not s.wait_for(b"tok/s", start=mark + 50): result(False, "no live rate in the bar")
    time.sleep(2)
    s.send(b"\x03")
    if not s.wait_for(b"(interrupted)", timeout=120, start=mark): result(False, "no (interrupted) after Ctrl-C")
    mark2 = len(s.out)
    if not s.wait_for(b"> ", start=mark2 - 200): result(False, "no prompt after Ctrl-C")
    s.send(b"/quit\n")
    st = s.finish()
    ok = st is not None and os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0
    if not ok: result(False, "did not return to the prompt and quit cleanly: %r" % st)
    if b"stop interrupted" not in s.out: result(False, "stats line lacks 'stop interrupted'")
    result(s.out.endswith(RESTORE), "terminal not restored")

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
    s.send(b"Say hi.\n")
    s.wait_for(b"> ", start=len(s.out) + 1, timeout=60)
    time.sleep(3)
    s.send(b"/quit\n")
    st = s.finish()
    if st is None or not os.WIFEXITED(st): result(False, "no clean exit")
    result(b"\x1b" not in s.out, "escape sequences in the output: %r" % s.out[s.out.index(b"\x1b"):][:40] if b"\x1b" in s.out else "")

elif scenario == "winch":
    s = Session([])
    if not ready(s): result(False, "no prompt")
    fcntl.ioctl(s.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    os.kill(s.pid, signal.SIGWINCH)
    ok = s.wait_for(b"\x1b[1;29r", timeout=20)
    s.send(b"/quit\n")
    s.finish()
    result(ok and s.out.endswith(b"\x1b[0m\x1b[r\x1b[30;1H\x1b[2K"), "no new scroll region or wrong restore: %r" % s.out[-60:])

elif scenario == "warn90":
    s = Session(["-c", "40", "--ignore-eos", "-n", "19"])
    if not ready(s): result(False, "no prompt")
    mark = len(s.out)
    s.send(b"Name a color.\n")
    ok = s.wait_for(b"!ctx", timeout=60, start=mark)
    s.send(b"/quit\n")
    s.finish()
    result(ok and s.out.endswith(RESTORE), "no !ctx field in the bar, or not restored")

elif scenario == "die":
    # a die() inside -i (the history file cannot be written) must still restore the terminal
    s = Session([], {"SLUICE_TEST_DUMP_HISTORY": "/nonexistent-dir-for-the-test/h.ids"})
    if not ready(s): result(False, "no prompt")
    s.send(b"/quit\n")
    st = s.finish()
    if st is None or not os.WIFEXITED(st) or os.WEXITSTATUS(st) != 1: result(False, "expected exit 1, got %r" % st)
    result(b"error: open" in s.out and s.out.endswith(RESTORE), "terminal not restored after die(): %r" % s.out[-80:])

elif scenario == "prefill_int":
    # Ctrl-C while a long pasted turn is read: the turn is dropped, the context is as before, the next turn starts at 0
    s = Session(["-b", "64", "--stats", "-n", "4"])
    if not ready(s): result(False, "no prompt")
    words = b"alpha beta gamma delta epsilon zeta eta theta iota kappa lambda "
    line = (words * 3)[:200] + b" \\\n"
    mark = len(s.out)
    for _ in range(60):
        s.send(line)
        s.pump(0.02)
    s.send(b"the end\n")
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
    s.send(b"Name a color.\n")
    if not s.wait_for(b"(context 0 -> 16)", timeout=120, start=mark2): result(False, "the next turn did not start from an empty context")
    s.wait_for(b"> ", start=len(s.out) - 5, timeout=60)
    s.send(b"/quit\n")
    st = s.finish()
    ok = st is not None and os.WIFEXITED(st) and os.WEXITSTATUS(st) == 0
    result(ok and s.out.endswith(RESTORE), "no clean exit or not restored: %r" % st)

else:
    result(False, "unknown scenario")
