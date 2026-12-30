"""sluice-cli and sluice-agent --chat mode: symlink, tailored --help/--version, no tools, no Gideon/persona/system prompt,
default non-thinking preset (+ -P thinking override), hidden /changes & /undo, Markdown rendering, and auto-start Ctrl-C teardown.
Usage: test_cli_mode.py AGENT SERVER WORK VERSION"""
import fcntl
import glob
import json
import os
import pty
import re
import select
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
AGENT, SERVER, WORK = (os.path.abspath(a) for a in sys.argv[1:4])
VERSION = sys.argv[4]
CLI = os.path.join(os.path.dirname(AGENT), "sluice-cli")
LAUNCHER = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
from test_autostart import wait_pid_file, wait_pid_gone, write_wrapper  # noqa: E402
from test_ui import Screen, check  # noqa: E402


class RecordingServer:
    def __init__(self):
        self.requests = []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.port = self.sock.getsockname()[1]
        self.url = "http://127.0.0.1:%d" % self.port
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            try:
                buf = b""
                while b"\r\n\r\n" not in buf:
                    chunk = c.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                if not buf:
                    c.close()
                    continue
                head, rest = buf.split(b"\r\n\r\n", 1)
                if head.startswith(b"GET /health"):
                    body = b'{"status":"ok"}'
                    c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
                    c.close()
                    continue
                if head.startswith(b"GET /v1/models"):
                    body = b'{"data":[{"id":"demo","context_length":32768}]}'
                    c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
                    c.close()
                    continue
                if head.startswith(b"GET "):
                    body = b'{"context":{"used":10,"limit":32768}}'
                    c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
                    c.close()
                    continue
                cl = 0
                for line in head.split(b"\r\n")[1:]:
                    if line.lower().startswith(b"content-length:"):
                        cl = int(line.split(b":", 1)[1].strip())
                while len(rest) < cl:
                    chunk = c.recv(65536)
                    if not chunk:
                        break
                    rest += chunk
                req = json.loads(rest[:cl].decode())
                self.requests.append(req)
                reply = "Hello **bold** world"
                ev1 = b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": reply}}]}).encode() + b"\n\n"
                ev2 = b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
                c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" + ev1 + ev2)
                c.close()
            except OSError:
                try:
                    c.close()
                except OSError:
                    pass

    def close(self):
        self.sock.close()


class PtyProc:
    def __init__(self, prog, *args, rows=24, cols=80, env=None):
        self.master, self.slave = pty.openpty()
        self.rows, self.cols = rows, cols
        fcntl.ioctl(self.slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        self.before = termios.tcgetattr(self.slave)
        self.out = b""
        PtyProc.count = getattr(PtyProc, "count", 0) + 1
        base = {k: v for k, v in os.environ.items() if k not in ("NO_COLOR", "COLORTERM", "COLORFGBG", "LC_ALL", "LC_CTYPE", "SLUICE_AGENT_THEME")}
        self.state_dir = tempfile.mkdtemp(prefix="sa-cli-state-", dir="/tmp")
        base.update(TERM="xterm", LANG="C.UTF-8", XDG_STATE_HOME=self.state_dir)
        base.update(env or {})
        self.p = subprocess.Popen(LAUNCHER + [prog, *args], stdin=self.slave, stdout=self.slave, stderr=self.slave,
                                  env=base, start_new_session=True,
                                  preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0))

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
        end = self.out.rfind(b"\x1b[?2026l")
        sc = Screen(self.rows, self.cols)
        if end >= 0:
            sc.feed(self.out[:end + 8])
        return sc

    def sees(self, text, seconds=10):
        end = time.monotonic() + seconds
        while True:
            self.pump(0.03)
            sc = self.screen()
            if text in sc.text():
                return sc
            check(time.monotonic() < end and self.p.poll() is None,
                  "no %r (exit %r):\n%s\n--- %r" % (text, self.p.poll(), sc.text(), self.out[-300:]))

    def until(self, pred, what, seconds=10):
        end = time.monotonic() + seconds
        while True:
            self.pump(0.03)
            sc = self.screen()
            if pred(sc):
                return sc
            check(time.monotonic() < end and self.p.poll() is None,
                  "%s (exit %r):\n%s" % (what, self.p.poll(), sc.text()))

    def send(self, data):
        os.write(self.master, data.encode() if isinstance(data, str) else data)
        self.pump(0.05)

    def finish(self, code=0):
        end = time.monotonic() + 10
        while self.p.poll() is None and time.monotonic() < end:
            self.pump(0.05)
        self.pump(0.2)
        check(self.p.poll() == code, "exit %r, wanted %r: %r" % (self.p.poll(), code, self.out[-300:]))
        check(termios.tcgetattr(self.slave) == self.before, "terminal modes not restored")

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
        os.close(self.master)
        os.close(self.slave)
        shutil.rmtree(self.state_dir, ignore_errors=True)


def main():
    if os.path.exists(WORK):
        shutil.rmtree(WORK)
    os.makedirs(WORK, exist_ok=True)

    # 1. Build-directory relative symlink sluice-cli -> sluice-agent
    check(os.path.islink(CLI), "sluice-cli symlink missing at %s" % CLI)
    check(os.readlink(CLI) == "sluice-agent", "sluice-cli symlink target is %r, expected 'sluice-agent'" % os.readlink(CLI))

    # 2. --version and --help tailored to sluice-cli
    pv = subprocess.run(LAUNCHER + [CLI, "--version"], capture_output=True, text=True, timeout=10)
    check(pv.returncode == 0 and pv.stdout.strip() == "sluice-cli " + VERSION, "version: %r" % pv)

    ph = subprocess.run(LAUNCHER + [CLI, "--help"], capture_output=True, text=True, timeout=10)
    check(ph.returncode == 0 and "config.json" in ph.stdout and "sluice-cli" in ph.stdout, "help: %r" % ph.stdout)
    for forbidden in ("--host", "--port", "--unix", "--api-key-file", "--allow-open-bind", "--queue",
                      "--task", "--persona", "--tool-rounds", "--approval-delay", "--command-timeout",
                      "--home-read", "--record", "--task-time-limit"):
        check(forbidden not in ph.stdout, "forbidden flag %r in sluice-cli --help" % forbidden)

    # Coding-agent-only flag rejected in sluice-cli
    pbad = subprocess.run(LAUNCHER + [CLI, "--persona", "none", "-p", "hi"], capture_output=True, text=True, timeout=10)
    check(pbad.returncode == 2 and "sluice-cli" in pbad.stderr, "rejected --persona: %r" % pbad)

    # Non-TTY with no -p prints sluice-cli usage and exits 2
    pnotty = subprocess.run(LAUNCHER + [CLI], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
    check(pnotty.returncode == 2 and "sluice-cli" in pnotty.stderr, "non-tty: %r" % pnotty)

    # Config with custom non-thinking & thinking presets
    model_file = os.path.join(WORK, "demo.gguf")
    with open(model_file, "wb") as f:
        f.write(b"GGUF")
    cfg_path = os.path.join(WORK, "config.json")
    cfg = {
        "version": 1,
        "default_model": "demo",
        "models_dir": WORK,
        "server": {"unix": True},
        "families": {
            "demo-fam": {
                "settings": {"ctx_size": 32768, "think": True, "effort": "medium", "temp": 0.9},
                "presets": {
                    "thinking": {"think": True, "effort": "high", "temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
                    "non-thinking": {"think": False, "temp": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5},
                },
                "files": {
                    "demo": {
                        "path": model_file,
                        "kind": "model",
                    }
                },
            }
        },
    }
    with open(cfg_path, "w") as f:
        json.dump(cfg, f)

    srv = RecordingServer()
    try:
        env = dict(os.environ, SLUICE_CONFIG_FILE=cfg_path)
        # 3. sluice-cli -p "hello" (default non-thinking preset, no tools, no Gideon/Captain/system prompt)
        p = subprocess.run(LAUNCHER + [CLI, "-p", "hello", "--url", srv.url], capture_output=True, text=True, timeout=15, env=env)
        check(p.returncode == 0 and "Hello **bold** world" in p.stdout, "cli -p: rc=%d out=%r err=%r" % (p.returncode, p.stdout, p.stderr))
        r = srv.requests[-1]
        check("tools" not in r, "tools sent in sluice-cli: %r" % r)
        roles = [m["role"] for m in r["messages"]]
        check(roles == ["user"], "unexpected roles in sluice-cli: %r" % roles)
        check("Gideon" not in json.dumps(r) and "Captain" not in json.dumps(r), "persona leaked: %r" % r)
        check(r.get("enable_thinking") is False and r.get("temperature") == 0.7 and r.get("top_p") == 0.8 and r.get("presence_penalty") == 1.5,
              "non-thinking preset mismatch: %r" % r)

        # 4. -P thinking overrides non-thinking preset
        p = subprocess.run(LAUNCHER + [CLI, "-p", "plan it", "-P", "thinking", "--url", srv.url],
                           capture_output=True, text=True, timeout=15, env=env)
        check(p.returncode == 0, "cli -P thinking rc=%d err=%r" % (p.returncode, p.stderr))
        r2 = srv.requests[-1]
        check("tools" not in r2 and r2.get("enable_thinking") is True and r2.get("reasoning_effort") == "high"
              and r2.get("temperature") == 1.0 and r2.get("top_p") == 0.95 and r2.get("presence_penalty") == 0.0,
              "thinking preset mismatch: %r" % r2)

        # 5. Interactive PTY: sluice-cli against RecordingServer
        s = PtyProc(CLI, "--url", srv.url, env={"SLUICE_CONFIG_FILE": cfg_path})
        try:
            sc = s.sees("sluice-cli")
            check("Gideon" not in sc.text() and "AGENTS.md" not in sc.text() and "no AGENTS.md" not in sc.text(),
                  "bad sluice-cli chrome:\n" + sc.text())
            s.send("/help\r")
            sc = s.sees("exit sluice-cli")
            check("/undo" not in sc.text() and "/changes" not in sc.text(), "/undo or /changes in /help:\n" + sc.text())
            s.send("q")
            s.until(lambda sc: "Commands" not in sc.text(), "help closed")
            s.send("/undo\r")
            s.sees("unknown command")
            s.send("/changes\r")
            sc = s.sees("unknown command")
            check("/undo" not in sc.lines()[-1] and "/changes" not in sc.lines()[-1], "unknown cmd leaked /undo or /changes")
            s.send("hi markdown\r")
            sc = s.sees("Hello bold world")
            check("tools" not in srv.requests[-1], "interactive sluice-cli sent tools")
            check("Gideon" not in json.dumps(srv.requests[-1]) and "Captain" not in json.dumps(srv.requests[-1]), "persona leaked")
            check(any(m["role"] == "system" for m in srv.requests[-1]["messages"]) is False, "system prompt sent by default")
            # Raw bold ANSI emitted for **bold**
            check(b"\x1b[0;1mbold" in s.out or b";1mbold" in s.out, "Markdown bold not rendered")
            s.send("\x03")
            s.finish(0)
        finally:
            s.close()

        # 6. sluice-agent --chat matches chat mode
        s = PtyProc(AGENT, "--chat", "--url", srv.url, env={"SLUICE_CONFIG_FILE": cfg_path})
        try:
            sc = s.sees("sluice")
            check("Gideon" not in sc.text() and "AGENTS.md" not in sc.text(), "bad --chat chrome:\n" + sc.text())
            s.send("\x03")
            s.finish(0)
        finally:
            s.close()
    finally:
        srv.close()

    # 7. Auto-start + empty-prompt Ctrl-C stops private server & removes socket
    runtime = tempfile.mkdtemp(prefix="sa-cli-", dir="/tmp")
    try:
        os.makedirs(os.path.join(runtime, "sluice"), mode=0o700, exist_ok=True)
        args_log = os.path.join(WORK, "cli_srv_args.jsonl")
        pid_file = os.path.join(WORK, "cli_srv.pid")
        wrapper = os.path.join(WORK, "cli_fake_server.py")
        write_wrapper(wrapper, args_log, pid_file, SERVER)
        s = PtyProc(CLI, env={"XDG_RUNTIME_DIR": runtime, "SLUICE_CONFIG_FILE": cfg_path, "SLUICE_TEST_AGENT_SERVER_BIN": wrapper})
        try:
            s.sees("sluice-cli", 15)
            child_pid = wait_pid_file(pid_file)
            argv = json.loads(open(args_log).readline())
            check("-P" in argv and "non-thinking" in argv, "expected -P non-thinking forwarded on autostart: %r" % argv)
            s.send("\x03")
            s.finish(0)
            check(wait_pid_gone(child_pid), "child server %d leaked" % child_pid)
            check(not glob.glob(os.path.join(runtime, "sluice", "session-*.sock")), "leftover socket")
        finally:
            s.close()
    finally:
        shutil.rmtree(runtime, ignore_errors=True)

    print("ok")


if __name__ == "__main__":
    main()
