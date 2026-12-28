"""The telemetry header and the status drawer under a pseudo-terminal, against a server of the test that answers the status as the
test says (a whole answer, none, an error, no answer at all) and counts the requests. Usage: test_status.py AGENT SERVER WORK"""
import copy
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_ui import AGENT, WORK, Session, check  # noqa: E402
from test_tools import make_project  # noqa: E402

FULL = {"api_version": 1, "state": "ready", "model": {"file": "test-model.gguf", "quantization": "Q4"},
        "context": {"used": 4205, "limit": 32768}, "speed": {"generation_last": 10.9, "prompt_last": 35.1},
        "expert_cache": {"size_bytes": 8589934592, "target_bytes": 8589934592, "hit_rate": 95.2, "phase": "steady"},
        "memory": {"available_bytes": 7516192768}, "gpu": {"clock_mhz": 1850, "throttled": False},
        "drafting": {"max": 4, "drafted": 100, "accepted": 71}, "queue": {"waiting": 0},
        "thinking": {"default": "high", "levels": ["high", "off"]}}


class Server:
    """/v1/models, a status that the test sets, and a streamed chat reply of `chunks` pieces `delay` seconds apart."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(32)
        self.port = self.sock.getsockname()[1]
        self.status = copy.deepcopy(FULL)  # None: 404
        self.mode = "ok"  # of the status: ok, 500, hang, close
        self.status_times = []
        self.status_auth = []  # the Authorization header of each status request, or None
        self.key = None        # when set, a status request without "Bearer KEY" gets 401
        self.dir = tempfile.mkdtemp(prefix="sa-")  # a short folder: the path of a Unix socket is at most 107 bytes
        self.unix_path = self.dir + "/s.sock"
        self.usock = socket.socket(socket.AF_UNIX)
        self.usock.bind(self.unix_path)
        self.usock.listen(32)
        threading.Thread(target=self.run_unix, daemon=True).start()
        self.chat_times = []
        self.chunks, self.delay = 1, 0.0
        self.held = []
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self.serve, args=(c,), daemon=True).start()

    def run_unix(self):
        while True:
            try:
                c, _ = self.usock.accept()
            except OSError:
                return
            threading.Thread(target=self.serve, args=(c,), daemon=True).start()

    def serve(self, c):
        try:
            data = b""
            while b"\r\n\r\n" not in data:
                more = c.recv(65536)
                if not more:
                    return
                data += more
            head, body = data.split(b"\r\n\r\n", 1)
            line = head.split(b"\r\n")[0]
            if line.startswith(b"GET /v1/models"):
                self.reply(c, 200, {"data": [{"id": "scripted"}]})
            elif line.startswith(b"GET /v1/sluice/status"):
                self.status_times.append(time.time())
                auth = re.search(rb"(?im)^authorization: (.*?)\r?$", head)
                got = auth.group(1).decode() if auth else None
                self.status_auth.append(got)
                if self.key is not None and got != "Bearer " + self.key:
                    self.reply(c, 401, {"error": {"message": "wrong key"}})
                    return
                if self.mode == "hang":
                    self.held.append(c)
                    return
                if self.mode == "close":
                    return
                if self.mode == "500":
                    self.reply(c, 500, {"error": {"message": "broken"}})
                elif self.mode == "page":
                    body = b"<html>not a status</html>"
                    c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(body), body))
                elif self.mode == "big":
                    self.reply(c, 200, dict(self.status or FULL, pad="x" * 100000))
                elif self.status is None:
                    self.reply(c, 404, {"error": {"message": "not found"}})
                else:
                    self.reply(c, 200, self.status)
            elif line.startswith(b"POST /v1/chat/completions"):
                self.chat_times.append(time.time())
                length = int(re.search(rb"(?i)content-length: (\d+)", head).group(1))
                while len(body) < length:
                    body += c.recv(65536)
                c.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
                for i in range(self.chunks):
                    piece = {"choices": [{"index": 0, "delta": {"content": "piece%d " % i}}]}
                    c.sendall(b"data: " + json.dumps(piece).encode() + b"\n\n")
                    if self.delay:
                        time.sleep(self.delay)
                c.sendall(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
            else:
                self.reply(c, 404, {})
        except OSError:
            pass
        finally:
            if c not in self.held:
                c.close()

    def reply(self, c, code, obj):
        body = json.dumps(obj).encode()
        c.sendall(b"HTTP/1.1 %d X\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s"
                  % (code, len(body), body))


def main():
    project = make_project()
    server = Server()
    live = []

    def start(*args, env=None, rows=40, cols=120, port=None, url=None):
        e = {"HOME": WORK + "/home"}
        e.update(env or {})
        s = Session("--url", url or "http://127.0.0.1:%d" % (port or server.port), "--project", project, "--model", "scripted", *args,
                    rows=rows, cols=cols, env=e)
        live.append(s)
        return s

    def leave(s):
        s.send("\x15\x04")
        s.finish(0)

    def header(s):
        return s.screen().lines()[-1]

    def say(s, word, wait=15):
        """Sends a message and waits until the reply is on the screen."""
        s.until(lambda sc: "Ctrl+C stop" not in sc.lines()[-1] and "Waiting" not in sc.lines()[-1], "the turn before is over", 15)
        first = len(server.chat_times)
        s.send(word + "\r")
        end = time.time() + wait
        while (len(server.chat_times) <= first or "piece%d" % (server.chunks - 1) not in s.screen().text()) and time.time() < end:
            s.pump(0.05)
        check(len(server.chat_times) > first, "no request for %r" % word)
        s.pump(0.3)

    def fresh():
        server.status = copy.deepcopy(FULL)
        server.mode = "ok"
        server.chunks, server.delay = 1, 0.0

    os.makedirs(WORK + "/home", exist_ok=True)
    try:
        # ---- the header: the fields of the status, and what comes after a change
        s = start()
        s.sees("Gideon")
        s.until(lambda sc: "cache 95%" in sc.lines()[-1], "the header shows the status")
        h = header(s)
        check("ctx 4.2K/32.8K" in h and "10.9 tok/s" in h and "cache 95%" in h and "scripted" in h, "header: " + h)
        check("unavailable" not in s.screen().text(), "no complaint when the status is there")
        server.status["state"] = "busy"
        server.status["speed"]["generation_live"] = 12.5
        server.status["context"]["used"] = 5000
        server.status["expert_cache"]["hit_rate"] = 90.4
        say(s, "hello")  # a reply asks for the status at once
        s.until(lambda sc: "cache 90%" in sc.lines()[-1], "the header follows the status (after a reply, at once)", 2.5)
        h = header(s)
        check("12.5 tok/s" in h and "10.9" not in h and "ctx 5.0K/32.8K" in h and "cache 90%" in h, "header after a change: " + h)
        del server.status["speed"]["generation_live"]
        server.status["state"] = "ready"
        say(s, "again")
        s.until(lambda sc: "10.9 tok/s" in sc.lines()[-1], "the last speed when nothing is generated", 2.5)
        # a number that cannot be right is not shown
        server.status["context"]["used"] = -5
        say(s, "negative")
        s.until(lambda sc: "ctx" not in sc.lines()[-1], "a negative count is no count", 2.5)
        server.status["context"]["used"] = 4205
        say(s, "valid again")
        s.until(lambda sc: "ctx 4.2K/32.8K" in sc.lines()[-1], "the count is back", 2.5)
        server.status["context"]["limit"] = 2000000000000000  # a count that no context has
        say(s, "huge")
        s.until(lambda sc: "ctx" not in sc.lines()[-1], "a count that is absurd is no count", 2.5)
        server.status["context"]["limit"] = 32768
        # a status that fails takes the values of before away: they would not be true
        server.mode = "500"
        say(s, "broken")
        s.until(lambda sc: "status unavailable" in sc.lines()[-1], "the failure is said", 2.5)
        h = header(s)
        check(not re.search(r"ready|busy|ctx|tok/s|cache", h), "no value of before is kept: " + h)
        server.mode = "ok"
        leave(s)

        # ---- a server without the extensions: nothing shown as zero, nothing said as an error
        fresh()
        server.status = None
        s = start()
        s.sees("Gideon")
        s.pump(1.5)
        h = header(s)
        check("scripted" in h and not re.search(r"ready|busy|ctx|tok/s|cache|unavailable|0\.0", h), "no extensions: " + h)
        say(s, "hello")
        h = header(s)
        check(not re.search(r"ctx|tok/s|cache|unavailable", h) and "unavailable" not in s.screen().text(), "after a reply: " + h)
        s.send("\x0b")
        sc = s.sees("does not offer")
        check("unavailable" not in sc.text(), "the drawer of such a server: " + sc.text())
        s.send("\x0b")
        leave(s)
        server.status = copy.deepcopy(FULL)

        # ---- answers that are no status: nothing is shown and nothing is complained of; one that is too big is a failure
        for what in ("{}", "page"):
            fresh()
            if what == "page":
                server.mode = "page"
            else:
                server.status = {}
            s = start()
            s.sees("Gideon")
            s.pump(1.5)
            h = header(s)
            check(not re.search(r"ready|ctx|tok/s|cache|unavailable", h), "%s: %s" % (what, h))
            s.send("\x0b")
            s.sees("does not offer")
            leave(s)
        fresh()
        server.mode = "big"
        s = start()
        s.sees("Gideon")
        s.until(lambda sc: "status unavailable" in sc.lines()[-1], "an answer over 64 KiB is a failure", 6)
        leave(s)

        # ---- a status that fails or never answers does not hold the chat; the header says so once, and takes it back
        for mode in ("500", "hang", "close"):
            fresh()
            server.mode = mode
            server.chunks, server.delay = 8, 0.4
            s = start()
            s.sees("Gideon")
            s.until(lambda sc: "status unavailable" in sc.lines()[-1], "mode %s: the header says it" % mode, 10)
            started = time.time()
            first = len(server.chat_times)
            s.send("hello\r")
            while len(server.chat_times) <= first and time.time() - started < 3:
                s.pump(0.02)
            check(len(server.chat_times) > first and time.time() - started < 1.5, "mode %s: the request was sent at once: %.2f s" % (mode, time.time() - started))
            s.send("typed while the reply streams")  # the box takes keys at once, a hung status or not
            t0 = time.time()
            s.until(lambda sc: "typed while" in sc.text(), "mode %s: keys while a reply streams" % mode, 3)
            check(time.time() - t0 < 1.0, "mode %s: the key took %.2f s" % (mode, time.time() - t0))
            s.until(lambda sc: "piece7" in sc.text(), "mode %s: the whole reply" % mode, 10)
            sc = s.screen().text()
            check(sc.count("status unavailable") == 1, "mode %s: said once: %s" % (mode, sc))
            server.mode = "ok"
            server.chunks, server.delay = 1, 0.0
            s.send("\x15")
            say(s, "back")
            s.until(lambda sc: "status unavailable" not in sc.text() and "cache 95%" in sc.lines()[-1], "mode %s: it comes back" % mode, 10)
            leave(s)
        server.mode = "ok"

        # ---- the drawer: opens while a reply streams, shows the status, leaves the input and the reply alone
        fresh()
        server.chunks, server.delay = 14, 0.4
        s = start()
        s.sees("Gideon")
        s.until(lambda sc: "cache 95%" in sc.lines()[-1], "header")
        s.send("question\r")
        s.sees("piece1")
        s.send("dxyz")
        s.send("\x0b")  # Ctrl+K
        sc = s.sees("Status")
        text = sc.text()
        for want in ("ready", "test-model.gguf", "4205", "32768", "95.2", "steady", "1850", "71", "queue"):
            check(want in text, "the drawer says %r: %s" % (want, text))
        check("dxyz" in text, "the input is still there")
        before = text.count("piece")
        s.until(lambda sc: sc.text().count("piece") > before, "the reply goes on behind the drawer", 5)
        s.send(" more")
        s.until(lambda sc: "dxyz more" in sc.text(), "typing goes on", 3)
        s.send("\x0b")
        s.until(lambda sc: "Status" not in sc.text() or "closes" not in sc.text(), "Ctrl+K closes the drawer", 3)
        check("Ctrl+K" not in "\n".join(s.screen().lines()[2:6]), "closed")
        s.send("\x0b")
        s.sees("Status")
        s.send("\x1b")
        s.pump(0.3)
        check("state " not in "\n".join(s.screen().lines()[2:8]), "Esc closes the drawer: " + s.screen().text())
        s.until(lambda sc: "piece13" in sc.text(), "the reply came to its end", 10)
        check("dxyz more" in s.screen().text(), "the input is as it was left")
        # the speeds of the last answers
        s.send("\x15")
        server.chunks, server.delay = 1, 0.0
        server.status["context"]["used"] = 4300  # the status changes, the speed does not: its list does not grow
        say(s, "x")
        s.pump(0.5)
        for v in (11.8, 9.2):
            server.status["speed"]["generation_last"] = v
            say(s, "x")
            s.pump(0.5)
        s.send("\x0b")
        sc = s.sees("Status")
        check(all(x in sc.text() for x in ("10.9", "11.8", "9.2")), "the speeds of the last answers: " + sc.text())
        answers = [l.lstrip() for l in sc.lines() if l.lstrip().startswith("answers")]
        check(answers and re.findall(r"\d+\.\d", answers[0]) == ["10.9", "11.8", "9.2"], "each speed once, the oldest first: %r" % answers)
        leave(s)

        # ---- how often the status is asked for: a bound, whatever happens (the window is the test's, the bound the program's)
        fresh()
        server.chunks, server.delay = 12, 0.5  # a reply of 6 s
        first = len(server.status_times)
        s = start()
        s.sees("Gideon")
        t0 = time.time()
        s.send("go\r")
        while "piece11" not in s.screen().text() and time.time() - t0 < 15:
            s.pump(0.1)
        streaming = [t for t in server.status_times[first:]]
        window = time.time() - t0
        check(2 <= len(streaming) <= window + 2, "while streaming: %d requests in %.1f s" % (len(streaming), window))
        server.chunks, server.delay = 1, 0.0
        s.pump(0.5)
        quiet_from = len(server.status_times)
        t1 = time.time()
        while time.time() - t1 < 12:
            s.pump(0.2)
        idle = server.status_times[quiet_from:]
        check(1 <= len(idle) <= 12 / 5 + 1, "idle: %d requests in 12 s" % len(idle))
        all_times = server.status_times[first:]
        gaps = [b - a for a, b in zip(all_times, all_times[1:])]
        check(all(g >= 0.45 for g in gaps), "never faster than twice a second: %r" % [round(g, 2) for g in gaps])
        leave(s)

        # ---- many short replies: the status is never asked for faster than twice a second, whatever the replies ask
        fresh()
        s = start()
        s.sees("Gideon")
        s.pump(1.0)
        burst_from = len(server.status_times)
        for i in range(10):
            say(s, "burst%d" % i)
        burst = server.status_times[burst_from:]
        gaps = [b - a for a, b in zip(burst, burst[1:])]
        check(len(burst) >= 3 and all(g >= 0.45 for g in gaps), "a burst of replies: %r" % [round(g, 2) for g in gaps])
        leave(s)

        # ---- a quiet window is asked about less often (the minute is shortened for the test: the gap is the program's)
        fresh()
        s = start(env={"SLUICE_TEST_AGENT_QUIET_MS": "2000"})
        s.sees("Gideon")
        s.pump(3.0)
        quiet_from = len(server.status_times)
        t1 = time.time()
        while time.time() - t1 < 22:
            s.pump(0.2)
        quiet = server.status_times[quiet_from:]
        check(len(quiet) <= 1, "after the quiet time, one request in 22 s at the most: %d" % len(quiet))
        leave(s)

        # ---- narrow windows: the header gives up items from the right, whole, and never runs over
        fresh()
        for cols in (120, 100, 80, 68, 60, 44, 30, 24):
            s = start(cols=cols, rows=30)
            s.sees("Gideon")
            s.pump(2.0)
            top = s.screen().lines()[:2]
            foot = s.screen().lines()[-1]
            check(all(len(l) <= cols for l in top + [foot]), "no row is wider than %d: %r" % (cols, top + [foot]))
            joined = "\n".join(top)
            if cols >= 120:
                check("cache 95%" in foot and "ctx 4.2K/32.8K" in foot, "wide: " + foot)
            if cols >= 68:
                check("Gideon" in joined, "%d: the name stays: %s" % (cols, joined))
            check("�" not in joined and not re.search(r"cache 9$|ctx 4$", joined), "%d: cut cleanly: %s" % (cols, joined))
            leave(s)

        # ---- over a Unix socket, and with an API key: the request is the same, the key goes over TCP only
        unix = "unix:" + server.unix_path
        fresh()
        mark = len(server.status_auth)
        s = start(url=unix)
        s.sees("Gideon")
        s.until(lambda sc: "cache 95%" in sc.lines()[-1], "the status over a Unix socket", 8)
        say(s, "hello")
        s.until(lambda sc: "cache 95%" in sc.lines()[-1] and "unavailable" not in sc.text(), "a reply over the socket", 4)
        check(len(server.status_auth) > mark and all(a is None for a in server.status_auth[mark:]), "no key asked for or sent: %r" % server.status_auth[mark:])
        leave(s)
        keyfile = WORK + "/key"
        with open(keyfile, "w") as f:
            f.write("sekrit\n")
        mark = len(server.status_auth)
        s = start("--api-key-file", keyfile, url=unix)
        s.sees("Gideon")
        s.until(lambda sc: "cache 95%" in sc.lines()[-1], "the status over a Unix socket with a key file", 8)
        check(all(a is None for a in server.status_auth[mark:]), "the key is not sent over a Unix socket: %r" % server.status_auth[mark:])
        leave(s)
        server.key = "sekrit"
        mark = len(server.status_auth)
        s = start("--api-key-file", keyfile)
        s.sees("Gideon")
        s.until(lambda sc: "cache 95%" in sc.lines()[-1], "the status over TCP with the key", 8)
        check(len(server.status_auth) > mark and set(server.status_auth[mark:]) == {"Bearer sekrit"}, "the key goes with every request: %r" % server.status_auth[mark:])
        check("unavailable" not in s.screen().text(), "no complaint with the right key")
        leave(s)
        with open(keyfile, "w") as f:
            f.write("wrong\n")
        mark = len(server.status_auth)
        s = start("--api-key-file", keyfile)
        s.sees("Gideon")
        s.until(lambda sc: "status unavailable" in sc.lines()[-1], "a wrong key is 'status unavailable'", 8)
        check(set(server.status_auth[mark:]) == {"Bearer wrong"}, "the wrong key was sent: %r" % server.status_auth[mark:])
        say(s, "still chatting")  # the chat goes on (the test server does not ask for a key for it)
        check(s.p.poll() is None, "the program keeps running")
        leave(s)
        server.key = None
        s = start()  # no key file at all against a server that wants none
        s.sees("Gideon")
        s.until(lambda sc: "cache 95%" in sc.lines()[-1], "no key, no complaint", 8)
        check(server.status_auth[-1] is None, "no Authorization header without a key")
        leave(s)

        # ---- no colour and ASCII
        fresh()
        server.mode = "500"
        s = start(env={"NO_COLOR": "1"})
        s.sees("Gideon")
        s.until(lambda sc: "status unavailable" in sc.lines()[-1], "no colour: the complaint", 10)
        check("[WARN] status unavailable" in header(s), "no colour says it in words: " + header(s))
        leave(s)
        s = start()
        s.sees("Gideon")
        s.until(lambda sc: "status unavailable" in sc.lines()[-1], "colour: the complaint", 10)
        check("[WARN]" not in header(s), "colour does not need the tag: " + header(s))
        leave(s)
        server.mode = "ok"
        s = start("--ascii")
        s.sees("Gideon")
        s.until(lambda sc: "cache 95%" in sc.lines()[-1], "ascii header", 10)
        s.send("\x0b")
        s.sees("Status")
        s.pump(0.3)
        leave(s)
        check(all(b < 128 for b in s.out), "ASCII only: %r" % [b for b in s.out if b >= 128][:10])
    finally:
        for s in live:
            s.close()
        server.sock.close()
        server.usock.close()
        shutil.rmtree(server.dir, ignore_errors=True)
    print("ok")


if __name__ == "__main__":
    main()
