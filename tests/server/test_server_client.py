#!/usr/bin/env python3
"""The transport seen by a real HTTP client (Python's http.client) over TCP and over the Unix socket.

Usage: test_server_client.py <test_server_main binary> <work dir>
"""
import http.client
import json
import os
import select
import shlex
import signal
import socket
import stat
import subprocess
import sys
import time

SOCK = "run/sluice/server.sock"


class UnixConnection(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=5)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def check(ok, what):
    if not ok:
        raise AssertionError(what)


def request(conn, method, path, body=None, headers={}, **kw):
    conn.request(method, path, body=body, headers=headers, **kw)
    r = conn.getresponse()
    return r.status, dict(r.getheaders()), r.read()


def cancelled(conn):
    return int(request(conn, "GET", "/cancelled")[2])


def exercise(make):
    conn = make()
    check(request(conn, "GET", "/hello")[::2] == (200, b"hi\n"), "hello")
    first = conn.sock
    body = os.urandom(300000)
    status, headers, got = request(conn, "POST", "/echo", body)
    check(status == 200 and got == body and headers["X-Method"] == "POST", "echo with Content-Length")
    status, _, got = request(conn, "POST", "/echo", iter([b"ab", b"cd" * 5000]), encode_chunked=True)
    check(status == 200 and got == b"ab" + b"cd" * 5000, "chunked echo")
    status, _, got = request(conn, "GET", "/defer")
    check(status == 200 and got == b"later\n", "deferred answer")
    status, headers, got = request(conn, "GET", "/sse")
    check(status == 200 and headers["Content-Type"] == "text/event-stream", "sse headers")
    check(got == b'data: {"n":1}\n\nevent: status\ndata: two\ndata: lines\n\ndata: [DONE]\n\n', "sse body %r" % got)
    status, headers, got = request(conn, "GET", "/nothing")
    err = json.loads(got)["error"]
    check(status == 404 and err["type"] == "not_found" and err["message"] and err["hint"], "error shape")
    check(headers["Content-Type"] == "application/json", "error content type")
    check(conn.sock is first, "one connection was kept alive")

    # A web page that rebinds its name to this address still sends its own name: refused on TCP only.
    other = make()
    status, _, got = request(other, "GET", "/hello", headers={"Host": "evil.example"})
    if isinstance(other, UnixConnection):
        check(status == 200, "any Host on the Unix socket")
    else:
        check(status == 421 and json.loads(got)["error"]["type"] == "invalid_request", "foreign Host: %d" % status)
    other.close()

    # Closing in the middle of a stream cancels the request.
    before = cancelled(conn)
    other = make()
    other.request("GET", "/hang")
    r = other.getresponse()
    check(r.status == 200, "stream began")
    seen = b""
    while b"keep-alive" not in seen:
        piece = r.read1(4096)
        check(piece, "stream ended early")
        seen += piece
    check(b"data: start\n\n" in seen, "first event")
    r.close()
    other.close()
    deadline = time.monotonic() + 3
    while cancelled(conn) != before + 1:
        check(time.monotonic() < deadline, "the closed stream was not cancelled")
        time.sleep(0.02)
    conn.close()


LAUNCHER = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))


def start(binary, *args):
    p = subprocess.Popen(LAUNCHER + [binary, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if not select.select([p.stdout], [], [], 5)[0]:
        p.kill()
        raise AssertionError("no start line")
    line = p.stdout.readline()
    if not line.startswith(b"listening "):
        p.kill()
        raise AssertionError("did not start: %r %r" % (line, p.communicate()[1]))
    return p, int(line.split()[1])


def main():
    binary, work = os.path.abspath(sys.argv[1]), sys.argv[2]
    os.makedirs(work, exist_ok=True)
    os.chdir(work)
    os.makedirs("run", mode=0o700, exist_ok=True)
    args = ("--port", "0", "--unix", SOCK, "--keepalive-ms", "100")
    p, port = start(binary, *args)
    try:
        check(stat.S_IMODE(os.stat(SOCK).st_mode) == 0o600, "socket mode")
        check(stat.S_IMODE(os.stat("run/sluice").st_mode) == 0o700, "directory mode")
        exercise(lambda: http.client.HTTPConnection("127.0.0.1", port, timeout=5))
        print("ok   tcp")
        exercise(lambda: UnixConnection(SOCK))
        print("ok   unix")

        second = subprocess.run(LAUNCHER + [binary, *args], capture_output=True, timeout=5)
        check(second.returncode == 1 and b"already" in second.stderr, "second server: %r" % second.stderr)
        check(request(UnixConnection(SOCK), "GET", "/hello")[0] == 200, "first server still answers")
        print("ok   second server refused")

        # SIGKILL leaves the socket behind; the next start replaces it.
        p.kill()
        p.wait()
        check(os.path.exists(SOCK), "stale socket left")
        p, port = start(binary, *args)
        check(request(UnixConnection(SOCK), "GET", "/hello")[0] == 200, "restart over a stale socket")
        print("ok   stale socket")

        p.send_signal(signal.SIGTERM)
        check(p.wait(timeout=5) == 0, "clean exit")
        check(not os.path.exists(SOCK), "socket removed on exit")
        print("ok   clean exit")
    finally:
        if p.poll() is None:
            p.kill()
        err = p.communicate()[1]
        if err:
            sys.stderr.write(err.decode(errors="replace"))


if __name__ == "__main__":
    main()
