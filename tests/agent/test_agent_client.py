"""sluice-agent --once against the stand-in server (tests/server/test_api_main.c) over its Unix socket and TCP, and against
a small server of this file for what the stand-in does not send. Usage: test_agent_client.py AGENT SERVER WORK MODELS"""
import json
import os
import tempfile
import shutil
import atexit
import pty
import select
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time

AGENT = SERVER = MODELS = None
LAUNCHER = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))


def check(ok, what):
    if not ok:
        raise AssertionError(what)


class Server:
    def __init__(self, *args):
        self.log = []
        self.p = subprocess.Popen(LAUNCHER + [SERVER, "--port", "0", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        check(select.select([self.p.stdout], [], [], 10)[0], "no start line")
        self.port = int(self.p.stdout.readline().split()[1])
        self.reader = threading.Thread(target=lambda: self.log.extend(self.p.stderr), daemon=True)
        self.reader.start()

    def wait_log(self, text, seconds=5):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if any(text in line for line in list(self.log)):
                return
            time.sleep(0.005)
        raise AssertionError("no %r in the server's log: %r" % (text, self.log[-10:]))

    def stop(self):
        self.p.send_signal(signal.SIGTERM)
        self.p.wait(timeout=10)
        self.reader.join(5)


def agent(prompt, *args, env=None):
    p = subprocess.run(LAUNCHER + [AGENT, "--once", prompt, *args], capture_output=True, timeout=30,
                       env=dict(os.environ, **(env or {})))
    return p.returncode, p.stdout.decode(), p.stderr.decode()


def expect(got, code, out=None, err=()):
    check(got[0] == code, "exit %d, wanted %d: out %r err %r" % (got[0], code, got[1], got[2]))
    if out is not None:
        check(got[1] == out, "stdout %r, wanted %r" % (got[1], out))
    for word in err:
        check(word in got[2], "no %r in stderr %r" % (word, got[2]))


def against_standin(s, at):
    expect(agent("hello there", *at), 0, "You said: hello there\n")
    expect(agent("stub:reasoning", *at), 0, "[thinking, folded: 25 characters]\nHere is the answer.\n")
    expect(agent("stub:tool", *at), 0, '[tool call: read_file {"path": "src/main.c"}]\n')
    expect(agent("stub:say_tool", *at), 0, 'Let me look.\n[tool call: read_file {"path": "src/main.c"}]\n')
    # errors, in words, with the server's hint
    expect(agent("stub:error", *at), 1, "",
           ["The stand-in engine failed as asked.", "Remove stub:error from the message.", "HTTP 500"])
    expect(agent("stub:context_full", *at), 1, "", ["longer than the model can read", "shorten the history", "HTTP 400"])
    expect(agent("stub:late_error", *at), 1, "partial \n", ["The stand-in engine failed as asked."])
    expect(agent("x", "--model", "sluice:nope", *at), 1, "", ["There is no preset", "planner, coder"])
    expect(agent("a b c d", "--max-tokens", "2", *at), 4, "You said: \n", ["token limit"])
    # the settings file reaches the server
    got = agent("stub:request", "--settings", MODELS + "/stand-in.profile", *at)
    expect(got, 0)
    seen = json.loads(got[1])
    check(seen["temperature"] == 0.5 and seen["top_k"] == 20 and seen["reasoning_effort"] == "low" and
          seen["enable_thinking"] == 1, "request %r" % seen)

    # cancel: Ctrl-C closes the connection, and the server stops the turn
    tag = "stub:forever " + at[1][:4]
    p = subprocess.Popen(LAUNCHER + [AGENT, "--once", tag, *at], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    check(select.select([p.stdout], [], [], 10)[0] and os.read(p.stdout.fileno(), 100).startswith(b"more "), "streaming")
    p.send_signal(signal.SIGINT)
    _, err = p.communicate(timeout=10)
    check(p.returncode == 130 and b"cancelled" in err, "cancel: %d %r" % (p.returncode, err))
    s.wait_log("cancel " + tag)


def on_a_terminal(args):
    """What reaches a terminal: stdout is a pseudo-terminal."""
    master, slave = pty.openpty()
    p = subprocess.Popen(LAUNCHER + [AGENT, *args], stdout=slave, stderr=subprocess.PIPE)
    os.close(slave)
    out = b""
    while select.select([master], [], [], 10)[0]:
        try:
            part = os.read(master, 4096)
        except OSError:
            break
        if not part:
            break
        out += part
    p.wait(timeout=10)
    os.close(master)
    p.stderr.close()
    return p.returncode, out.decode(), ""


class Fake:
    """Answers every request with the given bytes, sent in small pieces."""

    def __init__(self, reply, piece=7, close=True):
        self.reply, self.piece, self.close, self.requests = reply, piece, close, []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen()
        self.url = "http://127.0.0.1:%d" % self.sock.getsockname()[1]
        self.kept = []
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            head = b""
            while b"\r\n\r\n" not in head:
                head += c.recv(4096)
            self.requests.append(head)
            try:
                for i in range(0, len(self.reply), self.piece):
                    c.sendall(self.reply[i:i + self.piece])
                    time.sleep(0.001)
                if self.close:
                    c.shutdown(socket.SHUT_WR)
                self.kept.append(c)
            except OSError:
                pass


def sse(*events, status="200 OK", kind="text/event-stream"):
    body = "".join("data: %s\n\n" % (e if isinstance(e, str) else json.dumps(e)) for e in events)
    return ("HTTP/1.1 %s\r\nContent-Type: %s\r\nConnection: close\r\n\r\n" % (status, kind) + body).encode()


def delta(finish=None, **d):
    return {"choices": [{"index": 0, "delta": d, "finish_reason": finish}]}


def against_fake():
    # other servers: "reasoning" alone, no length of the body, arguments in several parts, two calls
    call = lambda i, args, **more: {"index": i, "function": dict(arguments=args, **more.pop("f", {})), **more}
    f = Fake(sse(delta(role="assistant"), delta(reasoning="hm"), delta(content="é fine"),
                 delta(tool_calls=[call(0, "", id="a", f={"name": "read_file"})]),
                 delta(tool_calls=[call(0, '{"path":')]), delta(tool_calls=[call(0, '"x"}')]),
                 delta(tool_calls=[call(1, "{}", id="b", f={"name": "list_dir"})]),
                 delta("tool_calls"), "[DONE]"), piece=3)
    expect(agent("x", "--url", f.url), 0,
           '[thinking, folded: 2 characters]\né fine\n[tool call: read_file {"path":"x"}]\n[tool call: list_dir {}]\n')
    check(b"POST /v1/chat/completions HTTP/1.1" in f.requests[0] and b"Authorization" not in f.requests[0], "request")

    # an error without a hint, as llama.cpp and others write it; and one that is no JSON
    f = Fake(sse(status="503 Service Unavailable", kind="application/json") + b'{"error":{"message":"Loading model"}}')
    expect(agent("x", "--url", f.url), 1, "", ["Loading model", "HTTP 503"])
    f = Fake(sse(status="404 Not Found", kind="text/html") + b"<h1>no</h1>\x1b[2J")
    got = agent("x", "--url", f.url)
    expect(got, 1, "", ["HTTP 404"])
    check("\x1b" not in got[2], "the server's bytes reach the terminal: %r" % got[2])
    # not a reply at all, a stream that stops half-way, and silence
    f = Fake(b"SSH-2.0-OpenSSH\r\n")
    expect(agent("x", "--url", f.url), 3, "", ["not an HTTP"])
    f = Fake(sse(delta(content="half")))
    expect(agent("x", "--url", f.url), 3, "half\n", ["ended before"])
    f = Fake(sse(delta(content="z"), "not json"))
    expect(agent("x", "--url", f.url), 3, "z\n", ["cannot read"])
    f = Fake(sse(delta(content="slow")), close=False)
    start = time.monotonic()
    expect(agent("x", "--url", f.url, "--timeout", "1"), 3, "slow\n", ["nothing for 1 second"])
    check(time.monotonic() - start < 5, "timeout")

    # on a terminal the model's text cannot move the cursor or change colours; a file gets it as it is
    f = Fake(sse(delta(content="a\u001b[31mb\u009b2J\tc\n"), delta("stop"), "[DONE]"))
    got = on_a_terminal(["--once", "x", "--url", f.url])
    check(got[0] == 0 and "\x1b" not in got[1] and "\x9b" not in got[1] and "a�[31mb�2J\tc" in got[1],
          "terminal %r" % (got,))
    expect(agent("x", "--url", f.url), 0, "a\u001b[31mb\u009b2J\tc\n")


def limits(s, tcp, work):
    """Nothing is cut short without a word."""
    one = lambda i, args: {"index": i, "id": "c%d" % i, "function": {"name": "list_dir", "arguments": args}}
    f = Fake(sse(delta(tool_calls=[one(i, "{}") for i in range(64)]), delta("tool_calls"), "[DONE]"), piece=4096)
    got = agent("x", "--url", f.url)
    expect(got, 0)
    check(got[1].count("[tool call: ") == 64, "64 calls: %d" % got[1].count("[tool call: "))
    f = Fake(sse(delta(content="text"), delta(tool_calls=[one(i, "{}") for i in range(65)]), delta("tool_calls"), "[DONE]"),
             piece=4096)
    expect(agent("x", "--url", f.url), 1, "text\n", ["more than 64 tool calls"])
    big = "a" * (1 << 20)
    f = Fake(sse(delta(tool_calls=[one(0, big)]), delta("tool_calls"), "[DONE]"), piece=65536)
    got = agent("x", "--url", f.url)
    expect(got, 0)
    check(len(got[1]) > 1 << 20, "1 MiB of arguments")
    f = Fake(sse(delta(tool_calls=[one(0, big)]), delta(tool_calls=[{"index": 0, "function": {"arguments": "b"}}]),
                 delta("tool_calls"), "[DONE]"), piece=65536)
    expect(agent("x", "--url", f.url), 1, "", ["arguments", "1 MiB"])
    long_key = work + "/long-key"
    for length, code in ((511, 1), (512, 2), (4000, 2)):
        with open(long_key, "w") as out:
            out.write("k" * length + "\n")
        got = agent("x", "--url", tcp, "--api-key-file", long_key)
        expect(got, code, "", ["API key"] + (["511"] if code == 2 else ["HTTP 401"]))
    with open(long_key, "w") as out:
        out.write("sk-test-123")  # no newline at the end
    expect(agent("x", "--url", tcp, "--api-key-file", long_key), 0, "You said: x\n")


def main():
    global AGENT, SERVER, MODELS
    AGENT, SERVER, work, MODELS = (os.path.abspath(a) for a in sys.argv[1:5])
    os.makedirs(work, exist_ok=True)
    # the socket's path is at most 107 bytes: a short folder of its own, not the work folder (often a long build path)
    runtime = tempfile.mkdtemp(prefix="sa-", dir=os.environ.get("XDG_RUNTIME_DIR") or "/tmp")
    atexit.register(shutil.rmtree, runtime, True)
    os.makedirs(runtime + "/sluice", mode=0o700, exist_ok=True)
    sock = runtime + "/sluice/server.sock"
    key = work + "/key"
    with open(key, "w") as f:
        f.write("sk-test-123\n")
    os.environ["XDG_RUNTIME_DIR"] = runtime
    s = Server("--unix", sock, "--api-key-file", key)
    try:
        tcp = "http://127.0.0.1:%d" % s.port
        against_standin(s, ["--url", "unix:" + sock])
        against_standin(s, ["--url", tcp, "--api-key-file", key])
        expect(agent("by default"), 0, "You said: by default\n")  # the socket under XDG_RUNTIME_DIR
        expect(agent("x", "--url", tcp), 1, "", ["API key", "--api-key-file", "HTTP 401"])
        expect(agent("x", "--url", tcp, "--api-key-file", work + "/none"), 2, "", ["cannot read"])
        expect(agent("x", "--url", "unix:" + runtime + "/none"), 3, "", ["Cannot connect", "sluice-server"])
        closed = socket.socket()
        closed.bind(("127.0.0.1", 0))
        expect(agent("x", "--url", "http://127.0.0.1:%d" % closed.getsockname()[1]), 3, "", ["Cannot connect"])
        closed.close()
        # a remote address: refused without the flag, marked with it (192.0.2.0/24 is reserved for examples)
        start = time.monotonic()
        expect(agent("x", "--url", "http://192.0.2.1:8080"), 2, "", ["remote", "--allow-remote"])
        check(time.monotonic() - start < 2, "refused only after trying")
        expect(agent("x", "--url", "http://192.0.2.1:8080", "--allow-remote", "--timeout", "1"), 3, "",
               ["[REMOTE 192.0.2.1:8080]", "not encrypted"])
        got = agent("hi", "--url", tcp, "--api-key-file", key)
        check("REMOTE" not in got[2], "loopback is not remote: %r" % got[2])
        for bad in (["--url", "https://127.0.0.1"], ["--max-tokens", "x"], ["--nope"], ["--timeout", "0"]):
            expect(agent("x", *bad), 2, "")
        expect(agent("\udcff"), 2, "", ["UTF-8"])
        p = subprocess.run(LAUNCHER + [AGENT], capture_output=True, timeout=10)
        check(p.returncode == 2 and b"--once" in p.stderr, "no arguments, no terminal %r" % p)
        p = subprocess.run(LAUNCHER + [AGENT, "--help"], capture_output=True, timeout=10)
        check(p.returncode == 0 and b"Quick start:" in p.stdout and b"--allow-remote" in p.stdout, "help %r" % p)
        p_h = subprocess.run(LAUNCHER + [AGENT, "-h"], capture_output=True, timeout=10)
        check(p_h.returncode == 0 and p_h.stdout == p.stdout, "-h differs from --help")
        p_v1 = subprocess.run(LAUNCHER + [AGENT, "--version"], capture_output=True, timeout=10)
        p_v2 = subprocess.run(LAUNCHER + [AGENT, "-V"], capture_output=True, timeout=10)
        check(p_v1.returncode == 0 and p_v2.returncode == 0 and p_v1.stdout == p_v2.stdout and p_v1.stdout.startswith(b"sluice-agent "), "-V %r" % p_v2)
        # short aliases: -p, -C, -u :PORT, --port, -m, -n, -r (refused with -p)
        for uflags in (["-u", ":%d" % s.port], ["--port", str(s.port)]):
            pr = subprocess.run(LAUNCHER + [AGENT, "-p", "alias-ok", "-C", work, "-m", "my-model", "-n", "16", "--api-key-file", key] + uflags,
                                capture_output=True, text=True, timeout=20)
            check(pr.returncode == 0 and "You said: alias-ok" in pr.stdout, "aliases %r failed: rc=%d out=%r err=%r" % (uflags, pr.returncode, pr.stdout, pr.stderr))
        p_badport = subprocess.run(LAUNCHER + [AGENT, "-p", "x", "-u", ":notaport"], capture_output=True, text=True, timeout=10)
        check(p_badport.returncode == 2, "-u :notaport rc=%d" % p_badport.returncode)
        p_badport2 = subprocess.run(LAUNCHER + [AGENT, "-p", "x", "--port", "70000"], capture_output=True, text=True, timeout=10)
        check(p_badport2.returncode == 2, "--port 70000 rc=%d" % p_badport2.returncode)
        p_rconf = subprocess.run(LAUNCHER + [AGENT, "-p", "x", "-r"], capture_output=True, text=True, timeout=10)
        check(p_rconf.returncode == 2 and "--resume" in p_rconf.stderr, "-r with -p rc=%d err=%r" % (p_rconf.returncode, p_rconf.stderr))
        # a reader that goes away
        p = subprocess.run(shlex.join(LAUNCHER + [AGENT, "--once", "stub:slow=50,2"]) + " | head -c 3", shell=True, capture_output=True, timeout=20)
        check(p.stdout == b"t0 " and b"write" in p.stderr, "broken pipe %r" % p)
        against_fake()
        limits(s, tcp, work)
    finally:
        s.stop()
    print("ok")


main()
