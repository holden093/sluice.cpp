"""Transparent auto-start and clean Ctrl-C / SIGTERM shutdown for sluice-agent against a wrapped test_api_main.
Usage: test_autostart.py AGENT SERVER WORK"""
import glob
import json
import os
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
AGENT, SERVER, WORK = (os.path.abspath(a) for a in sys.argv[1:4])
LAUNCHER = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
from test_ui import Session, check  # noqa: E402


def write_wrapper(path, args_log, pid_file, real_server, fail_msg=None, delay_s=0.0):
    """Creates an executable wrapper script that mimics sluice-server --unix <sock> using test_api_main."""
    lines = [
        "#!/usr/bin/env python3",
        "import json, os, signal, subprocess, sys, time",
        "argv = sys.argv[1:]",
        "with open(%r, 'a') as f:" % args_log,
        "    f.write(json.dumps(argv) + '\\n')",
    ]
    if fail_msg is not None:
        lines += [
            "sys.stderr.write(%r + '\\n')" % fail_msg,
            "sys.exit(42)",
        ]
    else:
        lines += [
            "sock = None",
            "i = 0",
            "while i < len(argv):",
            "    if argv[i] == '--unix' and i + 1 < len(argv):",
            "        sock = argv[i + 1]; i += 2",
            "    else:",
            "        i += 1",
            "with open(%r, 'w') as f:" % pid_file,
            "    f.write(str(os.getpid()))",
            "if %r > 0:" % delay_s,
            "    time.sleep(%r)" % delay_s,
            "cmd = [%r, '--unix', sock]" % real_server,
            "p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=sys.stderr)",
            "def _fwd(signum, _frame):",
            "    try: p.send_signal(signum)",
            "    except OSError: pass",
            "signal.signal(signal.SIGTERM, _fwd)",
            "signal.signal(signal.SIGINT, _fwd)",
            "sys.exit(p.wait())",
        ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)


def wait_pid_gone(pid, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def wait_pid_file(path, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if os.path.exists(path):
            txt = open(path).read().strip()
            if txt.isdigit():
                return int(txt)
        time.sleep(0.02)
    raise AssertionError("pid file %s did not appear" % path)


def make_config(cfg_dir, model_file, missing_model=False):
    cfg = {
        "version": 1,
        "default_model": "demo",
        "models_dir": cfg_dir,
        "server": {"unix": True},
        "models": {
            "demo": {
                "path": os.path.join(cfg_dir, "missing.gguf") if missing_model else model_file,
                "kind": "model",
            }
        },
    }
    cfg_path = os.path.join(cfg_dir, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f)
    return cfg_path


def main():
    if os.path.exists(WORK):
        shutil.rmtree(WORK)
    os.makedirs(WORK, exist_ok=True)
    # Short runtime dir so Unix socket paths stay well under 108 bytes.
    runtime = tempfile.mkdtemp(prefix="sa-auto-", dir="/tmp")
    try:
        os.makedirs(os.path.join(runtime, "sluice"), mode=0o700, exist_ok=True)
        model_file = os.path.join(WORK, "demo.gguf")
        with open(model_file, "wb") as f:
            f.write(b"GGUF")
        cfg_ok = make_config(WORK, model_file, missing_model=False)
        missing_dir = os.path.join(WORK, "missing")
        os.makedirs(missing_dir, exist_ok=True)
        cfg_missing = make_config(missing_dir, model_file, missing_model=True)

        args_log = os.path.join(WORK, "server_args.jsonl")
        pid_file = os.path.join(WORK, "server.pid")
        wrapper = os.path.join(WORK, "fake_server.py")
        write_wrapper(wrapper, args_log, pid_file, SERVER)

        base_env = dict(os.environ, XDG_RUNTIME_DIR=runtime, SLUICE_CONFIG_FILE=cfg_ok,
                        SLUICE_TEST_AGENT_SERVER_BIN=wrapper)

        # (a) Auto-start spawns private session-<pid>.sock, runs -p turn, stops child & removes socket.
        p = subprocess.run(LAUNCHER + [AGENT, "-p", "hello auto"], capture_output=True, text=True,
                           timeout=20, env=base_env)
        check(p.returncode == 0 and p.stdout == "You said: hello auto\n",
              "case (a) rc=%d out=%r err=%r" % (p.returncode, p.stdout, p.stderr))
        child_pid = int(open(pid_file).read().strip())
        check(wait_pid_gone(child_pid), "case (a): child server %d still alive" % child_pid)
        leftover_socks = glob.glob(os.path.join(runtime, "sluice", "session-*.sock"))
        check(not leftover_socks, "case (a): leftover sockets %r" % leftover_socks)
        logged = [json.loads(line) for line in open(args_log)]
        check(len(logged) == 1 and logged[0][0] == "--unix" and "session-" in logged[0][1],
              "case (a) argv=%r" % logged)

        # (b) Forwarded engine flags arrive; server listen flags are never forwarded (and rejected if unknown).
        open(args_log, "w").close()
        os.remove(pid_file)
        p = subprocess.run(LAUNCHER + [AGENT, "demo", "-p", "flags ok", "-c", "4096", "-b", "512", "-t", "4",
                                       "--cpus", "0-3", "--no-pin", "--cpu", "--cache-mib", "1024",
                                       "--draft-max", "1", "-P", "non-thinking", "--temp", "0.7", "--top-p", "0.8",
                                       "--top-k", "20", "--min-p", "0.05", "--presence-penalty", "1.5",
                                       "--think", "off", "--effort", "low", "--lora", "a.gguf:0.5",
                                       "--lora", "b.gguf", "--steer", "s.gguf", "--steer-scale", "0.2",
                                       "--steer-mode", "add", "--steer-layers", "1-4",
                                       "--mem-target-gib", "12", "--idle-release", "60",
                                       "--idle-floor-mib", "512", "--grow-background", "on",
                                       "--preload-hot", "off", "--restore-points-mib", "256"],
                           capture_output=True, text=True, timeout=20, env=base_env)
        check(p.returncode == 0 and p.stdout == "You said: flags ok\n",
              "case (b) rc=%d out=%r err=%r" % (p.returncode, p.stdout, p.stderr))
        argv = json.loads(open(args_log).readline())
        for tok in ("-m", "demo", "-c", "4096", "-b", "512", "-t", "4", "--cpus", "0-3", "--no-pin", "--cpu",
                    "--cache-mib", "1024", "--draft-max", "1", "-P", "non-thinking", "--temp", "0.7", "--top-p", "0.8",
                    "--top-k", "20", "--min-p", "0.05", "--presence-penalty", "1.5", "--think", "off",
                    "--effort", "low", "a.gguf:0.5", "b.gguf", "--steer", "s.gguf", "--steer-scale", "0.2",
                    "--steer-mode", "add", "--steer-layers", "1-4", "--mem-target-gib", "12",
                    "--idle-release", "60", "--idle-floor-mib", "512", "--grow-background", "on",
                    "--preload-hot", "off", "--restore-points-mib", "256"):
            check(tok in argv, "case (b): missing %r in %r" % (tok, argv))
        for forbidden in ("--host", "--port", "--allow-open-bind", "--queue"):
            check(forbidden not in argv, "case (b): forbidden %r in %r" % (forbidden, argv))
        check(argv.count("--unix") == 1, "case (b): expected single --unix in %r" % argv)
        check(wait_pid_gone(int(open(pid_file).read().strip())), "case (b): child leaked")

        # (c) Missing catalog model prints sluice-download hint WITHOUT spawning.
        open(args_log, "w").close()
        miss_env = dict(base_env, SLUICE_CONFIG_FILE=cfg_missing)
        p = subprocess.run(LAUNCHER + [AGENT, "-p", "hi"], capture_output=True, text=True,
                           timeout=10, env=miss_env)
        check(p.returncode == 3 and "sluice-download demo" in p.stderr,
              "case (c) rc=%d err=%r" % (p.returncode, p.stderr))
        check(open(args_log).read() == "", "case (c): server must not spawn for missing model")

        # (d) Server startup failure surfaces server stderr cleanly.
        fail_log = os.path.join(WORK, "fail_args.jsonl")
        fail_wrap = os.path.join(WORK, "fail_server.py")
        write_wrapper(fail_wrap, fail_log, pid_file, SERVER, fail_msg="synthetic boom during load")
        fail_env = dict(base_env, SLUICE_TEST_AGENT_SERVER_BIN=fail_wrap)
        p = subprocess.run(LAUNCHER + [AGENT, "-p", "hi"], capture_output=True, text=True,
                           timeout=10, env=fail_env)
        check(p.returncode == 3 and "synthetic boom during load" in p.stderr and "42" in p.stderr,
              "case (d) rc=%d err=%r" % (p.returncode, p.stderr))
        check(not glob.glob(os.path.join(runtime, "sluice", "session-*.sock")),
              "case (d): leftover socket after failure")

        pty_env = {"XDG_RUNTIME_DIR": runtime, "SLUICE_CONFIG_FILE": cfg_ok,
                   "SLUICE_TEST_AGENT_SERVER_BIN": wrapper}

        # (e) Interactive PTY: mid-stream Ctrl-C cancels reply, non-empty Ctrl-C clears + second exits,
        #     empty-prompt Ctrl-C exits cleanly and stops child server & removes socket.
        os.makedirs(os.path.join(WORK, "project"), exist_ok=True)
        os.remove(pid_file)
        s = Session("--project", os.path.join(WORK, "project"), env=pty_env)
        try:
            s.sees("Gideon", 15)
            child_pid = wait_pid_file(pid_file)
            s.send("stub:forever ctrlc\r")
            s.sees("more more")
            s.send("\x03")  # cancels active stream, stays at prompt
            s.sees("(stopped)")
            check(s.p.poll() is None, "case (e): mid-stream Ctrl-C must not exit")
            # non-empty Ctrl-C clears & shows toast; second Ctrl-C within 1 s exits
            s.send("draft text")
            s.sees("draft text")
            s.send("\x03")
            s.sees("Press Ctrl-C again to exit")
            check(s.p.poll() is None, "case (e): first Ctrl-C on non-empty input must not exit")
            s.send("\x03")
            s.finish(0)
            check(wait_pid_gone(child_pid), "case (e): child server %d still alive after double Ctrl-C" % child_pid)
            check(not glob.glob(os.path.join(runtime, "sluice", "session-*.sock")),
                  "case (e): leftover socket after double Ctrl-C")
        finally:
            s.close()

        # Empty-prompt Ctrl-C exits immediately and stops child server.
        os.remove(pid_file)
        s = Session("--project", os.path.join(WORK, "project"), env=pty_env)
        try:
            s.sees("Gideon", 15)
            child_pid = wait_pid_file(pid_file)
            s.send("\x03")
            s.finish(0)
            check(wait_pid_gone(child_pid), "case (e2): child server %d still alive" % child_pid)
            check(not glob.glob(os.path.join(runtime, "sluice", "session-*.sock")),
                  "case (e2): leftover socket")
        finally:
            s.close()

        # SIGTERM during interactive mode still terminates with -SIGTERM AND stops child server.
        os.remove(pid_file)
        s = Session("--project", os.path.join(WORK, "project"), env=pty_env)
        try:
            s.sees("Gideon", 15)
            child_pid = wait_pid_file(pid_file)
            os.kill(s.p.pid, signal.SIGTERM)
            end = time.monotonic() + 10
            while s.p.poll() is None and time.monotonic() < end:
                s.pump(0.05)
            s.pump(0.2)
            check(s.p.poll() == -signal.SIGTERM, "case (e3): expected -SIGTERM, got %r" % s.p.poll())
            s.restored()
            check(wait_pid_gone(child_pid), "case (e3): child server %d still alive after SIGTERM" % child_pid)
            check(not glob.glob(os.path.join(runtime, "sluice", "session-*.sock")),
                  "case (e3): leftover socket after SIGTERM")
        finally:
            s.close()

        # (f) Existing default server.sock and explicit --url reuse external server without stopping it.
        ext_sock = os.path.join(runtime, "sluice", "server.sock")
        ext = subprocess.Popen(LAUNCHER + [SERVER, "--unix", ext_sock], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            end = time.monotonic() + 10
            while not os.path.exists(ext_sock) and time.monotonic() < end:
                time.sleep(0.02)
            check(os.path.exists(ext_sock), "external server socket did not appear")
            open(args_log, "w").close()
            p = subprocess.run(LAUNCHER + [AGENT, "-p", "reuse default"], capture_output=True, text=True,
                               timeout=10, env=base_env)
            check(p.returncode == 0 and p.stdout == "You said: reuse default\n",
                  "case (f1) rc=%d out=%r err=%r" % (p.returncode, p.stdout, p.stderr))
            check(open(args_log).read() == "", "case (f1): must not spawn when default server.sock is healthy")
            check(ext.poll() is None, "case (f1): external server was stopped")

            p = subprocess.run(LAUNCHER + [AGENT, "--url", "unix:" + ext_sock, "-p", "explicit url"],
                               capture_output=True, text=True, timeout=10, env=base_env)
            check(p.returncode == 0 and p.stdout == "You said: explicit url\n",
                  "case (f2) rc=%d out=%r err=%r" % (p.returncode, p.stdout, p.stderr))
            check(open(args_log).read() == "", "case (f2): must not spawn with explicit --url")
            check(ext.poll() is None, "case (f2): external server was stopped")
        finally:
            ext.terminate()
            ext.wait(timeout=10)
    finally:
        shutil.rmtree(runtime, ignore_errors=True)
    print("ok")


if __name__ == "__main__":
    main()
