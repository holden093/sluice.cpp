#!/usr/bin/env python3
"""Tests sluice-server zero-arg start from config.json, server defaults, model settings,
config-only & profile+config presets, /health + /v1/chat/completions, generation-default CLI
flags, and precedence overrides. Uses make_synth (no real model required).

Usage: test_server_config.py SLUICE_SERVER MAKE_SYNTH WORKDIR
"""
import http.client
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile

server_bin, make_synth, work = sys.argv[1:4]
launcher = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
os.makedirs(work, exist_ok=True)
models = subprocess.run(launcher + [make_synth, work], capture_output=True, text=True, check=True).stdout.split()
model = models[1]  # single-file synth qwen4exp

fails = []


def check(cond, msg):
    if not cond:
        print("FAIL:", msg, flush=True)
        fails.append(msg)


def start_server(args, env=None, cwd=None):
    e = dict(os.environ)
    e.pop("SLUICE_CONFIG_FILE", None)
    e["XDG_CONFIG_HOME"] = os.path.join(work, "empty-xdg")
    os.makedirs(e["XDG_CONFIG_HOME"], exist_ok=True)
    if env:
        e.update(env)
    p = subprocess.Popen(
        launcher + [os.path.abspath(server_bin)] + args,
        cwd=cwd,
        env=e,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    line = p.stdout.readline()
    return p, line


def stop_server(p):
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
    _, err = p.communicate(timeout=30)
    return err


def unix_get(sock_path, path):
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(30)
    s.connect(sock_path)
    s.sendall(("GET %s HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n" % path).encode())
    buf = b""
    while True:
        chunk = s.recv(4096)
        if not chunk:
            break
        buf += chunk
    s.close()
    head, _, body = buf.partition(b"\r\n\r\n")
    status = int(head.split(b"\r\n", 1)[0].split()[1])
    return status, body.decode("utf-8", errors="replace")


def tcp_json(port, method, path, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        conn.request(method, path, body=data, headers={"Content-Type": "application/json"})
    else:
        conn.request(method, path)
    resp = conn.getresponse()
    body = resp.read().decode("utf-8", errors="replace")
    conn.close()
    return resp.status, json.loads(body)


def pick_free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def main():
    rt = tempfile.mkdtemp(prefix="sl-cfg-rt-", dir="/tmp")
    fallback_port = pick_free_port()
    try:
        # 1. Zero-arg start from config.json (default_model, server.unix=true, settings, presets)
        cfg1 = os.path.join(work, "cfg1.json")
        with open(cfg1, "w") as f:
            json.dump({
                "version": 1,
                "default_model": "synth-q4",
                "server": {
                    "unix": True,
                    "host": "127.0.0.1",
                    "port": fallback_port,
                    "device": "cpu",
                    "threads": 2,
                    "queue": 3,
                    "restore_points_mib": 2,
                    "idle_release": 0,
                },
                "families": {
                    "synth-fam": {
                        "settings": {
                            "ctx_size": 512,
                            "batch_size": 32,
                            "cache_mib": 64,
                            "draft_max": 0,
                            "think": False,
                            "temp": 0.0,
                            "top_p": 0.9,
                            "top_k": 10,
                            "min_p": 0.05,
                            "presence_penalty": 0.25,
                            "preset": "custom",
                        },
                        "presets": {
                            "custom": {
                                "think": False,
                                "temp": 0.0,
                                "top_k": 5,
                            },
                            "thinking": {
                                "temp": 0.42,
                            },
                        },
                        "files": {
                            "synth-q4": {
                                "path": model,
                                "kind": "model",
                            }
                        },
                    }
                },
            }, f)

        p, line = start_server([], env={"SLUICE_CONFIG_FILE": cfg1, "XDG_RUNTIME_DIR": rt})
        sock = os.path.join(rt, "sluice", "server.sock")
        check(line.strip() == "listening 0" and os.path.exists(sock), "zero-arg unix start failed: %r" % (line,))
        if os.path.exists(sock):
            code, body = unix_get(sock, "/health")
            check(code == 200, "zero-arg /health returned %d: %r" % (code, body))
            code, st_txt = unix_get(sock, "/v1/sluice/status")
            st = json.loads(st_txt)
            check(code == 200, "zero-arg /v1/sluice/status returned %d" % code)
            check(st["context"]["limit"] == 512, "ctx_size from config.json: %r" % st.get("context"))
            check(st["restore_points"]["budget_bytes"] == 2 << 20, "restore_points_mib from config.json: %r" % st.get("restore_points"))
            check(st.get("thinking", {}).get("default") == "off", "thinking.default from config.json preset: %r" % st.get("thinking"))
            code, models_txt = unix_get(sock, "/v1/models")
            models_resp = json.loads(models_txt)
            mids = [m["id"] for m in models_resp.get("data", [])]
            check(code == 200 and "sluice:custom" in mids and "sluice:thinking" in mids, "config-only preset 'custom' missing in /v1/models: %r" % mids)
        err = stop_server(p)
        check("sluice: config " + cfg1 in err, "stderr missing config path line: %r" % err[-300:])

        # 2. Zero-arg fallback to TCP when XDG_RUNTIME_DIR is unset
        env_no_rt = {"SLUICE_CONFIG_FILE": cfg1}
        p, line = start_server([], env=env_no_rt)
        if "XDG_RUNTIME_DIR" in os.environ:
            # Ensure XDG_RUNTIME_DIR is actually absent inside child
            stop_server(p)
            clean_env = {k: v for k, v in os.environ.items() if k != "XDG_RUNTIME_DIR"}
            clean_env["SLUICE_CONFIG_FILE"] = cfg1
            clean_env["XDG_CONFIG_HOME"] = os.path.join(work, "empty-xdg")
            p = subprocess.Popen(
                launcher + [os.path.abspath(server_bin)],
                env=clean_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            line = p.stdout.readline()
        check(line.startswith("listening ") and int(line.split()[1]) > 0, "TCP fallback without XDG_RUNTIME_DIR failed: %r" % (line,))
        port = int(line.split()[1]) if line.startswith("listening ") else 0
        if port > 0:
            code, body = tcp_json(port, "GET", "/health")
            check(code == 200, "TCP fallback /health failed: %d" % code)
            code, reply = tcp_json(port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 2,
                "stream": False,
            })
            check(code == 200 and reply.get("choices"), "TCP fallback /v1/chat/completions failed: %d %r" % (code, reply))
        err = stop_server(p)
        check("falling back to" in err, "TCP fallback note missing: %r" % err[-300:])

        # 3. CLI overrides (--host/--port TCP-only, --think, --effort, --temp, --top-p, --top-k, --min-p, --presence-penalty, -P)
        p, line = start_server(
            ["--host", "127.0.0.1", "--port", "0", "--think", "on", "--effort", "low",
             "--temp", "0.3", "--top-p", "0.75", "--top-k", "12", "--min-p", "0.02",
             "--presence-penalty", "0.5", "--restore-points-mib", "4", "-c", "768"],
            env={"SLUICE_CONFIG_FILE": cfg1, "XDG_RUNTIME_DIR": rt},
        )
        check(line.startswith("listening ") and int(line.split()[1]) > 0, "CLI TCP override failed: %r" % (line,))
        port = int(line.split()[1]) if line.startswith("listening ") else 0
        if port > 0:
            code, st = tcp_json(port, "GET", "/v1/sluice/status")
            check(code == 200, "override status failed")
            check(st["context"]["limit"] == 768, "-c 768 override failed: %r" % st.get("context"))
            check(st["restore_points"]["budget_bytes"] == 4 << 20, "--restore-points-mib 4 override failed: %r" % st.get("restore_points"))
            check(st.get("thinking", {}).get("default") == "on", "--think on override failed: %r" % st.get("thinking"))
        err = stop_server(p)
        check("listening on " + os.path.join(rt, "sluice", "server.sock") not in err, "TCP-only override should not open unix socket: %r" % err)

        # 4. --no-config with no model fails cleanly; bad --effort / --config fails cleanly
        for bad_args, want in (
            (["--no-config"], "no model file"),
            (["--config", cfg1, "--no-config"], "exclude each other"),
            (["--config", os.path.join(work, "missing.json")], "missing.json"),
            (["--config", cfg1, "--effort", "bogus_level"], "unknown effort"),
            (["--config", cfg1, "-P", "no_such_preset"], "unknown preset"),
            (["--config", cfg1, "--temp", "-1"], "--temp"),
            (["--config", cfg1, "--top-p", "1.5"], "--top-p"),
            (["--config", cfg1, "--min-p", "-0.1"], "--min-p"),
            (["--config", cfg1, "--top-k", "-1"], "--top-k"),
            (["--config", cfg1, "--think", "maybe"], "--think"),
        ):
            r = subprocess.run(launcher + [os.path.abspath(server_bin)] + bad_args, capture_output=True, text=True, timeout=60)
            check(r.returncode != 0 and want in r.stderr, "bad args %r: rc=%d stderr=%r" % (bad_args, r.returncode, r.stderr[-200:]))

        # 5. Missing catalog default_model reports download hint
        cfg_miss = os.path.join(work, "miss.json")
        with open(cfg_miss, "w") as f:
            json.dump({
                "version": 1,
                "default_model": "unfetched",
                "models_dir": os.path.join(work, "no-models"),
                "models": {
                    "unfetched": {
                        "model": "qwen4",
                        "filename": "missing.sluice",
                        "repo": "x/y",
                        "revision": "abc",
                        "remote_path": "missing.sluice",
                        "size": 1,
                        "sha256": "0" * 64,
                        "kind": "model",
                    }
                },
            }, f)
        r = subprocess.run(launcher + [os.path.abspath(server_bin), "--config", cfg_miss], capture_output=True, text=True, timeout=60)
        check(r.returncode != 0 and "sluice-download unfetched" in r.stderr, "missing catalog model hint: rc=%d stderr=%r" % (r.returncode, r.stderr[-200:]))

        # 6. Overlong server.unix path (>= 108 bytes) is refused rather than silently truncated
        cfg_long_unix = os.path.join(work, "long_unix.json")
        with open(cfg_long_unix, "w") as f:
            json.dump({
                "version": 1,
                "default_model": "synth-q4",
                "server": {"unix": "/" + "a" * 110 + ".sock"},
                "models": {"synth-q4": {"path": model, "kind": "model"}},
            }, f)
        r = subprocess.run(launcher + [os.path.abspath(server_bin), "--config", cfg_long_unix], capture_output=True, text=True, timeout=60)
        check(r.returncode != 0 and "too long" in r.stderr, "overlong server.unix should fail: rc=%d stderr=%r" % (r.returncode, r.stderr[-200:]))

        # 7. server.web: false disables GET / and /web/*, and --no-web overrides default true
        cfg_noweb = os.path.join(work, "noweb.json")
        with open(cfg_noweb, "w") as f:
            json.dump({
                "version": 1,
                "default_model": "synth-q4",
                "server": {"unix": False, "host": "127.0.0.1", "web": False},
                "models": {"synth-q4": {"path": model, "kind": "model"}},
            }, f)
        p, line = start_server(["--config", cfg_noweb, "--port", "0", "--cpu"], env={})
        port = int(line.split()[1]) if line.startswith("listening ") else 0
        check(port > 0, "server.web=false failed to start: %r" % (line,))
        if port > 0:
            code, _ = tcp_json(port, "GET", "/")
            check(code == 404, "server.web=false GET /: expected 404, got %d" % code)
        stop_server(p)

        p, line = start_server(["--host", "127.0.0.1", "--port", "0", "--cpu", "--no-web"], env={"SLUICE_CONFIG_FILE": cfg1, "XDG_RUNTIME_DIR": rt})
        port = int(line.split()[1]) if line.startswith("listening ") else 0
        check(port > 0, "--no-web failed to start: %r" % (line,))
        if port > 0:
            code, _ = tcp_json(port, "GET", "/")
            check(code == 404, "--no-web GET /: expected 404, got %d" % code)
        stop_server(p)
    finally:
        shutil.rmtree(rt, ignore_errors=True)

    if fails:
        print("FAILED (%d)" % len(fails))
        sys.exit(1)
    print("ok")


if __name__ == "__main__":
    main()
