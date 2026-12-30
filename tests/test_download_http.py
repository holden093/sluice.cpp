#!/usr/bin/env python3
"""Live HTTP and self-signed HTTPS tests for sluice-download (requires libcurl build).

Tests:
  1. Full HTTP download + SHA-256 match + atomic rename
  2. Range resume (.part truncated -> 206 Partial Content -> SHA-256 match)
  3. 200 OK fallback when server ignores Range (retries from 0, no corruption)
  4. HTTPS download verified against a temp CA via CURL_CA_BUNDLE (no --insecure)
  5. 302 redirect HTTPS -> HTTP downgrade refused
  6. Tampered body rejected and .part deleted
  7. --verify-only pass (already verified), missing, and tampered cases
  8. Direct http:// url entry download without --source

Usage: test_download_http.py SLUICE_DOWNLOAD WORK_DIR
Exit 77 if openssl is unavailable or sluice-download lacks libcurl.
"""
import hashlib
import http.server
import json
import os
import shutil
import ssl
import subprocess
import sys
import threading

if len(sys.argv) != 3:
    sys.exit(__doc__)

BIN = os.path.abspath(sys.argv[1])
WORK = os.path.abspath(sys.argv[2])

if not shutil.which("openssl"):
    print("openssl not found: skipped")
    sys.exit(77)

os.makedirs(WORK, exist_ok=True)
shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(WORK, exist_ok=True)

DATA = (b"sluice-download-http-test-payload-" * 4096)[:131072]
SHA = hashlib.sha256(DATA).hexdigest()
BAD_DATA = bytearray(DATA)
BAD_DATA[len(BAD_DATA) // 2] ^= 0xFF
BAD_DATA = bytes(BAD_DATA)

# Generate temp CA + localhost server cert.
ca_key = os.path.join(WORK, "ca.key")
ca_crt = os.path.join(WORK, "ca.crt")
srv_key = os.path.join(WORK, "srv.key")
srv_csr = os.path.join(WORK, "srv.csr")
srv_crt = os.path.join(WORK, "srv.crt")
ext_cnf = os.path.join(WORK, "ext.cnf")
with open(ext_cnf, "w") as f:
    f.write("subjectAltName=IP:127.0.0.1,DNS:localhost\n")

subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                "-keyout", ca_key, "-out", ca_crt, "-days", "1",
                "-subj", "/CN=sluice-test-ca"], check=True, capture_output=True)
subprocess.run(["openssl", "req", "-newkey", "rsa:2048", "-nodes",
                "-keyout", srv_key, "-out", srv_csr,
                "-subj", "/CN=127.0.0.1"], check=True, capture_output=True)
subprocess.run(["openssl", "x509", "-req", "-in", srv_csr,
                "-CA", ca_crt, "-CAkey", ca_key, "-CAcreateserial",
                "-out", srv_crt, "-days", "1", "-extfile", ext_cnf],
               check=True, capture_output=True)

STATE = {"mode": "normal", "http_port": 0, "saw_range": False, "saw_full_retry": False}


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        mode = STATE["mode"]
        if mode == "downgrade":
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{STATE['http_port']}{self.path}")
            self.end_headers()
            return
        body = BAD_DATA if mode == "tamper" else DATA
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes=") and mode != "ignore_range":
            STATE["saw_range"] = True
            start = int(rng[6:].split("-")[0])
            chunk = body[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return
        if rng and mode == "ignore_range":
            STATE["saw_range"] = True
        elif not rng and mode == "ignore_range":
            STATE["saw_full_retry"] = True
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


http_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
http_port = http_srv.server_address[1]
STATE["http_port"] = http_port
threading.Thread(target=http_srv.serve_forever, daemon=True).start()

https_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
https_port = https_srv.server_address[1]
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(srv_crt, srv_key)
https_srv.socket = ctx.wrap_socket(https_srv.socket, server_side=True)
threading.Thread(target=https_srv.serve_forever, daemon=True).start()

CFG = os.path.join(WORK, "config.json")
with open(CFG, "w") as f:
    json.dump({
        "version": 1,
        "models": {
            "test-item": {
                "model": "test-model",
                "filename": "item.bin",
                "repo": "org/repo",
                "revision": "rev1",
                "remote_path": "item.bin",
                "size": len(DATA),
                "sha256": SHA,
                "profile": "qwen4exp",
                "runs_on": "gpu-cpu",
                "kind": "model",
            },
            "direct-item": {
                "model": "test-model",
                "filename": "direct.bin",
                "url": f"http://127.0.0.1:{http_port}/direct.bin",
                "size": len(DATA),
                "sha256": SHA,
                "profile": "qwen4exp",
                "runs_on": "gpu-cpu",
                "kind": "model",
            },
        },
    }, f)


def run_dl(out_dir, source, extra=(), env_extra=None, item="test-item"):
    env = dict(os.environ)
    env.pop("SLUICE_DOWNLOAD_SOURCES", None)
    if env_extra:
        env.update(env_extra)
    args = [BIN, "--config", CFG, "--dir", out_dir]
    if source is not None:
        args += ["--source", source]
    args += [*extra, item]
    return subprocess.run(args, capture_output=True, text=True, env=env, timeout=30)


def target_of(d, name="item.bin"):
    return os.path.join(d, "test-model", name)


def expect(cond, msg):
    if not cond:
        print("FAIL:", msg, file=sys.stderr)
        http_srv.shutdown()
        https_srv.shutdown()
        sys.exit(1)


try:
    # 1. Full HTTP download + SHA-256 + atomic rename
    STATE["mode"] = "normal"
    d1 = os.path.join(WORK, "d1")
    r = run_dl(d1, f"http://127.0.0.1:{http_port}")
    if "requires libcurl" in r.stderr:
        print("sluice-download built without libcurl: skipped")
        sys.exit(77)
    expect(r.returncode == 0, f"full HTTP failed: rc={r.returncode} err={r.stderr}")
    expect(os.path.isfile(target_of(d1)) and not os.path.exists(target_of(d1) + ".part"), "atomic rename failed")
    expect(open(target_of(d1), "rb").read() == DATA, "downloaded bytes mismatch")
    print("1. full HTTP download: PASS")

    # 2. Range resume (206 Partial Content)
    STATE["mode"] = "normal"
    STATE["saw_range"] = False
    d2 = os.path.join(WORK, "d2")
    os.makedirs(os.path.dirname(target_of(d2)), exist_ok=True)
    with open(target_of(d2) + ".part", "wb") as f:
        f.write(DATA[: len(DATA) // 2])
    r = run_dl(d2, f"http://127.0.0.1:{http_port}")
    expect(r.returncode == 0 and STATE["saw_range"], f"range resume failed: rc={r.returncode} saw_range={STATE['saw_range']} err={r.stderr}")
    expect(open(target_of(d2), "rb").read() == DATA, "resumed bytes mismatch")
    print("2. HTTP Range resume (206): PASS")

    # 3. 200 OK fallback when server ignores Range
    STATE["mode"] = "ignore_range"
    STATE["saw_range"] = False
    STATE["saw_full_retry"] = False
    d3 = os.path.join(WORK, "d3")
    os.makedirs(os.path.dirname(target_of(d3)), exist_ok=True)
    with open(target_of(d3) + ".part", "wb") as f:
        f.write(DATA[: len(DATA) // 3])
    r = run_dl(d3, f"http://127.0.0.1:{http_port}")
    expect(r.returncode == 0 and STATE["saw_range"] and STATE["saw_full_retry"],
           f"200 OK fallback failed: rc={r.returncode} saw_range={STATE['saw_range']} saw_full_retry={STATE['saw_full_retry']} err={r.stderr}")
    expect(open(target_of(d3), "rb").read() == DATA, "200 OK fallback bytes mismatch")
    print("3. HTTP 200 OK Range-ignored fallback: PASS")

    # 4. Full HTTPS download with CURL_CA_BUNDLE
    STATE["mode"] = "normal"
    d4 = os.path.join(WORK, "d4")
    r = run_dl(d4, f"https://127.0.0.1:{https_port}", env_extra={"CURL_CA_BUNDLE": ca_crt, "SSL_CERT_FILE": ca_crt})
    expect(r.returncode == 0 and open(target_of(d4), "rb").read() == DATA,
           f"HTTPS download failed: rc={r.returncode} err={r.stderr}")
    print("4. HTTPS download (CA verified): PASS")

    # 5. 302 redirect HTTPS -> HTTP downgrade MUST be refused
    STATE["mode"] = "downgrade"
    d5 = os.path.join(WORK, "d5")
    r = run_dl(d5, f"https://127.0.0.1:{https_port}", env_extra={"CURL_CA_BUNDLE": ca_crt, "SSL_CERT_FILE": ca_crt})
    expect(r.returncode != 0 and not os.path.exists(target_of(d5)),
           f"HTTPS->HTTP downgrade was NOT refused: rc={r.returncode} err={r.stderr}")
    print("5. HTTPS->HTTP 302 downgrade refused: PASS")

    # 6. Tampered body rejected and .part deleted
    STATE["mode"] = "tamper"
    d6 = os.path.join(WORK, "d6")
    r = run_dl(d6, f"http://127.0.0.1:{http_port}")
    expect(r.returncode != 0 and not os.path.exists(target_of(d6)) and not os.path.exists(target_of(d6) + ".part"),
           f"tampered body not rejected/cleaned: rc={r.returncode} err={r.stderr}")
    print("6. Tampered body rejected & .part deleted: PASS")

    # 7. --verify-only pass (already verified), missing, and tampered
    r_ok = run_dl(d1, f"http://127.0.0.1:{http_port}", extra=("--verify-only",))
    expect(r_ok.returncode == 0 and "already verified" in r_ok.stdout, f"--verify-only ok failed: {r_ok.returncode} {r_ok.stdout} {r_ok.stderr}")
    r_miss = run_dl(os.path.join(WORK, "missing"), f"http://127.0.0.1:{http_port}", extra=("--verify-only",))
    expect(r_miss.returncode != 0, "--verify-only missing should fail")
    d7 = os.path.join(WORK, "d7")
    os.makedirs(os.path.dirname(target_of(d7)), exist_ok=True)
    with open(target_of(d7), "wb") as f:
        f.write(BAD_DATA)
    r_bad = run_dl(d7, f"http://127.0.0.1:{http_port}", extra=("--verify-only",))
    expect(r_bad.returncode != 0 and "SHA-256 mismatch" in r_bad.stderr, f"--verify-only bad failed: {r_bad.returncode} {r_bad.stderr}")
    print("7. --verify-only (ok / missing / tampered): PASS")

    # 8. Direct http:// url entry download without --source
    STATE["mode"] = "normal"
    d8 = os.path.join(WORK, "d8")
    r = run_dl(d8, None, item="direct-item")
    expect(r.returncode == 0 and open(target_of(d8, "direct.bin"), "rb").read() == DATA,
           f"direct URL download failed: rc={r.returncode} err={r.stderr}")
    print("8. Direct http:// url download: PASS")
finally:
    http_srv.shutdown()
    https_srv.shutdown()
    shutil.rmtree(WORK, ignore_errors=True)

print("download_http: PASS")
