#!/usr/bin/env python3
"""Measure llama.cpp generation speed with MTP drafting off and on.

Usage: bench_mtp_reference.py <llama-server> <model.gguf> [n_predict]
Starts a local server per configuration and prints its timings as a table.
"""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

server, model = sys.argv[1], sys.argv[2]
n_predict = int(sys.argv[3]) if len(sys.argv) > 3 else 300
PORT = 18473

PROMPTS = {
    "code": "<|im_start|>user\nWrite a complete C implementation of a red-black tree with insert, delete and search, with comments.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "prose": "<|im_start|>user\nWrite a long, original short story about a lighthouse keeper who finds an unusual message.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
}
CONFIGS = [("off", None), ("n_max=1", "1"), ("n_max=2", "2"), ("n_max=3", "3")]


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def wait_ready(proc):
    for _ in range(240):
        if proc.poll() is not None:
            raise SystemExit(f"server exited with status {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(1)
    raise SystemExit("server did not become ready")


print(f"{'config':10}{'prompt':8}{'tok/s':>8}{'tokens':>8}{'drafted':>9}{'accepted':>10}{'rate':>7}")
for name, nmax in CONFIGS:
    cmd = [server, "-m", model, "--port", str(PORT), "--host", "127.0.0.1", "-c", "8192", "-np", "1", "-t", "8", "-tb", "8", "--no-webui"]
    if nmax:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", nmax]
    with open(f"build/llama-server-{name}.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=log)
    try:
        wait_ready(proc)
        for pname, prompt in PROMPTS.items():
            # A first request warms the page cache so disk speed does not skew the comparison.
            post("/completion", {"prompt": prompt, "n_predict": 32, "temperature": 0, "cache_prompt": False})
            r = post("/completion", {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "cache_prompt": False, "ignore_eos": False})
            t = r["timings"]
            drafted = t.get("draft_n", 0)
            accepted = t.get("draft_n_accepted", 0)
            rate = accepted / drafted if drafted else 0.0
            print(f"{name:10}{pname:8}{t['predicted_per_second']:8.2f}{t['predicted_n']:8d}{drafted:9d}{accepted:10d}{rate:7.2f}", flush=True)
    finally:
        proc.terminate()
        proc.wait()
