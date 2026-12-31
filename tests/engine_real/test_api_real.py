#!/usr/bin/env python3
"""M2p-a round 2: the server core with the real engine, many turns back to back through both APIs (OpenAI and Anthropic, whole and streamed): none is refused (a refused engine_start is a
500 "The engine did not take the request"). Each request extends the earlier conversation, so the server tokenizes, then starts a turn right after the last event of the one before.
Usage: test_api_real.py TEST_API_REAL_MAIN MAKE_SYNTH WORKDIR [REQUESTS]   (SLUICE_TEST_LAUNCHER prefixes the server: "sde64 -lnl --" on a machine without AVX-VNNI-INT8)"""
import http.client, json, os, shlex, subprocess, sys, time

main, make_synth, work = sys.argv[1:4]
n_req = int(sys.argv[4]) if len(sys.argv) > 4 else 30
os.makedirs(work, exist_ok=True)
launcher = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
models = subprocess.run([make_synth, work], capture_output=True, text=True, check=True).stdout.split()
failed = []

def run_model(path, name):
    log = open(os.path.join(work, name + ".log"), "w")
    p = subprocess.Popen(launcher + [main, "--model", path, "--port", "0", "--ascii-only", "1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, start_new_session=True)
    port = int(p.stdout.readline().split()[1])
    def post(path, body, headers=None, stream=False):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        c.request("POST", path, json.dumps(body), h)
        r = c.getresponse()
        data = r.read().decode("utf-8", "replace")
        c.close()
        return r.status, data
    hist = []  # [(role, text)]
    for i in range(n_req):
        if i % 8 == 0: hist = []  # a new conversation: the context of the synthetic model is small (a byte token for every letter)
        hist.append(("user", "message %d of the test" % i))
        msgs = [{"role": r, "content": t} for r, t in hist]
        api = i % 2
        stream = (i // 2) % 2 == 1
        if api == 0:
            st, data = post("/v1/chat/completions", {"messages": msgs, "max_tokens": 3, "stream": stream})
        else:
            st, data = post("/v1/messages", {"model": "any", "max_tokens": 3, "messages": msgs, "stream": stream}, {"anthropic-version": "2023-06-01"})
        if st != 200:
            failed.append("%s request %d (%s, stream=%s): HTTP %d %s" % (name, i, "openai" if api == 0 else "anthropic", stream, st, data[:200]))
            break
        text = ""
        if stream:
            for line in data.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    try: j = json.loads(line[6:])
                    except ValueError: continue
                    if api == 0:
                        for ch in j.get("choices", []): text += (ch.get("delta") or {}).get("content") or ""
                    elif j.get("type") == "content_block_delta": text += j["delta"].get("text", "")
        else:
            j = json.loads(data)
            text = j["choices"][0]["message"].get("content") or "" if api == 0 else "".join(b.get("text", "") for b in j["content"] if b.get("type") == "text")
        hist.append(("assistant", text if text else "ok"))
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", "/metrics")
    r = c.getresponse()
    mtxt = r.read().decode("utf-8", "replace")
    c.close()
    if r.status != 200:
        failed.append("%s GET /metrics: HTTP %d" % (name, r.status))
    else:
        for want in ("sluice_expert_cache_hits_total ", "sluice_expert_cache_misses_total ",
                     "sluice_expert_cache_nvme_read_bytes_total ", "sluice_expert_cache_size_bytes_peak ",
                     "sluice_context_used_tokens_peak ", "sluice_queue_length_peak "):
            if want not in mtxt:
                failed.append("%s GET /metrics missing %r" % (name, want))
        for absent in ("sluice_gpu_clock_mhz ", "sluice_gpu_throttled "):
            if absent in mtxt:
                failed.append("%s GET /metrics unexpectedly emitted %r on CPU-only" % (name, absent))
    # Verify /v1/sluice/experts enables telemetry, then records routed lookups on the next turn.
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", "/v1/sluice/experts")
    r = c.getresponse()
    ex0 = json.loads(r.read().decode("utf-8", "replace"))
    c.close()
    if r.status != 200 or not ex0.get("available"):
        failed.append("%s GET /v1/sluice/experts initial: HTTP %d %r" % (name, r.status, ex0))
    else:
        nl, ne = ex0["n_layers"], ex0["n_experts"]
        if nl <= 0 or ne <= 0 or len(ex0["tier"]) != nl * ne or not set(ex0["tier"]).issubset({"0", "1", "2", "3"}):
            failed.append("%s GET /v1/sluice/experts bad dims/tier: %dx%d" % (name, nl, ne))
        st2, data2 = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "expert telemetry turn"}], "max_tokens": 2})
        if st2 != 200:
            failed.append("%s post-telemetry turn failed: HTTP %d %s" % (name, st2, data2[:200]))
        else:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
            c.request("GET", "/v1/sluice/experts")
            r = c.getresponse()
            ex1 = json.loads(r.read().decode("utf-8", "replace"))
            c.close()
            if r.status != 200 or not ex1.get("available") or ex1.get("routed_total", 0) <= 0:
                failed.append("%s GET /v1/sluice/experts after turn: HTTP %d routed_total=%r" % (name, r.status, ex1.get("routed_total")))
    p.stdin.close()  # the server ends at the end of its standard input (a signal to the emulator's launcher is not always passed on)
    try: p.wait(timeout=120)
    except subprocess.TimeoutExpired:
        failed.append("%s: the server did not end when its standard input closed" % name)
        os.killpg(p.pid, 9)
    log.close()
    txt = open(os.path.join(work, name + ".log")).read()
    if "did not take" in txt: failed.append("%s: the engine refused a turn (log)" % name)
    print("%s: %d requests through both APIs, whole and streamed" % (name, n_req))

for path, name in ((models[0], "qwen4exp"), (models[1], "qwen4exp-single")):
    run_model(path, name)
if failed:
    print("FAIL:\n" + "\n".join(failed))
    sys.exit(1)
print("ok")
