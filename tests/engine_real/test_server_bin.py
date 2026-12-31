#!/usr/bin/env python3
"""M2p-c: the sluice-server binary on the real engine (CPU, or the GPU path with SLUICE_TEST_SERVER_GPU=1), over HTTP, against the command line.
Usage: test_server_bin.py SERVER SLUICE MAKE_SYNTH CHAT_TURNS WORKDIR [CASE ...]
Models: the synthetic qwen4exp files (MAKE_SYNTH) and, with SLUICE_TEST_TINY_QWEN4_GGUF, the tiny Qwen4. SLUICE_TEST_LAUNCHER prefixes every program ("sde64 -lnl --" on a machine
without AVX-VNNI-INT8). Cases: parity turns tools draft text cancel usage speeds options governor idle (all by default).
With SLUICE_TEST_SERVER_GPU=1 the programs run the GPU path (SERVER and SLUICE may be the OpenCL CPU device builds of cmake/gpu_reach.cmake) on the tiny Qwen4, and the default cases are
gpu_device gpu_parity gpu_draft gpu_turns gpu_cancel. SLUICE_TEST_SERVER_UBATCH sets -b (the CPU device runs one-row batches only). Exit 77: no GPU, or no tiny set."""
# Coverage of the reuse-against-fresh equality checks: the synthetic models and the tiny Qwen4 fixture (tiny-bf16.gguf on CPU; GPU mode awaits a tiny .sluice XE2_* fixture; legacy tiny-q4k.gguf was retired); they do not hold for every file (docs/dev/sycl-kernels.md, "Batch size and bits").
import atexit, http.client, json, os, re, shlex, shutil, signal, socket, subprocess, sys, tempfile, time

server_bin, cli_bin, make_synth, chat_turns, work = sys.argv[1:6]
GPU = os.environ.get("SLUICE_TEST_SERVER_GPU") == "1"
DEVICE = (["-b", os.environ["SLUICE_TEST_SERVER_UBATCH"], "--draft-max", "0"] if os.environ.get("SLUICE_TEST_SERVER_UBATCH") else []) if GPU else ["--cpu"]
cases = sys.argv[6:] or (["gpu_device", "gpu_parity", "gpu_draft", "gpu_turns", "gpu_cancel"] if GPU else ["parity", "turns", "tools", "draft", "text", "cancel", "usage", "speeds", "options", "governor", "idle"])
os.makedirs(work, exist_ok=True)
launcher = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
made = subprocess.run(launcher + [make_synth, work], capture_output=True, text=True, check=True).stdout.split()
MODELS = {"qwen4exp": made[0], "qwen4exp-single": made[1]}
TINY = os.environ.get("SLUICE_TEST_TINY_QWEN4_GGUF")
CTX = 1024
CTX_DEFAULT = CTX
failed = []


def check(ok, what):
    if not ok:
        failed.append(what)
        print("FAIL:", what[:600])
    return ok


def threads_of(pid):
    """The state of every thread of a process that did not end."""
    out = []
    for t in sorted(os.listdir("/proc/%d/task" % pid)):
        base = "/proc/%d/task/%s/" % (pid, t)
        try:
            with open(base + "status") as f:
                st = f.read().split("\n")
            with open(base + "wchan") as f:
                wait = f.read()
        except OSError:
            continue
        out.append("thread %s wchan=%s %s" % (t, wait, " ".join(l for l in st if l.startswith(("Name", "State", "SigPnd", "ShdPnd", "SigBlk", "SigCgt")))))
    return "\n".join(out)


REQUEST_LINE = re.compile(r"request (done|cancelled): prompt (\d+) tokens in (\d+\.\d\d) s(?:, (\d+\.\d\d) tok/s)? \((\d+) reused\); "
                          r"generated (\d+) tokens in (\d+\.\d\d) s(?:, (\d+\.\d\d) tok/s)?\Z")


class Server:
    n = 0
    all = []  # every server that was started: none may outlive the test (a case that skips or raises does not reach its stop)

    def __init__(self, model, args=(), env=None, listen=("--port", "0"), base=None, ctx=CTX_DEFAULT):
        Server.n += 1
        self.log_path = os.path.join(work, "server-%d.log" % Server.n)
        self.reply_path = os.path.join(work, "reply-%d.txt" % Server.n)
        if os.path.exists(self.reply_path):
            os.remove(self.reply_path)
        e = dict(os.environ, SLUICE_TEST_SERVER_REPLY=self.reply_path, **(env or {}))
        cmd = [server_bin, "--model", model] + (base if base is not None else ["--no-config"] + DEVICE + ["-c", str(ctx), "-t", "2"]) + list(listen) + list(args)
        self.log = open(self.log_path, "w")
        self.p = subprocess.Popen(launcher + cmd, stdout=subprocess.PIPE, stderr=self.log, text=True, env=e, start_new_session=True)
        Server.all.append(self)
        line = self.p.stdout.readline()
        if not line.startswith("listening "):
            raise RuntimeError("the server did not start: %r, log: %s" % (line, self.text()[-800:]))
        self.first = line
        self.port = int(line.split()[1])

    def text(self):
        with open(self.log_path, errors="replace") as f:
            return f.read()

    def requests(self):
        """The log's lines about the speeds of the requests, parsed: {end, computed, prompt_s, prompt_speed, reused, generated, gen_s, gen_speed} (a speed that is left out: None)."""
        text, out = self.text(), []
        for line in text.split("\n")[:-1]:  # whole lines only
            if line.startswith("request "):
                m = REQUEST_LINE.match(line)
                if check(m, "a line of the log that is not in the form of a request's speeds: %r" % line):
                    f = m.groups()
                    out.append({"end": f[0], "computed": int(f[1]), "prompt_s": float(f[2]), "prompt_speed": f[3] and float(f[3]), "reused": int(f[4]),
                                "generated": int(f[5]), "gen_s": float(f[6]), "gen_speed": f[7] and float(f[7])})
        check(len(re.findall("request (?:done|cancelled):", text)) == len(out), "a request's speeds do not stand on a line of their own: %s" % text[-400:])
        return out

    def script(self, reply):
        """The answer of the following turns (bytes or str); None: the model's own."""
        if reply is None:
            if os.path.exists(self.reply_path):
                os.remove(self.reply_path)
            return
        with open(self.reply_path, "wb") as f:
            f.write(reply.encode() if isinstance(reply, str) else reply)

    def raw(self, method, path, body=None, headers=None, conn=None):
        c = conn or http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        c.request(method, path, None if body is None else json.dumps(body), h)
        r = c.getresponse()
        data = r.read().decode("utf-8")
        c.close()
        return r.status, data

    def status(self):
        return json.loads(self.raw("GET", "/v1/sluice/status")[1])

    def stop(self):
        if self.p.poll() is None:
            # Natively one SIGTERM must end the server. Under an emulator (SLUICE_TEST_LAUNCHER) a signal is sometimes never given to the program (SDE: the handler does not run, no signal is
            # pending): it is then sent again, and said.
            for attempt in range(3 if launcher else 1):
                os.killpg(self.p.pid, signal.SIGTERM)
                try:
                    self.p.wait(timeout=20 if launcher else 120)
                    break
                except subprocess.TimeoutExpired:
                    print("note: %s: the server did not end on SIGTERM (send %d)" % (self.log_path, attempt + 1))
            if self.p.poll() is None:
                print(threads_of(self.p.pid))  # what it was doing
                os.killpg(self.p.pid, signal.SIGKILL)
                check(False, "the server did not end on SIGTERM (%s)" % self.log_path)
        self.log.close()


@atexit.register
def end_servers():
    for s in Server.all:
        if s.p.poll() is None:
            os.killpg(s.p.pid, signal.SIGKILL)
            s.p.wait()


ANTHROPIC = {"anthropic-version": "2023-06-01"}


def ask(s, api, messages, stream, think=False, max_tokens=12, **extra):
    """One chat request. -> {status, reasoning, content, calls: [(name, args)], finish, prompt, completion, cached, deltas}"""
    out = {"status": 0, "reasoning": "", "content": "", "calls": [], "finish": None, "prompt": None, "completion": None, "cached": None, "deltas": [], "error": None}
    if api == "openai":
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": stream, "chat_template_kwargs": {"enable_thinking": think}}
        if stream:
            body["stream_options"] = {"include_usage": True}
        if max_tokens is None:  # the request names no limit (as sluice-agent's)
            del body["max_tokens"]
        body.update(extra)
        out["status"], data = s.raw("POST", "/v1/chat/completions", body)
    else:
        body = {"model": "any", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": stream,
                "thinking": {"type": "enabled", "budget_tokens": 8000} if think else {"type": "disabled"}}
        body.update(extra)
        out["status"], data = s.raw("POST", "/v1/messages", body, ANTHROPIC)
    if out["status"] != 200:
        out["error"] = data
        return out

    def usage_openai(u):
        out["prompt"], out["completion"] = u["prompt_tokens"], u["completion_tokens"]
        out["cached"] = u.get("prompt_tokens_details", {}).get("cached_tokens", 0)

    def usage_anthropic(u):
        if "input_tokens" in u:
            out["cached"] = u.get("cache_read_input_tokens", 0)
            out["prompt"] = u["input_tokens"] + out["cached"] + u.get("cache_creation_input_tokens", 0)
        if "output_tokens" in u:
            out["completion"] = u["output_tokens"]

    events = []
    if stream:
        for line in data.split("\n"):
            if line.startswith("data: ") and line != "data: [DONE]":
                events.append(json.loads(line[6:]))
    if api == "openai" and not stream:
        j = json.loads(data)
        m, out["finish"] = j["choices"][0]["message"], j["choices"][0]["finish_reason"]
        out["content"] = m.get("content") or ""
        out["reasoning"] = m.get("reasoning_content") or ""
        out["calls"] = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []]
        usage_openai(j["usage"])
    elif api == "openai":
        calls = {}
        for j in events:
            if j.get("usage"):
                usage_openai(j["usage"])
            for ch in j.get("choices", []):
                d = ch.get("delta") or {}
                if ch.get("finish_reason"):
                    out["finish"] = ch["finish_reason"]
                if d.get("content"):
                    out["content"] += d["content"]
                    out["deltas"].append(d["content"])
                out["reasoning"] += d.get("reasoning_content") or ""
                for c in d.get("tool_calls") or []:
                    e = calls.setdefault(c["index"], ["", ""])
                    f = c.get("function") or {}
                    e[0] += f.get("name") or ""
                    e[1] += f.get("arguments") or ""
        out["calls"] = [(calls[i][0], json.loads(calls[i][1])) for i in sorted(calls)]
    elif not stream:
        j = json.loads(data)
        for b in j["content"]:
            if b["type"] == "text":
                out["content"] += b["text"]
            elif b["type"] == "thinking":
                out["reasoning"] += b["thinking"]
            elif b["type"] == "tool_use":
                out["calls"].append((b["name"], b["input"]))
        out["finish"] = j["stop_reason"]
        usage_anthropic(j["usage"])
    else:
        blocks = {}
        for j in events:
            t = j.get("type")
            if t == "message_start":
                usage_anthropic(j["message"]["usage"])
            elif t == "content_block_start":
                blocks[j["index"]] = [j["content_block"]["type"], j["content_block"].get("name"), ""]
            elif t == "content_block_delta":
                d = j["delta"]
                if d["type"] == "text_delta":
                    out["content"] += d["text"]
                    out["deltas"].append(d["text"])
                elif d["type"] == "thinking_delta":
                    out["reasoning"] += d["thinking"]
                elif d["type"] == "input_json_delta":
                    blocks[j["index"]][2] += d["partial_json"]
            elif t == "message_delta":
                out["finish"] = j["delta"].get("stop_reason")
                usage_anthropic(j.get("usage") or {})
        out["calls"] = [(b[1], json.loads(b[2] or "{}")) for _, b in sorted(blocks.items()) if b[0] == "tool_use"]
    return out


def clean(raw):
    return raw.decode("utf-8", "replace").replace("\0", "�")


NODRAFT = ["--draft-max", "0"]  # qwen4exp drafts at depth 1 by default (Q4.9f): the parity cases compare undrafted runs on both sides; the drafted ones (gpu_draft) say their depth


cli_drafted = [None]  # the drafts the last cli() run counted in its --stats (0: it did not draft)


def drafted_of(err):
    m = re.search(r"^draft +(\d+) drafted", err, re.M)
    return int(m.group(1)) if m else 0


def cli(model, prompt, think, n=12, extra=()):
    extra = list(extra) if "--draft-max" in extra else NODRAFT + list(extra)
    p = subprocess.run(launcher + [cli_bin, "-m", model] + DEVICE + ["--no-config", "-c", str(CTX), "-t", "2", "--chat", "-p", prompt, "-n", str(n), "--temp", "0", "--think", "on" if think else "off", "--stats"] + list(extra),
                       capture_output=True, timeout=900)
    cli_drafted[0] = drafted_of(p.stderr.decode(errors="replace"))
    if p.returncode:
        raise RuntimeError("sluice failed: %s" % p.stderr.decode(errors="replace")[-800:])
    out = p.stdout
    return clean(out[:-1] if out.endswith(b"\n") else out)


# ---- one turn: the server says what the command line says
def case_parity():
    models = dict(MODELS)
    if TINY:
        models["tiny"] = TINY
    for name, model in models.items():
        s = Server(model, NODRAFT)
        texts = set()
        for prompt, think in (("hello there", False), ("what is this?", True), ("describe the sky", False)):
            want = cli(model, prompt, think)
            texts.add(want)
            msgs = [{"role": "user", "content": prompt}]
            for api in ("openai", "anthropic"):
                for stream in (False, True):
                    r = ask(s, api, msgs, stream, think)
                    got = [r["reasoning"] + r["content"], r["reasoning"] + "</think>" + r["content"]]
                    check(r["status"] == 200 and want in got, "%s %s think=%s stream=%s '%s': the server says %r, sluice %r %s" % (name, api, think, stream, prompt, got[0], want, r["error"]))
        check(any(texts), "%s: the command line never wrote anything: the comparison shows nothing" % name)
        s.stop()
    # a preset of the profile, chosen at start as with sluice -P
    model = MODELS["qwen4exp"]
    s = Server(model, NODRAFT + ["-P", "non-thinking"])
    want = cli(model, "hello there", False, extra=["-P", "non-thinking"])
    r = ask(s, "openai", [{"role": "user", "content": "hello there"}], False)
    check(want in (r["reasoning"] + r["content"], r["reasoning"] + "</think>" + r["content"]), "preset non-thinking: the server says %r, sluice %r" % (r["content"], want))
    s.stop()


# ---- three turns: with reuse, without, and chat.c's own turns
def case_turns():
    candidates = ["hello there", "what is this?", "say something", "tell me more", "describe the sky", "count to ten", "and so on", "why not", "how many", "list them all", "good day", "an example please",
                  "once upon a time", "which one", "no way", "do it again", "1 2 3 4 5", "yes or no", "write a poem", "the end"] + ["message %d" % i for i in range(300)]
    later = ["and then?", "go on"]
    for name, model in MODELS.items():
        reference = None
        NT = 1 if name == "qwen4exp-single" else 2
        for first in candidates:
            p = subprocess.run(launcher + [chat_turns, model, str(NT), first] + later, capture_output=True, text=True, timeout=900)
            if p.returncode:
                raise RuntimeError("chat_turns failed: %s" % p.stderr[-800:])
            rows = [l.split() for l in p.stdout.split("\n") if l]
            raws = [b"" if r[0] == "-" else bytes.fromhex(r[0]) for r in rows]
            try:
                texts = [b.decode("utf-8") for b in raws]
            except UnicodeDecodeError:
                continue
            if len(rows) == 3 and all(r[1] == "1" for r in rows) and all(texts) and not any("\0" in t for t in texts):
                reference = (first, texts)
                break
        if not check(reference, "%s: no message gave three replies of chat.c that a client can send back" % name):
            continue
        first, want = reference
        on = Server(model)
        off = Server(model, env={"SLUICE_TEST_SERVER_NO_REUSE": "1"})
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                hist = []
                for turn, user in enumerate([first] + later):
                    hist.append({"role": "user", "content": user})
                    a = ask(on, api, hist, stream, False, NT)
                    b = ask(off, api, hist, stream, False, NT)
                    tag = "%s %s stream=%s turn %d" % (name, api, stream, turn + 1)
                    check(a["status"] == 200 and b["status"] == 200, "%s: HTTP %s %s" % (tag, a["error"], b["error"]))
                    check(a["content"] == b["content"] and a["reasoning"] == b["reasoning"], "%s: with reuse %r, without %r" % (tag, a["content"], b["content"]))
                    check(a["content"] == want[turn], "%s: the server says %r, chat.c %r" % (tag, a["content"], want[turn]))
                    check(b["cached"] == 0, "%s: the server without reuse reports %s cached tokens" % (tag, b["cached"]))
                    if turn:
                        check(a["cached"] > 0, "%s: nothing was reused" % tag)
                    hist.append({"role": "assistant", "content": a["content"]})
        # the same with thinking: the client sends the reasoning back
        hist = []
        for turn, user in enumerate([first] + later):
            hist.append({"role": "user", "content": user})
            a = ask(on, "openai", hist, False, True, 4)
            b = ask(off, "openai", hist, False, True, 4)
            check(a["content"] == b["content"] and a["reasoning"] == b["reasoning"], "%s thinking turn %d: with reuse %r, without %r" % (name, turn + 1, a["reasoning"], b["reasoning"]))
            hist.append({"role": "assistant", "content": a["content"], "reasoning_content": a["reasoning"]})
        on.stop()
        off.stop()


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"}, "extra": {"type": "object"}}}}},
         {"type": "function", "function": {"name": "note", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}}]
ATOOLS = [{"name": t["function"]["name"], "input_schema": t["function"]["parameters"]} for t in TOOLS]


def call(name, **args):
    return "<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (name, "".join("<parameter=%s>\n%s\n</parameter>\n" % (k, v) for k, v in args.items()))


def with_tools(s, api, msgs, stream, think=False, **extra):
    return ask(s, api, msgs, stream, think, 400, tools=TOOLS if api == "openai" else ATOOLS, **extra)


# ---- tool calls through the profile's parser (a scripted reply stands for a model that writes calls)
def case_tools():
    for name, model in MODELS.items():
        s = Server(model, ctx=4096)
        user = [{"role": "user", "content": "the weather?"}]
        two = "Sure.\n\n" + call("get_weather", city="Paris", days="3", metric="true", extra='{"a":[1]}') + "\n" + call("note", text="42")
        want = [("get_weather", {"city": "Paris", "days": 3, "metric": True, "extra": {"a": [1]}}), ("note", {"text": "42"})]
        finish = {"openai": "tool_calls", "anthropic": "tool_use"}
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                tag = "%s %s stream=%s" % (name, api, stream)
                s.script(two)
                r = with_tools(s, api, user, stream)
                check(r["status"] == 200 and r["content"] == "Sure." and r["calls"] == want and r["finish"] == finish[api], "%s two calls: %r %r %r %s" % (tag, r["content"], r["calls"], r["finish"], r["error"]))
                check(not any("<" in d for d in r["deltas"]), "%s: the text of a call went out: %r" % (tag, r["deltas"]))
        # the next turn: the history with the calls and their results renders to the very tokens of the slot
        s.script(two)
        first = with_tools(s, "openai", user, False)
        history = user + [{"role": "assistant", "content": first["content"], "tool_calls": [{"id": "call_%d" % i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(first["calls"])]},
                          {"role": "tool", "tool_call_id": "call_0", "content": "sunny"}, {"role": "tool", "tool_call_id": "call_1", "content": "ok"}]
        s.script("It is sunny.")
        r = with_tools(s, "openai", history, False)
        check(r["content"] == "It is sunny." and not r["calls"] and r["finish"] == "stop", "%s after the results: %r %r" % (name, r["content"], r["finish"]))
        check(r["cached"] >= first["prompt"] + first["completion"], "%s after the results: %s tokens reused of a slot of %s + %s (the answer with its calls renders otherwise)" % (name, r["cached"], first["prompt"], first["completion"]))
        # thinking before the call
        s.script("let me see</think>" + call("note", text="x"))
        r = with_tools(s, "openai", user, True, True)
        check(r["reasoning"] == "let me see" and r["content"] == "" and r["calls"] == [("note", {"text": "x"})], "%s thinking then a call: %r %r %r" % (name, r["reasoning"], r["content"], r["calls"]))
        # a call inside the thinking is not one
        s.script(call("note", text="x") + "</think>done")
        r = with_tools(s, "openai", user, False, True)
        check(not r["calls"] and r["content"] == "done" and call("note", text="x") in r["reasoning"], "%s a call in the thinking: %r %r" % (name, r["calls"], r["content"]))
        # text that is not a call: unfinished, without a function, in a code fence
        for bad in ("Look: <tool_call>\n<function=note>\n<parameter=text>\nhalf", "<tool_call>\nnothing\n</tool_call> after", "```\n" + call("note", text="x") + "\n```", "a <tool_ca"):
            for stream in (False, True):
                s.script(bad)
                r = with_tools(s, "openai", user, stream)
                check(r["content"] == bad and not r["calls"] and r["finish"] == "stop", "%s not a call %r stream=%s: %r %r %r" % (name, bad[:30], stream, r["content"], r["calls"], r["finish"]))
        # text after a call stays
        s.script(call("note", text="x") + "\n\nbye")
        r = with_tools(s, "openai", user, False)
        check(r["calls"] == [("note", {"text": "x"})] and r["content"].strip() == "bye", "%s text after a call: %r %r" % (name, r["content"], r["calls"]))
        # one call only
        for api, extra in (("anthropic", {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}),):
            s.script(two)
            r = with_tools(s, api, user, False, **extra)
            check(r["calls"] == want[:1] and r["content"] == "Sure." and r["finish"] == finish[api], "%s %s one call: %r %r %r" % (name, api, r["content"], r["calls"], r["finish"]))
        # a forced call: the opener is the engine's, the model (the script) continues it
        rest = "<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>"
        for api, named, required in (("openai", {"type": "function", "function": {"name": "get_weather"}}, "required"), ("anthropic", {"type": "tool", "name": "get_weather"}, {"type": "any"})):
            for think in (False, True):
                s.script(rest)
                r = with_tools(s, api, user, True, think, tool_choice=named)
                check(r["calls"] == [("get_weather", {"city": "Rome"})] and r["content"] == "" and r["reasoning"] == "", "%s %s a named call think=%s: %r %r %r" % (name, api, think, r["calls"], r["content"], r["reasoning"]))
                s.script("get_weather>\n" + rest)
                r = with_tools(s, api, user, False, think, tool_choice=required)
                check(r["calls"] == [("get_weather", {"city": "Rome"})] and r["finish"] == finish[api], "%s %s a required call think=%s: %r %r %r" % (name, api, think, r["calls"], r["finish"], r["error"]))
        # tool_choice none: the text stays text
        s.script(two)
        r = with_tools(s, "openai", user, False, tool_choice="none")
        check(r["content"] == two and not r["calls"], "%s tool_choice none: %r" % (name, r["content"]))
        s.stop()


# ---- the text that goes out: stop strings and UTF-8
def case_text():
    for name, model in MODELS.items():
        s = Server(model)
        user = [{"role": "user", "content": "x"}]
        for stream in (False, True):
            s.script("abcENDxyz")
            r = ask(s, "openai", user, stream, max_tokens=100, stop=["END"])
            check(r["content"] == "abc" and r["finish"] == "stop", "%s stop string stream=%s: %r %r" % (name, stream, r["content"], r["deltas"]))
            s.script("abENnot the end EN")
            r = ask(s, "openai", user, stream, max_tokens=100, stop=["END"])
            check(r["content"] == "abENnot the end EN" and r["finish"] == "stop", "%s the start of a stop string stream=%s: %r" % (name, stream, r["content"]))
            s.script("12 héllo")
            r = ask(s, "openai", user, stream, max_tokens=100, stop=["llo", "zz"])
            check(r["content"] == "12 hé", "%s stop after a two-byte character stream=%s: %r" % (name, stream, r["content"]))
            raw = "é € 😀".encode() + b" a\xff b\xe2\x82 c\xed\xa0\x80 d\xf4\x90 e\xc0\xaf \xf0\x9f\x98"
            s.script(raw)
            r = ask(s, "openai", user, stream, max_tokens=100)
            check(r["content"] == raw.decode("utf-8", "replace"), "%s bytes that are not UTF-8 stream=%s: %r, not %r" % (name, stream, r["content"], raw.decode("utf-8", "replace")))
            # a NUL byte is U+FFFD too, among text that is UTF-8 and among bytes that are not
            for raw in (b"a\x00b \x00", b"\x00\xff\x00z"):
                s.script(raw)
                r = ask(s, "openai", user, stream, max_tokens=100)
                check(r["content"] == clean(raw), "%s a NUL byte stream=%s: %r, not %r" % (name, stream, r["content"], clean(raw)))
            raw = b"a\x00b</think>c\x00d"
            s.script(raw)
            r = ask(s, "openai", user, stream, True, max_tokens=100)
            check(r["reasoning"] == "a\ufffdb" and r["content"] == "c\ufffdd", "%s a NUL byte in the thinking and the answer stream=%s: %r %r" % (name, stream, r["reasoning"], r["content"]))
            raw = b"think \xe2\x82</think>\x80done"
            s.script(raw)
            r = ask(s, "openai", user, stream, True, max_tokens=100)
            check(r["reasoning"] == "think �" and r["content"] == "�done", "%s a cut character at the end of the thinking stream=%s: %r %r" % (name, stream, r["reasoning"], r["content"]))
        s.stop()


# ---- the same with the draft head on (--draft-max): the verify loop has its own places for the end of an answer
def case_draft():
    for name, model in (("qwen4exp", made[0]), ("qwen4exp single mtp", made[2])):
        s = Server(model, ["--draft-max", "3"], ctx=4096)
        user = [{"role": "user", "content": "hello there"}]
        want = cli(model, "hello there", False, extra=["--draft-max", "3"])
        r = ask(s, "openai", user, False)
        check(want in (r["reasoning"] + r["content"], r["reasoning"] + "</think>" + r["content"]), "%s drafting: the server says %r, sluice %r" % (name, r["content"], want))
        two = "Sure.\n\n" + call("note", text="one") + "\n" + call("note", text="two")
        for extra, calls in (({}, 2), ({"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}, 1)):
            s.script(two)
            r = with_tools(s, "anthropic", user, True, **extra)
            check(r["calls"] == [("note", {"text": "one"}), ("note", {"text": "two"})][:calls] and r["content"] == "Sure." and r["finish"] == "tool_use", "%s drafting, %d call(s): %r %r %r" % (name, calls, r["content"], r["calls"], r["finish"]))
        # the closing token of the one call is in the slot, wherever it falls in a verify batch (the guesses follow the script): the next turn reuses the whole answer
        for pad in ("", "0", "01"):
            content = "Sure." + pad
            s.script(content + "\n\n" + call("note", text="one") + "99999")
            first = with_tools(s, "anthropic", user, False, tool_choice={"type": "auto", "disable_parallel_tool_use": True})
            hist = user + [{"role": "assistant", "content": [{"type": "text", "text": content}, {"type": "tool_use", "id": "t1", "name": "note", "input": {"text": "one"}}]},
                           {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}]
            s.script("done")
            r = with_tools(s, "anthropic", hist, False)
            check(first["calls"] == [("note", {"text": "one"})] and r["content"] == "done" and r["cached"] >= first["prompt"] + first["completion"],
                  "%s drafting, after the one call (pad %r): %r, %s tokens reused of %s + %s" % (name, pad, r["content"], r["cached"], first["prompt"], first["completion"]))
        # a long answer, the end and a stop string inside verify batches
        for pad in ("", "0", "01"):
            s.script(pad + "1234567890" * 3)
            r = ask(s, "openai", user, True, max_tokens=100)
            check(r["content"] == pad + "1234567890" * 3 and r["finish"] == "stop" and r["completion"] == len(pad) + 30, "%s drafting, a long answer: %r %r %s" % (name, r["content"], r["finish"], r["completion"]))
            r = ask(s, "openai", user, False, max_tokens=7)
            check(r["content"] == (pad + "1234567890" * 3)[:7] and r["finish"] == "length" and r["completion"] == 7, "%s drafting, cut at 7 tokens: %r %r %s" % (name, r["content"], r["finish"], r["completion"]))
        s.script("abcENDxyz")
        r = ask(s, "openai", user, True, max_tokens=100, stop=["END"])
        check(r["content"] == "abc" and r["finish"] == "stop", "%s drafting, stop string: %r %r" % (name, r["content"], r["finish"]))
        d = s.status()["drafting"]
        check(d["drafted"] > 0 and 0 < d["accepted"] <= d["drafted"], "%s: the status counts the draft head's guesses: %r" % (name, d))
        no_limit(s, name, user)
        s.stop()
    # a top_k beyond the int range keeps every token; it must not wrap (2^32 + 1 cast to int is 1: greedy)
    s = Server(made[0], ["--draft-max", "0"], ctx=4096)
    a, b = (ask(s, "openai", [{"role": "user", "content": "hello there"}], False, temperature=1, seed=7, top_k=k) for k in (0, 2 ** 32 + 1))
    check(a["status"] == 200 and same(a, b), "top_k 2^32+1: %r, top_k 0: %r" % (text_of(b), text_of(a)))
    s.stop()


# a request without max_tokens answers up to the context's end, and the head drafts as with a limit
def no_limit(s, name, user, reply="1234567890" * 3):
    before = s.status()["drafting"]["drafted"]
    s.script(reply)
    r = ask(s, "openai", user, False, max_tokens=None)
    d = s.status()["drafting"]
    check(r["content"] == reply and r["finish"] == "stop", "%s without max_tokens: %r %r %s" % (name, r["content"], r["finish"], r["error"]))
    check(d["drafted"] > before, "%s: a request without max_tokens was not drafted: %r (drafted before it: %s)" % (name, d, before))
    s.script(None)


# ---- the memory governor: its settings and status, pressure, and the idle release
def events(st):
    return [e["kind"] for e in st["expert_cache"].get("events", [])]


def case_governor():
    model = MODELS["qwen4exp"]
    cfg = os.path.join(work, "gov.json")
    with open(cfg, "w") as f:
        json.dump({"version": 1, "server": {"mem_target_gib": 1}}, f)
    base = ["--config", cfg, "--cpu", "-t", "2", "-c", "2048"]

    def state(args, base_=None):
        s = Server(model, args, base=base_)
        st = s.status()
        s.stop()
        return st

    check("governor" not in state([]), "the CPU build runs a governor by default, sluice does not")
    st = state([], base)
    check(st.get("governor", {}).get("target_bytes") == 1 << 30, "mem_target_gib from the config: %r" % st.get("governor"))
    check("governor" not in state(["--mem-target-gib", "0"], base), "--mem-target-gib 0 over the config did not turn the governor off")
    st = state(["--mem-target-gib", "2"], base)
    check(st.get("governor", {}).get("target_bytes") == 2 << 30, "the flag over the config: %r" % st.get("governor"))
    st = state(["--cache-mib", "64", "--restore-points-mib", "3"])
    check("governor" not in st and st["restore_points"]["budget_bytes"] == 3 << 20, "--cache-mib keeps the fixed cache: %r %r" % (st.get("governor"), st["restore_points"]))
    # pressure: MemAvailable under the governor's 1.5 GiB from the start: the cache shrinks to its smallest, then points are taken back
    script = os.path.join(work, "pressure.txt")
    with open(script, "w") as f:
        f.write("0 1024 0\n")
    for name, m in list(MODELS.items()) + ([("tiny", TINY)] if TINY else []):
        calm = Server(m, ctx=2048)
        want = ask(calm, "openai", [{"role": "user", "content": "hello there"}], False)
        calm.stop()
        s = Server(m, ["--mem-target-gib", "1"], ctx=2048, env={"SLUICE_TEST_GOV_SCRIPT": script})
        hist = [{"role": "user", "content": "hello there"}]
        s.script("ok")
        ask(s, "openai", hist, False)
        first = s.status()
        hist += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "go on"}]
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            r = ask(s, "openai", hist, False)
            st = s.status()
            if st["governor"]["restore_points_dropped"] > 0:
                break
            time.sleep(2.2)  # the governor steps at most every 2 s
        g = st["governor"]
        check(r["status"] == 200 and g["shrinks"] >= 2 and st["expert_cache"]["target_bytes"] == g["min_cache_bytes"] < first["expert_cache"]["target_bytes"],
              "%s under pressure: %r, cache %r (at the start %r)" % (name, g, st["expert_cache"]["target_bytes"], first["expert_cache"]["target_bytes"]))
        check(g["restore_points_dropped"] > 0 and "shrink" in events(st) and "drop-points" in events(st), "%s under pressure: %r, events %r" % (name, g, events(st)))
        check("memory governor: dropped" in s.text(), "%s: no log line about a dropped point" % name)
        s.script(None)
        r = ask(s, "openai", [{"role": "user", "content": "hello there"}], False)
        check(r["content"] == want["content"], "%s under pressure the answer is %r, calm %r" % (name, r["content"], want["content"]))
        s.stop()


def case_idle():
    for name, model in MODELS.items():
        for gov in ([], ["--mem-target-gib", "1"]):
            # SYCL build on a machine with a GPU: the cache is made of 64 MiB pieces, and a synthetic model's whole cache is one; 64 KiB pieces show the release (the switch does nothing elsewhere)
            s = Server(model, ["--idle-release", "1"] + gov, ctx=2048, env={"SLUICE_TEST_PIECE_KIB": "64"})
            user = [{"role": "user", "content": "what is this?"}]
            want = ask(s, "openai", user, False)
            warm = s.status()
            time.sleep(4)
            cold = s.status()
            tag = "%s idle%s" % (name, " with the governor" if gov else "")
            check(cold["expert_cache"]["phase"] == "released" and "release" in events(cold) and cold["expert_cache"]["size_bytes"] < warm["expert_cache"]["size_bytes"],
                  "%s: after 4 s without a request: %r (warm %r)" % (tag, cold["expert_cache"], warm["expert_cache"]["size_bytes"]))
            r = ask(s, "openai", user, False)  # a request that finds the cache given back waits for it, and answers as before
            back = s.status()
            check(r["status"] == 200 and r["content"] == want["content"], "%s: after the release the answer is %r, before %r" % (tag, r["content"], want["content"]))
            check(back["expert_cache"]["phase"] == "steady" and events(back)[-1] == "grow", "%s: the cache did not come back: %r" % (tag, back["expert_cache"]))
            time.sleep(4)
            check(s.status()["expert_cache"]["phase"] == "released", "%s: the second idle time did not release" % tag)
            s.stop()
    model = MODELS["qwen4exp"]
    cfg = os.path.join(work, "idle.json")
    with open(cfg, "w") as f:
        json.dump({"version": 1, "server": {"idle_release": 1}}, f)
    for args, released in ((["--config", cfg], True), (["--config", cfg, "--idle-release", "0"], False), (["--no-config"], False)):
        s = Server(model, args, base=["--cpu", "-t", "2", "-c", "1024"])
        ask(s, "openai", [{"role": "user", "content": "x"}], False, max_tokens=2)
        time.sleep(3)
        phase = s.status()["expert_cache"]["phase"]
        check((phase == "released") == released, "idle_release from %r: the phase after 3 s is %r" % (args, phase))
        s.stop()


# ---- the line about the speeds of each request
def speeds_fit(l, tag):
    """Each speed is the tokens divided by the seconds (which are rounded to 0.01), and is left out where nothing was computed."""
    for tokens, sec, speed in ((l["computed"], l["prompt_s"], l["prompt_speed"]), (l["generated"], l["gen_s"], l["gen_speed"])):
        if check((speed is not None) == (tokens > 0), "%s: a speed for 0 tokens, or none for some: %r" % (tag, l)) and tokens:
            low = tokens / (sec + 0.0051) - 0.0051
            high = tokens / (sec - 0.0051) + 0.0051 if sec > 0.0051 else float("inf")
            check(low <= speed <= high, "%s: %d tokens in %.2f s are not %.2f tok/s: %r" % (tag, tokens, sec, speed, l))


def one_more(s, before, r, tag):
    """The request r wrote exactly one line after the `before` earlier ones, with the numbers of its usage. -> the line, or None"""
    lines = s.requests()
    if not check(r["status"] == 200 and len(lines) == before + 1, "%s: HTTP %s, %d lines about requests, not %d: %r %s" % (tag, r["status"], len(lines), before + 1, lines, r["error"])):
        return None
    l = lines[-1]
    check(l["end"] == "done" and l["reused"] == r["cached"] and l["computed"] == r["prompt"] - r["cached"] and l["computed"] >= 1 and l["generated"] == r["completion"],
          "%s: %r, the usage says prompt %s, cached %s, completion %s" % (tag, l, r["prompt"], r["cached"], r["completion"]))
    speeds_fit(l, tag)
    return l


def case_speeds():
    for name, model in MODELS.items():
        s = Server(model)
        st0 = s.status()
        check("generation_live" not in st0.get("speed", {}) and "generation_last" not in st0.get("speed", {}) and "prompt_last" not in st0.get("speed", {}),
              "%s before first request, speed should be empty: %r" % (name, st0.get("speed")))
        hist = [{"role": "user", "content": "count these tokens"}]
        s.script("12 34 5")
        r = ask(s, "openai", hist, False, max_tokens=20)
        l = one_more(s, 0, r, "%s the first request" % name)
        check(l and l["reused"] == 0 and l["computed"] == r["prompt"] and l["generated"] == len("12 34 5"), "%s the first request: %r" % (name, l))
        st1 = s.status().get("speed", {})
        check("generation_live" not in st1 and st1.get("prompt_last", -1) > 0 and st1.get("generation_last", -1) > 0,
              "%s status speed after first request: %r" % (name, st1))
        if l and l["prompt_speed"] is not None:
            check(abs(st1["prompt_last"] - l["prompt_speed"]) <= max(0.05, 0.05 * l["prompt_speed"]),
                  "%s status prompt_last %.4f != log %.4f" % (name, st1["prompt_last"], l["prompt_speed"]))
        if l and l["gen_speed"] is not None:
            check(abs(st1["generation_last"] - l["gen_speed"]) <= max(0.05, 0.05 * l["gen_speed"]),
                  "%s status generation_last %.4f != log %.4f" % (name, st1["generation_last"], l["gen_speed"]))
        hist += [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": "again"}]
        r = ask(s, "openai", hist, True, max_tokens=20)
        l = one_more(s, 1, r, "%s the conversation continued, streamed" % name)
        check(l and l["reused"] > 0, "%s the conversation continued: nothing was reused: %r" % (name, l))
        one_more(s, 2, ask(s, "openai", hist, False, max_tokens=20), "%s the same prompt again" % name)
        one_more(s, 3, ask(s, "anthropic", hist, True, max_tokens=20), "%s Anthropic, streamed" % name)
        s.script("")
        r = ask(s, "openai", hist, False, max_tokens=20)
        l = one_more(s, 4, r, "%s an empty answer" % name)
        check(r["completion"] == 0 and l and l["generated"] == 0 and l["gen_speed"] is None, "%s an empty answer: completion %s, %r" % (name, r["completion"], l))
        # refused: no line, whether the server core refuses (the form, the context) or the engine (no room for a reply)
        def user_y(k):
            return [{"role": "user", "content": "y" * k}]

        def count(k):
            return json.loads(s.raw("POST", "/v1/messages/count_tokens", {"model": "any", "messages": user_y(k), "thinking": {"type": "disabled"}}, ANTHROPIC)[1])["input_tokens"]

        k = 1015 - (count(100) - 100)
        check(count(k) == 1015, "%s: %d letters are %d tokens, not 1015" % (name, k, count(k)))
        st, data = s.raw("POST", "/v1/chat/completions", {"messages": "x"})
        check(st == 400, "%s messages that are no list: %d %s" % (name, st, data[:200]))
        r = ask(s, "openai", user_y(CTX + 100), False)
        check(r["status"] == 400 and "context_full" in r["error"], "%s a prompt longer than the context: %d %s" % (name, r["status"], r["error"]))
        r = ask(s, "openai", user_y(k), False)
        check(r["status"] == 400 and "room for a reply" in r["error"], "%s a prompt without room for a reply: %d %s" % (name, r["status"], r["error"]))
        check(len(s.requests()) == 5, "%s: refused requests and counts wrote a line: %r" % (name, s.requests()))
        s.stop()
        rest = s.p.stdout.read()
        check(s.first == "listening %d\n" % s.port and rest == "", "%s: the standard output is %r, then %r" % (name, s.first, rest))
    s = Server(made[2], ["--draft-max", "3"])
    s.script("1234567890" * 3)
    r = ask(s, "openai", [{"role": "user", "content": "hello there"}], False, max_tokens=100)
    l = one_more(s, 0, r, "drafting")
    check(r["completion"] == 30 and l and l["generated"] == 30, "drafting, 30 digits: completion %s, %r" % (r["completion"], l))
    st_d = s.status().get("speed", {})
    check("generation_live" not in st_d and st_d.get("generation_last", -1) > 0 and st_d.get("prompt_last", -1) > 0, "drafting status speed: %r" % st_d)
    s.stop()
    # live generation speed while streaming, and end-of-turn suffix tokens excluded from generation time
    s = Server(MODELS["qwen4exp"], ["-b", "1", "--draft-max", "0"], env={"SLUICE_TEST_SERVER_DELAY_MS": "120"})
    s.script("abcdefgh")
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}), {"Content-Type": "application/json"})
    resp = c.getresponse()
    seen_live = False
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        line = resp.fp.readline()
        if not line:
            break
        if b"content" in line:
            sp = s.status().get("speed", {})
            if sp.get("generation_live", -1) > 0:
                seen_live = True
    c.close()
    check(seen_live, "speed.generation_live was never positive while streaming")
    sp_after = s.status().get("speed", {})
    check("generation_live" not in sp_after and sp_after.get("generation_last", -1) > 0, "speed after streaming: %r" % sp_after)
    s.script("a")
    r = ask(s, "openai", [{"role": "user", "content": "hi"}], False, max_tokens=20)
    l = one_more(s, 1, r, "single-token EOT exclusion")
    # 1 generated token sleeps once (0.12 s); the EOT suffix (<|im_end|>\n, 2 tokens at -b 1) must not be inside gen_s.
    check(l and l["generated"] == 1 and 0.08 <= l["gen_s"] <= 0.30, "EOT timing check: %r" % l)
    s.stop()
    # structural check: generation timer stops before the end-of-assistant-turn suffix tokens are decoded
    bridge = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "bridge", "engine_real.c")
    if os.path.exists(bridge):
        src = open(bridge).read()
        i_end = src.find("const double gen_s = now_sec() - t_gen;")
        i_pub = src.find("publish_gen_end(e, n_gen, gen_s);")
        i_suf = src.find("if (suf && model_n_past(m) + n_suf <= reach)")
        check(0 < i_end < i_pub < i_suf, "bridge/engine_real.c must stop gen_s and publish speed before decoding suf (%d, %d, %d)" % (i_end, i_pub, i_suf))


# ---- a client that leaves
def case_cancel():
    model = MODELS["qwen4exp"]
    s = Server(model, ["-b", "1", "--draft-max", "0"], env={"SLUICE_TEST_SERVER_DELAY_MS": "100"})
    n = 0
    for where, script, words in (("answer", "y" * 600, "short"), ("prompt", "ok", "w " * 250)):
        s.script(script)
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=600)
        c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": words}], "max_tokens": 600, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}), {"Content-Type": "application/json"})
        if where == "answer":
            r = c.getresponse()
            r.fp.readline()  # the stream has begun
            time.sleep(1.0)
        else:
            time.sleep(3.0)
        c.sock.shutdown(socket.SHUT_RDWR)
        c.close()
        n += 1
        end = time.monotonic() + 30
        while s.text().count("request cancelled:") < n and time.monotonic() < end:  # the turn's last line: "cancelled in the ..." stands before it
            time.sleep(0.1)
        said = re.search(r"^cancelled in the %s after (\d+) (?:of \d+ )?tokens$" % where, s.text(), re.M)
        check(said, "a client that left during the %s did not cancel the turn: %s" % (where, s.text()[-400:]))
        lines = s.requests()
        if check(len(lines) == n and lines[-1]["end"] == "cancelled", "cancelled in the %s: %d lines about requests, not %d: %r" % (where, len(lines), n, lines)) and said:
            l = lines[-1]
            speeds_fit(l, "cancelled in the %s" % where)
            if where == "answer":
                check(l["generated"] == int(said.group(1)) > 0, "cancelled in the answer after %s tokens: %r" % (said.group(1), l))
            else:
                check(l["computed"] + l["reused"] == int(said.group(1)) and l["generated"] == 0 and l["gen_s"] == 0, "cancelled in the prompt after %s tokens: %r" % (said.group(1), l))
    s.script("fine")
    started = time.monotonic()
    r = ask(s, "openai", [{"role": "user", "content": "short"}], False, max_tokens=8)
    wall = time.monotonic() - started
    check(r["content"] == "fine", "after two cancelled turns: %r %s" % (r["content"], r["error"]))
    l = one_more(s, n, r, "after two cancelled turns")
    if l:  # every prompt token (a batch of one) and every generated token waited 0.1 s
        check(l["prompt_s"] >= 0.1 * l["computed"] - 0.01 and l["gen_s"] >= 0.1 * l["generated"] - 0.01, "the times are below the delays of the tokens: %r" % l)
        check(l["prompt_s"] + l["gen_s"] <= wall + 0.02, "the times are above the %.2f s that the client measured: %r" % (wall, l))
    s.stop()


# ---- the usage numbers
def case_usage():
    for name, model in MODELS.items():
        for off in (False, True):
            s = Server(model, env={"SLUICE_TEST_SERVER_NO_REUSE": "1"} if off else {})
            hist = [{"role": "user", "content": "count these tokens"}]
            s.script("12 34 5")
            prev = None
            for turn in range(3):
                st, data = s.raw("POST", "/v1/messages/count_tokens", {"model": "any", "messages": hist, "thinking": {"type": "disabled"}}, ANTHROPIC)
                count = json.loads(data).get("input_tokens")
                api = "anthropic" if turn % 2 == 0 else "openai"
                r = ask(s, api, hist, turn == 2, max_tokens=20)
                tag = "%s reuse=%s turn %d %s" % (name, not off, turn + 1, api)
                check(st == 200 and r["prompt"] == count, "%s: usage says %s prompt tokens, count_tokens %s" % (tag, r["prompt"], count))
                check(r["completion"] == len("12 34 5"), "%s: %s completion tokens for %d bytes" % (tag, r["completion"], len("12 34 5")))
                if off or not turn:
                    check(r["cached"] == 0, "%s: %s cached tokens where nothing was reused" % (tag, r["cached"]))
                else:
                    check(prev <= r["cached"] < r["prompt"], "%s: %s cached tokens of a slot of %s" % (tag, r["cached"], prev))
                prev = r["prompt"]
                hist += [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": "again %d" % turn}]
            s.stop()


# ---- the program's own options
def case_options():
    model = MODELS["qwen4exp"]
    h = subprocess.run(launcher + [server_bin, "--help"], capture_output=True, text=True, timeout=300)
    check(h.returncode == 0 and "Quick start:" in h.stdout and "--restore-points-mib" in h.stdout and "--unix" in h.stdout, "--help: %d %r" % (h.returncode, h.stdout[:200]))
    h2 = subprocess.run(launcher + [server_bin, "-h"], capture_output=True, text=True, timeout=300)
    check(h2.returncode == 0 and h2.stdout == h.stdout, "-h differs from --help")
    v1 = subprocess.run(launcher + [server_bin, "--version"], capture_output=True, text=True, timeout=300)
    v2 = subprocess.run(launcher + [server_bin, "-V"], capture_output=True, text=True, timeout=300)
    check(v1.returncode == 0 and v2.returncode == 0 and v1.stdout == v2.stdout and v1.stdout.startswith("sluice-server "), "-V: %d %r" % (v2.returncode, v2.stdout))
    for bad in (["--port", "x"], ["--port", "70000"], ["-c", "0"], ["--restore-points-mib", "-1"], ["--queue", "65"], ["--nope", "1"], ["--port"]):
        p = subprocess.run(launcher + [server_bin, "--model", model, "--no-config"] + bad, capture_output=True, text=True, timeout=300)
        check(p.returncode != 0 and bad[0] in p.stderr, "%r: exit %d, %r" % (bad, p.returncode, p.stderr[-200:]))
    # positional model conflicts
    for conflict in ([model, "--model", model], ["--model", model, model], [model, model]):
        p = subprocess.run(launcher + [server_bin] + conflict + ["--no-config", "--cpu"], capture_output=True, text=True, timeout=300)
        check(p.returncode > 0 and p.stderr.strip(), "conflict %r: exit %d %r" % (conflict, p.returncode, p.stderr[-200:]))
    # positional model path + llama.cpp aliases (--ctx-size, --batch-size, --threads, -a, -p)
    p_pos = subprocess.Popen(launcher + [server_bin, model, "--no-config", "--cpu", "--ctx-size", "512", "--batch-size", "128", "--threads", "2", "-a", "127.0.0.1", "-p", "0"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    line_pos = p_pos.stdout.readline()
    check(line_pos.startswith("listening "), "positional model + llama.cpp aliases start failed: %r" % (line_pos,))
    pos_port = int(line_pos.split()[1]) if line_pos.startswith("listening ") else 0
    if pos_port > 0:
        conn = http.client.HTTPConnection("127.0.0.1", pos_port, timeout=30)
        conn.request("GET", "/v1/sluice/status")
        st_pos = json.loads(conn.getresponse().read().decode("utf-8"))
        conn.close()
        check(st_pos["context"]["limit"] == 512, "positional --ctx-size 512 failed: %r" % (st_pos["context"],))
    os.killpg(p_pos.pid, signal.SIGTERM)
    p_pos.communicate(timeout=30)
    # bare --unix and --unix auto with XDG_RUNTIME_DIR, plus error when unset
    rt = tempfile.mkdtemp(prefix="sl-rt-", dir="/tmp")
    try:
        for uargs in (["--unix"], ["--unix", "auto"], ["-u"]):
            expected_sock = os.path.join(rt, "sluice", "server.sock")
            p_u = subprocess.Popen(launcher + [server_bin, model, "--no-config", "--cpu", "-c", "512", "-t", "2"] + uargs,
                                   env=dict(os.environ, XDG_RUNTIME_DIR=rt),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
            line_u = p_u.stdout.readline()
            check(line_u.strip() == "listening 0" and os.path.exists(expected_sock), "bare %r did not create %s (got %r)" % (uargs, expected_sock, line_u))
            u = socket.socket(socket.AF_UNIX)
            u.connect(expected_sock)
            u.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            check(b"200" in u.recv(200).split(b"\r\n")[0], "no answer on auto unix socket %r" % (uargs,))
            u.close()
            os.killpg(p_u.pid, signal.SIGTERM)
            p_u.communicate(timeout=30)
        env_no_rt = {k: v for k, v in os.environ.items() if k != "XDG_RUNTIME_DIR"}
        p_nort = subprocess.run(launcher + [server_bin, model, "--no-config", "--cpu", "--unix"], env=env_no_rt, capture_output=True, text=True, timeout=60)
        check(p_nort.returncode > 0 and "XDG_RUNTIME_DIR" in p_nort.stderr, "bare --unix without XDG_RUNTIME_DIR: %d %r" % (p_nort.returncode, p_nort.stderr))
    finally:
        shutil.rmtree(rt, ignore_errors=True)
    # catalog name resolution (under models/<model>/<filename>) using single-file synth qwen4exp
    cat_work = os.path.join(work, "cat_test")
    cat_mdir = os.path.join(cat_work, "models", "test-model")
    os.makedirs(cat_mdir, exist_ok=True)
    shutil.copyfile(MODELS["qwen4exp-single"], os.path.join(cat_mdir, "tiny.gguf"))
    cat_file = os.path.join(cat_work, "config.json")
    with open(cat_file, "w") as f:
        json.dump({
            "version": 1,
            "models_dir": os.path.join(cat_work, "models"),
            "models": {
                "test-cat": {
                    "model": "test-model",
                    "filename": "tiny.gguf",
                    "repo": "x/y",
                    "revision": "abc",
                    "remote_path": "tiny.gguf",
                    "size": 1,
                    "sha256": "0" * 64,
                    "profile": "qwen4exp",
                    "runs_on": "gpu-cpu",
                    "kind": "model",
                }
            }
        }, f)
    p_cat = subprocess.Popen(launcher + [os.path.abspath(server_bin), "test-cat", "--cpu", "-c", "512", "-t", "2", "-a", "127.0.0.1", "-p", "0"],
                             cwd=cat_work, env=dict(os.environ, SLUICE_CONFIG_FILE=os.path.abspath(cat_file)),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    line_cat = p_cat.stdout.readline()
    if p_cat.poll() is None:
        os.killpg(p_cat.pid, signal.SIGTERM)
    _, err_cat = p_cat.communicate(timeout=30)
    check(line_cat.startswith("listening "), "catalog name start failed: %r stderr=%r" % (line_cat, err_cat[-300:]))
    check("note: resolved catalog model 'test-cat'" in err_cat and "models/test-model/tiny.gguf" in err_cat, "catalog note missing: %r" % (err_cat[-300:],))
    # sibling n-gram table auto-detection for -00001-of-00002.gguf when part 2 is missing
    sib_dir = os.path.join(work, "sib_test")
    os.makedirs(sib_dir, exist_ok=True)
    sib_m = os.path.join(sib_dir, "TestModel-00001-of-00002.gguf")
    sib_t = os.path.join(sib_dir, "Qwen4-35B-A3B-ngram-BF16.gguf")
    shutil.copyfile(model, sib_m)
    with open(sib_t, "wb") as f:
        f.write(b"x")
    p_sib = subprocess.run(launcher + [server_bin, sib_m, "--no-config", "--cpu", "-c", "512", "-t", "2", "-p", "0"],
                           capture_output=True, text=True, timeout=60)
    check("note: auto-selected n-gram table " + sib_t in p_sib.stderr, "sibling table auto-detect note missing: %r" % (p_sib.stderr[-400:],))
    cfg = os.path.join(work, "server.json")
    with open(cfg, "w") as f:
        json.dump({
            "version": 1,
            "default_model": "srv-m",
            "server": {"restore_points_mib": 3, "device": "cpu"},
            "models": {
                "srv-m": {
                    "path": model,
                    "kind": "model",
                    "settings": {"ctx_size": 512, "device": "cpu"}
                }
            }
        }, f)

    def budget(args):
        s = Server(model, args, base=["--config", cfg, "-t", "2"])
        st = s.status()
        s.stop()
        return st["context"]["limit"], st["restore_points"]["budget_bytes"]

    check(budget([]) == (512, 3 << 20), "the config's ctx and restore_points_mib: %r" % (budget([]),))
    check(budget(["--restore-points-mib", "5", "-c", "700"]) == (700, 5 << 20), "the flags over the config")
    check(budget(["--restore-points-mib", "0"]) == (512, 0), "0: no points")
    s = Server(model, ["--restore-points-mib", "0"])
    hist = [{"role": "user", "content": "a"}]
    s.script("b")
    ask(s, "openai", hist, False)
    check(s.status()["restore_points"]["count"] == 0, "a budget of 0 kept a point")
    s.stop()
    # bad --unix paths must exit non-zero cleanly (no segfault / signal death)
    bad_file = os.path.join(work, "not_a_dir")
    with open(bad_file, "w") as f:
        f.write("x")
    for label, bad_unix in (
        ("empty", ""),
        ("too-long", "/tmp/" + "a" * 120 + ".sock"),
        ("file-as-dir", os.path.join(bad_file, "s.sock")),
    ):
        p = subprocess.run(launcher + [server_bin, "--model", model, "--no-config", "--cpu", "-c", "512", "-t", "2", "--unix", bad_unix],
                           capture_output=True, text=True, timeout=300)
        check(p.returncode > 0 and p.stderr.strip(), "bad --unix %s: exit %d, stderr %r" % (label, p.returncode, p.stderr[-200:]))
    # a Unix socket alone, and a key on TCP (short temp dir so sun_path stays <= 107 bytes)
    sockdir = tempfile.mkdtemp(prefix="sl-s-", dir="/tmp")
    os.chmod(sockdir, 0o700)
    path = os.path.join(sockdir, "s.sock")
    try:
        s = Server(model, listen=("--unix", path))
        check(s.port == 0, "--unix alone opened a TCP port %d" % s.port)
        u = socket.socket(socket.AF_UNIX)
        u.connect(path)
        u.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        check(b"200" in u.recv(200).split(b"\r\n")[0], "no answer on the Unix socket")
        u.close()
        s.stop()
    finally:
        shutil.rmtree(sockdir, ignore_errors=True)
    key = os.path.join(work, "key")
    with open(key, "w") as f:
        f.write("sesame\n")
    s = Server(model, ["--api-key-file", key, "--max-prompt-tokens", "20", "--max-prompt-bytes", "200"])
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
    check(s.raw("POST", "/v1/chat/completions", body)[0] == 401, "a request without the key was served")
    auth = {"Authorization": "Bearer sesame"}
    st, data = s.raw("POST", "/v1/chat/completions", body, auth)
    check(st == 413 and "token" in data, "--max-prompt-tokens 20: %d %s" % (st, data[:200]))
    st, data = s.raw("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x" * 300}], "max_tokens": 1}, auth)
    check(st == 413 and "byte" in data, "--max-prompt-bytes 200: %d %s" % (st, data[:200]))
    s.stop()


# ---- the GPU path (the tiny Qwen4). SPARSE: the GPU attends any length with its sparse selection; without it (the default today) at most the dense reach, 35 tokens on the tiny model
SPARSE = {"SLUICE_GPU_SPARSE": "1"}
DENSE = {"SLUICE_GPU_SPARSE": "0"}
REACH = 35


def on_gpu(s):
    text = s.text()
    for line in text.splitlines():
        if line.startswith("note: no SYCL GPU ("):
            print("no Level Zero GPU (%s): skipped" % line[len("note: no SYCL GPU ("):].rsplit(")", 1)[0])
            s.stop()
            sys.exit(77)
    return any(l.startswith("gpu ") and "(SYCL)" in l for l in text.splitlines())


def case_gpu_device():
    cfg = os.path.join(work, "device.json")
    with open(cfg, "w") as f:
        json.dump({"version": 1, "server": {"device": "cpu"}}, f)
    for what, args, base, gpu in (("default", [], None, True), ("--cpu", ["--cpu"], None, False), ("device = cpu in the config", [], ["--config", cfg, "-c", str(CTX), "-t", "2"], False)):
        s = Server(TINY, args, env=DENSE, base=base)
        check(on_gpu(s) == gpu, "%s: the server %s: %s" % (what, "does not run the GPU path" if gpu else "runs the GPU path", s.text()[-600:]))
        st = s.status()
        limit = st["context"]["limit"]
        check(limit == (REACH if gpu else CTX), "%s: context.limit %r" % (what, limit))
        check((st.get("drafting") or {}).get("max") == 1, "%s: the status shows the profile's depth 1 without --draft-max: %r" % (what, st.get("drafting")))
        s.stop()


# Q4.9f: drafting on the GPU. The draft head (on the GPU) is the tiny model's random one, so the point is that nothing changes: the drafted turn equals the command line without drafting, the status counts
# the drafts, and a turn after a drafted turn gives the same with reuse (a restore point with the head's state) and without it.
def case_gpu_draft():
    def run(s, turns):
        hist, out = [{"role": "user", "content": "hi"}], []
        for user in turns:
            if user:
                hist += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": user}]
            out.append(ask(s, "openai", hist, False, False, 4))
        return out

    # dense (the default): the same request twice, the second restored from the point the drafted turn left. Sparse (the longer prompt): a turn that extends a drafted one.
    for env, turns in ((DENSE, ("", "")), (SPARSE, ("", "and"))):
        os.environ.update(env)
        want = cli(TINY, "hi", False, 4, extra=NODRAFT)  # the undrafted command line
        check(cli_drafted[0] == 0, "%r the reference run drafted (%s drafts): it must be the undrafted command line" % (env, cli_drafted[0]))
        on = Server(TINY, ["--draft-max", "3"], env=env)
        off = Server(TINY, ["--draft-max", "3"], env=dict(env, SLUICE_TEST_SERVER_NO_REUSE="1"))
        check(on_gpu(on), "gpu_draft does not run on the GPU path: %s" % on.text()[-600:])
        check("MTP head on the GPU" in on.text(), "the draft head is not on the GPU: %s" % on.text()[-600:])
        a, b = run(on, turns), run(off, turns)
        check(a[0]["status"] == 200 and want in text_of(a[0]), "%r a drafted turn: the server says %r, sluice without drafting %r %s" % (env, text_of(a[0])[0], want, a[0]["error"]))
        check(a[1]["status"] == 200 and same(a[1], b[1]) and a[1]["cached"] > 0 and b[1]["cached"] == 0,
              "%r after a drafted turn: %r (cached %r), without reuse %r %s" % (env, text_of(a[1])[0], a[1]["cached"], text_of(b[1])[0], a[1]["error"]))
        d = on.status().get("drafting") or {}
        check(d.get("drafted", 0) > 0, "%r the drafted server did not draft" % (env,))
        check(d.get("max") == 3 and d.get("drafted", 0) > 0 and 0 <= d.get("accepted", -1) <= d.get("drafted", 0), "%r the status's drafting counts: %r" % (env, d))
        on.stop()
        off.stop()
    # no flag: the profile's depth 1 (Q4.9f round 2); --draft-max 0 turns it off
    dflt = Server(TINY, [], env=DENSE)
    ask(dflt, "openai", [{"role": "user", "content": "hi"}], False, False, 4)
    d = dflt.status().get("drafting") or {}
    check(d.get("max") == 1 and d.get("drafted", 0) > 0, "the default drafts at depth 1: %r" % d)
    no_limit(dflt, "gpu", [{"role": "user", "content": "hi"}], "12345")  # DENSE: the tiny model's reach is 35 tokens
    dflt.stop()
    none = Server(TINY, ["--draft-max", "0"], env=DENSE)
    check("drafting" not in none.status(), "--draft-max 0: no drafting in the status")
    none.stop()


def same(a, b):
    return a["content"] == b["content"] and a["reasoning"] == b["reasoning"] and a["completion"] == b["completion"]


def text_of(r):
    return [r["reasoning"] + r["content"], r["reasoning"] + "</think>" + r["content"]]


def case_gpu_parity():
    for env, prompts, n in ((SPARSE, (("hello there", True),), 8), (DENSE, (("hi", False),), 4)):
        s = Server(TINY, NODRAFT, env=env)
        os.environ.update(env)  # the command line runs with the same setting
        for prompt, think in prompts:
            want = cli(TINY, prompt, think, n)
            check(want, "'%s': the command line wrote nothing" % prompt)
            for api in ("openai", "anthropic"):
                for stream in (False, True):
                    r = ask(s, api, [{"role": "user", "content": prompt}], stream, think, n)
                    check(r["status"] == 200 and want in text_of(r), "GPU %r %s think=%s stream=%s '%s': the server says %r, sluice %r %s" % (env, api, think, stream, prompt, text_of(r)[0], want, r["error"]))
        check(on_gpu(s), "gpu_parity did not run on the GPU path")
        s.stop()


def turn(s, api, hist, stream, reply=None, n=5):
    s.script(reply)
    return ask(s, api, hist, stream, False, n)


# (both APIs, streamed and whole, are gpu_parity's; here one API, whole: a token takes seconds on the CPU device)
# three turns: at each, the model's own answer with reuse and without it. The client then keeps a fixed answer ("ok"), so the next turn goes back to a restore point (the model's own answer is
# not in the history it sends) and, after the fixed answer was generated, extends the slot. Then a changed message: a restore to an earlier point.
def case_gpu_turns():
    on = Server(TINY, env=SPARSE)
    off = Server(TINY, env=dict(SPARSE, SLUICE_TEST_SERVER_NO_REUSE="1"))
    check(on_gpu(on), "gpu_turns does not run on the GPU path: %s" % on.text()[-600:])
    for api, stream in (("anthropic", True),):
        hist, slot = [], []
        for k, user in enumerate(("hello there", "and then?", "go on")):
            hist.append({"role": "user", "content": user})
            a = turn(on, api, hist, stream)
            b = turn(off, api, hist, stream)
            tag = "GPU %s turn %d" % (api, k + 1)
            check(a["status"] == 200 and b["status"] == 200 and a["completion"], "%s: %s %s" % (tag, a["error"], b["error"]))
            check(same(a, b), "%s: with reuse %r, without %r" % (tag, text_of(a)[0], text_of(b)[0]))
            check(b["cached"] == 0 and (a["cached"] > 0 or not k), "%s: cached %r with reuse, %r without" % (tag, a["cached"], b["cached"]))
            kept = turn(on, api, hist, stream, "ok")  # the slot now holds the history that the client keeps
            check(kept["content"] == "ok" and kept["cached"] > 0, "%s: %r, cached %r" % (tag, kept["content"], kept["cached"]))
            slot.append(kept["prompt"])
            hist.append({"role": "assistant", "content": "ok"})
        # a changed message: back to the end of an earlier turn
        for k, words in ((1, "another question"), (2, "something else")):
            changed = hist[:2 * k] + [{"role": "user", "content": words}]
            turn(on, api, hist, stream, "ok")  # the slot with the whole conversation again
            a = turn(on, api, changed, stream)
            b = turn(off, api, changed, stream)
            tag = "GPU %s restore to the end of turn %d" % (api, k)
            check(a["status"] == 200 and same(a, b) and a["completion"], "%s: with reuse %r, without %r %s" % (tag, text_of(a)[0], text_of(b)[0], a["error"]))
            check(0 < a["cached"] < slot[k], "%s: cached %r, the prompt of turn %d was %r" % (tag, a["cached"], k + 1, slot[k]))
    on.stop()
    off.stop()


def case_gpu_cancel():
    s = Server(TINY, env=dict(SPARSE, SLUICE_TEST_SERVER_DELAY_MS="100"))
    fresh = Server(TINY, env=SPARSE)
    check(on_gpu(s), "gpu_cancel does not run on the GPU path")
    s.script("y" * 600)
    words = [{"role": "user", "content": "short"}]
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": words, "max_tokens": 600, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}), {"Content-Type": "application/json"})
    r = c.getresponse()
    r.fp.readline()  # the stream has begun
    time.sleep(1.0)
    c.sock.shutdown(socket.SHUT_RDWR)
    c.close()
    end = time.monotonic() + 120
    while "cancelled in the answer" not in s.text() and time.monotonic() < end:
        time.sleep(0.1)
    check("cancelled in the answer" in s.text(), "a client that left did not cancel the turn: %s" % s.text()[-400:])
    s.script(None)
    a = ask(s, "openai", words, False, False, 8)
    b = ask(fresh, "openai", words, False, False, 8)
    check(a["status"] == 200 and same(a, b) and a["cached"] > 0, "after a cancel: %r (cached %r), fresh %r" % (text_of(a)[0], a["cached"], text_of(b)[0]))
    s.stop()
    fresh.stop()


if GPU and not TINY:
    print("no tiny Qwen4 (SLUICE_TEST_TINY_QWEN4_GGUF): skipped")
    sys.exit(77)
for c in cases:
    started = time.monotonic()
    try:
        globals()["case_" + c]()
    except Exception as e:  # a case that cannot run is a failure, and the others still run
        import traceback
        traceback.print_exc()
        failed.append("%s: %r" % (c, e))
    print("case %s: %.0f s, %d failures so far" % (c, time.monotonic() - started, len(failed)), flush=True)
if failed:
    print("FAIL: %d\n%s" % (len(failed), "\n".join(f[:400] for f in failed[:40])))
    sys.exit(1)
print("ok")
