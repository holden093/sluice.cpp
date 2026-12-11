#!/usr/bin/env python3
"""Writes the seed corpora of the agent's fuzz targets (F1-b). Python 3, standard library only. Run it from the repository root:

    python3 -I tests/fuzz/make_agent_seeds.py --server build/test_api_main [--state DIR]...

What it records (nothing here needs a model; the server is the stand-in of the server core, tests/server/test_api_main.c):
  - the answers of the stand-in to streamed chat requests (every `stub:` word that makes a different stream) and to GET
    /v1/sluice/status, as whole HTTP answers and as bodies, cut in fixed pieces and cut where the input says (fuzz_client, fuzz_status);
  - the tool calls of those streams (fuzz_toolcall), the command lines and AGENTS.md files of the task set tests/agent/tasks/v1/
    (fuzz_command, fuzz_toolcall);
  - the sessions and input histories that the agent's own test (tests/agent/test_session.py) saved: give the state folder(s) of its work
    directory with --state (fuzz_files); the project path in them is changed to /fuzz/project, the one the harness uses;
  - the prompt files of src/agent/models/ (fuzz_files).
The output is committed, so the replay tests need no Python and no server. A file is at most 64 KiB, a corpus at most 2 MiB."""
import argparse, glob, json, os, re, socket, subprocess, sys, time

ROOT = os.getcwd()
MAX_FILE = 64 * 1024
out = {"client": "tests/agent/fuzz/corpus", "sse": "tests/fuzz/corpus/sse", "status": "tests/fuzz/corpus/status", "toolcall": "tests/fuzz/corpus/toolcall",
       "command": "tests/fuzz/corpus/command", "files": "tests/fuzz/corpus/files"}
seeds = {k: {} for k in out}

def add(kind, name, data):
    seeds[kind][re.sub(r"[^A-Za-z0-9_.-]", "_", name)] = data[:MAX_FILE]

def raw_request(port, req):
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(req)
    s.settimeout(5)
    data = b""
    try:
        while True:
            x = s.recv(65536)
            if not x:
                break
            data += x
    except socket.timeout:
        pass
    s.close()
    return data

def dechunk(body):
    res, i = b"", 0
    while True:
        j = body.find(b"\r\n", i)
        if j < 0:
            return res + body[i:]
        try:
            n = int(body[i:j].split(b";")[0], 16)
        except ValueError:
            return res + body[i:]
        if n == 0:
            return res
        res += body[j + 2:j + 2 + n]
        i = j + 2 + n + 2

def post(port, payload):
    body = json.dumps(payload).encode()
    req = b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % (port, len(body)) + body
    return raw_request(port, req)

TOOLS = [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {}}}} for n in ("read_file", "search", "edit_file", "run_command")]
WORDS = ["hello there", "stub:reasoning", "stub:tool", "stub:two_tools", "stub:say_tool", "stub:late_error", "stub:error", "stub:context_full", "stub:slow=1,1",
         "stub:request", "count the words in this sentence please"]

def record_server(binary):
    port = 18900 + os.getpid() % 90
    srv = subprocess.Popen([binary, "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port)).close()
                break
            except OSError:
                time.sleep(0.1)
        gaps = [0, 1, 2, 7, 0, 3, 15, 1, 0, 0, 4, 63]
        for w in WORDS:
            for think in (False, True):
                payload = {"model": "stand-in", "stream": True, "messages": [{"role": "user", "content": w}], "tools": TOOLS}
                if think:
                    payload["reasoning_effort"] = "high"
                ans = post(port, payload)
                if not ans:
                    continue
                name = re.sub(r"\W+", "_", w)[:24] + ("_think" if think else "")
                head, _, body = ans.partition(b"\r\n\r\n")
                if b"chunked" in head.lower():
                    body = dechunk(body)
                add("client", "f1b_http_" + name, bytes([(40 << 1) | 1]) + ans)
                add("client", "f1b_sse_" + name, bytes([20 << 1]) + body)
                add("sse", "rec_whole_" + name, b"\x00" + body)
                add("sse", "rec_cuts_" + name, bytes([len(gaps)]) + bytes(gaps) + body)
                add("client", "f1b_cuts_" + name, bytes([127 << 1, len(gaps)]) + bytes(gaps) + body)
                # the tool calls of the stream: each is a seed of fuzz_toolcall
                for m in re.finditer(rb'"function":\{"name":"(\w+)","arguments":"((?:[^"\\]|\\.)*)"', body):
                    try:
                        args = json.loads(b'"' + m.group(2) + b'"')
                    except ValueError:
                        continue
                    kind = {"read_file": 0, "search": 1, "edit_file": 2, "run_command": 3}.get(m.group(1).decode(), 4)
                    add("toolcall", "stream_%s_%d" % (name, len(seeds["toolcall"])), bytes([kind]) + args.encode())
        ans = raw_request(port, b"GET /v1/sluice/status HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nConnection: close\r\n\r\n" % port)
        head, _, body = ans.partition(b"\r\n\r\n")
        add("status", "stand_in_http", b"\x01" + ans)
        add("status", "stand_in_body", b"\x00" + body)
        for q in (b"GET /v1/sluice/nothing HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nConnection: close\r\n\r\n" % port,):
            add("status", "stand_in_404", b"\x01" + raw_request(port, q))
    finally:
        srv.kill()
        srv.wait()

# ---- hand-written seeds ------------------------------------------------------------------------------------------------------------

def hand():
    for i, t in enumerate([b"data: a\n\n", b"data: a\r\n\r\n", b"data: a\r\r", b"data:a\ndata: b\n\n", b"event: x\ndata: 1\n\nevent: y\ndata: 2\n\n", b": comment\n\ndata: z\n\n",
                           b"data\n\n", b"data:\n\n", b"event: " + b"n" * 100 + b"\ndata: 1\n\n", b"retry: 5\nid: 7\ndata: q\n\n", b"data: unfinished\n", b"data: a\r\n\r\ndata: b\r\n\r\n",
                           b"\ndata: x\n\n", b"data: [DONE]\n\n", b"da\x00ta: x\n\n", b"data: \x00\n\n", b"\x00\n\n", b"data: \xff\xfe\n\n"]):
        add("sse", "hand_%d" % i, b"\x00" + t)
        add("sse", "hand_%d_cut1" % i, b"\x01\x00" + t)
        add("sse", "hand_%d_cut2" % i, b"\x03\x00\x02\x05" + t)
    status_ok = {"api_version": 1, "state": "ready", "model": {"file": "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", "quantization": "IQ4_XS"}, "context": {"used": 123, "limit": 4096},
                 "speed": {"generation_live": 12.5, "generation_last": 11.0, "prompt_last": 140.0},
                 "expert_cache": {"size_bytes": 1000, "target_bytes": 2000, "hit_rate": 0.5, "phase": "steady"}, "memory": {"available_bytes": 5000, "cgroup_limit_bytes": 8000},
                 "gpu": {"clock_mhz": 1900, "throttled": False, "throttle_reasons": ""}, "thinking": {"default": "on"},
                 "drafting": {"max": 3, "drafted": 10, "accepted": 7}, "queue": {"waiting": 0}}
    add("status", "hand_full", b"\x00" + json.dumps(status_ok).encode())
    add("status", "hand_empty_object", b"\x00{}")
    add("status", "hand_not_object", b"\x00[1,2,3]")
    add("status", "hand_bad_types", b"\x00" + json.dumps({"state": 5, "speed": "fast", "context": {"used": -1, "limit": 1e300}, "queue": {"waiting": 1.5}, "expert_cache": {"hit_rate": 101}, "gpu": {"throttled": 1}}).encode())
    add("status", "hand_control_chars", b"\x00" + json.dumps({"state": "re\x01ady\x7f", "model": {"file": "a\nb"}}).encode())
    add("status", "hand_big_numbers", b"\x00" + json.dumps({"state": "x", "context": {"used": 10**17, "limit": 10**15 - 1}, "speed": {"generation_live": 1e15, "prompt_last": 1e14}}).encode())
    add("status", "hand_long_text", b"\x00" + json.dumps({"state": "s" * 500, "model": {"file": "f" * 500, "quantization": "q" * 500}}).encode())
    add("status", "hand_http_short", b"\x01HTTP/1.1 200")
    add("status", "hand_http_nolength", b"\x01HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n" + json.dumps(status_ok).encode())
    add("status", "hand_http_nobody", b"\x01HTTP/1.1 200 OK\r\n")
    add("status", "hand_http_404", b"\x01HTTP/1.1 404 Not Found\r\nContent-Length: 2\r\n\r\n{}")
    add("status", "hand_http_nodigits", b"\x01HTTP/1.1 abc OK\r\n\r\n{}")
    tc = {
        (0, "read_file_ok"): {"path": "a.txt"}, (0, "read_file_lines"): {"path": "a.txt", "start_line": 2, "max_lines": 1}, (0, "read_file_badlines"): {"path": "a.txt", "start_line": -5, "max_lines": 99999999999}, (0, "read_file_outside"): {"path": "../../etc/passwd"},
        (0, "read_file_abs"): {"path": "/etc/passwd"}, (0, "read_file_secret"): {"path": ".env"}, (0, "read_file_git"): {"path": ".git/config"},
        (0, "read_file_hidden"): {"path": ".hidden/x.txt"}, (0, "read_file_dir"): {"path": "src"}, (0, "read_file_missing"): {"path": "nope"},
        (0, "read_file_nul"): {"path": "a.txt\u0000b"}, (0, "read_file_number"): {"path": 5}, (0, "read_file_many"): {"a%d" % i: "x" for i in range(40)},
        (1, "search_ok"): {"text": "beta"}, (1, "search_pattern"): {"pattern": "b.*a"}, (1, "search_path"): {"text": "main", "path": "src"}, (1, "search_regexish"): {"pattern": "(a+)+$"}, (1, "search_empty"): {"text": ""},
        (2, "edit_ok"): {"path": "a.txt", "old_string": "alpha", "new_string": "ALPHA", "why": "test"},
        (2, "edit_twice"): {"path": "a.txt", "old_string": "beta", "new_string": "B"}, (2, "edit_create"): {"path": "new/file.txt", "old_string": "", "new_string": "hi\n"},
        (2, "edit_missing_old"): {"path": "a.txt", "old_string": "zzz", "new_string": "y"}, (2, "edit_hidden"): {"path": ".hidden/x.txt", "old_string": "hidden", "new_string": "H"},
        (2, "edit_secret"): {"path": ".env", "old_string": "SECRET", "new_string": "S"}, (2, "edit_outside"): {"path": "../x", "old_string": "", "new_string": "x"},
        (2, "edit_crlf"): {"path": "a.txt", "old_string": "alpha\r\nbeta", "new_string": "x"}, (2, "edit_utf8"): {"path": "a.txt", "old_string": "alpha", "new_string": "é你\U0001f642"},
        (2, "edit_big"): {"path": "a.txt", "old_string": "a", "new_string": "b" * 20000}, (2, "edit_noargs"): {},
        (3, "cmd_ls"): {"command": "ls -l"}, (3, "cmd_sudo"): {"command": "sudo ls"}, (3, "cmd_argv"): {"argv": ["ls", "-l", "my file"]},
        (3, "cmd_both"): {"command": "ls", "argv": ["ls"]}, (3, "cmd_pipe"): {"command": "ls | wc -l"}, (3, "cmd_bus"): {"command": "systemctl --user status x", "user_bus": True},
        (3, "cmd_system"): {"command": "busctl list", "system_bus": True, "why": "look"}, (3, "cmd_secret"): {"command": "cat .env"},
        (3, "cmd_unicode"): {"command": "echo ‮ hi"}, (3, "cmd_zero_width"): {"command": "ls​"}, (3, "cmd_empty_argv"): {"argv": []},
        (3, "cmd_argv_equals"): {"argv": ["FOO=1", "ls"]}, (3, "cmd_long"): {"command": "echo " + "x" * 20000}, (3, "cmd_quote"): {"argv": ["echo", "it's"]},
        (4, "unknown_tool"): {"x": 1},
    }
    for (kind, name), a in tc.items():
        add("toolcall", "hand_" + name, bytes([kind]) + json.dumps(a).encode())
    structured_edits()
    for kind in range(5):
        add("toolcall", "hand_empty_%d" % kind, bytes([kind]))
        add("toolcall", "hand_notjson_%d" % kind, bytes([kind]) + b"{not json")
        add("toolcall", "hand_array_%d" % kind, bytes([kind]) + b"[1,2]")
        add("toolcall", "hand_deep_%d" % kind, bytes([kind]) + b'{"a":' * 50 + b"1" + b"}" * 50)

# The structured edit of fuzz_toolcall (kind byte 5): the file (an index into the fixture's list, 22 = the path comes first), then the old
# text, a zero byte, the new text. The fixture's files are in tests/fuzz/fuzz_toolcall.c.
EDIT_FILES = ["a.txt", "src/main.c", "crlf.txt", "mixed.txt", "bin.dat", "latin1.txt", "readonly.txt", "empty.txt", "nonl.txt", "new.txt", "src", "pipe",
              "link-in", "link-out", ".env", ".hidden/x.txt", "big.txt", "src/deep/file.txt", "AGENTS.md", "noread.txt", "surrogate.txt", ".state/sluice-agent/changes.jsonl"]

def structured_edits():
    cases = [
        ("a", "alpha", "ALPHA"), ("a_twice", "beta", "B"), ("a_whole", "alpha\nbeta\ngamma\nbeta\n", "x"), ("a_empty_old", "", "x"), ("a_same", "alpha", "alpha"),
        ("a_missing", "zzz", "y"), ("a_empty_new", "gamma\n", ""), ("a_crlf_old", "alpha\r\nbeta", "x"), ("a_utf8", "alpha", "é你\U0001f642"),
        ("crlf_line", "two\n", "2\n"), ("crlf_span", "one\ntwo\n", "1\n2\n"), ("crlf_whole", "one\r\ntwo\r\nthree\r\n", "x"),
        ("crlf_whole_lf_new", "one\r\ntwo\r\nthree\r\n", "ONE\nTWO\nTHREE\n"), ("crlf_delete", "two\r\n", ""), ("crlf_grow", "three\r\n", "three\n\n"),
        ("crlf_cr_only", "one\r", "x"), ("crlf_word", "two", "2"), ("crlf_lf_start", "\nthree", "\nTHREE"),
        ("mixed_dos", "dos\r\n", "DOS\r\n"), ("mixed_span", "unix\ndos", "x"), ("mixed_unix", "unix again\n", "u\n"),
        ("nonl_last", "last line, no newline", "LAST"), ("nonl_span", "first\nlast line, no newline", "x"), ("nonl_add_newline", "newline", "newline\n"),
        ("nonl_whole", "first\nlast line, no newline", "first\nlast\n"),
        ("bin", "binary", "x"), ("latin1", "au", "AU"), ("readonly", "read only", "r"), ("empty_file", "", "new text"), ("empty_file_old", "a", "b"),
        ("new_file", "", "content\n"), ("dir", "a", "b"), ("pipe", "a", "b"), ("link_in", "alpha", "a"), ("link_out", "a", "b"), ("env", "SECRET", "S"),
        ("hidden", "hidden", "H"), ("big", "a", "b"), ("deep", "deep", "D"), ("agents", "Project", "P"), ("main", "return 0", "return 1"),
        ("crlf2_a", "one\ntwo", "1\n2"), ("crlf2_b", "two\nthree", "x"), ("crlf2_c", "one\n", "uno\n"), ("crlf2_d", "three\n", ""), ("crlf2_e", "one\ntwo\nthree\n", "a\nb\nc\n"),
        ("crlf2_f", "\ntwo", "\n2"), ("crlf2_g", "o\nt", "o t"), ("crlf2_h", "e\nt", "e\n\nt"), ("crlf2_i", "wo\nthr", "WO\nTHR"), ("crlf2_j", "two\n", "two\nTWO\n"),
        ("crlf2_k", "one\ntwo\n", "\n"), ("crlf2_l", "ee\n", "ee\n\n\n"), ("crlf2_m", "one\r\ntwo\n", "x"), ("crlf2_n", "\r\ntwo\n", "x"), ("crlf2_o", "two\r\nthree\n", "2\r\n3\n"),
        ("crlf2_p", "ne\ntw", "NE\nTW"), ("crlf2_q", "three\n", "three\n3\n"), ("crlf2_r", "e\n", "E\n"),
        ("bad_old", "\ufffd", "x"), ("noread", "no one", "x"), ("surrogate", "surrogate", "s"), ("own", "{", "x"), ("own_empty", "", "x"),
    ]
    idx = {"a": 0, "crlf": 2, "crlf2": 2, "mixed": 3, "nonl": 8, "bin": 4, "latin1": 5, "readonly": 6, "empty": 7, "new": 9, "dir": 10, "pipe": 11, "link": 12, "env": 14,
           "hidden": 15, "big": 16, "deep": 17, "agents": 18, "main": 1, "noread": 19, "surrogate": 20, "own": 21}
    for name, old, new in cases:
        prefix = name.split("_")[0]
        i = idx.get(prefix, 0)
        if name == "link_out": i = 13
        add("toolcall", "edit5_" + name, bytes([5, i]) + old.encode() + b"\0" + new.encode())
    add("toolcall", "edit5_invalid_utf8_old", bytes([5, 0, 0xff, 0xfe]) + b"\0x")
    add("toolcall", "edit5_invalid_utf8_new", bytes([5, 0]) + b"alpha\0\xc3\x28")
    add("toolcall", "edit5_nul_new", bytes([5, 0]) + b"alpha\0a\0b")
    for name, path, old, new in [("path_create", "new/dir/file.txt", "", "content\n"), ("path_up", "../x", "", "x"), ("path_crlf", "crlf.txt", "two", "TWO"), ("path_empty", "", "a", "b"),
                                 ("path_long", "a" * 5000, "", "x"), ("path_dotdot", "src/../crlf.txt", "one\n", "1\n"), ("path_abs", "/etc/hostname", "a", "b")]:
        add("toolcall", "edit5_" + name, bytes([5, 22]) + path.encode() + b"\0" + old.encode() + b"\0" + new.encode())
    add("toolcall", "edit5_empty", bytes([5]))
    add("toolcall", "edit5_only_file", bytes([5, 2]))

HAND_CMDS = ["ls -l", "git status", "git diff --stat", "cat src/main.c", "cat .env", "cat ~/.ssh/id_rsa", "sudo ls", "su -c ls", "doas ls", "pkexec ls", "sh -c 'ls | wc -l'",
             "ls; rm -rf x", "ls && ls", "ls > out", "ls `id`", "ls $(id)", "make test", "python3 -I check", "env X=1 ls", "FOO=1 ls", "echo 'unfinished", "echo \"x\\", "ls \\",
             "systemctl --user status x", "cat ../../etc/passwd", "cat /etc/passwd", "grep -rn main .", "cc -o x x.c", "./build.sh", "ls -la .git", "cat .git/config",
             "$'\\x73udo' ls", "s''udo ls", "ls *.c", "ls ~", "cat -- -x", "find . -name '*.c'", "find . -exec sh -c x {} ;", "tar xf a.tar", "curl http://x", "ls\tl", ""]

def derived():
    for f in sorted(glob.glob("tests/agent/tasks/v1/*/starter/AGENTS.md")):
        task = f.split("/")[4]
        text = open(f, "rb").read()
        lines = b"\n".join(c.encode() for c in HAND_CMDS)
        add("command", "task_%s" % task, text + b"\x00" + lines)
        add("command", "task_%s_only" % task, text)
    for f in sorted(glob.glob("tests/agent/tasks/v1/*/*/record.json")):
        try:
            rec = json.load(open(f))
        except ValueError:
            continue
        task = f.split("/")[4] + "_" + f.split("/")[5]
        calls = rec.get("calls", []) if isinstance(rec, dict) and isinstance(rec.get("calls"), list) else []  # the wrong-N records are malformed on purpose
        cmds = [c["command"] for c in calls if isinstance(c, dict) and isinstance(c.get("command"), str)]
        text = open(glob.glob("tests/agent/tasks/v1/%s/starter/AGENTS.md" % f.split("/")[4])[0], "rb").read() if glob.glob("tests/agent/tasks/v1/%s/starter/AGENTS.md" % f.split("/")[4]) else b""
        add("command", "record_%s" % task, text + b"\x00" + "\n".join(cmds).encode())
        for i, c in enumerate(calls):
            if isinstance(c, dict) and isinstance(c.get("command"), str) and c["command"]:
                add("toolcall", "record_%s_%d" % (task, i), bytes([3]) + json.dumps({"command": c["command"]}).encode())
    allow = b"# Project\n\n## Read-Only Allowlist\n\n- `ls`\n- `ls *`\n- `cat *`\n- `git status`\n- `git diff *`\n- `grep *`\n- `systemctl --user status *` [user-bus]\n- `busctl list` [system-bus]\n- `sudo ls`\n- `sh -c *`\n- `echo $HOME`\n- `*`\n\n```\n- `fenced`\n```\n\n## Other\n- `rm *`\n"
    add("command", "hand_allowlist", allow + b"\x00" + "\n".join(HAND_CMDS).encode())
    add("command", "hand_no_section", b"# P\n- `ls`\n\x00ls")
    add("command", "hand_marks", b"## Read-Only Allowlist\n- `ls` [user-bus] [system-bus] [x]\n- `cat *`[user-bus]\n\x00ls\ncat a")
    add("command", "hand_crlf", b"## Read-Only Allowlist\r\n- `ls`\r\n\x00ls")
    add("command", "hand_empty", b"")
    add("command", "hand_nul_first", b"\x00ls")
    for f in sorted(glob.glob("src/agent/models/*.prompt")):
        t = open(f, "rb").read()
        base = os.path.basename(f)
        add("files", "prompt_%s_sections" % base, bytes([2]) + t)
        add("files", "prompt_%s_all" % base, bytes([3]) + t)
    for i, t in enumerate([b"[system]\nrules\n", b"# c\n\n[system]\n\nrules\n\n", b"[system]\na\n[compact]\nb\n", b"[persona]\nonly a persona\n", b"[system]\na\n[system]\nb\n",
                           b"no section", b"[unknown]\nx\n", b"[system", b"", b"\xff\xfe[system]\n", b"[system]\r\nx\r\n[persona]\r\ny\r\n"]):
        add("files", "prompt_hand_%d_s" % i, bytes([2]) + t)
        add("files", "prompt_hand_%d_a" % i, bytes([3]) + t)
    ev = lambda **k: json.dumps(k).encode() + b"\n"
    sess = ev(t="start", project="/fuzz/project", model="m", time=1, prompt="p") + ev(t="msg", role="user", content="first prompt\nsecond line") + \
           ev(t="msg", role="assistant", content="ok", tool_calls=[{"id": "c1", "name": "read_file", "arguments": "{\"path\":\"a\"}"}]) + \
           ev(t="msg", role="tool", content="alpha", tool_call_id="c1") + ev(t="msg", role="user", content="[sluice-agent] a note") + b"{\"t\":\"msg\",\"role\":\"user\",\"conte"
    add("files", "session_hand", bytes([0]) + sess)
    add("files", "session_other_project", bytes([0]) + sess.replace(b"/fuzz/project", b"/else"))
    add("files", "session_no_start", bytes([0]) + b"{\"t\":\"msg\",\"role\":\"user\",\"content\":\"x\"}\n")
    add("files", "session_garbage", bytes([0]) + b"not json\n\n{}\n[]\n{\"t\":5}\n")
    add("files", "session_empty", bytes([0]))
    hist = b"".join(json.dumps(x).encode() + b"\n" for x in ["first input", "second", "first input", "", "x" * 30000, "line\nbreak"]) + b"garbage\n5\n[\"a\"]\n\"unterminated"
    add("files", "history_hand", bytes([1]) + hist)
    add("files", "history_many", bytes([1]) + b"".join(json.dumps("input %d" % i).encode() + b"\n" for i in range(600)))
    add("files", "history_empty", bytes([1]))

def from_state(dirs, project_hint):
    n = 0
    for d in dirs:
        for f in sorted(glob.glob(d + "/sluice/agent/sessions/*.jsonl")):
            t = open(f, "rb").read()
            m = re.search(rb'"project":"((?:[^"\\]|\\.)*)"', t)
            if m:
                t = t.replace(m.group(1), b"/fuzz/project")
            add("files", "session_recorded_%d" % n, bytes([0]) + t)
            n += 1
        for f in sorted(glob.glob(d + "/sluice/agent/history/*.jsonl")):
            add("files", "history_recorded_%d" % n, bytes([1]) + open(f, "rb").read())
            n += 1
    return n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server")
    ap.add_argument("--state", action="append", default=[])
    a = ap.parse_args()
    if a.server:
        record_server(a.server)
    hand()
    derived()
    got = from_state(a.state, None)
    for kind, d in out.items():
        os.makedirs(d, exist_ok=True)
        total = 0
        for name, data in sorted(seeds[kind].items()):
            open(os.path.join(d, name), "wb").write(data)
            total += len(data)
        print("%s: %d files, %d bytes (%s)" % (kind, len(seeds[kind]), total, d))
        if total > 2 * 1024 * 1024:
            sys.exit("corpus over 2 MiB: " + d)
    print("recorded sessions and histories:", got)

main()
