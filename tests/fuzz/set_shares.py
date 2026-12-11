#!/usr/bin/env python3
# Sets the share of every fz_expect(stage, N) of the harnesses from what the committed corpus measures: half of the measured share
# (parts per ten thousand of the inputs), at most 10000 (one per input), at least 1. Run in the repository root, after the replay programs are built
# in BUILD_DIR (the argument; default build). Prints the table.
import os, re, subprocess, sys
root = os.getcwd()
build = sys.argv[1] if len(sys.argv) > 1 else "build"
targets = [("gguf", "tests/fuzz/fuzz_gguf.c", ["tests/fuzz/corpus/gguf", "tests/fuzz/regress/gguf"]),
           ("profile", "tests/fuzz/fuzz_profile.c", ["tests/fuzz/corpus/profile", "tests/fuzz/regress/profile"]),
           ("tokenizer", "tests/fuzz/fuzz_tokenizer.c", ["tests/fuzz/corpus/tokenizer", "tests/fuzz/regress/tokenizer"]),
           ("sse", "tests/fuzz/fuzz_sse.c", ["tests/fuzz/corpus/sse", "tests/fuzz/regress/sse"]),
           ("status", "tests/fuzz/fuzz_status.c", ["tests/fuzz/corpus/status", "tests/fuzz/regress/status"]),
           ("command", "tests/fuzz/fuzz_command.c", ["tests/fuzz/corpus/command", "tests/fuzz/regress/command"]),
           ("toolcall", "tests/fuzz/fuzz_toolcall.c", ["tests/fuzz/corpus/toolcall", "tests/fuzz/regress/toolcall"]),
           ("files", "tests/fuzz/fuzz_files.c", ["tests/fuzz/corpus/files", "tests/fuzz/regress/files"]),
           ("agent_client", "tests/agent/fuzz/fuzz_client.c", ["tests/agent/fuzz/corpus"])]
print("| target | stage | count | inputs | measured (per 10000) | share set |")
print("|---|---|---|---|---|---|")
for name, src, dirs in targets:
    exe = os.path.join(build, "replay_" + name)
    env = dict(os.environ, SLUICE_FUZZ_REACH_REPORT="1", SLUICE_FUZZ_WORK=os.path.join(root, build, "w_" + name), SLUICE_FUZZ_VOCAB="", ASAN_OPTIONS="detect_leaks=0")
    out = subprocess.run([exe] + dirs, env=env, capture_output=True, text=True).stderr
    text = open(src).read()
    for m in re.finditer(r"reach report: (\S+) (\d+) (\d+) (\d+)", out):
        stage, n, inputs, bp = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        share = max(1, min(10000, bp // 2))
        pat = re.compile(r'fz_expect\("%s", \d+\)' % re.escape(stage))
        if not pat.search(text):
            print("MISSING", stage, file=sys.stderr)
            continue
        text = pat.sub('fz_expect("%s", %d)' % (stage, share), text)
        print("| %s | %s | %d | %d | %d | %d |" % (name, stage, n, inputs, bp, share))
    open(src, "w").write(text)
