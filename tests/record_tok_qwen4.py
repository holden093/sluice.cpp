#!/usr/bin/env python3
"""Records the ids that reference/llama.cpp-qwen4 (llama-tokenize, upstream 74e7f44) gives for the identity texts of the Qwen4 tokenizer test:
the texts of tests/data (the Qwen3.6 set) and tests/data/qwen4/q4_*.txt go to tests/data/qwen4/<name>.ids (docs/dev/model.md, "Recording the Qwen4 ids").

usage: python3 -I tests/record_tok_qwen4.py MODEL_PART1.gguf [--wrapper SCRIPT] [--logdir DIR]
  --wrapper SCRIPT   run each llama-tokenize call as `SCRIPT UNIT TIMEOUT_S LOGPREFIX COMMAND...` and read LOGPREFIX.out (the project's capped scope under the
                     shared lock: docs/roadmap/epic-evidence/Q4/3/round-1/scoped.sh); without it the command runs directly (it only reads the vocabulary).
"""
import os, re, subprocess, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(REPO, "reference/llama.cpp-qwen4/build/bin/llama-tokenize")
DATA = os.path.join(REPO, "tests/data")
OUT = os.path.join(DATA, "qwen4")
SHARED = [("tok_corpus.txt", "tok_corpus"), ("verify_prompt.txt", "verify_prompt"), ("tok_extra.txt", "tok_extra"), ("tok_rules.txt", "tok_rules"),
          ("bench/agent.txt", "agent"), ("bench/agent2.txt", "agent2"), ("bench/code.txt", "code"), ("bench/long.txt", "long"),
          ("bench/natural.txt", "natural"), ("bench/prose.txt", "prose")]
OWN = ["q4_plain", "q4_code", "q4_scripts", "q4_emoji", "q4_control", "q4_invalid", "q4_chat"]


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    model, wrapper, logdir = args[0], None, os.path.join(OUT, ".rec")
    i = 1
    while i < len(args):
        if args[i] == "--wrapper": wrapper = args[i + 1]; i += 2
        elif args[i] == "--logdir": logdir = args[i + 1]; i += 2
        else: raise SystemExit(__doc__)
    os.makedirs(logdir, exist_ok=True)
    jobs = [(os.path.join(DATA, t), n) for t, n in SHARED] + [(os.path.join(OUT, n + ".txt"), n) for n in OWN]
    for text, name in jobs:
        cmd = [TOOL, "-m", model, "-f", text, "--ids", "--no-bos", "--no-escape"]
        if wrapper:
            prefix = os.path.join(logdir, "rec-" + name)
            subprocess.run([wrapper, "q43-rec-" + name, "300", prefix] + cmd, check=True)
            out = open(prefix + ".out", encoding="utf-8", errors="replace").read()
        else:
            out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        found = re.findall(r"\[([\d, ]*)\]\s*$", out.strip())
        if not found:
            raise SystemExit("no id list in the output for " + text)
        ids = [int(x) for x in found[-1].replace(" ", "").split(",") if x]
        with open(os.path.join(OUT, name + ".ids"), "w") as f:
            f.write("\n".join(map(str, ids)) + "\n")
        print(name, len(ids), "ids")


main()
