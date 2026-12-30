#!/usr/bin/env python3
"""The model parameters that the command line builds (main.c open_model), field by field, for the flags that set them. SLUICE_TEST_MODEL_PARAMS=FILE makes sluice write the struct it gives
model_load. Usage: test_cli_params.py SLUICE MAKE_SYNTH WORKDIR (SLUICE_TEST_LAUNCHER prefixes the programs)"""
import os
import shlex
import subprocess
import sys

sluice, make_synth, work = sys.argv[1:4]
os.makedirs(work + "/config", exist_ok=True)
L = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
made = subprocess.run(L + [make_synth, work], capture_output=True, text=True, check=True).stdout.split()
q4, mtp = made[0], made[2]
base = {"n_ctx": 512, "n_ubatch": 16, "expert_cache_bytes": 64 << 20, "n_threads": 2, "mtp": 0, "draft_max": 0, "draft_model": 0, "gpu": 0, "dump_attn": 0, "arch_override": 0, "start_cache_bytes": 0, "fixed_cache": 1, "cpus_set": 1, "n_cpus": 2, "no_pin": 0}
ONE = ["--chat", "-p", "hello", "-n", "1", "--temp", "0"]
# (name, model, device flag, other flags, standard input, what differs from `base`)
cases = [
    ("plain", q4, ["--cpu"], ONE, None, {}),
    ("dump-attn", q4, ["--cpu"], ONE + ["--dump-attn", work + "/attn.bin"], None, {"dump_attn": 1}),
    ("draft-max", mtp, ["--cpu"], ONE + ["--draft-max", "3"], None, {"mtp": 1, "draft_max": 3}),
    ("dump-mtp", mtp, ["--cpu"], ONE + ["--dump-mtp", work + "/mtp.bin"], None, {"mtp": 1}),
    ("mem-target", q4, ["--cpu"], ONE + ["--mem-target-gib", "1"], None, {"fixed_cache": 0, "expert_cache_bytes": 1 << 30}),
    ("gpu-default", q4, [], ONE, None, {"gpu": 1}),
    ("interactive", q4, [], [], "/quit\n", {"gpu": 1, "start_cache_bytes": 1}),
    ("interactive-floor", q4, [], ["--idle-floor-mib", "5"], "/quit\n", {"gpu": 1, "start_cache_bytes": 5 << 20}),
    ("interactive-no-grow", q4, [], ["--grow-background", "off"], "/quit\n", {"gpu": 1}),
    ("no-pin", q4, ["--cpu"], ONE + ["--no-pin"], None, {"no_pin": 1}),
    ("cpus-list", q4, ["--cpu"], ONE + ["--cpus", "0-1"], None, {"cpus_set": 1, "n_cpus": 2}),
]
bad = []
for name, model, device, extra, stdin, differs in cases:
    if model in (q4, mtp):  # qwen4exp's profile drafts at depth 1 by default (Q4.9f): its head is loaded and draft_max is 1 unless a flag says otherwise
        differs = dict({"mtp": 1, "draft_max": 1}, **differs)
    out = os.path.join(work, name + ".params")
    if os.path.exists(out):
        os.remove(out)
    env = dict(os.environ, SLUICE_TEST_MODEL_PARAMS=out, XDG_CONFIG_HOME=work + "/config")
    args = ["-m", model, "--no-config", "-c", "512", "-b", "16", "-t", "2", "--cache-mib", "64"] + device + extra
    if stdin is not None:
        args.append("-i")
        env["SLUICE_TEST_REPL"] = "1"
    p = subprocess.run(L + [sluice] + args, input=(stdin or "").encode(), capture_output=True, env=env, timeout=900)
    # A GPU case on a machine with a GPU: the backend refuses the synthetic model (2 experts a token) after the parameters were written, which is all this test reads.
    refused = "gpu" in differs and b"the GPU backend cannot run this model" in p.stderr
    if (p.returncode and not refused) or not os.path.exists(out):
        bad.append("%s: exit %d, %s" % (name, p.returncode, p.stderr.decode(errors="replace")[-400:]))
        continue
    with open(out) as f:
        got = {k: int(v) for k, v in (line.split() for line in f)}
    want = dict(base, **differs)
    if got != want:
        bad.append("%s: %s" % (name, ", ".join("%s is %s, not %s" % (k, got.get(k), want.get(k)) for k in sorted(set(got) | set(want)) if got.get(k) != want.get(k))))
    print("%s: %d fields" % (name, len(got)))
if bad:
    print("FAIL:\n" + "\n".join(bad))
    sys.exit(1)
print("ok")
