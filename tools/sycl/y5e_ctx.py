#!/usr/bin/env python3
"""Y5e round 2: drafted output stops exactly where no-draft output stops at the context limit.
Usage: y5e_ctx.py ENGINE OUTDIR [CTXS]     CTXS: e.g. 239,240,241,242,243 (default; small -c so the 200+ generated tokens run into n_ctx)
For each -c, runs build/bench/code.ids (232 warm tokens, -n 400, --temp 0, --ignore-eos) with --draft-max 0, 1, 2, 3 and compares stdout byte for byte with the
no-draft one; the no-draft run must have stopped on the context ('context full' on stderr) and printed something. Exit 0 when all equal."""
import os, subprocess, sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = os.path.join(REPO, "models", "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
# no user config file in a measurement: a missing XDG_CONFIG_HOME directory means no file (the old binaries predate --no-config, the new one also gets the flag)
ENV = dict(os.environ, LD_LIBRARY_PATH="/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib", XDG_CONFIG_HOME="/nonexistent-sluice-config")

def run(engine, out, ctx, d):
    tag = os.path.join(out, "c%d-d%d" % (ctx, d))
    with open(tag + ".out", "wb") as fo, open(tag + ".err", "wb") as fe:
        rc = subprocess.run([engine, "-m", MODEL, "--tokens", os.path.join(REPO, "build/bench/code.ids"), "--warm-tokens", "232", "-n", "400", "--temp", "0", "-c", str(ctx),
                             "--cache-mib", "8192", "--ignore-eos", "--draft-max", str(d)], cwd=REPO, env=ENV, stdout=fo, stderr=fe).returncode
    return rc, open(tag + ".out", "rb").read(), b"context full" in open(tag + ".err", "rb").read()

def main():
    engine, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    ctxs = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "239,240,241,242,243").split(",")]
    os.makedirs(out, exist_ok=True)
    bad = 0
    for c in ctxs:
        rc0, ref, full = run(engine, out, c, 0)
        if rc0 != 0 or not ref or not full:
            print("-c %d d0: exit %d, %d bytes, stopped on the context: %s -> FAIL" % (c, rc0, len(ref), full)); bad += 1; continue
        for d in (1, 2, 3):
            rc, got, _ = run(engine, out, c, d)
            ok = rc == 0 and got == ref
            print("-c %d d%d: exit %d, stdout %d bytes against %d (no draft) -> %s" % (c, d, rc, len(got), len(ref), "ok" if ok else "FAIL"), flush=True)
            bad += not ok
    print("y5e_ctx: %s" % ("PASS" if bad == 0 else "%d FAILED" % bad))
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
