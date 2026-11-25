#!/usr/bin/env python3
"""Y5e byte-for-byte check of the engine's draft loop (src/main.c): greedy stdout with --draft-max N equals the stdout without drafting.
Usage: y5e_cmp.py ENGINE OUTDIR [DEPTHS] [PROMPTS]     DEPTHS: e.g. 1,2,3 (default)   PROMPTS: e.g. code,prose (default)
Runs build/bench/<prompt>.ids (32-token scout prompts), 232 warm tokens, 200 tokens, --temp 0, -c 8192. Exit 0 when every output equals the
no-draft one and every draft run drafted at least one token; 1 otherwise. Files: OUTDIR/<prompt>-d<N>.{out,err}."""
import hashlib, os, subprocess, sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = os.path.join(REPO, "models", "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
# no user config file in a measurement: a missing XDG_CONFIG_HOME directory means no file (the old binaries predate --no-config, the new one also gets the flag)
ENV = dict(os.environ, LD_LIBRARY_PATH="/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib", XDG_CONFIG_HOME="/nonexistent-sluice-config")

def run(engine, out, prompt, d):
    tag = os.path.join(out, "%s-d%d" % (prompt, d))
    with open(tag + ".out", "wb") as fo, open(tag + ".err", "wb") as fe:
        rc = subprocess.run([engine, "-m", MODEL, "--tokens", os.path.join(REPO, "build/bench/%s.ids" % prompt), "--warm-tokens", "232", "-n", "200", "--temp", "0", "-c", "8192",
                             "--cache-mib", "8192", "--stats", "--ignore-eos", "--draft-max", str(d)], cwd=REPO, env=ENV, stdout=fo, stderr=fe).returncode
    err = open(tag + ".err", errors="replace").read()
    drafted = accepted = 0
    for line in err.splitlines():
        if line.startswith("draft ") and "acceptance" in line:
            w = line.split()
            drafted, accepted = int(w[1]), int(w[3])
    return rc, open(tag + ".out", "rb").read(), drafted, accepted

def main():
    engine, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    depths = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1,2,3").split(",")]
    prompts = (sys.argv[4] if len(sys.argv) > 4 else "code,prose").split(",")
    os.makedirs(out, exist_ok=True)
    bad = 0
    for p in prompts:
        rc0, ref, _, _ = run(engine, out, p, 0)
        if rc0 != 0:
            print("%s d0: exit %d" % (p, rc0)); bad += 1; continue
        for d in depths:
            rc, got, dr, ac = run(engine, out, p, d)
            ok = rc == 0 and got == ref and dr > 0
            print("%s d%d: exit %d, stdout %s (%d bytes, sha256 %s), %d drafted, %d accepted -> %s" % (p, d, rc, "equal" if got == ref else "DIFFERENT", len(got), hashlib.sha256(got).hexdigest()[:16], dr, ac, "ok" if ok else "FAIL"), flush=True)
            bad += not ok
    print("y5e_cmp: %s" % ("PASS" if bad == 0 else "%d FAILED" % bad))
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
