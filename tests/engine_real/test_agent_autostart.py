"""End-to-end test: sluice-agent auto-starts the real sluice-server on a synthetic model via config.json.
Usage: test_agent_autostart.py AGENT SERVER MAKE_SYNTH WORK"""
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile

AGENT, SERVER, MAKE_SYNTH, WORK = (os.path.abspath(a) for a in sys.argv[1:5])
LAUNCHER = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))


def check(ok, what):
    if not ok:
        raise AssertionError(what)


def main():
    if os.path.exists(WORK):
        shutil.rmtree(WORK)
    os.makedirs(WORK, exist_ok=True)
    runtime = tempfile.mkdtemp(prefix="m2-auto-", dir="/tmp")
    try:
        os.makedirs(os.path.join(runtime, "sluice"), mode=0o700, exist_ok=True)
        models_out = subprocess.run(LAUNCHER + [MAKE_SYNTH, WORK], capture_output=True, text=True, timeout=60, check=True).stdout.split()
        model = models_out[1]  # single-file synth qwen4exp
        check(os.path.exists(model), "make_synth output missing: %r" % models_out)

        cfg = {
            "version": 1,
            "default_model": "synth",
            "models_dir": WORK,
            "server": {"unix": True},
            "models": {
                "synth": {
                    "path": model,
                    "kind": "model",
                    "settings": {"ctx_size": 512, "batch_size": 64, "threads": 2, "temp": 0.0, "device": "cpu"},
                }
            },
        }
        cfg_path = os.path.join(WORK, "config.json")
        with open(cfg_path, "w") as f:
            json.dump(cfg, f)

        env = dict(os.environ, XDG_RUNTIME_DIR=runtime, SLUICE_CONFIG_FILE=cfg_path,
                   SLUICE_TEST_AGENT_SERVER_BIN=SERVER)
        p = subprocess.run(LAUNCHER + [AGENT, "-p", "hello", "-n", "4", "--timeout", "120"],
                           capture_output=True, text=True, timeout=180, env=env)
        check(p.returncode in (0, 4), "autostart -p failed: rc=%d out=%r err=%r" % (p.returncode, p.stdout, p.stderr))
        check(len(p.stdout.strip()) > 0, "empty reply from real server: err=%r" % p.stderr)
        leftover = glob.glob(os.path.join(runtime, "sluice", "session-*.sock"))
        check(not leftover, "leftover session socket after exit: %r" % leftover)
        leftover_log = glob.glob(os.path.join(runtime, "sluice", "session-*.log"))
        check(not leftover_log, "leftover session log after exit: %r" % leftover_log)
    finally:
        shutil.rmtree(runtime, ignore_errors=True)
    print("ok")


if __name__ == "__main__":
    main()
