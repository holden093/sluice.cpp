#!/bin/bash
# config.json checks on the real model via sluice-server. Usage: tests/test_config.sh model.gguf [build dir]
# Verifies zero-arg start from config.json, model settings, presets (profile + config.json), CLI overrides,
# --no-config, missing/malformed config errors, and XDG_CONFIG_HOME / SLUICE_CONFIG_FILE lookup.
set -u
model=$(readlink -f "$1")
build=${2:-build}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
. "$here/isolate_config.sh"
out=$build/config
rm -rf "$out"
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
SRV="$build/sluice-server"

C="$out/config.json"
python3 -I - "$C" "$model" <<'PY'
import json, sys
path, model = sys.argv[1], sys.argv[2]
with open(path, "w") as f:
    json.dump({
        "version": 1,
        "default_model": "real",
        "server": {
            "host": "127.0.0.1",
            "port": 18089,
            "device": "cpu",
            "restore_points_mib": 3,
            "idle_release": 0,
        },
        "models": {
            "real": {
                "path": model,
                "kind": "model",
                "settings": {
                    "ctx_size": 2048,
                    "batch_size": 128,
                    "cache_mib": 4096,
                    "temp": 0.33,
                    "top_k": 9,
                    "think": False,
                },
                "presets": {
                    "bare": {"draft_max": 0},
                    "thinking": {"temp": 0.44},
                },
            }
        },
    }, f)
PY

srv_status() {
    python3 -I - "$SRV" "$@" <<'PY'
import http.client, json, os, signal, subprocess, sys
srv = sys.argv[1]
args = sys.argv[2:]
p = subprocess.Popen([srv] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
line = p.stdout.readline()
assert line.startswith("listening "), f"bad start: {line!r} err={p.stderr.read()!r}"
port = int(line.split()[1])
conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
conn.request("GET", "/v1/sluice/status")
st = json.loads(conn.getresponse().read().decode())
conn.close()
conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
conn.request("GET", "/v1/models")
models = json.loads(conn.getresponse().read().decode())
conn.close()
os.killpg(p.pid, signal.SIGTERM)
_, err = p.communicate(timeout=30)
print(json.dumps({"status": st, "models": models, "stderr": err}))
PY
}

# 1. Zero-arg start with --config
res=$(srv_status --config "$C" 2>"$out/r1.err")
rc=$?
[ $rc -eq 0 ] && python3 -I - "$res" "$C" <<'PY'
import json, sys
d = json.loads(sys.argv[1])
st = d["status"]
mids = [m["id"] for m in d["models"].get("data", [])]
assert f"sluice: config {sys.argv[2]}" in d["stderr"]
assert st["context"]["limit"] == 2048
assert st["restore_points"]["budget_bytes"] == 3 << 20
assert st["thinking"]["default"] == "off"
assert "sluice:bare" in mids
PY
check "zero-arg start from config.json applies server, settings, and presets" $?

# 2. CLI overrides beat config.json
res=$(srv_status --config "$C" -c 1024 --restore-points-mib 5 --think on --temp 0.2 --top-k 7 2>"$out/r2.err")
rc=$?
[ $rc -eq 0 ] && python3 -I - "$res" <<'PY'
import json, sys
st = json.loads(sys.argv[1])["status"]
assert st["context"]["limit"] == 1024
assert st["restore_points"]["budget_bytes"] == 5 << 20
assert st["thinking"]["default"] == "on"
PY
check "CLI flags override config.json" $?

# 3. SLUICE_CONFIG_FILE and XDG_CONFIG_HOME lookup
res=$(SLUICE_CONFIG_FILE="$C" srv_status 2>"$out/r3.err")
rc=$?
[ $rc -eq 0 ]
check "SLUICE_CONFIG_FILE selects config.json" $?

mkdir -p "$out/xdg/sluice"
cp "$C" "$out/xdg/sluice/config.json"
res=$(XDG_CONFIG_HOME="$out/xdg" srv_status 2>"$out/r4.err")
rc=$?
[ $rc -eq 0 ] && python3 -I - "$res" "$out/xdg/sluice/config.json" <<'PY'
import json, sys
assert f"sluice: config {sys.argv[2]}" in json.loads(sys.argv[1])["stderr"]
PY
check "\$XDG_CONFIG_HOME/sluice/config.json is picked up automatically" $?

# 4. --no-config ignores config.json and requires a model
"$SRV" --no-config 2>"$out/r5.err" >/dev/null
[ $? -ne 0 ] && grep -q 'no model file' "$out/r5.err"
check "--no-config without a model fails with 'no model file'" $?

# 5. Missing/malformed config errors stop before loading any model
"$SRV" --config "$out/missing.json" 2>"$out/r6.err" >/dev/null
[ $? -ne 0 ] && grep -q 'missing.json' "$out/r6.err"
check "missing --config FILE is refused" $?

"$SRV" --config "$C" --no-config 2>"$out/r7.err" >/dev/null
[ $? -ne 0 ] && grep -q 'exclude each other' "$out/r7.err"
check "--config and --no-config exclude each other" $?

printf '{"version": 1, "bogus": 1}\n' >"$out/bad.json"
"$SRV" --config "$out/bad.json" 2>"$out/r8.err" >/dev/null
[ $? -ne 0 ] && grep -q 'unknown' "$out/r8.err"
check "unknown key in config.json is refused" $?

rm -rf "$out"
exit $fail
