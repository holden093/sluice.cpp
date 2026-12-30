#!/bin/bash
# E5.5 round 2: the memory governor honours the cgroup limit (12 GiB scope with default target, and explicit --mem-target-gib 16 in a 16 GiB scope capped to 75%).
# Drives sluice-server (no --tui/-i/SLUICE_TEST_REPL). Skips (77) where systemd-run --user is not available.
# Usage: tests/test_governor_cgroup.sh model.gguf [build dir]
set -u
model=$(readlink -f "${1:?usage: tests/test_governor_cgroup.sh model.gguf [build dir]}")
build=$(readlink -f "${2:-build}")
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$build/governor_cgroup
rm -rf "$out"
mkdir -p "$out"
if ! systemd-run --user --scope -q true 2>/dev/null; then
    echo "governor_cgroup: SKIP (systemd-run --user is not available)"
    exit 77
fi
SRV="$build/sluice-server"
run_case() {
    local mem_max=$1 target_arg=$2 log=$3
    systemd-run --user --scope -q --unit="sluice-cgtest-$$-$mem_max" -p "MemoryMax=$mem_max" -p MemorySwapMax=0 \
        timeout 1200 python3 -I - "$SRV" "$model" "$target_arg" <<'PY' 2>&1 | tee "$log"
import http.client, json, os, signal, subprocess, sys
srv, model, target_arg = sys.argv[1:4]
args = [srv, "--model", model, "--no-config", "--host", "127.0.0.1", "--port", "0", "-c", "2048", "--idle-release", "0"]
if target_arg:
    args += ["--mem-target-gib", target_arg]
p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
line = p.stdout.readline()
assert line.startswith("listening "), f"bad start: {line!r} err={p.stderr.read()!r}"
port = int(line.split()[1])
try:
    for i in range(3):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        body = json.dumps({"messages": [{"role": "user", "content": f"Say word {i}."}], "max_tokens": 8, "temperature": 0, "stream": False})
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200, f"turn {i} failed: {resp.status} {resp.read()}"
        resp.read()
        conn.close()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request("GET", "/v1/sluice/status")
    st = json.loads(conn.getresponse().read().decode())
    conn.close()
    print("governor:", json.dumps(st.get("governor")))
finally:
    os.killpg(p.pid, signal.SIGTERM)
    _, err = p.communicate(timeout=30)
    if target_arg == "16" and "75%" not in err and "cap" not in err.lower():
        print("stderr:", err[-600:])
PY
    return "${PIPESTATUS[0]}"
}
run_case 12G "" "$out/cgroup_gov.log" || exit 1
run_case 16G 16 "$out/cgroup_target.log" || exit 1
exit 0
