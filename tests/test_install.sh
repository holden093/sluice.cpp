#!/bin/bash
# cmake --install into two scratch prefixes: each installed sluice-server, run from another directory with SLUICE_PROFILE_DIR unset, reads its own
# profiles (and config.json is installed in share/sluice/). Usage: tests/test_install.sh model.gguf [build dir]
set -u
model=$(realpath "$1")
build=$(cd "${2:-build}" && pwd)
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
work=$build/install_check
rm -rf "$work"
mkdir -p "$work"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
unset SLUICE_PROFILE_DIR
for n in 1 2; do
    prefix=$work/prefix$n
    cmake --install "$build" --prefix "$prefix" >"$work/install$n.log" 2>&1
    check "install into prefix$n" $?
    [ -f "$prefix/share/sluice/config.json" ]
    check "prefix$n installs share/sluice/config.json" $?
    [ -L "$prefix/bin/sluice-cli" ] && [ "$(readlink "$prefix/bin/sluice-cli")" = "sluice-agent" ]
    check "prefix$n installs bin/sluice-cli relative symlink" $?
    # a unique preset in the installed profile proves which copy was read
    printf '\n[preset install_p%s]\ntemp = 1.0%s\n' "$n" "$n" >> "$prefix/share/sluice/profiles/qwen4exp.profile"
done
for n in 1 2; do
    prefix=$work/prefix$n
    other=$((3 - n))
    python3 -I - "$prefix/bin/sluice-server" "$work" "$model" "$n" "$other" << 'EOF' 2>"$work/run$n.err"
import http.client, json, os, shlex, signal, subprocess, sys
exe, cwd, model, n, other = sys.argv[1:]
launcher = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
p = subprocess.Popen(launcher + [exe, "-m", model, "--no-config", "--port", "0"], cwd=cwd,
                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
try:
    line = p.stdout.readline().strip()
    if not line.startswith("listening "):
        sys.stderr.write(p.communicate(timeout=30)[1])
        sys.exit(1)
    port = int(line.split()[1])
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", "/v1/models")
    models = json.loads(c.getresponse().read().decode("utf-8", "replace"))
    c.close()
    ids = [m.get("id") for m in models.get("data", [])]
    if f"sluice:install_p{n}" not in ids or f"sluice:install_p{other}" in ids:
        sys.stderr.write(f"unexpected models: {ids}\n")
        sys.exit(1)
finally:
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
    p.communicate(timeout=30)
EOF
    check "prefix$n sluice-server reads its own profiles (install_p$n)" $?
done
rm -rf "$work"
exit $fail
