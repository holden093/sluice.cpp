#!/bin/sh
# cmake --install --component agent puts sluice-agent in bin/, the relative symlink bin/sluice-cli -> sluice-agent, and the files of src/agent/models/ in share/sluice/agent/, byte for byte.
# usage: test_install.sh BUILD_DIR MODELS_DIR WORK_DIR
set -eu
build=$1 models=$2 work=$3
. "$(dirname "$0")/../isolate_config.sh"
rm -rf "$work"
cmake --install "$build" --component agent --prefix "$work" > "$work.log" 2>&1 || { cat "$work.log"; echo "FAIL: cmake --install failed"; exit 1; }
[ -x "$work/bin/sluice-agent" ] || { echo "FAIL: bin/sluice-agent is not installed"; exit 1; }
[ -L "$work/bin/sluice-cli" ] || { echo "FAIL: bin/sluice-cli is not a symlink"; exit 1; }
[ "$(readlink "$work/bin/sluice-cli")" = "sluice-agent" ] || { echo "FAIL: bin/sluice-cli points to '$(readlink "$work/bin/sluice-cli")', not 'sluice-agent'"; exit 1; }
# shellcheck disable=SC2086
out=$(timeout 60 ${SLUICE_TEST_LAUNCHER:-} "$work/bin/sluice-cli" --version < /dev/null)
case "$out" in
    "sluice-cli "[0-9]*) ;;
    *) echo "FAIL: bin/sluice-cli --version printed '$out'"; exit 1 ;;
esac
n=0
for f in "$models"/*.prompt "$models"/*.profile; do
    [ -f "$f" ] || continue
    cmp -s "$f" "$work/share/sluice/agent/$(basename "$f")" || { echo "FAIL: $(basename "$f") is not in share/sluice/agent/ or differs"; exit 1; }
    n=$((n + 1))
done
[ "$n" -ge 3 ] || { echo "FAIL: only $n model files were found to compare"; exit 1; }
rm -rf "$work" "$work.log"
echo "agent install: sluice-agent, sluice-cli symlink, and $n model files are installed as they are"
