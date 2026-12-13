#!/bin/sh
# cmake --install --component agent puts sluice-agent in bin/ and the files of src/agent/models/ in share/sluice/agent/, byte for byte.
# usage: test_install.sh BUILD_DIR MODELS_DIR WORK_DIR
set -eu
build=$1 models=$2 work=$3
. "$(dirname "$0")/../isolate_config.sh"
rm -rf "$work"
cmake --install "$build" --component agent --prefix "$work" > "$work.log" 2>&1 || { cat "$work.log"; echo "FAIL: cmake --install failed"; exit 1; }
[ -x "$work/bin/sluice-agent" ] || { echo "FAIL: bin/sluice-agent is not installed"; exit 1; }
n=0
for f in "$models"/*.prompt "$models"/*.profile; do
    [ -f "$f" ] || continue
    cmp -s "$f" "$work/share/sluice/agent/$(basename "$f")" || { echo "FAIL: $(basename "$f") is not in share/sluice/agent/ or differs"; exit 1; }
    n=$((n + 1))
done
[ "$n" -ge 3 ] || { echo "FAIL: only $n model files were found to compare"; exit 1; }
rm -rf "$work" "$work.log"
echo "agent install: the program and $n model files are installed as they are"
