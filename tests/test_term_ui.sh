#!/bin/bash
# No-model test of the terminal text rules (TR1 part 1): tests/test_term_ui.c. Usage: tests/test_term_ui.sh [build dir]
# Needs the build's libsluicecore.a (cmake --build <dir> --target sluicecore). It compiles the test by hand because it includes src/tui.c.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
build=${1:-build}
. "$here/tests/isolate_config.sh"
out=$build/term_ui
mkdir -p "$out"
cc=${CC:-gcc}
if ! $cc -std=gnu11 -march=native -UNDEBUG -I"$here/src" -o "$out/test_term_ui" "$here/tests/test_term_ui.c" "$build/libsluicecore.a" -lm -lpthread >"$out/build.log" 2>&1; then
    # an older library without the qwen4 pretokenizer object: add its source
    if ! $cc -std=gnu11 -march=native -UNDEBUG -I"$here/src" -o "$out/test_term_ui" "$here/tests/test_term_ui.c" "$here/src/pretok_qwen4.c" "$build/libsluicecore.a" -lm -lpthread >"$out/build.log" 2>&1; then
        cat "$out/build.log" >&2
        echo "test_term_ui: build FAIL" >&2
        exit 1
    fi
fi
"$out/test_term_ui"
