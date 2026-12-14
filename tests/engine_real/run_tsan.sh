#!/bin/bash
# The contract test of the real engine under ThreadSanitizer (docs/dev/testing.md, "The real engine's tests"). BUILD_DIR is a build made with
#   cmake -S . -B BUILD_DIR -DSLUICE_SYCL=OFF -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_C_FLAGS='-fsanitize=thread -fno-omit-frame-pointer' -DCMAKE_EXE_LINKER_FLAGS=-fsanitize=thread
# (plus -DSLUICE_MARCH=lunarlake on a machine without AVX-VNNI-INT8), target test_engine_contract_real. SLUICE_TEST_LAUNCHER prefixes the program ("<sde64> -lnl --" on such a machine).
# tests/engine_real/tsan.supp lists the two known benign races of the expert cache; any other race, or a failed case, makes it exit non-zero.
# Usage: tests/engine_real/run_tsan.sh <build dir>
set -eu
build=$(cd "${1:?usage: run_tsan.sh BUILD_DIR}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
rm -rf "$build/tsan_work"
TSAN_OPTIONS="suppressions=$here/tsan.supp exitcode=66" ${SLUICE_TEST_LAUNCHER:-} "$build/test_engine_contract_real" "$build/tsan_work"
