#!/bin/bash
# Q4.9f-c-draft: the MTP head on the GPU backend against the CPU head on the tiny Qwen4, on the OpenCL CPU device (see tests/test_sycl_q4mtp.cpp). Two runs: the whole vocabulary, then the reduced one (SLUICE_Q4_MTP_VOCAB).
# The CPU side needs AVX-VNNI-INT8, so on a machine without it the whole process runs under Intel SDE: SLUICE_TEST_EMULATOR='sde64 -lnl --'.
# Usage: tests/test_sycl_q4mtp.sh <tiny set dir> <build dir>. Skips (77) without the set or the test binary.
set -eu
tiny=$1
build=$(cd "${2:-build}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
bin=$build/test_sycl_q4mtp
gguf=$tiny/gguf/tiny-q4k.gguf
ids=$tiny/oracle-q4k/p44.ids
if [ ! -f "$gguf" ] || [ ! -f "$ids" ] || [ ! -x "$bin" ]; then
    echo "no tiny Qwen4 set or no test_sycl_q4mtp: skipped"
    exit 77
fi
. "$here/isolate_config.sh"
rounds=${SLUICE_TEST_Q4MTP_ROUNDS:-12}
rc=0
${SLUICE_TEST_EMULATOR:-} "$bin" "$gguf" "$ids" "$rounds" 1 || rc=$?
[ "$rc" = 0 ] || { echo "q4mtp (whole vocabulary): rc $rc"; exit "$rc"; }
rc=0
SLUICE_Q4_MTP_VOCAB=${SLUICE_TEST_Q4MTP_VOCAB:-256} ${SLUICE_TEST_EMULATOR:-} "$bin" "$gguf" "$ids" "$rounds" 2 || rc=$?
[ "$rc" = 0 ] || { echo "q4mtp (reduced vocabulary): rc $rc"; exit "$rc"; }
echo "q4mtp: PASS"
