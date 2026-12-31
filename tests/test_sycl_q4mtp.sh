#!/bin/bash
# Q4.9f-c-draft: the MTP head on the GPU backend against the CPU head on the tiny Qwen4, on the OpenCL CPU device (see tests/test_sycl_q4mtp.cpp). Two runs: the whole vocabulary, then the reduced one (SLUICE_Q4_MTP_VOCAB).
# The CPU side needs AVX-VNNI-INT8, so on a machine without it the whole process runs under Intel SDE: SLUICE_TEST_EMULATOR='sde64 -lnl --'.
# Requires a tiny .sluice v1 qwen4exp fixture with XE2_* routed experts (legacy tiny-q4k.gguf was retired, and tiny-bf16.gguf is CPU-only for 3-part gated MoE).
# Usage: tests/test_sycl_q4mtp.sh <tiny set dir> <build dir>. Skips (77) without the fixture or the test binary.
set -eu
tiny=$1
build=$(cd "${2:-build}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
bin=$build/test_sycl_q4mtp
model=${SLUICE_TEST_TINY_QWEN4_SLUICE:-$tiny/tiny-xe2.sluice}
ids=${SLUICE_TEST_TINY_QWEN4_IDS:-$tiny/oracle/p44.ids}
if [ ! -x "$bin" ]; then
    echo "no test_sycl_q4mtp binary: skipped"
    exit 77
fi
if [ ! -f "$model" ] || [ ! -f "$ids" ]; then
    echo "missing tiny .sluice XE2 qwen4exp fixture ($model) or token ids ($ids); GPU MTP requires XE2_* routed experts: skipped"
    exit 77
fi
. "$here/isolate_config.sh"
rounds=${SLUICE_TEST_Q4MTP_ROUNDS:-12}
rc=0
${SLUICE_TEST_EMULATOR:-} "$bin" "$model" "$ids" "$rounds" 1 || rc=$?
[ "$rc" = 0 ] || { echo "q4mtp (whole vocabulary): rc $rc"; exit "$rc"; }
rc=0
SLUICE_Q4_MTP_VOCAB=${SLUICE_TEST_Q4MTP_VOCAB:-256} ${SLUICE_TEST_EMULATOR:-} "$bin" "$model" "$ids" "$rounds" 2 || rc=$?
[ "$rc" = 0 ] || { echo "q4mtp (reduced vocabulary): rc $rc"; exit "$rc"; }
echo "q4mtp: PASS"
