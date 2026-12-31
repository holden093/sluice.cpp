#!/bin/bash
# Q4.9f-a: the GPU rollback points of qwen4exp, functionally (see tests/test_sycl_q4snap.cpp): the CPU side first (the tiny model's files need AVX-VNNI-INT8: on a machine without it run
# `SLUICE_TEST_EMULATOR='sde64 -lnl --' ctest ...`), then the kernels, natively, on the device the test chooses (the Level Zero GPU when present; the OpenCL CPU device in a JIT build or with
# SLUICE_TEST_Q4SNAP_DEVICE=opencl_cpu) against what the CPU wrote.
# Usage: tests/test_sycl_q4snap.sh <tiny set dir> <build dir>. Skips (77) without the set or the test binary, and (with the reason printed) when no usable device exists or the binary has no code for it.
set -eu
tiny=$1
build=$(cd "${2:-build}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
bin=$build/test_sycl_q4snap
gguf=$tiny/gguf/tiny-bf16.gguf
if [ ! -f "$gguf" ] || [ ! -x "$bin" ]; then
    echo "no tiny Qwen4 tiny-bf16.gguf ($tiny) or no test_sycl_q4snap: skipped"
    exit 77
fi
. "$here/isolate_config.sh"
work=$build/q4_snap_work
mkdir -p "$work"
trials=${SLUICE_TEST_Q4SNAP_TRIALS:-400}
rc=0
${SLUICE_TEST_EMULATOR:-} "$bin" dump "$gguf" "$work/dump.bin" "$trials" 1 > "$work/dump.log" 2>&1 || rc=$?
if [ "$rc" != 0 ]; then tail -5 "$work/dump.log"; echo "q4snap: the CPU side failed (rc $rc)"; exit 1; fi
rc=0
"$bin" check "$work/dump.bin" > "$work/check.log" 2>&1 || rc=$?
cat "$work/check.log"
if [ "$rc" = 77 ]; then echo "q4snap: SKIPPED (the kernels cannot run here: see above)"; exit 77; fi
if [ "$rc" != 0 ]; then echo "q4snap: FAIL (rc $rc)"; exit 1; fi
echo "q4snap: PASS"
