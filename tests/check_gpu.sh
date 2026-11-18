#!/bin/bash
# A SYCL build on a machine with the GPU must not pass ctest with every GPU test skipped. Runs the sycl_mem test
# (no model needed) the way a user runs sluice, with LD_LIBRARY_PATH unset, and fails if it finds no Level Zero GPU
# (exit 77), which is what a binary that cannot load libumf/libhwloc from its RPATH reports.
# On a machine without the GPU set SLUICE_TEST_ALLOW_NO_GPU=1: the check then reports the skip and exits 77.
# Usage: tests/check_gpu.sh path/to/test_sycl_mem
bin=$1
out=$(env -u LD_LIBRARY_PATH "$bin" 2>&1); rc=$?
echo "$out" | tail -5
if [ $rc -eq 0 ]; then echo "ok: a Level Zero GPU was found and sycl_mem passed"; exit 0; fi
if [ $rc -eq 77 ]; then
    if [ "${SLUICE_TEST_ALLOW_NO_GPU:-0}" = 1 ]; then echo "no GPU, accepted (SLUICE_TEST_ALLOW_NO_GPU=1): skipped"; exit 77; fi
    echo "FAIL: this SYCL build found no Level Zero GPU, so every GPU test would skip. If the machine has the GPU, the binary cannot load the oneAPI libraries (readelf -d: RPATH, NEEDED libumf/libhwloc); if it has none, set SLUICE_TEST_ALLOW_NO_GPU=1."
    exit 1
fi
echo "FAIL: sycl_mem exited $rc"; exit 1
