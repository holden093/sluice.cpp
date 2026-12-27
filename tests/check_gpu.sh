#!/bin/bash
# A SYCL build on a machine with the GPU must not pass ctest with every GPU test skipped. Runs the sycl_mem test
# (no model needed) the way a user runs sluice, with LD_LIBRARY_PATH unset, and fails if it finds no Level Zero GPU
# (exit 77), which is what a binary that cannot load libumf/libhwloc from its RPATH reports.
# On a machine without the GPU set SLUICE_TEST_ALLOW_NO_GPU=1: the check then reports the skip and exits 77.
# Q4.10k-a (T7), KO-BF16-SWITCH W2: it also runs ldd on `sluice` (the 2nd argument, required) with LD_LIBRARY_PATH unset: no library may be "not found", and no libmkl_ library may be listed
# (sluice does not use oneMKL; docs/dev/build.md).
# Usage: tests/check_gpu.sh path/to/test_sycl_mem path/to/sluice
bin=$1
[ -n "$bin" ] && [ -x "$bin" ] || { echo "FAIL: test binary missing or not executable: ${bin:-<empty>} (usage: tests/check_gpu.sh path/to/test_sycl_mem path/to/sluice)"; exit 1; }
[ -n "${2:-}" ] || { echo "FAIL: no sluice binary given (usage: tests/check_gpu.sh path/to/test_sycl_mem path/to/sluice)"; exit 1; }
[ -f "$2" ] || { echo "FAIL: sluice binary does not exist: $2"; exit 1; }
out=$(env -u LD_LIBRARY_PATH "$bin" 2>&1); rc=$?
echo "$out" | tail -5
ldd_fail=0
l=$(env -u LD_LIBRARY_PATH ldd "$2" 2>&1)
nm=$(echo "$l" | grep -c 'libmkl_')
if echo "$l" | grep -q 'not found'; then echo "FAIL: ldd $2 without LD_LIBRARY_PATH has a library that is not found:"; echo "$l" | grep 'not found'; ldd_fail=1; fi
if [ "$nm" -ne 0 ]; then echo "FAIL: ldd $2 lists $nm libmkl_ libraries:"; echo "$l" | grep 'libmkl_'; ldd_fail=1; fi
[ $ldd_fail -eq 0 ] && echo "ok: ldd $(basename "$2") without LD_LIBRARY_PATH: every library found, no libmkl_ library"
if [ $ldd_fail -ne 0 ]; then exit 1; fi
if [ $rc -eq 0 ]; then echo "ok: a Level Zero GPU was found and sycl_mem passed"; exit 0; fi
if [ $rc -eq 77 ]; then
    if [ "${SLUICE_TEST_ALLOW_NO_GPU:-0}" = 1 ]; then
        reason=$(sed -n 's/^no Level Zero GPU (\(.*\)): skipped.*/\1/p' <<<"$out" | head -1)
        echo "no Level Zero GPU (${reason:-sycl_mem found none}): skipped (accepted: SLUICE_TEST_ALLOW_NO_GPU=1)"; exit 77
    fi
    echo "FAIL: this SYCL build found no Level Zero GPU, so every GPU test would skip. If the machine has the GPU, the binary cannot load the oneAPI libraries (readelf -d: RPATH, NEEDED libumf/libhwloc); if it has none, set SLUICE_TEST_ALLOW_NO_GPU=1."
    exit 1
fi
echo "FAIL: sycl_mem exited $rc"; exit 1
