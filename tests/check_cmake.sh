#!/bin/bash
# Y6 check (configure only, no build): a plain configure selects SYCL, and a missing oneAPI stops cmake with a message that
# names -DSLUICE_SYCL=OFF instead of building something else; and (Q4.10k-a) the three oneMKL cases at the end. Usage: tests/check_cmake.sh [repo] [scratch dir]
repo=${1:-$(cd "$(dirname "$0")/.." && pwd)}
scratch=${2:-$repo/build/check_cmake}
scratch=$(realpath -m "$scratch")
rm -rf "$scratch"; mkdir -p "$scratch"
fail=0
cmake -S "$repo" -B "$scratch/default" > "$scratch/default.log" 2>&1
if ! grep -q '^SLUICE_SYCL:BOOL=ON' "$scratch/default/CMakeCache.txt" 2>/dev/null; then
    echo "FAIL: a plain configure does not select SYCL"; fail=1
else echo "ok: a plain configure selects SYCL"; fi
# oneAPI hidden: no icpx on PATH, no oneAPI root, no environment root.
env -i PATH=/usr/bin:/usr/local/bin HOME="$HOME" cmake -S "$repo" -B "$scratch/missing" -DSLUICE_ONEAPI_ROOT=/nonexistent/oneapi > "$scratch/missing.log" 2>&1
rc=$?
if [ $rc -eq 0 ] || ! grep -q 'SLUICE_SYCL=OFF' "$scratch/missing.log"; then
    echo "FAIL: a missing oneAPI does not stop cmake with the -DSLUICE_SYCL=OFF message (exit $rc)"; fail=1
else echo "ok: a missing oneAPI stops cmake and names -DSLUICE_SYCL=OFF"; fi
# CPU-only configure works without any oneAPI.
env -i PATH=/usr/bin:/usr/local/bin HOME="$HOME" cmake -S "$repo" -B "$scratch/cpu" -DSLUICE_SYCL=OFF -DSLUICE_ONEAPI_ROOT=/nonexistent/oneapi > "$scratch/cpu.log" 2>&1 \
    || { echo "FAIL: -DSLUICE_SYCL=OFF does not configure"; fail=1; }
# Q4.10k-a (T6): oneMKL is optional. With oneMKL installed, the default configure selects it; -DSLUICE_ONEMKL=OFF does not; an empty -DSLUICE_MKL_ROOT configures (never fails) without it and says what was searched.
if ls /opt/intel/oneapi/mkl/*/include/oneapi/mkl/blas.hpp > /dev/null 2>&1; then
    if grep -q 'sluice oneMKL: BF16 GEMM on' "$scratch/default.log" && grep -q '^SLUICE_ONEMKL:BOOL=ON' "$scratch/default/CMakeCache.txt"; then echo "ok: the default configure selects oneMKL"
    else echo "FAIL: the default configure does not select oneMKL although it is installed"; fail=1; fi
fi
cmake -S "$repo" -B "$scratch/nomkl" -DSLUICE_ONEMKL=OFF > "$scratch/nomkl.log" 2>&1 \
    && grep -q 'sluice oneMKL: off' "$scratch/nomkl.log" && ! grep -q 'BF16 GEMM on' "$scratch/nomkl.log" \
    && echo "ok: -DSLUICE_ONEMKL=OFF configures without oneMKL" || { echo "FAIL: -DSLUICE_ONEMKL=OFF does not configure without oneMKL"; fail=1; }
mkdir -p "$scratch/empty-mkl-root"
cmake -S "$repo" -B "$scratch/emptymkl" -DSLUICE_MKL_ROOT="$scratch/empty-mkl-root" > "$scratch/emptymkl.log" 2>&1 \
    && grep -q 'sluice oneMKL: not found' "$scratch/emptymkl.log" && grep -q "searched $scratch/empty-mkl-root" "$scratch/emptymkl.log" && ! grep -q 'BF16 GEMM on' "$scratch/emptymkl.log" \
    && echo "ok: an empty -DSLUICE_MKL_ROOT configures without oneMKL and names what was searched" || { echo "FAIL: an empty -DSLUICE_MKL_ROOT does not configure without oneMKL, or does not say what was searched"; fail=1; }
exit $fail
