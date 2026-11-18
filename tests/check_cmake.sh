#!/bin/bash
# Y6 check (configure only, no build): a plain configure selects SYCL, and a missing oneAPI stops cmake with a message that
# names -DSLUICE_SYCL=OFF instead of building something else. Usage: tests/check_cmake.sh [repo] [scratch dir]
repo=${1:-$(cd "$(dirname "$0")/.." && pwd)}
scratch=${2:-$repo/build/check_cmake}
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
exit $fail
