#!/bin/bash
# Y6 check (configure only, no build): a plain configure selects SYCL, and a missing oneAPI stops cmake with a message that
# names -DSLUICE_SYCL=OFF instead of building something else; and (KO-BF16-SWITCH W2) that neither the default configure nor the build files have oneMKL left. Usage: tests/check_cmake.sh [repo] [scratch dir]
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
# KO-BF16-SWITCH W2: sluice does not use oneMKL. The default configure prints no line that names it (oneMKL or mkl, in any case), and no line of its
# whole cache holds mkl in any case (a search for oneMKL leaves its result there, whatever the variable's name).
if [ ! -f "$scratch/default/CMakeCache.txt" ]; then echo "FAIL: the default configure wrote no cache"; fail=1
elif grep -i -e 'onemkl' -e 'mkl' "$scratch/default.log"; then echo "FAIL: the default configure prints the lines above, which name oneMKL or mkl"; fail=1
elif grep -n -i 'mkl' "$scratch/default/CMakeCache.txt"; then echo "FAIL: the cache of the default configure has the lines above, which hold mkl"; fail=1
else echo "ok: the default configure names no oneMKL or mkl, and no line of its cache holds mkl"; fi
# The build files themselves: no mkl in any case in CMakeLists.txt or in any file under cmake/ (a search with NO_CACHE leaves no trace in the cache).
src_hits=$(grep -n -i -r 'mkl' "$repo/CMakeLists.txt" "$repo/cmake"); rc=$?
if [ $rc -eq 0 ]; then echo "$src_hits"; echo "FAIL: the build files have the lines above, which hold mkl"; fail=1
elif [ $rc -ne 1 ]; then echo "FAIL: grep could not read $repo/CMakeLists.txt or $repo/cmake (exit $rc)"; fail=1
else echo "ok: CMakeLists.txt and cmake/ hold no mkl"; fi
exit $fail
