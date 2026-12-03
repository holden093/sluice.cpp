#!/bin/bash
# E5.5 round 2: the default governor in a 12 GiB systemd scope (the memory.max of its cgroup is the memory it has): five turns, no OOM kill, the process memory and the scope's
# memory.peak stay under the limit (cgroup_gov in tests/pty_drive.py). Skips (passes with a message) where systemd-run --user is not available.
# Then (cgroup_target) --mem-target-gib 16 in a 16 GiB scope: capped to 75% with one warning, not OOM-killed, memory.peak under the limit.
# Usage: tests/test_governor_cgroup.sh model.gguf [build dir]
set -u
model=$(readlink -f "${1:?usage: tests/test_governor_cgroup.sh model.gguf [build dir]}")
build=$(readlink -f "${2:-build}")
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$build/governor_cgroup
rm -rf "$out"
mkdir -p "$out"
if ! systemd-run --user --scope -q true 2>/dev/null; then echo "cgroup_gov: SKIP (systemd-run --user is not available)"; exit 0; fi
cd "$here/.." || exit 1
unit=sluice-cgtest-$$
systemd-run --user --scope -q --unit="$unit" -p MemoryMax=12G -p MemorySwapMax=0 timeout 1200 python3 -I "$here/pty_drive.py" cgroup_gov "$build/sluice" "$model" "$out" | tee "$out/cgroup_gov.log"
rc1=${PIPESTATUS[0]}
# E5.7 round 2: an explicit --mem-target-gib as large as the cgroup (16 GiB in a 16 GiB scope): capped to 75% with a warning, not OOM-killed
systemd-run --user --scope -q --unit="$unit-t" -p MemoryMax=16G -p MemorySwapMax=0 timeout 1500 python3 -I "$here/pty_drive.py" cgroup_target "$build/sluice" "$model" "$out" | tee "$out/cgroup_target.log"
rc2=${PIPESTATUS[0]}
# 77 = a scenario could not find the cgroup directory and said SKIPPED: ctest shows the test as skipped (SKIP_RETURN_CODE), not as passed
[ "$rc1" -eq 0 ] || [ "$rc1" -eq 77 ] || exit 1
[ "$rc2" -eq 0 ] || [ "$rc2" -eq 77 ] || exit 1
[ "$rc1" -eq 77 ] || [ "$rc2" -eq 77 ] && exit 77
exit 0
