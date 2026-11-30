#!/bin/bash
# E5.5 round 2: the default governor in a 12 GiB systemd scope (the memory.max of its cgroup is the memory it has): five turns, no OOM kill, the process memory and the scope's
# memory.peak stay under the limit (cgroup_gov in tests/pty_drive.py). Skips (passes with a message) where systemd-run --user is not available.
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
exit "${PIPESTATUS[0]}"
