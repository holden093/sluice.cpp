#!/bin/bash
# E5.2: idle release of the expert cache with the model: --idle-release 2 and a 4096 MiB cache; after 2 s without input VmLck (the kernel's number) drops by
# more than 3000 MiB, the first key of the next message regrows the cache, the second answer is byte-identical to a run without release, VmLck is back, and no piece
# is imported inside a forward. Under a pseudo-terminal in --tui (tui_idle) and in the -i test path with piped input and a pause (repl_idle).
# Usage: tests/test_idle_pty.sh model.gguf [build dir]
set -u
model=$(readlink -f "${1:?usage: tests/test_idle_pty.sh model.gguf [build dir]}")
build=$(readlink -f "${2:-build}")
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$build/idle_pty
rm -rf "$out"
mkdir -p "$out"
fail=0
for sc in tui_idle repl_idle repl_idle_gov; do
    python3 -I "$here/pty_drive.py" "$sc" "$build/sluice" "$model" "$out" | tee "$out/$sc.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || fail=1
done
exit $fail
