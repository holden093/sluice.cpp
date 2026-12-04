#!/bin/bash
# E5.4: background growth of the expert cache (--grow-background, on by default in --tui and -i): the cache starts small (VmLck a few GiB below the full size), grows in the
# background with no input, a held growth begins at the first key and the turn waits for it (no piece imported inside a forward), the answers are byte-identical to a
# fixed-size run (tui_grow, --tui under a pty); with the governor the growth stops at its budget (repl_grow_gov, the -i test path); a die() while the growth is in flight
# ends with its message and exit 1 (grow_die), also when a thread holds the cache lock for good (grow_die_lock: the exit gives up after 3 s); the hot-list preload fills the cache
# before the first prompt (repl_preload) or while nobody types and pauses for a turn (tui_preload), answers identical. gov_no_import (E5 fix): with the default governor and no preload no piece is made
# inside a forward (the third pool and a release during the start included).
# Usage: tests/test_grow_pty.sh model.gguf [build dir]
set -u
model=$(readlink -f "${1:?usage: tests/test_grow_pty.sh model.gguf [build dir]}")
build=$(readlink -f "${2:-build}")
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$build/grow_pty
rm -rf "$out"
mkdir -p "$out"
fail=0
for sc in tui_grow repl_grow_gov grow_die grow_die_lock default_gov gov_no_import repl_preload tui_preload; do
    python3 -I "$here/pty_drive.py" "$sc" "$build/sluice" "$model" "$out" | tee "$out/$sc.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || fail=1
done
exit $fail
