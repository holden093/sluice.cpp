#!/bin/bash
# Q4.9f-b: tests/test_q4_rollback.c on Qwen4 tiny (the rollback of every state of qwen4exp: the checkpoint hash after a rolled-back batch, the same logits again, no trace of rejected
# tokens: the DeltaNet and conv states, the n-gram history, the KV cells with the indexer keys), after 480 tokens (the indexer selects blocks from the 36th: 444 sparse positions before
# the batches). Usage: tests/test_q4_rollback_tiny.sh <tiny dir> <build dir>. Skips (77) without the set; SLUICE_TEST_EMULATOR runs it under Intel SDE.
set -eu
tiny=${1:-}
build=$(cd "${2:-build}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
if [ -z "$tiny" ] || [ ! -f "$tiny/SHA256SUMS" ] || [ ! -f "$tiny/gguf/tiny-q4k.gguf" ]; then
    echo "no tiny Qwen4 set ($tiny; tools/tiny/make_tiny.sh makes it): skipped"
    exit 77
fi
tiny=$(cd "$tiny" && pwd)
. "$here/isolate_config.sh"
prog=("$build/test_q4_rollback")
if [ -n "${SLUICE_TEST_EMULATOR:-}" ]; then read -r -a emu <<< "$SLUICE_TEST_EMULATOR"; prog=("${emu[@]}" "$build/test_q4_rollback"); fi
for f in q4k q8; do
    out=$("${prog[@]}" "$tiny/gguf/tiny-$f.gguf" "$tiny/oracle" x20.ids 480) || { echo "$out" | tail -5; echo "q4_rollback_tiny ($f): FAIL"; exit 1; }
    echo "$f: $out" | tail -1
done
echo "q4_rollback_tiny: PASS"
