#!/bin/bash
# Q4.7: drafting with the qwen4exp MTP head changes nothing in the output. Greedy generation with --draft-max 0, 1, 2 and 4 gives the same text, byte for byte, on the 37-token
# prompt (64 tokens) and on a prompt of 2,300 tokens (48 tokens: past the 2,051 where the indexer selects blocks, so the rollback of its cache, of the n-gram history and of the
# DeltaNet states of the main model is exercised by every rejected draft). The acceptance of each setting is printed.
# Usage: tests/test_q4_draft.sh <model part 1 .gguf> <build dir> <oracle dir>. Skips (77) without the model or the oracle.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
here=$(cd "$(dirname "$0")" && pwd)
if [ ! -f "$model" ] || [ ! -f "$oracle/p8k.ids" ]; then
    echo "no Qwen4 model or recorded oracle ($oracle): skipped"
    exit 77
fi
. "$here/isolate_config.sh"
work=$build/q4_draft_work
rm -rf "$work"
mkdir -p "$work"
head -2300 "$oracle/p8k.ids" > "$work/p2300.ids" || { echo "q4_draft: cannot write the 2,300-token prompt to $work"; exit 1; }
run() { # name ids n draft
    "$build/sluice" -m "$model" --cpu --tokens "$2" -n "$3" --temp 0 --ignore-eos --draft-max "$4" -b 512 -c 4096 --cache-mib 12288 --stats > "$work/$1.out" 2> "$work/$1.err" || {
        echo "q4_draft: sluice failed with status $? (run $1, --draft-max $4): $(tail -n 3 "$work/$1.err")"
        exit 1
    }
}
for d in 0 1 2 4; do
    run "s$d" "$oracle/p37.ids" 64 $d
    run "l$d" "$work/p2300.ids" 48 $d
done
for k in s l; do
    for d in 1 2 4; do
        cmp -s "$work/${k}0.out" "$work/$k$d.out" || { echo "q4_draft: --draft-max $d changed the output (prompt $k)"; exit 1; }
    done
done
for k in s l; do for d in 1 2 4; do echo "prompt $k, --draft-max $d: $(grep '^draft ' "$work/$k$d.err" | cut -c1-110)"; done; done
grep -q "^draft " "$work/s1.err" && grep -q "^draft " "$work/l2.err" || { echo "q4_draft: no draft statistics"; exit 1; }
echo "q4_draft: PASS (the same output with --draft-max 0, 1, 2 and 4, on 37 and 2,300 tokens)"
