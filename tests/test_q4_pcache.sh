#!/bin/bash
# Q4.6 (carried from Q4.5): the prompt cache of qwen4exp end to end. A prompt of 2,560 tokens (past the 2,051 where the indexer selects) is run with --prompt-cache; a second run of
# that prompt plus 100 more tokens resumes from the cache (the recurrent state with the n-gram conv history, the KV cells with their indexer keys, the pooled keys made again); its
# logits must be those of the same 2,660 tokens run without a cache, bit for bit. Two cases. The uncached run has the batches 5 x 512, then 100. The cache cuts a batch at every checkpoint
# and before the last token of a prompt, so the cached runs have others:
#   interval 128 (the default): the save has 19 x 128, 127 and 1; the resumed run has 99 and 1.
#   interval 512 (SLUICE_TEST_PCACHE_INTERVAL): the save has one more token, which differs from the full prompt's, so that its batches are 5 x 512, as in the uncached run, then 1; the
#   resumed run drops that token and has 99 and 1. Its 8 checkpoints (5 x 512, 2,659, 2,660, and 2,662 at the exit, after the 2 generated tokens) show the interval: with 128 there are more than the 16 that are kept.
# Usage: tests/test_q4_pcache.sh <model part 1 .gguf> <build dir> <oracle dir>. Skips (77) without the model or the oracle.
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
work=$build/q4_pcache_work
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
head -2560 "$oracle/p8k.ids" > "$work/p1.ids"
head -2660 "$oracle/p8k.ids" > "$work/p2.ids"
{ cat "$work/p1.ids"; [ "$(sed -n 2561p "$work/p2.ids")" = 100 ] && echo 101 || echo 100; } > "$work/p1x.ids"
run() { # ids dump [extra flags]
    local ids=$1 dump=$2
    shift 2
    "$build/sluice" -m "$model" --cpu --tokens "$ids" -n 2 --temp 0 --ignore-eos --draft-max 0 -b 512 -c 4096 --cache-mib 12288 --dump-logits "$dump" "$@"
}
run "$work/p2.ids" "$work/l2.logits" > "$work/run3.log" 2>&1
check() { # name, ids of the save, checkpoints after the resumed run
    local pc=$work/pc$1.bin got
    run "$2" "$work/l1$1.logits" --prompt-cache "$pc" > "$work/run1$1.log" 2>&1
    [ -s "$pc" ] || { echo "q4_pcache: interval $1: the first run wrote no cache"; exit 1; }
    run "$work/p2.ids" "$work/l2c$1.logits" --prompt-cache "$pc" --stats > "$work/run2$1.log" 2>&1
    got=$(grep "^prompt cache reused" "$work/run2$1.log" || true)
    echo "interval $1: $got"
    [[ $got == "prompt cache reused 2560 of 2660 tokens,"*", $3 checkpoints" ]] || { echo "q4_pcache: interval $1: expected 2560 of 2660 tokens reused and $3 checkpoints"; exit 1; }
    cmp "$work/l2c$1.logits" "$work/l2.logits" || { echo "q4_pcache: interval $1: the logits after a resumed prompt differ from those of a run without the cache"; exit 1; }
}
unset SLUICE_TEST_PCACHE_INTERVAL
check 128 "$work/p1.ids" 16
export SLUICE_TEST_PCACHE_INTERVAL=512
check 512 "$work/p1x.ids" 8
unset SLUICE_TEST_PCACHE_INTERVAL
clean_dumps "$build" "$work"
echo "q4_pcache: PASS (a prompt of 2,660 tokens resumed from the cache of its first 2,560 gives the logits of the uncached run, bit for bit, with checkpoints every 128 and every 512 tokens)"
