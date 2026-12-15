#!/bin/bash
# Q4.6 (carried from Q4.5): the prompt cache of qwen4exp end to end. A prompt of 2,560 tokens (past the 2,051 where the indexer selects) is run with --prompt-cache; a second run of
# that prompt plus 100 more tokens resumes from the cache (the recurrent state with the n-gram conv history, the KV cells with their indexer keys, the pooled keys made again); its
# logits must be those of the same 2,660 tokens run without a cache (the batches are the same: 5 x 512, then 100), bit for bit.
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
run() { # ids dump [extra flags]
    local ids=$1 dump=$2
    shift 2
    "$build/sluice" -m "$model" --cpu --tokens "$ids" -n 2 --temp 0 --ignore-eos --draft-max 0 -b 512 -c 4096 --cache-mib 12288 --dump-logits "$dump" "$@"
}
run "$work/p1.ids" "$work/l1.logits" --prompt-cache "$work/pc.bin" > "$work/run1.log" 2>&1
[ -s "$work/pc.bin" ] || { echo "q4_pcache: the first run wrote no cache"; exit 1; }
run "$work/p2.ids" "$work/l2c.logits" --prompt-cache "$work/pc.bin" --stats > "$work/run2.log" 2>&1
run "$work/p2.ids" "$work/l2.logits" > "$work/run3.log" 2>&1
grep -E "prompt cache|reused|resum" "$work/run2.log" | head -3 || true
cmp "$work/l2c.logits" "$work/l2.logits" || { echo "q4_pcache: the logits after a resumed prompt differ from those of a run without the cache"; exit 1; }
clean_dumps "$build" "$work"
echo "q4_pcache: PASS (a prompt of 2,660 tokens resumed from the cache of its first 2,560 gives the logits of the uncached run, bit for bit)"
