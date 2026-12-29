#!/bin/bash
# N1: the n-gram rows of the next prompt batch are read ahead (docs/dev/gpu-backend.md, "The n-gram layer"). The 1,314-token antirez prompt at -b 512 (three batches: 512, 512, 290) on the GPU
# with --stats, run twice:
#   on:  nothing set: the --stats line "n-gram      prompt read-ahead: 2 batches from the read-ahead, 0 dropped" (batches 2 and 3 take the rows that the worker read while the batch before
#        them ran; the first batch of a prompt is never read ahead);
#   off: SLUICE_PLE_AHEAD=0: "0 batches from the read-ahead, 0 dropped" (every ahead job ends used or dropped, so 0 and 0 means none ran).
# Both runs: the same generated text, and the same n-gram rows in the prompt (the "n-gram      prompt ... rows" line): the read-ahead changes when the rows are read, not which.
# Usage: tests/test_q4_gpu_ngram_ahead.sh <antirez .gguf> <build dir> <oracle dir>. Skips (77) without the model or the oracle's p1314.ids.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
here=$(cd "$(dirname "$0")" && pwd)
if [ ! -f "$model" ] || [ ! -f "$oracle/p1314.ids" ]; then
    echo "no antirez model or $oracle/p1314.ids: skipped"
    exit 77
fi
. "$here/isolate_config.sh"
work=$build/q4_ngram_ahead_work
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
fail() { echo "q4_gpu_antirez_ngram_ahead ($1): FAIL ($2)"; exit 1; }

# run NAME [ENV=VALUE...]: the text is $work/NAME.out, the log $work/NAME.log
run() {
    local name=$1
    shift
    local rc=0
    env -u SLUICE_PLE_AHEAD -u SLUICE_PLE_CPU "$@" "$build/sluice" -m "$model" --tokens "$oracle/p1314.ids" -n 8 --temp 0 --ignore-eos -b 512 -c 1400 --cache-mib 6144 --stats \
        > "$work/$name.out" 2> "$work/$name.log" || rc=$?
    if [ "$rc" != 0 ]; then tail -5 "$work/$name.log"; fail "$name" "rc $rc"; fi
    python3 -I "$here/check_gpu_forward.py" "$work/$name.log" > /dev/null || fail "$name" "not the GPU forward: $(python3 -I "$here/check_gpu_forward.py" "$work/$name.log")"
}

run on
run off SLUICE_PLE_AHEAD=0

want_on='n-gram      prompt read-ahead: 2 batches from the read-ahead, 0 dropped'
want_off='n-gram      prompt read-ahead: 0 batches from the read-ahead, 0 dropped'
grep -qxF "$want_on" "$work/on.log" || fail on "the line is not '$want_on' (it is: $(grep 'read-ahead' "$work/on.log" || echo none))"
echo "on: $want_on: ok"
grep -qxF "$want_off" "$work/off.log" || fail off "the line is not '$want_off' (it is: $(grep 'read-ahead' "$work/off.log" || echo none))"
echo "off (SLUICE_PLE_AHEAD=0): $want_off: ok"
grep -q '^  (n-gram wait) ' "$work/on.log" || fail on "no (n-gram wait) line"
cmp -s "$work/on.out" "$work/off.out" || fail text "the generated text differs with the read-ahead on and off"
echo "the generated text is the same: ok ($(wc -c < "$work/on.out") bytes)"
rows_on=$(grep -o '^n-gram      prompt [0-9]* rows' "$work/on.log" || true)
rows_off=$(grep -o '^n-gram      prompt [0-9]* rows' "$work/off.log" || true)
[ -n "$rows_on" ] && [ "$rows_on" = "$rows_off" ] || fail rows "the prompt's n-gram rows differ: on '$rows_on', off '$rows_off'"
echo "the same n-gram rows in the prompt: ok (${rows_on#n-gram      prompt })"

# NH: --prompt-cache store + restore + continue (kills mutant G3: wrong prompt-cache hint).
# Store the first 256 tokens (saves a checkpoint at 256); continuing with the 1,314-token prompt cuts at PROMPT_CACHE_INTERVAL (128):
# 256->384->512->640->768->896->1024->1152->1280->1313->1314, so batches 384..1280 (7 batches of 128 tokens) take their rows from the read-ahead.
head -n 256 "$oracle/p1314.ids" > "$work/p256.ids"
rc=0
env -u SLUICE_PLE_AHEAD -u SLUICE_PLE_CPU "$build/sluice" -m "$model" --prompt-cache "$work/pcache_seed" --tokens "$work/p256.ids" -n 1 --temp 0 --ignore-eos -b 512 -c 1400 --cache-mib 6144 --stats \
    > "$work/pc_store.out" 2> "$work/pc_store.log" || rc=$?
[ "$rc" = 0 ] || { tail -5 "$work/pc_store.log"; fail pc_store "rc $rc"; }
[ -f "$work/pcache_seed" ] || fail pc_store "no prompt cache file written"
python3 -I "$here/check_gpu_forward.py" "$work/pc_store.log" --no-generation > /dev/null || fail pc_store "not the GPU forward"

run_pc() {
    local name=$1
    shift
    cp -f "$work/pcache_seed" "$work/pcache_$name"
    local rc=0
    env -u SLUICE_PLE_AHEAD -u SLUICE_PLE_CPU "$@" "$build/sluice" -m "$model" --prompt-cache "$work/pcache_$name" --tokens "$oracle/p1314.ids" -n 8 --temp 0 --ignore-eos -b 512 -c 1400 --cache-mib 6144 --stats \
        > "$work/$name.out" 2> "$work/$name.log" || rc=$?
    [ "$rc" = 0 ] || { tail -5 "$work/$name.log"; fail "$name" "rc $rc"; }
    python3 -I "$here/check_gpu_forward.py" "$work/$name.log" > /dev/null || fail "$name" "not the GPU forward"
}
run_pc pc_on
run_pc pc_off SLUICE_PLE_AHEAD=0
pc_line=$(grep '^n-gram      prompt read-ahead:' "$work/pc_on.log" || true)
pc_used=$(sed -n 's/^n-gram      prompt read-ahead: \([0-9]*\) batches from the read-ahead, \([0-9]*\) dropped$/\1/p' <<<"$pc_line")
pc_drop=$(sed -n 's/^n-gram      prompt read-ahead: \([0-9]*\) batches from the read-ahead, \([0-9]*\) dropped$/\2/p' <<<"$pc_line")
[ -n "$pc_used" ] && [ "$pc_used" -ge 1 ] && [ "$pc_drop" = 0 ] || fail pc_on "expected >=1 from read-ahead and 0 dropped, got '${pc_line:-none}'"
echo "pc_on (--prompt-cache continue): $pc_line: ok"
grep -qxF "$want_off" "$work/pc_off.log" || fail pc_off "the line is not '$want_off' (it is: $(grep 'read-ahead' "$work/pc_off.log" || echo none))"
echo "pc_off (--prompt-cache continue, SLUICE_PLE_AHEAD=0): $want_off: ok"
cmp -s "$work/pc_on.out" "$work/pc_off.out" || fail pc_text "the generated text differs on prompt-cache continue (on vs off)"
cmp -s "$work/on.out" "$work/pc_on.out" || fail pc_match "the generated text differs between fresh and prompt-cache continue"
echo "prompt-cache continue text matches: ok"

clean_dumps "$build" "$work"
echo "q4_gpu_antirez_ngram_ahead: ok"
