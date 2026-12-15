#!/bin/bash
# Q4.10e: the expert read-ahead of the qwen4exp GPU prompt path (docs/dev/gpu-backend.md, "Expert read-ahead on the qwen4exp path"), on a real file with the 1,314-token prompt, the default batch
# and --stats on every run (the GPU path, no --cpu):
#   (a) on: the prompt reads experts ahead: `prefetch N experts` with N above a floor (more than MIN_LAYERS layers' worth of experts: a pump that reads only the layer already acquired, or only
#       before the first layer, stays below it) `used` above half that and used/N >= 0.70 (a pump that reads the layer already acquired, or the wrong layers, reads experts that no later layer uses), and the prompt's hit rate >= 90%; tests/check_gpu_forward.py confirms the GPU did the work; the run is repeated and N is the same (deterministic);
#   (b) off (SLUICE_SYCL_NO_PREFETCH=1): N = 0 and no batch with the per-layer quota;
#   (c) bit-identity: the logits of every step (--dump-logits) and the generated text of (a) and (b) are byte-identical, and so are those of an on/off pair at a small cache (--cache-mib 2048, a smaller
#       read-ahead depth);
#   (d) generation issues no read-ahead: the same prompt with -n 16 has the same N as (a), and the quota ran in exactly the batches at or above the threshold (1: the prompt), not 1 + generated tokens;
#   (f) SLUICE_Q4_PREFETCH_MIN is refused when it is not a whole number of at least 2 (0, negative, text, overflow, 1), so that no decode batch can read ahead;
#   (e) the threshold: SLUICE_Q4_PREFETCH_MIN=2000 gives N = 0 for the 1,314-token batch.
# Usage: tests/test_q4_gpu_prefetch.sh <model part 1 .gguf> <build dir> <oracle dir>. Skips (77) without the model or the oracle's p1314.ids.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
here=$(cd "$(dirname "$0")" && pwd)
if [ ! -f "$model" ] || [ ! -f "$oracle/p1314.ids" ]; then
    echo "no Qwen4 model or $oracle/p1314.ids: skipped"
    exit 77
fi
. "$here/isolate_config.sh"
tag=$(basename "$oracle" | sed 's/^oracle//')
work=$build/q4_gpu_prefetch_work$tag
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
MIN_LAYERS=${Q4_PREFETCH_MIN_LAYERS:-8} # N must exceed this many layers' worth (256 experts each) of experts read ahead

# run NAME CACHE_MIB N_GEN [ENV=VALUE...]: one run; the log is $work/NAME.log, the logits $work/NAME.logits, the generated text $work/NAME.out
run() {
    local name=$1 cache=$2 ngen=$3
    shift 3
    local rc=0
    env "$@" "$build/sluice" -m "$model" --tokens "$oracle/p1314.ids" -n "$ngen" --temp 0 --ignore-eos --draft-max 0 -c 1500 --cache-mib "$cache" --stats --dump-logits "$work/$name.logits" \
        > "$work/$name.out" 2> "$work/$name.log" || rc=$?
    if [ "$rc" != 0 ]; then tail -5 "$work/$name.log"; echo "q4_gpu_prefetch ($name): FAIL (rc $rc)"; exit 1; fi
}
nexp() { awk '/^prefetch /{print $2}' "$work/$1.log"; }
nused() { awk '/^prefetch /{print $8}' "$work/$1.log"; }
nquota() { grep -o 'quota in [0-9]* batches' "$work/$1.log" | awk '{s += $3} END {print s + 0}'; }
fail() { echo "q4_gpu_prefetch ($1): FAIL ($2)"; exit 1; }

run on 6144 4 NOP=1
run on2 6144 4 NOP=1
run off 6144 4 SLUICE_SYCL_NO_PREFETCH=1
run on_small 2048 4 NOP=1
run off_small 2048 4 SLUICE_SYCL_NO_PREFETCH=1
run on16 6144 16 NOP=1
run thr 6144 4 SLUICE_Q4_PREFETCH_MIN=2000

# (a)
N=$(nexp on); U=$(nused on)
[ -n "$N" ] && [ "$N" -gt $((MIN_LAYERS * 256)) ] || fail a "prefetch N=$N, expected more than $((MIN_LAYERS * 256)) experts read ahead"
[ -n "$U" ] && [ "$U" -gt $((MIN_LAYERS * 128)) ] || fail a "used=$U, expected more than $((MIN_LAYERS * 128)) read-ahead experts used (a pump that reads the wrong layers reads experts that no layer uses)"
python3 -I "$here/check_gpu_forward.py" "$work/on.log" || fail a "not the GPU forward"
# the layers read ahead are the ones the prompt then acquires: the prompt's hit rate (cold cache, the read-ahead's reads count as hits) is 99.9% when they are, and 29.0% when the pump reads
# the layers in reverse order (measured: Q4.10e round 2, numbers.md); used / N is 0.80 against 0.44. The floors, 90% and 0.70, sit between the two with a margin to the correct build of 9.9 points of hit rate and 0.10 of used/N.
HIT=$(awk '/^prompt +hit rate/{gsub("[%,]","",$4); print $4}' "$work/on.log")
[ -n "$HIT" ] && awk -v h="$HIT" 'BEGIN{exit !(h >= 90.0)}' || fail a "prompt hit rate ${HIT:-none}%, expected at least 90% (the read-ahead reads layers the prompt does not acquire next)"
[ $((U * 10)) -ge $((N * 7)) ] || fail a "used/N = $U/$N, expected at least 0.70 (the read-ahead reads layers the prompt does not use)"
[ "$(nexp on2)" = "$N" ] || fail a "N is not deterministic: $N then $(nexp on2)"
# (b)
[ "$(nexp off)" = 0 ] || fail b "prefetch N=$(nexp off) with SLUICE_SYCL_NO_PREFETCH=1"
[ "$(nquota off)" = 0 ] || fail b "quota in $(nquota off) batches with SLUICE_SYCL_NO_PREFETCH=1"
[ "$(nexp off_small)" = 0 ] || fail b "prefetch N=$(nexp off_small) with SLUICE_SYCL_NO_PREFETCH=1 at 2048 MiB"
# (c)
cmp "$work/on.logits" "$work/off.logits" || fail c "the logits differ, on against off"
cmp "$work/on.out" "$work/off.out" || fail c "the generated text differs, on against off"
cmp "$work/on_small.logits" "$work/off_small.logits" || fail c "the logits differ, on against off at 2048 MiB"
cmp "$work/on_small.out" "$work/off_small.out" || fail c "the generated text differs, on against off at 2048 MiB"
[ "$(nexp on_small)" -gt 0 ] || fail c "no read-ahead at 2048 MiB: the pair does not test the smaller depth"
# (d)
[ "$(nexp on16)" = "$N" ] || fail d "prefetch N=$(nexp on16) with -n 16, $N with -n 4: the generation reads ahead"
[ "$(nquota on16)" = 1 ] || fail d "quota in $(nquota on16) batches, expected 1 (the prompt batch)"
[ "$(nquota on)" = 1 ] || fail d "quota in $(nquota on) batches (-n 4), expected 1"
# (f) SLUICE_Q4_PREFETCH_MIN is validated: a value that is not a whole number of at least 2 (0, negative, text, overflow, 1) is refused before the prompt, so no batch of one token reads ahead
for v in 0 -5 abc 12x 99999999999 1 ""; do
    rc=0
    env SLUICE_Q4_PREFETCH_MIN="$v" "$build/sluice" -m "$model" --tokens "$oracle/p1314.ids" -n 1 --temp 0 --draft-max 0 -c 1500 --cache-mib 6144 --stats > "$work/f.out" 2> "$work/f.log" || rc=$?
    if [ "$rc" = 0 ] || ! grep -q "SLUICE_Q4_PREFETCH_MIN" "$work/f.log" || grep -q "^prompt " "$work/f.log"; then tail -3 "$work/f.log"; fail f "SLUICE_Q4_PREFETCH_MIN='$v' was not refused (rc $rc)"; fi
done
# (e)
[ "$(nexp thr)" = 0 ] || fail e "prefetch N=$(nexp thr) with SLUICE_Q4_PREFETCH_MIN=2000"
clean_dumps "$build" "$work"
echo "q4_gpu_prefetch: PASS (N=$N experts read ahead, $U used)"
