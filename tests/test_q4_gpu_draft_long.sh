#!/bin/bash
# LP-B3: drafting past the GPU's dense reach (2,051 tokens of context), on a real Qwen4 file with an MTP head, on the GPU (the sparse selection and list attention on):
#   (a) a prompt of 2,030 tokens and 48 generated: the context crosses 2,051 during the generation, so a verify batch straddles the limit (dense tokens and sparse tokens in one batch);
#   (b) the 8,192-token prompt and 48 generated tokens: every verify batch is sparse.
# Each case runs undrafted (--draft-max 0) and at depth 1 (the default, named here): the greedy text must be byte-identical (the verify batch of a draft gives the same tokens as plain decodes),
# the drafted run must have drafted (its --stats say so), and both must be the GPU's (tests/check_gpu_forward.py) with the sparse attention on the device.
# Usage: tests/test_q4_gpu_draft_long.sh <model part 1 .gguf> <build dir> <oracle dir>. Skips (77) without the model or the oracle's p8k.ids.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
here=$(cd "$(dirname "$0")" && pwd)
if [ ! -f "$model" ] || [ ! -f "$oracle/p8k.ids" ]; then
    echo "no Qwen4 model or $oracle/p8k.ids: skipped"
    exit 77
fi
. "$here/isolate_config.sh"
work=$build/q4_gpu_draft_long_work$(basename "$oracle" | sed 's/^oracle//')
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
tr -s ' \n' '\n\n' < "$oracle/p8k.ids" | head -2030 > "$work/p2030.ids"
cp "$oracle/p8k.ids" "$work/p8192.ids"
run() { # name ids ctx depth
    "$build/sluice" -m "$model" --tokens "$work/$2.ids" -n 48 --temp 0 --ignore-eos --draft-max "$4" -b 512 -c "$3" --cache-mib 4096 --stats > "$work/$1.out" 2> "$work/$1.err" \
        || { tail -5 "$work/$1.err"; echo "q4_gpu_draft_long: FAIL (sluice $1)"; exit 1; }
}
for c in "p2030 2200" "p8192 8300"; do
    set -- $c
    run "$1-plain" "$1" "$2" 0
    run "$1-draft" "$1" "$2" 1
    cmp -s "$work/$1-plain.out" "$work/$1-draft.out" || { echo "q4_gpu_draft_long: FAIL ($1: the drafted text differs from the undrafted one)"; exit 1; }
    [ -s "$work/$1-plain.out" ] || { echo "q4_gpu_draft_long: FAIL ($1: no text)"; exit 1; }
    d=$(sed -n 's/^draft  *\([0-9]*\) drafted.*/\1/p' "$work/$1-draft.err" | head -1)
    [ -n "$d" ] && [ "$d" -gt 0 ] || { echo "q4_gpu_draft_long: FAIL ($1: the depth-1 run drafted nothing)"; exit 1; }
    ! grep -qE "^draft +[0-9]+ drafted" "$work/$1-plain.err" || { echo "q4_gpu_draft_long: FAIL ($1: --draft-max 0 still drafts)"; exit 1; }
    for r in plain draft; do
        grep -q "sparse attention on the device" "$work/$1-$r.err" || { echo "q4_gpu_draft_long: FAIL ($1 $r: the sparse attention is not on)"; exit 1; }
        python3 -I "$here/check_gpu_forward.py" "$work/$1-$r.err" > /dev/null || { echo "q4_gpu_draft_long: FAIL ($1 $r: not the GPU forward)"; exit 1; }
    done
    echo "q4_gpu_draft_long ($1): drafted $d, text identical ($(wc -c < "$work/$1-plain.out") bytes)"
done
clean_dumps "$build" "$work"
echo "q4_gpu_draft_long: PASS"
