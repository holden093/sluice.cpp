#!/bin/bash
# Q4.9f round 2: Qwen4 drafts at depth 1 by default (profiles/qwen4exp.profile draft_max = 1), on the GPU and on the CPU. On the tiny Qwen4 (tiny-bf16): a run with no flag counts drafts in --stats
# and says "up to 1" / depth 1; --draft-max 0 turns it off (no draft line); the text of all runs is identical. A model file without an MTP head (Q8_0_FILE, optional: the real ggml-org file) runs
# undrafted with the notice and no refusal, while an explicit --draft-max 1 on it is still refused.
# Usage: tests/test_q4_draft_default.sh <tiny dir> <build dir> [gpu|cpu] [Q8_0_FILE]. Skips (77) without the set, or (gpu) without a Level Zero GPU.
set -eu
tiny=${1:-}
build=$(cd "${2:-build}" && pwd)
dev=${3:-cpu}
nohead=${4:-}
here=$(cd "$(dirname "$0")" && pwd)
if [ -z "$tiny" ] || [ ! -f "$tiny/SHA256SUMS" ] || [ ! -f "$tiny/gguf/tiny-bf16.gguf" ]; then echo "no tiny Qwen4 set ($tiny): skipped"; exit 77; fi
tiny=$(cd "$tiny" && pwd)
. "$here/isolate_config.sh"
work=$build/q4_draft_default_$dev
rm -rf "$work"; mkdir -p "$work"
args=(--tokens "$tiny/oracle/s24.ids" -n 8 --temp 0 --ignore-eos -b 512 -c 128 --cache-mib 256 --stats)
[ "$dev" = cpu ] && args+=(--cpu)
run() { local n=$1; shift; "$build/sluice" -m "$tiny/gguf/tiny-bf16.gguf" "${args[@]}" "$@" > "$work/$n.out" 2> "$work/$n.err" || { tail -3 "$work/$n.err"; echo "q4_draft_default: FAIL (sluice, run $n)"; exit 1; }; }
if [ "$dev" = gpu ]; then
    run probe
    grep -q '^gpu .*(SYCL)' "$work/probe.err" || { echo "no Level Zero GPU ($(sed -n 's/^note: no SYCL GPU (\(.*\)), decoding on the CPU$/\1/p' "$work/probe.err" | head -1)): skipped"; exit 77; }
fi
run default
run off --draft-max 0
run one --draft-max 1
grep -qE "^draft +[0-9]+ drafted" "$work/default.err" || { echo "q4_draft_default: FAIL (no flag: no drafts counted)"; exit 1; }
grep -q "^draft depth .*fixed" "$work/default.err" || { echo "q4_draft_default: FAIL (no flag: the depth is not the fixed depth)"; exit 1; }
d=$(sed -n 's/^draft  *\([0-9]*\) drafted.*/\1/p' "$work/default.err" | head -1); o=$(sed -n 's/^draft  *\([0-9]*\) drafted.*/\1/p' "$work/one.err" | head -1)
[ "$d" = "$o" ] && [ "$d" -gt 0 ] || { echo "q4_draft_default: FAIL (drafted: default $d, --draft-max 1 $o)"; exit 1; }
! grep -qE "^draft +[0-9]+ drafted" "$work/off.err" || { echo "q4_draft_default: FAIL (--draft-max 0 still drafts)"; exit 1; }
cmp -s "$work/default.out" "$work/off.out" || { echo "q4_draft_default: FAIL (the drafted text differs from the undrafted)"; exit 1; }
echo "q4_draft_default ($dev, tiny): default drafts $d, off none, text identical"
if [ -n "$nohead" ]; then
    [ -f "$nohead" ] || { echo "q4_draft_default: note: no $nohead, the check of a file without a head is not run"; echo "q4_draft_default ($dev): PASS (tiny part only)"; exit 0; }
    "$build/sluice" -m "$nohead" --cpu --tokens "$tiny/oracle/s24.ids" -n 2 --temp 0 --ignore-eos -c 128 --cache-mib 2048 --stats > "$work/nohead.out" 2> "$work/nohead.err" || { tail -3 "$work/nohead.err"; echo "q4_draft_default: FAIL (the file without a head does not run)"; exit 1; }
    grep -q "^note: this model file has no MTP head: running without drafting" "$work/nohead.err" || { echo "q4_draft_default: FAIL (no notice for the file without a head)"; exit 1; }
    ! grep -qE "^draft +[0-9]+ drafted" "$work/nohead.err" || { echo "q4_draft_default: FAIL (the file without a head drafts)"; exit 1; }
    if "$build/sluice" -m "$nohead" --cpu --tokens "$tiny/oracle/s24.ids" -n 1 --draft-max 1 -c 128 --cache-mib 2048 > "$work/refused.out" 2> "$work/refused.err"; then echo "q4_draft_default: FAIL (--draft-max 1 on a file without a head was not refused)"; exit 1; fi
    grep -q "needs a model with one MTP block" "$work/refused.err" || { echo "q4_draft_default: FAIL (the refusal's message)"; exit 1; }
    echo "q4_draft_default: the file without a head runs with the notice; --draft-max 1 is still refused"
fi
echo "q4_draft_default ($dev): PASS"
