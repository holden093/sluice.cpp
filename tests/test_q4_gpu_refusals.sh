#!/bin/bash
# Q4.9e, rewritten by the long-prompt step (LP-B3): the edge of the GPU's dense reach (2,051 tokens of context) of qwen4exp, on a real file (no --cpu):
#   (a) SLUICE_GPU_SPARSE=0 (the sparse selection off) keeps the old behaviour: a prompt of 2,052 tokens is refused before the prefill, naming SLUICE_GPU_SPARSE=0 (a context of 2,051 is accepted);
#   (b) the same prompt by default (the sparse path on past the reach): answered, the stats say the sparse attention is on the device and the run is the GPU's (tests/check_gpu_forward.py);
#   (c) SLUICE_GPU_SPARSE=0: a generation that reaches the limit, a 2,049-token prompt and -n 8, stops cleanly after two more tokens (status 0, the reason on stderr, the context then 2,051);
#   (d) by default the same prompt and -n 8 generate all 8 tokens (the context passes 2,051; status 0, no stop message);
#   (e) a run under the limit, 37 tokens and 4 generated, is the GPU's and makes no sparse scratch: a context inside the reach is the dense path unchanged.
# Drafting: every run here pins --draft-max 0 (the stop at the reach and the token counts are the undrafted loop's; the drafted loop past 2,051 is q4_gpu_draft_long).
# Usage: tests/test_q4_gpu_refusals.sh <model part 1 .gguf> <build dir> <oracle dir>. Skips (77) without the model or the oracle's p8k.ids.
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
work=$build/q4_gpu_refusals_work$(basename "$oracle" | sed 's/^oracle//')
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
tr -s ' \n' '\n\n' < "$oracle/p8k.ids" | head -2052 > "$work/p2052.ids"
tr -s ' \n' '\n\n' < "$oracle/p8k.ids" | head -2049 > "$work/p2049.ids"
# (a): with the sparse path off the prompt is refused before the prefill: the run is quick and says why
rc=0
SLUICE_GPU_SPARSE=0 "$build/sluice" -m "$model" --tokens "$work/p2052.ids" -n 1 --temp 0 --draft-max 0 -c 2200 --cache-mib 4096 > "$work/a.log" 2>&1 || rc=$?
if [ "$rc" = 0 ] || ! grep -q "SLUICE_GPU_SPARSE=0" "$work/a.log" || ! grep -q "2052" "$work/a.log" || grep -q "^prompt " "$work/a.log"; then tail -5 "$work/a.log"; echo "q4_gpu_refusals (a): FAIL (rc $rc)"; exit 1; fi
# (b): by default the same prompt runs on the sparse path
rc=0
"$build/sluice" -m "$model" --tokens "$work/p2052.ids" -n 2 --temp 0 --ignore-eos --draft-max 0 -c 2200 --cache-mib 4096 --stats > "$work/b.log" 2>&1 || rc=$?
if [ "$rc" != 0 ] || ! grep -q "sparse attention on the device" "$work/b.log" || ! grep -q "^prompt  *2052 tokens" "$work/b.log" || ! python3 -I "$here/check_gpu_forward.py" "$work/b.log"; then tail -5 "$work/b.log"; echo "q4_gpu_refusals (b): FAIL (rc $rc)"; exit 1; fi
# (c): the stop at the reach with the sparse path off
rc=0
SLUICE_GPU_SPARSE=0 "$build/sluice" -m "$model" --tokens "$work/p2049.ids" -n 8 --temp 0 --ignore-eos --draft-max 0 -c 2200 --cache-mib 4096 > "$work/c.log" 2>&1 || rc=$?
if [ "$rc" != 0 ] || ! grep -q "generation stopped at 2051 tokens of context" "$work/c.log" || ! grep -q "SLUICE_GPU_SPARSE=0" "$work/c.log"; then tail -5 "$work/c.log"; echo "q4_gpu_refusals (c): FAIL (rc $rc)"; exit 1; fi
# (d): by default all 8 tokens
rc=0
"$build/sluice" -m "$model" --tokens "$work/p2049.ids" -n 8 --temp 0 --ignore-eos --draft-max 0 -c 2200 --cache-mib 4096 --stats > "$work/d.log" 2> "$work/d.err" || rc=$?
if [ "$rc" != 0 ] || grep -q "generation stopped" "$work/d.err" "$work/d.log" || ! grep -q "^generation  8 tokens" "$work/d.err" "$work/d.log"; then tail -5 "$work/d.err"; echo "q4_gpu_refusals (d): FAIL (rc $rc)"; exit 1; fi
# (e)
rc=0
"$build/sluice" -m "$model" --tokens "$oracle/p37.ids" -n 4 --temp 0 --ignore-eos --draft-max 0 -c 512 --cache-mib 4096 --stats > "$work/e.log" 2>&1 || rc=$?
if [ "$rc" != 0 ] || grep -q "sparse attention on the device" "$work/e.log" || ! python3 -I "$here/check_gpu_forward.py" "$work/e.log"; then tail -5 "$work/e.log"; echo "q4_gpu_refusals (e): FAIL (rc $rc)"; exit 1; fi
clean_dumps "$build" "$work"
echo "q4_gpu_refusals: PASS"
