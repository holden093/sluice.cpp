#!/bin/bash
# Q4.9e: what the GPU path of qwen4exp still refuses, with clear messages, on a real file (no --cpu):
#   (a) --draft-max > 0: the MTP head runs on the CPU only until Q4.9f;
#   (b) a prompt of 2,052 tokens (the first context the dense attention cannot answer): refused before the prefill, with the Q4.10 message (a context of 2,051 is accepted: the forward test of
#       Q4.9d checks that boundary at the API);
#   (c) a generation that reaches the limit: a 2,049-token prompt and -n 8 stops cleanly after two more tokens (status 0, the reason on stderr; the context is then 2,051).
#   (d) a run under the limit, 37 tokens and 4 generated, is the GPU's: tests/check_gpu_forward.py reads its --stats table (a model that decoded on the CPU would pass (a) to (c) only by their messages);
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
# (a)
rc=0
"$build/sluice" -m "$model" --tokens "$work/p2052.ids" -n 1 --temp 0 --draft-max 2 -c 2200 --cache-mib 4096 > "$work/a.log" 2>&1 || rc=$?
if [ "$rc" = 0 ] || ! grep -q -- "--draft-max" "$work/a.log" || ! grep -q "Q4.9f" "$work/a.log"; then tail -5 "$work/a.log"; echo "q4_gpu_refusals (a): FAIL (rc $rc)"; exit 1; fi
# (b): refused before the prefill: the run is quick and says why
rc=0
"$build/sluice" -m "$model" --tokens "$work/p2052.ids" -n 1 --temp 0 -c 2200 --cache-mib 4096 > "$work/b.log" 2>&1 || rc=$?
if [ "$rc" = 0 ] || ! grep -q "Q4.10" "$work/b.log" || ! grep -q "2052" "$work/b.log" || grep -q "^prompt " "$work/b.log"; then tail -5 "$work/b.log"; echo "q4_gpu_refusals (b): FAIL (rc $rc)"; exit 1; fi
# (c)
rc=0
"$build/sluice" -m "$model" --tokens "$work/p2049.ids" -n 8 --temp 0 --ignore-eos -c 2200 --cache-mib 4096 > "$work/c.log" 2>&1 || rc=$?
if [ "$rc" != 0 ] || ! grep -q "generation stopped at 2051 tokens of context" "$work/c.log" || ! grep -q "Q4.10" "$work/c.log"; then tail -5 "$work/c.log"; echo "q4_gpu_refusals (c): FAIL (rc $rc)"; exit 1; fi
# (d)
rc=0
"$build/sluice" -m "$model" --tokens "$oracle/p37.ids" -n 4 --temp 0 --ignore-eos -c 512 --cache-mib 4096 --stats > "$work/d.log" 2>&1 || rc=$?
if [ "$rc" != 0 ] || ! python3 -I "$here/check_gpu_forward.py" "$work/d.log"; then tail -5 "$work/d.log"; echo "q4_gpu_refusals (d): FAIL (rc $rc)"; exit 1; fi
clean_dumps "$build" "$work"
echo "q4_gpu_refusals: PASS"
