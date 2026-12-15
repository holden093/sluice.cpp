#!/bin/bash
# Q4.7: the qwen4exp MTP head against the reference's (ref_mtp_q4 draft logits and the head's residual), judged by tests/compare_mtp_q4.py against the reference's untiled run.
# --draft-max 0: --dump-mtp belongs to the loop without drafting (Qwen4 drafts at depth 1 by default since Q4.9f); the run needs the head loaded, which --dump-mtp does.
# Usage: tests/test_q4_mtp.sh <model part 1 .gguf> <build dir> <oracle dir> short|long   (37 and 1,314 tokens; 4 greedy tokens, 3 draft steps each). Skips (77) without the model or the oracle.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
which=${4:-short}
exempt=${5:-} # PROMPT,TOKEN,REF,GOT,BOUND: one exempted record of one file's run (compare_mtp_q4.py --exempt, docs/dev/testing.md)
here=$(cd "$(dirname "$0")" && pwd)
case $which in short) p=p37 ;; long) p=p1314 ;; *) echo "short or long"; exit 2 ;; esac
if [ ! -f "$model" ] || [ ! -f "$oracle/$p.mtp" ] || [ ! -f "$oracle/${p}u.mtp" ]; then
    echo "no Qwen4 model or recorded MTP oracle ($oracle/$p.mtp): skipped"
    exit 77
fi
. "$here/isolate_config.sh"
# As in test_q4_forward.sh: a shorter set when the noise run leaves the reference's greedy tokens (3 tokens instead of 4).
n=4
# An oracle directory named oracle<suffix> gets its own work directory.
tag=$(basename "$oracle" | sed 's/^oracle//')
work=$build/q4_mtp_$which$tag
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
"$build/sluice" -m "$model" --cpu --tokens "$oracle/$p.ids" -n "$n" --temp 0 --ignore-eos --draft-max 0 -c 4096 --cache-mib 12288 --dump-mtp "$work/eng.mtp" --dump-logits "$work/eng.logits" > "$work/run.log" 2>&1
noise=("$oracle/${p}u.mtp")
for s in r n; do # llama.cpp without llamafile (r) and without its repacked kernels (n), as test_q4_forward.sh
    [ -f "$oracle/${p}$s.mtp" ] && noise+=("$oracle/${p}$s.mtp")
done
rule=()
[ -z "$exempt" ] || rule=(--exempt "$exempt" --trunk "$work/eng.logits" "$oracle/$p.logits")
python3 -I "$here/compare_mtp_q4.py" "${rule[@]}" "$work/eng.mtp" "$oracle/$p.mtp" "${noise[@]}" | tee "$work/cmp.log"
tail -1 "$work/cmp.log" | grep -q PASS || { echo "q4_mtp ($which): FAIL"; exit 1; }
clean_dumps "$build" "$work"
echo "q4_mtp ($which): PASS"
