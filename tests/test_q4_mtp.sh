#!/bin/bash
# Q4.7: the qwen4exp MTP head against the reference's (ref_mtp_q4 draft logits and the head's residual), judged by tests/compare_mtp_q4.py against the reference's untiled run.
# Usage: tests/test_q4_mtp.sh <model part 1 .gguf> <build dir> <oracle dir> short|long   (37 and 1,314 tokens; 4 greedy tokens, 3 draft steps each). Skips (77) without the model or the oracle.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
which=${4:-short}
here=$(cd "$(dirname "$0")" && pwd)
case $which in short) p=p37 ;; long) p=p1314 ;; *) echo "short or long"; exit 2 ;; esac
if [ ! -f "$model" ] || [ ! -f "$oracle/$p.mtp" ] || [ ! -f "$oracle/${p}u.mtp" ]; then
    echo "no Qwen4 model or recorded MTP oracle ($oracle/$p.mtp): skipped"
    exit 77
fi
. "$here/isolate_config.sh"
# As in test_q4_forward.sh: a shorter set when the noise run leaves the reference's greedy tokens (3 tokens instead of 4).
n=4
if [ "$which" = long ] && [ -f "$oracle/p1314g3.mtp" ]; then p=p1314g3; n=3; fi
# An oracle directory named oracle<suffix> gets its own work directory.
tag=$(basename "$oracle" | sed 's/^oracle//')
work=$build/q4_mtp_$which$tag
rm -rf "$work"
mkdir -p "$work"
"$build/sluice" -m "$model" --cpu --tokens "$oracle/$p.ids" -n "$n" --temp 0 --ignore-eos -c 4096 --cache-mib 12288 --dump-mtp "$work/eng.mtp" > "$work/run.log" 2>&1
python3 -I "$here/compare_mtp_q4.py" "$work/eng.mtp" "$oracle/$p.mtp" "$oracle/${p}u.mtp" | tee "$work/cmp.log"
tail -1 "$work/cmp.log" | grep -q PASS || { echo "q4_mtp ($which): FAIL"; exit 1; }
echo "q4_mtp ($which): PASS"
