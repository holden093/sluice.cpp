#!/bin/bash
# Q4.5: the whole qwen4exp model on the CPU from token ids against the reference oracle, judged by tools/ref_compare with the rule of docs/dev/testing.md ("Qwen4 reference:
# noise floor and thresholds"): per-layer limits for layers 0..15 (--cut 15), the output (KL, logit cosine, top token) and the routing against the worst of the noise dumps.
# Usage: tests/test_q4_forward.sh <model part 1 .gguf> <build dir> <oracle dir> short|long
#   short: the oracle's 37-token prompt, 16 greedy tokens, ubatch 512, noise p37u and p37t8, factor 2.6 (docs/dev/testing.md, rule 5(b): the measured ratio of the n-gram layer's one routing flip is 2.52)
#   long:  the 1,314-token prompt, 8 greedy tokens, ubatch 512, noise p1314u and p1314t128 (the reference's tiled ubatch-128 dump), factor 2
# sluice runs greedy (--temp 0 --ignore-eos) on the CPU; the dumps line up with the oracle's when it picks the same tokens (the top-token share says so). Skips (77) without the model or the oracle.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
which=${4:-short}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
if [ ! -f "$model" ] || [ ! -f "$oracle/SHA256SUMS" ]; then
    echo "no Qwen4 model or recorded oracle ($oracle): skipped"
    exit 77
fi
. "$here/isolate_config.sh"
case $which in
    short) p=p37; ngen=16; calls=37; factor=2.6; noise=("$oracle/p37u" "$oracle/p37t8") ;;
    long) p=p1314; ngen=8; calls=512,512,290; factor=2; noise=("$oracle/p1314u" "$oracle/p1314t128") ;;
    *) echo "short or long"; exit 2 ;;
esac
for i in $(seq 1 "$ngen"); do calls=$calls,1; done
work=$build/q4_forward_$which
rm -rf "$work"
mkdir -p "$work"
# Always built from the current source into the work directory (as tests/test_ref_compare.sh does): a binary left in the build directory by an older source must never judge a run.
${CXX_REF:-g++} -O2 -std=c++17 "$repo/tools/ref_compare.cpp" -o "$work/ref_compare"
"$build/sluice" -m "$model" --cpu --tokens "$oracle/$p.ids" -n "$ngen" --temp 0 --ignore-eos -b 512 -c 4096 --cache-mib 6144 \
    --dump-logits "$work/eng.logits" --dump-layers "$work/eng.layers" --dump-experts "$work/eng.experts" > "$work/run.log" 2>&1
python3 -I "$repo/tools/q4_layers_idx.py" "$work/eng" 40 2048 "$calls"
args=()
for n in "${noise[@]}"; do args+=(--noise "$n"); done
"$work/ref_compare" "$work/eng" "$oracle/$p" 248320 2048 8 --streams 4 "${args[@]}" --cut 15 --factor $factor --floor 1e-6 --margin 0.05 > "$work/cmp.log" || { tail -30 "$work/cmp.log"; echo "q4_forward ($which): FAIL"; exit 1; }
tail -3 "$work/cmp.log"
echo "q4_forward ($which): PASS"
