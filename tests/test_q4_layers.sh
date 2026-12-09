#!/bin/bash
# Q4.4 rule 5 (docs/dev/testing.md, "Qwen4 reference: noise floor and thresholds"): every layer of qwen4exp on its own from the oracle's residual (test_q4_layers:
# the named tensors against the oracle's, tight), then the layer outputs judged by ref_compare against the noise dumps, layers 0 to 39 (all of them, the n-gram layer 1
# included). The factor is 2.6, the one recorded for this prompt (docs/dev/testing.md, rule 5(b)): a layer fed from the oracle's residual has the routing near-tie of
# layer 1, token 3 (ranks 8 and 9 of the reference's router: 0.0071288 and 0.0071231), p1 3.3e-4 against 2.6e-4 at factor 2; its tensors are within 1e-5 / 3e-4.
# Usage: tests/test_q4_layers.sh <model part 1 .gguf> <build dir> <oracle dir>
# Skips (77) when the model or the oracle is missing. Needs no GPU.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
[ -z "${4:-}" ] || export Q4_TENSOR_MEDIAN=$4 # a stricter median limit for the named tensors of one file (test_q4_layers.c)
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
if [ ! -f "$model" ] || [ ! -f "$oracle/SHA256SUMS" ]; then
    echo "no Qwen4 model or recorded oracle ($oracle): skipped"
    exit 77
fi
. "$here/isolate_config.sh"
# An oracle directory named oracle<suffix> gets its own work directory.
tag=$(basename "$oracle" | sed 's/^oracle//')
work=$build/q4_layers_work$tag
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
# Always built from the current source into the work directory (as tests/test_ref_compare.sh does): a binary left in the build directory by an older source must never judge a run.
${CXX_REF:-g++} -O2 -std=c++17 "$repo/tools/ref_compare.cpp" -o "$work/ref_compare"
"$build/test_q4_layers" "$model" "$oracle" "$work/eng" > "$work/layers.log"
tail -1 "$work/layers.log"
noise=(--noise "$oracle/p37u" --noise "$oracle/p37t8")
[ -f "$oracle/p37r.logits" ] && noise+=(--noise "$oracle/p37r") # as test_q4_forward.sh
"$work/ref_compare" "$work/eng" "$oracle/p37" 248320 2048 8 --streams 4 "${noise[@]}" --cut 39 --factor 2.6 --layers-only > "$work/cmp.log" || { tail -30 "$work/cmp.log"; echo "q4_layers: ref_compare FAIL"; exit 1; }
tail -1 "$work/cmp.log"
clean_dumps "$build" "$work"
echo "q4_layers: PASS"
