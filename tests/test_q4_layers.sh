#!/bin/bash
# Q4.4 rule 5 (docs/dev/testing.md, "Qwen4 reference: noise floor and thresholds"): every layer of qwen4exp on its own from the oracle's residual (test_q4_layers:
# the named tensors against the oracle's, tight), then the layer outputs judged by ref_compare against the noise dumps, layers 0 to 39 (the n-gram layer 1 is not
# built: the oracle's record stands in for it).
# Usage: tests/test_q4_layers.sh <model part 1 .gguf> <build dir> <oracle dir>
# Skips (77) when the model or the oracle is missing. Needs no GPU.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
if [ ! -f "$model" ] || [ ! -f "$oracle/SHA256SUMS" ]; then
    echo "no Qwen4 model or recorded oracle ($oracle): skipped"
    exit 77
fi
. "$here/isolate_config.sh"
work=$build/q4_layers_work
rm -rf "$work"
mkdir -p "$work"
# Always built from the current source into the work directory (as tests/test_ref_compare.sh does): a binary left in the build directory by an older source must never judge a run.
${CXX_REF:-g++} -O2 -std=c++17 "$repo/tools/ref_compare.cpp" -o "$work/ref_compare"
"$build/test_q4_layers" "$model" "$oracle" "$work/eng" > "$work/layers.log"
tail -1 "$work/layers.log"
"$work/ref_compare" "$work/eng" "$oracle/p37" 248320 2048 8 --streams 4 --noise "$oracle/p37u" --noise "$oracle/p37t8" --cut 39 --layers-only > "$work/cmp.log" || { tail -30 "$work/cmp.log"; echo "q4_layers: ref_compare FAIL"; exit 1; }
tail -1 "$work/cmp.log"
echo "q4_layers: PASS"
