#!/bin/bash
# Q4.4 item 3: the full qwen4exp forward from token ids, with the n-gram layer a stub (SLUICE_TEST_QWEN4_STUB=1, test only): layer 0 of the run is compared with the
# oracle's by ref_compare against the noise dumps (it must pass); how far the later layers stay close is printed for information (the n-gram layer is missing,
# so the full model is not expected to pass yet).
# Usage: tests/test_q4_forward.sh <model part 1 .gguf> <build dir> <oracle dir> short|long
#   short: the oracle's 37-token prompt and its 16 greedy tokens (53 tokens, one batch), noise p37u and p37t8
#   long:  the 1,314-token prompt and its 8 greedy tokens (1,322 tokens, ubatch 512), noise p1314u
# The prompt and the greedy tokens of the oracle are fed as one prompt, so the layer records line up token by token (ref_compare). Runs on the CPU. Skips (77) without the model or the oracle.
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
    short) p=p37; ngen=16; calls=53; noise=("$oracle/p37u" "$oracle/p37t8") ;;
    long) p=p1314; ngen=8; calls=512,512,298; noise=("$oracle/p1314u") ;;
    *) echo "short or long"; exit 2 ;;
esac
work=$build/q4_forward_$which
rm -rf "$work"
mkdir -p "$work"
# Always built from the current source into the work directory (as tests/test_ref_compare.sh does): a binary left in the build directory by an older source must never judge a run.
${CXX_REF:-g++} -O2 -std=c++17 "$repo/tools/ref_compare.cpp" -o "$work/ref_compare"
# The prompt ids, then the oracle's greedy continuation: the argmax of the first $ngen logit vectors.
python3 -I - "$oracle/$p.ids" "$oracle/$p.logits" "$ngen" "$work/in.ids" <<'PY'
import array, sys
ids = [int(x) for x in open(sys.argv[1]).read().split()]
n = int(sys.argv[3])
V = 248320
a = array.array("f")
with open(sys.argv[2], "rb") as f:
    a.frombytes(f.read(n * V * 4))
for k in range(n):
    v = a[k * V:(k + 1) * V]
    ids.append(max(range(V), key=v.__getitem__))
open(sys.argv[4], "w").write("\n".join(map(str, ids)) + "\n")
PY
SLUICE_TEST_QWEN4_STUB=1 "$build/sluice" -m "$model" --cpu --tokens "$work/in.ids" -n 0 --temp 0 -b 512 -c 4096 --cache-mib 6144 \
    --dump-layers "$work/eng.layers" --dump-experts "$work/eng.experts" > "$work/run.log" 2>&1
python3 -I "$repo/tools/q4_layers_idx.py" "$work/eng" 40 2048 "$calls"
args=()
for n in "${noise[@]}"; do args+=(--noise "$n"); done
# Layer 0 is judged (the rule of layers 0 to 15, cut 0); the report lists every layer for information.
"$work/ref_compare" "$work/eng" "$oracle/$p" 248320 2048 8 --streams 4 "${args[@]}" --cut 0 --layers-only > "$work/cmp.log" || { tail -12 "$work/cmp.log"; echo "q4_forward ($which): layer 0 FAIL"; exit 1; }
grep -E "^  L(0|1|2|3|8|15|16|20|39) " "$work/cmp.log" | sed -n '1,9p'
tail -4 "$work/cmp.log"
echo "q4_forward ($which): layer 0 PASS"
