#!/bin/bash
# Q4.5: the whole qwen4exp model on the CPU from token ids against the reference oracle, judged by tools/ref_compare with the rule of docs/dev/testing.md ("Qwen4 reference:
# noise floor and thresholds"): per-layer limits for layers 0..15 (--cut 15), the output (KL, logit cosine, top token) and the routing against the worst of the noise dumps.
# Usage: tests/test_q4_forward.sh <model part 1 .gguf> <build dir> <oracle dir> short|long|8k|20k
#   short: the oracle's 37-token prompt, 16 greedy tokens, ubatch 512, noise p37u and p37t8, factor 2.6 (docs/dev/testing.md, rule 5(b): the measured ratio of the n-gram layer's one routing flip is 2.52)
#   long:  the 1,314-token prompt, 8 greedy tokens, ubatch 512, noise p1314u and p1314t128 (the reference's tiled ubatch-128 dump), factor 2
#   8k, 20k (Q4.6, the indexer selects blocks above 2,051 tokens): the 8,192-token prompt (build/igpu/real8k.ids) with 8 greedy tokens and a 20,000-token prompt of the repository's documents with 4;
#          noise: the untiled and the ubatch-128 runs of each, factor 2; for 8k also the picked blocks per layer and position against the reference's (tools/idx_sets.cpp)
# Q4_GPU=1 (Q4.9e, the q4_gpu_* registrations): the same run, the same oracle, limits and noise sets on the GPU (no --cpu); the work directory gets a _gpu suffix. A prompt over 2,051 tokens (8k, 20k) runs on the GPU's
#          sparse path since LP-B3 (on by default for a context past the dense reach; q4_gpu_forward_8k and _20k, cmake/lp_b3.cmake).
# sluice runs greedy (--temp 0 --ignore-eos --draft-max 0) on the CPU (the GPU with Q4_GPU=1); the dumps line up with the oracle's when it picks the same tokens (the top-token share says so). Skips (77) without the model or the oracle.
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
sets=0
case $which in
    short) p=p37; ngen=16; ub=512; factor=2.6; noise=("$oracle/p37u" "$oracle/p37t8") ;;
    long) p=p1314; ngen=8; ub=512; factor=2; noise=("$oracle/p1314u" "$oracle/p1314t128") ;;
    8k) p=p8k; ngen=8; ub=512; factor=2; sets=1; noise=("$oracle/p8ku" "$oracle/p8kt128") ;;
    20k) p=p20k; ngen=4; ub=512; factor=2; noise=("$oracle/p20ku" "$oracle/p20kt128") ;;
    *) echo "short, long, 8k or 20k"; exit 2 ;;
esac
# An oracle with an "r" sample (llama.cpp built without llamafile, fed the oracle's tokens) counts it too: for a file of BF16 weights the untiled and small-ubatch runs are
# bit-identical to the oracle, because BF16 products go through llamafile's kernels either way, and only another kernel set measures the file's noise.
for s in r n i; do # n: llama.cpp without its repacked CPU kernels; i: llama.cpp with the indexer's top-k ties broken by the lower block id (sluice's rule; docs/dev/testing.md, "The reference's tie order")
    if [ -f "$oracle/${p}$s.logits" ]; then noise+=("$oracle/${p}$s"); fi
done
[ $# -lt 5 ] || factor=$5 # a factor measured for one file's run, given by its registration (docs/dev/testing.md, rule 5)
nprompt=$(wc -w < "$oracle/$p.ids")
calls=$(python3 -I -c "
n, ub, g = $nprompt, $ub, $ngen
print(','.join([str(min(ub, n - i)) for i in range(0, n, ub)] + ['1'] * g))")
nctx=$((nprompt + ngen + 64))
# An oracle directory named oracle<suffix> gets its own work directory.
tag=$(basename "$oracle" | sed 's/^oracle//')
engine=(--cpu)
cache=12288
if [ -n "${Q4_GPU:-}" ]; then engine=(--stats); cache=6144; tag=${tag}_gpu; fi # the GPU run: the expert cache of the model tests (6 GiB) under the 20 GB scope
work=$build/q4_forward_$which$tag
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
# sluice continues with the reference's own greedy tokens (the argmax of each of its logit vectors), so every position is computed from the same inputs as the reference's:
# one near tie that flips then counts as one top token, and does not turn all later positions into other computations.
python3 -I - "$oracle/$p.logits" "$ngen" "$work/tokens.ids" <<'PY'
import array, sys
with open(sys.argv[1], "rb") as f, open(sys.argv[3], "w") as out:
    for i in range(int(sys.argv[2])):
        a = array.array("f")
        a.frombytes(f.read(248320 * 4))
        out.write("%d\n" % max(range(len(a)), key=a.__getitem__))
PY
dumpenv=(SLUICE_TEST_FORCE_TOKENS="$work/tokens.ids")
if [ "$sets" = 1 ]; then dumpenv+=(SLUICE_TEST_DUMP_IDX="$work/eng.sel"); fi
# Always built from the current source into the work directory (as tests/test_ref_compare.sh does): a binary left in the build directory by an older source must never judge a run.
${CXX_REF:-g++} -O2 -std=c++17 "$repo/tools/ref_compare.cpp" -o "$work/ref_compare"
env "${dumpenv[@]}" "$build/sluice" -m "$model" "${engine[@]}" --tokens "$oracle/$p.ids" -n "$ngen" --temp 0 --ignore-eos --draft-max 0 -b "$ub" -c "$nctx" --cache-mib "$cache" \
    --dump-logits "$work/eng.logits" --dump-layers "$work/eng.layers" --dump-experts "$work/eng.experts" > "$work/run.log" 2>&1
# the run must have been the GPU's: tests/check_gpu_forward.py reads the --stats table of the run (a model loaded for the GPU that decoded on the CPU would pass the limits)
if [ -n "${Q4_GPU:-}" ]; then python3 -I "$here/check_gpu_forward.py" "$work/run.log" || { tail -3 "$work/run.log"; echo "q4_forward ($which): FAIL (not the GPU forward)"; exit 1; }; fi
python3 -I "$repo/tools/q4_layers_idx.py" "$work/eng" 40 2048 "$calls"
args=()
for n in "${noise[@]}"; do args+=(--noise "$n"); done
# Q4.12k-b2: the recorded rule-5 factors and the one exempted record of this file, device and prompt (none for a file the table does not name; docs/dev/testing.md).
dev=cpu; [ -z "${Q4_GPU:-}" ] || dev=gpu
while IFS='|' read -r rfile rdev rrun kind value factor5; do
    [ "$rfile|$rdev|$rrun" = "$(basename "$model")|$dev|$which" ] || continue
    case $kind in
        allow) args+=(--allow "$value=$factor5") ;;
        exempt) args+=(--exempt "$value") ;;
        floor) args+=(--supported "$value=$factor5") ;;
        *) echo "q4_daslab_records.txt: unknown kind $kind"; exit 2 ;;
    esac
done < "$here/q4_daslab_records.txt"
"$work/ref_compare" "$work/eng" "$oracle/$p" 248320 2048 8 --streams 4 "${args[@]}" --cut 15 --factor $factor --floor 1e-6 --margin 0.05 > "$work/cmp.log" || { grep -E "^exempt| FAIL$|allowed factor|SUPPORTED floor" "$work/cmp.log" || tail -30 "$work/cmp.log"; echo "q4_forward ($which): FAIL"; exit 1; }
grep -E "^exempt|allowed factor|SUPPORTED floor" "$work/cmp.log" || true
tail -3 "$work/cmp.log"
if [ "$sets" = 1 ]; then # the blocks the indexer picks against the reference's own (its scores, its tie rule), judged against the reference's noise samples
    ${CXX_REF:-g++} -O2 -std=c++17 "$repo/tools/idx_sets.cpp" -o "$work/idx_sets"
    "$work/idx_sets" "$oracle/$p" 512 4 "${noise[@]}" "sluice:$work/eng.sel" > "$work/sets.log"
    python3 -I - "$work/sets.log" <<'PY' || { cat "$work/sets.log"; echo "q4_forward ($which): block sets FAIL"; exit 1; }
import re, sys
mean, first = {}, {}
for line in open(sys.argv[1]):
    m = re.match(r"(\S+): compared (\d+) pairs.*mean overlap ([\d.]+)", line)
    if m:
        cur = m.group(1)
        mean[cur] = float(m.group(3))
    m = re.match(r"  mean overlap by layer: L3 ([\d.]+)", line)
    if m:
        first[cur] = float(m.group(1))
sl = [k for k in mean if k.startswith("sluice:")][0]
noise = [k for k in mean if k != sl]
lo, lo3 = min(mean[k] for k in noise), min(first[k] for k in noise)
print("block sets: sluice overlap %.5f (layer 3: %.5f), the reference's noise samples %.5f (layer 3: %.5f)" % (mean[sl], first[sl], lo, lo3))
if mean[sl] < lo - 0.005 or first[sl] < lo3 - 0.005:
    sys.exit(1)
PY
    tail -1 "$work/sets.log" > /dev/null
    grep "block sets" "$work/sets.log" || true
fi
clean_dumps "$build" "$work"
echo "q4_forward ($which): PASS"
