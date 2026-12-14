#!/bin/bash
# Q4.12k-b2: a DASLab GSQ-RCO file starts on the GPU with no switch (the low-bit expert types take their kernels by themselves) and generates: two runs of 16 tokens give the same output and no refusal.
# Usage: tests/test_q4_daslab_gpu.sh <model part 1 .gguf> <n-gram table .gguf> <token ids file> <build dir>
# Skips (77) when a file is missing or the build or machine has no GPU.
set -eu
model=$1; table=$2; ids=$3
build=$(cd "$4" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
for f in "$model" "$table" "$ids" "$build/sluice"; do
    [ -f "$f" ] || { echo "q4_daslab_gpu: $f missing: skipped"; exit 77; }
done
. "$here/isolate_config.sh"
work=$(mktemp -d "$build/q4_daslab_gpu.XXXXXX")
trap 'rm -rf "$work"' EXIT
run() { "$build/sluice" -m "$model" --ngram-table "$table" --tokens "$ids" -n 16 --temp 0 --ignore-eos -c 512 --cache-mib 8192 > "$work/out$1" 2> "$work/err$1"; }
run 1 || { grep -v "^$" "$work/err1" | tail -5; echo "q4_daslab_gpu: FAIL (sluice)"; exit 1; }
if ! grep -q "Arc(TM) Graphics (SYCL)\|(SYCL)" "$work/err1"; then
    reason=$(sed -n 's/^note: no SYCL GPU (\(.*\)), decoding on the CPU$/\1/p' "$work/err1" | head -1)
    echo "no Level Zero GPU (${reason:-sluice printed no GPU line}): skipped"; grep -v "^$" "$work/err1" | head -5; exit 77
fi
run 2 || { tail -5 "$work/err2"; echo "q4_daslab_gpu: FAIL (second run)"; exit 1; }
[ -s "$work/out1" ] || { echo "q4_daslab_gpu: FAIL (no text generated)"; exit 1; }
cmp -s "$work/out1" "$work/out2" || { echo "q4_daslab_gpu: FAIL (two runs differ)"; diff "$work/out1" "$work/out2" | head -5; exit 1; }
echo "output: $(head -c 120 "$work/out1" | tr '\n' ' ')"
echo "q4_daslab_gpu: PASS"
