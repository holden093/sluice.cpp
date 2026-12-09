#!/bin/bash
# The Qwen4 reference oracle (Q4.1): runs the llama.cpp reference for qwen4exp (reference/llama.cpp-qwen4, tools/build_reference.sh with REF_FLAVOR=qwen4) on a
# recorded prompt and checks that its dumps are identical to the files recorded in the oracle directory (same build, same machine kind: the dumps do not
# depend on the thread count).
# Usage: tests/verify_reference_qwen4.sh <model part 1 .gguf> <build dir> <oracle dir> short|long
#   short: the 37-token prompt: logits, layers, routed experts, the named tensors (hyper-connection mixers, n-gram layer) and the MTP draft logits
#   long:  the 1,314-token prompt: logits, layers, routed experts, the named tensors of the n-gram layer and the head
# Skips (exit 77) when reference/llama.cpp-qwen4 or the oracle directory is missing. The oracle files are not in git (large): docs/runbook/tests.md ("Recording the oracle again") has the commands that record them.
set -eu
model=$1
build=${2:-build}
oracle=$3
which=${4:-short}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
if [ ! -d "$repo/reference/llama.cpp-qwen4" ]; then
    echo "reference/llama.cpp-qwen4 is missing: skipped (REF_FLAVOR=qwen4 tools/build_reference.sh $build builds it, network access to github.com needed)"
    exit 77
fi
if [ ! -f "$oracle/SHA256SUMS" ]; then
    echo "no recorded oracle in $oracle: skipped"
    exit 77
fi
if [ ! -x "$build/ref_dump_q4" ] || [ ! -x "$build/ref_mtp_q4" ]; then
    mkdir -p "$build"
    (cd "$repo" && flock "$build/.ref.lock" bash -c '[ -x "$1/ref_dump_q4" ] && [ -x "$1/ref_mtp_q4" ] || REF_FLAVOR=qwen4 tools/build_reference.sh "$1"' _ "$(cd "$build" && pwd)") > "$build/build_reference_q4.log" 2>&1 || {
        echo "FAIL: REF_FLAVOR=qwen4 tools/build_reference.sh $build failed, see $build/build_reference_q4.log:"; tail -5 "$build/build_reference_q4.log"; exit 1; }
fi
# An oracle directory named oracle<suffix> gets its own work directory.
tag=$(basename "$oracle" | sed 's/^oracle//')
out=$build/verify-qwen4-$which$tag
. "$here/clean_dumps.sh"
fresh_dir "$build" "$out"

case "$which" in
    short) prompt=p37; ngen=16; names=hc_norm,hc_inject,hc_gate,hc_mixed,hc_combine,ple_embd,ple_gate,ple_gated_value,ple_conv_out,result_norm,h_nextn
           files="logits layers layers.idx experts tensors tensors.idx" ;;
    long)  prompt=p1314; ngen=8; names=ple_embd,ple_gate,ple_conv_out,result_norm,h_nextn
           files="logits layers layers.idx experts tensors tensors.idx" ;;
    *) echo "usage: $0 model build oracle short|long"; exit 2 ;;
esac

# the oracle itself must be the recorded one (a damaged or replaced file would make the comparison meaningless)
(cd "$oracle" && grep -E "^[0-9a-f]+  ($prompt\.|$prompt\.mtp)" SHA256SUMS | sha256sum -c --quiet -)
echo "oracle files: checksums ok"

REF_DUMP_NAMES=$names "$build/ref_dump_q4" "$model" "$oracle/$prompt.ids" $ngen 512 "$out/$prompt" 2>&1 | grep 'ref prompt'
for x in $files; do
    cmp "$out/$prompt.$x" "$oracle/$prompt.$x"
    echo "$prompt.$x: identical to the oracle"
done
if [ "$which" = short ]; then
    "$build/ref_mtp_q4" "$model" "$oracle/$prompt.ids" 4 "$out/$prompt.mtp" 2>/dev/null
    cmp "$out/$prompt.mtp" "$oracle/$prompt.mtp"
    echo "$prompt.mtp: identical to the oracle"
fi
clean_dumps "$build" "$out"
echo PASS
