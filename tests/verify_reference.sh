#!/bin/bash
# End-to-end check against llama.cpp: tokenizer, routing, layers and logits.
# Usage: tests/verify_reference.sh model.gguf [build dir]. Needs tools/build_reference.sh first.
# VERIFY_ENGINE_ARGS, or a third argument, adds engine flags to test a setting against the
# reference. Without --cpu the engine runs on the GPU, so it exits 77 (skipped) when there is
# no integrated GPU.
set -eu
model=$1
build=${2:-build}
VERIFY_ENGINE_ARGS=${3:-${VERIFY_ENGINE_ARGS:-}}
if [[ " $VERIFY_ENGINE_ARGS " != *" --cpu "* ]] && ! vulkaninfo --summary 2>/dev/null | grep -q PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU; then
    echo "no integrated GPU: skipped"
    exit 77
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$build/verify
mkdir -p "$out"

"$build/engine" -m "$model" -f "$here/data/tok_corpus.txt" --dump-tokens "$out/corpus.ids"
cmp "$out/corpus.ids" "$here/data/tok_corpus.ids"
echo "tokenizer: PASS"

prompt=$here/data/verify_prompt.txt
"$build/engine" -m "$model" -f "$prompt" --dump-tokens "$out/p.ids"
"$build/ref_dump" "$model" "$out/p.ids" 16 512 "$out/ref" 2>&1 | grep 'ref prompt'
GGML_CPU_TILED_MM=0 "$build/ref_dump" "$model" "$out/p.ids" 16 512 "$out/noise" 2>&1 | grep 'ref prompt'
"$build/engine" -m "$model" --tokens "$out/p.ids" -n 16 --temp 0 -c 4096 --cache-mib 6144 --stats \
    --dump-logits "$out/eng.logits" --dump-layers "$out/eng.layers" --dump-experts "$out/eng.experts" ${VERIFY_ENGINE_ARGS:-} >/dev/null
python3 -I "$here/compare_logits.py" "$out/eng" "$out/ref" "$out/noise"

# MTP head, step by step. It needs ref_mtp, which tools/build_reference.sh builds.
"$build/ref_mtp" "$model" "$out/p.ids" 4 "$out/ref.mtp" 2>/dev/null
GGML_CPU_TILED_MM=0 "$build/ref_mtp" "$model" "$out/p.ids" 4 "$out/noise.mtp" 2>/dev/null
"$build/engine" -m "$model" --tokens "$out/p.ids" -n 4 --temp 0 --ignore-eos -c 4096 --cache-mib 6144 --dump-mtp "$out/eng.mtp" >/dev/null
python3 -I "$here/compare_mtp.py" "$out/eng.mtp" "$out/ref.mtp" "$out/noise.mtp"
