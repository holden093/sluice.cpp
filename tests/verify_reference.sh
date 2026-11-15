#!/bin/bash
# End-to-end check against llama.cpp: tokenizer, routing, layers and logits.
# Usage: tests/verify_reference.sh model.gguf [build dir]. Needs tools/build_reference.sh first.
# VERIFY_ENGINE_ARGS, or a third argument, adds engine flags to test a setting against the
# reference. Without --cpu the engine runs on the GPU (Vulkan, or SYCL in a build with ENGINE_SYCL=ON), so it exits 77
# (skipped) when there is no integrated GPU (in a SYCL build: when the engine reports no SYCL GPU; any other probe failure fails).
set -eu
model=$1
build=${2:-build}
VERIFY_ENGINE_ARGS=${3:-${VERIFY_ENGINE_ARGS:-}}
here=$(cd "$(dirname "$0")" && pwd)
if [[ " $VERIFY_ENGINE_ARGS " != *" --cpu "* ]]; then
    # The SYCL build (ENGINE_SYCL=ON) is probed by loading the model and starting the engine once. It skips (77) only when the engine
    # reports that there is no SYCL GPU ("no SYCL GPU" note); an engine that dies, or runs without reporting its SYCL GPU, fails.
    if grep -q '^ENGINE_SYCL:BOOL=ON' "$build/CMakeCache.txt" 2>/dev/null; then
        probe_rc=0
        probe=$("$build/engine" -m "$model" -f "$here/data/verify_prompt.txt" -n 1 --temp 0 -c 4096 --cache-mib 6144 2>&1 >/dev/null) || probe_rc=$?
        if grep -q 'no SYCL GPU' <<<"$probe"; then
            echo "no SYCL GPU: skipped"
            exit 77
        elif [ "$probe_rc" -ne 0 ]; then
            echo "SYCL probe failed (engine exit $probe_rc):"
            tail -5 <<<"$probe"
            exit 1
        elif ! grep -q '(SYCL)' <<<"$probe"; then
            echo "SYCL probe: the engine ran but did not report its SYCL GPU:"
            tail -5 <<<"$probe"
            exit 1
        fi
    elif ! vulkaninfo --summary 2>/dev/null | grep -q PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU; then
        echo "no integrated GPU: skipped"
        exit 77
    fi
fi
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
