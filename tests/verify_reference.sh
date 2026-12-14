#!/bin/bash
# End-to-end check against llama.cpp: tokenizer, routing, layers and logits.
# Usage: tests/verify_reference.sh model.gguf [build dir]. ref_dump and ref_mtp are built into the build dir on demand
# from the pinned llama.cpp checkout under reference/ (tools/build_reference.sh); if the checkout is missing the test FAILS with the command to get it.
# VERIFY_SLUICE_ARGS, or a third argument, adds sluice flags to test a setting against the
# reference. Without --cpu sluice runs on the GPU (SYCL), so it exits 77 (skipped) when there is no
# SYCL GPU (sluice reports "no SYCL GPU"; any other probe failure fails) or the build is CPU-only (SLUICE_SYCL=OFF).
set -eu
model=$1
build=${2:-build}
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
VERIFY_SLUICE_ARGS=${3:-${VERIFY_SLUICE_ARGS:-}}
here=$(cd "$(dirname "$0")" && pwd)
if [[ " $VERIFY_SLUICE_ARGS " != *" --cpu "* ]]; then
    # The SYCL build (SLUICE_SYCL=ON) is probed by loading the model and starting sluice once. It skips (77) only when sluice
    # reports that there is no SYCL GPU ("no SYCL GPU" note); a run that dies, or runs without reporting its SYCL GPU, fails.
    if grep -q '^SLUICE_SYCL:BOOL=ON' "$build/CMakeCache.txt" 2>/dev/null; then
        probe_rc=0
        probe=$("$build/sluice" -m "$model" -f "$here/data/verify_prompt.txt" -n 1 --temp 0 -c 4096 --cache-mib 6144 2>&1 >/dev/null) || probe_rc=$?
        if grep -q 'no SYCL GPU' <<<"$probe"; then
            reason=$(sed -n 's/^note: no SYCL GPU (\(.*\)), decoding on the CPU$/\1/p' <<<"$probe" | head -1)
            echo "no Level Zero GPU (${reason:-sluice reports none}): skipped"
            exit 77
        elif [ "$probe_rc" -ne 0 ]; then
            echo "SYCL probe failed (sluice exit $probe_rc):"
            tail -5 <<<"$probe"
            exit 1
        elif ! grep -q '(SYCL)' <<<"$probe"; then
            echo "SYCL probe: sluice ran but did not report its SYCL GPU:"
            tail -5 <<<"$probe"
            exit 1
        fi
    else
        echo "no Level Zero GPU (CPU-only build, SLUICE_SYCL=OFF): skipped"
        exit 77
    fi
fi
# ref_dump / ref_mtp (tools/ref_dump.cpp, tools/ref_mtp.cpp, linked with reference/llama.cpp) are not part of the CMake build. Build them
# into the build directory when missing (a lock keeps parallel ctest runs from building twice). Never skip: a missing checkout fails.
repo=$(cd "$here/.." && pwd)
if [ ! -x "$build/ref_dump" ] || [ ! -x "$build/ref_mtp" ]; then
    if [ ! -d "$repo/reference/llama.cpp" ]; then
        echo "FAIL: $build/ref_dump or ref_mtp is missing and $repo/reference/llama.cpp does not exist."
        echo "Get the pinned llama.cpp and build the reference tools with: cd $repo && tools/build_reference.sh $build   (needs git, network access to github.com, a C++ compiler and Ninja)"
        exit 1
    fi
    mkdir -p "$build"
    (cd "$repo" && flock "$build/.ref.lock" bash -c '[ -x "$1/ref_dump" ] && [ -x "$1/ref_mtp" ] || tools/build_reference.sh "$1"' _ "$(cd "$build" && pwd)") > "$build/build_reference.log" 2>&1 || {
        echo "FAIL: tools/build_reference.sh $build failed, see $build/build_reference.log:"; tail -5 "$build/build_reference.log"; exit 1; }
fi
# One output directory per variant, so reference (--cpu) and reference_gpu can run side by side under ctest -j.
if [[ " $VERIFY_SLUICE_ARGS " == *" --cpu "* ]]; then out=$build/verify-cpu; else out=$build/verify-gpu; fi
. "$here/clean_dumps.sh"
fresh_dir "$build" "$out"

"$build/sluice" -m "$model" -f "$here/data/tok_corpus.txt" --dump-tokens "$out/corpus.ids"
cmp "$out/corpus.ids" "$here/data/tok_corpus.ids"
echo "tokenizer: PASS"

prompt=$here/data/verify_prompt.txt
"$build/sluice" -m "$model" -f "$prompt" --dump-tokens "$out/p.ids"
"$build/ref_dump" "$model" "$out/p.ids" 16 512 "$out/ref" 2>&1 | grep 'ref prompt'
GGML_CPU_TILED_MM=0 "$build/ref_dump" "$model" "$out/p.ids" 16 512 "$out/noise" 2>&1 | grep 'ref prompt'
"$build/sluice" -m "$model" --tokens "$out/p.ids" -n 16 --temp 0 -c 4096 --cache-mib 6144 --stats \
    --dump-logits "$out/eng.logits" --dump-layers "$out/eng.layers" --dump-experts "$out/eng.experts" ${VERIFY_SLUICE_ARGS:-} >/dev/null
python3 -I "$here/compare_logits.py" "$out/eng" "$out/ref" "$out/noise"

# MTP head, step by step. It needs ref_mtp, which tools/build_reference.sh builds.
"$build/ref_mtp" "$model" "$out/p.ids" 4 "$out/ref.mtp" 2>/dev/null
GGML_CPU_TILED_MM=0 "$build/ref_mtp" "$model" "$out/p.ids" 4 "$out/noise.mtp" 2>/dev/null
"$build/sluice" -m "$model" --tokens "$out/p.ids" -n 4 --temp 0 --ignore-eos -c 4096 --cache-mib 6144 --dump-mtp "$out/eng.mtp" >/dev/null
python3 -I "$here/compare_mtp.py" "$out/eng.mtp" "$out/ref.mtp" "$out/noise.mtp"
clean_dumps "$build" "$out"
