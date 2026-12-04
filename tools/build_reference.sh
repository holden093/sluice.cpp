#!/bin/bash
# Builds the llama.cpp libraries and tools/ref_dump, tools/ref_mtp (and, with REF_SERVER=1, llama-server). Used only by tests and
# benchmarks, never linked into sluice. The default build needs no network (no server, tools, examples, tests, curl or UI assets);
# REF_SERVER=1 builds llama-server for tools/bench_mtp_reference.py, which downloads the UI assets from huggingface.co. The commit is pinned so results stay comparable.
# Usage (from the repository root): tools/build_reference.sh [sluice build dir]
# Optional: REF_LLAMA_BUILD (llama.cpp build tree, default reference/llama.cpp/build) and REF_GENERATOR
# (default Ninja), to build in another tree, e.g. in the oneAPI container (tools/sycl/container_build.sh).
# REF_FLAVOR selects the reference: qwen36 (default: reference/llama.cpp at 669204e, tools ref_dump and ref_mtp) or qwen4 (Q4.1: reference/llama.cpp-qwen4
# at 74e7f44, the commit that merged qwen4exp; tools ref_dump_q4 and ref_mtp_q4; the Qwen3.6 checkout and tools are not touched). Both commits are pinned here.
# REF_TOKENIZE=1 also builds llama-tokenize (needs the llama.cpp tools, no network) into <build tree>/bin.
set -eu
build=${1:-build}
flavor=${REF_FLAVOR:-qwen36}
case "$flavor" in
    qwen36) r=reference/llama.cpp; commit=669204ee2b9004845b34f26466a91d003edc98aa; suffix= ;;
    qwen4) r=reference/llama.cpp-qwen4; commit=74e7f44650e264c311e777cd894e24f9847dc050; suffix=_q4 ;;
    *) echo "error: REF_FLAVOR is $flavor, expected qwen36 or qwen4" >&2; exit 1 ;;
esac
rb=${REF_LLAMA_BUILD:-$r/build}
gen=${REF_GENERATOR:-Ninja}
server=${REF_SERVER:-0}
if [ "$server" = 1 ]; then srv=ON; tools=ON; targets="llama llama-common llama-tokenize llama-server"; else srv=OFF; tools=OFF; targets="llama llama-common"; fi
if [ "${REF_TOKENIZE:-0}" = 1 ] && [ "$server" != 1 ]; then tools=ON; targets="$targets llama-tokenize"; fi
if [ ! -d "$r" ]; then
    git init -q "$r"
    git -C "$r" remote add origin https://github.com/ggml-org/llama.cpp
    git -C "$r" fetch -q --depth 1 origin "$commit"
    git -C "$r" checkout -q FETCH_HEAD
fi
[ "$(git -C "$r" rev-parse HEAD)" = "$commit" ] || { echo "error: $r is not at $commit" >&2; exit 1; }
cmake -S "$r" -B "$rb" -G "$gen" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=$srv -DLLAMA_BUILD_TOOLS=$tools
cmake --build "$rb" --target $targets
g++ -O2 -std=c++17 tools/ref_dump.cpp -I"$r/include" -I"$r/ggml/include" \
    "$rb/src/libllama.a" "$rb/ggml/src/libggml.a" "$rb/ggml/src/libggml-cpu.a" \
    "$rb/ggml/src/libggml-base.a" -fopenmp -lpthread -ldl -o "$build/ref_dump$suffix"
g++ -O2 -std=c++17 tools/ref_mtp.cpp -I"$r/include" -I"$r/src" -I"$r/common" -I"$r/ggml/include" -I"$r/vendor" \
    "$rb/common/libllama-common.a" "$rb/common/libllama-common-base.a" "$rb/src/libllama.a" \
    "$rb/ggml/src/libggml.a" "$rb/ggml/src/libggml-cpu.a" "$rb/ggml/src/libggml-base.a" \
    -fopenmp -lpthread -ldl -o "$build/ref_mtp$suffix"
g++ -O2 -std=c++17 tools/ref_compare.cpp -o "$build/ref_compare"
