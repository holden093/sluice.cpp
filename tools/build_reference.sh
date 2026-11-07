#!/bin/bash
# Builds llama.cpp, tools/ref_dump and llama-server. Used only by tests and benchmarks,
# never linked into the engine. The commit is pinned so results stay comparable.
# Usage: tools/build_reference.sh [engine build dir]
set -eu
build=${1:-build}
r=reference/llama.cpp
commit=669204ee2b9004845b34f26466a91d003edc98aa
if [ ! -d "$r" ]; then
    git init -q "$r"
    git -C "$r" remote add origin https://github.com/ggml-org/llama.cpp
    git -C "$r" fetch -q --depth 1 origin "$commit"
    git -C "$r" checkout -q FETCH_HEAD
fi
[ "$(git -C "$r" rev-parse HEAD)" = "$commit" ] || { echo "error: $r is not at $commit" >&2; exit 1; }
cmake -S "$r" -B "$r/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON
cmake --build "$r/build" --target llama llama-tokenize llama-server
g++ -O2 -std=c++17 tools/ref_dump.cpp -I"$r/include" -I"$r/ggml/include" \
    "$r/build/src/libllama.a" "$r/build/ggml/src/libggml.a" "$r/build/ggml/src/libggml-cpu.a" \
    "$r/build/ggml/src/libggml-base.a" -fopenmp -lpthread -ldl -o "$build/ref_dump"
g++ -O2 -std=c++17 tools/ref_mtp.cpp -I"$r/include" -I"$r/src" -I"$r/common" -I"$r/ggml/include" -I"$r/vendor" \
    "$r/build/common/libllama-common.a" "$r/build/common/libllama-common-base.a" "$r/build/src/libllama.a" \
    "$r/build/ggml/src/libggml.a" "$r/build/ggml/src/libggml-cpu.a" "$r/build/ggml/src/libggml-base.a" \
    -fopenmp -lpthread -ldl -o "$build/ref_mtp"
