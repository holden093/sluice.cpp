#!/bin/bash
# Compiles vk_gemm.comp for the tile configurations bench.cpp tries (tile TMTxTNT, group WGMxWGN) in a
# container, as src/shaders/build.sh does. Output: build/sycl/vk_gemm_<TMT>x<TNT>_<WGM>x<WGN>.spv
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$repo/build/sycl"
podman run --rm --network=host --security-opt label=disable -v "$repo:/r" docker.io/library/alpine:3.22 sh -euc '
    apk add --no-cache glslang spirv-tools >/dev/null
    glslangValidator --version | head -1
    cd /r
    for c in "2 2 2 2" "2 2 4 4" "4 2 2 4" "2 4 4 2" "4 4 2 2" "4 4 4 2" "4 4 2 4" "4 4 4 4" "1 4 8 2" "2 1 4 8"; do
        set -- $c
        o=build/sycl/vk_gemm_$1x$2_$3x$4.spv
        glslangValidator -V --target-env vulkan1.3 -DTMT=$1 -DTNT=$2 -DWGM=$3 -DWGN=$4 -o $o tools/sycl/vk_gemm.comp >/dev/null
        spirv-val --target-env vulkan1.3 $o
        echo $o
    done
'
