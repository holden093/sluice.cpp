#!/bin/bash
# Compiles the engine's GPU shaders in a container, because the host has no compiler. Mounts
# only this directory and writes the .spv files next to their sources. They are committed,
# and CMake embeds them in the engine (cmake/embed_spv.cmake), so building needs no podman.
# Run this after changing a shader.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
podman run --rm --network=host --security-opt label=disable -v "$here:/src" docker.io/library/alpine:3.22 sh -euc '
    apk add --no-cache glslang spirv-tools >/dev/null
    glslangValidator --version | head -1
    cd /src
    build() { glslangValidator -V --target-env vulkan1.3 "$@" >/dev/null || { glslangValidator -V --target-env vulkan1.3 "$@"; exit 1; }; }
    for s in quant rmsnorm ew conv gdn gdn2 rope attn_score attn_reduce attn_softmax attn_mix route combine; do
        build -o $s.spv $s.comp
    done
    for t in f32 q8_0 iq3_s iq4_xs q6_k; do
        build -DTYPE_$(echo $t | tr a-z A-Z) -o mm_$t.spv mm.comp
        build -DTYPE_$(echo $t | tr a-z A-Z) -DNT=1 -o mv_$t.spv mm.comp
    done
    for t in q8_0 iq3_s iq4_xs q6_k; do
        build -DTYPE_$(echo $t | tr a-z A-Z) -o mt_$t.spv mt.comp
    done
    for t in q8_0 iq3_s iq4_xs; do
        build -DTYPE_$(echo $t | tr a-z A-Z) -o mx_$t.spv mx.comp
    done
    for f in *.spv; do spirv-val --target-env vulkan1.3 $f; done
    ls *.spv | wc -l
'
