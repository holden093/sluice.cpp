#!/bin/bash
# Compiles the shaders in a container, because the host has no compiler. Mounts only this
# directory and writes the .spv files next to their sources. They are committed, so the
# trials run without podman.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
podman run --rm --network=host --security-opt label=disable -v "$here:/src" docker.io/library/alpine:3.22 sh -euc '
    apk add --no-cache glslang spirv-tools >/dev/null
    glslangValidator --version | head -1
    cd /src
    build() { glslangValidator -V --target-env vulkan1.2 "$@"; }
    for s in score reduce softmax mix mix_sum route act combine gdn rmsnorm touch; do
        build -o $s.spv $s.comp
    done
    for t in f32 q8_0 iq3_s iq4_xs q6_k; do
        T=$(echo $t | tr a-z A-Z)
        build -DTYPE_$T -o mv_$t.spv mv.comp
    done
    for f in *.spv; do spirv-val --target-env vulkan1.2 $f; done
'
