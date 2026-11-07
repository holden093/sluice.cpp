#!/bin/bash
# Compiles the shaders in a container, because the host has no compiler. Mounts only this
# directory and writes the .spv files next to their sources. They are committed, so the
# trial runs without podman.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
podman run --rm --network=host --security-opt label=disable -v "$here:/src" docker.io/library/alpine:3.22 sh -euc '
    apk add --no-cache glslang spirv-tools >/dev/null
    glslangValidator --version | head -1
    cd /src
    for s in score reduce softmax mix mix_sum; do
        glslangValidator -V --target-env vulkan1.2 -o $s.spv $s.comp
        spirv-val --target-env vulkan1.2 $s.spv
    done
'
