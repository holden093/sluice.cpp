#!/bin/bash
# Only for reproducing container results: the host builds natively with tools/sycl/host_build.sh (build-sycl/).
# Builds the engine with the SYCL memory layer (ENGINE_SYCL=ON, ENGINE_VULKAN=OFF) in the oneAPI container and runs ctest.
# Usage: tools/sycl/engine_build.sh [ctest args...]    e.g. -R sycl_mem
# C is built by gcc (C_COMPILER, default gcc), not icx: icx compiles with fast-math, and the icpx link would put Intel's
# libimf expf/exp/logf/powf in place of glibc's, so float results change. The CMake link options therefore carry
# -no-intel-lib=libimf (required). The result is byte-identical to a host --cpu build.
# Env: C_COMPILER (default gcc), BUILD_DIR (default build-sycl-container), MODEL (default models/*.gguf if present, enables the model tests),
#      NO_GPU=1 leaves /dev/dri out (the sycl_mem test then skips). The repository is mounted at its own path.
#
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
build=${BUILD_DIR:-build-sycl-container}
model=${MODEL:-$(ls "$repo"/models/*.gguf 2>/dev/null | head -1 || true)}
dev=(--device /dev/dri --group-add keep-groups)
[ "${NO_GPU:-0}" = 1 ] && dev=()
# seccomp=unconfined is for io_uring: podman's default seccomp profile blocks io_uring_setup, which the io_probe test needs
# (the host's kernel.io_uring_disabled is 0).
# The container driver 1.14.37020 crashes at exit when imported memory is munmapped within about a second of its free;
# the host driver does not. ENGINE_SYCL_UNMAP_DELAY_MS=2000 enables the deferred munmap there.
exec podman run --rm --security-opt label=disable --security-opt seccomp=unconfined -e C_COMPILER -e ENGINE_SYCL_UNMAP_DELAY_MS=2000 "${dev[@]}" -v "$repo:$repo" -w "$repo" \
    docker.io/intel/oneapi-basekit:latest bash -c '
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
build=$1; model=$2; shift 2
set -ex
cmake -S . -B "$build" -G "Unix Makefiles" -DCMAKE_C_COMPILER=${C_COMPILER:-gcc} -DCMAKE_CXX_COMPILER=icpx -DENGINE_SYCL=ON -DENGINE_VULKAN=OFF ${model:+-DENGINE_TEST_MODEL=$model}
cmake --build "$build" -j8
# The host ref_dump/ref_mtp need a newer glibc than the container has: build them here with its gcc, in a separate
# llama.cpp tree (the host tree reference/llama.cpp/build is not touched). Needs the pinned checkout, fetches nothing.
if [ -n "$model" ] && { [ ! -x "$build/ref_dump" ] || [ ! -x "$build/ref_mtp" ]; }; then
    REF_LLAMA_BUILD=reference/llama.cpp/build-container REF_GENERATOR="Unix Makefiles" CMAKE_BUILD_PARALLEL_LEVEL=8 tools/build_reference.sh "$build"
fi
cd "$build" && ctest --output-on-failure "$@"' _ "$build" "$model" "$@"
