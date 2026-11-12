#!/bin/bash
# Builds the engine with the SYCL memory layer natively on the host (ENGINE_SYCL=ON, ENGINE_VULKAN=OFF) and runs ctest.
# Usage: tools/sycl/host_build.sh [ctest args...]    e.g. -R sycl_mem
# Env: BUILD_DIR (default build-sycl), MODEL (default models/*.gguf if present, enables the model tests).
# Needs the oneAPI compiler under /opt/intel/oneapi. C is built by gcc, not icx (icx uses fast-math), and the CMake
# link options carry -no-intel-lib=libimf, so glibc's expf/exp/logf/powf stay in use (see AGENTS.md).
# Every run of a build-sycl binary needs LD_LIBRARY_PATH as exported below (libumf is found only through it).
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
build=${BUILD_DIR:-build-sycl}
model=${MODEL:-$(ls "$repo"/models/*.gguf 2>/dev/null | head -1 || true)}
export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
set -x
cmake -S . -B "$build" -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2025.3/bin/icpx \
    -DENGINE_SYCL=ON -DENGINE_VULKAN=OFF ${model:+-DENGINE_TEST_MODEL=$model}
cmake --build "$build" -j8
if [ -n "$model" ] && { [ ! -x "$build/ref_dump" ] || [ ! -x "$build/ref_mtp" ]; }; then
    tools/build_reference.sh "$build"
fi
cd "$build" && ctest --output-on-failure "$@"
