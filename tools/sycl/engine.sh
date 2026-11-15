#!/bin/bash
# Runs the SYCL build of the engine (tools/sycl/host_build.sh builds it in build-sycl) with the oneAPI runtime libraries on the
# library path: the binary finds libsycl, libur_loader and libumf only through LD_LIBRARY_PATH (docs/roadmap/phase10-evidence/scout-4).
# Usage: tools/sycl/engine.sh -m models/<model>.gguf -f prompt.txt ...   (same options as build/engine; --cpu runs the CPU path)
# Env: ENGINE_BIN (default build-sycl/engine under the repository).
repo=$(cd "$(dirname "$0")/../.." && pwd)
export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
exec "${ENGINE_BIN:-$repo/build-sycl/engine}" "$@"
