#!/bin/bash
# Builds tools/sycl/y0r8.cpp natively on the host into build/y0/y0r8 (needs the oneAPI compiler under /opt/intel/oneapi).
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd); cd "$repo"
export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib
mkdir -p build/y0
/opt/intel/oneapi/compiler/2025.3/bin/icpx -fsycl -O2 -std=c++17 -march=native tools/sycl/y0r8.cpp -lze_loader -o build/y0/y0r8
