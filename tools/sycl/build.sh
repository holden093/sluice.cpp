#!/bin/bash
# Compiles one SYCL source inside the oneAPI container (the host has no compiler).
# Usage: tools/sycl/build.sh <source.cpp> <output binary> [extra compiler flags...]
# The repository is mounted at its own path; outputs go to build/sycl/.
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
src=$1; out=$2; shift 2
exec podman run --rm --security-opt label=disable -v "$repo:$repo" -w "$repo" \
    docker.io/intel/oneapi-basekit:latest bash -c \
    'source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; icpx -fsycl -O3 -std=c++17 "$@"' _ "$src" -o "$out" "$@"
