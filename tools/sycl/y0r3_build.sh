#!/bin/bash
# Builds tools/sycl/y0r3.cpp with the engine's quant.c/tables.c/util.c (C11) into build/y0/y0r3 in the oneAPI container.
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
exec podman run --rm --security-opt label=disable -v "$repo:$repo" -w "$repo" \
    docker.io/intel/oneapi-basekit:latest bash -c '
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
set -x
mkdir -p build/y0/obj
for f in quant tables util; do icpx -x c -std=gnu11 -O3 -fno-math-errno -march=native -Isrc -c src/$f.c -o build/y0/obj/$f.o; done
icpx -fsycl -O3 -std=c++17 -march=native -Isrc tools/sycl/y0r3.cpp build/y0/obj/quant.o build/y0/obj/tables.o build/y0/obj/util.o -lze_loader -lm -o build/y0/y0r3'
