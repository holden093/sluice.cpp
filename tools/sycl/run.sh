#!/bin/bash
# Runs a binary built by build.sh in the oneAPI container with the GPU passed in (no --privileged).
# Usage: tools/sycl/run.sh <binary> [args...]
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
exec podman run --rm --security-opt label=disable --device /dev/dri --group-add keep-groups \
    -v "$repo:$repo" -w "$repo" docker.io/intel/oneapi-basekit:latest bash -c \
    'source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec "$@"' _ "$@"
