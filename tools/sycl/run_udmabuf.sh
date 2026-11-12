#!/bin/bash
# Like run.sh, plus /dev/udmabuf passed in (Y0 round-2 probe only; run.sh stays unchanged).
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
exec podman run --rm --security-opt label=disable --device /dev/dri --device /dev/udmabuf --group-add keep-groups \
    -v "$repo:$repo" -w "$repo" docker.io/intel/oneapi-basekit:latest bash -c \
    'source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec "$@"' _ "$@"
