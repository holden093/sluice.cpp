#!/bin/bash
# Cache size sweep on one prompt. Both engines generate past end of turn, so they
# do the same work. Usage: tools/bench_cache.sh model.gguf prompt.ids [ref_dump]
set -u
model=$1; prompt=$2; ref=${3:-}
n_gen=300
# a user's config file must not change what is measured: --no-config, and an empty XDG_CONFIG_HOME for an older binary
export XDG_CONFIG_HOME=$(mktemp -d)
trap 'rmdir "$XDG_CONFIG_HOME"' EXIT

run() {
    echo "=== $1"; shift
    "$@" 2>&1 >/dev/null | grep -E '^(prompt|generation|cache|experts|nvme|peak|ref prompt)'
}

if [ -n "$ref" ]; then
    run "llama.cpp, $n_gen tokens" "$ref" "$model" "$prompt" "$n_gen" 512 build/bench_ref
fi
for mib in 16000 8192 4096 2048; do
    run "engine, cache $mib MiB, $n_gen tokens" \
        build/sluice --no-config -m "$model" --tokens "$prompt" -n "$n_gen" --temp 0 --ignore-eos -c 4096 --cache-mib "$mib" --stats
done
