#!/bin/bash
# Run golden prompts for a Qwen4 model under config isolation, model lock, and a 20 GiB systemd scope.
# Usage: tools/run_golden.sh [--dry-run] [--cpu] [-m MODEL] [-b BUILD_DIR] [-o OUT_DIR] [--prompt FILE ...]
# Environment defaults:
#   SLUICE_MODEL   model GGUF path (default: models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf)
#   SLUICE_BUILD   build directory (default: build)
#   SLUICE_GOLDEN_OUT  output directory (default: <build>/golden)
set -eu

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)

dry_run=0
cpu=0
model=${SLUICE_MODEL:-$repo/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
build=${SLUICE_BUILD:-$repo/build}
out=${SLUICE_GOLDEN_OUT:-}
prompts=()

while [ $# -gt 0 ]; do
    case $1 in
        --dry-run) dry_run=1; shift ;;
        --cpu) cpu=1; shift ;;
        -m|--model) model=$2; shift 2 ;;
        -b|--build) build=$2; shift 2 ;;
        -o|--out) out=$2; shift 2 ;;
        --prompt) prompts+=("$2"); shift 2 ;;
        -h|--help)
            sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) echo "run_golden.sh: unknown option: $1" >&2; exit 2 ;;
    esac
done

[ -n "$out" ] || out="$build/golden"
if [ ${#prompts[@]} -eq 0 ]; then
    prompts=("$repo/tests/data/verify_prompt.txt")
fi

if [ "$dry_run" -eq 0 ] || [ -d "$build" ]; then
    mkdir -p "$build"
    . "$repo/tests/isolate_config.sh"
else
    XDG_CONFIG_HOME="$build/xdg-empty"
fi

dev_flags=()
if [ "$cpu" -eq 1 ]; then
    dev_flags+=(--cpu)
fi

if [ "$dry_run" -eq 1 ]; then
    echo "run_golden.sh (dry-run):"
    echo "  XDG_CONFIG_HOME=${XDG_CONFIG_HOME:-<empty>}"
    echo "  model=$model"
    echo "  build=$build"
    echo "  out=$out"
    echo "  lock=$build/model-run.lock"
    echo "  scope=systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 timeout 3600"
    idx=0
    for p in "${prompts[@]}"; do
        idx=$((idx + 1))
        echo "  [$idx] flock $build/model-run.lock systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 timeout 3600 $build/sluice -m $model ${dev_flags[*]} -f $p -n 64 --temp 0 --ignore-eos -c 4096 --cache-mib 6144 --stats > $out/golden_$idx.out 2> $out/golden_$idx.log"
    done
    exit 0
fi

[ -x "$build/sluice" ] || { echo "run_golden.sh: FAIL: $build/sluice not found or not executable" >&2; exit 1; }
[ -f "$model" ] || { echo "run_golden.sh: FAIL: model not found: $model" >&2; exit 1; }
mkdir -p "$out"

idx=0
for p in "${prompts[@]}"; do
    [ -f "$p" ] || { echo "run_golden.sh: FAIL: prompt not found: $p" >&2; exit 1; }
    idx=$((idx + 1))
    echo "run_golden.sh: [$idx/${#prompts[@]}] $p"
    flock "$build/model-run.lock" \
        systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 timeout 3600 \
        "$build/sluice" -m "$model" "${dev_flags[@]+"${dev_flags[@]}"}" -f "$p" -n 64 --temp 0 --ignore-eos -c 4096 --cache-mib 6144 --stats \
        > "$out/golden_$idx.out" 2> "$out/golden_$idx.log"
    if [ "$cpu" -eq 0 ]; then
        python3 -I "$repo/tests/check_gpu_forward.py" "$out/golden_$idx.log"
    fi
done
echo "run_golden.sh: PASS ($idx prompt(s) -> $out)"
