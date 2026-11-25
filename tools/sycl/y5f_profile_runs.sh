#!/bin/bash
# Y5f: per-class GPU profile runs of two binaries, alternated: files DIR/p-{base,new}-n{1,129}-r{1..REPS}.err (read by y5d_profile.py).
# Usage: y5f_profile_runs.sh DIR REPS BASE_BIN NEW_BIN [cell]    cell: long (default) | real8k
repo=$(cd "$(dirname "$0")/../.." && pwd); cd "$repo"
dir=$1; reps=$2; base=$3; new=$4; cell=${5:-long}
[ "$cell" = real8k ] && { ids=build/igpu/real8k.ids; warm=8320; } || { ids=build/bench/long.ids; warm=1442; }
export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib
mkdir -p "$dir"
for r in $(seq 1 "$reps"); do
  for n in 1 129; do
    for w in base new; do
      [ $(( (r + n) % 2 )) = 1 ] && order="base new" || order="new base"
    done
    for w in $order; do
      bin=$base; [ $w = new ] && bin=$new
      sleep 10
      echo "run r$r n$n $w load $(cut -d' ' -f1-3 /proc/loadavg) adp1 $(cat /sys/class/power_supply/ADP1/online) clk $(cat /sys/class/drm/card1/device/tile0/gt0/freq0/act_freq)" >> "$dir/runs.txt"
      XDG_CONFIG_HOME=/nonexistent-sluice-config SLUICE_GPU_PROFILE=1 "$bin" -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tokens $ids --warm-tokens $warm -n $n --temp 0 -c 131072 -b 2048 --cache-mib 8192 --stats --ignore-eos --draft-max 0 > "$dir/p-$w-n$n-r$r.out" 2> "$dir/p-$w-n$n-r$r.err"
      echo "  rc $? clk-end $(cat /sys/class/drm/card1/device/tile0/gt0/freq0/act_freq)" >> "$dir/runs.txt"
    done
  done
done
