#!/bin/bash
# Three rounds, alternated across backends: oneDNN int8 (event median + back-to-back), SYCL joint_matrix
# and Vulkan cooperative-matrix GEMMs (the best configuration of round 1 and two others), at 4096 and 2048.
# Usage: tools/sycl/gemm_rounds.sh <evidence dir>
set -u
repo=$(cd "$(dirname "$0")/../.." && pwd); cd "$repo"
ev=$1; CF="4x2_2x4 2x4_4x2 2x2_4x4"
for r in 1 2 3; do
    echo "== round $r: power $(cat /sys/class/power_supply/ADP1/online) $(cat /sys/class/power_supply/BAT0/status), $(cat /proc/loadavg)" | tee -a "$ev/rounds.log"
    for S in 4096 2048; do
        tools/sycl/run.sh build/sycl/dnnl_int8 $S > "$ev/dnnl-$S-r$r.out" 2> "$ev/dnnl-$S-r$r.err"; echo "dnnl $S exit $?" >> "$ev/rounds.log"
        tools/sycl/run.sh build/sycl/bench sel $S $CF > "$ev/jm-$S-r$r.out" 2> "$ev/jm-$S-r$r.err"; echo "jm $S exit $?" >> "$ev/rounds.log"
        build/sycl/vk_gemm $S $CF > "$ev/vk-$S-r$r.out" 2> "$ev/vk-$S-r$r.err"; echo "vk $S exit $?" >> "$ev/rounds.log"
    done
done
