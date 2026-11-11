#!/bin/bash
# Alternates the engine's test_gpu timing (mx.comp) with the SYCL Q8_0 kernel, 3 rounds. Usage:
#   tools/sycl/compare.sh <evidence dir>
# Each round: power + load + package temperature, test_gpu (last of 6 submissions of every case, n = 512
# and 2048), SYCL q8 at n = 512 and n = 2048 (median of 5 after 3 warm-ups inside the program).
set -u
repo=$(cd "$(dirname "$0")/../.." && pwd); cd "$repo"
ev=$1
cond() { echo "power: $(cat /sys/class/power_supply/ADP1/online) $(cat /sys/class/power_supply/BAT0/status); $(cat /proc/loadavg); pkg_temp: $(for z in /sys/class/thermal/thermal_zone*; do [ "$(cat $z/type)" = x86_pkg_temp ] && cat $z/temp; done)"; }
for r in 1 2 3; do
    echo "== round $r ==" | tee -a "$ev/compare.log"
    cond | tee -a "$ev/compare.log"
    GPU_CHECK_TIME=1 GPU_CHECK_NMAX=2048 build/test_gpu models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf > "$ev/vk-r$r.out" 2> "$ev/vk-r$r.err"; echo "test_gpu exit $?" | tee -a "$ev/compare.log"
    cond | tee -a "$ev/compare.log"
    for n in 512 2048; do
        tools/sycl/run.sh build/sycl/q8 build/sycl/qkv_q8_0.bin $n > "$ev/sycl-q8-n$n-r$r.out" 2> "$ev/sycl-q8-n$n-r$r.err"; echo "sycl n=$n exit $?" | tee -a "$ev/compare.log"
        cond | tee -a "$ev/compare.log"
    done
done
