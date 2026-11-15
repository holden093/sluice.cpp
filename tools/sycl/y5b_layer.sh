#!/bin/bash
# Y5b: times the routed-expert matrices of one layer (default: the committed layer-18 fixture) for the kernel configurations given,
# alternating them for ROUNDS rounds, with the GPU clock (xe sysfs, read only) and the load average recorded per run.
# Usage: tools/sycl/y5b_layer.sh OUTFILE "VARIANTS" [ROUNDS]     e.g. out.txt "9 16 17 18" 3
# Env: HARNESS (default build-sycl/test_sycl_kernels, which has the SYCL_LAYER_ONLY / SYCL_LAYER_NOSAMPLE modes),
#      DUMP, N, IL (layer case), REST (seconds before a run, default 25), MODEL.
cd "$(dirname "$0")/../.."
export LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib
out=$1; variants=$2; rounds=${3:-3}
M=${MODEL:-models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf}; H=${HARNESS:-build-sycl/test_sycl_kernels}
FREQ=/sys/class/drm/card1/device/tile0/gt0/freq0
for r in $(seq 1 "$rounds"); do
  for v in $variants; do
    sleep "${REST:-25}"
    f=$(mktemp build/y5b/freq.XXXXXX)
    ( while :; do echo "$(date +%s.%N) $(cat $FREQ/act_freq) $(cat $FREQ/throttle/reasons)"; sleep 0.02; done ) > "$f" & sp=$!
    l0=$(cut -d' ' -f1 /proc/loadavg); ad=$(cat /sys/class/power_supply/ADP1/online); t0=$(date +%s.%N)
    raw=$(SYCL_LAYER_ONLY=1 SYCL_LAYER_NOSAMPLE=1 SYCL_CHECK_TIME=1 SYCL_LAYER_VARIANT=$v SYCL_LAYER_DUMP=${DUMP:-tests/data/experts-l18-1314.i32} SYCL_LAYER_N=${N:-1314} SYCL_LAYER_IL=${IL:-18} \
      timeout 600 "$H" "$M" 2>&1)
    res=$(echo "$raw" | grep -a "TIME layer " | grep -av "layer-sum\|gate+up" | sed -E 's/.*TIME layer ([a-z0-9_]+) layer [0-9]+ ([a-z]+) type.* ([0-9.]+) us back-to-back, ([0-9.]+) TOPS.*/\2 \3us \4TOPS/' | tr '\n' ';')
    fuse=$(echo "$raw" | grep -ao 'two sk_mm_experts launches [0-9.]* us, sk_mm_experts2 [0-9.]* us' | tr '\n' ';')
    t1=$(date +%s.%N); kill $sp; wait $sp 2>/dev/null
    cl=$(awk -v a=$t0 -v b=$t1 '{ if ($1>=a+(b-a)*0.4 && $1<=b && $2>0) {x[++k]=$2; rr[$3]=1} } END { n=asort(x); s=""; for (q in rr) s=s q ","; if (n) printf "clk_med %d min %d max %d reasons %s", x[int((n+1)/2)], x[1], x[n], s; else printf "clk none" }' "$f")
    rm -f "$f"
    echo "round=$r variant=$v adp=$ad load1m=$l0 $cl | $res fuse: $fuse" >> "$out"
  done
done
