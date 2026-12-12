#!/bin/bash
# Q4.10k-d-draft: kernel launches of the stages the packed inputs change (cpuh/launches.cpp under SYCL_UR_TRACE=2). usage: cpuh/launches.sh   (needs cpuh/launches built)
cd "$(dirname "$0")/.."
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
count() { ONEAPI_DEVICE_SELECTOR=opencl:cpu SYCL_UR_TRACE=2 ./cpuh/launches "$@" 2>&1 | awk '/^BEGIN/{on=1} /^END/{on=0} on && /---> urEnqueueKernelLaunch/{n++} END{print n+0}'; }
for k in 4 3; do echo "bf16 packs for $k products: old $(count bf16_old $k) new $(count bf16_new $k)"; done
for t in 8 12 14; do for e in 16 64; do echo "experts down input, type $t, $e experts: old $(count fused_old $t $e) new $(count fused_new $t $e)"; done; done
