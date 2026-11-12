#!/bin/bash
# Summarizes an IGC shader dump directory: per kernel the register file, spill size and instruction counts.
# Make the dump with the L0 driver's compile cache off:
#   NEO_CACHE_PERSISTENT=0 IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> <program>
# Usage: tools/sycl/igc_summary.sh <dir> [name filter]
for f in "$1"/*.asm; do
    name=$(grep -m1 '^//.kernel ' "$f" | awk '{print $2}')
    case "$name" in *"${2:-}"*) ;; *) continue ;; esac
    spill=$(grep -m1 -o '//.spill size [0-9]*' "$f" | awk '{print $3}')
    grf=$(grep -m1 -o 'numGRF=[0-9]*' "$f")
    dpas=$(grep -c -E '^\s*(\([^)]*\) )?dpas' "$f")
    ins=$(grep -m1 '^//.instCount' "$f" | awk '{print $2}')
    echo "${grf} spill=${spill:-0} dpas=${dpas} inst=${ins} $(echo "$name" | sed 's/_ZTSZZN12_GLOBAL__N_18//; s/EvRKNS_6MmArgsEjENKUlRN4sycl3_V17handlerEE_clES7_EUlNS5_7nd_itemILi2EEEE_//')"
done
