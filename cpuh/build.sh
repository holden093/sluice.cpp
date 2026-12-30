#!/bin/bash
# Q4.10k-d-draft: builds a standalone functional-check binary of the SYCL kernels for the OpenCL CPU device (carl has no Level Zero GPU): sy_queue() comes from cpuh/shim.cpp; the rest is the sluice
# kernel sources, JIT (spir64) with one module a kernel (the joint_matrix kernels cannot be built for this device, the others can).
# usage: cpuh/build.sh OUT TEST.cpp   (KD_SRC=dir of src and KD_OBJ=object dir for the mutation copies of cpuh/mutants.sh)
set -e
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
cd "$(dirname "$0")/.."
out=$1; shift
SRC=${KD_SRC:-src}; OBJ=${KD_OBJ:-cpuh/obj}
mkdir -p $OBJ
for c in util tables; do [ $OBJ/$c.o -nt $SRC/$c.c ] || gcc -O2 -march=native -c -I$SRC $SRC/$c.c -o $OBJ/$c.o; done
FL="-fsycl -O2 -std=c++17 -fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Xspirv-translator -spirv-ext=+SPV_KHR_integer_dot_product -march=native -I$SRC -I$SRC/sycl -fsycl-device-code-split=per_kernel"
for f in $SRC/sycl/kernels.cpp $SRC/sycl/kernels_misc.cpp $SRC/sycl/kernels_attn.cpp $SRC/sycl/sycl_guard.cpp $SRC/sycl/kernels_pack.cpp cpuh/shim.cpp; do
    [ -f $f ] || continue
    o=$OBJ/$(basename $f .cpp).o
    if [ ! -f $o ] || [ $f -nt $o ] || [ -n "$(find $SRC/sycl -name '*.h*' -newer $o | head -1)" ]; then icpx $FL -c $f -o $o; fi
done
icpx $FL "$@" $OBJ/*.o -o $out -lm -lpthread
