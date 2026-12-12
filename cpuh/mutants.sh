#!/bin/bash
# Q4.10k-d-draft: mutation checks of tests/test_sycl_pack.cpp on disposable copies of src/ (cpuh/mut/), each deleted after its log is saved. usage: cpuh/mutants.sh LOGDIR
set -u
cd "$(dirname "$0")/.."
L=$1; mkdir -p $L
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
run() { # name file sed-expression
    rm -rf cpuh/mut cpuh/mutobj; mkdir -p cpuh/mut; cp -r src cpuh/mut/src
    sed -i "$3" cpuh/mut/src/sycl/$2
    if cmp -s src/sycl/$2 cpuh/mut/src/sycl/$2; then echo "$1: the mutation changed nothing" | tee $L/$1.log; return; fi
    KD_SRC=cpuh/mut/src KD_OBJ=cpuh/mutobj cpuh/build.sh cpuh/mut_test tests/test_sycl_pack.cpp > $L/$1.build.log 2>&1 || { echo "$1: build failed" | tee $L/$1.log; return; }
    ONEAPI_DEVICE_SELECTOR=opencl:cpu timeout 1200 ./cpuh/mut_test > $L/$1.log 2>&1; echo "exit $?" >> $L/$1.log
    echo "$1: $(grep -c ^FAIL $L/$1.log) FAIL lines, $(tail -n 1 $L/$1.log)"
}
run m1_pack_transpose kernels_pack.cpp 's/tl\[m2 \* 16 + k2l\]/tl[k2l * 16 + m2]/'
run m2_dp_index kernels_misc.cpp 's/dp\[(pb + j \* SPB + lane) \* 16 + c\] = \*ds;/dp[(pb + j * SPB + lane) * 16 + c + 1] = *ds;/'
run m3_xs_sum kernels_misc.cpp 's/for (int k = 0; k < 32; k++) sum += qs\[lane \* 32 + k\];/for (int k = 0; k < 31; k++) sum += qs[lane * 32 + k];/'
run m4_no_zero_fill kernels_misc.cpp 's/for (uint32_t u = lane; u < subs \* 8; u += 16) bp\[(pb + u \/ 8) \* 128 + (u % 8) \* 16 + c\] = 0;//'
run m5_bf16_round kernels_pack.cpp 's/(u + (0x7fffu + ((u >> 16) \& 1u))) >> 16/(u + 0x7fffu) >> 16/'
run m6_d_scale kernels_misc.cpp 's/if (lane == 0) dq\[row \* nblk + j\] = \*ds;/if (lane == 0) dq[row * nblk + j] = *ds * 1.0001f;/'
# round 2: the stale-handle death case (ctest sycl_pack_stale runs the binary with the argument stale and wants the lifetime message)
run_stale() { # name sed-expression
    rm -rf cpuh/mut cpuh/mutobj; mkdir -p cpuh/mut; cp -r src cpuh/mut/src
    sed -i "$2" cpuh/mut/src/sycl/kernels.cpp
    if cmp -s src/sycl/kernels.cpp cpuh/mut/src/sycl/kernels.cpp; then echo "$1: the mutation changed nothing" | tee $L/$1.log; return; fi
    KD_SRC=cpuh/mut/src KD_OBJ=cpuh/mutobj cpuh/build.sh cpuh/mut_test tests/test_sycl_pack.cpp > $L/$1.build.log 2>&1 || { echo "$1: build failed" | tee $L/$1.log; return; }
    ONEAPI_DEVICE_SELECTOR=opencl:cpu timeout 600 ./cpuh/mut_test stale > $L/$1.log 2>&1; echo "exit $?" >> $L/$1.log
    if grep -q "is used in stage" $L/$1.log; then echo "$1: SURVIVED (the lifetime message appeared)"; else echo "$1: caught (no lifetime message: $(tail -n 2 $L/$1.log | tr '\n' ' '))"; fi
}
run_stale m7_no_generation_check '/pk->gen != sk_pack_stage_gen()/d'
rm -rf cpuh/mut cpuh/mutobj cpuh/mut_test
