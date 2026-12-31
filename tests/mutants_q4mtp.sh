#!/bin/bash
# Q4.9f-c-draft: nine mutants on disposable copies (under $WORK, removed on exit): m1-m5, m8, m9 of the GPU head's tree, each built JIT and run under SDE on a tiny .sluice XE2 qwen4exp model; m6, m7 of src/sycl/mtp_vocab.h, built with g++ (docs/dev/testing.md).
# usage: TINY=<set> [MODEL=<tiny-xe2.sluice>] [IDS=<p44.ids>] [SDE_DIR=<dir of sde64>] [WORK=<dir>] [ONLY=<mutant>] tests/mutants_q4mtp.sh LOGDIR
cd "$(dirname "$0")/.."
L=$(realpath -m "$1"); mkdir -p $L
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
[ -z "${SDE_DIR:-}" ] || export PATH=$PATH:$SDE_DIR
T=${TINY:?set TINY to the tiny Qwen4 set (tools/tiny/make_tiny.sh)}
MODEL=${MODEL:-$T/tiny-xe2.sluice}
IDS=${IDS:-$T/oracle/p44.ids}
W=${WORK:-$(realpath -m ..)/mutants_q4mtp.work} # the disposable copies, outside the tree
trap 'rm -rf "$W"' EXIT
command -v sde64 >/dev/null || echo "note: no sde64 in PATH (SDE_DIR): a machine without AVX-VNNI-INT8 needs it"
model_ran=0
model_skipped=0
unit_ran=0
run() { # name file sed-expression vocab
    if [ -n "${ONLY:-}" ] && [ "$ONLY" != "$1" ]; then return; fi
    if [ ! -f "$MODEL" ] || [ ! -f "$IDS" ]; then
        echo "$1: skipped (missing tiny .sluice XE2 qwen4exp fixture $MODEL or token ids $IDS; GPU MTP requires XE2_* routed experts)" | tee "$L/$1.log"
        model_skipped=1
        return
    fi
    model_ran=1
    rm -rf "$W"; mkdir -p "$W/tree"
    rsync -a --exclude '/build*/' --exclude '.git' --exclude 'cpuh' ./ "$W/tree/"
    sed -i "$3" "$W/tree/$2"
    if cmp -s $2 "$W/tree/$2"; then echo "$1: the mutation changed nothing" | tee $L/$1.log; return; fi
    (mkdir "$W/tree/build" && cd "$W/tree/build" && cmake .. -DCMAKE_BUILD_TYPE=Release -DSLUICE_MARCH=lunarlake -DSLUICE_SYCL_TARGET= -DSLUICE_TEST_TINY_QWEN4=$T > $L/$1.cmake.log 2>&1 && make -j4 test_sycl_q4mtp > $L/$1.build.log 2>&1) || { echo "$1: build failed" | tee $L/$1.log; return; }
    ( cd "$W/tree/build"; SLUICE_Q4_MTP_VOCAB=$4 ONEAPI_DEVICE_SELECTOR=opencl:cpu timeout 3000 sde64 -lnl -- ./test_sycl_q4mtp "$MODEL" "$IDS" 6 3 ) > $L/$1.log 2>&1; echo "exit $?" >> $L/$1.log
    echo "$1: $(grep -c '^FAIL' $L/$1.log) FAIL lines, $(grep -v mlock2 $L/$1.log | tail -n 2 | tr '\n' ' ')"
}
run m1_hnorm_stream src/sycl/gpu_q4_mtp.inc 's/m->hnorm + (size_t)s \* (size_t)D/m->hnorm/' 0
run m2_head_slot src/sycl/gpu_sycl.cpp 's/: &m->slots\[m->head_slot\]; \/\/ Q4.9f-c-draft hook C2/: \&m->slots[0]; \/\/ Q4.9f-c-draft hook C2/' 0
run m3_expert_table src/sycl/gpu_sycl.cpp 's/hl->mem_down + (size_t)uniq\[i\] \* hl->expert_bytes_down/hl->mem_down + (size_t)(uniq[i] ^ 1) * hl->expert_bytes_down/' 0
run m4_vocab_rows src/sycl/gpu_q4_mtp.inc 's/m->output.data + (size_t)mv.v.ids\[i\] \* rb/m->output.data + (size_t)mv.v.ids[(i + 1) % K] * rb/' 256
run m5_vocab_no_reset src/sycl/gpu_q4_mtp.inc 's/if (!mv.v.current(m->n_vocab, m->mtp_epoch) || pos0 == 0) mv.v.reset(m->n_vocab, m->mtp_epoch);/if (mv.v.vocab == 0) mv.v.reset(m->n_vocab, m->mtp_epoch);/' 256
run m8_state_load_no_epoch src/model.c '/^static void mtp_state_load/,/^}/ s/m->mtp_epoch++;/;/' 256
run m9_fill_no_epoch src/model.c '/^static void mtp_fill/,/^}/ s/m->mtp_epoch++;/;/' 256
# the host state on its own (AddressSanitizer + UBSan): a removed bound check, and a reset that keeps the old counts
unit() { # name file sed-expression
    if [ -n "${ONLY:-}" ] && [ "$ONLY" != "$1" ]; then return; fi
    unit_ran=1
    rm -rf "$W"; mkdir -p "$W/tree/src/sycl" "$W/tree/tests"
    cp src/sycl/mtp_vocab.h "$W/tree/src/sycl/"; cp tests/test_mtp_vocab.cpp "$W/tree/tests/"
    sed -i "$3" "$W/tree/$2"
    if cmp -s $2 "$W/tree/$2"; then echo "$1: the mutation changed nothing" | tee $L/$1.log; return; fi
    g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-sanitize-recover=all -I"$W/tree/src" "$W/tree/tests/"test_mtp_vocab.cpp -o "$W/tree/t" > $L/$1.build.log 2>&1 || { echo "$1: build failed" | tee $L/$1.log; return; }
    "$W/tree/t" > $L/$1.log 2>&1; echo "exit $?" >> $L/$1.log
    echo "$1: $(grep -c 'FAIL\|ERROR: AddressSanitizer\|runtime error' $L/$1.log) failure lines, $(tail -n 1 $L/$1.log)"
}
unit m6_vocab_no_bound src/sycl/mtp_vocab.h 's/if (tokens\[t\] < 0 || tokens\[t\] >= vocab) return false;/if (false) return false;/'
unit m7_vocab_no_clear src/sycl/mtp_vocab.h 's/count.assign((size_t)(n_vocab > 0 ? n_vocab : 0), 0.0f);/count.resize((size_t)(n_vocab > 0 ? n_vocab : 0));/'
if [ "$model_ran" = 0 ] && [ "$unit_ran" = 0 ] && [ "$model_skipped" = 1 ]; then exit 77; fi
