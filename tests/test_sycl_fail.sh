#!/bin/bash
# E5.0: SYCL errors (OUT_OF_RESOURCES, DEVICE_LOST, an asynchronous error) are caught: one error that names the kernel and the memory state, a non-zero exit by
# return (not an abort or a core dump), the terminal restored in --tui. The failures are injected by SLUICE_TEST_SYCL_FAIL=KIND:WHERE[:N] (src/sycl/sycl_guard.cpp;
# KIND oor, lost, async, escape; WHERE a kernel name or #N, the Nth kernel entry). Without it nothing changes. Usage: tests/test_sycl_fail.sh model.gguf [build dir]
set -u
model=$(readlink -f "${1:?usage: tests/test_sycl_fail.sh model.gguf [build dir]}")
build=$(readlink -f "${2:-build}")
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$build/sycl_fail
rm -rf "$out"
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
S="$build/sluice"
here=$(cd "$(dirname "$0")" && pwd)
ids=$here/data/fail_prompt.ids
cd "$out" || exit 1   # a core file would land here

# run NAME SPEC ARGS...: the one-shot path (a prompt of 150 tokens, 2 generated) with the injection SPEC; leaves NAME.err and the exit status in $rc
run() {
    local name=$1 spec=$2; shift 2
    SLUICE_TEST_SYCL_FAIL=$spec "$S" -m "$model" --temp 0 -c 512 --cache-mib 600 --tokens "$ids" -n 2 "$@" >"$name.out" 2>"$name.err"
    rc=$?
}
expect() { # NAME KERNEL WHAT [TEXT]: exit 1, the message names the kernel and the memory state, no abort text, no core
    local name=$1 kernel=$2 what=$3 text=${4:-}
    local e="$name.err" ok=1
    [ $rc -eq 1 ] || { ok=0; echo "  exit $rc, wanted 1 (134 is an abort)"; }
    grep -q "^error: GPU failure$what in $kernel (layer" "$e" || { ok=0; echo "  no 'GPU failure$what in $kernel'"; }
    grep -q "memory: MemAvailable .* GiB, VmRSS .* GiB, VmLck .* GiB, imports [0-9]* live of [0-9]* total" "$e" || { ok=0; echo "  no memory state"; }
    [ -z "$text" ] || grep -q "$text" "$e" || { ok=0; echo "  no '$text'"; }
    grep -qi "terminate called\|Aborted\|core dumped\|uncaught" "$e" && { ok=0; echo "  abort text"; }
    ls core* >/dev/null 2>&1 && { ok=0; echo "  a core file"; }
    [ $ok -eq 1 ]
}

run oor_mm_experts oor:sk_mm_experts:5
expect oor_mm_experts sk_mm_experts "" "OUT_OF_RESOURCES" && grep -q "in sk_mm_experts (layer 4)" oor_mm_experts.err
check "OUT_OF_RESOURCES thrown at the 5th sk_mm_experts (layer 4): named, memory state, exit 1 by return" $?

run oor_attn oor:sk_attn
expect oor_attn sk_attn "" "OUT_OF_RESOURCES"
check "OUT_OF_RESOURCES thrown by sk_attn" $?

run lost_nth lost:#40
expect lost_nth "sk_[a-z0-9_]*" "" "DEVICE_LOST"
check "DEVICE_LOST thrown at the 40th kernel entry" $?

run async_route async:sk_route:2
expect async_route sk_route " (asynchronous)" "OUT_OF_RESOURCES"
check "an asynchronous error recorded at the 2nd sk_route is reported at the next wait" $?

run oor_create oor:gpu_create
expect oor_create gpu_create "" "OUT_OF_RESOURCES"
check "OUT_OF_RESOURCES thrown while the backend is created (gpu_create)" $?

run escape_mm escape:sk_mm:2
{ [ $rc -eq 1 ] && grep -q "^error: uncaught exception outside a guarded GPU entry (last kernel sk_mm): injected" escape_mm.err && ! grep -qi "terminate called\|Aborted\|core dumped" escape_mm.err && ! ls core* >/dev/null 2>&1; }
check "an exception no guard catches reaches the terminate backstop: one line naming the kernel, exit 1, no abort" $?

run lost_first lost:#1
expect lost_first "[a-z0-9_]*" "" "DEVICE_LOST"
check "DEVICE_LOST thrown at the very first kernel entry (at load or the first decode)" $?

run oor_prefill oor:sk_mm:1 --cache-mib 600 -b 64
expect oor_prefill sk_mm "" "OUT_OF_RESOURCES"
check "the batch path (-b 64) reports as well" $?

# no injection: the same run succeeds and prints no failure
SLUICE_TEST_SYCL_FAIL= "$S" -m "$model" --temp 0 -c 512 --cache-mib 600 --tokens "$ids" -n 2 >clean.out 2>clean.err
rc=$?
[ $rc -eq 0 ] && ! grep -q "GPU failure" clean.err
check "without the switch the run is unchanged (exit 0, no failure)" $?

SLUICE_TEST_SYCL_FAIL=bogus "$S" -m "$model" --tokens "$ids" -n 1 >bad.out 2>bad.err
rc=$?
[ $rc -eq 1 ] && grep -q "SLUICE_TEST_SYCL_FAIL=bogus: wanted KIND:WHERE" bad.err
check "a malformed switch is refused" $?

cd "$build/.." || exit 1
for kind in oor lost async; do
    python3 -I "$here/pty_drive.py" "tui_gpufail:$kind" "$S" "$model" "$out" | tee "$out/pty_tui_gpufail_$kind.log"
    check "pty --tui, $kind" "${PIPESTATUS[0]}"
done
exit $fail
