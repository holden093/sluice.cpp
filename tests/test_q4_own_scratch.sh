#!/bin/bash
# KO-BF16-TUNE F1: the device scratch of the own BF16 kernels (SLUICE_BF16_OWN=1) is reserved once by gpu_create and allocated once, at the first own product (docs/dev/sycl-kernels.md).
# A and B: the warm 1,314-token antirez prompt at -b 1314 -c 1378 (drafting at its default, so the GPU head's eh_proj runs over 4 x 1,314 rows), with SLUICE_SLOW_DIAG=1:
#   A, switch on: one load line with 43515904 + 5466240 bytes for batches of up to 1314 tokens, and after the warm batch and the timed batch the line
#      "slowdiag own bf16 scratch: reserved 43515904 + 5466240 bytes, held 48982144 bytes, 2 allocations, 0 frees" (a regrowth between the passes, or a bound one row short, which dies at
#      the 260 x 8192 split-K product, fails it);
#   B, switch unset: no load line and no scratch line (nothing is reserved).
# C: switch on, load only (-p hi -n 1) at the default -b (2048) with -c 1378: the load line with 45613056 + 5732480 bytes for batches of up to 1378 tokens. The bound is the smaller of
#    -b and -c: a bound of -b alone prints 67108864 + 8519680 bytes and 2048 tokens and fails C; a bound of -c alone prints 1378 tokens at -b 1314 and fails A.
# Usage: tests/test_q4_own_scratch.sh <antirez .gguf> <build dir> <oracle dir>. Skips (77) without the model or the oracle's p1314.ids.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
here=$(cd "$(dirname "$0")" && pwd)
if [ ! -f "$model" ] || [ ! -f "$oracle/p1314.ids" ]; then
    echo "no antirez model or $oracle/p1314.ids: skipped"
    exit 77
fi
. "$here/isolate_config.sh"
work=$build/q4_own_scratch_work
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
fail() { echo "q4_gpu_antirez_own_scratch ($1): FAIL ($2)"; exit 1; }

# run NAME [ENV=VALUE...]: the log is $work/NAME.log
run() {
    local name=$1
    shift
    local rc=0
    env -u SLUICE_BF16_OWN SLUICE_SLOW_DIAG=1 "$@" "$build/sluice" -m "$model" --tokens "$oracle/p1314.ids" --warm-tokens 1346 -n 4 --temp 0 --ignore-eos -b 1314 -c 1378 --cache-mib 6144 --stats \
        > "$work/$name.out" 2> "$work/$name.log" || rc=$?
    if [ "$rc" != 0 ]; then tail -5 "$work/$name.log"; fail "$name" "rc $rc"; fi
}

run on SLUICE_BF16_OWN=1
run off

# A
load='gpu         own BF16 kernels (SLUICE_BF16_OWN=1): 43515904 + 5466240 bytes of device scratch (packed inputs + split-K partials) reserved for batches of up to 1314 tokens, allocated at the first own product'
[ "$(grep -c 'own BF16 kernels' "$work/on.log")" = 1 ] || fail A "$(grep -c 'own BF16 kernels' "$work/on.log") load lines of the own kernels, want 1"
grep -qxF "$load" "$work/on.log" || fail A "the load line is not: $load (it is: $(grep 'own BF16 kernels' "$work/on.log"))"
want='slowdiag own bf16 scratch: reserved 43515904 + 5466240 bytes, held 48982144 bytes, 2 allocations, 0 frees'
ns=$(grep -c '^slowdiag own bf16 scratch:' "$work/on.log" || true)
[ "$ns" -ge 2 ] || fail A "$ns scratch lines, want at least 2 (the warm batch and the timed batch)"
nok=$(grep -cxF "$want" "$work/on.log" || true)
[ "$nok" = "$ns" ] || fail A "$((ns - nok)) of $ns scratch lines are not '$want': $(grep '^slowdiag own bf16 scratch:' "$work/on.log" | grep -vxF "$want" | head -3)"
echo "A: switch on: the load line and $ns scratch lines with 48982144 bytes held, 2 allocations, 0 frees: ok"

# B
! grep -q 'own BF16 kernels' "$work/off.log" || fail B "a load line of the own kernels with the switch unset"
! grep -q 'slowdiag own bf16 scratch' "$work/off.log" || fail B "a scratch line with the switch unset"
grep -q '^slowdiag n=1314' "$work/off.log" || fail B "no slowdiag line of the 1,314-token batch (SLUICE_SLOW_DIAG not in effect)"
echo "B: switch unset: no reservation: ok"

# C (load only: the line is printed when the GPU backend is created; the short prompt stays below 64 inputs, so no own product runs)
rc=0
env -u SLUICE_SLOW_DIAG SLUICE_BF16_OWN=1 "$build/sluice" -m "$model" -p hi -n 1 --temp 0 -c 1378 --cache-mib 6144 > "$work/ctx.out" 2> "$work/ctx.log" || rc=$?
if [ "$rc" != 0 ]; then tail -5 "$work/ctx.log"; fail C "rc $rc"; fi
loadc='gpu         own BF16 kernels (SLUICE_BF16_OWN=1): 45613056 + 5732480 bytes of device scratch (packed inputs + split-K partials) reserved for batches of up to 1378 tokens, allocated at the first own product'
[ "$(grep -c 'own BF16 kernels' "$work/ctx.log")" = 1 ] || fail C "$(grep -c 'own BF16 kernels' "$work/ctx.log") load lines of the own kernels, want 1"
grep -qxF "$loadc" "$work/ctx.log" || fail C "the load line is not: $loadc (it is: $(grep 'own BF16 kernels' "$work/ctx.log"))"
echo "C: switch on, -c 1378 below the default -b: reserved for batches of up to 1378 tokens: ok"
clean_dumps "$build" "$work"
echo "q4_gpu_antirez_own_scratch: ok"
