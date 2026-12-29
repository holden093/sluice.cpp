#!/bin/bash
# KO-BF16-TUNE F1: the device scratch of the own BF16 kernels is reserved once by gpu_create and allocated once, at the first own product (docs/dev/sycl-kernels.md). Since KO-BF16-SWITCH W1
# the own kernels are the default (SLUICE_BF16_OWN unset); SLUICE_BF16_OWN=0 turns them off.
# A and B: the warm 1,314-token antirez prompt at -b 1314 -c 1378 (drafting at its default, so the GPU head's eh_proj runs over 4 x 1,314 rows), with SLUICE_SLOW_DIAG=1:
#   A, SLUICE_BF16_OWN unset (the default): one load line with 43515904 + 5466240 bytes for batches of up to 1314 tokens, and after the warm batch and the timed batch the line
#      "slowdiag own bf16 scratch: reserved 43515904 + 5466240 bytes, held 48982144 bytes, 2 allocations, 0 frees" (a regrowth between the passes, or a bound one row short, which dies at
#      the 260 x 8192 split-K product, fails it);
#   B, SLUICE_BF16_OWN=0: no load line and no scratch line (nothing is reserved).
# C: SLUICE_BF16_OWN unset, load only (-p hi -n 1) at the default -b (2048) with -c 1378: the load line with 45613056 + 5732480 bytes for batches of up to 1378 tokens. The bound is the smaller of
#    -b and -c: a bound of -b alone prints 67108864 + 8519680 bytes and 2048 tokens and fails C; a bound of -c alone prints 1378 tokens at -b 1314 and fails A.
# D: as C with SLUICE_BF16_OWN=1 (the switch of before KO-BF16-SWITCH W1): the same exact load line.
# E: as C with SLUICE_BF16_OWN=2 (a set value that is neither 0 nor 1): the same exact load line.
# F: as C with SLUICE_BF16_OWN=off (a value a user may write expecting the kernels off; only exactly 0 turns them off): the same exact load line.
# G: as C with SLUICE_BF16_OWN set to the empty value: the same exact load line.
# D, E, F and G guard the reservation for set values other than 0: a reservation skipped for any of them while the kernels run would grow the blocks inside a prompt (the F1 slow-mode case).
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

run on
run off SLUICE_BF16_OWN=0

# A
load='gpu         own BF16 kernels: 43515904 + 5466240 bytes of device scratch (packed inputs + split-K partials) reserved for batches of up to 1314 tokens, allocated at the first own product'
[ "$(grep -c 'own BF16 kernels' "$work/on.log")" = 1 ] || fail A "$(grep -c 'own BF16 kernels' "$work/on.log") load lines of the own kernels, want 1"
grep -qxF "$load" "$work/on.log" || fail A "the load line is not: $load (it is: $(grep 'own BF16 kernels' "$work/on.log"))"
want='slowdiag own bf16 scratch: reserved 43515904 + 5466240 bytes, held 48982144 bytes, 2 allocations, 0 frees'
ns=$(grep -c '^slowdiag own bf16 scratch:' "$work/on.log" || true)
[ "$ns" -ge 2 ] || fail A "$ns scratch lines, want at least 2 (the warm batch and the timed batch)"
nok=$(grep -cxF "$want" "$work/on.log" || true)
[ "$nok" = "$ns" ] || fail A "$((ns - nok)) of $ns scratch lines are not '$want': $(grep '^slowdiag own bf16 scratch:' "$work/on.log" | grep -vxF "$want" | head -3)"
echo "A: SLUICE_BF16_OWN unset (the default): the load line and $ns scratch lines with 48982144 bytes held, 2 allocations, 0 frees: ok"

# B
! grep -q 'own BF16 kernels' "$work/off.log" || fail B "a load line of the own kernels with SLUICE_BF16_OWN=0"
! grep -q 'slowdiag own bf16 scratch' "$work/off.log" || fail B "a scratch line with SLUICE_BF16_OWN=0"
grep -q '^slowdiag n=1314' "$work/off.log" || fail B "no slowdiag line of the 1,314-token batch (SLUICE_SLOW_DIAG not in effect)"
echo "B: SLUICE_BF16_OWN=0: no reservation: ok"

# C (load only: the line is printed when the GPU backend is created; the short prompt stays below 64 inputs, so no own product runs)
rc=0
env -u SLUICE_SLOW_DIAG -u SLUICE_BF16_OWN "$build/sluice" -m "$model" -p hi -n 1 --temp 0 -c 1378 --cache-mib 6144 > "$work/ctx.out" 2> "$work/ctx.log" || rc=$?
if [ "$rc" != 0 ]; then tail -5 "$work/ctx.log"; fail C "rc $rc"; fi
loadc='gpu         own BF16 kernels: 45613056 + 5732480 bytes of device scratch (packed inputs + split-K partials) reserved for batches of up to 1378 tokens, allocated at the first own product'
[ "$(grep -c 'own BF16 kernels' "$work/ctx.log")" = 1 ] || fail C "$(grep -c 'own BF16 kernels' "$work/ctx.log") load lines of the own kernels, want 1"
grep -qxF "$loadc" "$work/ctx.log" || fail C "the load line is not: $loadc (it is: $(grep 'own BF16 kernels' "$work/ctx.log"))"
echo "C: SLUICE_BF16_OWN unset, -c 1378 below the default -b: reserved for batches of up to 1378 tokens: ok"

# D (KO-BF16-SWITCH W1 round 2): as C with SLUICE_BF16_OWN=1, the way to turn the own kernels on before W1, which a user may still have set: the same exact load line as C
#   (a reservation skipped for an explicit 1 while the kernels run fails it)
rc=0
env -u SLUICE_SLOW_DIAG SLUICE_BF16_OWN=1 "$build/sluice" -m "$model" -p hi -n 1 --temp 0 -c 1378 --cache-mib 6144 > "$work/one.out" 2> "$work/one.log" || rc=$?
if [ "$rc" != 0 ]; then tail -5 "$work/one.log"; fail D "rc $rc"; fi
[ "$(grep -c 'own BF16 kernels' "$work/one.log")" = 1 ] || fail D "$(grep -c 'own BF16 kernels' "$work/one.log") load lines of the own kernels, want 1"
grep -qxF "$loadc" "$work/one.log" || fail D "the load line is not: $loadc (it is: $(grep 'own BF16 kernels' "$work/one.log"))"
echo "D: SLUICE_BF16_OWN=1 (the switch of before W1), -c 1378: the same reservation as C: ok"

# E (KO-BF16-SWITCH W1 round 3): as C with SLUICE_BF16_OWN=2, a set value that is neither 0 nor 1: the same exact load line as C (a reservation kept only for 1 fails it)
rc=0
env -u SLUICE_SLOW_DIAG SLUICE_BF16_OWN=2 "$build/sluice" -m "$model" -p hi -n 1 --temp 0 -c 1378 --cache-mib 6144 > "$work/two.out" 2> "$work/two.log" || rc=$?
if [ "$rc" != 0 ]; then tail -5 "$work/two.log"; fail E "rc $rc"; fi
[ "$(grep -c 'own BF16 kernels' "$work/two.log")" = 1 ] || fail E "$(grep -c 'own BF16 kernels' "$work/two.log") load lines of the own kernels, want 1"
grep -qxF "$loadc" "$work/two.log" || fail E "the load line is not: $loadc (it is: $(grep 'own BF16 kernels' "$work/two.log"))"
echo "E: SLUICE_BF16_OWN=2, -c 1378: the same reservation as C: ok"

# F (KO-BF16-SWITCH W1 round 3): as C with SLUICE_BF16_OWN=off, which does not turn the kernels off (only exactly 0 does): the same exact load line as C
rc=0
env -u SLUICE_SLOW_DIAG SLUICE_BF16_OWN=off "$build/sluice" -m "$model" -p hi -n 1 --temp 0 -c 1378 --cache-mib 6144 > "$work/offword.out" 2> "$work/offword.log" || rc=$?
if [ "$rc" != 0 ]; then tail -5 "$work/offword.log"; fail F "rc $rc"; fi
[ "$(grep -c 'own BF16 kernels' "$work/offword.log")" = 1 ] || fail F "$(grep -c 'own BF16 kernels' "$work/offword.log") load lines of the own kernels, want 1"
grep -qxF "$loadc" "$work/offword.log" || fail F "the load line is not: $loadc (it is: $(grep 'own BF16 kernels' "$work/offword.log"))"
echo "F: SLUICE_BF16_OWN=off, -c 1378: the same reservation as C: ok"

# G (KO-BF16-SWITCH W1 round 4): as C with SLUICE_BF16_OWN set but empty: the same exact load line as C (a reservation skipped for the empty value fails it)
rc=0
env -u SLUICE_SLOW_DIAG SLUICE_BF16_OWN= "$build/sluice" -m "$model" -p hi -n 1 --temp 0 -c 1378 --cache-mib 6144 > "$work/empty.out" 2> "$work/empty.log" || rc=$?
if [ "$rc" != 0 ]; then tail -5 "$work/empty.log"; fail G "rc $rc"; fi
[ "$(grep -c 'own BF16 kernels' "$work/empty.log")" = 1 ] || fail G "$(grep -c 'own BF16 kernels' "$work/empty.log") load lines of the own kernels, want 1"
grep -qxF "$loadc" "$work/empty.log" || fail G "the load line is not: $loadc (it is: $(grep 'own BF16 kernels' "$work/empty.log"))"
echo "G: SLUICE_BF16_OWN set to the empty value, -c 1378: the same reservation as C: ok"

# H (SW #1): optional Unsloth load-only check when SLUICE_TEST_MODEL_QWEN4 (or arg 4) points to an existing file.
# Verifies the exact packed BF16 scratch reservation at -c 1378: ceil(1378 / 64) * 4 * 2048 * 32 = 22 * 4 * 2048 * 32 = 5767168 bytes (n_in = 2048; at -b 2048 it is 8388608).
unsloth=${4:-${SLUICE_TEST_MODEL_QWEN4:-}}
if [ -n "$unsloth" ] && [ -f "$unsloth" ]; then
    rc=0
    env -u SLUICE_SLOW_DIAG -u SLUICE_BF16_OWN "$build/sluice" -m "$unsloth" -p hi -n 1 --temp 0 -c 1378 --cache-mib 6144 > "$work/unsloth.out" 2> "$work/unsloth.log" || rc=$?
    if [ "$rc" != 0 ]; then tail -5 "$work/unsloth.log"; fail H "Unsloth rc $rc"; fi
    uline=$(grep '^gpu         own BF16 kernels:' "$work/unsloth.log" || true)
    [ -n "$uline" ] || fail H "no own BF16 kernels load line for Unsloth"
    upack=$(sed -n 's/^gpu         own BF16 kernels: \([0-9]*\) + .*/\1/p' <<<"$uline")
    [ -n "$upack" ] && [ "$upack" = 5767168 ] || fail H "Unsloth packed scratch bytes '${upack:-none}' != 5767168 (line: $uline)"
    echo "H: Unsloth load-only reservation = 5767168 bytes (ceil(1378/64)*4*2048*32): ok"
fi
clean_dumps "$build" "$work"
echo "q4_gpu_antirez_own_scratch: ok"
