#!/bin/bash
# E5.3: the governor in a real run on scripted readings (SLUICE_TEST_GOV_SCRIPT, docs/dev/testing.md): a one-shot run (1,314-token prompt, 64 tokens, greedy,
# --mem-target-gib 12) under scripted calm readings never shrinks the cache; under scripted pressure (MemAvailable 1 GiB, below the governor's 1.5 GiB, from the
# start) it shrinks it step by step, never below its minimum, nor below --idle-floor-mib; the generated text is the same in both (the cache size does not change the answer).
# Usage: tests/test_governor_model.sh model.gguf [build dir]
set -u
model=$(readlink -f "${1:?usage: tests/test_governor_model.sh model.gguf [build dir]}")
build=$(readlink -f "${2:-build}")
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$build/governor_model
rm -rf "$out"
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
printf '0 8192 0\n' >"$out/calm.txt"
printf '0 1024 0\n' >"$out/pressure.txt"
for sc in calm pressure; do
    SLUICE_TEST_GOV_SCRIPT="$out/$sc.txt" "$build/sluice" -m "$model" --temp 0 -c 4096 --tokens "$here/data/mem_prompt.ids" -n 64 --ignore-eos --stats --mem-target-gib 12 >"$out/$sc.out" 2>"$out/$sc.err"
    echo $? >"$out/$sc.rc"
done
[ "$(cat "$out/calm.rc")" -eq 0 ] && [ "$(cat "$out/pressure.rc")" -eq 0 ]
check "both runs finish" $?
sh=$(sed -n 's/.*lowest [0-9.]* GiB, \([0-9]*\) shrinks.*/\1/p' "$out/calm.err")
[ "${sh:-x}" = 0 ]
check "calm scripted readings: no shrink (${sh:-?} shrinks)" $?
sh=$(sed -n 's/.*lowest [0-9.]* GiB, \([0-9]*\) shrinks.*/\1/p' "$out/pressure.err")
[ "${sh:-0}" -ge 2 ]
check "scripted pressure: the governor shrinks the cache (${sh:-?} shrinks)" $?
low=$(sed -n 's/.*lowest \([0-9.]*\) GiB.*/\1/p' "$out/pressure.err")
awk -v l="${low:-0}" 'BEGIN { exit !(l >= 1.0) }'
check "scripted pressure: the budget stays above a fraction of the cache (lowest ${low:-?} GiB; how far it goes depends on how many steps the run is long enough for)" $?
# the idle floor: the governor does not shrink below --idle-floor-mib either
SLUICE_TEST_GOV_SCRIPT="$out/pressure.txt" "$build/sluice" -m "$model" --temp 0 -c 4096 --tokens "$here/data/mem_prompt.ids" -n 64 --ignore-eos --stats --mem-target-gib 12 --idle-floor-mib 5120 >"$out/floor.out" 2>"$out/floor.err"
low=$(sed -n 's/.*lowest \([0-9.]*\) GiB.*/\1/p' "$out/floor.err")
awk -v l="${low:-0}" 'BEGIN { exit !(l >= 4.99) }'
check "scripted pressure with --idle-floor-mib 5120: the budget stops at the floor (lowest ${low:-?} GiB)" $?
# E5.5: the calm run does not resize the cache at every tick (the budget jitters by tens of MiB; GOV_APPLY_STEP, deferred to the end of each decode)
rs=$(sed -n 's/.* \([0-9]*\) resizes of the cache.*/\1/p' "$out/calm.err")
[ "${rs:-99}" -le 6 ]
check "calm scripted readings: the cache is resized at most 6 times in the run (${rs:-?} resizes)" $?
# E5.5: with the process memory moving by up to 90 MiB from tick to tick (SLUICE_TEST_GOV_JITTER_MIB) the cache is still resized only a few times: the budget the governor applies
# changes by 128 MiB or more (gov_filter), not at every tick
SLUICE_TEST_GOV_JITTER_MIB=90 SLUICE_TEST_GOV_SCRIPT="$out/calm.txt" "$build/sluice" -m "$model" --temp 0 -c 4096 --tokens "$here/data/mem_prompt.ids" -n 64 --ignore-eos --stats --mem-target-gib 12 >"$out/jitter.out" 2>"$out/jitter.err"
rj=$(sed -n 's/.* \([0-9]*\) resizes of the cache.*/\1/p' "$out/jitter.err")
[ "${rj:-99}" -le 6 ]
check "the process memory jittering by 90 MiB: the cache is resized at most 6 times (${rj:-?} resizes)" $?
# E5.5: the read-ahead runs with the governor on (SYCL builds, the prompt has over 1,024 tokens): it was off whenever the governor was on, and the prompt then read its experts synchronously
if grep -q "(SYCL)" "$out/calm.err"; then
    pf=$(sed -n 's/^prefetch *\([0-9]*\) experts.*/\1/p' "$out/calm.err")
    [ "${pf:-0}" -gt 100 ]
    check "the governor does not turn the read-ahead off (${pf:-0} experts prefetched)" $?
fi
# E5.5: the pools that hold every expert of their layers (the odd-sized layers, SYCL builds) keep that size under the governor; the budget scales the others
if grep -q "(SYCL)" "$out/calm.err"; then
    [ "$(grep -a '^pools' "$out/calm.err" | grep -o '(all)' | wc -l)" -ge 2 ]
    rc=$? # (before the substitution below: it would replace the status)
    check "the governor keeps the boosted pools at all their experts ($(grep -a '^pools' "$out/calm.err" | cut -c1-90))" $rc
fi
# E5.5 round 2: the per-layer quota runs in the governed batches of the prompt (it is switched on per batch by the GPU decode for a read-ahead batch: a regression that gates it on the
# governor shows as 0 batches); the big pool has it, so at least one pool reports a batch
if grep -q "(SYCL)" "$out/calm.err"; then
    qb=$(grep -a '^pools' "$out/calm.err" | grep -o 'quota in [0-9]* batches' | awk '{s += $3} END {print s + 0}')
    [ "$qb" -ge 1 ]
    check "the governed prompt batch ran with the per-layer quota (${qb} batches over the pools)" $?
fi
cmp -s "$out/calm.out" "$out/pressure.out"
check "the generated text is the same under calm and under pressure" $?
exit $fail
