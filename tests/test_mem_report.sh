#!/bin/bash
# E5.1: the memory report by kind (--stats, on stderr) adds up. After a short prompt and after the 1,314-token prompt, on the GPU, with --cpu, with drafting and
# under the governor:
#  - the allocated bytes of the locked kinds (resident weights, recurrent state, MTP head experts, KV, snapshots with a GPU rollback backend, expert cache,
#    activations; mlock counts a locked range whole) sum to VmLck within 0.03 GiB. The report rounds to 0.01 GiB and the measured difference is +0.00 on every run,
#    so the tolerance leaves room for rounding and a piece being made while the report is read, and a misattribution of 0.10 GiB (heap snapshots counted as locked,
#    the unused tail of the resident region left out) fails;
#  - the GPU imports (live regions' bytes, summed from what was imported minus what was released) equal VmLck within the same 0.03 GiB: they are views of the
#    locked memory, so a release that is not subtracted shows after the governor run, which frees pieces;
#  - the resident bytes of all kinds sum to VmRSS with at most 64 MiB over and 768 MiB under (the rest: the tokenizer tables, the profile and settings, the
#    C library's heap overhead, the binary and libraries, the GPU runtime, the page cache of file reads);
#  - no kind has more resident than allocated, weights and recurrent state add up to the `resident` line, the KV cache's allocated part follows the context.
# Usage: tests/test_mem_report.sh model.gguf [build dir]
set -u
model=$(readlink -f "${1:?usage: tests/test_mem_report.sh model.gguf [build dir]}")
build=$(readlink -f "${2:-build}")
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
export LC_ALL=C   # awk reads and prints numbers with a point whatever the locale (mawk uses the locale decimal comma: "10.97" reads as 10)
here=$(cd "$(dirname "$0")" && pwd)
out=$build/mem_report
rm -rf "$out"
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
S="$build/sluice"
long=$here/data/mem_prompt.ids
head -n 20 "$long" > "$out/short.ids"

# run NAME IDS ARGS...: one-shot run with --stats; the report is NAME.err
run() {
    local name=$1 ids=$2; shift 2
    "$S" -m "$model" --temp 0 -c 4096 --tokens "$ids" -n 1 --stats "$@" >"$out/$name.out" 2>"$out/$name.err"
    echo $? >"$out/$name.rc"
}
# sums NAME: prints "KV_GIB LOCKED_SUM VMLCK ALL_SUM VMRSS" (GiB) from the report
sums() {
    awk '/^  KV cache/ { kv = $3 } /locked kinds/ { ls = $3; lk = $7 } /all kinds/ { as = $3; rss = $7 } END { printf "%s %s %s %s %s\n", kv, ls, lk, as, rss }' "$out/$1.err"
}
verify() { # NAME: the sums agree within the tolerances
    local name=$1 rc kv ls lk as rss
    rc=$(cat "$out/$name.rc")
    [ "$rc" -eq 0 ] || { echo "  $name: exit $rc"; return 1; }
    read -r kv ls lk as rss < <(sums "$name")
    [ -n "$ls" ] && [ -n "$rss" ] || { echo "  $name: no report"; return 1; }
    for k in "resident weights" "recurrent state" "KV cache" "expert cache" "activations" "scratch arena" "other host buffers" "GPU imports"; do
        grep -q "^  $k" "$out/$name.err" || { echo "  $name: no '$k' line"; return 1; }
    done
    # no kind has more resident than allocated (to the 2-decimal rounding), and (without drafting, whose head experts and snapshots the "resident" line also holds) the weights and the recurrent state add up to the "resident" line of --stats
    awk '/^  [a-zA-Z]/ && $0 ~ / GiB \/ +[0-9.]+ GiB/ { t = $(NF - 4) + 0; a = $(NF - 1) + 0; if ($0 ~ /locked/) { t = $(NF - 5) + 0; a = $(NF - 2) + 0 } if (t > a + 0.011) { printf "  %s: resident %s GiB is above allocated %s GiB: %s\n", FILENAME, t, a, $0; bad = 1 } }
         /^  resident weights/ { w = $(NF - 2) + 0 } /^  recurrent state/ { r = $(NF - 2) + 0 } /^resident / { f = $2 + 0 }
         /^  MTP head/ { mtp = 1 } END { d = w + r - f; if (d < 0) d = -d; if (!mtp && d > 0.015) { printf "  weights %s + state %s differ from the resident line %s\n", w, r, f; bad = 1 } exit bad }' "$out/$name.err" || return 1
    # the GPU imports follow the locked memory (a build without a GPU backend makes none)
    awk -v lk="$lk" -v n="$name" '/^  GPU imports/ { made = $6 + 0; imp = $8 + 0; if (made > 0) { d = imp - lk; if (d < 0) d = -d; if (d > 0.03) { printf "  %s: GPU imports %s GiB, VmLck %s GiB: differ by %.3f\n", n, imp, lk, d; exit 1 } } }' "$out/$name.err" || return 1
    awk -v ls="$ls" -v lk="$lk" -v as="$as" -v rss="$rss" -v n="$name" 'BEGIN {
        tol = 0.03
        d = lk - ls; if (d < 0) d = -d
        if (d > tol) { printf "  %s: locked kinds %s GiB, VmLck %s GiB: differ by %.3f > %.3f\n", n, ls, lk, d, tol; exit 1 }
        r = rss - as
        if (r < -0.0625 || r > 0.75) { printf "  %s: all kinds %s GiB, VmRSS %s GiB: difference %.3f outside -0.0625..0.75\n", n, as, rss, r; exit 1 }
    }'
}

run gpu_short "$out/short.ids"
verify gpu_short
check "GPU, short prompt: locked kinds (allocated) ~ VmLck, all kinds (resident) ~ VmRSS" $?

run gpu_long "$long"
verify gpu_long
check "GPU, 1,314-token prompt" $?

run cpu_short "$out/short.ids" --cpu
verify cpu_short
check "--cpu, short prompt" $?

run cpu_long "$long" --cpu
verify cpu_long
check "--cpu, 1,314-token prompt" $?

# the KV cache's allocated part follows the context (-c 4096: 10 attention layers x K and V x 4 MiB, 0.08 GiB; 0.09 with the MTP head's layer); its resident part is
# only the pages touched so far (MLOCK_ONFAULT, huge pages off by default), so how much of it is resident is not asserted
awk '/^  KV cache/ { exit !($(NF - 2) >= 0.075 && $(NF - 2) <= 0.10) }' "$out/cpu_long.err"
check "the KV cache's allocated part follows the context ($(awk '/^  KV cache/ { print $(NF - 2) }' "$out/cpu_long.err") GiB at -c 4096)" $?

run draft_long "$long" --draft-max 2
verify draft_long && grep -q "^  MTP head experts" "$out/draft_long.err" && { if grep -q "^  GPU imports  0 live of 0 made" "$out/draft_long.err"; then grep -q "^  snapshots (drafting, heap)" "$out/draft_long.err"; else grep -q "^  snapshots (drafting) .*locked" "$out/draft_long.err"; fi; }
check "with drafting: the MTP head experts and snapshots are listed" $?

run draft_cpu "$long" --cpu --draft-max 2 -n 12
verify draft_cpu && awk '/^  snapshots \(drafting, heap\)/ { exit !($(NF - 4) > 0.05 && $0 !~ /locked/) }' "$out/draft_cpu.err"
check "with drafting on --cpu: the rollback snapshots (0.12 GiB) are counted as heap, not as locked" $?

run gov_long "$long" --mem-target-gib 12
verify gov_long
check "under the governor (--mem-target-gib 12): the expert cache's grown pieces are counted" $?
exit $fail
