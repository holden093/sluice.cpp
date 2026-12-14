#!/bin/bash
# Q4.9f-b: the mutants of the draft loop's tests (docs/dev/testing.md, "The draft loop on Qwen4 tiny"), on disposable copies under <build dir>/draft_mut (the tree itself is never touched). Each
# mutant must make its test FAIL; the script exits 1 if one survives.
#   ctl   (seconds, no model): mutants of src/draft_ctl.c against tests/test_draft_ctl.c
#           forced_plain  no forced plain round every 64 forwards      noacc_calib  the head's probability is taken as it is (no running correction)
#           stale_T       T(1) not read as the least of larger sizes   noacc_mean   the acceptance prior is a constant 0.8
#           noacc_both    both of the last two
#   tiny  (minutes each, needs the tiny set; SLUICE_TEST_EMULATOR as for the test): mutants of the loop and of the rollback against tests/test_q4_draft_tiny.sh on one case (q4k:p44)
#           accept_all    a draft is accepted although the sampled token differs
#           kv_one_short  a rollback one token short
#           ple_restore   the n-gram conv history is not restored
#           cost_default  the cost model is on without --draft-cost (the opt-in is lost)
# Usage: tests/draft_mutants.sh <tiny dir> <build dir> [ctl|tiny|all]   (default ctl; the build dir is a configured build of this tree)
set -u
tiny=${1:-}
build=$(cd "${2:-build}" && pwd)
what=${3:-ctl}
src=$(cd "$(dirname "$0")/.." && pwd)
work=$build/draft_mut
mkdir -p "$work"
survived=0
ctl() { # name file-in-src sed-expression
    local d=$work/ctl-$1
    rm -rf "$d"; mkdir -p "$d"
    cp "$src/src/draft_ctl.c" "$src/src/draft_ctl.h" "$src/tests/test_draft_ctl.c" "$d/"
    sed -i "$3" "$d/draft_ctl.c"
    if cmp -s "$d/draft_ctl.c" "$src/src/draft_ctl.c"; then echo "$1: the mutation changed nothing"; survived=1; return; fi
    diff -u "$src/src/draft_ctl.c" "$d/draft_ctl.c" > "$work/ctl-$1.diff"
    sed -i 's|"../src/draft_ctl.h"|"draft_ctl.h"|' "$d/test_draft_ctl.c"
    gcc -O1 -I"$d" -o "$d/t" "$d/test_draft_ctl.c" "$d/draft_ctl.c" -lm || { echo "$1: build failed"; survived=1; return; }
    if "$d/t" > "$work/ctl-$1.log" 2>&1; then echo "$1: SURVIVED"; survived=1; else echo "$1: killed ($(tail -n 1 "$work/ctl-$1.log"))"; fi
    rm -rf "$d"
}
tinymut() { # name file sed-expression
    local d=$work/tiny-$1 rc
    rm -rf "$d"; mkdir -p "$d"
    rsync -a --exclude 'build*' --exclude '.git' "$src/" "$d/tree/"
    sed -i "$3" "$d/tree/$2"
    if cmp -s "$d/tree/$2" "$src/$2"; then echo "$1: the mutation changed nothing"; survived=1; return; fi
    diff -u "$src/$2" "$d/tree/$2" > "$work/tiny-$1.diff"
    local sy=OFF march=native
    grep -q "^SLUICE_SYCL:BOOL=ON" "$build/CMakeCache.txt" && sy=ON
    march=$(sed -n 's/^SLUICE_MARCH:STRING=//p' "$build/CMakeCache.txt")
    cmake -S "$d/tree" -B "$d/build" -DSLUICE_SYCL=$sy -DSLUICE_MARCH="${march:-native}" -DSLUICE_TEST_TINY_QWEN4="$tiny" > "$work/tiny-$1.cmake.log" 2>&1 && cmake --build "$d/build" --target sluice -j4 > "$work/tiny-$1.build.log" 2>&1 || { echo "$1: build failed"; survived=1; return; }
    "$d/tree/tests/test_q4_draft_tiny.sh" "$tiny" "$d/build" q4k:p44 > "$work/tiny-$1.log" 2>&1; rc=$?
    if [ $rc = 0 ]; then echo "$1: SURVIVED"; survived=1; else echo "$1: killed (rc $rc: $(grep -m1 'FAIL' "$work/tiny-$1.log" | cut -c1-100))"; fi
    rm -rf "$d"
}
case $what in ctl|all)
    ctl forced_plain x 's/c->since_plain >= DRAFT_CTL_PLAIN_EVERY/c->since_plain >= 1000000/'
    ctl stale_T x 's/if (c->cnt\[i\] \&\& c->T\[i\] < run) run = c->T\[i\];/if (c->cnt[i]) run = c->T[i];/'
    ctl noacc_calib x 's/return (c->sa + 0.5) \/ (c->sp + 0.5);/return 1.0;/'
    ctl noacc_mean x 's/return (c->sa + 1.6) \/ (c->rn + 2.0);/return 0.8;/'
    ctl noacc_both x '/^static double q_mean/s/return (c->sa + 1.6) \/ (c->rn + 2.0);/return 0.8;/; /^static double calib/s/return (c->sa + 0.5) \/ (c->sp + 0.5);/return 1.0;/'
esac
case $what in tiny|all)
    [ -f "$tiny/SHA256SUMS" ] || { echo "no tiny set"; exit 77; }
    tinymut accept_all src/main.c 's/if (r == n_draft || next != batch\[r + 1\]) break;/if (r == n_draft) break;/'
    tinymut kv_one_short src/main.c 's/if (r < n_draft) model_rollback(m, n_draft - r);/if (r < n_draft) model_rollback(m, n_draft - r - (n_draft - r > 1 ? 1 : 0));/'
    tinymut cost_default src/main.c 's/draft_ctl_new(n_max, a.draft_cost)/draft_ctl_new(n_max, 1)/'
    tinymut ple_restore src/model_qwen4.c 's/^static void ple_restore(model \*m, int n) {.*$/static void ple_restore(model *m, int n) { (void)m; (void)n; }/'
esac
exit $survived
