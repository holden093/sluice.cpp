#!/bin/bash
# Q4.9f-b: the draft loop on Qwen4 tiny (docs/dev/testing.md, "The draft loop on Qwen4 tiny"; docs/dev/model.md, "The draft loop"), CPU path. Greedy generation of 130 tokens after each of the four tiny
# prompts (24, 44, 280 and 700 tokens: the indexer selects blocks from the 36th; 80 tokens after the last) with drafting off, with fixed depths 1 to 4 (the default: --draft-max N) and with the cost
# model (--draft-cost on, --draft-max 4 and 8), each also with the test switch SLUICE_TEST_DRAFT_ORACLE (the head's draft is replaced by the true next token with a seeded rate of 0.3 and 0.8, so that
# batches are accepted in part and every rollback of a partly accepted batch is exercised: the tiny model's head is random and alone accepts nothing). Asserted:
#   1. the text is byte-identical to the run without drafting, in every mode;
#   2. the logits of every position the drafting run computes (rows of verify batches, after every acceptance and every rejection and its rollback of the DeltaNet states, the n-gram
#      conv history and the KV cells) equal the run without drafting's: same top token and 1 - cosine at most 1e-5 (measured: tests/q4_tiny_logit_cmp.py prints the maximum);
#   3. the statistics: with oracle rate 0.8 and fixed depth 3 some drafts are accepted and some rejected (partial acceptance); with the cost model and oracle rate 0.8 at least one round without
#      drafts per 65 rounds (the forced plain round) and no more forced plain rounds than rounds without drafts; with the cost model and the random head the rounds by depth sum to the rounds;
#      fixed depth 2 drafts in every round; a run without --draft-cost reports the depth as fixed (the cost model is off by default), one with --draft-cost on as the cost model. NOT asserted (printed as notes, they depend on measured times and so on the machine load): how deep the cost model drafts. The choice of depth is
#      checked by the unit test draft_ctl (tests/test_draft_ctl.c), with times and acceptance fed in.
# Usage: tests/test_q4_draft_tiny.sh <tiny dir> <build dir> [FILE:CASE ...]. With FILE:CASE arguments (q4k:p44 q8:p44, the default is all five) only those runs are made (tests/draft_mutants.sh). Skips (77) without the set. SLUICE_TEST_EMULATOR='sde64 -lnl --' runs sluice under Intel SDE.
set -eu
tiny=${1:-}
build=$(cd "${2:-build}" && pwd)
only=("${@:3}")
here=$(cd "$(dirname "$0")" && pwd)
if [ -z "$tiny" ] || [ ! -f "$tiny/SHA256SUMS" ] || [ ! -f "$tiny/gguf/tiny-q4k.gguf" ]; then
    echo "no tiny Qwen4 set ($tiny; tools/tiny/make_tiny.sh makes it): skipped"
    exit 77
fi
tiny=$(cd "$tiny" && pwd)
. "$here/isolate_config.sh"
work=$build/q4_draft_tiny
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
engine=("$build/sluice")
if [ -n "${SLUICE_TEST_EMULATOR:-}" ]; then read -r -a emu <<< "$SLUICE_TEST_EMULATOR"; engine=("${emu[@]}" "$build/sluice"); fi
N=130
fail=0
run() { # name file case extra-args... (environment from the caller)
    local name=$1 file=$2 c=$3
    shift 3
    local np n=$N
    np=$(wc -w < "$tiny/oracle/$c.ids")
    [ "$c" = x20 ] && n=80 # the 700-token prompt: 80 tokens are enough (a draft round is the same at any position)
    "${engine[@]}" -m "$tiny/gguf/tiny-$file.gguf" --cpu --tokens "$tiny/oracle/$c.ids" -n $n --temp 0 --ignore-eos -b 512 -c $((np + n + 64)) --cache-mib 512 --stats \
        --dump-logits "$work/$name.logits" "$@" > "$work/$name.out" 2> "$work/$name.err" || { tail -3 "$work/$name.err"; echo "q4_draft_tiny: FAIL (sluice, run $name)"; exit 1; }
}
check() { # name base: identical text, logits
    local name=$1 base=$2
    cmp -s "$work/$base.out" "$work/$name.out" || { echo "q4_draft_tiny: FAIL ($name changed the text)"; fail=1; return; }
    python3 -I "$here/q4_tiny_logit_cmp.py" "$work/$base.logits" "$work/$name.logits" 1024 1e-5 > "$work/$name.cmp" || { cat "$work/$name.cmp"; echo "q4_draft_tiny: FAIL ($name: logits differ from the run without drafting)"; fail=1; return; }
}
stat() { grep "^draft " "$work/$1.err" | head -1; }
for file in q4k q8; do
    cases="s24 p44 x8 x20"
    [ "$file" = q8 ] && cases="p44"
    for c in $cases; do
        t=$file-$c
        if [ ${#only[@]} -gt 0 ]; then case " ${only[*]} " in *" $file:$c "*) ;; *) continue ;; esac; fi
        run "$t-0" "$file" "$c" --draft-max 0
        # the greedy tokens of the run without drafting: the oracle of the switch
        SLUICE_TEST_DUMP_GEN="$work/$t.gen" run "$t-0g" "$file" "$c" --draft-max 0
        cmp -s "$work/$t-0.out" "$work/$t-0g.out" || { echo "q4_draft_tiny: FAIL (the run without drafting is not repeatable)"; exit 1; }
        for d in 1 2 3 4; do
            run "$t-f$d" "$file" "$c" --draft-max $d
            check "$t-f$d" "$t-0"
        done
        for d in 4 8; do
            [ "$d" = 8 ] && [ "$c" != p44 ] && continue
            run "$t-c$d" "$file" "$c" --draft-max $d --draft-cost on
            check "$t-c$d" "$t-0"
        done
        for rate in 0.3 0.8; do
            SLUICE_TEST_DRAFT_ORACLE="$work/$t.gen" SLUICE_TEST_DRAFT_RATE=$rate run "$t-of3-$rate" "$file" "$c" --draft-max 3
            check "$t-of3-$rate" "$t-0"
            SLUICE_TEST_DRAFT_ORACLE="$work/$t.gen" SLUICE_TEST_DRAFT_RATE=$rate run "$t-oc4-$rate" "$file" "$c" --draft-max 4 --draft-cost on
            check "$t-oc4-$rate" "$t-0"
        done
        echo "$t: fixed 2: $(stat $t-f2 | cut -c1-90)"
        echo "$t: oracle 0.8, fixed 3: $(stat $t-of3-0.8 | cut -c1-90)"
        echo "$t: oracle 0.8, cost model: $(stat $t-oc4-0.8 | cut -c1-90); $(grep '^draft depth' "$work/$t-oc4-0.8.err" | cut -c1-110)"
        # 3. the statistics
        python3 -I - "$work/$t-of3-0.8.err" "$work/$t-oc4-0.8.err" "$work/$t-c4.err" "$work/$t-f2.err" <<'PY' || { echo "q4_draft_tiny: FAIL ($t: statistics)"; fail=1; }
import re, sys
def drafted(p):
    m = re.search(r"^draft\s+(\d+) drafted, (\d+) accepted, (\d+) rounds", open(p).read(), re.M)
    return tuple(int(x) for x in m.groups())
def hist(p):
    m = re.search(r"^draft depth .*rounds by depth:([^(]*)\((\d+) plain forced, (\d+) probes\)", open(p).read(), re.M)
    h = {int(a): int(b) for a, b in re.findall(r"(\d+):(\d+)", m.group(1))}
    return h, int(m.group(2)), int(m.group(3))
of3, oc4, c4, f2 = sys.argv[1:5]
d, a, r = drafted(of3)
assert a > 0 and a < d, "oracle 0.8, fixed depth 3: %d accepted of %d drafted: partly accepted batches and rejections are needed" % (a, d)
d, a, r = drafted(oc4)
h, forced, probes = hist(oc4)
print("note (depends on the machine load, the unit test draft_ctl checks the choice): " + ("cost model, oracle 0.8: %d accepted of %d, rounds by depth %s" % (a, d, h)))
assert h.get(0, 0) >= r // 65 and forced <= h.get(0, 0), "rounds without drafts %d of %d rounds (a plain round at least every 64 forwards: at least %d; forced %d)" % (h.get(0, 0), r, r // 65, forced)
d, a, r = drafted(c4)
h, forced, probes = hist(c4)
print("note (depends on the machine load, the unit test draft_ctl checks the choice): " + ("cost model, random head: rounds by depth %s of %d" % (h, r)))
assert sum(h.values()) == r
txt = open(f2).read()
assert re.search(r"^draft depth\s+fixed", txt, re.M), "without --draft-cost the depth is fixed (the default): " + str(re.findall(r"^draft depth.*", txt, re.M))
assert re.search(r"^draft depth\s+cost model", open(c4).read(), re.M), "--draft-cost on selects the cost model"
d, a, r = drafted(f2)
assert r > 0 and d >= r, "fixed depth 2 drafts every round: %d drafted in %d rounds" % (d, r)
PY
    done
done
[ "$fail" = 0 ] || exit 1
clean_dumps "$build" "$work"
echo "q4_draft_tiny: PASS"
