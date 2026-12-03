#!/bin/bash
# E5.9: the test hooks of the speculative-prefetch study. On the CPU path, a short generation with SLUICE_TEST_ROUTE_PRED, SLUICE_TEST_ROUTE_PRED_POST and an expert dump with marks:
#  - the answer is the same with the hooks and without them (a hook only reads);
#  - the guess files hold one record of 1 + 39 x 16 ids per one-token decode, as many as the dump has one-token decodes (tools/spec_pred.py reads the three files and says so itself);
#  - every id is a valid expert and the 16 ids of a record are different;
#  - the top-8 recall (the share of the true top-8 of layers 1 to 39 that the 8 best guesses contain) is at least 70% for the guess from the hidden state at the layer's entry (the
#    pred file, a8) and at least 70% for the guess from the router input of the layer before (the post file, d8: the guess that the decision of E5.9 rests on). A router applied to the
#    wrong layer or to the wrong hidden state finds about 8 / 256 = 3% (the real values on this run are 87% and 83%, on the 128-token and session recordings 75 to 87%);
#  - without the variables no file is written.
# Usage: tests/test_route_pred.sh model.gguf [build dir]
set -u
model=$(readlink -f "${1:?usage: tests/test_route_pred.sh model.gguf [build dir]}")
build=$(readlink -f "${2:-build}")
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$build/route_pred
rm -rf "$out"
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
args=(-m "$model" --cpu -p "The capital of France is" --temp 0 -n 12 --cache-mib 2048 --no-config)
"$build/sluice" "${args[@]}" > "$out/plain.out" 2> "$out/plain.err"
check "plain run" $?
[ -z "$(ls "$out" | grep -v "^plain\.")" ]; check "no file without the variables" $?
SLUICE_TEST_TRACE_MARKS=1 SLUICE_TEST_ROUTE_PRED="$out/x.pred" SLUICE_TEST_ROUTE_PRED_POST="$out/x.post" "$build/sluice" "${args[@]}" --dump-experts "$out/x.experts" > "$out/hook.out" 2> "$out/hook.err"
check "run with the hooks" $?
cmp -s "$out/plain.out" "$out/hook.out"; check "same answer with the hooks" $?
python3 -I - "$here/../tools" "$out" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import spec_pred, sim_hot
o = sys.argv[2]
dec = sim_hot.load(o + "/x.experts")
pred = spec_pred.load_pred(o + "/x.pred")
post = spec_pred.load_pred(o + "/x.post")
n1 = sum(1 for d in dec if d[0] == 1)
assert n1 > 5 and len(pred) == n1 and len(post) == n1, (n1, len(pred), len(post))
for rec in pred + post:
    for ids in rec:
        assert len(ids) == 16 and len(set(ids)) == 16 and all(0 <= e < 256 for e in ids), ids
gs = spec_pred.guesses(dec, pred, post)
pr = spec_pred.prec_recall(dec, gs)
for name in ("a8", "d8"):
    hit = sum(v[1] for v in pr[name].values()); tot = sum(v[2] for v in pr[name].values())
    print("top-8 recall of %s: %.0f%% over %d tokens" % (name, 100 * hit / tot, n1))
    assert tot and hit / tot >= 0.70, (name, hit, tot)
PY
check "guess files: records, ids, top-8 recall of a8 and d8" $?
exit $fail
