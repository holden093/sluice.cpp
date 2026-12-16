#!/bin/bash
# Q4.8d: the two Q8_0 files of Qwen4 on the CPU, 37-token prompt, 16 greedy tokens, finite logits.
#   q8: ggml-org's Q8_0 (three files, the tensors in parts 2 and 3, its own n-gram table, no MTP head: an explicit --draft-max is refused; a run without the flag goes undrafted with a notice).
#   xl: Unsloth's UD-Q8_K_XL with Unsloth's BF16 table (BF16 dense matrices and MTP experts); --draft-max 1 gives the same tokens.
# The 17 greedy tokens must be those of llama.cpp on the same file (build/ref_dump_q4, commit 74e7f44, recorded 2026-12-08; docs/roadmap/epic-evidence/Q4/8d/greedy-vs-llama.log).
# The two files differ from each other from the 7th token on: each has its own list.
# Usage: tests/test_q4_q8.sh q8|xl <part 1> <build dir> <oracle dir> [table]. Skips (77) without the files.
set -eu
kind=$1
model=$2
build=$(cd "$3" && pwd)
oracle=$4
table=${5:-}
here=$(cd "$(dirname "$0")" && pwd)
if [ ! -f "$model" ] || [ ! -f "$oracle/p37.ids" ] || { [ "$kind" = xl ] && [ ! -f "$table" ]; }; then
    echo "no model, oracle prompt or table: skipped"
    exit 77
fi
. "$here/isolate_config.sh"
work=$build/q4_q8_$kind
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
fail() { echo "q4_q8 $kind: $*"; exit 1; }
args=(-m "$model" --cpu --tokens "$oracle/p37.ids" -n 16 --temp 0 --ignore-eos -c 4096 --cache-mib 6144)
[ "$kind" = xl ] && args+=(--ngram-table "$table")
first=()   # xl has an MTP head and drafts by default; --dump-logits then holds one row less. q8 has no head and keeps the default, undrafted with a notice.
[ "$kind" = xl ] && first=(--draft-max 0)
"$build/sluice" "${args[@]}" "${first[@]}" --dump-logits "$work/logits" > "$work/out" 2> "$work/err" || fail "the run failed: $(tail -n 3 "$work/err")"
grep -q "warning: the n-gram table" "$work/err" && fail "the supported table is warned about"
case $kind in
    q8) want="760 12515 7701 6105 1521 314 264 24057 2512 12870 60845 69377 11 1332 22602 89661 314" ;;
    xl) want="760 12515 7701 6105 1521 314 12870 60845 69377 11 1332 22602 318 11855 8 89661 314" ;;
esac
python3 -I - "$work/logits" "$want" <<'EOF' || fail "the logits"
import array
import math
import sys

V = 248320
a = array.array("f")
a.frombytes(open(sys.argv[1], "rb").read())
want = [int(x) for x in sys.argv[2].split()]
assert len(a) == len(want) * V, f"{len(a)} values"
assert all(map(math.isfinite, a)), "non-finite logits"
got = [max(range(V), key=a[r * V:(r + 1) * V].__getitem__) for r in range(len(want))]
assert got == want, f"greedy tokens {got}, those of llama.cpp are {want}"
EOF
if [ "$kind" = xl ]; then
    "$build/sluice" "${args[@]}" --draft-max 1 > "$work/draft.out" 2> "$work/draft.err" || fail "the run with the draft head failed: $(tail -n 3 "$work/draft.err")"
    cmp -s "$work/out" "$work/draft.out" || fail "other text with --draft-max 1"
else
    if "$build/sluice" "${args[@]}" --draft-max 1 > "$work/draft.out" 2> "$work/draft.err"; then fail "--draft-max was accepted for a file without an MTP head"; fi
fi
clean_dumps "$build" "$work"
echo "q4_q8 $kind: PASS"
