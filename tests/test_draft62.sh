#!/bin/bash
# --draft-max is capped at 62 (MODEL_MAX_DRAFT in src/model.h; main.c and model_load both check it): a verify batch is then at most 63 rows, which the GPU path keeps rollback points for. 63 is refused at
# argument parsing; 62 with --draft-p-min 0 reaches a 63-row verify and must give the no-draft output. Usage: tests/test_draft62.sh model.gguf [build dir]
set -u
model=$1
build=${2:-build}
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$build/draft62
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
code="$here/data/bench/code.txt"
run=("$build/sluice" -m "$model" -f "$code" -n 130 --temp 0 --ignore-eos -c 512 --cache-mib 4096)
for n in 63 64 1000; do
    "${run[@]}" --draft-max $n >"$out/r$n.out" 2>"$out/r$n.err"
    rc=$?
    [ $rc -eq 1 ] && grep -q "^error: --draft-max $n is above the limit of 62" "$out/r$n.err" && [ ! -s "$out/r$n.out" ]
    check "--draft-max $n is refused with exit 1 and the limit message (exit $rc)" $?
done
"${run[@]}" >"$out/d0.txt" 2>/dev/null
check "no-draft run" $?
"${run[@]}" --draft-max 62 --draft-p-min 0 --stats >"$out/d62.txt" 2>"$out/d62.err"
rc=$?
check "--draft-max 62 exits 0 (exit $rc)" $rc
[ $rc -ne 0 ] && tail -3 "$out/d62.err"
cmp "$out/d0.txt" "$out/d62.txt"
check "--draft-max 62 equals the no-draft output" $?
grep -Eq '^generation +130 tokens' "$out/d62.err"
check "--draft-max 62 generates the requested count" $?
# the draft line says how many tokens were drafted: at least one full round of 62 drafts means a 63-row verify ran
drafted=$(awk '/^draft/ { for (i = 1; i <= NF; i++) if ($i ~ /^[0-9]+$/) { print $i; exit } }' "$out/d62.err")
[ -n "${drafted:-}" ] && [ "$drafted" -ge 62 ]
check "--draft-max 62 drafted at least 62 tokens (${drafted:-none})" $?
rm -rf "$out"
exit $fail
