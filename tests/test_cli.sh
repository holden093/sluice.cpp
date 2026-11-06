#!/bin/bash
# Benchmark flags and stats on the real model. Usage: tests/test_cli.sh model.gguf [build dir]
set -u
model=$1
build=${2:-build}
here=$(cd "$(dirname "$0")" && pwd)
out=$build/cli
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }

"$build/engine" -m "$model" -f "$here/data/verify_prompt.txt" --dump-tokens "$out/p.ids"
base=("$build/engine" -m "$model" --tokens "$out/p.ids" -n 4 --temp 0 --ignore-eos -c 4096 --cache-mib 4096)

# A warmed run resets its state, so its results must equal a cold run exactly.
"${base[@]}" --dump-logits "$out/cold.logits" >"$out/cold.txt" 2>/dev/null
"${base[@]}" --warm-tokens 60 --dump-logits "$out/warm.logits" >"$out/warm.txt" 2>"$out/warm.err"
cmp "$out/cold.logits" "$out/warm.logits" && cmp "$out/cold.txt" "$out/warm.txt"
check "warm tokens keep results" $?

# Warmed experts must show up as fewer prompt misses.
"${base[@]}" --stats 2>"$out/cold.stats" >/dev/null
"${base[@]}" --stats --warm-tokens 60 2>"$out/warm.stats" >/dev/null
reads() { awk '/^prompt +hit rate/ { print $5 }' "$1"; }
c=$(reads "$out/cold.stats"); w=$(reads "$out/warm.stats")
awk -v c="$c" -v w="$w" 'BEGIN { exit !(c > 0 && w < c) }'
check "warm tokens reduce prompt reads ($c -> $w GiB)" $?

for stage in embed routing experts shared deltanet attention lm_head io sampling other; do
    grep -Eq "^ *$stage " "$out/cold.stats" || { echo "missing stage $stage"; fail=1; }
done
grep -q '^pool ' "$out/cold.stats"
check "stats list every stage" $?

"${base[@]}" --bench-fill-context 2000 --stats 2>"$out/fill.stats" >"$out/fill.txt"
check "bench fill runs" $?
[ "$(tr -d '\n' <"$out/fill.txt")" = "" ]
check "bench fill prints no text" $?

"${base[@]}" --bench-fill-context 2000 --dump-logits "$out/x.logits" >/dev/null 2>&1
[ $? -ne 0 ]
check "bench fill refuses dumps" $?

"${base[@]}" --bench-fill-context 4095 >/dev/null 2>&1
[ $? -ne 0 ]
check "bench fill refuses a size past the context" $?

rm -rf "$out"
exit $fail
