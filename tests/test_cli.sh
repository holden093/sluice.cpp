#!/bin/bash
# Benchmark flags and stats on the real model. Usage: tests/test_cli.sh model.gguf [build dir]
set -u
model=$1
build=${2:-build}
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$build/cli
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }

"$build/sluice" -m "$model" -f "$here/data/verify_prompt.txt" --dump-tokens "$out/p.ids"
base=("$build/sluice" -m "$model" --tokens "$out/p.ids" -n 4 --temp 0 --ignore-eos -c 4096 --cache-mib 4096)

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

"${base[@]}" --bench-fill-context 5000 >/dev/null 2>&1
[ $? -ne 0 ]
check "bench fill refuses a size past the context" $?

# Context: a full context ends generation cleanly, and an oversized prompt is refused.
n_ids=$(wc -l <"$out/p.ids")
"$build/sluice" -m "$model" --tokens "$out/p.ids" -n 50 --temp 0 --ignore-eos -c $((n_ids + 3)) --cache-mib 4096 --stats >"$out/ctx.txt" 2>"$out/ctx.err"
[ $? -eq 0 ] && grep -q 'context full at' "$out/ctx.err" && grep -Eq '^generation +3 tokens' "$out/ctx.err"
check "a full context ends generation cleanly" $?
"$build/sluice" -m "$model" --tokens "$out/p.ids" -n 1 --temp 0 -c $((n_ids - 1)) --cache-mib 4096 >/dev/null 2>"$out/ctx2.err"
[ $? -ne 0 ] && grep -q 'exceeds context' "$out/ctx2.err"
check "an oversized prompt is refused" $?

# The governor keeps the process near its target, and does not change results.
"$build/sluice" -m "$model" --tokens "$out/p.ids" -n 4 --temp 0 --ignore-eos -c 4096 --mem-target-gib 5 --stats >"$out/gov.txt" 2>"$out/gov.err"
check "governor run" $?
cmp "$out/cold.txt" "$out/gov.txt"
check "governor keeps results" $?
rss=$(awk '/^peak rss/ { print $3 }' "$out/gov.err")
awk -v r="$rss" 'BEGIN { exit !(r <= 5.5) }'
check "governor holds rss near 5 GiB ($rss GiB)" $?

# MTP: drafting does not change greedy output, also with a prompt cache in play.
code="$here/data/bench/code.txt"
"$build/sluice" -m "$model" -f "$code" -n 40 --temp 0 --ignore-eos -c 4096 --cache-mib 4096 >"$out/d0.txt" 2>/dev/null
for n in 1 3; do
    "$build/sluice" -m "$model" -f "$code" -n 40 --temp 0 --ignore-eos -c 4096 --cache-mib 4096 --draft-max $n --stats >"$out/d$n.txt" 2>"$out/d$n.err"
    cmp "$out/d0.txt" "$out/d$n.txt"
    check "draft-max $n keeps greedy output" $?
    grep -Eq '^generation +40 tokens' "$out/d$n.err"
    check "draft-max $n generates the requested count" $?
done
grep -Eq '^draft +[1-9][0-9]* drafted, [1-9][0-9]* accepted' "$out/d3.err"
check "drafts are made and accepted" $?
# Drafting stops exactly where no drafting stops when the context fills (the generation runs into -c): stdout byte for byte, depths 1 to 3, five context sizes.
"$build/sluice" -m "$model" -f "$code" --dump-tokens "$out/code.ids"
n_code=$(wc -l <"$out/code.ids")
for extra in 21 22 23 24 25; do
    c=$((n_code + extra))
    "$build/sluice" -m "$model" --tokens "$out/code.ids" -n 200 --temp 0 --ignore-eos -c $c --cache-mib 4096 >"$out/x0.txt" 2>"$out/x0.err"
    [ $? -eq 0 ] && grep -q 'context full at' "$out/x0.err" && [ -s "$out/x0.txt" ]
    check "-c $c: no-draft generation runs into the context" $?
    for n in 1 2 3; do
        "$build/sluice" -m "$model" --tokens "$out/code.ids" -n 200 --temp 0 --ignore-eos -c $c --cache-mib 4096 --draft-max $n >"$out/x$n.txt" 2>/dev/null
        cmp "$out/x0.txt" "$out/x$n.txt"
        check "-c $c: draft-max $n stops where no-draft stops" $?
    done
done
pcf="$out/d.pc"
"$build/sluice" -m "$model" -f "$code" -n 20 --temp 0 --ignore-eos -c 4096 --cache-mib 4096 --draft-max 2 --prompt-cache "$pcf" >"$out/p1.txt" 2>/dev/null
"$build/sluice" -m "$model" -f "$code" -n 40 --temp 0 --ignore-eos -c 4096 --cache-mib 4096 --draft-max 2 --prompt-cache "$pcf" --stats >"$out/p2.txt" 2>"$out/p2.err"
cmp "$out/d0.txt" "$out/p2.txt"
check "draft output survives a saved prompt cache" $?
grep -Eq '^prompt cache reused [1-9]' "$out/p2.err"
check "draft run reuses its prompt" $?
"$build/sluice" -m "$model" -f "$code" -n 2 --temp 0 -c 4096 --cache-mib 4096 --prompt-cache "$pcf" >/dev/null 2>"$out/p3.err"
[ $? -ne 0 ] && grep -q 'refused' "$out/p3.err"
check "a cache with head state is refused without the head" $?

# Expert counts: a run writes them, and the next run preloads from them.
counts="$out/c.counts"
"${base[@]}" --expert-counts "$counts" --stats 2>"$out/s1.err" >"$out/s1.txt"
[ -s "$counts" ] && ! grep -q warning "$out/s1.err"
check "missing counts file starts empty" $?
grep -Eq '^preload +0.00 GiB' "$out/s1.err"
check "no preload without counts" $?
"${base[@]}" --expert-counts "$counts" --preload-mib 1024 --stats 2>"$out/s2.err" >"$out/s2.txt"
pre=$(awk '/^preload/ { print $2 }' "$out/s2.err")
awk -v p="$pre" 'BEGIN { exit !(p > 0.5 && p <= 1.0) }'
check "preload loads up to its budget ($pre GiB)" $?
cmp "$out/s1.txt" "$out/s2.txt"
check "preload keeps results" $?
a=$(awk '/^generation +hit rate/ { print $4 }' "$out/s1.err" | tr -d '%,'); b=$(awk '/^generation +hit rate/ { print $4 }' "$out/s2.err" | tr -d '%,')
echo "generation hit rate $a -> $b"

cp "$counts" "$out/good.counts"
printf 'X' | dd of="$counts" bs=1 seek=9 conv=notrunc status=none # identity
"${base[@]}" --expert-counts "$counts" --preload-mib 1024 --stats 2>"$out/s3.err" >/dev/null
[ $? -eq 0 ] && grep -q 'warning: ignoring expert counts.*another model' "$out/s3.err" && grep -Eq '^preload +0.00 GiB' "$out/s3.err"
check "counts for another model are ignored" $?
cp "$out/good.counts" "$counts"
printf 'X' | dd of="$counts" bs=1 seek=4000 conv=notrunc status=none
"${base[@]}" --expert-counts "$counts" --preload-mib 1024 --stats 2>"$out/s4.err" >/dev/null
[ $? -eq 0 ] && grep -q 'warning: ignoring expert counts.*corrupt' "$out/s4.err"
check "corrupt counts are ignored" $?
"${base[@]}" --preload-mib 1024 >/dev/null 2>&1
[ $? -ne 0 ]
check "preload without a counts file is refused" $?

# --dump-attn decodes on the CPU: a SYCL build must run it (planar expert slots off) and give the output of the SLUICE_SYCL_PLANAR=0 run.
"${base[@]}" --dump-attn "$out/a1.attn" >"$out/a1.txt" 2>"$out/a1.err"
rc1=$?
SLUICE_SYCL_PLANAR=0 "${base[@]}" --dump-attn "$out/a0.attn" >"$out/a0.txt" 2>/dev/null
rc0=$?
[ $rc1 -eq 0 ] && [ $rc0 -eq 0 ] && cmp "$out/a1.txt" "$out/a0.txt" && cmp "$out/a1.attn" "$out/a0.attn"
check "--dump-attn runs and equals the unpacked-layout run" $?

rm -rf "$out"
exit $fail
