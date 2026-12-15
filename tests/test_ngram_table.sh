#!/bin/bash
# Q4.8c: --ngram-table and the config key ngram_table name the n-gram table file of a qwen4exp model. 37-token prompt, 4 greedy tokens on the CPU:
#   the model's own part-2 file named explicitly gives the default's logits; another table gives others (and finite ones); the config key does what the flag does,
#   the flag wins over it and --no-config ignores it; a file that does not match is refused naming both files; a prompt cache made with one table is not reused with another;
#   a model without an n-gram table refuses the flag and ignores the config key with a note; a named table that is none of the supported ones (a reflink copy of the other table with
#   one byte changed; not checked where the file system cannot reflink) runs with a warning, the two supported ones run without it. The other table must be a supported one.
# Usage: tests/test_ngram_table.sh <Qwen4 part 1> <build dir> <oracle dir> <other table> [Qwen3.6 model]. Skips (77) without the files.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
table=$4
other=${5:-}
here=$(cd "$(dirname "$0")" && pwd)
part2=${model%-00001-of-00002.gguf}-00002-of-00002.gguf
if [ ! -f "$model" ] || [ ! -f "$part2" ] || [ ! -f "$table" ] || [ ! -f "$oracle/p37.ids" ]; then
    echo "no Qwen4 model, n-gram table or oracle prompt: skipped"
    exit 77
fi
. "$here/isolate_config.sh"
work=$build/ngram_table_work
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
mkdir -p "$work/xdg/sluice"
fail() { echo "ngram_table: $*"; exit 1; }
run() { # name sluice-args...
    local name=$1
    shift
    "$build/sluice" -m "$model" --cpu --tokens "$oracle/p37.ids" -n 4 --temp 0 --ignore-eos --draft-max 0 -c 4096 --cache-mib 6144 --dump-logits "$work/$name.logits" "$@" > "$work/$name.out" 2> "$work/$name.err" ||
        fail "run $name failed: $(tail -n 3 "$work/$name.err")"
}
run default
run own --ngram-table "$part2"
cmp -s "$work/default.logits" "$work/own.logits" || fail "the model's own table named explicitly gives other logits"
grep -qF "n-gram table $part2" "$work/own.err" || fail "the table file is not reported"
grep -q "n-gram table " "$work/default.err" && grep -q "^sluice: n-gram table" "$work/default.err" && fail "the default run reports a separate table"
run other --ngram-table "$table"
cmp -s "$work/default.logits" "$work/other.logits" && fail "the other table changes nothing: it was not read"
python3 -I -c "
import array, math, sys
a = array.array('f'); a.frombytes(open(sys.argv[1], 'rb').read())
sys.exit(0 if len(a) == 5 * 248320 and all(map(math.isfinite, a)) else 1)" "$work/other.logits" || fail "non-finite logits with the other table"

grep -q "warning: the n-gram table" "$work/own.err" "$work/other.err" && fail "a supported table is warned about"
if cp --reflink=always "$table" "$work/changed.gguf" 2> "$work/cp.err"; then
    printf 'X' | dd of="$work/changed.gguf" bs=1 seek=1048581 conv=notrunc status=none
    run changed --ngram-table "$work/changed.gguf"
    grep -qF "warning: the n-gram table $work/changed.gguf is none of the supported tables" "$work/changed.err" || fail "no warning for a table that is none of the supported ones"
    rm "$work/changed.gguf"
else
    echo "ngram_table: no reflink here, the warning for an unknown table is not checked"
fi

printf 'ngram_table = %s\n' "$table" > "$work/xdg/sluice/config"
export XDG_CONFIG_HOME=$work/xdg
run cfg
cmp -s "$work/other.logits" "$work/cfg.logits" || fail "the config key does not pick the table"
run flagwins --ngram-table "$part2"
cmp -s "$work/default.logits" "$work/flagwins.logits" || fail "the flag does not win over the config"
run noconfig --no-config
cmp -s "$work/default.logits" "$work/noconfig.logits" || fail "--no-config still reads the table from the config"

if [ -n "$other" ] && [ -f "$other" ]; then
    # a model without an n-gram table: the config key is ignored with a note, the flag is refused
    "$build/sluice" -m "$other" --cpu -p Hi -n 2 --temp 0 > "$work/q36.out" 2> "$work/q36.err" || fail "a Qwen3.6 run with ngram_table in the config failed: $(tail -n 3 "$work/q36.err")"
    grep -q "ngram_table .* ignored" "$work/q36.err" || fail "no note that the config's table is ignored"
    if "$build/sluice" -m "$other" --cpu -p Hi -n 2 --ngram-table "$table" > "$work/q36f.out" 2> "$work/q36f.err"; then fail "--ngram-table on a model without one was accepted"; fi
    grep -q "has no n-gram table" "$work/q36f.err" || fail "wrong message: $(tail -n 2 "$work/q36f.err")"
    wrong=$other
else
    wrong=$model
fi
export XDG_CONFIG_HOME=$work/none
if "$build/sluice" -m "$model" --cpu --tokens "$oracle/p37.ids" -n 1 --ngram-table "$wrong" > "$work/bad.out" 2> "$work/bad.err"; then fail "a file that is no table was accepted"; fi
grep -qF "the n-gram table $wrong does not match the model $model" "$work/bad.err" || fail "the refusal does not name both files: $(tail -n 2 "$work/bad.err")"

run pc1 --prompt-cache "$work/pc"
if "$build/sluice" -m "$model" --cpu --tokens "$oracle/p37.ids" -n 4 --temp 0 -c 4096 --prompt-cache "$work/pc" --ngram-table "$table" > "$work/pc2.out" 2> "$work/pc2.err"; then
    fail "a prompt cache made with another table was accepted"
fi
grep -q "refused: made for another model file" "$work/pc2.err" || fail "wrong refusal of the prompt cache: $(tail -n 2 "$work/pc2.err")"
clean_dumps "$build" "$work"
echo "ngram_table: PASS"
