#!/bin/bash
# M2p-a: the CLI loads each synthetic model with its profile and renders a chat prompt (tests/synth_vocab.h): --chat gives the template's tokens (the first is <|im_start|>, id 268), the
# system turn of the profile (the effort line for qwen4exp) is in them, and a short greedy generation runs. Needs no real model. SLUICE_TEST_LAUNCHER prefixes the binary
# (on a machine without AVX-VNNI-INT8: "sde64 -lnl --", docs/dev/testing.md).
# Usage: tests/test_synth_cli.sh <build dir>
set -eu
build=$(cd "${1:-build}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
. "$here/isolate_config.sh"
work=$build/synth_cli_work
rm -rf "$work"
mkdir -p "$work"
mapfile -t models < <("$build/make_synth" "$work")
launcher=${SLUICE_TEST_LAUNCHER:-}
run() { # run args...: the binary under the launcher
    $launcher "$build/sluice" "$@"
}
fail() { echo "FAIL: $*"; exit 1; }
for i in 0 1 2; do
    m=${models[$i]}
    name=$(basename "$m")
    run -m "$m" --cpu --no-config --cache-mib 64 -c 512 -b 16 -t 2 --chat -p "hello there" --dump-tokens "$work/$i.ids" 2> "$work/$i.err" || { cat "$work/$i.err"; fail "$name: --chat --dump-tokens"; }
    first=$(head -1 "$work/$i.ids")
    [ "$first" = 268 ] || fail "$name: the first token of the chat prompt is $first, not <|im_start|> (268)"
    n=$(wc -l < "$work/$i.ids")
    [ "$n" -gt 10 ] || fail "$name: only $n tokens"
    grep -q '^272$\|^271$' "$work/$i.ids" || fail "$name: no thinking tag in the chat prompt"
    run -m "$m" --cpu --no-config --cache-mib 64 -c 512 -b 16 -t 2 --chat -p "hello there" -n 3 --temp 0 > "$work/$i.out" 2>> "$work/$i.err" || { cat "$work/$i.err"; fail "$name: generation"; }
    echo "$name: loaded with its profile, the chat prompt is $n tokens (first $first), generation ran ($(wc -c < "$work/$i.out") bytes)"
done
# qwen4exp's system turn carries the effort line, qwen35moe's has none: the first prompt of qwen4exp is longer by it
n0=$(wc -l < "$work/0.ids"); n1=$(wc -l < "$work/1.ids")
[ "$n0" -gt "$n1" ] || fail "the qwen4exp chat prompt ($n0 tokens) is not longer than qwen35moe's ($n1): its effort line is missing"
echo ok
