#!/bin/bash
# Leak and memory-error check on a sanitizer build (cmake -DSLUICE_SYCL=OFF -DSLUICE_SANITIZE=address, docs/dev/testing.md). Usage:
#   tests/test_leaks.sh model.gguf [build dir]
# Piped -i sessions with /reset, /preset, /think, /system and /stats cycles, the Ctrl-C hooks (drop, keep, the long-turn state save), drafting on and
# off, the tools and a full-context stop, each under LeakSanitizer: a session fails on any sanitizer report or a nonzero exit. One-shot runs
# (no -i) are not covered on purpose (see the end of this file).
set -u
model=$1
build=${2:-build}
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
out=$build/leaks
rm -rf "$out"
mkdir -p "$out"
fail=0
S="$build/sluice"
export ASAN_OPTIONS=detect_leaks=1:exitcode=23:abort_on_error=0
export LSAN_OPTIONS=print_suppressions=0
# icx's sanitizer runtime prints stack frames as addresses unless it finds llvm-symbolizer (oneAPI keeps it next to icx)
if [ -z "${ASAN_SYMBOLIZER_PATH:-}" ]; then
    sym=$(ls /opt/intel/oneapi/compiler/*/bin/compiler/llvm-symbolizer 2>/dev/null | tail -n 1)
    [ -n "$sym" ] && export ASAN_SYMBOLIZER_PATH=$sym
fi
base=(-m "$model" --temp 0 --cache-mib 2048 -c 4096)
LONG='Please remember this long sentence: alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu.'

# session NAME INPUT [env VAR=val ...] -- [flags]: a piped -i session; PASS when it exits 0 and the sanitizer says nothing
session() {
    local name=$1 input=$2
    shift 2
    local envs=()
    while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
    shift
    printf '%b' "$input" | env "${envs[@]}" "$S" "${base[@]}" -i --stats --think off -n 6 "$@" >"$out/$name.out" 2>"$out/$name.err"
    local rc=$?
    if [ $rc -eq 0 ] && ! grep -Eq 'Sanitizer|ERROR: ' "$out/$name.err"; then echo "$name: PASS"; else echo "$name: FAIL (exit $rc, see $out/$name.err)"; fail=1; fi
}

CYCLE="Name a color.\nName another one.\n/reset\n/preset coder\nName a number.\n/think on\nName a fruit.\n/think off\n/stats\n/reset\n/preset planner\nName a tree.\n/system Be terse.\nName a river.\n/preset chat\n/reset\nName a city.\n/stats\n"
session cycle0 "$CYCLE" -- --draft-max 0
session cycle2 "$CYCLE" -- --draft-max 2
session keep0 'Tell a long story.\nName a color.\n' SLUICE_TEST_INTERRUPT_AFTER=3 -- --ignore-eos --draft-max 0
session keep2 'Tell a long story.\nName a color.\n' SLUICE_TEST_INTERRUPT_AFTER=3 -- --ignore-eos --draft-max 2
session drop_first "Name a color.\n$LONG\nName another one.\n" SLUICE_TEST_INTERRUPT_PREFILL=2 -- -b 24
session drop_last "Name a color.\n$LONG\nName another one.\n" SLUICE_TEST_INTERRUPT_PREFILL=2:last -- -b 24 --draft-max 2
session drop_short 'Name a color.\nName a number.\nName another one.\n' SLUICE_TEST_INTERRUPT_PREFILL=2:last -- -b 24
session drop_twice "Name a color.\n$LONG one.\n$LONG two.\nName another one.\n" SLUICE_TEST_INTERRUPT_PREFILL=3 -- -b 24 --draft-max 2
session tools 'Name a color.\n/tool list_dir path=.\n/tool read_file path=README.md max_lines=3\n/tool find_files pattern=*.md\n/tool search text=sluice path=.\n/reset\nName a color.\n' -- --tools auto --tools-root "$(cd "$(dirname "$0")/.." && pwd)"
session full 'Name a color.\nName another one.\n' -- -c 40 --ignore-eos -n 30

# a session started from a config file (model, preset and sampling from the file, a [model] section that does not match): its allocations are freed too
cat >"$out/leaks.conf" <<EOF
model = $model
preset = coder
temp = 0
ctx = 4096
cache_mib = 2048
tools_i = auto
[model Some-Other-Model]
temp = 0.5
EOF
printf '%b' 'Name a color.\n/preset planner\nName a number.\n/stats\n' | "$S" --config "$out/leaks.conf" -i --stats --think off -n 6 >"$out/config.out" 2>"$out/config.err"
rc=$?
if [ $rc -eq 0 ] && grep -q "^sluice: config $out/leaks.conf\$" "$out/config.err" && ! grep -Eq 'Sanitizer|ERROR: ' "$out/config.err"; then echo "config: PASS"; else echo "config: FAIL (exit $rc, see $out/config.err)"; fail=1; fi

# Not covered on purpose: the one-shot runs (no -i) keep the tokenizer, the settings and the profile until the process ends and free none of
# them (one allocation each, ~100 MiB in all, no per-turn growth: there are no turns); only the -i session, which a user leaves open, is checked.
exit $fail
