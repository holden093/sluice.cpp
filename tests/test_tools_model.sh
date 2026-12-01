#!/bin/bash
# Tool calling with the model, piped -i (no terminal): tests/test_tools_model.sh model.gguf [build dir]
# - tools off (the default of -i, and --tools off) leave the prompt as it was: the first tokens of the context equal the one-shot --chat prompt; --tools auto adds the tool block
# - --tools ask without a terminal cannot ask: a call that needs approval is not allowed
# - the call limit (--tools-max-calls 1): one call runs, the next gets the limit error and the model answers
# - a result that does not fit the context (-c 3000) is cut to fit
# - one end-to-end task: the model finds the file that defines term_restore with the tools and says so
set -u
model=${1:-}
build=${2:-build}
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
if [ -z "$model" ]; then echo "usage: tests/test_tools_model.sh <model.gguf> [build dir]" >&2; exit 1; fi
S="$build/sluice"
root=$(cd "$(dirname "$0")/.." && pwd) # the project: the tools read it, whatever the directory the test runs in
out=$build/tools_model
rm -rf "$out"
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
export SLUICE_PROFILE_DIR=${SLUICE_PROFILE_DIR:-}
[ -z "$SLUICE_PROFILE_DIR" ] && unset SLUICE_PROFILE_DIR
base=(-m "$model" -P chat --temp 0 -c 16384 --cache-mib 4096)

"$S" "${base[@]}" --chat -p "Name a color." --dump-tokens "$out/oneshot.ids" >/dev/null 2>&1
n=$(wc -l <"$out/oneshot.ids")
for mode in default off auto; do
    flag=(); [ "$mode" != default ] && flag=(--tools "$mode")
    printf 'Name a color.\n' | SLUICE_TEST_DUMP_HISTORY="$out/hist_$mode.ids" "$S" "${base[@]}" -i -n 2 --think off "${flag[@]}" >"$out/$mode.out" 2>"$out/$mode.err"
done
head -n "$n" "$out/hist_default.ids" | cmp -s - "$out/oneshot.ids"
check "-i without --tools: the prompt is the one-shot chat prompt (the tool block is not sent)" $?
head -n "$n" "$out/hist_off.ids" | cmp -s - "$out/oneshot.ids"
check "-i --tools off: the same" $?
! head -n "$n" "$out/hist_auto.ids" | cmp -s - "$out/oneshot.ids" && [ "$(wc -l <"$out/hist_auto.ids")" -gt "$(( $(wc -l <"$out/hist_off.ids") + 400 ))" ]
check "-i --tools auto: the tool block is in the context (400+ more tokens)" $?
cmp -s "$out/default.out" "$out/off.out"
check "-i without --tools and with --tools off print the same" $?

[ "${TOOLS_MODEL_QUICK:-}" = 1 ] && exit $fail # the prompt checks only (mutation runs)
printf '/tool read_file path=docs/runbook/running.md\n/tool read_file path=.git/config\n/tool read_file path=/etc/passwd\n' | "$S" "${base[@]}" -i -n 2 --think off --tools ask --tools-root "$root" >"$out/ask.out" 2>"$out/ask.err"
grep -q "not allowed without a terminal" "$out/ask.out" && ! grep -q "root:" "$out/ask.out" && grep -q "refused" "$out/ask.out"
check "-i --tools ask piped: calls that need approval are denied, /etc/passwd refused" $?
printf '/tool read_file path=docs/runbook/running.md max_lines=3\n/tool read_file path=.git/config\n/tool find_files pattern=term.[ch]\n/tool nonsense\n' | "$S" "${base[@]}" -i -n 2 --think off --tools auto --tools-root "$root" >"$out/auto_tool.out" 2>"$out/auto_tool.err"
grep -q "^\[tool 1\] ran: " "$out/auto_tool.out" && grep -q "not allowed without a terminal" "$out/auto_tool.out" && grep -q "^src/term.c$" "$out/auto_tool.out" && grep -q "unknown tool" "$out/auto_tool.out"
check "-i --tools auto piped: /tool runs inside the root, asks (denied) for .git/config, finds files, errors are results" $?

task='Which file defines the function term_restore? Use the tools to find out, then answer with the path.'
printf '%s\n' "$task" | "$S" "${base[@]}" -P coder -i --tools auto --tools-root "$root" >"$out/e2e.out" 2>"$out/e2e.err"
grep -q "^\[tool 1\]" "$out/e2e.out" && tail -n 8 "$out/e2e.out" | grep -qE '(^|[^/A-Za-z0-9._-])src/term\.c'
check "-i --tools auto: the model finds the definition of term_restore with the tools" $?
# the call limit: a task that needs two calls one after the other; the second call is over the limit, gets the error result, and the model answers (no raw call at the end)
task2='Find the file that defines the function term_restore with the search tool, then read its first 3 lines with read_file and quote the first line.'
printf '%s\n' "$task2" | "$S" "${base[@]}" -P coder -i --tools auto --tools-root "$root" --tools-max-calls 1 >"$out/limit.out" 2>"$out/limit.err"
[ "$(grep -c '^\[tool [0-9]*\] ran' "$out/limit.out")" -eq 1 ] && grep -q '^\[tool [0-9]*\] refused' "$out/limit.out" && ! tail -n 6 "$out/limit.out" | grep -q '<tool_call>' && [ -n "$(tail -n 3 "$out/limit.out" | tr -d '[:space:]')" ]
check "--tools-max-calls 1: one call runs, the next one gets the limit error, and an answer follows (no raw call at the end)" $?
# a result that does not fit the context is cut to what fits and the turn goes on
printf '%s\n' 'Use read_file to read docs/runbook/running.md with max_lines=400 and tell me its first heading.' | "$S" -m "$model" -P chat --temp 0 -c 3000 --cache-mib 4096 --stats -i --tools auto --tools-root "$root" --think off >"$out/fit.out" 2>"$out/fit.err"
grep -q 'cut to fit the context' "$out/fit.err" && ! grep -q 'does not fit' "$out/fit.err" && grep -q '^\[tool 1\] ran' "$out/fit.out" && ! tail -n 4 "$out/fit.out" | grep -q '<tool_call>' && tail -n 4 "$out/fit.out" | grep -qi 'runbook'
check "a result that does not fit the context (-c 3000) is cut to fit, the model answers" $?
exit $fail
