#!/bin/bash
# The interactive mode (-i) on the real model. Usage: tests/test_interactive.sh model.gguf [build dir]
# Piped sessions (equivalence, state carried, commands, Ctrl-C hook, context) and pseudo-terminal sessions (status bar, real signals).
# HEAD_SLUICE=<binary built at the base commit> adds the check that the one-shot runs print the same bytes as before; HEAD_PROFILE_DIR=<dir with the base commit's
# profiles/qwen35moe.profile> is the profile directory that binary uses (the working tree's profile has keys the base binary does not know).
set -u
model=$1
build=${2:-build}
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
here=$(cd "$(dirname "$0")" && pwd)
out=$build/interactive
rm -rf "$out"
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
S="$build/sluice"
base=(-m "$model" --temp 0 --cache-mib 4096 -c 4096)
ESC=$(printf '\033')

# run NAME INPUT [flags]: a piped session. stdout -> $out/NAME.out, stderr -> $out/NAME.err, token ids of the context at the end -> $out/NAME.ids
run() {
    local name=$1 input=$2
    shift 2
    printf '%b' "$input" | SLUICE_TEST_DUMP_HISTORY="$out/$name.ids" timeout 900 "$S" "${base[@]}" -i --stats "$@" >"$out/$name.out" 2>"$out/$name.err"
}
# field NAME TURN: "prompt context_before context_after generated" of a turn's stats line
field() { sed -n "s/^turn $2: prompt \([0-9]*\) tokens (context \([0-9]*\) -> \([0-9]*\)).*generated \([0-9]*\) tokens.*/\1 \2 \3 \4/p" "$out/$1.err"; }
ntok() { rm -f "$out/n.ids"; "$S" "${base[@]}" --dump-tokens "$out/n.ids" "$@" >/dev/null 2>&1; wc -l <"$out/n.ids"; }

# 1. Equivalence: two greedy turns give the bytes of two one-shot runs on the same token ids.
run eq 'List the numbers from one to five.\nNow list them in French.\n' --think off -n 20
read -r p1 b1 a1 g1 < <(field eq 1)
read -r p2 b2 a2 g2 < <(field eq 2)
head -n "${a1:-0}" "$out/eq.ids" >"$out/pre1.ids"
head -n "${a2:-0}" "$out/eq.ids" >"$out/pre2.ids"
"$S" "${base[@]}" --tokens "$out/pre1.ids" -n "${g1:-1}" --think off >"$out/ref1.out" 2>/dev/null
"$S" "${base[@]}" --tokens "$out/pre2.ids" -n "${g2:-1}" --think off >"$out/ref2.out" 2>/dev/null
[ "${g1:-0}" -ge 5 ] && [ "${g2:-0}" -ge 5 ] && cat "$out/ref1.out" "$out/ref2.out" | cmp - "$out/eq.out"
check "two interactive turns equal two one-shot runs on the same ids ($g1 + $g2 tokens)" $?

# 1b. The same from the rendered text: template pieces + turn 1 + reply 1 as printed + the end of the assistant turn + turn 2, one-shot.
python3 -I - "$out/ref1.out" "$out/rendered.txt" <<'PY'
import sys
reply = open(sys.argv[1], "rb").read()
assert reply.endswith(b"\n")
text = (b"<|im_start|>user\nList the numbers from one to five.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" + reply[:-1] +
        b"<|im_end|>\n<|im_start|>user\nNow list them in French.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
open(sys.argv[2], "wb").write(text)
PY
"$S" "${base[@]}" -f "$out/rendered.txt" --dump-tokens "$out/rendered.ids" >/dev/null 2>&1
head -n "${a2:-0}" "$out/eq.ids" | cmp - "$out/rendered.ids"
check "the session's context ids equal the tokens of the rendered text" $?
"$S" "${base[@]}" -f "$out/rendered.txt" -n "${g2:-1}" >"$out/rendered.out" 2>/dev/null
cmp "$out/rendered.out" "$out/ref2.out"
check "a one-shot run on the rendered text gives turn 2's bytes" $?

# 2. State carried: turn 2 reads only its own tokens, and turn 1 started from an empty context.
n2=$(ntok --chat -p 'Now list them in French.' --think off)
[ "${p2:-0}" -eq "$n2" ] && [ "${b2:-0}" -eq "${b2:-1}" ] && [ "${b2:-0}" -gt "${a1:-0}" ] && [ "${b1:-1}" -eq 0 ] && [ "$((a2 - b2))" -eq "$n2" ]
check "turn 2 processed only its own $n2 tokens (context $b2 -> $a2), turn 1 started at $b1" $?

# 3. Piped stdout: no escape sequence anywhere.
! grep -q "$ESC" "$out/eq.out" "$out/eq.err"
check "piped output has no escape sequences" $?

# 4. /reset: the next turn is a fresh first turn.
run reset 'List the numbers from one to five.\n/reset\nList the numbers from one to five.\n' --think off -n 12
read -r q1 c1 d1 h1 < <(field reset 1); read -r q2 c2 d2 h2 < <(field reset 2)
[ "${c1:-1}" -eq 0 ] && [ "${c2:-1}" -eq 0 ] && [ "${d1:-0}" -eq "${d2:-1}" ] && [ "${q1:-0}" -eq "${q2:-1}" ] && awk -v a="$out/reset.a" -v b="$out/reset.b" '/^new conversation$/ { f = 1; next } { print > (f ? b : a) }' "$out/reset.out" && cmp "$out/reset.a" "$out/reset.b" && [ -s "$out/reset.a" ]
check "/reset gives an empty context and the same greedy reply ($c2 -> $d2)" $?

# 5. /think on|off changes the assistant prefix (the template's thinking piece)
run think '/think on\nName a color.\n/think off\nName a color.\n' -n 2
read -r t1 x1 y1 z1 < <(field think 1); read -r t2 x2 y2 z2 < <(field think 2)
on=$(ntok --chat -p 'Name a color.' --think on); off=$(ntok --chat -p 'Name a color.' --think off)
[ "$on" -ne "$off" ] && [ "${t1:-0}" -eq "$on" ] && [ "${t2:-0}" -eq "$off" ]
check "/think on|off: prompt tokens $t1 (on, expected $on) and $t2 (off, expected $off)" $?
grep -q 'thinking on for the next turns' "$out/think.out" && grep -q 'thinking off for the next turns' "$out/think.out"
check "/think answers" $?

# 6. /system: the system turn is rendered before the first user turn and the conversation restarts
run system '/system Be terse.\nName a color.\n' --think off -n 2
read -r s1 sb sa sg < <(field system 1)
ns=$(ntok -p $'<|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>user\nName a color.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
[ "${s1:-0}" -eq "$ns" ] && [ "${sb:-1}" -eq 0 ]
check "/system renders the system turn ($s1 tokens, expected $ns)" $?
run sysflag 'Name a color.\n' --think off -n 2 --system 'Be terse.'
read -r f1 fb fa fg < <(field sysflag 1)
[ "${f1:-0}" -eq "$ns" ]
check "--system renders the same system turn" $?

# 7. /preset: sampling values and their sources are printed; an unknown preset is a message and the session goes on; drafting stays as loaded
printf '/preset coder\n/preset planner\n/preset chat\n/preset nope\n/stats\n' | "$S" -m "$model" --cache-mib 4096 -c 4096 -i -n 2 >"$out/preset.out" 2>"$out/preset.err"
grep -Eq '^  temp +0\.6 +<- .*qwen35moe\.profile \[preset coder\]$' "$out/preset.err" && grep -Eq '^  temp +1 +<- .*\[preset planner\]$' "$out/preset.err" && grep -Eq '^  temp +0\.7 +<- .*\[preset chat\]$' "$out/preset.err" \
    && grep -Eq '^  presence_penalty +1\.5 +<- .*\[preset chat\]$' "$out/preset.err" && grep -q 'preset chat for the next turns' "$out/preset.out"
check "/preset prints the values and their sources for each preset" $?
printf '/preset coder\n' | "$S" -m "$model" --cache-mib 4096 -c 4096 -i --temp 0.2 -n 2 >"$out/preset2.out" 2>"$out/preset2.err"
grep -Eq '^  temp +0\.2 +<- flag --temp$' "$out/preset2.err" && grep -Eq '^  top_p +0\.95 +<- .*\[preset coder\]$' "$out/preset2.err"
check "/preset keeps the flags of the command line" $?
# the preset's sampling and thinking apply to the next turns: chat is thinking off (16 prompt tokens), coder thinking on (14)
printf '/preset chat\nName a color.\n/preset coder\nName a color.\n' | "$S" -m "$model" --cache-mib 4096 -c 4096 -i --stats --temp 0 -n 2 >"$out/preset3.out" 2>"$out/preset3.err"
read -r w1 _ _ _ < <(field preset3 1); read -r w2 _ _ _ < <(field preset3 2)
[ "${w1:-0}" -eq "$(ntok --chat -p 'Name a color.' --think off)" ] && [ "${w2:-0}" -eq "$(ntok --chat -p 'Name a color.' --think on)" ]
check "/preset changes the thinking prefix of the next turns ($w1, $w2)" $?
grep -q "note: preset coder has draft_max 1, drafting stays as loaded (0)" "$out/preset.err"
check "/preset says drafting stays as loaded" $?
grep -q "unknown preset 'nope'" "$out/preset.err" && grep -q '^conversation ' "$out/preset.out"
check "an unknown preset is an error line and the session continues" $?

# 8. Unknown command, /help, /quit and end of input
run unk '/frobnicate\n/help\n/quit\nName a color.\n' -n 2
[ "$(grep -c "unknown command '/frobnicate'" "$out/unk.err")" -eq 1 ] && grep -q '^/stats ' "$out/unk.out" && ! grep -q '^turn ' "$out/unk.err"
check "unknown command: one line; /help lists; nothing after /quit runs" $?
printf '' | "$S" "${base[@]}" -i >/dev/null 2>&1
check "end of input exits 0" $?
printf '/quit\n' | "$S" "${base[@]}" -i >/dev/null 2>&1
check "/quit exits 0" $?

# 9. Multi-line turns
run multi 'line one \\\nline two\n"""\nblock one\nblock two\n"""\n' --think off -n 2
read -r m1 _ _ _ < <(field multi 1); read -r m2 _ _ _ < <(field multi 2)
e1=$(ntok --chat -p $'line one \nline two' --think off); e2=$(ntok --chat -p $'block one\nblock two' --think off)
[ "${m1:-0}" -eq "$e1" ] && [ "${m2:-0}" -eq "$e2" ]
check "a trailing backslash and a \"\"\" block make one multi-line turn ($m1/$e1, $m2/$e2)" $?

# 10. Ctrl-C (SLUICE_TEST_INTERRUPT_AFTER acts as Ctrl-C after N tokens of the first reply): back at the prompt, partial reply and suffix kept
printf 'Tell a long story.\nName a color.\n' | SLUICE_TEST_INTERRUPT_AFTER=3 SLUICE_TEST_DUMP_HISTORY="$out/int.ids" "$S" "${base[@]}" -i --stats --think off --ignore-eos -n 6 >"$out/int.out" 2>"$out/int.err"
read -r i1 ib ia ig < <(field int 1); read -r i2 ib2 ia2 ig2 < <(field int 2)
grep -q '^turn 1: .*generated 3 tokens.*stop interrupted' "$out/int.err" && grep -q '^turn 2: .*generated 6 tokens.*stop length' "$out/int.err"
check "the hook stops the first reply after 3 tokens and the second turn runs" $?
suffix_n=$(ntok -p $'<|im_end|>\n')
tail -n "$suffix_n" "$out/int.ids" >"$out/int.tail"
"$S" "${base[@]}" --dump-tokens "$out/suffix.ids" -p $'<|im_end|>\n' >/dev/null 2>&1
# the context after turn 1 is the prompt, 3 reply tokens and the suffix; turn 2 starts there
[ "$ib2" -eq "$((ia + 3 + suffix_n))" ]
check "turn 2 starts after prompt + 3 partial tokens + $suffix_n suffix tokens ($ib2)" $?
printf 'Tell a long story.\n' | SLUICE_TEST_INTERRUPT_AFTER=3 SLUICE_TEST_DUMP_HISTORY="$out/int1.ids" "$S" "${base[@]}" -i --think off --ignore-eos -n 6 >/dev/null 2>&1
tail -n "$suffix_n" "$out/int1.ids" | cmp - "$out/suffix.ids"
check "the interrupted turn is closed with the assistant suffix tokens" $?

# 11. Context: a turn that does not fit is refused whole, a reply that hits the limit says so
printf 'Name a color.\nName another one.\n' | SLUICE_TEST_DUMP_HISTORY="$out/fit.ids" "$S" -m "$model" --temp 0 --cache-mib 4096 -c 50 -i --stats --think off --ignore-eos -n 8 >"$out/fit.out" 2>"$out/fit.err"
read -r k1 kb ka kg < <(field fit 1)
grep -q 'does not fit' "$out/fit.err" && grep -q '/reset' "$out/fit.err" && ! grep -q '^turn 2:' "$out/fit.err" && [ "$(wc -l <"$out/fit.ids")" -eq "$((ka + 8 + suffix_n))" ]
check "a turn that does not fit is refused with nothing inserted (context stays $((ka + 8 + suffix_n)))" $?
printf 'Name a color.\n' | "$S" -m "$model" --temp 0 --cache-mib 4096 -c 40 -i --stats --think off --ignore-eos -n 100 >"$out/full.out" 2>"$out/full.err"
grep -q 'context full at 40 tokens' "$out/full.err" && grep -q 'stop context full' "$out/full.err"
check "a reply that hits the limit stops with the context-full message" $?

# 11b. Ctrl-C while a long turn (longer than -b) is being read drops the whole turn: the next output and the context equal a session without it
printf 'Name a color.\nPlease remember this long sentence: alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu.\nName another one.\n' | SLUICE_TEST_INTERRUPT_PREFILL=2 SLUICE_TEST_DUMP_HISTORY="$out/dropA.ids" "$S" "${base[@]}" -i --stats --think off -n 12 -b 24 >"$out/dropA.out" 2>"$out/dropA.err"
run dropB 'Name a color.\nName another one.\n' --think off -n 12 -b 24
grep -q 'turn dropped' "$out/dropA.err" && cmp "$out/dropA.out" "$out/dropB.out" && cmp "$out/dropA.ids" "$out/dropB.ids" && [ -s "$out/dropB.ids" ]
check "a turn interrupted during its prefill is dropped whole (stdout and context ids equal the session without it)" $?
run dropC 'Name a color.\nPlease remember this long sentence: alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu.\nName another one.\n' --think off -n 12 -b 24
[ "$(wc -l <"$out/dropC.ids")" -gt "$(wc -l <"$out/dropB.ids")" ] && ! grep -q 'turn dropped' "$out/dropC.err"
check "control: without the interrupt the long turn is kept (longer context)" $?

# 11b2. The rule is one: Ctrl-C before the first reply token drops the turn, whatever its length or batch; after it the partial reply is kept.
LONG='Please remember this long sentence: alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu.'
drop_case() { # NAME HOOK INPUT_WITH_TURN INPUT_WITHOUT [flags]: the session with the hook equals the one without the interrupted turn
    local name=$1 hook=$2 with=$3 without=$4
    shift 4
    printf '%b' "$with" | SLUICE_TEST_INTERRUPT_PREFILL=$hook SLUICE_TEST_DUMP_HISTORY="$out/$name.ids" timeout 900 "$S" "${base[@]}" -i --stats --think off -n 12 "$@" >"$out/$name.out" 2>"$out/$name.err" # F1: 20 runs alone and 10 under load never failed (docs/history/2026-11-epic/results.md); a hang now fails after 15 min instead of blocking ctest
    run "$name-ref" "$without" --think off -n 12 "$@"
    grep -q 'turn dropped' "$out/$name.err" && cmp "$out/$name.out" "$out/$name-ref.out" && cmp "$out/$name.ids" "$out/$name-ref.ids" && [ -s "$out/$name-ref.ids" ]
}
drop_case dlast '2:last' "Name a color.\n$LONG\nName another one.\n" 'Name a color.\nName another one.\n' -b 24
check "Ctrl-C during the last prefill batch of a long turn drops it (stdout and ids equal the session without it)" $?
drop_case dshort '2:last' 'Name a color.\nName a number.\nName another one.\n' 'Name a color.\nName another one.\n' -b 24
check "Ctrl-C during a one-batch turn drops it" $?
drop_case dtwice 3 "Name a color.\n$LONG one.\n$LONG two.\nName another one.\n" "Name a color.\n$LONG one.\nName another one.\n" -b 24
check "a long turn dropped after an earlier long turn: the earlier one stays (the state is saved before every turn)" $?
BIG=$(seq -s ' ' 1 1900)
nb=$(ntok -p "$BIG")
[ "$nb" -gt 8000 ] && [ "$nb" -lt 11000 ]
check "the big turn has $nb tokens (more than -b 8000)" $?
drop_case dbig '2:last' "Name a color.\n$BIG\nName another one.\n" 'Name a color.\nName another one.\n' -b 8000 -c 12288
check "Ctrl-C during the last batch of an $nb-token turn at -b 8000 drops it" $?
# after the first reply token the partial reply is kept and the turn is closed
printf 'Name a color.\nName another one.\n' | SLUICE_TEST_INTERRUPT_AFTER=1 SLUICE_TEST_DUMP_HISTORY="$out/k1.ids" "$S" "${base[@]}" -i --stats --think off --ignore-eos -n 6 >"$out/k1.out" 2>"$out/k1.err"
read -r k1p k1b k1a k1g < <(field k1 1); read -r k2p k2b k2a k2g < <(field k1 2)
grep -q '^turn 1: .*generated 1 tokens.*stop interrupted' "$out/k1.err" && ! grep -q 'turn dropped' "$out/k1.err" && [ "$k2b" -eq "$((k1a + 1 + suffix_n))" ]
check "Ctrl-C right after the first reply token keeps that token and closes the turn (turn 2 starts at $k2b)" $?

# 11c. Drafting in -i: a greedy session with --draft-max 2 gives the stdout and the context ids of --draft-max 0 (a stop by length and a stop at the end of the reply)
for mode in length eos; do
    flags=(--think off); [ "$mode" = length ] && flags+=(-n 20)
    run "d0$mode" 'List the numbers from one to five.\nNow list them in French.\nName a color.\n' "${flags[@]}" --draft-max 0
    run "d2$mode" 'List the numbers from one to five.\nNow list them in French.\nName a color.\n' "${flags[@]}" --draft-max 2
    cmp "$out/d0$mode.out" "$out/d2$mode.out" && cmp "$out/d0$mode.ids" "$out/d2$mode.ids" && [ -s "$out/d2$mode.ids" ]
    check "-i with --draft-max 2 equals --draft-max 0 (stop by $mode: stdout and context ids)" $?
done
printf 'Tell a long story.\nName a color.\n' | SLUICE_TEST_INTERRUPT_AFTER=3 SLUICE_TEST_DUMP_HISTORY="$out/dint.ids" "$S" "${base[@]}" -i --stats --think off --ignore-eos -n 6 --draft-max 2 >"$out/dint.out" 2>"$out/dint.err"
grep -q '^turn 1: .*stop interrupted' "$out/dint.err" && grep -q '^turn 2: ' "$out/dint.err"
check "Ctrl-C with drafting returns to the prompt and the next turn runs" $?
# Ctrl-C with drafting stops at the same token as without drafting: same stdout, same context ids, same next turn (N emitted tokens)
for N in 1 2 3 5; do
    for d in 0 1 2; do
        printf 'Tell a long story.\nName a color.\n' | SLUICE_TEST_INTERRUPT_AFTER=$N SLUICE_TEST_DUMP_HISTORY="$out/di$N-$d.ids" "$S" "${base[@]}" -i --stats --think off --ignore-eos -n 12 --draft-max $d >"$out/di$N-$d.out" 2>"$out/di$N-$d.err"
    done
    cmp "$out/di$N-0.out" "$out/di$N-1.out" && cmp "$out/di$N-0.out" "$out/di$N-2.out" && cmp "$out/di$N-0.ids" "$out/di$N-1.ids" && cmp "$out/di$N-0.ids" "$out/di$N-2.ids" \
        && grep -q '^turn 1: .*generated '"$N"' tokens.*stop interrupted' "$out/di$N-2.err" && grep -q '^turn 2: ' "$out/di$N-2.err"
    check "Ctrl-C after $N emitted tokens: --draft-max 1 and 2 give the stdout, context ids and next turn of --draft-max 0" $?
done

# 11d. The 90% warning (stderr line; the bar field is in the pty cases)
printf 'Name a color.\n' | "$S" -m "$model" --temp 0 --cache-mib 4096 -c 40 -i --think off --ignore-eos -n 19 >"$out/w90.out" 2>"$out/w90.err"
grep -Eq '^ctx 9[0-9]% - /reset' "$out/w90.err"
check "a context at 90% or more prints the warning" $?

# 11e. SLUICE_TEST_MEM_TRACE=1 (tools/soak.py): one "mem N: imports total T live L" stderr line per turn with --stats; stdout and context ids unchanged; nothing without it
run mt0 'Name a color.\nName another one.\n' --think off -n 6
printf 'Name a color.\nName another one.\n' | SLUICE_TEST_MEM_TRACE=1 SLUICE_TEST_DUMP_HISTORY="$out/mt1.ids" "$S" "${base[@]}" -i --stats --think off -n 6 >"$out/mt1.out" 2>"$out/mt1.err"
cmp "$out/mt0.out" "$out/mt1.out" && cmp "$out/mt0.ids" "$out/mt1.ids" && ! grep -q '^mem ' "$out/mt0.err" && [ "$(grep -Ec '^mem [12]: imports total [0-9]+ live [0-9]+$' "$out/mt1.err")" -eq 2 ]
check "SLUICE_TEST_MEM_TRACE prints the import counters after each turn and changes nothing else" $?

# 12. Status bar and signals under a pseudo-terminal (the two signal cases repeat: a race shows up as a miss)
for sc in bar sigint_reply sigint_coder sigint_prompt sigint_prompt sigint_prompt sigint_prompt sigint_prompt sigterm sighup status_off status_cfg status_cfg_flag dumb winch winch winch winch winch warn90 die prefill_int; do
    python3 -I "$here/pty_drive.py" "$sc" "$S" "$model" "$out" | tee "$out/pty_$sc.log"
    check "pty $sc" "${PIPESTATUS[0]}"
done

# 12b. The line editor under a pseudo-terminal (keys, collapsed pastes, /paste, /file, resize, stdin a pipe, restore on every exit path), and the
# token ids of each editor session equal those of the same messages typed in a piped session (pty_drive.py writes ed_NAME.piped and ed_NAME.pty.ids).
for sc in ed_keys ed_paste ed_thresh ed_slash ed_slash_short ed_ctl ed_cmd_mixed ed_reset ed_file ed_resize ed_pipe_stdin ed_restore:quit ed_restore:eof ed_restore:ctrlc ed_restore:sigterm ed_restore:sighup ed_restore:die; do
    python3 -I "$here/pty_drive.py" "$sc" "$S" "$model" "$out" | tee "$out/pty_${sc/:/_}.log"
    check "pty $sc" "${PIPESTATUS[0]}"
done
for c in keys paste thresh reset file resize; do
    case $c in paste|file) ctx=16384 ;; *) ctx=4096 ;; esac
    if [ -s "$out/ed_$c.piped" ] && [ -s "$out/ed_$c.pty.ids" ]; then
        SLUICE_TEST_DUMP_HISTORY="$out/ed_$c.piped.ids" "$S" -m "$model" -i -P chat --temp 0 -c "$ctx" --cache-mib 4096 -n 2 --stats --think off <"$out/ed_$c.piped" >"$out/ed_$c.piped.out" 2>"$out/ed_$c.piped.err"
        cmp "$out/ed_$c.piped.ids" "$out/ed_$c.pty.ids" && [ -s "$out/ed_$c.piped.ids" ]
    else false; fi
    check "editor session '$c': the model got the same token ids as the same messages in a piped session" $?
done
# piped: /paste and /file are answered in plain text, no escape sequence anywhere
printf '/paste 1\n/file x\n/quit\n' | "$S" "${base[@]}" -i >"$out/pp.out" 2>"$out/pp.err"
grep -q 'no paste #1 in this conversation' "$out/pp.err" && grep -q '/file works in the interactive editor only' "$out/pp.err" && ! grep -q "$ESC" "$out/pp.out" "$out/pp.err"
check "piped /paste and /file: plain messages, no escape sequences" $?

# 12c. U1a: the terminal module and the chat module. A ZWJ cluster is one 2-cell cluster in the editor; two restores registered with term.c both run on SIGTERM.
for sc in ed_width ed_width_cjk ed_width_vs_nl ed_restore_two ed_keyc0:esc ed_keyc0:ss3 ed_keyc0:csi ed_tools:auto ed_tools:ask ed_names; do
    python3 -I "$here/pty_drive.py" "$sc" "$S" "$model" "$out" | tee "$out/pty_$sc.log"
    check "pty $sc" "${PIPESTATUS[0]}"
done
# A restore string over the slot size is refused (not cut): the test switch asks for a 200-byte one.
printf '' | SLUICE_TEST_EXTRA_RESTORE=oversize "$S" "${base[@]}" -i >"$out/ov.out" 2>"$out/ov.err"
rc=$?
[ "$rc" -eq 1 ] && grep -q 'terminal restore string is too long' "$out/ov.err"
check "term_restore_set refuses a string over the slot size (exit $rc)" $?
# The chat module through its callbacks: repl.c records each callback in SLUICE_TEST_CHAT_TRACE; consecutive equal lines are collapsed (a reply is a run of tokens).
trace_run() { # NAME INPUT ENV [flags]
    local name=$1 input=$2 envv=$3
    shift 3
    printf '%b' "$input" | env "$envv" SLUICE_TEST_CHAT_TRACE="$out/$name.trace" "$S" "${base[@]}" -i --stats --think off --ignore-eos "$@" >"$out/$name.out" 2>"$out/$name.err"
    sed -e 's/^message err turn .*/message err stats/' -e 's/^message err |interrupted before.*/message err dropped/' "$out/$name.trace" | uniq >"$out/$name.seq"
}
trace_run tr2 'Name a color.\nName another one.\n' X=1 -n 3
printf 'token\nreply_end\nmessage err stats\nturn_end 0\ntoken\nreply_end\nmessage err stats\nturn_end 0\n' | cmp - "$out/tr2.seq" && [ "$(grep -c '^token$' "$out/tr2.trace")" -eq 6 ]
check "chat callbacks: two turns give tokens, reply_end, the stats message and turn_end 0, each in order (6 tokens)" $?
trace_run trd 'Name a color.\nName another one.\n' SLUICE_TEST_INTERRUPT_PREFILL=1:last -n 3
printf 'message err dropped\nturn_end 1\ntoken\nreply_end\nmessage err stats\nturn_end 0\n' | cmp - "$out/trd.seq" && [ "$(grep -c '^token$' "$out/trd.trace")" -eq 3 ]
check "chat callbacks: Ctrl-C before the first reply token drops the turn (no token, one message, turn_end 1), the next turn runs" $?
trace_run trk 'Name a color.\n' SLUICE_TEST_INTERRUPT_AFTER=1 -n 6
printf 'token\nreply_end\nmessage err (interrupted)|\nmessage err stats\nturn_end 0\n' | cmp - "$out/trk.seq" && [ "$(grep -c '^token$' "$out/trk.trace")" -eq 1 ]
check "chat callbacks: Ctrl-C after the first reply token keeps the turn (one token, '(interrupted)', turn_end 0)" $?
trace_run trc '/reset\n/system Be terse.\n' X=1
printf 'new_conversation\nmessage out new conversation|\nnew_conversation\nmessage out system prompt set; new conversation|\n' | cmp - "$out/trc.seq"
check "chat callbacks: /reset and /system report a new conversation" $?

# 13. One-shot runs print the same bytes as the base commit's binary
if [ -n "${HEAD_SLUICE:-}" ]; then
    for variant in "plain|-f $here/data/bench/long.txt -n 128 --temp 0" "chat|--chat -p Hello -n 40 --temp 0" "coder|--chat -p Hello -n 40 --temp 0 -P coder"; do
        name=${variant%%|*}
        args=${variant#*|}
        # shellcheck disable=SC2086
        env ${HEAD_PROFILE_DIR:+SLUICE_PROFILE_DIR=$HEAD_PROFILE_DIR} "$HEAD_SLUICE" -m "$model" $args --cache-mib 4096 >"$out/head_$name.out" 2>/dev/null
        # shellcheck disable=SC2086
        "$S" -m "$model" $args --cache-mib 4096 >"$out/new_$name.out" 2>/dev/null
        cmp "$out/head_$name.out" "$out/new_$name.out" && [ -s "$out/new_$name.out" ]
        check "one-shot $name output is byte-identical to the base commit" $?
    done
else
    echo "one-shot comparison with the base commit: not run (set HEAD_SLUICE)"
fi

exit $fail
