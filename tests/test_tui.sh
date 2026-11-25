#!/bin/bash
# The full-screen interface (--tui). Usage: tests/test_tui.sh model.gguf [build dir] | tests/test_tui.sh --fast [build dir]
# --fast (no model needed): --help lists --tui; a stdin that is not a terminal and a TERM that is unset or empty refuse with the message naming -i, before the
# model file is opened (proved with -m /nonexistent.gguf); TERM=dumb on a pseudo-terminal does the same.
# Full mode: the screen under a pseudo-terminal (needs python3): the layout, the alternate screen left on every exit path, resize, the input box, scrolling
# while a reply streams, Ctrl-C before and after the first token, and the same token ids as -i for a two-turn greedy conversation (thinking off and on).
# U2: a reply fed from a file by the test hook (SLUICE_TEST_TUI_FEED, the command /feed) renders as markdown, thinking blocks fold, chips and the /paste pop-up,
# panels (F1, Ctrl-P, /stats, /settings, Ctrl-R), the mouse, keys typed during a reply, the bounded stderr capture, and a measurement of the key poll gap.
set -u
fast=0
model=""
build="build"
if [ "${1:-}" = "--fast" ]; then fast=1; build=${2:-build}; else model=${1:-}; build=${2:-build}; fi
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
if [ "$fast" -eq 0 ] && [ -z "$model" ]; then
    echo "usage: tests/test_tui.sh <model.gguf> [build dir] | tests/test_tui.sh --fast [build dir]" >&2
    exit 1
fi
here=$(cd "$(dirname "$0")" && pwd)
out=$build/tui
rm -rf "$out"
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
S="$build/sluice"
MSG="the full-screen interface needs a terminal. Use -i for interactive mode."
NO_MODEL=/nonexistent.gguf

if [ "$fast" -eq 1 ]; then
    "$S" --help >"$out/help.out" 2>&1
    grep -q -- '--tui' "$out/help.out"
    check "--help lists --tui" $?

    "$S" -m "$NO_MODEL" --tui </dev/null >"$out/pipe.out" 2>"$out/pipe.err"
    rc=$?
    [ $rc -eq 1 ] && grep -qF "$MSG" "$out/pipe.err" && ! grep -qi 'nonexistent' "$out/pipe.err" "$out/pipe.out"
    check "--tui with stdin not a terminal: the message names -i, no model error, exit 1 (got $rc)" $?

    for t in unset empty; do
        if [ "$t" = unset ]; then env -u TERM "$S" -m "$NO_MODEL" --tui </dev/null >"$out/t_$t.out" 2>"$out/t_$t.err"
        else TERM= "$S" -m "$NO_MODEL" --tui </dev/null >"$out/t_$t.out" 2>"$out/t_$t.err"; fi
        rc=$?
        [ $rc -eq 1 ] && grep -qF "$MSG" "$out/t_$t.err" && ! grep -qi 'nonexistent' "$out/t_$t.err"
        check "--tui with TERM $t: the same refusal before the model opens, exit 1 (got $rc)" $?
    done

    for ord in "-i --tui" "--tui -i" "--interactive --tui"; do
        # -i with --tui is refused at once, in either order, before the model file is opened (the model file does not exist)
        "$S" -m "$NO_MODEL" $ord </dev/null >"$out/both.out" 2>"$out/both.err"
        rc=$?
        [ $rc -ne 0 ] && grep -qF -- "-i and --tui are two different interfaces" "$out/both.err" && ! grep -qi 'nonexistent' "$out/both.err" "$out/both.out"
        check "'$ord' is refused before the model opens, non-zero exit (got $rc)" $?
    done

    python3 -I "$here/pty_drive.py" tui_dumb "$S" "$NO_MODEL" "$out" | tee "$out/pty_tui_dumb.log"
    check "pty tui_dumb" "${PIPESTATUS[0]}"
else
    for sc in tui_config tui_layout tui_restore:quit tui_restore:eof tui_restore:ctrlc tui_restore:sigterm tui_restore:sighup tui_restore:segv tui_restore:die tui_winch tui_input tui_scroll tui_esc tui_gap tui_never tui_keyc0:esc tui_keyc0:ss3 tui_keyc0:csi tui_paste_cross \
              tui_ctrlc_drop tui_ctrlc_keep tui_equal tui_equal:think \
              tui_md tui_md_stream tui_think tui_typed tui_chips tui_names tui_panels tui_keyhelp tui_mouse tui_stderr tui_leak:ctrlc tui_leak:sigint tui_reset:cmd tui_reset:ctrlr tui_utf8 tui_stderr:burst tui_stderr:marks tui_smallpanel tui_tools:off tui_tools:auto tui_tools:ask tui_tools:e2e tui_tools:ctrlc tui_pollgap; do
        python3 -I "$here/pty_drive.py" "$sc" "$S" "$model" "$out" | tee "$out/pty_${sc/:/_}.log"
        check "pty $sc" "${PIPESTATUS[0]}"
    done
fi

exit $fail
