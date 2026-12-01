#!/bin/bash
# The full-screen interface (--tui). Usage: tests/test_tui.sh model.gguf [build dir] | tests/test_tui.sh --fast [build dir]
# --fast (no model needed): --help lists --tui; a stdin that is not a terminal and a TERM that is unset or empty refuse with the message naming -p/-f, before the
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
MSG="the full-screen interface needs a terminal. For one answer use -p TEXT or -f FILE (add --chat for the chat template)."
NO_MODEL=/nonexistent.gguf

if [ "$fast" -eq 1 ]; then
    "$S" --help >"$out/help.out" 2>&1
    grep -q -- '--tui' "$out/help.out"
    check "--help lists --tui" $?

    "$S" -m "$NO_MODEL" --tui </dev/null >"$out/pipe.out" 2>"$out/pipe.err"
    rc=$?
    [ $rc -eq 1 ] && grep -qF "$MSG" "$out/pipe.err" && ! grep -qi 'nonexistent' "$out/pipe.err" "$out/pipe.out"
    check "--tui with stdin not a terminal: the message names -p/-f, no model error, exit 1 (got $rc)" $?

    for t in unset empty; do
        if [ "$t" = unset ]; then env -u TERM "$S" -m "$NO_MODEL" --tui </dev/null >"$out/t_$t.out" 2>"$out/t_$t.err"
        else TERM= "$S" -m "$NO_MODEL" --tui </dev/null >"$out/t_$t.out" 2>"$out/t_$t.err"; fi
        rc=$?
        [ $rc -eq 1 ] && grep -qF "$MSG" "$out/t_$t.err" && ! grep -qi 'nonexistent' "$out/t_$t.err"
        check "--tui with TERM $t: the same refusal before the model opens, exit 1 (got $rc)" $?
    done

    # E5.2: --idle-release and --idle-floor-mib refuse a negative or non-numeric value (the config keys do the same), before the model opens
    for spec in "--idle-release -5" "--idle-release abc" "--idle-release nan" "--idle-release 1e999" "--idle-floor-mib -1" "--idle-floor-mib 1.5" "--idle-floor-mib x"; do
        # shellcheck disable=SC2086
        "$S" -m "$NO_MODEL" $spec -p x >"$out/idle_bad.out" 2>"$out/idle_bad.err"
        rc=$?
        [ $rc -eq 1 ] && grep -q "^error: --idle-\(release wants a number of seconds\|floor-mib wants a whole number\)" "$out/idle_bad.err" && ! grep -qi 'nonexistent' "$out/idle_bad.err"
        check "'$spec' is refused with its message before the model opens (got $rc)" $?
    done
    for kv in "idle_release = -3" "idle_release = abc" "idle_floor_mib = -3" "idle_floor_mib = 1.5"; do
        printf '%s\n' "$kv" >"$out/idle_bad.conf"
        "$S" -m "$NO_MODEL" --config "$out/idle_bad.conf" -p x >"$out/idle_bad.out" 2>"$out/idle_bad.err"
        rc=$?
        [ $rc -eq 1 ] && grep -q "idle_\(release\|floor_mib\)" "$out/idle_bad.err" && ! grep -qi 'nonexistent' "$out/idle_bad.err"
        check "config '$kv' is refused naming the key (got $rc)" $?
    done

    for ord in "-i --tui" "--tui -i" "--interactive --tui"; do
        # -i with --tui is refused at once, in either order, before the model file is opened (the model file does not exist)
        "$S" -m "$NO_MODEL" $ord </dev/null >"$out/both.out" 2>"$out/both.err"
        rc=$?
        [ $rc -ne 0 ] && grep -qF -- "-i and --tui are two different interfaces" "$out/both.err" && ! grep -qi 'nonexistent' "$out/both.err" "$out/both.out"
        check "'$ord' is refused before the model opens, non-zero exit (got $rc)" $?
    done

    # -i is retired as a user option: without SLUICE_TEST_REPL it is refused with a message pointing to --tui and -p/-f/--chat, before the model opens
    for ord in "-i" "--interactive"; do
        env -u SLUICE_TEST_REPL "$S" -m "$NO_MODEL" $ord </dev/null >"$out/refi.out" 2>"$out/refi.err"
        rc=$?
        [ $rc -ne 0 ] && grep -qF -- "-i is not a user option any more" "$out/refi.err" && grep -qF -- "--tui" "$out/refi.err" && grep -qF -- "-p TEXT" "$out/refi.err" && ! grep -qi 'nonexistent' "$out/refi.err" "$out/refi.out"
        check "'$ord' without the test switch: refused with the message, non-zero exit, before the model opens (got $rc)" $?
    done
    # item 2: without the test switch the -i refusal comes first, so no message offers -i as a choice
    for ord in "-i --tui" "--tui -i"; do
        env -u SLUICE_TEST_REPL "$S" -m "$NO_MODEL" $ord </dev/null >"$out/both2.out" 2>"$out/both2.err"
        rc=$?
        [ $rc -ne 0 ] && grep -qF -- "-i is not a user option any more" "$out/both2.err" && ! grep -qF -- "use one of them" "$out/both2.err" && ! grep -qi 'nonexistent' "$out/both2.err"
        check "'$ord' without the test switch gets the -i refusal, not an offer of -i (got $rc)" $?
    done
    # user-facing refusals name --tui, never -i (checked before the model is opened: the model file does not exist), with the test switch unset and set
    refuse() { # NAME WANT_TEXT ARGS...
        local name=$1 want=$2 sw
        shift 2
        for sw in unset set; do
            if [ $sw = unset ]; then env -u SLUICE_TEST_REPL "$S" -m "$NO_MODEL" "$@" </dev/null >"$out/r_$name.out" 2>"$out/r_$name.err"
            else SLUICE_TEST_REPL=1 "$S" -m "$NO_MODEL" "$@" </dev/null >"$out/r_$name.out" 2>"$out/r_$name.err"; fi
            rc=$?
            [ $rc -ne 0 ] && grep -qF -- "$want" "$out/r_$name.err" && ! grep -qE -- '(^|[^-a-zA-Z])-i([^-a-zA-Z]|$)' "$out/r_$name.err" && ! grep -qi 'nonexistent' "$out/r_$name.err"
            check "refusal '$name' ($sw switch) says '$want' and never names -i (got $rc)" $?
        done
    }
    refuse tui_p "-p/-f/--tokens/--chat run once; --tui is interactive: use one or the other" --tui -p hi
    refuse tui_f "use one or the other" --tui -f /dev/null
    refuse system "--system needs --tui" --system x -p hi
    refuse status "--status has no effect here" --status off -p hi
    refuse tools "--tools, --tools-root and --tools-max-calls need --tui" --tools auto -p hi
    refuse tools_root "need --tui" --tools-root /tmp -p hi
    refuse tools_max "need --tui" --tools-max-calls 3 -p hi
    "$S" --help >"$out/help2.out" 2>&1
    ! grep -qE -- '(^| )-i[ ,]|--interactive' "$out/help2.out" && grep -qF -- 'docs/runbook/running.md): the interactive interface' "$out/help2.out"
    check "--help no longer lists -i" $?
    SLUICE_TEST_REPL=1 "$S" -m "$NO_MODEL" -i </dev/null >"$out/swi.out" 2>"$out/swi.err"
    grep -qi 'nonexistent' "$out/swi.err" && ! grep -qF "not a user option" "$out/swi.err"
    check "-i with SLUICE_TEST_REPL=1 passes the refusal (reaches the model open)" $?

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
