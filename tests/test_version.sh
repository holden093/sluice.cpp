#!/bin/bash
# --version prints one line, the program's name and the version that CMake passes, on the standard output, and ends with status 0; and
# CHANGELOG.md has a heading for that version (docs/dev/build.md, "The version"). No model, no server, no terminal.
# Usage: tests/test_version.sh BUILD_DIR VERSION PROGRAM...
build=$1; version=$2; shift 2
. "$(dirname "$0")/isolate_config.sh"
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "FAIL: the version '$version' is not of the form N.N.N"; exit 1; }
[ $# -gt 0 ] || { echo "FAIL: no program given"; exit 1; }
work=$build/version_work_$(basename "$1") # the tests `version` and `agent_version` may run at the same time
rm -rf "$work"
mkdir -p "$work/xdg/sluice" || exit 1
echo "{ this is malformed json" > "$work/xdg/sluice/config.json"
fail=0; n=0

check() { # PROGRAM ARGS...
    local name rc
    name=$(basename "$1")
    # SLUICE_TEST_LAUNCHER is a prefix of several words (docs/dev/testing.md)
    # shellcheck disable=SC2086
    timeout 60 $SLUICE_TEST_LAUNCHER "$@" < /dev/null > "$work/out" 2> "$work/err"; rc=$?
    n=$((n + 1))
    printf '%s %s\n' "$name" "$version" > "$work/want"
    if [ $rc -ne 0 ] || [ -s "$work/err" ] || ! cmp -s "$work/out" "$work/want"; then
        fail=1
        echo "FAIL: $name ${*:2}: status $rc (0 expected); standard output: '$(head -c 150 "$work/out")' ('$name $version' expected); error output: '$(head -c 300 "$work/err")'"
    fi
}

for program in "$@"; do
    [ -x "$program" ] || { echo "FAIL: no program $program"; fail=1; continue; }
    other=
    check_xdg=0
    case $(basename "$program") in
        sluice|sluice-server|sluice-cli) other=--no-config; check_xdg=1 ;;
        sluice-agent) other=--no-mouse; check_xdg=1 ;;
        sluice-download) check_xdg=1 ;;
        *) echo "FAIL: unknown program $program"; fail=1; continue ;;
    esac
    check "$program" --version
    [ -n "$other" ] && check "$program" "$other" --version
    # the user's config.json file is not read: a malformed one changes nothing
    [ $check_xdg -eq 1 ] && XDG_CONFIG_HOME=$(cd "$work/xdg" && pwd) check "$program" --version
done

changelog=$(dirname "$0")/../CHANGELOG.md
if [ ! -f "$changelog" ]; then
    fail=1; echo "FAIL: there is no CHANGELOG.md"
elif ! grep -qxF "## $version" "$changelog"; then
    fail=1; echo "FAIL: CHANGELOG.md has no line '## $version'"
fi
[ $fail -eq 0 ] && echo "ok: $n starts of $# programs print version $version, and CHANGELOG.md has its heading"
exit $fail
