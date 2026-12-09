#!/bin/bash
# tests/clean_dumps.sh, the helper of the dump-writing tests (no model). fresh_dir empties a test's own work directory and makes a failing test say where its files are;
# clean_dumps removes the large files after a pass, keeps logs and small files, and keeps everything with SLUICE_TEST_KEEP_DUMPS=1. Both refuse an empty path, "/" and any
# directory that is not strictly inside the build directory, and remove nothing then.
# Usage: tests/test_clean_dumps.sh <build dir>   (its scratch directory is <build dir>/clean_dumps_work)
set -u
here=$(cd "$(dirname "$0")" && pwd)
# no rm below without a real build directory: an empty argument would turn "$top/build" into "/build"
arg=${1:-}
[ -n "$arg" ] && [ -d "$arg" ] && [ "$(realpath -e -- "$arg")" != / ] || { echo "usage: test_clean_dumps.sh <build dir> (an existing directory, not \"/\")" >&2; exit 2; }
top=$(realpath -e -- "$arg")/clean_dumps_work
rm -rf "$top"
mkdir -p "$top"
. "$here/clean_dumps.sh"
failed=0
check() { # description, command...
    local what=$1
    shift
    if "$@"; then echo "ok   $what"; else echo "FAIL $what"; failed=1; fi
}
refused() { # description, the message expected, command... : fails, and says why
    local what=$1 msg=$2 out status
    shift 2
    out=$("$@" 2>&1)
    status=$?
    check "$what" test $status -ne 0
    check "  and says \"$msg\"" grep -qF "$msg" <<< "$out"
}
big() { mkdir -p "$(dirname "$1")" && truncate -s 2M "$1"; }
setup() {
    rm -rf "$top/build" "$top/outside"
    mkdir -p "$top/build/t_work/sub" "$top/outside"
    big "$top/build/t_work/eng.layers"
    big "$top/build/t_work/sub/a name with spaces.logits"
    big "$top/build/t_work/run.log"
    echo ids > "$top/build/t_work/tokens.ids"
    big "$top/outside/keep.bin"
    ln -s "$top/outside/keep.bin" "$top/build/t_work/link.bin"
    big "$top/build/other.bin"
}
nothing_gone() { [ -f "$top/outside/keep.bin" ] && [ -f "$top/build/other.bin" ] && [ -f "$top/build/t_work/eng.layers" ]; }
unset SLUICE_TEST_KEEP_DUMPS

setup
clean_dumps "$top/build" "$top/build/t_work" > "$top/out"
check "returns success" test $? -eq 0
check "removes a large dump" test ! -e "$top/build/t_work/eng.layers"
check "removes one in a subdirectory, with spaces in its name" test ! -e "$top/build/t_work/sub/a name with spaces.logits"
check "keeps a log of any size" test -f "$top/build/t_work/run.log"
check "keeps a small file" test -f "$top/build/t_work/tokens.ids"
check "does not follow a link out of the directory" test -f "$top/outside/keep.bin"
check "leaves the rest of the build directory" test -f "$top/build/other.bin"
check "says what it removed" grep -q "removed 2 large file" "$top/out"

setup
SLUICE_TEST_KEEP_DUMPS=1 clean_dumps "$top/build" "$top/build/t_work" > "$top/out"
check "keep switch: the dump stays" test -f "$top/build/t_work/eng.layers"
check "keep switch: names the directory" grep -qF "dumps kept in $top/build/t_work" "$top/out"

# the rows shared with the other two guards
T=$top/rows
files="build/w/f build/w/deep/f build/other build-other/f build-other/w/f buildother/f buildother/w/f outside/w/f x/f"
tree() {
    local f
    rm -rf "$T"
    for f in $files; do big "$T/$f"; done
    mkdir -p "$T/build/a"
    ln -s "$T/outside" "$T/build/link"
}
all_there() { local f; for f in $files; do [ -f "$T/$f" ] || return 1; done; }
beyond_there() { local f d; d=$(realpath -m -- "$1"); for f in $files; do [[ $T/$f == "$d"/* ]] || [ -f "$T/$f" ] || return 1; done; } # all that does not lie below $1
rows=0
while IFS='|' read -r verdict what b w; do
    [[ $verdict == \#* ]] && continue
    rows=$((rows + 1))
    b=${b/#@/$T}
    w=${w/#@/$T}
    tree
    if [ -z "$b" ] || [ -z "$w" ] || [ "$b" = / ] || [ "$w" = / ]; then
        refused "row: refuses $what" "nothing removed" _dumps_dir "$b" "$w"
        continue
    fi
    for fn in clean_dumps fresh_dir; do
        if [ "$verdict" = allow ]; then
            ($fn "$b" "$w") > "$top/out" 2>&1
            check "row: $fn allows $what" test $? -eq 0
            check "  empties it of large files" test ! -e "$w/f"
            check "  and touches nothing beyond it" beyond_there "$w"
        else
            refused "row: $fn refuses $what" "nothing removed" $fn "$b" "$w"
            check "  and removes nothing" all_there
        fi
        tree
    done
done < "$here/guard_rows.txt"
check "the shared rows were read" test $rows -ge 20

setup
clean_dumps "$top/build" "$top/build/none" > "$top/out" 2>&1
check "a work directory that does not exist is not an error" test $? -eq 0

setup
(fresh_dir "$top/build" "$top/build/t_work" && [ -d "$top/build/t_work" ] && [ -z "$(ls -A "$top/build/t_work")" ]) > "$top/out" 2>&1
check "fresh_dir leaves an empty work directory" test $? -eq 0
check "  without touching what is outside" test -f "$top/outside/keep.bin"
check "  and a passing test says nothing" test ! -s "$top/out"
(fresh_dir "$top/build" "$top/build/t_work"; big "$top/build/t_work/eng.layers"; exit 3) > "$top/out" 2>&1
check "a failing test keeps its exit status" test $? -eq 3
check "  keeps its files" test -f "$top/build/t_work/eng.layers"
check "  and names the directory" grep -qF "dumps kept in $top/build/t_work" "$top/out"
(set -e; fresh_dir "$top/build" "$top/build/t_work"; false) > "$top/out" 2>&1
check "the same when set -e stops the test" grep -qF "dumps kept in $top/build/t_work" "$top/out"

refused "this script refuses an empty argument" "usage:" bash "$here/test_clean_dumps.sh" ""
refused "this script refuses \"/\"" "usage:" bash "$here/test_clean_dumps.sh" /

if [ $failed = 0 ]; then
    rm -rf "$top"
    echo "clean_dumps: PASS"
else
    echo "dumps kept in $top"
    echo "clean_dumps: FAIL"
    exit 1
fi
