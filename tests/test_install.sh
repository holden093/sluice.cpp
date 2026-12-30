#!/bin/bash
# cmake --install into two scratch prefixes: each installed binary, run from another directory with SLUICE_PROFILE_DIR unset, reads its own
# profiles (the printed source names its prefix). Usage: tests/test_install.sh model.gguf [build dir]
set -u
model=$(realpath "$1")
build=$(cd "${2:-build}" && pwd)
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
work=$build/install_check
rm -rf "$work"
mkdir -p "$work"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
unset SLUICE_PROFILE_DIR
for n in 1 2; do
    prefix=$work/prefix$n
    cmake --install "$build" --prefix "$prefix" >"$work/install$n.log" 2>&1
    check "install into prefix$n" $?
    # a marker in the installed profile shows which copy was read
    sed -i "s/^temp = 1.0\$/temp = 1.0$n/" "$prefix/share/sluice/profiles/qwen4exp.profile"
done
for n in 1 2; do
    prefix=$work/prefix$n
    (cd "$work" && "$prefix/bin/sluice" -m "$model" -P planner -p hi --dump-tokens "$work/t$n.ids") 2>"$work/run$n.err"
    check "prefix$n binary runs from another directory" $?
    grep -Fq "<- $prefix/share/sluice/profiles/qwen4exp.profile [preset planner]" "$work/run$n.err"
    check "prefix$n binary reads its own profiles" $?
done
grep -Eq '^  temp +1\.01 ' "$work/run1.err" && grep -Eq '^  temp +1\.02 ' "$work/run2.err"
check "each binary used its own edited copy (temp 1.01 / 1.02)" $?
rm -rf "$work"
exit $fail
