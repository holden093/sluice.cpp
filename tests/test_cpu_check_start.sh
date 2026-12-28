#!/bin/bash
# The programs stop before anything else on a CPU that lacks what they were compiled for (src/cpu_check.c, docs/dev/build.md "The CPU
# check at the start"). It starts test twins (cmake/cpu_check.cmake): the real main files, with the reading of the CPU replaced at
# compile time by a CPU without AVX-VNNI-INT8 (SLUICE_TEST_CPU_HAVE). In a full build every start must end with status 7, an empty
# standard output and the one line; in a core-only build, which needs nothing of the CPU, the agent's twin must run. It also reads
# compile_commands.json: only the twins have the definition, and -march=x86-64 is the last -march of every compile of src/cpu_check.c.
# No model. Usage: tests/test_cpu_check_start.sh BUILD_DIR full|full-vnni|core [TWIN...]
build=$1; mode=$2; shift 2
. "$(dirname "$0")/isolate_config.sh"
case $mode in
    full) vnni_name=AVX-VNNI-INT8 ;;
    full-vnni) vnni_name=AVX-VNNI ;;
    core) vnni_name= ;;
    *) echo "FAIL: mode '$mode' is not full, full-vnni or core"; exit 1 ;;
esac
work=$build/cpu_check_start_work
rm -rf "$work"
mkdir -p "$work" || exit 1
fail=0; n=0

# start NAME ARGS...: runs the twin with an empty standard input; sets rc, $work/out and $work/err
start() { timeout 60 "$@" < /dev/null > "$work/out" 2> "$work/err"; rc=$?; n=$((n + 1)); }

refused() { # PROGRAM-NAME TWIN ARGS...
    local name=$1; shift
    start "$@"
    printf 'error: %s needs a CPU with AVX2, FMA, F16C and %s; missing here: %s\n' "$name" "$vnni_name" "$vnni_name" > "$work/want"
    if [ "$rc" -ne 7 ] || [ -s "$work/out" ] || ! cmp -s "$work/err" "$work/want"; then
        fail=1
        echo "FAIL: $(basename "$1") ${*:2}: status $rc (7 expected); standard output: '$(head -c 150 "$work/out")'; error output: '$(head -c 300 "$work/err")'"
    fi
}

for twin in "$@"; do
    [ -x "$twin" ] || { echo "FAIL: no program $twin"; fail=1; continue; }
    case $(basename "$twin") in
        sluice_oldcpu) name=sluice ;;
        sluice_server_oldcpu) name=sluice-server ;;
        sluice_agent_oldcpu) name=sluice-agent ;;
        *) echo "FAIL: unknown twin $twin"; fail=1; continue ;;
    esac
    if [ "$mode" = core ]; then
        start "$twin" --help
        if [ "$rc" -ne 0 ] || [ -s "$work/err" ] || ! grep -q '^usage: sluice-agent ' "$work/out"; then
            fail=1
            echo "FAIL: $(basename "$twin") --help in a core-only build: status $rc (0 expected); error output: '$(head -c 300 "$work/err")'"
        fi
        continue
    fi
    refused $name "$twin" --help
    refused $name "$twin" --version
    refused $name "$twin" --no-such-option
    refused $name "$twin"
    if [ $name = sluice-agent ]; then
        refused $name "$twin" --once hi --url unix:/nonexistent
        refused $name "$twin" --sluice-sandbox-exec /bin/echo x
    elif [ $name = sluice ]; then
        refused $name "$twin" --no-config --cpu -m /nonexistent/model.gguf -p hi
    else
        refused $name "$twin" --no-config --cpu -m /nonexistent/model.gguf
    fi
done

# the compile commands: one "command" line per compile
commands=$build/compile_commands.json
[ -f "$commands" ] || { echo "FAIL: no $commands (CMAKE_EXPORT_COMPILE_COMMANDS)"; exit 1; }
with=0; shipped=0
while IFS= read -r line; do
    case $line in
        *SLUICE_TEST_CPU_HAVE*)
            with=$((with + 1))
            [[ $line =~ /(sluice|sluice_server|sluice_agent)_oldcpu\.dir/ ]] || { fail=1; echo "FAIL: SLUICE_TEST_CPU_HAVE outside the test twins: $line"; } ;;
        *) [[ $line == */src/cpu_check.c* ]] && shipped=$((shipped + 1)) ;;
    esac
    if [[ $line == */src/cpu_check.c* ]]; then
        last=$(grep -oE -e '-march=[^ "]+' <<< "$line" | tail -n 1)
        [ "$last" = -march=x86-64 ] || { fail=1; echo "FAIL: the last -march of this compile of src/cpu_check.c is '$last', not -march=x86-64: $line"; }
    fi
done < <(grep '"command":' "$commands")
[ "$shipped" -gt 0 ] || { fail=1; echo "FAIL: $commands lists no compile of src/cpu_check.c without the test definition"; }
[ $# -eq 0 ] || [ "$with" -gt 0 ] || { fail=1; echo "FAIL: $commands lists no compile with SLUICE_TEST_CPU_HAVE, but there are twins"; }
[ $fail -eq 0 ] && echo "ok: $n starts of $# twins; $shipped compiles of src/cpu_check.c without the test definition, all with -march=x86-64 last"
exit $fail
