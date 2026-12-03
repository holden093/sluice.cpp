#!/bin/bash
# E5.10: the default thread count follows the backend that decodes. When the GPU backend runs, the pool is the 4 P-cores (cpu0-3: the pool pins worker i to cpu i); with --cpu, in a
# CPU-only build (SLUICE_SYCL=OFF: the default GPU run falls back to the CPU) it is 8. -t and the config key `threads` override both. Read from the "settings" line of --stats of
# a one-token run; no answer is compared.
# Usage: tests/test_threads_default.sh model.gguf [build dir] [ON|OFF: the SLUICE_SYCL option of that build, default ON]
set -u
model=$(readlink -f "${1:?usage: tests/test_threads_default.sh model.gguf [build dir]}")
build=$(readlink -f "${2:-build}")
sycl=${3:-ON}
. "$(dirname "${BASH_SOURCE[0]}")/isolate_config.sh"
out=$build/threads_default
rm -rf "$out"
mkdir -p "$out"
fail=0
check() { if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi; }
threads_of() { # args...: the number after "threads" in the settings line of --stats
    "$build/sluice" -m "$model" -p "Hi" -n 1 --temp 0 --cache-mib 1024 --stats "$@" 2>&1 >/dev/null | sed -n 's/^settings .*threads \([0-9]*\), .*/\1/p'
}
if [ "$sycl" = OFF ]; then want=8; what="CPU-only build, default run (falls back to the CPU)"; else want=4; what="GPU default"; fi
[ "$(threads_of)" = "$want" ]; check "$what: $want threads" $?
[ "$(threads_of --cpu)" = 8 ]; check "--cpu default: 8 threads" $?
[ "$(threads_of -t 6)" = 6 ]; check "-t 6: 6 threads" $?
[ "$(threads_of --cpu -t 3)" = 3 ]; check "-t 3 with --cpu: 3 threads" $?
mkdir -p "$out/cfg/sluice"
printf 'threads = 2\n' > "$out/cfg/sluice/config"
[ "$(XDG_CONFIG_HOME=$out/cfg threads_of)" = 2 ]; check "config threads = 2" $?
[ "$(XDG_CONFIG_HOME=$out/cfg threads_of -t 5)" = 5 ]; check "-t beats the config key" $?
exit $fail
