#!/bin/bash
# Verify SLUICE_LOAD_TIMING=1 emits per-stage load_timing lines on stderr (and never stdout),
# and emits none when unset or set to 0. Model-free: uses make_synth synthetic qwen4exp models.
# Usage: tests/test_load_timing.sh SLUICE MAKE_SYNTH WORKDIR
set -eu
sluice_bin=$1
make_synth=$2
work=$3
build=$(dirname "$sluice_bin")
here=$(cd "$(dirname "$0")" && pwd)
. "$here/isolate_config.sh"
rm -rf "$work"
mkdir -p "$work"
trap 'rm -rf "$work"' EXIT

launcher=${SLUICE_TEST_LAUNCHER:-}
mapfile -t models < <($launcher "$make_synth" "$work")
m_single=${models[1]} # single-file qwen4exp without MTP
m_mtp=${models[2]}    # single-file qwen4exp with MTP

fail() { echo "FAIL: $*" >&2; exit 1; }

check_timing_format() {
    local errfile=$1 label=$2
    local lines
    lines=$(grep '^load_timing:' "$errfile" || true)
    [ -n "$lines" ] || fail "$label: no load_timing lines on stderr"
    local bad
    bad=$(printf '%s\n' "$lines" | grep -Ev '^load_timing: [a-z_]+ [0-9]+\.[0-9] ms( \(total [0-9]+\.[0-9] ms since regrow_start\))?$' || true)
    [ -z "$bad" ] || fail "$label: malformed load_timing line(s): $bad"
    local n_total
    n_total=$(printf '%s\n' "$lines" | grep -c '^load_timing: total ' || true)
    [ "$n_total" -eq 1 ] || fail "$label: expected exactly 1 total line, got $n_total"
    local last
    last=$(printf '%s\n' "$lines" | tail -1)
    printf '%s\n' "$last" | grep -q '^load_timing: total ' || fail "$label: total is not the last load_timing line: $last"
}

run_case() {
    local name=$1 model=$2 draft=$3
    shift 3
    env "$@" $launcher "$sluice_bin" -m "$model" --cpu --no-config --cache-mib 64 -c 512 -b 16 -t 2 \
        --draft-max "$draft" -p "hi" -n 1 --temp 0 --stats \
        > "$work/$name.out" 2> "$work/$name.err" \
        || { cat "$work/$name.err" >&2; fail "$name: sluice exited non-zero"; }
    if grep -q '^load_timing:' "$work/$name.out"; then
        fail "$name: unexpected load_timing line on stdout"
    fi
}

# 1. Unset SLUICE_LOAD_TIMING: no load_timing lines.
run_case unset "$m_single" 0 -u SLUICE_LOAD_TIMING
if grep -q '^load_timing:' "$work/unset.err"; then
    fail "unset: unexpected load_timing line on stderr"
fi

# 2. SLUICE_LOAD_TIMING=0: no load_timing lines.
run_case zero "$m_single" 0 SLUICE_LOAD_TIMING=0
if grep -q '^load_timing:' "$work/zero.err"; then
    fail "zero: unexpected load_timing line on stderr"
fi

# 3. SLUICE_LOAD_TIMING=1 on non-MTP model: required CPU stages present, no MTP stages.
run_case single_on "$m_single" 0 SLUICE_LOAD_TIMING=1
check_timing_format "$work/single_on.err" single_on
for stage in res_map state_kv_map dense_read ec_create total; do
    grep -q "^load_timing: $stage " "$work/single_on.err" || fail "single_on: missing stage '$stage'"
done
for stage in mtp_experts_map mtp_experts_read; do
    if grep -q "^load_timing: $stage " "$work/single_on.err"; then
        fail "single_on: unexpected MTP stage '$stage' on non-MTP model"
    fi
done

# 4. SLUICE_LOAD_TIMING=1 on MTP model: MTP expert stages also emitted.
run_case mtp_on "$m_mtp" 1 SLUICE_LOAD_TIMING=1
check_timing_format "$work/mtp_on.err" mtp_on
for stage in res_map state_kv_map dense_read mtp_experts_map mtp_experts_read ec_create total; do
    grep -q "^load_timing: $stage " "$work/mtp_on.err" || fail "mtp_on: missing stage '$stage'"
done

echo "ok"
