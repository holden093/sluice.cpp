#!/bin/bash
# End-to-end CLI test for sluice-download using a synthetic catalog and file:/// source.
# Usage: tests/test_download.sh SLUICE_DOWNLOAD BUILD_DIR CATALOG_FILE
set -euo pipefail
bin=$1
build=$(cd "$2" && pwd)
real_catalog=$3
. "$(dirname "$0")/isolate_config.sh"

work=$build/download_sh_work
rm -rf "$work"
mkdir -p "$work/mirror/tiny-model" "$work/out"

model_data="hello-sluice-model-bytes"
table_data="hello-sluice-table-bytes"
printf '%s' "$model_data" > "$work/mirror/tiny-model/tiny.gguf"
printf '%s' "$table_data" > "$work/mirror/tiny-model/tiny-table.gguf"
model_size=$(stat -c %s "$work/mirror/tiny-model/tiny.gguf")
table_size=$(stat -c %s "$work/mirror/tiny-model/tiny-table.gguf")
model_sha=$(sha256sum "$work/mirror/tiny-model/tiny.gguf" | cut -d' ' -f1)
table_sha=$(sha256sum "$work/mirror/tiny-model/tiny-table.gguf" | cut -d' ' -f1)

cat > "$work/test.catalog" <<EOF
[entry tiny]
model = tiny-model
filename = tiny.gguf
repo = test/tiny
revision = deadbeef
remote_path = tiny.gguf
size = $model_size
sha256 = $model_sha
profile = qwen4exp
runs_on = gpu-cpu
kind = model
table = tiny-table

[entry tiny-table]
model = tiny-model
filename = tiny-table.gguf
repo = test/tiny
revision = deadbeef
remote_path = tiny-table.gguf
size = $table_size
sha256 = $table_sha
profile = qwen4exp
runs_on = gpu-cpu
kind = table
EOF

# Run helper respecting SLUICE_TEST_LAUNCHER when running cross-target builds under an emulator.
run_dl() {
    # shellcheck disable=SC2086
    ${SLUICE_TEST_LAUNCHER:-} "$bin" "$@"
}

# --help and --version
run_dl --help | grep -qF -- "--verify-only"
run_dl --version | grep -qE '^sluice-download [0-9]+\.[0-9]+\.[0-9]+$'

# --list on real catalog
run_dl --catalog "$real_catalog" --list > "$work/list.txt"
grep -qF "qwen4-xe2-q4-d8" "$work/list.txt"
grep -qF "qwen4-xe2-q3l-d8" "$work/list.txt"
grep -qF "qwen4-xe2-q3m-d4" "$work/list.txt"
grep -qF "qwen4-ple-bf16" "$work/list.txt"
! grep -qF "qwen4-ud-iq4xs" "$work/list.txt"
! grep -qF "qwen3.6-ud-iq4xs" "$work/list.txt"

# --info on real catalog shows DL-layout target
run_dl --catalog "$real_catalog" --dir "$work/out" --info qwen4-xe2-q4-d8 > "$work/info.txt"
grep -qF "$work/out/qwen4-35b-a3b/Qwen4-35B-A3B-XE2-Q4-D8.sluice" "$work/info.txt"
grep -qF "0000000000000000000000000000000000000000000000000000000000000001" "$work/info.txt"

# --no-table downloads only model file
run_dl --catalog "$work/test.catalog" --dir "$work/out_notbl" --source "file://$work/mirror" --no-table tiny
[ -f "$work/out_notbl/tiny-model/tiny.gguf" ]
[ ! -e "$work/out_notbl/tiny-model/tiny-table.gguf" ]

# Download model + paired table using SLUICE_DOWNLOAD_SOURCES fallback (first missing, second valid)
SLUICE_DOWNLOAD_SOURCES="file://$work/missing,file://$work/mirror" \
    run_dl --catalog "$work/test.catalog" --dir "$work/out" tiny
[ -f "$work/out/tiny-model/tiny.gguf" ]
[ -f "$work/out/tiny-model/tiny-table.gguf" ]

# Idempotent re-run reports already verified
run_dl --catalog "$work/test.catalog" --dir "$work/out" --source "file://$work/mirror" tiny > "$work/rerun.txt"
grep -qF "already verified" "$work/rerun.txt"

# --verify-only passes on valid files
run_dl --catalog "$work/test.catalog" --dir "$work/out" --verify-only tiny

# Tampered file fails --verify-only with non-zero exit
printf '%s' "tampered-sluice-model-xx" > "$work/out/tiny-model/tiny.gguf"
if run_dl --catalog "$work/test.catalog" --dir "$work/out" --verify-only tiny > /dev/null 2>&1; then
    echo "FAIL: expected non-zero exit on tampered file"
    exit 1
fi

# --verify-only fails when file is missing
if run_dl --catalog "$work/test.catalog" --dir "$work/empty_dir" --verify-only tiny > /dev/null 2>&1; then
    echo "FAIL: expected non-zero exit on missing file"
    exit 1
fi

rm -rf "$work"
echo "ok: sluice-download CLI checks passed"
