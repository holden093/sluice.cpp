#!/bin/bash
# End-to-end CLI test for sluice-download using config.json and file:/// sources.
# Usage: tests/test_download.sh SLUICE_DOWNLOAD BUILD_DIR CONFIG_JSON
set -euo pipefail
bin=$1
build=$(cd "$2" && pwd)
real_config=$3
. "$(dirname "$0")/isolate_config.sh"

work=$build/download_sh_work
rm -rf "$work"
mkdir -p "$work/mirror/tiny-model" "$work/out" "$work/cfg_models" "$work/local"

model_data="hello-sluice-model-bytes"
table_data="hello-sluice-table-bytes"
local_data="hello-local-model"
printf '%s' "$model_data" > "$work/mirror/tiny-model/tiny.gguf"
printf '%s' "$table_data" > "$work/mirror/tiny-model/tiny-table.gguf"
printf '%s' "$local_data" > "$work/local/local.sluice"
model_size=$(stat -c %s "$work/mirror/tiny-model/tiny.gguf")
table_size=$(stat -c %s "$work/mirror/tiny-model/tiny-table.gguf")
model_sha=$(sha256sum "$work/mirror/tiny-model/tiny.gguf" | cut -d' ' -f1)
table_sha=$(sha256sum "$work/mirror/tiny-model/tiny-table.gguf" | cut -d' ' -f1)

cat > "$work/config.json" <<EOF
{
  "version": 1,
  "default_model": "tiny",
  "models_dir": "$work/cfg_models",
  "models": {
    "tiny": {
      "model": "tiny-model",
      "filename": "tiny.gguf",
      "repo": "test/tiny",
      "revision": "deadbeef",
      "remote_path": "tiny.gguf",
      "size": $model_size,
      "sha256": "$model_sha",
      "profile": "qwen4exp",
      "runs_on": "gpu-cpu",
      "kind": "model",
      "table": "tiny-table",
      "presets": {
        "fast": { "think": false }
      }
    },
    "tiny-table": {
      "model": "tiny-model",
      "filename": "tiny-table.gguf",
      "repo": "test/tiny",
      "revision": "deadbeef",
      "remote_path": "tiny-table.gguf",
      "size": $table_size,
      "sha256": "$table_sha",
      "profile": "qwen4exp",
      "runs_on": "gpu-cpu",
      "kind": "table"
    },
    "direct-url": {
      "model": "tiny-model",
      "filename": "direct.gguf",
      "url": "file://$work/mirror/tiny-model/tiny.gguf",
      "size": $model_size,
      "sha256": "$model_sha",
      "profile": "qwen4exp",
      "runs_on": "gpu-cpu",
      "kind": "model"
    },
    "local-only": {
      "path": "$work/local/local.sluice",
      "profile": "qwen4exp",
      "runs_on": "gpu-cpu",
      "kind": "model"
    }
  }
}
EOF

# Run helper respecting SLUICE_TEST_LAUNCHER when running cross-target builds under an emulator.
run_dl() {
    # shellcheck disable=SC2086
    ${SLUICE_TEST_LAUNCHER:-} "$bin" "$@"
}

# --help and --version
run_dl --help | grep -qF -- "--verify-only"
run_dl --help | grep -qF -- "--config"
run_dl --help | grep -qF -- "SLUICE_CONFIG_FILE"
run_dl --version | grep -qE '^sluice-download [0-9]+\.[0-9]+\.[0-9]+$'

# --list on real config.json
run_dl --config "$real_config" --list > "$work/list.txt"
grep -qF "qwen4-xe2-q4-d8" "$work/list.txt"
grep -qF "(default)" "$work/list.txt"
grep -qF "qwen4-xe2-q3l-d8" "$work/list.txt"
grep -qF "qwen4-xe2-q3m-d4" "$work/list.txt"
grep -qF "qwen4-ple-bf16" "$work/list.txt"
! grep -qF "qwen4-ud-iq4xs" "$work/list.txt"
! grep -qF "qwen3.6-ud-iq4xs" "$work/list.txt"

# --info on real config.json shows DL-layout target and presets
run_dl --config "$real_config" --dir "$work/out" --info qwen4-xe2-q4-d8 > "$work/info.txt"
grep -qF "$work/out/qwen4-35b-a3b/Qwen4-35B-A3B-XE2-Q4-D8.sluice" "$work/info.txt"
grep -qF "0000000000000000000000000000000000000000000000000000000000000001" "$work/info.txt"
grep -qF "default:     yes" "$work/info.txt"
grep -qF "planner" "$work/info.txt"
grep -qF "chat" "$work/info.txt"

# SLUICE_CONFIG_FILE + models_dir default when --dir is omitted
SLUICE_CONFIG_FILE="$work/config.json" run_dl --source "file://$work/mirror" --no-table tiny
[ -f "$work/cfg_models/tiny-model/tiny.gguf" ]
[ ! -e "$work/cfg_models/tiny-model/tiny-table.gguf" ]

# Direct file:/// URL download into models_dir
run_dl --config "$work/config.json" direct-url
[ -f "$work/cfg_models/tiny-model/direct.gguf" ]
run_dl --config "$work/config.json" --info direct-url | grep -qF "url:"

# Local-only entry verify and info
run_dl --config "$work/config.json" --info local-only | grep -qF "path:"
run_dl --config "$work/config.json" --verify-only local-only

# --no-table downloads only model file
run_dl --config "$work/config.json" --dir "$work/out_notbl" --source "file://$work/mirror" --no-table tiny
[ -f "$work/out_notbl/tiny-model/tiny.gguf" ]
[ ! -e "$work/out_notbl/tiny-model/tiny-table.gguf" ]

# Download model + paired table using SLUICE_DOWNLOAD_SOURCES fallback (first missing, second valid)
SLUICE_DOWNLOAD_SOURCES="file://$work/missing,file://$work/mirror" \
    run_dl --config "$work/config.json" --dir "$work/out" tiny
[ -f "$work/out/tiny-model/tiny.gguf" ]
[ -f "$work/out/tiny-model/tiny-table.gguf" ]

# Idempotent re-run reports already verified
run_dl --config "$work/config.json" --dir "$work/out" --source "file://$work/mirror" tiny > "$work/rerun.txt"
grep -qF "already verified" "$work/rerun.txt"

# --verify-only passes on valid files
run_dl --config "$work/config.json" --dir "$work/out" --verify-only tiny

# Tampered file fails --verify-only with non-zero exit
printf '%s' "tampered-sluice-model-xx" > "$work/out/tiny-model/tiny.gguf"
if run_dl --config "$work/config.json" --dir "$work/out" --verify-only tiny > /dev/null 2>&1; then
    echo "FAIL: expected non-zero exit on tampered file"
    exit 1
fi

# --verify-only fails when file is missing
if run_dl --config "$work/config.json" --dir "$work/empty_dir" --verify-only tiny > /dev/null 2>&1; then
    echo "FAIL: expected non-zero exit on missing file"
    exit 1
fi

rm -rf "$work"
echo "ok: sluice-download CLI checks passed"
