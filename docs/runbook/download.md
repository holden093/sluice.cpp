# Runbook: Download models

`sluice-download` fetches pinned model files into `<dir>/<model>/<filename>` (where `<dir>` defaults to `models_dir` from `config.json`, else `models`) and checks both byte size and SHA-256 checksum. Entries live in `config.json` (`catalog/config.json` in the source tree, installed at `share/sluice/config.json`, overridden by `~/.config/sluice/config.json` or `--config`) and match [Supported model files](../models/supported-files.md). For every flag, see [All command-line options](options.md#sluice-download).

Entries can specify either a direct `url` (`file:///`, `http://`, or `https://`) or Hugging Face `repo`, `revision`, and `remote_path`. Local-only entries with `path` and no download source are checked on disk by `--verify-only` instead of downloaded.

Direct HTTPS downloads require `libcurl` development files at build time (`-DSLUICE_DOWNLOAD_CURL=ON`). Without `libcurl`, `sluice-download` supports `file:///` mirrors only.

## Common commands

```sh
build/sluice-download --list                      # list every configured entry
build/sluice-download --info qwen4-xe2-q3l-d8     # show path, url, size, SHA-256, presets, table, and mmproj
build/sluice-download qwen4-xe2-q3l-d8            # download model, paired BF16 table, and mmproj
build/sluice-download --config my-config.json --list
build/sluice-download --no-table qwen4-xe2-q3l-d8
build/sluice-download --no-mmproj qwen4-xe2-q3l-d8
build/sluice-download --dir /path/to/models qwen4-xe2-q3l-d8
build/sluice-download --verify-only qwen4-xe2-q3l-d8
```

## Fallback mirrors

Pass `--source URI` more than once (or set `SLUICE_DOWNLOAD_SOURCES` to a space- or comma-separated list). `--source` overrides `SLUICE_DOWNLOAD_SOURCES`.

```sh
build/sluice-download --source file:///mnt/mirror --source https://huggingface.co qwen4-xe2-q3l-d8
```

A `file:///` mirror can store files as `<root>/<model>/<filename>`, `<root>/<filename>`, or `<root>/<repo>/resolve/<revision>/<remote_path>`.

## Resume and checksums

Transfers write to `<target>.part` first and resume from the current byte length on retry. After the transfer finishes, `sluice-download` checks SHA-256 and moves `<target>.part` into place only if it matches. A file that is too large or fails SHA-256 is deleted with exit status 1. Existing verified files print `already verified` and are skipped.
