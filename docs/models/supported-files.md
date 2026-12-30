# Supported model files

This page lists every model file and n-gram table that sluice targets in `catalog/config.json`, how to download them, and their SHA-256 verification status.

> **Placeholders pending upload:** Hugging Face repositories, revisions, `.sluice` file sizes, and SHA-256 checksums below are `TODO` placeholders until the published `.sluice` v1 and standalone `BF16` n-gram table artifacts are uploaded.

sluice supports native `.sluice` v1 model files (using `XE2_Q8`, `XE2_Q4`, `XE2_Q3`, and `XE2_Q2` weights with `Q8_0` activations) paired with the standalone `BF16` n-gram table passed via `--ngram-table`. Legacy quantized GGUF model files are no longer supported and are refused at load time.

Run every command below from the repository root folder so the files land in `models/`.

## Quick guide: which Qwen4 file to pick

Qwen4-35B-A3B uses a standalone `BF16` n-gram table (41.0 GB) that sluice reads row by row from your SSD with `O_DIRECT`.

| Catalog name | File | Runs on | Notes |
|---|---|---|---|
| `qwen4-xe2-q4-d8` | `Qwen4-35B-A3B-XE2-Q4-D8.sluice` | GPU and CPU | Default choice. `XE2_Q4` dense and routed experts (depth-8). Pairs with `qwen4-ple-bf16`. |
| `qwen4-xe2-q3l-d8` | `Qwen4-35B-A3B-XE2-Q3_L-D8.sluice` | GPU and CPU | Smaller `XE2_Q3_L` build (depth-8). Pairs with `qwen4-ple-bf16`. |
| `qwen4-xe2-q3m-d4` | `Qwen4-35B-A3B-XE2-Q3_M-D4.sluice` | GPU and CPU | Smallest `XE2_Q3_M` build (depth-4). Pairs with `qwen4-ple-bf16`. |
| `qwen4-ple-bf16` | `Qwen4-35B-A3B-PLE-BF16.gguf` | GPU and CPU | Standalone `BF16` n-gram (PLE) table (41.0 GB). Pass with `--ngram-table`. |
| `qwen4-mmproj-bf16` | `Qwen4-35B-A3B-mmproj-BF16.gguf` | GPU and CPU | Standalone `BF16` vision projector (`mmproj`). |

## Download: pinned revisions

### Recommended: `build/sluice-download`

Once the artifacts are uploaded and `catalog/config.json` is updated with final URLs, sizes, and checksums, `build/sluice-download` reads `config.json`, writes each file to `<models_dir>/<model>/<filename>` (default `models/<model>/<filename>`), resumes `.part` files, and verifies byte size and SHA-256 automatically ([Download models](../runbook/download.md)). Direct HTTPS downloads require `libcurl` development files at build time (`libcurl4-openssl-dev` on Ubuntu/Debian). Without `libcurl`, `sluice-download` supports `file:///` mirrors only.

| Catalog name | Downloads to | Paired files fetched automatically |
|---|---|---|
| `qwen4-xe2-q4-d8` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-XE2-Q4-D8.sluice` | `qwen4-ple-bf16` (`BF16` n-gram table), `qwen4-mmproj-bf16` (`BF16` vision projector) |
| `qwen4-xe2-q3l-d8` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-XE2-Q3_L-D8.sluice` | `qwen4-ple-bf16` (`BF16` n-gram table), `qwen4-mmproj-bf16` (`BF16` vision projector) |
| `qwen4-xe2-q3m-d4` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-XE2-Q3_M-D4.sluice` | `qwen4-ple-bf16` (`BF16` n-gram table), `qwen4-mmproj-bf16` (`BF16` vision projector) |
| `qwen4-ple-bf16` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-BF16.gguf` | none |
| `qwen4-mmproj-bf16` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-mmproj-BF16.gguf` | none |

```sh
build/sluice-download --list
build/sluice-download qwen4-xe2-q4-d8
```

Pass `--no-table` to skip the paired n-gram table if you already have `models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-BF16.gguf`, and `--no-mmproj` to skip the paired vision projector.

## Checksums (SHA-256)

Run `sha256sum models/qwen4-35b-a3b/<file>` and compare with the table below once published. The values below currently mirror the `TODO` placeholders in `catalog/config.json`.

| Catalog name | File | Repo / revision | Bytes | SHA-256 | Runs on |
|---|---|---|---|---|---|
| `qwen4-xe2-q4-d8` | `Qwen4-35B-A3B-XE2-Q4-D8.sluice` | `TODO-owner/Qwen4-35B-A3B-XE2-SLUICE` @ `00000000` | TODO (`1` placeholder) | `TODO` (`0000...0001` placeholder) | GPU and CPU |
| `qwen4-xe2-q3l-d8` | `Qwen4-35B-A3B-XE2-Q3_L-D8.sluice` | `TODO-owner/Qwen4-35B-A3B-XE2-SLUICE` @ `00000000` | TODO (`1` placeholder) | `TODO` (`0000...0002` placeholder) | GPU and CPU |
| `qwen4-xe2-q3m-d4` | `Qwen4-35B-A3B-XE2-Q3_M-D4.sluice` | `TODO-owner/Qwen4-35B-A3B-XE2-SLUICE` @ `00000000` | TODO (`1` placeholder) | `TODO` (`0000...0003` placeholder) | GPU and CPU |
| `qwen4-ple-bf16` | `Qwen4-35B-A3B-PLE-BF16.gguf` | `TODO-owner/Qwen4-35B-A3B-XE2-SLUICE` @ `00000000` | `40,960,917,696` | `TODO` (`0000...0004` placeholder) | GPU and CPU |
| `qwen4-mmproj-bf16` | `Qwen4-35B-A3B-mmproj-BF16.gguf` | `TODO-owner/Qwen4-35B-A3B-XE2-SLUICE` @ `00000000` | TODO (`1` placeholder) | `TODO` (`0000...0005` placeholder) | GPU and CPU |

## Which table goes with which model

Every Qwen4 `.sluice` file requires the standalone `BF16` n-gram table (`Qwen4-35B-A3B-PLE-BF16.gguf`). `sluice-server`, `sluice-agent`, and `sluice-cli` pair each catalog model with `qwen4-ple-bf16` automatically from `config.json`. Pass `--ngram-table` (or set `ngram_table` in `models.<name>.settings` in `config.json`) if your table lives elsewhere.

## How sluice recognises a table

When `--ngram-table` or `ngram_table` names a file, sluice checks its byte size and the FNV-1a 64 hash of two 1 MiB samples (at 1 MiB and at the end of the file). An unknown table still runs with a warning.

| Table | Bytes | Hash at 1 MiB | Hash of the last MiB |
|---|---|---|---|
| `Qwen4-35B-A3B-PLE-BF16.gguf` (`BF16` n-gram table) | 40,960,917,696 | `71829e5f9456e77e` | `e71dcf9d4d948f3c` |

This fast check catches mixed-up files. Use `sha256sum` to verify a download.
