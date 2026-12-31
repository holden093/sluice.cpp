# Supported model files

This page lists every model file, n-gram table, and vision projector configured in `catalog/config.json`, how to download them, and their pinned SHA-256 checksums.

Published Qwen4-35B-A3B `.sluice` files and companion files live at [`holden093/Qwen4-35B-A3B-XE2`](https://huggingface.co/holden093/Qwen4-35B-A3B-XE2) on Hugging Face. Quantization recipes and reproduction scripts live at [`holden093/sluice-quant`](https://github.com/holden093/sluice-quant).

sluice supports native `.sluice` v1 model files (using `XE2_Q8`, `XE2_Q4`, `XE2_Q3`, and `XE2_Q2` weights with `Q8_0` activations) paired with the standalone `BF16` n-gram table passed via `--ngram-table`. Legacy quantized GGUF model files are no longer supported and are refused at load time.

Run every command below from the repository root folder so the files land in `models/`.

## Quick guide: which Qwen4 file to pick

Qwen4-35B-A3B uses a standalone `BF16` n-gram table (41.0 GB) that sluice reads row by row from your SSD with `O_DIRECT`. Both `.sluice` models bake in the depth-1 draft head (`blk.40.*`) and `BF16` n-gram projections (`blk.1.ple_*`), contain zero `XE2_Q2` tensors, and share the same n-gram table and vision projector.

| Catalog name | File | Size | Runs on | Notes |
|---|---|---|---|---|
| `qwen4-xe2-q3l-d8` | `Qwen4-35B-A3B-XE2-Q3_L-D8.sluice` | 16.79 GiB | GPU and CPU | Recommended Lunar Lake default. `XE2_Q8` dense projections and `{XE2_Q3, XE2_Q4}` GSQ-RCO routed experts. Pairs with `qwen4-ple-bf16` and `qwen4-mmproj-bf16`. |
| `qwen4-xe2-q4-d8` | `Qwen4-35B-A3B-XE2-Q4-D8.sluice` | 20.27 GiB | GPU and CPU | Maximum quality. `XE2_Q8` dense projections and uniform `XE2_Q4` routed experts. Pairs with `qwen4-ple-bf16` and `qwen4-mmproj-bf16`. |
| `qwen4-ple-bf16` | `Qwen4-35B-A3B-PLE-BF16.gguf` | 38.15 GiB | GPU and CPU | Shared standalone `BF16` n-gram (PLE) table (4096-byte aligned). Pass with `--ngram-table` if stored elsewhere. |
| `qwen4-mmproj-bf16` | `Qwen4-35B-A3B-mmproj-BF16.gguf` | 861 MiB | GPU and CPU | Shared standalone `BF16` vision projector (`qwen3vl_merger`, 334 tensors). |

## Download: pinned revisions

### Recommended: `build/sluice-download`

`build/sluice-download` reads `config.json`, writes each file to `<models_dir>/<model>/<filename>` (default `models/<model>/<filename>`), resumes `.part` files, and verifies byte size and SHA-256 automatically ([Download models](../runbook/download.md)). Direct HTTPS downloads require `libcurl` development files at build time (`libcurl4-openssl-dev` on Ubuntu/Debian). Without `libcurl`, `sluice-download` supports `file:///` mirrors only.

| Catalog name | Downloads to | Paired files fetched automatically |
|---|---|---|
| `qwen4-xe2-q3l-d8` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-XE2-Q3_L-D8.sluice` | `qwen4-ple-bf16` (`BF16` n-gram table), `qwen4-mmproj-bf16` (`BF16` vision projector) |
| `qwen4-xe2-q4-d8` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-XE2-Q4-D8.sluice` | `qwen4-ple-bf16` (`BF16` n-gram table), `qwen4-mmproj-bf16` (`BF16` vision projector) |
| `qwen4-ple-bf16` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-BF16.gguf` | none |
| `qwen4-mmproj-bf16` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-mmproj-BF16.gguf` | none |

```sh
build/sluice-download --list
build/sluice-download qwen4-xe2-q3l-d8
```

Pass `--no-table` to skip the paired n-gram table if you already have `models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-BF16.gguf`, and `--no-mmproj` to skip the paired vision projector.

## Checksums (SHA-256)

Run `sha256sum models/qwen4-35b-a3b/<file>` and compare with the table below (matching `catalog/config.json`).

| Catalog name | File | Repo / revision | Bytes | SHA-256 | Runs on |
|---|---|---|---|---|---|
| `qwen4-xe2-q3l-d8` | `Qwen4-35B-A3B-XE2-Q3_L-D8.sluice` | `holden093/Qwen4-35B-A3B-XE2` @ `main` | `18,026,283,776` | `8cc9e146a36d59db0f3dd2565981ec46a91ebabee0d80dfbce6525d525c711be` | GPU and CPU |
| `qwen4-xe2-q4-d8` | `Qwen4-35B-A3B-XE2-Q4-D8.sluice` | `holden093/Qwen4-35B-A3B-XE2` @ `main` | `21,767,602,944` | `cbc8a9576caabf206dcf397412f174165e4e8af8eee12f4f32a17f3048c3327b` | GPU and CPU |
| `qwen4-ple-bf16` | `Qwen4-35B-A3B-PLE-BF16.gguf` | `holden093/Qwen4-35B-A3B-XE2` @ `main` | `40,960,921,600` | `39e530d2a1ddd0eb5d81278a3f69bfd9f6c947aacc1ede44c52aa5a6b5251122` | GPU and CPU |
| `qwen4-mmproj-bf16` | `Qwen4-35B-A3B-mmproj-BF16.gguf` | `holden093/Qwen4-35B-A3B-XE2` @ `main` | `902,821,920` | `c42ecdebb3c7d73f72351fadd6ca8f7dc48d9020813832907151f88e5d2bb16c` | GPU and CPU |

## Which table goes with which model

Every Qwen4 `.sluice` file requires the standalone `BF16` n-gram table (`Qwen4-35B-A3B-PLE-BF16.gguf`). `sluice-server`, `sluice-agent`, and `sluice-cli` pair each catalog model with `qwen4-ple-bf16` automatically from `config.json`. Pass `--ngram-table` (or set `ngram_table` in `models.<name>.settings` in `config.json`) if your table lives elsewhere.

## How sluice recognises a table

When `--ngram-table` or `ngram_table` names a file, sluice checks its byte size and the FNV-1a 64 hash of two 1 MiB samples (at 1 MiB and at the end of the file). An unknown table still runs with a warning.

| Table | Bytes | Hash at 1 MiB | Hash of the last MiB |
|---|---|---|---|
| `Qwen4-35B-A3B-PLE-BF16.gguf` (4096-byte aligned `BF16` n-gram table) | 40,960,921,600 | `39a40f980d69365b` | `e71dcf9d4d948f3c` |
| Earlier 32-byte-aligned `BF16` n-gram table | 40,960,917,696 | `71829e5f9456e77e` | `e71dcf9d4d948f3c` |

This fast check catches mixed-up files. Use `sha256sum` to verify a download.
