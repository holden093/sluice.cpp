# Supported model files

This page lists every model file that sluice supports, how to download it, and its SHA-256 checksum.

Always download from the pinned Hugging Face links on this page, not from the `main` branch. The `main` branch changed for antirez's file (a vision encoder was appended) and Unsloth's UD-IQ4_XS part 1 (new drafting weights), so files from `main` will not match these checksums.

Run every command below from the repository root folder so the files land in `models/`.

## Quick guide: which Qwen4 file to pick

Qwen4-35B-A3B uses an n-gram table (a large lookup table that sluice reads row by row from your SSD with `O_DIRECT`).

| Option | Runs on | Total size | Generation speed (GPU) | Notes |
|---|---|---|---|---|
| Unsloth UD-IQ4_XS (parts 1 and 2) | GPU and CPU | 32.0 GB | 22 to 23 tok/s | Recommended start. Part 2 is the IQ4_NL table. |
| Unsloth UD-IQ4_XS + Unsloth BF16 table | GPU and CPU | 61.5 GB (part 1 + BF16) | 22 to 23 tok/s | Same measured quality as part 2. Pass `--ngram-table`. |
| antirez Q4_K-Routed-BF16 | GPU and CPU | 65.4 GB | 15 to 17 tok/s | Simplest download. One file with the BF16 table inside. |
| DASLab GSQ-RCO IQ3_S + BF16 or Q8_0 table | GPU and CPU | 57.6 GB (BF16) or 38.4 GB (Q8_0) | 21 to 22 tok/s | No built-in table. Pass `--ngram-table`. |
| DASLab GSQ-RCO IQ3_XXS + table | GPU and CPU | 56.5 GB (BF16) or 37.3 GB (Q8_0) | similar to IQ3_S | Known rare GPU fault (device loss). Not recommended yet. |
| Unsloth UD-Q8_K_XL + BF16 table | CPU only | 81.5 GB | about 6 tok/s (CPU) | 8-bit experts. Too large for GPU path. |
| ggml-org Q8_0 (3 parts) | CPU only | 49.0 GB | about 6 tok/s (CPU) | Quality baseline. No drafting head. |

## Download: pinned revisions

### Recommended: `build/sluice-download`

`build/sluice-download` reads `catalog/models.catalog`, writes each file to `models/<model>/<filename>`, resumes `.part` files, and verifies byte size and SHA-256 automatically ([Download models](../runbook/download.md)). Direct HTTPS downloads require `libcurl` development files at build time (`libcurl4-openssl-dev` on Ubuntu/Debian). Without `libcurl`, `sluice-download` supports `file:///` mirrors only—use the manual `curl` commands below instead (which put files directly in `models/`).

| Catalog name | Downloads to | Paired files fetched automatically |
|---|---|---|
| `qwen4-ud-iq4xs` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | `qwen4-ud-iq4xs-table` (part 2 IQ4_NL table) |
| `qwen4-engram-bf16-unsloth` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-engram-BF16-unsloth.gguf` | none |
| `qwen4-antirez-q4k-bf16` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` | none (table built in) |
| `qwen4-daslab-iq3s` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | `qwen4-daslab-ngram-bf16` (BF16 table) |
| `qwen4-daslab-iq3xxs` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | `qwen4-daslab-ngram-bf16` (BF16 table) |
| `qwen4-daslab-ngram-q8_0` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-ngram-Q8_0.gguf` | none |
| `qwen4-ud-q8kxl` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | `qwen4-engram-bf16-unsloth` (BF16 table) |
| `qwen4-ggml-q8_0` | `models/qwen4-35b-a3b/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf` | `qwen4-ggml-q8_0-part2`, `qwen4-ggml-q8_0-part3` |
| `qwen3.6-ud-iq4xs` | `models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` | none |

```sh
build/sluice-download --list
build/sluice-download qwen4-ud-iq4xs
```

Pass `--no-table` to skip the paired n-gram table (for example when using `qwen4-daslab-ngram-q8_0`).

### Manual download: Qwen4-35B-A3B (GPU and CPU)

#### Unsloth UD-IQ4_XS

Download part 1 (model and tokenizer, 20.5 GB) and part 2 (IQ4_NL n-gram table, 11.5 GB):

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/d49b0dd6/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
curl -L -o models/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
```

Optional: download Unsloth's separate BF16 n-gram table (41.0 GB, recommended if you have the disk space; pass it with `--ngram-table models/Qwen4-35B-A3B-engram-BF16-unsloth.gguf`):

```sh
curl -L -o models/Qwen4-35B-A3B-engram-BF16-unsloth.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/engram/Qwen4-35B-A3B-engram-BF16.gguf_file
```

#### antirez Q4_K-Routed-BF16

Download the single file (65.4 GB, BF16 n-gram table inside):

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf https://huggingface.co/antirez/qwen4-35b-a3b-gguf/resolve/8afcea34/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
```

#### DASLab GSQ-RCO IQ3_S (and IQ3_XXS)

Download the IQ3_S model (16.6 GB) and one of DASLab's n-gram tables (BF16 is 41.0 GB, Q8_0 is 21.8 GB). Pass the table with `--ngram-table`:

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
curl -L -o models/Qwen4-35B-A3B-ngram-BF16.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/ngram/Qwen4-35B-A3B-ngram-BF16.gguf
```

Optional smaller Q8_0 table (21.8 GB, tested on CPU; rows decode on CPU in both modes):

```sh
curl -L -o models/Qwen4-35B-A3B-ngram-Q8_0.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf
```

Optional IQ3_XXS model (15.5 GB; has a known rare GPU fault, under investigation):

```sh
curl -L -o models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
```

### Qwen4-35B-A3B (CPU only)

Unsloth UD-Q8_K_XL (40.5 GB; pair with Unsloth's BF16 table above using `--ngram-table`):

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
```

ggml-org Q8_0 (3 parts, 49.0 GB total; table is inside part 2):

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf
curl -L -o models/Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd/Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf
curl -L -o models/Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd/Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf
```

### Qwen3.6-35B-A3B (GPU and CPU)

Single file (18.2 GB, no n-gram table):

```sh
mkdir -p models
curl -L -o models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/5bc3e238/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
```

## Checksums (SHA-256)

Run `sha256sum models/<file>` and compare with the table below. A different checksum means a different file: sluice can still load it, but the tests and benchmarks do not cover it.

| Model | File | Bytes | SHA-256 | Runs on |
|---|---|---|---|---|
| Qwen4, Unsloth UD-IQ4_XS part 1 | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` | GPU and CPU |
| Qwen4, Unsloth UD-IQ4_XS part 2 | `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | GPU and CPU |
| Qwen4, Unsloth BF16 n-gram table | `Qwen4-35B-A3B-engram-BF16-unsloth.gguf` | 40,960,917,696 | `a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f` | GPU (untested with Unsloth ref) and CPU |
| Qwen4, antirez Q4_K-Routed-BF16 | `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` | 65,350,746,112 | `53075caab1fd45822600dddcfe3ffcf9ba4de7b10ebcafacf9b69a1e47bb64b3` | GPU and CPU |
| Qwen4, DASLab IQ3_S part 1 | `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 16,613,949,728 | `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6` | GPU and CPU |
| Qwen4, DASLab IQ3_XXS part 1 | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` | GPU (rare fault) and CPU |
| Qwen4, DASLab BF16 n-gram table | `Qwen4-35B-A3B-ngram-BF16.gguf` | 40,960,917,696 | `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` | GPU and CPU |
| Qwen4, DASLab Q8_0 n-gram table | `Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` | CPU (GPU untested; rows decode on CPU) |
| Qwen4, Unsloth UD-Q8_K_XL part 1 | `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | 40,530,169,952 | `30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8` | CPU only |
| Qwen4, ggml-org Q8_0 part 1 | `Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf` | 10,948,032 | `b03df4acf9c15005f646f0fe5800e08f6612d8e91542037c5efec740752afe97` | CPU only |
| Qwen4, ggml-org Q8_0 part 2 | `Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf` | 42,619,392,576 | `3c4409015f3c39342f41797094ba5d0789c4001c8cf5ad0162292f9737146ff7` | CPU only |
| Qwen4, ggml-org Q8_0 part 3 | `Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf` | 6,373,625,248 | `1711040e2f336c3772a028c25efd184327278ee07461ae4f2e913da883f15a8d` | CPU only |
| Qwen3.6, Unsloth UD-IQ4_XS | `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` | 18,209,036,576 | `df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf` | GPU and CPU |

Note on prompt-cache identity: sluice identifies a model for its prompt cache by file size, GGUF header, and n-gram table, not by tensor bytes. The newer Unsloth UD-IQ4_XS release from `main` (commit `9bf17588`, updated drafting weights) shares the same header as the pinned file, so a prompt cache saved with one will load with the other. Only the drafting state differs, not the generated text.

## Which table goes with which model

- antirez Q4_K-Routed-BF16 has the BF16 table inside the file. You can still override it with `--ngram-table`.
- Unsloth UD-IQ4_XS uses part 2 (the 11.5 GB IQ4_NL table) by default. Passing Unsloth's 41.0 GB BF16 table via `--ngram-table` or `ngram_table` is optional. Both tables measured equal quality against Q8_0 within uncertainty (mean KL 0.071 vs 0.070 on prose, 0.038 vs 0.035 on code).
- DASLab GSQ-RCO IQ3_S and IQ3_XXS have no part 2, so pass either DASLab's BF16 table or Q8_0 table (or Unsloth's BF16 table, which has identical row bytes after a 173-byte header) with `--ngram-table`.
- Unsloth UD-Q8_K_XL needs Unsloth's BF16 table via `--ngram-table`.
- ggml-org Q8_0 stores its IQ4_NL table inside part 2 alongside weights, so `--ngram-table` cannot replace it.

## How sluice recognises a table

When `--ngram-table` or `ngram_table` names a file, sluice checks its byte size and the FNV-1a 64 hash of two 1 MiB samples (at 1 MiB and at the end of the file). An unknown table still runs with a warning.

| Table | Bytes | Hash at 1 MiB | Hash of the last MiB |
|---|---|---|---|
| Unsloth or DASLab BF16 table | 40,960,917,696 | `71829e5f9456e77e` | `e71dcf9d4d948f3c` |
| Unsloth IQ4_NL (part 2 of UD-IQ4_XS) | 11,520,258,240 | `7e1395cda3988b7e` | `d9ed734fd5ef695d` |
| DASLab Q8_0 table | 21,760,487,616 | `295444f6d6cb78a5` | `4e3cccd921943e97` |

This fast check catches mixed-up files. Use `sha256sum` to verify a download.
