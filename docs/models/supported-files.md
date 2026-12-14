# Supported model files

Each file is pinned by its SHA-256 checksum (for DASLab's tables, the one that the Hub lists for the file). Compare it with the output of `sha256sum FILE`. A different value means a different file: the program can still load it, but the tests and the numbers do not cover it.

| Model | File | Bytes | SHA-256 | Runs on |
|---|---|---|---|---|
| Qwen3.6-35B-A3B, Unsloth UD-IQ4_XS | `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` | 18,209,036,576 | `df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf` | GPU and CPU |
| Qwen4-35B-A3B, Unsloth UD-IQ4_XS, part 1 | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` | CPU and GPU (Q4.9e) |
| Qwen4-35B-A3B, Unsloth UD-IQ4_XS, part 2 | `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | CPU and GPU (Q4.9e) |
| Qwen4-35B-A3B, Unsloth UD-Q8_K_XL, part 1 (use with the BF16 table below) | `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` | 40,530,169,952 | `30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8` | CPU only |
| Qwen4-35B-A3B, ggml-org Q8_0, part 1 | `Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf` | 10,948,032 | `b03df4acf9c15005f646f0fe5800e08f6612d8e91542037c5efec740752afe97` | CPU only |
| Qwen4-35B-A3B, ggml-org Q8_0, part 2 | `Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf` | 42,619,392,576 | `3c4409015f3c39342f41797094ba5d0789c4001c8cf5ad0162292f9737146ff7` | CPU only |
| Qwen4-35B-A3B, ggml-org Q8_0, part 3 | `Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf` | 6,373,625,248 | `1711040e2f336c3772a028c25efd184327278ee07461ae4f2e913da883f15a8d` | CPU only |
| Qwen4-35B-A3B, antirez Q4_K-Routed-BF16 (`antirez/qwen4-35b-a3b-gguf`; one file, the BF16 n-gram table inside) | `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` | 65,350,746,112 | `53075caab1fd45822600dddcfe3ffcf9ba4de7b10ebcafacf9b69a1e47bb64b3` | CPU and GPU (Q4.9e) |
| Qwen4-35B-A3B, DASLab GSQ-RCO IQ3_XXS, part 1 (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` at revision 5ad37d06; use with a DASLab or Unsloth table below) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 15,537,914,144 | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` (the Hub's listing; checked on the copy) | CPU (Q4.12k-b1) and GPU (Q4.12k-b2; floors: [testing](../dev/testing.md)) |
| Qwen4-35B-A3B, DASLab GSQ-RCO IQ3_S, part 1 (the same repository and revision) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 16,613,949,728 | `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6` (the Hub's listing; checked on the copy) | CPU (Q4.12k-b1) and GPU (Q4.12k-b2; floors: [testing](../dev/testing.md)) |
| Qwen4-35B-A3B, Unsloth BF16 n-gram table (engram), for the Unsloth model with `--ngram-table` | `Qwen4-35B-A3B-engram-BF16-unsloth.gguf` | 40,960,917,696 | `a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f` | CPU; on the GPU not tested with this table |
| Qwen4-35B-A3B, DASLab Q8_0 n-gram table (`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` of `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`), for `--ngram-table` | `Qwen4-35B-A3B-ngram-Q8_0.gguf` | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` (the Hub's listing) | CPU: the loader and the decoding of its rows are tested (PLE1); the DASLab IQ3_XXS and IQ3_S files have run on the CPU with it (Q4.12k-b1); on the GPU not tested (the rows are decoded on the CPU either way) |
| Qwen4-35B-A3B, DASLab BF16 n-gram table (`ngram/Qwen4-35B-A3B-ngram-BF16.gguf`), for `--ngram-table` | `Qwen4-35B-A3B-ngram-BF16.gguf` | 40,960,917,696 | `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` (the Hub's listing; checked on the copy) | CPU and GPU with DASLab's files (Q4.12k-b2); the same bytes as Unsloth's BF16 table after a 173-byte header |

## Download: pinned revisions

A repository's `main` can change under the same file name, so download every file from the revision that holds the pinned bytes (checked on the Hub 2026-12-14), then compare the checksum:

```sh
curl -L -o models/FILE URL
```

| File | URL |
|---|---|
| Qwen3.6 UD-IQ4_XS | `https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/5bc3e238/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` |
| Unsloth UD-IQ4_XS, part 1 | `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/d49b0dd6/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` |
| Unsloth UD-IQ4_XS, part 2 | `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` |
| Unsloth UD-Q8_K_XL, part 1 | `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` |
| Unsloth BF16 table (save it as `Qwen4-35B-A3B-engram-BF16-unsloth.gguf`) | `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/engram/Qwen4-35B-A3B-engram-BF16.gguf_file` |
| ggml-org Q8_0, part 1 | `https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf` |
| ggml-org Q8_0, part 2 | `https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd/Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf` |
| ggml-org Q8_0, part 3 | `https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd/Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf` |
| antirez Q4_K-Routed-BF16 | `https://huggingface.co/antirez/qwen4-35b-a3b-gguf/resolve/8afcea34/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` |
| DASLab IQ3_XXS, part 1 | `https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| DASLab IQ3_S, part 1 | `https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` |
| DASLab Q8_0 table | `https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` |
| DASLab BF16 table | `https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/ngram/Qwen4-35B-A3B-ngram-BF16.gguf` |

Two of these are **not** what `main` holds now: antirez's `main` has a vision encoder appended to the file (66,253,568,128 bytes; its checksum does not match), and Unsloth re-released UD-IQ4_XS part 1 on 7 December 2026 ("Official Qwen4 MTP update", commit 9bf17588, sha256 starts 9ac1d6d2): the pinned file (513d029c, the release before it) stays the supported one. The two Unsloth releases differ only in the MTP (drafting) weights; their headers are byte-identical and part 2 is unchanged.

**Known limit:** sluice identifies a model for its prompt cache by the file's size, its header and the n-gram table, not by the tensor data. The two Unsloth releases therefore share one identity: a prompt cache saved with one loads with the other. The main model's states are the same (the trunk is unchanged); only a saved drafting state would come from the other head, which affects how many drafts are accepted, not the text.

## Which table goes with which model

Each model is used with its own publisher's table.

- antirez Q4_K-Routed-BF16: the BF16 table inside the file. `--ngram-table` can still replace it.
- Unsloth UD-Q8_K_XL: Unsloth's BF16 table, with `--ngram-table` (its own second part is not on the list).
- ggml-org Q8_0: its own IQ4_NL table, which lies in part 2 together with weights; `--ngram-table` cannot replace it.
- DASLab GSQ-RCO IQ3_XXS and IQ3_S (they have no part 2): a DASLab table, `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.8 GB, the one that the Q4.12k-b1 runs on carl used: the BF16 table did not fit that disk; the default is the BF16 table) or its BF16 table, with `--ngram-table`; Unsloth's BF16 table is the same bytes as DASLab's BF16 one and is accepted too.
- Unsloth UD-IQ4_XS: Unsloth's BF16 table (38 GiB) with `--ngram-table` or the config key `ngram_table` is recommended (decision of 2026-12-08). Without the setting, sluice reads the model's part 2, the IQ4_NL table (10.7 GiB). The measured quality of the two is equal within uncertainty: mean KL against Q8_0 0.071 ± 0.003 against 0.070 ± 0.002 on prose and 0.038 ± 0.002 against 0.035 ± 0.002 on code (BF16 against IQ4_NL).

The file name of Unsloth's engram download is `engram/Qwen4-35B-A3B-engram-BF16.gguf_file`.

## How sluice recognises a table

When `--ngram-table` or `ngram_table` names a file, sluice compares its size and the FNV-1a 64 hash of two samples (the 1 MiB at byte 1,048,576 and the last 1 MiB) with these values. A file that matches none of them still runs, with a warning.

| Table | Bytes | Hash at 1 MiB | Hash of the last MiB |
|---|---|---|---|
| Unsloth BF16 (engram) | 40,960,917,696 | `71829e5f9456e77e` | `e71dcf9d4d948f3c` |
| Unsloth IQ4_NL (part 2 of UD-IQ4_XS) | 11,520,258,240 | `7e1395cda3988b7e` | `d9ed734fd5ef695d` |
| DASLab Q8_0 (`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`) | 21,760,487,616 | `295444f6d6cb78a5` | `4e3cccd921943e97` |

DASLab's BF16 table (`ngram/Qwen4-35B-A3B-ngram-BF16.gguf`) is 40,960,917,696 bytes too and its two samples hash like Unsloth's BF16 table (only its 173-byte header differs: it says part 2 of 2, Unsloth's file says 1 of 1), so it is recognised as the BF16 table; its Q8_0 table has the row above. The two DASLab tables are the tables of the GSQ-RCO files of the same model (`--ngram-table` takes either, with any file of the model; the loader judges a table by its tensor name, shape and row type, never by the file name or its split numbers).

This is a check against a mixed-up file, not a checksum: only `sha256sum` pins a file. Only a file named by `--ngram-table` or `ngram_table` is compared: a table that is a part, or the inside, of the model itself is not.

## Back again, and no longer supported

The GSQ-RCO IQ3_S file of Qwen4 was dropped on 2026-12-07 and is supported again from Q4.12k-b1 (user decision 2026-12-11: DASLab's IQ3_XXS and IQ3_S builds are supported before the user's test): on the CPU (Q4.12k-b1) and on the GPU (Q4.12k-b2). Its earlier measurement is in [results](../results.md), "Qwen4 files against Q8_0".

