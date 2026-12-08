# Supported model files

Each file is pinned by its SHA-256 checksum. Compare it with the output of `sha256sum FILE`. A different value means a different file: the program can still load it, but the tests and the numbers do not cover it.

| Model | File | Bytes | SHA-256 | Runs on |
|---|---|---|---|---|
| Qwen3.6-35B-A3B, Unsloth UD-IQ4_XS | `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` | 18,209,036,576 | `df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf` | GPU and CPU |
| Qwen4-35B-A3B, Unsloth UD-IQ4_XS, part 1 | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` | CPU (GPU from Q4.9) |
| Qwen4-35B-A3B, Unsloth UD-IQ4_XS, part 2 | `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | CPU (GPU from Q4.9) |
| Qwen4-35B-A3B, GSQ-RCO IQ3_S, part 1 | `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 16,613,949,728 | `8f6eca998b30c253110c9916abcdc6d3ce659e771036feed1d918c92e92beb6e` | CPU only |
| Qwen4-35B-A3B, BF16 n-gram table (part 2 of the GSQ file) | `Qwen4-35B-A3B-ngram-BF16.gguf` | 40,960,917,696 | `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` | CPU only |
| Qwen4-35B-A3B, Unsloth BF16 n-gram table (engram), for the Unsloth model with `--ngram-table` | `Qwen4-35B-A3B-engram-BF16-unsloth.gguf` | 40,960,917,696 | `a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f` | CPU (GPU from Q4.9) |

## Which table goes with which model

Each model is used with its own publisher's table.

- Unsloth UD-IQ4_XS: Unsloth's BF16 table (38 GiB) with `--ngram-table` or the config key `ngram_table` is recommended (decision of 2026-12-08). Without the setting, sluice reads the model's part 2, the IQ4_NL table (10.7 GiB). The measured quality of the two is equal within uncertainty: mean KL against Q8_0 0.071 ± 0.003 against 0.070 ± 0.002 on prose and 0.038 ± 0.002 against 0.035 ± 0.002 on code (BF16 against IQ4_NL).
- GSQ-RCO IQ3_S: the BF16 table listed above as its part 2.

The tensor data of the two BF16 tables is byte for byte the same (compared on 2026-12-07); only the file headers differ. The file name of Unsloth's engram download is `engram/Qwen4-35B-A3B-engram-BF16.gguf_file`.
