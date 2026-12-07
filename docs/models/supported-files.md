# Supported model files

Each file is pinned by its SHA-256 checksum. Compare it with the output of `sha256sum FILE`. A different value means a different file: the program can still load it, but the tests and the numbers do not cover it.

| Model | File | Bytes | SHA-256 | Runs on |
|---|---|---|---|---|
| Qwen3.6-35B-A3B, Unsloth UD-IQ4_XS | `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` | 18,209,036,576 | `df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf` | GPU and CPU |
| Qwen4-35B-A3B, Unsloth UD-IQ4_XS, part 1 | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20,516,282,464 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` | CPU (GPU from Q4.9) |
| Qwen4-35B-A3B, Unsloth UD-IQ4_XS, part 2 | `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | CPU (GPU from Q4.9) |
| Qwen4-35B-A3B, GSQ-RCO IQ3_S, part 1 | `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 16,613,949,728 | `8f6eca998b30c253110c9916abcdc6d3ce659e771036feed1d918c92e92beb6e` | CPU only |
| Qwen4-35B-A3B, BF16 n-gram table (part 2 of the GSQ file) | `Qwen4-35B-A3B-ngram-BF16.gguf` | 40,960,917,696 | `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49` | CPU only |
