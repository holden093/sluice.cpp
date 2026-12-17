# Models

sluice runs two model architectures today, `qwen35moe` and `qwen4exp`. A new one needs an architecture descriptor and a profile file (see [model core](../dev/model.md) and [profiles](../dev/profiles.md)).

| Model | Architecture | GGUF file | RAM needed | Status | Page |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | `qwen35moe` | `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (18.2 GB) | tested on 32 GiB (see the page) | supported | [Qwen3.6-35B-A3B](qwen3.6-35b-a3b.md) |
| Qwen4-35B-A3B | `qwen4exp` | `Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf` (Q8_0 files, antirez's file and DASLab's GSQ-RCO IQ3_XXS and IQ3_S files as options, [supported files](supported-files.md)) | first measurement (Q4.9e) in [results](../results.md) | supported (CPU and GPU: on the GPU the antirez, Unsloth UD-IQ4_XS and DASLab IQ3 files, with drafting and long prompts; the Q8_0 and Q8_K_XL files CPU only; DASLab IQ3_XXS has a known rare GPU fault) | [Qwen4-35B-A3B](qwen4.md) |
| Qwen3.8 (larger files) | not yet tested | not yet chosen | more than 32 GiB for the files that are known | planned | none |

The files that are tested, with their checksums: [supported files](supported-files.md).

Status words:

- supported: the tests pass on this model and the numbers in [results](../results.md) are measured on it.
- experimental: it loads and runs, but the tests do not cover it.
- in progress: only a part works (the page says which).
- planned: nothing runs yet.
