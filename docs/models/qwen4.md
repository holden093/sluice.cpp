# Qwen4-35B-A3B

Status: supported on GPU (default) and CPU (`--cpu`).

On the integrated Lunar Lake GPU, sluice runs Unsloth `UD-IQ4_XS`, antirez `Q4_K-Routed-BF16`, and DASLab `GSQ-RCO IQ3_S` with depth-1 MTP drafting and GPU sparse attention past 2,051 tokens. The CPU path runs every supported file, including the 8-bit `Q8_0` and `UD-Q8_K_XL` files (CPU only). `sluice-server` and `sluice-agent` also run Qwen4 on the GPU ([Qwen4 server and agent guide](../runbook/test.md)).

Known issue: DASLab's smaller `IQ3_XXS` file has a rare GPU fault (device loss, under investigation) and is not recommended for daily GPU use yet.

Architecture name in GGUF: `qwen4exp`.

## The supported files

Download every file from its pinned Hugging Face revision, not from `main` ([download commands and SHA-256 checksums](supported-files.md#download-pinned-revisions)). For automated download, resume, and SHA-256 verification into `models/qwen4-35b-a3b/`, use `build/sluice-download` (for example `build/sluice-download qwen4-ud-iq4xs`; requires `libcurl` for HTTPS, [download runbook](../runbook/download.md)).

- Unsloth `UD-IQ4_XS` (two parts, 32.0 GB total): runs on GPU and CPU. Part 1 holds the model and tokenizer; part 2 holds the 11.5 GB IQ4_NL n-gram table. You can optionally pass Unsloth's 41.0 GB BF16 n-gram table with `--ngram-table`. Matches the llama.cpp reference on prompts up to 20,000 tokens.
- antirez `Q4_K-Routed-BF16` (one file, 65.4 GB): runs on GPU and CPU. Uses `Q4_K` routed experts, BF16 dense tensors, and has the BF16 n-gram table built into the single file.
- DASLab `GSQ-RCO IQ3_S` (16.6 GB) and `IQ3_XXS` (15.5 GB): runs on GPU and CPU (`IQ3_XXS` has a rare GPU fault). Uses low-bit mixed IQ experts (`IQ3_S` down to `IQ1_M`). These files have no built-in n-gram table, so pass DASLab's BF16 or Q8_0 table (or Unsloth's BF16 table) with `--ngram-table`.
- Unsloth `UD-Q8_K_XL` (part 1, 40.5 GB, paired with Unsloth's BF16 table): 8-bit option, CPU only (~6 tok/s).
- ggml-org `Q8_0` (three parts, 49.0 GB): 8-bit quality baseline, CPU only (~6 tok/s). Contains no MTP draft head, so sluice runs it without drafting and prints a note.

In `~/.config/sluice/config`, `[model NAME]` matches `Qwen4` and `35B-A3B` for antirez's file, and `256x23B` for the Unsloth and ggml-org files ([per-model sections](../runbook/settings.md#per-model-sections)).

## Features supported

- Tokenizer matches llama.cpp on all test inputs.
- Profile `profiles/qwen4exp.profile` supplies chat template, stop tokens, tool-call syntax, and Qwen's recommended sampling values. `profiles/qwen4exp.hotlist` lists the most used experts for startup preload on the GPU.
- Reasoning effort supports four levels: `xhigh`, `high` (default), `low`, and `off` (same as `--think off`). In `--tui`, `/effort LEVEL` changes it mid-session.
- Tool calling parses Qwen4's native tool syntax and feeds results back as `tool` turns.
- N-gram table (PLE) rows are read from SSD with `O_DIRECT` (16 reads of 4 KiB per token) on the efficiency cores, with batch read-ahead during long GPU prompts (`SLUICE_PLE_AHEAD=0` disables read-ahead).
- GPU sparse attention runs automatically for contexts past 2,051 tokens (`SLUICE_GPU_SPARSE=0` restricts GPU runs to 2,051 dense tokens).
- MTP drafting runs on the GPU by default at depth 1 (`--draft-max 0` disables it; for DASLab IQ3 files, keep `--draft-max` at 1 or 2 so greedy text stays identical).

## Quantization quality

Measured with llama.cpp against ggml-org `Q8_0` ([Results](../results.md#qwen4-35b-a3b-drafting-quality-and-cpu-speed)). PPL ratio 1.000 matches Q8_0 perplexity; lower mean KL is closer to Q8_0.

| File and table | Prose (PPL ratio / mean KL / same top token) | Code (PPL ratio / mean KL / same top token) |
|---|---|---|
| Unsloth UD-IQ4_XS + part 2 IQ4_NL table | 1.007 ± 0.006 / 0.070 ± 0.002 / 89.6 ± 0.4% | 0.997 ± 0.005 / 0.035 ± 0.002 / 95.1 ± 0.3% |
| Unsloth UD-IQ4_XS + Unsloth BF16 table | 1.007 ± 0.006 / 0.071 ± 0.003 / 89.6 ± 0.4% | 0.997 ± 0.005 / 0.038 ± 0.002 / 94.9 ± 0.3% |
| antirez Q4_K-Routed-BF16 | 1.016 ± 0.006 / 0.062 ± 0.003 / 90.4 ± 0.4% | 1.007 ± 0.005 / 0.029 ± 0.002 / 95.7 ± 0.3% |
| Unsloth UD-Q8_K_XL + Unsloth BF16 table | 1.000 ± 0.004 / 0.028 ± 0.001 / 93.7 ± 0.3% | 1.000 ± 0.004 / 0.017 ± 0.001 / 97.1 ± 0.3% |

Unsloth's 41.0 GB BF16 table and its 11.5 GB part 2 IQ4_NL table measured equal quality within uncertainty.

## Sampling defaults

| Mode | temp | top_p | top_k | min_p | presence_penalty |
|---|---|---|---|---|---|
| Thinking (default, preset `planner`) | 1.0 | 0.95 | 20 | 0 | 0 |
| Not thinking (preset `chat`) | 0.7 | 0.8 | 20 | 0 | 1.5 |

## Speed and detailed notes

- Current GPU and CPU speeds: [Results](../results.md#qwen4-35b-a3b-gpu-speeds).
- Detailed bring-up, BF16 kernel tuning, and earlier sparse-attention measurements: [December 2026 archive](../history/2026-12-results/results.md).
- Numerical verification rules against llama.cpp: [Qwen4 reference](../dev/testing.md#qwen4-reference-noise-floor-and-thresholds).
- Note on BF16 prompt kernels: since 23 December 2026 sluice uses its own BF16 SYCL kernels by default (`SLUICE_BF16_OWN=0` switches to the older matrix-engine kernel) and no longer links Intel oneMKL ([December 2026 archive](../history/2026-12-results/results.md#qwen4-the-own-bf16-prompt-kernels-after-ko-bf16-tune-k1-and-k2-22-december-2026-measured)).
