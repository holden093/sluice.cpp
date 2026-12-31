# Qwen4-35B-A3B

Status: supported on GPU (default) and CPU (`--cpu`) using the native `.sluice` v1 container format and a standalone `BF16` n-gram table.

On the integrated Lunar Lake GPU, sluice runs Qwen4-35B-A3B with Intel Xe2-native quantized weights (`XE2_Q8`, `XE2_Q4`, `XE2_Q3`, `XE2_Q2` with `Q8_0` activations), depth-1 MTP drafting, and GPU sparse attention past 2,051 tokens. `sluice-server` and `sluice-agent` also run Qwen4 on the GPU ([Qwen4 server and agent guide](../runbook/test.md)).

Legacy quantized GGUF model files are no longer supported and are refused at load time.

Architecture name: `qwen4exp`.

## Model files

Published files live at [`holden093/Qwen4-35B-A3B-XE2`](https://huggingface.co/holden093/Qwen4-35B-A3B-XE2) (recipes in [`holden093/sluice-quant`](https://github.com/holden093/sluice-quant)). Catalog entries and SHA-256 checksums live in [Supported model files](supported-files.md#download-pinned-revisions) and `catalog/config.json`:

- `qwen4-xe2-q3l-d8` — `Qwen4-35B-A3B-XE2-Q3_L-D8.sluice` (16.79 GiB): recommended Lunar Lake default. `XE2_Q8` dense projections and `{XE2_Q3, XE2_Q4}` GSQ-RCO routed experts, with baked-in depth-1 MTP and `BF16` PLE projections. Pairs with `qwen4-ple-bf16` and `qwen4-mmproj-bf16`.
- `qwen4-xe2-q4-d8` — `Qwen4-35B-A3B-XE2-Q4-D8.sluice` (20.27 GiB): maximum quality. `XE2_Q8` dense projections and uniform `XE2_Q4` routed experts, with baked-in depth-1 MTP and `BF16` PLE projections. Pairs with `qwen4-ple-bf16` and `qwen4-mmproj-bf16`.
- `qwen4-ple-bf16` — `Qwen4-35B-A3B-PLE-BF16.gguf` (38.15 GiB): shared standalone `BF16` n-gram (PLE) table, 4096-byte aligned. Paired automatically via `table` in `config.json` (or pass `--ngram-table`).
- `qwen4-mmproj-bf16` — `Qwen4-35B-A3B-mmproj-BF16.gguf` (861 MiB): shared standalone `BF16` vision projector (`qwen3vl_merger`, 27 ViT layers, `D=1152`). Paired automatically via `mmproj` in `config.json` (or pass `--mmproj`).

Run `build/sluice-download qwen4-xe2-q3l-d8` to download and verify the default model together with the paired table and vision projector ([download runbook](../runbook/download.md)).

Per-model defaults and presets live under `models.<name>.settings` and `models.<name>.presets` in `config.json` ([settings](../runbook/settings.md)).

## Weight format

Inside `.sluice` v1 files, quantized tensors use full 2's-complement split-plane formats with one IEEE FP16 scale per 32 weights (zero-point 0) and `Q8_0` activations (32-element `int8` blocks):

- `XE2_Q8` (`[-128..+127]`, 8.50 bpw)
- `XE2_Q4` (`[-8..+7]`, 4.50 bpw)
- `XE2_Q3` (`[-4..+3]`, 3.50 bpw)
- `XE2_Q2` (`[-2, -1, 0, +1]`, 2.50 bpw; unused in the published `Q3_L-D8` and `Q4-D8` builds)

Dense float tensors and the standalone n-gram table use `F32`, `F16`, or `BF16`. Routed experts are aligned for direct `O_DIRECT` streaming into Level Zero memory with no repacking.

## Features supported

- Tokenizer matches llama.cpp on all test inputs.
- Profile `profiles/qwen4exp.profile` supplies chat template, stop tokens, tool-call syntax, and Qwen's recommended sampling values. `profiles/qwen4exp.hotlist` (or an embedded `.sluice` hotlist) lists the most used experts for startup preload on the GPU.
- Reasoning effort supports four levels: `xhigh`, `high` (default), `low`, and `off` (same as `--think off`). Set it with `--effort LEVEL` or `effort` in `config.json`.
- Tool calling parses Qwen4's native tool syntax and feeds results back as `tool` turns.
- Standalone `BF16` n-gram table (PLE) rows are read from SSD with `O_DIRECT` (16 reads of 4 KiB per token) on the efficiency cores, with batch read-ahead during long GPU prompts (`SLUICE_PLE_AHEAD=0` disables read-ahead).
- GPU sparse attention runs automatically for contexts past 2,051 tokens (`SLUICE_GPU_SPARSE=0` restricts GPU runs to 2,051 dense tokens).
- MTP drafting runs on the GPU by default at depth 1 (`--draft-max 0` disables it).
- Multimodal vision input (`--mmproj`, `--image`, OpenAI `image_url` data URLs, and Anthropic `image` base64 blocks) supports the `qwen3vl_merger` projector with 2D Vision RoPE, interleaved M-RoPE (`IMRoPE`) decoder positions, and zero-copy embedding handoff to the GPU. On Lunar Lake it encodes images on the Intel NPU 4 by default (`--vision-device auto`) with automatic CPU fallback (`--vision-device cpu`). Drafting is automatically turned off for turns that contain images.

## Sampling defaults

| Mode | temp | top_p | top_k | min_p | presence_penalty |
|---|---|---|---|---|---|
| Thinking (default, preset `thinking`) | 1.0 | 0.95 | 20 | 0 | 0 |
| Not thinking (preset `non-thinking`) | 0.7 | 0.8 | 20 | 0 | 1.5 |

## Speed and archives

- Current Lunar Lake GPU speeds, quality checks, and soak results: [Results](../results.md#qwen4-35b-a3b-gpu-speeds).
- Retired legacy GGUF benchmarks and quality comparisons: [December 2026 GGUF-retirement archive](../history/2026-12-gguf-retire/results.md).
- Detailed bring-up, BF16 kernel tuning, and earlier sparse-attention measurements: [December 2026 archive](../history/2026-12-results/results.md).
