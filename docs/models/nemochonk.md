# NemoChonk Nano 95B-A7B Preview

Status: experimental (text only; CPU path verified against llama.cpp on a tiny model; GPU kernels and backend compiled ahead of time for Lunar Lake and checked on an OpenCL CPU device, awaiting final laptop GPU testing and real-file benchmarks).

Architecture name in GGUF: `nemochonk`.

## Overview

NemoChonk Nano 95B-A7B Preview (95.2B total, 6.7B active) combines a static 3-stream wide residual, rectangular Gated DeltaNet layers (24 heads, state `[64][128]`, 3 rank-1 Householder updates per token), NoPE multi-query attention (16 query heads, 1 KV head, head size 256) with a token-level sparse attention indexer (top 2,048 cells), and Shortcut Latent MoE layers (512 experts per layer, top 10 routed, latent width 768, non-gated clamped $\text{ReLU}^2$).

Vision (`mmproj`) is out of scope; sluice runs text only.

## Supported builds and optional drafting

- All five GSQ-RCO quantization builds (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`) are supported in the loader, CPU path, and GPU kernel set (covering `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, and `IQ1_S`).
- Optional companion multi-token prediction (MTP) drafting uses `--draft-model <path>` (`draft_model` in `~/.config/sluice/config`) with an `MXFP4` routed-expert draft file (for example, `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`) at `--draft-max` 1 to 3. Setting `SLUICE_NC_MTP_GPU=0` keeps the MTP head on the CPU when running on GPU.

## Features supported

- Tekken and `tekken-num3` pre-tokenizer (`src/pretok_tekken.c`).
- Profile `profiles/nemochonk.profile` supplies chat formatting, stop tokens, sampling defaults, and native `[TOOL_CALLS]name[ARGS]{...}` tool-call parsing.
- Token-level sparse attention activates automatically once context exceeds `idx_top_k` (2,048 tokens on the full model).
- Companion MTP drafting supports rollback points and speculative verification matching undrafted decode bit-for-bit on the tiny test models.

## Current verification status

- Not yet added to [supported files](supported-files.md) with pinned checksums until real-file laptop GPU verification completes.
- No measured full-size throughput or quality numbers exist in [Results](../results.md) yet.
