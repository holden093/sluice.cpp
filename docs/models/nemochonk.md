# NemoChonk Nano 95B-A7B Preview

Status: experimental (text only). The architecture descriptor, CPU loader, and Intel Arc 140V GPU kernels are kept in the tree wired to `XE2_*` and are **awaiting `.sluice` quantization**.

Architecture name: `nemochonk`.

## Overview

NemoChonk Nano 95B-A7B Preview (95.2B total, 6.7B active) combines a static 3-stream wide residual, rectangular Gated DeltaNet layers (24 heads, state `[64][128]`, 3 rank-1 Householder updates per token), NoPE multi-query attention (16 query heads, 1 KV head, head size 256) with a token-level sparse attention indexer (top 2,048 cells), and Shortcut Latent MoE layers (512 experts per layer, top 10 routed, latent width 768, non-gated clamped $\text{ReLU}^2$).

Vision (`mmproj`) is out of scope. sluice runs text only.

## Supported weight types and optional drafting

- The loader, CPU path, and GPU kernels accept unquantized floats (`F32`, `F16`, `BF16`) and Xe2-native quantized weights (`XE2_Q8`, `XE2_Q4`, `XE2_Q3`, `XE2_Q2`) with `Q8_0` activations. Legacy quantized GGUF formats are no longer supported.
- Embeddings (`token_embd.weight`) accept `BF16`, `XE2_Q8`, or `XE2_Q4`.
- Optional companion multi-token prediction (MTP) drafting uses `--draft-model <path>` (`draft_model` in `~/.config/sluice/config`) at `--draft-max` 1 to 3. Setting `SLUICE_NC_MTP_GPU=0` keeps the MTP head on the CPU when running on GPU.

## Features supported

- Tekken and `tekken-num3` pre-tokenizer (`src/pretok_tekken.c`).
- Profile `profiles/nemochonk.profile` supplies chat formatting, stop tokens, sampling defaults, and native `[TOOL_CALLS]name[ARGS]{...}` tool-call parsing.
- Token-level sparse attention activates automatically once context exceeds `idx_top_k` (2,048 tokens on the full model).
- Companion MTP drafting supports rollback points and speculative verification.

## Availability

No `.sluice` v1 files for NemoChonk are published yet, so it is not listed in `catalog/models.catalog` or [supported files](supported-files.md). Synthetic CPU and GPU tests verify the architecture loader, forward pass, sparse attention, indexer top-k selection, and MTP drafting on `XE2_*` and float weights.

Superseded measurements taken with retired legacy GGUF files are preserved in [the December 2026 GGUF-retirement archive](../history/2026-12-gguf-retire/results.md#nemochonk-nano-95b-a7b-preview-experimental-retired-gguf-files).
