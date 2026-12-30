# NemoChonk Nano 95B-A7B Preview

Status: experimental (text only). The `IQ3_S` trunk and `MXFP4` draft head are verified on both the CPU and the Intel Arc 140V GPU on the target laptop.

Architecture name in GGUF: `nemochonk`.

## Overview

NemoChonk Nano 95B-A7B Preview (95.2B total, 6.7B active) combines a static 3-stream wide residual, rectangular Gated DeltaNet layers (24 heads, state `[64][128]`, 3 rank-1 Householder updates per token), NoPE multi-query attention (16 query heads, 1 KV head, head size 256) with a token-level sparse attention indexer (top 2,048 cells), and Shortcut Latent MoE layers (512 experts per layer, top 10 routed, latent width 768, non-gated clamped $\text{ReLU}^2$).

Vision (`mmproj`) is out of scope. sluice runs text only.

## Supported builds and optional drafting

- All five GSQ-RCO quantization builds (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`) are supported in the loader, CPU path, and GPU kernel set (covering `F32`, `F16`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, and `IQ1_S`).
- Optional companion multi-token prediction (MTP) drafting uses `--draft-model <path>` (`draft_model` in `~/.config/sluice/config`) with an `MXFP4` routed-expert draft file (for example, `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`) at `--draft-max` 1 to 3. Setting `SLUICE_NC_MTP_GPU=0` keeps the MTP head on the CPU when running on GPU.

## Features supported

- Tekken and `tekken-num3` pre-tokenizer (`src/pretok_tekken.c`).
- Profile `profiles/nemochonk.profile` supplies chat formatting, stop tokens, sampling defaults, and native `[TOOL_CALLS]name[ARGS]{...}` tool-call parsing.
- Token-level sparse attention activates automatically once context exceeds `idx_top_k` (2,048 tokens on the full model).
- Companion MTP drafting supports rollback points and speculative verification. On the real `IQ3_S` and `MXFP4` files on the Arc 140V GPU, depth-1 drafting produces byte-identical output compared with undrafted decode.

## Verified files

Both tested files are from the ISTA-DASLab NemoChonk release. They are not yet added to the download catalog in [supported files](supported-files.md).

| File | Size (bytes) | SHA-256 |
|---|---|---|
| `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` | 39,965,122,144 | `39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409` |
| `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` | 3,530,486,464 | `4942af977da20f2b75220d138f9bbbf43196831cc9ce42111c9b803b9dc879fd` |

## Current verification status

Measured on 30 December 2026 on the Intel Core Ultra 7 258V laptop with Arc 140V GPU (single runs per case, greedy sampling, `-c 4096 -b 512`):

- GPU kernel check passed on Arc 140V with max absolute error `9.537e-07`, including sparse attention (`mqa16 sparse`) and indexer top-k selection (`dsa_topk`, exact).
- Short prompt (9 tokens, 24 generated, `--cache-mib 8192`, cold): CPU ran at 3.77 tok/s prompt and 4.63 tok/s generation (`13.34 GiB` peak RSS). Arc 140V GPU ran at 5.44 tok/s prompt and 6.30 tok/s generation (`14.09 GiB` peak RSS). Even with `--cache-mib 8192`, NemoChonk locks `10.48 GiB` of expert cache because each pool holds at least one layer.
- Chat prompt with `MXFP4` MTP drafting (`--cache-mib 10240`, `--draft-max 1`, 25 prompt tokens):
  - Cold (32 generated tokens): undrafted ran at 6.22 tok/s prompt and 7.80 tok/s generation (`15.27 GiB` peak RSS). With MTP drafting, it ran at 6.42 tok/s prompt and 8.86 tok/s generation (`17.10 GiB` peak RSS, 87.5% acceptance, 14 of 16 accepted). Output matched byte for byte.
  - Warm (`--warm-tokens 32`, 48 generated tokens): undrafted ran at 36.51 tok/s prompt and 7.85 tok/s generation (`15.27 GiB` peak RSS). With MTP drafting, it ran at 34.09 tok/s prompt and 9.60 tok/s generation (`17.10 GiB` peak RSS, 80.8% acceptance, 21 of 26 accepted, +22.3% decode speed). Output matched byte for byte.
- Token-level sparse attention on GPU (2,201 prompt tokens, past the 2,048-token limit, 8 generated, `--cache-mib 8192`): finished cleanly at 129.03 tok/s prompt and 7.26 tok/s generation (`14.12 GiB` peak RSS).
- CPU versus GPU parity on the 9-token prompt: routed expert sets matched exactly across all 10 tokens in layers 0, 1, and 2. Layer 3 token 6 flipped one near-tie expert (`10` versus `207`), which caused step-0 logits to reach cosine `0.99853362` (max abs `0.615357`). Top-1 tokens matched on steps 0 through 8 and diverged at step 9.
- A concise summary also lives in [Results](../results.md). Other quantization builds (`IQ3_XXS` through `IQ2_XXS`) and a full-size reference comparison against llama.cpp are not yet run on the laptop GPU.
