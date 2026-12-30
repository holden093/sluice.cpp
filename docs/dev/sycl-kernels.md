# SYCL kernels

**Kernels.** The `.sluice` v1 engine executes four symmetric `XE2_*` weight formats (`XE2_Q8` = 101, `XE2_Q4` = 102, `XE2_Q3` = 103, `XE2_Q2` = 104) plus `BF16`, `F16`, and `F32`, using a single activation quantization format (`Q8_0`, 32-element blocks). Quantized matrix kernels live in `src/sycl/kernels_xe2.cpp`; `src/sycl/kernels.cpp` provides queue management, `sk_quant_q8_0`, `F32`/`BF16` matrix kernels (including the `mm_bf16_xmx` fallback for `SLUICE_BF16_OWN=0`), and dispatch to `kernels_xe2.cpp`; `src/sycl/kernels_bf16.cpp` provides the default `BF16` GEMM kernels; attention is one flash-style kernel (`kernels_attn.cpp`); the DeltaNet update, rmsnorm, rope, routing, and fused `Q8_0` norm/quant/pack helpers are in `kernels_misc.cpp`. Legacy GGUF block-quant formats (all IQ, K-quant, legacy 4/5-bit, and FP4 weight formats, plus `Q8_0` weights), `HASMIN` / `bsums` / `TWO_SCALE`, dual activation quantization, `SK_PLANAR` / `sk_iq3s_repack`, and the removed source files (`src/quant_iq1s.{c,h}`, `src/sycl/kernels_lowiq.h`, `src/sycl/kernels_moe_gen.{cpp,h,hpp}`, `src/sycl/qdecode.h`, `src/sycl/two_scale.h`) are gone. Attention is in [sycl-attention.md](sycl-attention.md); the misc kernels and the GPU stub are in [sycl-misc.md](sycl-misc.md); the backend that calls these kernels is [gpu-backend.md](gpu-backend.md); current numbers are in [../results.md](../results.md).

## Unified Xe2 SYCL kernels (`src/sycl/kernels_xe2.cpp`, `.h`)

The four `.sluice` v1 formats (`XE2_Q8=101`, `XE2_Q4=102`, `XE2_Q3=103`, `XE2_Q2=104`) share a dedicated SYCL unit compiled ahead-of-time for `intel_gpu_lnl_m` with `-fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Xspirv-translator -spirv-ext=+SPV_KHR_integer_dot_product`.

- **Single activation format:** every `XE2_*` matrix reads `Q8_0` activations (32-element int8 blocks + float32 scale). `src/sycl/kernels_misc.cpp` defines `is_q80_wtype(wtype)` as `gguf_is_xe2(wtype)`, so fused norm/quant/pack kernels emit `Q8_0` once with no secondary quantization pass.
- **Branchless 2's-complement unpacking:** Spec 3.3 / GSQ v2 word unpackers run in registers with zero LUT memory, zero `HASMIN`, and zero `TWO_SCALE`: `XE2_Q8` (`[-128..+127]`), `XE2_Q4` (`[-8..+7]`), `XE2_Q3` (`[-4..+3]`), and `XE2_Q2` (`[-2, -1, 0, +1]`, accepting `u == 0`). Each 32-weight block has a single FP16 scale `d`; device `half_f_norm` normalizes `-0.0` FP16 scales to `+0.0f` to match CPU `xe2_fp16_scale` bit-for-bit.
- **Kernel families (all guarded by `sk_enter` and `sk_guard`/`sk_guard_table`; `dpas` via `8x16x32` int8 `joint_matrix`):**
  - `xe2_mvn<T, R, SGS, SPW, NI>`: single-token `mv` and 2..63 batch-invariant `mvn`. Wide matrices (`n_in >= 1024`) use `r1 sg32` (`R=1, SGS=32, SPW=2`, `NI=1` or `2`) for coalesced DRAM bandwidth and occupancy; narrow matrices (`n_in < 1024`, e.g., `hc_up 8192x256`) use `r2 sg16` (`R=2, SGS=16, SPW=4`, `NI=1, 2, 4`). Because `SGS` depends only on `n_in`, each matrix uses a fixed lane mapping and reduction tree across `n = 1..63` (bit-exact invariance).
  - `xe2_mv_experts<TA, TB, NI, 4>` (`NI = 1, 3`): few-member decode/verify experts (at most `SK_EXP_MV_TILES = 24` tiles of at most `SK_EXP_MV_MEMBERS = 3` members each) matching batch sub-block summation order (`0` bits differing vs `mm_expert`). Supports same-type fusion and work-group-uniform mixed-type fusion for canonical pairs `(XE2_Q2, XE2_Q3)` and `(XE2_Q3, XE2_Q4)` (swapping arguments for `(Q3, Q2)` and `(Q4, Q3)`).
  - `xe2_transpose_scales_q8` + `xe2_decode_weights<T>` + `xe2_mm_pre<TM, TN, WR, WC, UN>`: zero-SLM, zero-barrier pre-decoded dense prefill kernels (`<4, 2, 4, 1, 1>` for `n >= 256` holding `TN` B tiles and streaming A one row-block at a time to stay spill-free; `<2, 2, 4, 2, 4>` for `64 <= n < 256`). For `XE2_Q8` with `n_rows % align_rows == 0`, `xe2_transpose_scales_q8` transposes only the FP16 scales so `p0` is read directly with zero weight copy. Hard memory caps (`64 MiB` `apre`, `16 MiB` `wdpre`) keep huge matrices like `output.weight` on the fallback kernels.
  - `xe2_mm_q8_direct` / `xe2_mm_expert_q8_direct`: direct-load fast path for `XE2_Q8` loading `8x32` int8 directly from the contiguous `quants` plane via `joint_matrix_load` (zero SLM decode pass; tail rows not divisible by 8 stage through a 256-byte per-SG SLM tile; `bj` loads inside the `j` loop to eliminate register spills).
  - `xe2_mm_quant<T, 1, 4, 4, 16, 1>` / `xe2_mm_expert<TA, TB>`: unified `XE2_Q4`/`Q3`/`Q2` `joint_matrix` kernels (1 `dpas` per 32 weights, L1 prefetch of next `KB` tile). `sk_xe2_mm_experts2` fuses same-type gate+up and mixed canonical pairs `(Q2, Q3)`/`(Q3, Q4)` (in either order) into one launch, and packs `Q8_0` inputs once for any other mixed pair.
- **Input staging and fused expert down input (on by default unless `SLUICE_XE2_NO_FUSE=1`):** `sk_xe2_pack_stage` + `sk_xe2_mm_pk` pack shared `Q8_0` dense block inputs once into dedicated stage scratch (`g_xe2_stage_bp`/`g_xe2_stage_dp`, separate from routed-expert scratch, generation-checked against stale handles). `sk_xe2_ew_quant_pack` + `sk_xe2_mm_experts_pk` reuse `sk_ew_quant_pack_launch` (declared in `src/sycl/sycl_pack.h`, implemented in `kernels_misc.cpp` with `Q8_0` 32-element blocks) to fuse `silu(gate) * up -> Q8_0 quant -> VNNI pack` for batch routed experts (falling back to `sk_ew_quant(1, ...)` for few-member tiles).
- **Device `dot4` link note:** both `kernels.cpp` and `kernels_xe2.cpp` call `__spirv_SDotKHR` directly on device (compiled with `-Xspirv-translator -spirv-ext=+SPV_KHR_integer_dot_product`) instead of `sycl::ext::oneapi::dot_acc`, whose oneAPI 2026.2 header expands to scalar byte multiplies and emits non-inline definitions that collide across TUs. `kernels_xe2.cpp` avoids including `<sycl/ext/oneapi/dot_product.hpp>`.
- **Control hooks:** `sk_experts_allow_mv(on)` syncs with `sk_xe2_experts_allow_mv(on)` (and `SK_EXP_NOMV=1` forces batch kernels). `sk_mm_reset_scratch()` and `sk_mm_scratch_bytes()` include `sk_xe2_reset_scratch()` and `sk_xe2_scratch_bytes()`.
- **IGC zero-spill audit (`intel_gpu_lnl_m`, `tools/sycl/igc_summary.sh`):** 50 of 50 kernels compile at `numGRF=128 spill=0` with zero warnings and zero `RetryManager` recompiles (including `xe2_mm_pre<4,2,4,1,1>`, `xe2_mm_pre<2,2,4,2,4>`, `xe2_decode_weights<Q8..Q2>`, `xe2_transpose_scales_q8`, `xe2_mvn` `r1 sg32`/`r2 sg16`, and mixed `xe2_mv_experts`/`xe2_mm_expert` for `(Q2,Q3)` and `(Q3,Q4)`).
- **Checks:** `sycl_xe2` (`build/test_sycl_kernels --xe2-only`) verifies bit-exact `Q8_0` input quant, real Qwen4 dense shapes (including `8192 x 260` tail and split-row sub-matrices at `n = 1..512`), bit-exact `1..63` invariance, `<= 1e-5` vs CPU, `mv_experts` vs `mm_expert` bit-exactness, bit-exact fused vs separate `(Q2,Q3)`/`(Q3,Q2)`/`(Q3,Q4)`/`(Q4,Q3)` experts, bit-exact `sk_xe2_pack_stage`+`sk_xe2_mm_pk`, and bit-exact `sk_xe2_ew_quant_pack`+`sk_xe2_mm_experts_pk` (including `n_in = 96`). `sycl_sluice_e2e` (`tests/test_sycl_sluice_e2e.cpp`) builds a synthetic 2-layer `.sluice` v1 model exercising all four `XE2_*` formats plus mixed `Q2+Q3` experts, verifying greedy parity on the default GPU path, strict `<= 1e-5` parity (`8.4e-8`–`1.6e-7`) with `SLUICE_PLE_CPU=1` on `n = 1, 2, 5, 12, 68`, bit-exact GPU rollback, and `payload_sha256` identity in `< 0.5 s`.

## Matrix kernels: `F32`, `BF16`, and dispatch (`src/sycl/kernels.cpp`)

`src/sycl/kernels.cpp` (interface `sycl_kernels.h`) owns:
- the in-order queue `sk_queue()`, async error recording, and `std::set_terminate` backstop;
- `sk_quant_q8_0` (32-element blocks, bit-exact with CPU `src/quant.c`);
- single-token `sk_mv` and batch `sk_mm` / `sk_mm_experts` dispatch: `T_XE2_*` calls route directly to `sk_xe2_mv` / `sk_xe2_mm` / `sk_xe2_mm_experts` / `sk_xe2_mm_experts2`; `T_F32` and `T_BF16` run on `mv_f32_a` (`DEF_BF16 = 0`, `A r1 sg16` layout), `mvn_f32_a` (for `2 <= n < SK_MM_MIN_N = 64`, bit-exact with `sk_mv`), `mm_f32` (for `F32` and `BF16` with `< 8` rows), and for `BF16` with `n >= 64` and `n_rows >= 8` either `src/sycl/kernels_bf16.cpp` (default) or `mm_bf16_xmx<2>` (`SLUICE_BF16_OWN=0`).

`sk_mm_bf16_last()` reports the path taken by the last `BF16` `sk_mm` call (`SK_MMPATH_MV`, `SK_MMPATH_SIMT`, `SK_MMPATH_XMX`, `SK_MMPATH_OWN`; value 4 is reserved/retired).

**The `BF16` single-token layout.** `sk_mv`'s default for `BF16` is `A r1 sg16` (one row per sub-group, 16 lanes over 32-value sub-blocks; `DEF_BF16 = 0`). The three `BF16` layouts yield bit-identical outputs because the lane mapping and reduction tree are unchanged; `mvn_f32_a` uses `MVN_BF16_R = 1` for bit-exact parity across `n = 1..63`. `check_bf16_shapes` in `tests/test_sycl_kernels.cpp` pins the default layout, accuracy (`<= 1e-5` vs CPU), layout bit equality, and `n = 2..63` invariance on wide-exponent `BF16` weights.

**The `BF16` matrix-engine fallback (`SLUICE_BF16_OWN=0`).** For `n >= 64` and `n_rows >= 8`, `SLUICE_BF16_OWN=0` selects `mm_bf16_xmx<2>` (`xmx bf16 8x16x16, 2 row blocks x 4 tiles`; variants 1 and 3 take 1 and 4 row blocks; variant 0 is the SIMT kernel `mm_f32<true>`). Inputs are rounded to `BF16` via `bf_round` (round to nearest even, matching CPU `quant_input`) and packed into `[tile][16-member block][k / 2][member][2]` (VNNI B layout). Weights are read directly as A (`8x16` tiles) with FP32 accumulators read via `get_wi_data` only after the last `joint_matrix_mad` (see the compiler caveat in [sycl-attention.md](sycl-attention.md)). The last row block shifts back to end at `n_rows` when not divisible by 8. Because products of two `BF16` values are exact in FP32, outputs match the CPU within `~5e-7` to `1.5e-6` (limit `1e-5`).

## Own `BF16` batch kernels (`src/sycl/kernels_bf16.cpp`, default)

Unless `SLUICE_BF16_OWN` is exactly `0` (read per call by `sk_bf16_own_on`; unset, empty, `1`, or any other value leaves them on), `sk_mm` routes `BF16` products with `n >= 64` and `n_rows >= 8` to `src/sycl/kernels_bf16.cpp` (`SK_MMPATH_OWN`). Products using the packed-input stage (`SLUICE_PACK_ONCE=1`) keep `mm_bf16_xmx` via `sk_mm_bf16_pk`. (Pre-`.sluice` v1 comparisons against oneMKL are archived in `docs/history/2026-12-results/results.md`; sluice does not use oneMKL.)

| # | Configuration | What it does | zeInfo (`icpx` 2026.2.1, `intel_gpu_lnl_m`) |
|---|---|---|---|
| 0 | `direct 2x4` | 16 rows × 64 inputs per sub-group, 128 GRF | 128 GRF |
| 1 | `direct 4x4 grf256` | 32 rows × 64 inputs, 256 GRF | 256 GRF |
| 2 | `direct 2x8 grf256` | 16 rows × 128 inputs | 256 GRF, 1024 B private memory |
| 3 | `direct 4x4 grf256 prefetch` | config 1 with next-16-weight prefetch | 256 GRF |
| 4, 5 | `slm 4x4 w4 kb64` / `kb128` `grf256` | 4 sub-groups share double-buffered input blocks in SLM | 256 GRF, 1024 B private memory |
| 6, 7 | `splitk4` / `splitk8` `4x4 grf256` | config 1 across 4 or 8 K-slices, then reduction | 256 GRF (reduction 128 GRF) |
| 8 | `e3 4x4 grf256` | config 1 tile/loop; 2 KiB SLM staging for coalesced row writes (`float2` when 8-byte aligned); bit-equal to config 1 | 256 GRF, no private memory |
| 9 | `e5 swapped 4x4 grf256` | swapped operands (A = `BF16`-rounded inputs, B = `col_major` weights), 32 inputs × 64 rows, zero SLM, zero barrier; uses block store when `e5_block_ok` allows, else per-lane store; falls back to config 8 if `< 16` rows or `< 8` inputs | 256 GRF, no private memory |
| 10 | `e5 swapped lane 4x4 grf256` | E5 with per-lane store always (test/bench only) | 256 GRF, no private memory |

- **Pick rule (`skbf::pick`):** reads weight shape only (never `n`): `<= 64` rows → `splitk8` (6); `n_in >= 4096 && n_rows <= 512` → `splitk4` (7); `n_in <= 256` → E5 (9); otherwise → E3 (8).
- **E5 store rule (`e5_block_ok`, `sk_bf16_own_e5_block`):** on this device a strided row-major `joint_matrix_store` of an `8x16` float tile to global memory is silently wrong unless the stride in floats is a multiple of 4 and every tile base is at most `(stride - 16)` floats past a 64-byte boundary. The host validates `(n_rows, y)` against the verified stride table and falls back to the per-lane store for unverified strides/alignments. Unaligned `y` (not 4-byte aligned) stops the process.
- **Scratch reservation (`sk_bf16_own_reserve`):** at `gpu_create` (when `sk_bf16_own_on()`), `own_bf16_reserve` computes the maximum pack (`ceil(n / 64) * 4 * n_in * 32`) and split-K partial (`parts * n * n_rows * 4`) sizes over all model matrices (plus MTP head and `eh_proj` at `hc * nb` when enabled) up to `nb = min(-b, -c)`. Each block (`g_pack`, `g_part`) is allocated once at the first own product and never resized; an out-of-bounds request stops with an error. E5 reuses `g_pack` for its row-major `BF16`-rounded inputs via `sk_bf16_round_into` (`kernels_pack.cpp`). Every launch checks `bp` (and `part` for split-K) via `sk_guard` before launch. `sk_bf16_own_reset` (called by `sk_mm_reset_scratch`) frees both blocks and clears the reservation.
- **Tests:** `sycl_bf16` (`tests/test_sycl_bf16.cpp`), `sycl_bf16_over`, `sycl_bf16_over_part`, and `bf16_own_bench` ([tools.md](tools.md#bf16_own_bench)).

## The composite mixer rule (Q4.9a, qwen4exp's hyper-connections)

`sycl_kernels_hc` (`tests/test_sycl_hc.cpp`) judges the hyper-connection mixer (norm, down matrix, `1/hc` and SiLU, up matrix, gated mean; [sycl-misc.md](sycl-misc.md#hyper-connections-q49a-qwen4exp)):

1. Each kernel and matrix product on the CPU's own input at 1 to 512 tokens: kernel rule (`<= 1e-5` relative to the largest value; bit equality where the CPU result is exact), with `Q8_0` quantized inputs matching the CPU bit-for-bit. The fused kernels (`sk_hc_norm_one`, `sk_hc_norm_quant`, `sk_hc_combine_norm`) follow the same rule.
2. Whole mixer on device when the chain contains activation rounding (`BF16` or `Q8_0`): `2 * floor + 1e-6` at every size, where `floor` is the deviation of the CPU mixer when its down product is replaced by this run's GPU down product.
3. Gate: the GPU down product feeds the floor only if it passed `<= 1e-5` against the CPU down product in the same run; otherwise the check fails (`whole mixer not judged`).
4. Cap: `floor <= 1.5 * recorded + 1e-7` from `tests/hc_floors.txt` (`SLUICE_HC_RECORD=path` records new entries; a floor of 0 is recorded as `1e-9`). Missing or invalid entries fail.
5. A chain without activation rounding (`F32` up matrix): `1e-5`.

## The qwen4exp layer's rule (Q4.9c)

A whole layer is judged in two runs ([testing.md](testing.md)): the forced run feeds each stage the CPU's own input (every stage within `1e-5`, no rounding drift between stages); the free run holds deviations to `1.5 * recorded` from `tests/q4_layer_floors.txt` under an absolute ceiling of `5e-2`, only after the forced run passes.

## Low-bit IQ experts (Q4.12k-b1, checked on the GPU in Q4.12k-b2)

Removed in `.sluice` v1. All legacy low-bit GGUF expert formats, `HASMIN`/`bsums`/`TWO_SCALE`, `SK_PLANAR`, and their helper/kernel files (`src/quant_iq1s.{c,h}`, `src/sycl/kernels_lowiq.h`, `src/sycl/kernels_moe_gen.{cpp,h,hpp}`, `src/sycl/qdecode.h`, `src/sycl/two_scale.h`, `tests/check_two_scale.sh`, `tests/test_qdecode.c`, `tests/test_sycl_moegen.cpp`, `tests/test_lowiq_cpu_dev.cpp`, `tools/sycl/moe_gen_bench.cpp`) were deleted and replaced by the unified zero-LUT `XE2_*` kernels in `src/sycl/kernels_xe2.cpp` (above).

### Which kernel runs a routed expert

"Prompt" and "decode" share the same two calls (`experts_gate_up`, `experts_down` in `gpu_sycl.cpp`). A call of at most `SK_EXP_MV_TILES = 24` tiles of at most `SK_EXP_MV_MEMBERS = 3` members takes the few-member kernel (`xe2_mv_experts`, bit-identical to batch `mm_expert`); a larger call is a prompt call.

| Routed-expert type | GPU start (`expert_refusal`) | Prompt | Decode / verify (<= 3 members/tile) |
|---|---|---|---|
| `XE2_Q8` (101) | accepted (3-part gated & 2-part non-gated) | `xe2_mm_q8_direct` / `xe2_mm_expert_q8_direct` (direct `joint_matrix_load`) | `xe2_mv_experts` |
| `XE2_Q4` (102), `XE2_Q3` (103), `XE2_Q2` (104) | accepted (3-part gated & 2-part non-gated; mixed canonical pairs `(Q2,Q3)` / `(Q3,Q4)` fused) | `xe2_mm_expert` (plus `sk_xe2_ew_quant_pack` + `sk_xe2_mm_experts_pk` for down) | `xe2_mv_experts` |
| `BF16`, `F32` | accepted for 2-part non-gated MoE (`nemochonk`, `gate == UINT32_MAX`); refused for 3-part gated MoE | `sk_mm_experts` | `sk_mm_experts` (or `sk_mv` on OpenCL CPU test device) |
| Legacy GGUF block-quant types, `F16` | refused (`--cpu` only for `F16` if accepted by arch; legacy GGUF block-quants refused at load) | none | none |

## Packed inputs (Q4.10k-d-draft)

`src/sycl/sycl_pack.h` and `src/sycl/kernels_pack.cpp` were slimmed in `.sluice` v1 to keep:
- the `BF16` packed input stage (`sk_bf16_pack_stage`, `sk_bf16_pack_into`, `sk_mm_bf16_pk`, `sk_mm_bf16_pk2`, `sk_bf16_pk_ok`) used when `SLUICE_PACK_ONCE=1` with the `SLUICE_BF16_OWN=0` matrix-engine fallback (lifetime: valid until the next `sk_bf16_pack_stage`; stale handles abort);
- `sk_bf16_round_into`, reused by `kernels_bf16.cpp` for E5's row-major `BF16`-rounded inputs;
- the `sk_ew_quant_pack_launch` declaration in `sycl_pack.h` (implemented in `src/sycl/kernels_misc.cpp` for `Q8_0` 32-element blocks only, `xs` unused/null), reused by `kernels_xe2.cpp`.

For `.sluice` v1 `XE2_*` models, the equivalent `Q8_0` staging and fusion are **on by default** (disable with `SLUICE_XE2_NO_FUSE=1`):
- `sk_xe2_pack_stage` + `sk_xe2_mm_pk` pack shared `Q8_0` dense block inputs once per block (when 2+ `XE2_*` matrices share `n_in` at `n >= 64`);
- `sk_xe2_ew_quant_pack` + `sk_xe2_mm_experts_pk` fuse `silu(gate) * up -> Q8_0 quant -> VNNI pack` for batch routed experts' down projection (falling back to `sk_ew_quant(1, ...)` for few-member tiles).

Checks: `sycl_pack` and `sycl_pack_stale` (`tests/test_sycl_pack.cpp`) for the `BF16` stage, and `sycl_xe2` (`tests/test_sycl_kernels.cpp --xe2-only`) for the `XE2_*` stage and fused expert input.

## The long-prompt kernels (LP-B0, B12)

`kernels_lp.hpp` (the kernels as functions of a `sycl::queue`), `kernels_lp.cpp`/`.h` (the C entry points `sk_lp_*` on `sk_queue()`), `lp_sparse.cpp`/`.h` (the host sequence of one layer, [gpu-backend.md](gpu-backend.md)): `lp_idx_rope` (the NEOX rotation of the indexer's query heads by the token's table), the block scores `sum over heads of max(q . pooled, 0) / sqrt(128)` in two kernels, `idx_score_mx` (`sk_lp_idx_score_mx`, the default, on the matrix engine: below) and the plain `lp_idx_score` (`sk_lp_idx_score`, its reference, with `SLUICE_LP_SCORE_MX=0`), `lp_idx_topk` (a work-group a token: 2-read SLM fast path for `K <= 512` with 4-pass 8-bit MSD radix fallback; ties by block id, picks ascending; [sycl-attention.md](sycl-attention.md#list-mode-lp-b12)), `lp_idx_cells`, the flash list attention of `kernels_lp_flash.hpp` (`sk_lp_attn_flash`, the one in use: [sycl-attention.md](sycl-attention.md#list-mode-lp-b12)) and `lp_attn_list` (its plain reference; head dim 256, `heads = 8 * kv_heads`, K `[kh][n_ctx][256]` and V `[kh][8][n_ctx][32]` as `sk_attn` reads them). Compiled with the flags of `kernels_misc.cpp` (`-fp-model=precise`, precise division and sqrt; `exp_acc` is the bit-identical copy). **Spills (`tools/sycl/igc_summary.sh` on an AOT link with `IGC_ShaderDumpEnable=1`, `intel_gpu_lnl_m`):** every plain kernel compiles at 128 GRF, spill 0, no dpas, and no per-thread memory buffer; `idx_score_mx` and `sk_lp_attn_flash` use the matrix engine and 256 GRF, spill 0. The checks are `tests/test_sycl_lp.cpp` (`lp_sparse`, on the Level Zero GPU when there is one, else on the OpenCL CPU device; [testing.md](testing.md#the-sparse-path-on-the-opencl-cpu-device-lp-b12)).

**The block scores on the matrix engine (`idx_score_mx`, in `kernels_lp.cpp`).** The pooled keys are the A operand (half, 16 blocks × 16 values, loaded in place from the KV state, row stride 128), the query heads the columns of the B operand (half, 16 × 16, packed): 4 tokens × 4 heads fill the 16 columns, the only B width the device takes for halves; the accumulator is a 16 × 16 float.
- **Precision.** The keys are exact F16. A query value is multiplied by 64 and split into `hi = (half)v` and `lo = (half)(v - hi)`, and both are multiplied, so the products carry float precision (values up to 1,023 fit; normed query values are at most 24). The result is divided by 64 (exact), then relu per head, summed in order `0..3`, scaled by `1 / sqrt(128)`, with `-inf` for invisible blocks.
- **The launch.** A work-group (16 sub-groups of 16) owns 16 consecutive tokens (4 column tiles) and 1,024 consecutive blocks. It packs its queries into local memory once; each sub-group walks its tiles of 16 blocks (8 steps of 16 values, loop kept rolled with `nounroll` to avoid a 2,176 B spill).
- **Bounds and batch independence.** Out-of-range tiles are zero-staged so no key `>= nb` or query `>= n` is read. Each score is independent of neighbours (`lp_sparse` checks bit equality across batch/chunk sizes).
- **Measured** (28 December 2026, pre-`.sluice` v1 Qwen4 run, `-c 131072 --cache-mib 10240 --draft-max 0`, `SLUICE_GPU_PROFILE=1`): `lp_idx_score` took 0.134–0.137 s in the 2,048-token batch at 124,928 tokens vs 3.20–3.23 s with the plain kernel. A whole warm 128,559-token prompt with default drafting rose from 276 to 367 tok/s ([results.md](../results.md)).
- **Compiled** for `intel_gpu_lnl_m`: 256 GRF, 0 spills, 52 KiB local memory per work-group. Dual `Xmx` / `Emu` policies.

## Batch size and bits (measured at M1+2)

For `.sluice` v1 `XE2_*`, `BF16`, and `F32` models, every kernel path below `SK_MM_MIN_N = 64` rows is designed to be bit-exact with `n = 1`:
- `xe2_mvn` fixes its sub-group size (`sg32` for `n_in >= 1024`, `sg16` for `n_in < 1024`) by `n_in` only, never by `n`, so dense `XE2_*` outputs match bit-for-bit across `n = 1..63`.
- `xe2_mv_experts` accumulates in the same sub-block order as `xe2_mm_expert` (and `xe2_mm_expert_q8_direct`), so routed-expert outputs match bit-for-bit between decode (`n = 1`), verify batches (`n = 2..3`), and batch tiles (`n >= 4` / `n >= 64`).
- `mvn_f32_a` uses the same lane mapping and reduction tree as `mv_f32_a` across `n = 1..63` for `F32` and `BF16`.
- At `n >= 64`, dense matrix products switch to `joint_matrix` (`xe2_mm_pre`, `xe2_mm_q8_direct`, `xe2_mm_quant`, `kernels_bf16.cpp`, or `mm_bf16_xmx`), which sum in a different order and can shift rounding boundaries.

(In the archived pre-`.sluice` v1 M1+2 runs, some legacy GGUF formats differed from `n = 1` starting at chunk size 4 because their few-member kernel did not match their prompt kernel's summation order; `XE2_*` eliminates that mismatch.)

## Device math rules

Device math: `exp_poly` is a bit-exact port of `v_exp` (silu, softmax), `exp_acc` a port within 1 ulp of `expf` (sigmoid, softplus, DeltaNet decay); never `sycl::native::exp`, and `1.0f / sycl::sqrt(x)`, not rsqrt.

Sums of squares use compensated float sums: the scale is within 1 ulp of the CPU's double-sum one by construction, measured bit-exact on tested shapes (rmsnorm, fused `Q8_0` quantized bytes, L2 norm). Which exp each call site uses is pinned by bit-exact cases on inputs where `exp_acc` and `exp_poly` differ (`sk_exp_ports`, test-only).

## Spills and the IGC dump

A `joint_matrix` accumulator array indexed by a run-time count lands in private memory (9–10x slower): unroll over the compile-time bound and predicate.

The AOT log may print no line at all for a kernel that spills (or only `RetryManager`); read the JIT IGC dump (`SLUICE_SYCL_TARGET=` empty, `NEO_CACHE_PERSISTENT=0 IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=dir`, then `tools/sycl/igc_summary.sh dir mm_`) for the final spill size.

## Clocks and timing

Time matrix kernels on the Arc 140V GPU with `tools/sycl/y2_clock_timing.py` (samples `act_freq`/`throttle/reasons`) and report per clock state, since PL1 throttling (~3–5 min sustained GPU load) lowers clock speed and core-bound throughput.

## Kernel check harness (`sycl_kernels`, `sycl_xe2`, `sycl_sluice_e2e`)

- `sycl_xe2` (`build/test_sycl_kernels --xe2-only`): model-free/synthetic verification of all four `XE2_*` formats (`Q8_0` input quant, dense shapes, `1..63` invariance, `mv_experts` vs `mm_expert`, mixed `(Q2,Q3)`/`(Q3,Q4)` fusion, input staging, fused expert down input).
- `sycl_sluice_e2e` (`tests/test_sycl_sluice_e2e.cpp`): synthetic 2-layer `.sluice` v1 end-to-end GPU test (all four `XE2_*` formats + mixed `Q2+Q3` experts, greedy parity, `SLUICE_PLE_CPU=1` strict `<= 1e-5` parity, rollback, `payload_sha256`).
- `sycl_kernels` (`tests/test_sycl_kernels.cpp`): supports `SYCL_CHECK_TIME=1`, `SYCL_CHECK_NMAX=n`, `SYCL_CHECK_CASE=text`, `SYCL_CHECK_VERBOSE=1`, and real-layer fixtures (`SYCL_LAYER_DUMP`, `SYCL_LAYER_IL`, `SYCL_LAYER_N`, `SYCL_LAYER_ALL=1`, `SYCL_LAYER_VARIANT=k`).

The whole-forward comparison of the GPU path against the CPU (`sycl_gpu`) is documented in [testing.md](testing.md).
