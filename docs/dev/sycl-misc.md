# SYCL misc kernels and the GPU stub

`kernels_misc.cpp` holds the rest of the device side: rmsnorm and fused quant, the elementwise ops, the conv, the DeltaNet update, rope, routing, combine and Qwen4's hyper-connections. The matrix kernels are in [sycl-kernels.md](sycl-kernels.md), attention in [sycl-attention.md](sycl-attention.md), and the backend that calls these is [gpu-backend.md](gpu-backend.md).

## Norms, elementwise, conv, DeltaNet, rope, routing (kernels_misc)

`kernels_misc.cpp` (Y3a, the `sycl_kernels.h` header): rmsnorm (`sk_rmsnorm`, layouts by row length; `sk_rmsnorm_quant` fused with Q8_0/Q8_K quantization, 256 threads a row, except Q8_0 rows of up to 256 values, which run `rms_wg<16>` (one sub-group a row; includes 128-value rows with `add` or misaligned pointers), and Q8_0 rows of 128 values (the DeltaNet gated norm) which `rms_row128_q8` does with one sub-group a row, 8 values a lane, 4 lanes a block, no local memory (190 -> 22 ms a prompt; `sk_rmsnorm_quant_pick` is the one rule that picks the kernel (row128 only without `add`, aligned, x stride 128), `sk_rmsnorm_quant_last` the kernel the launch switch called (set inside each launcher); the harness case `check_gated_quant` pins both and the CPU-exact bytes, sum and scales); `mul_silu` fuses the gated DeltaNet norm's silu(z)), elementwise ops (`sk_ew` ops 0-4, `sk_ew_ssm`, `sk_ew_quant`), DeltaNet conv fused with silu and the q/k L2 norm (`sk_conv`), the gated DeltaNet update (`sk_gdn`: a sub-group of 16 owns 4 state rows, lane holds 8 contiguous columns; the 4-row strided-column layout spilled (`spill=576` in the IGC dump), the 8- and 16-row contiguous layouts were slow from register pressure, the 8-row strided port of the earlier gdn2 shader is `spill=0` but 10x slower), rope with the F16 KV stores (`sk_rope`), routing (`sk_route`, a sub-group a token) and `sk_combine`.

All share the in-order queue `sk_queue()` of kernels.cpp.

## Hyper-connections (Q4.9a, qwen4exp)

The parts of `model_q4_hc_mix` and `model_q4_hc_combine` (`src/model_qwen4.c`) that are not matrix products; the two products between them are `sk_mm`. The GPU forward uses them since Q4.9e (`q4_hc_mix`, `q4_run` in gpu_sycl.cpp).

- `sk_hc_norm`: the RMS norm of each stream with the stream's own weight, one `sk_rmsnorm` launch a stream (4 launches). Since Q4.10h-a it is the unfused chain: `SLUICE_HC_UNFUSED=1` and a tap on the norm's boundary run it; it is also the comparison of the tests.
- `sk_hc_norm_one` (Q4.10h-a): the same norm in ONE launch for all `hc` streams of all tokens. It is `rms_wg<128, 4, true, 0, 0, 1>`, the kernel `sk_rmsnorm` picks for rows of 2,048 values (a work-group of 128 threads a row, 4 values a thread, compensated float sums), with the stream's weight row `w + (row % hc) * D` (the template argument `HC` = 1): the same reduction, so its result is **bit-equal** to `sk_hc_norm`'s and to the CPU's (`sycl_kernels_hc` checks both, at 1, 13, 63, 64, 97, 256 and 512 tokens).
- `sk_hc_norm_quant` (Q4.10h-a): the same norm with the quantization of its rows fused, as `sk_rmsnorm_quant` makes it (`rms_wg<256, 1, true, 32 | 256, 0, 1>`: a work-group of 256 threads a row; Q8_0 for `T_Q8_0`, Q8_K for any other quantized weight type); `y` is written too. The rows of all streams of a token are one input row of the down matrix (`hc * D` values), and their blocks are laid out as `sk_quant_q8_0` / `sk_quant_q8_k` lay them out for that row, so the quantized input equals the CPU's value for value and scale for scale. The float norm of this kernel is bit-equal to the CPU's too (compensated sums: the other work-group shape gives the same float).
- `sk_hc_combine_norm` (Q4.10h-a): the combine fused in front of the norm of the rows that follow it (`HC` = 2): each row loads `res`, adds `block * (2 * sigmoid(inject))` exactly as `sk_hc_combine` does (the product is rounded, then added), writes the sum back to `res`, and norms it (and quantizes it, `wtype` not 0). The norm covers the rows from `crop` on only: the rows before it are combined by `sk_hc_combine` in a launch of their own (the last layer's FFN block needs the attention block's output of every row, the FFN norm only the output rows). The residual equals `sk_hc_combine`'s (the same float operations); the norm output is the CPU's norm OF THE RESIDUAL THIS KERNEL WROTE, bit for bit.
- `sk_hc_split`: the down product's rows to the bottleneck (`silu(row / hc)`) and the inject logits (`row / hc`); bit-exact with the CPU.
- `sk_hc_gate_mix`: mean over the streams of `xn * sigmoid(gate)`, summed stream by stream as the CPU does.
- `sk_hc_combine`: `res[s] += block * 2 * sigmoid(inject[s])`.

`sk_hc_gate_mix` and `sk_hc_combine` are one thread a value (`exp_acc` for the sigmoid). The fusion has no kernel of its own for the split: `sk_hc_split` stays a launch between the two matrix products (it is small: 260 rows a token; its fusion with the up product's input is Q4.10h-b's business). Their test and the rule for the whole mixer: [sycl-kernels.md](sycl-kernels.md#the-composite-mixer-rule-q49a-qwen4exps-hyper-connections).

## The indexer's keys (Q4.10i, qwen4exp)

The first two parts of `model_idx_prepare` (`src/model_idx.c`), bit-equal to the CPU: the raw keys of a batch and the pooled keys of the blocks it completes. The rule is bit-equality of the F16 keys on the same float input, because the keys feed a top-k (a last-bit difference can flip a block once the sparse selection runs). The GPU forward calls them at the 10 indexer layers (docs/dev/gpu-backend.md).
- `sk_idx_keys(x, w, out, n, n_in, D)`: the raw key `out[t][o]` = F16 of the CPU's `dot_bf16` of weight row `o` (BF16) and the row `t` rounded to BF16 (`f32_to_bf16`, ggml's rounding with its NaN rule). One work-group of 32 work-items for each (t, o): lane `L` adds `w[32 b + L] * x[32 b + L]` for `b = 0, 1, ..` in order (the product of two BF16 values is exact in float, so it does not matter whether the CPU fused it), then `(c1 + c3) + (c2 + c4)` over the four groups of 8 lanes (`c1` = lanes 0 to 7, ...), then `hsum8`: `r[k] = v[k + 4] + v[k]` for `k < 4`, `(r0 + r2) + (r1 + r3)`; the F16 store rounds to nearest even. `n_in` must be a multiple of 32. The XMX and SIMT BF16 matrix kernels sum in another order and are not used for these keys.
- `sk_idx_pool(raw, pool, wn, rope, b0, nb, D, C, n_rot, eps)`: the pooled key of each block `b0 .. b0 + nb - 1`, one work-group of `D` (at most 256) work-items a block: the block's `C` raw keys (F16) summed in order `j = 0..C-1` in float and scaled by `1 / C`; the norm with `wn`: the CPU sums the float squares in **double**, in order, so one work-item does that sum in double (the GPU has double: 128 adds a block, nothing next to the rest), then `scale = 1.0f / sqrtf((float)(sum / D) + eps)` (correctly rounded square root and division, the build's `-foffload-fp32-prec-*`), `y = (x * scale) * w`; the rotation of the first `n_rot` values with the row `rope[b - b0]` of the host's `model_rope_table` for position `b * C`, pairs `(i, i + n_rot / 2)`; F16 stores. The contraction: the disassembly of the gcc build (`model_idx.c.o`, `pool_block` with `rope_at` inlined) fuses the rope as `lo = fma(x0, c, -(x1 * s))` and `hi = fma(x0, s, x1 * c)`, with the other product rounded first; the kernel writes exactly that with `sycl::fma`. Nothing else in `pool_block` or `rms_norm_mul` is fused (the double sums are plain `vaddsd`); `dot_bf16`'s `vfmadd231ps` adds an exact product, so it equals the separate multiply and add. The test is R9 of `sycl_q4fwd_*` (docs/dev/testing.md), with a mutant for each of the rules above.

## The n-gram layer's GPU part (Q4.10n, qwen4exp)

The residual part of `q4_ple` (`src/model_qwen4.c`; the split with its file:line is in [gpu-backend.md](gpu-backend.md)), after the key and value products (`sk_mm` on the BF16 `ple_key` and `ple_value`) of the rows the E-core worker fetched:

- `sk_ple_gate(key, res, value, wk, wq, wc, z, out, n, hc, D, eps)`: one work-group of 256 threads a row (token, stream), 8 values a thread (D a multiple of 256 up to 2,048): the grouped RMS norms of the key row (weight `ple_norm_key[s]`) and of the residual row (`ple_norm_query[s]`), their dot product over `sqrt(D)`, `z = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))` (`sigmoid_acc`), the gated value `value[t] * z` and its norm (`ple_norm_conv[s]`), written to `out` (which may be the key's own memory: the key row is read first) and `z` to `z[t][s]`. The sums (sum of squares, dot) are float over the work-group; the CPU sums in double: the kernel rule 1e-5 holds (measured 4e-7 to 9e-7).
- `sk_ple_conv(res, norm, value, z, hist, w, n, hc, D, K, dil, H, bf16)`: one thread a channel `c = s * D + i` (adjacent threads, adjacent channels, so the reads of the `[n][hc * D]` rows coalesce), over the tokens in order: the dilated depthwise causal convolution `sum_k w[c][k] * x(t + k * dil)` with `x(j)` the history `hist[c][j]` for `j < H` else the normalised row (`H = (K - 1) * dil`; the kernel refuses another history length), the inputs rounded to BF16 first when the weights are BF16 (the CPU rounds the whole padded row), then `res[t][c] += value[t][i] * z[t][s] + silu(conv)` (`silu_poly`, the CPU's `vec_silu`); the history is then advanced in place to the last H values of the padded row (the source index is always ahead of the destination). Bit-exact with the CPU on the CPU's own normalised rows (measured 0 at 512 tokens with BF16 weights).
- `sk_ple_conv_snap(res, norm, value, z, hist, w, n, hc, D, K, dil, H, bf16, snap, n_keep)` (Q4.9f-a): `sk_ple_conv` (which calls it with `n_keep` 0) that first stores the rollback points of the verify decode: `snap[k - 1][c][..]` (`k` = 1..`n_keep`, `n_keep <= n`, layout of `m->ple_snap`: `[n_keep][hc * D][H]`) is the history after undoing `k` tokens, the `H` values at positions `n - k` .. `n - k + H - 1` of the padded row `[hist | norm]`, the raw normalised values (not BF16-rounded: the CPU copies its float `pad` row), read before the history is advanced in place. Only values move: the rollback points equal the CPU's to the bit (`sycl_q4snap`). Without it, `ple_restore` would restore memory the GPU never wrote. qwen4exp's Gated DeltaNet layer uses `sk_conv_snap` and `sk_gdn_snap` as qwen35moe's does.

Tests: `tests/test_sycl_ple.cpp` (`sycl_ple_q4`, `sycl_ple_antirez`; [testing.md](testing.md)).

## Harness and mutations (check_y3a)

Harness cases for every kernel and layout in `check_y3a` (`SYCL_CHECK_Y3A_ONLY=1` skips Y1/Y2, `SYCL_CHECK_CASE=text` filters by kernel name); time with `tools/sycl/y3a_clock_timing.py` (per clock state), mutate with `tools/sycl/y3a_mutate.py`.

## NemoChonk elementwise, residual, routing, and GDP kernels (`kernels_nemochonk.cpp`)

`src/sycl/kernels_nemochonk.cpp` (header `src/sycl/kernels_nemochonk.h`) implements the non-attention device kernels for NemoChonk (`nemochonk`), sharing `sk_queue()`, `sk_enter`/`sk_guard`, compensated float sums, `exp_acc`, `exp_poly`, `silu_poly`, `sigmoid_acc`, and bit-exact Q8_0 / Q8_K quantization (with `T_MXFP4` paired to Q8_0, float types skipping quantization):

- `sk_nc_hc_read_norm`: weighted 3-stream residual read + RMSNorm (`E <= 3072`) + optional fused Q8_0/Q8_K quant.
- `sk_nc_hc_write`: in-place 3-stream `mix[3][3]` + `w_write[3] * update`.
- `sk_nc_layernorm`: LayerNorm with weight and bias (`dim <= 3072`, compensated mean/variance, in-place allowed) + optional fused quant.
- `sk_nc_relu_sqr_clamp` / `sk_nc_relu_sqr_clamp_quant`: non-gated `(max(0, limit * tanh(x / limit)))^2` + optional fused Q8_0/Q8_K quant (zero SLM, 256-value blocks).
- `sk_nc_route`: sigmoid top-K router (`n_expert <= 512`, `K <= 16`, one 16-lane sub-group per token, lowest ID breaks ties, score- or logit-space bias, unbiased gather, optional renorm + scale).
- `sk_nc_combine_norm`: latent weighted combine + RMSNorm (`d_lat <= 3072`) + optional fused quant.
- `sk_nc_eh_concat`: MTP `concat(RMSNorm(e, enorm), RMSNorm(h, hnorm))` + optional `sk_quant_q8_0`/`sk_quant_q8_k`.
- `sk_nc_gdp_conv_silu_l2`, `sk_nc_gdp_decay`, `sk_nc_gdp_update`, `sk_nc_gdp_gate_norm`: rectangular `[h][v][d]` (`d = 128`, `v = 64`) 3-step rank-1 Gated DeltaNet pipeline (decay on step 0 only, query read after step `r - 1` only, rollback snapshots into `conv_snap` / `dn_snap`, per-head unweighted RMSNorm * `ssm_norm` + optional fused quant).

Functional test: `tests/test_sycl_nc_kernels.cpp` (`sycl_nc_kernels`, runs on OpenCL CPU in JIT builds and skips 77 on AOT builds without a GPU).

## GPU stub for CPU-only builds

`gpu_stub.c` is the GPU backend of a CPU-only build (`-DSLUICE_SYCL=OFF`; the GPU falls back to the CPU with a stderr line); a SYCL build uses `gpu_sycl.cpp` instead.

The SYCL backend it replaces is [gpu-backend.md](gpu-backend.md).
