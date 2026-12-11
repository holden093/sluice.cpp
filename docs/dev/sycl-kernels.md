# SYCL kernels

**Kernels.** Batches of 64 tokens or more use `joint_matrix` int8 matrix kernels (`src/sycl/kernels.cpp`); routed experts of a few tokens use a few-member kernel; attention is one flash-style kernel (`kernels_attn.cpp`); the DeltaNet update, rmsnorm, rope and routing are in `kernels_misc.cpp`. The detailed notes behind that lead: the matrix kernels (sk_mv, sk_mm, the routed experts, mv_experts, planar IQ3_S), device math rules, spills and the IGC dump, clocks and timing, and the kernel check harness. Attention is in [sycl-attention.md](sycl-attention.md); the misc kernels and the GPU stub are in [sycl-misc.md](sycl-misc.md); the backend that calls these kernels is [gpu-backend.md](gpu-backend.md); the measurements cited here are in [../results.md](../results.md).

## Matrix kernels: single-token, dense, experts

`kernels.cpp` (interface `sycl_kernels.h`, Y1, Y2): input quantization to Q8_K/Q8_0 (bit-exact with the CPU), single-token matrix-vector kernels for F32, Q8_0, IQ3_S, IQ4_XS, Q6_K, in several layouts (`sk_mv_variant`; the default is the fastest measured), and batch kernels `sk_mm` (dense) and `sk_mm_experts` (routed-expert tiles of up to `SK_TILE` = 64 members, `in_idx`/`out_idx`/per-group weight table) with `joint_matrix` int8 8x16x32, one matrix step per 32-value sub-block, the s32 tile scaled before it joins the float accumulator (same math as the earlier cooperative-matrix shader, only the float summation order differs; Q6_K runs two steps for its two 16-value scales; F32 is a register-tiled SIMT kernel).

Each call first packs the quantized inputs into the matrix unit's layout (`pack_inputs`); large dense batches (`mm_pick`) decode the weights to int8 in a pass (`decode_weights`, rows padded to 32 by `pre_rows_pad`, asserted in `mm_run`) and run `mm_pre` (no local memory, no barriers), small ones and all routed experts below 256 members a group (sluice's real batches: about 41 members an expert, median 12) run the fused kernel `mm_quant` (decode into per-sub-group local memory; the expert configuration is 16 sub-groups with next-stage B prefetch and row-wise decode, all live blocks' B loads issued before use); below `SK_MM_MIN_N` = 64 inputs `sk_mm` gives every row exactly the result of `sk_mv` (one input: `sk_mv`; 2-63: `mvn_quant` / `mvn_f32_a`, the default `sk_mv` layouts, one launch, inputs in chunks of 2 or 4 per sub-group), and `sk_attn` runs each token of a batch of 2-63 as a single-token call: a token's result does not depend on how the tokens were chunked (tests: `sycl_kernels` invariance cases, `sycl_gpu` T4; the joint_matrix kernels sum in another order, which broke `cli`).

The Q6_K output head runs `sk_mv` "r4 sg16" (`DEF_Q6_K = 2`): the same lane mapping as "r1 sg16", so the same logit bits, 4 rows a sub-group.

The small-batch dense path (`mvn_quant` / `mvn_f32_a`, 2-63 inputs) keeps `sk_mv`'s per-row order with one launch and 4 rows (F32: 2) a sub-group; Q8_0 needs 4 rows and 2 inputs, 4 inputs spill at SIMD32 (check the JIT IGC dump with `tools/sycl/igc_summary.sh` after a change; the AOT build log can print nothing for a kernel that spills); a dense IQ3_S matrix runs `sk_mv` per input.

## Few-member expert kernel (mv_experts, Y5d)

**Few-member expert kernel (Y5d, `mv_experts<T, NI, R>`):** `sk_mm_experts` / `sk_mm_experts2` launch it instead of the `joint_matrix` kernels (and without their `pack_inputs` launch) when the call has at most `SK_EXP_MV_TILES` = 24 tiles of at most `SK_EXP_MV_MEMBERS` = 3 members each (the decode: 8 tiles of 1; a verify of up to 3 tokens) and the type is IQ3_S, IQ4_XS or Q6_K; IQ3_S with a tile of several members keeps the `joint_matrix` kernel (measured slower there).

A sub-group of 16 takes `MVX_ROWS` = 4 rows: lane j decodes sub-block 16c + j of each row (consecutive lanes read consecutive bytes), the terms `(d_w * d_x)` and the int dot go to local memory, and lane r adds row r's 16 terms into one float accumulator in sub-block order with `acc = acc + (d_w * d_x) * float(int)`.

**That is mm_expert's order, not `sk_mv`'s** (`sk_mv` sums lane-strided partial sums and reduces: 242-431 of 512 rows of a gate matrix differ from it), because the routed experts have always summed sub-block by sub-block, for 1 member and for 64; the decode's output is byte-identical to the base only in that order, so keep it, and keep the expression's shape (a different FMA contraction changes bits).

Decode helpers: IQ3_S signs by a multiply into a byte mask (`decode_x`, magnitudes are odd and nonzero so the two's-complement +1 does not carry), IQ4_XS values through a 256-entry u16 table in local memory (`k4`; the plain `decode` is ALU-bound at 25-45 GB/s, this one reads the weights at 80-100 GB/s).

`sk_experts_last()` says which family the last expert call launched, `sk_experts_allow_mv(0)` (or `SK_EXP_NOMV=1`) forces the old kernels.

Test: `SYCL_CHECK_Y5D_ONLY=1` runs only `check_y5d` (bit-identical to mm_expert on real layers 0/34/39 for 1-3 tokens, controls for 8 tokens and 70 members, `SYCL_CHECK_TIME=1` times it); `sycl_gpu` T13 compares the logits of 32 decodes and four 3-token batches with the kernel on and off; mutations `tools/sycl/y5d_mutate.py`; paired speed runs `tools/sycl/y5d_paired.py` (`y5d_summary.py`, `y5d_profile.py`, `y5d_timing.py`).

**E5.10 scout (no change made).** `SYCL_CHECK_E510_SCOUT=1 build/test_sycl_kernels MODEL` times one decode's gate+up and down launches on copies of real slots (warm: one layer again and again; cold: round 37 layers), the same bytes through dense read kernels (`sk_mv` F32 and Q8_0 slices of the output matrix, cold), size curves, layouts, and a `sk_mv` run on the down matrices; `SCOUT_META=1|2` rewrites (and flushes) the launch metadata before each call. Result: dense kernels read 95 to 102 GB/s cold at 4.5 and 7.2 MB a launch, the experts' kernels 68 (gate+up) and 76 GB/s (down), whatever the layout, the launch metadata or the memory type; warm they are at 87 and 96. Persistent work-groups, an L1 prefetch, the IQ3_S grid in local memory, one serial sum a row, and sub-groups of 32 were tried and none helped (details in [results](../results.md)). The kernels are unchanged.

The output is written as one 32-byte vector store per lane (scalar stores made the K = 512 shapes 2.3x slower).

## Routed experts: mm_expert and gate+up fusion (Y5b)

Routed experts (Y5b): the default expert kernel is `mm_expert<T, 1>` (variant 16, `MM_FUSED_EXPERT_DEF`; the base 1x4 kb4 wg16 design plus a second weight table), and `sk_mm_experts2(type_a, type_b, ...)` runs gate and up in one launch with one `pack_inputs` (the second table in the second half of the row groups, its own output) when both are one type and row size and this kernel is the pick, else two `sk_mm_experts` launches (fused is 4-7% faster on layer 18); sluice rejects different gate/up types at load (`type_gate != type_up`, gpu_sycl.cpp), so the mixed path serves other callers.

Decoding an expert once per batch was built and measured slower; these stay in the variant table as sweep-only entries (never picked): 17 hybrid (`mm_expert_shared`, a work-group decodes 32 rows once for up to 4 tiles; 7.5 vs 6.2 ms gate), 18 `mm_expert<T,2>` at 256 GRFs (7.4 ms; 256 GRFs halve the resident threads), 19 the same at 128 GRFs (58 ms: IGC recompiles with 3.5-4.9 KB of spill per thread, which the AOT log does not print, only `RetryManager`), 20-23 `mm_expert_down` (decode over the whole K once, then every tile of the expert; local memory 5 KB a sub-group for IQ4_XS K = 512; down 9.2-9.5 vs 7.0 ms on the fixture, 28.9 vs 10.0 on the real8k batch).

## Q4_K, Q5_K and BF16 (Q4.8, the Unsloth Qwen4 file)

The file's types the GPU path lacked: Q4_K (the routed down experts), Q5_K (the DeltaNet's merged input `attn_qkv_gate`, and every matrix of the MTP block, its experts included) and BF16 (the indexer and n-gram projections). The F16 n-gram conv and the IQ4_NL table are not matrix products (Q4.10). The forward pass calls these kernels since Q4.9e (the GPU runs qwen4exp; the n-gram conv and table are handled since Q4.10n, gpu-backend.md).

- **Q4_K and Q5_K** have the paths of the other quantized types: `sk_mv` (default "r4 sg16"), the multi-input kernel below 64 inputs, the `joint_matrix` kernels `mm_pre`, `mm_quant` and `mm_expert` (the table stops at "expert 1x4 x1", with the same indices as the other types; the sweep-only designs after it are not built for them) and the few-member `mv_experts`. Input: Q8_K (`sk_quant_q8_k`). Both are `d * scale * q - dmin * min` with a scale and a minimum per 32 values, so a sub-block's term also needs the **sum of its 32 input values**: `sk_mv` and the few-member kernel add them up themselves, the matrix kernels read them from a second packed array (`xs`, written by `pack_inputs`, indexed as the input scales), and `decode_weights` stores the minimum term beside the scales. Every kernel adds the same expression, `kterm`, which keeps the bit identities (`sk_mm` below 64 equals `sk_mv`; the few-member kernel equals `joint_matrix`; `sk_mm_experts2` equals two launches). The GGUF layout is read as it is; no planar layout.
- **BF16** (dense only) is the F32 kernels with a weight load that shifts the 16 bits into a float and an input rounded in the kernel exactly as the CPU's `quant_input` (ggml rounds the input of a BF16 product too): `mv_f32_a`, `mvn_f32_a` and `mm_f32`.

**The BF16 batch kernel on the matrix engines (Q4.10b-d).** For 64 or more inputs `sk_mm` takes, for BF16 weights with at least 8 rows, `xmx bf16 8x16x16, 2 row blocks x 4 tiles` (`mm_bf16_xmx<2>` in kernels.cpp; variant 0, `64x64 k16 4x4`, is the old SIMT kernel `mm_f32<true>`, kept selectable for comparison; variants 1 and 3 take 1 and 4 row blocks). What Xe2 accepts (`tools/sycl/jm_probe.cpp`, `docs/roadmap/epic-evidence/Q4/10b-d/probe.log`): `joint_matrix` with A and B `bfloat16` and a float accumulator at M x N x K = 8 x 16 x 16 (the device's matrix_combinations lists `bf16 bf16 fp32 fp32` with at most 8 rows, N 16, K 16; the compiler refuses 32 rows for `intel_gpu_lnl_m`: "supported values: lower or equal 8", `probe-build-32rows-rejected.log`; 16 rows were not built, although the device's query also lists 16-row bf16 entries, `probe.log` line 35: only the 8-row shape is proven); the probe's tile product agrees with a double-precision sum to 6e-8 (K = 64) and 4e-7 (K = 2048). The kernel: `pack_bf16` rounds the inputs to BF16 as the CPU's `quant_input` does (`bf_round`, round to nearest even) and packs them as `[tile][16-member block][k / 2][member][2]` (the VNNI form of the B operand); the weights are read as A straight from memory (a BF16 weight is the top half of a float, no decode pass), 8 rows x 16 values a step; a sub-group takes TM x 8 rows of a whole 64-member tile (TM x 4 accumulators) and walks K in steps of 16 (n_in is a multiple of 64). The accumulators are read through `get_wi_data` only after the last mad (the compiler caveat of sycl-attention.md). The last row block is shifted back to end at the last row, so a row count that is not a multiple of 8 is computed with overlapping blocks (the shared rows are computed twice, to the same bits); fewer than 8 rows take variant 0. **Exactness:** the products of two BF16 values are exact in FP32, so the result differs from the CPU's only by the order of the additions (the matrix unit's, not the CPU's): the limit against the CPU is the usual 1e-5 (measured about 5e-7 to 1.5e-6, `check_bf16_batch`). The batch-invariance rule of the 2-to-63-input path (below) is not touched: that is `mvn_f32_a`, unchanged; but the 64-input switch now changes the order of additions of a row (a position that is computed with 63 inputs and the same one in a batch of 64 can differ in the last bits), as it did between the SIMT batch kernel and `sk_mv` before. Speed (bf16_bench, b2b microseconds a call, one run, `docs/roadmap/epic-evidence/Q4/10b-d/numbers.md`): at 512 inputs wqkv 9833 -> 1610, wqkv_gate 4898 -> 737, ssm_out 4781 -> 829, hc_down 2341 -> 660, hc_up 1860 -> 502, shared down 703 -> 142; at 64 inputs 1 row block is faster than 2 on the small shapes, 4 row blocks spill registers and are slower than the SIMT kernel (listed, never chosen). The resident tile layout (plan step c) was not needed to reach this speed. End to end (Q4.10b-d, `numbers.md`): antirez's 1,314-token prompt 10.67 s -> 7.65 s (median of three interleaved repeats; 123 -> 172 tok/s), generation unchanged. Because the order of the additions changed, the free-run caps of antirez in `tests/q4_layer_floors.txt` were re-recorded (docs/dev/testing.md).

**The BF16 single-token layout (Q4.10b-b).** `sk_mv`'s default for BF16 is `A r1 sg16` (one row a sub-group, 16 lanes over the 32-value sub-blocks; `DEF_BF16 = 0` in kernels.cpp), no longer `A r2 sg16`. Q4.10b-a measured the matvecs of antirez's file on their real shapes (`docs/roadmap/epic-evidence/Q4/10b-a/numbers.md`, "Derived"): r1 reads 82 to 100 GB/s against 67 to 89 for r2 (the bus is 99 to 100), on wqkv (8192 x 2048) 94.0 against 74.1, wqkv_gate (4096 x 2048) 86.5 against 67.0, ssm_out 86.4 against 66.7, the output matrix 99.8 against 88.7, hc_down 82.3 against 66.6, hc_up 100.5 against 82.0; r1 was the best of the three layouts on every shape the engine calls. The three layouts give the same result in every bit: the summation order of a row is fixed by the lane mapping over the sub-blocks and by the sub-group's reduction, and the number of rows a sub-group takes (R) does not enter it. So no result changes, and the multi-input path (`sk_mm` with 2 to 63 inputs, `mvn_f32_a`) keeps every input bit-identical to `sk_mv` whatever R it uses; it takes `MVN_BF16_R` = 1 too (n = 2 on wqkv: 371 us against 467 us at R = 2, `docs/roadmap/epic-evidence/Q4/10b-b/mvn/`). What would change a result is the lane mapping or the order of the additions inside a lane: those are the parts the invariance test pins. The other types' defaults are unchanged (pinned by name in the test). Tests: `check_bf16_shapes` in tests/test_sycl_kernels.cpp (run by `sycl_kernels` and `sycl_kernels_*`, random BF16 weights with a wide exponent range so that float sums round and depend on the order): the default's name, sk_mv against the CPU within 1e-5 on the engine's shapes (including 4096 x 2048 and 32 x 2048), the three layouts equal in every bit, and `sk_mm` with 2, 3, 8, 17, 32, 48 and 63 inputs against `sk_mv` in every bit. (The first version used the narrow weights of `random_weights`; their sums are nearly exact and two lane-rotation mutants passed on them. A rotation of the lanes by one is also a symmetry of the reduction tree, so it changes no bit whatever the data: the mutants that matter reverse the order of the additions in a lane, `Q4/10b-b/mutants.log`.)

**Note for Q4.9 (one measurement, not a claim; before Q4.10b-d, which moved the BF16 batch product to the matrix engines, see above).** On random weights of 2,048 x 4,096 with 512 inputs, `sk_mm` took 6,022 us for BF16 against 1,242 (IQ4_XS), 1,473 (Q4_K) and 1,449 (Q5_K), about 5 times slower (AC power; load 1.91 at the start, 3.04 after the run, which includes the test itself). It matters where a long prompt goes through a BF16 matrix, above all `ple_key` (2,048 x 8,192).

Checks: `sycl_kernels_q4` (`tests/test_sycl_qk.cpp`), see [testing.md](testing.md).

## Row lengths of the batch and routed-expert kernels (Q4.9a)

`sk_mm`, `sk_mm_experts` and their variants take any row length of the GGUF types whose `n_in` is a multiple of 64. Q6_K (210 bytes a block of 256 values) and IQ3_S (110) rows are only 2-byte aligned when they hold an odd number of blocks, as the 256-input up matrix of Qwen4's hyper-connections does (80 tensors of Unsloth UD-IQ4_XS); their decoders use 16-bit loads and `ldw2`, which read at any even address. The other quantized decoders load 32-bit words from the row's start, and their rows are word aligned for any such `n_in`. The weights themselves must start on a word. Until Q4.9a every quantized type was refused unless its rows were word aligned. `check_row_lengths` of `sycl_kernels` covers it (`SYCL_CHECK_ROWLEN_ONLY=1` runs only these): all types at 256 x 8,192 and other shapes, 13 to 512 inputs, and Q6_K and IQ3_S routed experts.

## The composite mixer rule (Q4.9a, qwen4exp's hyper-connections)

`sycl_kernels_hc` (`tests/test_sycl_hc.cpp`) judges the hyper-connection mixer (norm, down matrix, 1/hc and SiLU, up matrix, gated mean; [sycl-misc.md](sycl-misc.md#hyper-connections-q49a-qwen4exp)):

1. Each new kernel and each of the two matrix products, on the CPU's own input, at 1 to 512 tokens: the kernel rule (1e-5 relative to the largest value; bit equality where the CPU result is exact), and the quantized input of both products equal to the CPU's. Q4.10h-a adds the fused kernels to this rule (`sk_hc_norm_one`, `sk_hc_norm_quant`, `sk_hc_combine_norm`, [sycl-misc.md](sycl-misc.md#hyper-connections-q49a-qwen4exp)): the norm and the quantized input bit-equal to the CPU's, the residual of the fused combine within the kernel rule; the composite rule (2 to 5 below) and its floors are unchanged (the mixer's matrix products and their order of summation did not change).
2. The whole mixer on the device, when the chain holds an activation rounding (BF16 in antirez's file, Q8_0 or Q8_K in Unsloth's): `2 x floor + 1e-6`, at every size. What feeds the floor: **the down/inject product that this run's `sk_mm` computed in the chain** (the GPU's), everything after it on the CPU: the floor is the deviation of the CPU's own mixer from itself when its down product is replaced by that one (1/hc and SiLU, the CPU's up product, the gated mean).
3. The gate: that product feeds the floor only if it passed the kernel rule against the CPU's down product in the same run (1e-5 relative to its largest value). If it did not, the whole-mixer check FAILS (`whole mixer not judged`), it is never skipped, and no floor is computed from it.
4. The cap: the run's floor must not exceed 1.5 x the floor recorded for the file, mixer and size (`tests/hc_floors.txt`, the table below; `SLUICE_HC_RECORD=path` writes new ones) plus 1e-7, else the run fails. The cap is never skipped: a table that cannot be read, a model file or a size without an entry, and an entry that is not positive (a floor of 0 is recorded as 1e-9) each FAIL, with the file and the key named. A new model file needs its floors recorded before its test can pass.
5. A chain without such a rounding (an F32 up matrix; none of the Qwen4 files has one): 1e-5.

Why the floor is fed by the GPU's down product: the up product's input is rounded, and a down product summed in another order (measured within 2.4e-6 of the CPU's, relative to its largest value) can flip some of those roundings at any batch size, `sk_mv`'s sizes below `SK_MM_MIN_N` included. The CPU's own up product then moves far more than 1e-5, and which values flip depends on the exact summation order. A floor from the CPU alone could not reproduce the GPU's flips: with the CPU's quantized dot over 256-value chunks added in 16 fixed orders, and again with 64, three antirez cases stayed over their limit (layer 0 at 256 tokens: deviation 9.05e-5 against a 2.0e-5 maximum over the orders; the head mixer at 256 and 512 tokens: 4.49e-4 against 3.4e-5 and 5.77e-4 against 2.3e-4). So the CPU-only value is printed beside the floor as a lower bound (`CPU-only lower bound` in the log, the second number of the table) and shows how much of the floor is the GPU's order; it is not the limit.

What a wrong `sk_mm` can do: its error enters the floor only below the gate (at most 1e-5 of the product's largest value), and the cap keeps the floor within 1.5 x the recorded floor + 1e-7. The limit is `2 x floor + 1e-6`, so it is at most `3 x the recorded floor + 1.2e-6` (`2 x (1.5 x recorded + 1e-7) + 1e-6`), against `2 x the recorded floor + 1e-6` when the floor equals the recorded one: relative to the recorded floor, the limit can be up to 1.5 x wider (plus 2e-7). Tested with mutants of the down product (4 rows of every token multiplied by 1 + e): e = 1e-3 fails the gate and the whole-mixer check in all 21 cases on both files; e = 3e-5 fails them in 14 of 21 on antirez (the rest stay below the gate); e = 8e-6 passes the gate everywhere and is caught by the cap in 2 of 21 (the floor grows to 1.34e-4 against a recorded 2.01e-5 at 97 tokens of layer 39, and to 4.4e-6 against a recorded 1e-9 at 1 token of the head mixer); in the other 19 the error does not move the mixer by more than the floor allows.

Why the floors are recorded as they are: shown on antirez's layer-39 mixer at 63 tokens (9 December 2026), where the whole mixer deviates 1.65e-5 while every kernel and both products on identical inputs are within 1.8e-7: the down product is within 1.83e-7 of the CPU's, and 3 of the 16,128 bottleneck values then round to another BF16 value, each across a rounding boundary:

| Token, value | CPU's float (bits) | `sk_mm` path (bits) | Boundary |
|---|---|---|---|
| 17, 65 | `be2f8000` -> BF16 `be30` | `be2f7ffd` -> `be2f` | `be2f8000` |
| 42, 225 | `bde68009` -> `bde7` | `bde67ff9` -> `bde6` | `bde68000` |
| 52, 215 | `bceb7fd5` -> `bceb` | `bceb802e` -> `bcec` | `bceb8000` |

The CPU's own mixer with only those 3 values exchanged moves 1.66e-5; the `sk_mm` path with them restored is within 5.7e-8.

Recorded floors (9 December 2026, the real code on this machine; the second number is the CPU-only lower bound; a floor of 0 is recorded as 1e-9):

Unsloth UD-IQ4_XS (`Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`), floor / CPU-only lower bound:

| Mixer | 1 tokens | 13 tokens | 63 tokens | 64 tokens | 97 tokens | 256 tokens | 512 tokens |
|---|---|---|---|---|---|---|---|
| layer 0 attention mixer | 1.422e-07 / 2.488e-07 | 1.465e-07 / 3.418e-07 | 7.548e-08 / 2.516e-07 | 6.774e-08 / 1.054e-07 | 4.641e-04 / 4.641e-04 | 2.134e-07 / 1.200e-04 | 1.720e-07 / 1.678e-07 |
| layer 39 FFN mixer | 1.823e-07 / 2.449e-07 | 1.021e-07 / 2.000e-07 | 5.983e-07 / 6.527e-07 | 4.149e-07 / 4.149e-07 | 5.972e-07 / 5.972e-07 | 3.091e-07 / 7.317e-07 | 3.709e-04 / 4.242e-04 |
| head mixer | 1.000e-09 / 0.000e+00 | 1.000e-09 / 0.000e+00 | 1.000e-09 / 0.000e+00 | 1.000e-09 / 0.000e+00 | 1.000e-09 / 0.000e+00 | 1.115e-04 / 1.115e-04 | 1.314e-03 / 1.314e-03 |

antirez (`Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf`), floor / CPU-only lower bound:

| Mixer | 1 tokens | 13 tokens | 63 tokens | 64 tokens | 97 tokens | 256 tokens | 512 tokens |
|---|---|---|---|---|---|---|---|
| layer 0 attention mixer | 1.000e-09 / 0.000e+00 | 9.766e-08 / 1.059e-06 | 1.891e-08 / 1.891e-08 | 2.943e-06 / 1.836e-06 | 5.714e-05 / 5.714e-05 | 9.052e-05 / 1.988e-05 | 3.436e-05 / 2.401e-05 |
| layer 39 FFN mixer | 1.000e-09 / 0.000e+00 | 1.000e-09 / 3.026e-08 | 1.654e-05 / 3.456e-05 | 1.261e-04 / 1.261e-04 | 2.011e-05 / 2.011e-05 | 1.269e-04 / 9.028e-05 | 4.832e-05 / 4.802e-05 |
| head mixer | 1.000e-09 / 0.000e+00 | 3.003e-08 / 1.323e-05 | 9.003e-07 / 6.345e-06 | 3.533e-05 / 1.905e-05 | 6.806e-05 / 6.806e-05 | 4.495e-04 / 3.427e-05 | 5.766e-04 / 2.329e-04 |

The kernels' own mutants (norm weight of the wrong stream, no 1/hc in the split or the mean, sigmoid instead of 2 sigmoid in the combine) deviate 0.3 to 3 and fail clearly.

## The qwen4exp layer's rule (Q4.9c)

A whole layer is judged in two runs (testing.md, Q4.9c). The forced run gives each stage the CPU's own input, so each of its stages is the kernel rule above, with no rounding step between stages: no floor is needed. The free run, whose rounding steps can flip, is held to 1.5 x the deviation of the real code recorded in `tests/q4_layer_floors.txt` (per file, layer, batch and tensor; the free-run deviations of hc_gate, hc_mixed, blk_out, hc_combine and l_last, measured 9 December 2026), only after the forced run of the same layer passed, and under an absolute ceiling of 5e-2. This is a recorded regression bound, not a derived floor: nothing on the CPU reproduces the GPU's flips (Q4.9a). The recorded deviations: l_last and blk_out up to 1e-3; the second mixer of a layer (the FFN mixer, entries `hc_gate#1` and `hc_mixed#1`) up to 3.3e-2 (Unsloth, layer 1, 120 tokens). That is the mixer's sensitivity to an input that has already moved, not flips of its own: the CPU's own `model_q4_hc_mix` run on the GPU's free-run residual reproduces the GPU's `hc_gate#1` and `hc_mixed#1` within 1e-6 on every Unsloth layer and batch, and a per-token residual deviation of 3.8e-4 becomes up to 1.3e-1 per token after the per-stream norm (layer 1, 120 tokens, token 25); the routing flips come after the mixer (removing those tokens leaves 3.3e-2). On antirez a residual of 1e-4 to 2e-3 remains at 120 tokens, which fits rounding flips. The ceiling of 5e-2 and the recorded caps only guard growth; the guarantee is the forced run, whose stages are all within 1e-5 on the CPU's own input.

## Planar IQ3_S gate/up slots (Y5f)

**Planar IQ3_S routed gate/up slots (Y5f):** the SYCL backend (`gpu_sycl.cpp`, `SLUICE_SYCL_PLANAR`, default 1, 0 = the GGUF layout) installs a repack hook on every cache with IQ3_S gate/up layers (`D % 512 == 0`), which rewrites each gate and up part after its NVMe read with `sk_iq3s_repack` (same bytes, same slot size, nothing shrinks): per 512 values (two 110-byte blocks, 220 bytes) the streams qs (128 B), qh (16), signs (64), scales (8), d (4), so the kernels' loads are all aligned 32-bit ones (`T_IQ3_S_P = SK_PLANAR | T_IQ3_S`; `decode`/`decode_x` read it; the type argument of `sk_mm_experts`, `sk_mm_experts2` and `sk_mm_experts_variant` carries `SK_PLANAR`, `sk_experts_planar_last` says the last call read planar rows; a table `mv_iq3_s_p` holds the configurations up to "expert hybrid"; dense IQ3_S and the CPU keep the GGUF layout).

Every decoded value, the sub-block order and so every output bit are the same as with the GGUF layout (`check_y5f`, `sycl_gpu` T16, byte-for-byte generation cells).

The repack runs inside `load_part`: for batch reads and prefetches on the 32 reader threads (off the decoding thread), for single-token misses also on the reader threads (since E5.10 round 3; before, on the compute pool), inside the decode's wait for its reads, so there it is on the decode's critical path; measured cost about 0.03 s of generation I/O per 128 tokens at real 8K (median 0.69 -> 0.72 s), none at 1,314 (review of Y5f round 1).

With `--dump-attn` the CPU would read the slots, so `--dump-attn` (`model_params.dump_attn`) turns the planar layout off at load (note on stderr; `model_gpu_always`).

The hook that rewrites each part after its NVMe read is the repack hook, described in [expert-cache.md](expert-cache.md).

## Device math rules

Device math: `exp_poly` is a bit-exact port of `v_exp` (silu, softmax), `exp_acc` a port within 1 ulp of expf (sigmoid, softplus, DeltaNet decay); never `sycl::native::exp`, and `1.0f / sycl::sqrt(x)`, not rsqrt.

Sums of squares use compensated float sums: the scale is within 1 ulp of the CPU's double-sum one by construction (the two sums round differently near a float boundary); measured bit-exact on the tested shapes (rmsnorm, fused quantized bytes, L2 norm) and on real data (51,246 rows of a 1,314-token prompt's layer outputs: 0 rows differ).

The `plain float` layout (the earlier shaders' sum order) is 1.6e-7 off.

Which exp each call site uses is pinned by bit-exact cases on inputs where `exp_acc` and `exp_poly` differ (`sk_exp_ports`, test-only).

On the GPU, `exp_acc` stands in for `expf` and `exp_poly` for the CPU `v_exp` polynomial.

## Spills and the IGC dump

A `joint_matrix` accumulator array indexed by a run-time count lands in private memory (9-10x slower): unroll over the compile-time bound and predicate.

The AOT log may print no line at all for a kernel that spills (or only `RetryManager`; its warning set differs between builds of unchanged kernels): read the JIT IGC dump (`SLUICE_SYCL_TARGET=` empty, `tools/sycl/igc_summary.sh`) for the final spill size.

Spills are fatal for speed (a few hundred bytes of scratch = 10x slower): check an IGC dump after changing a tile (`NEO_CACHE_PERSISTENT=0 IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=dir`, then `tools/sycl/igc_summary.sh dir mm_`).

## Clocks and timing

Routed experts at the real counts run at 2-3 TOPS; the 39-layer sums depend on the GPU clock (round 3): 763 ms at the full 1,950 MHz but 925 ms under PL1 throttling (about 3-5 minutes of sustained GPU work), because the fused expert kernel scales with the core clock; time anything on this GPU with `tools/sycl/y2_clock_timing.py` (samples `act_freq`/`throttle/reasons`) and report per clock state.

## Kernel check harness (sycl_kernels)

The harness has a real-layer case (`check_layer`): ctest reads the committed fixture `tests/data/experts-l18-1314.i32` (layer 18 of a sluice `--dump-experts` file, cut by `tools/sycl/cut_layer.py`; a missing or short file fails `sycl_kernels`); `SYCL_LAYER_DUMP` may name a full 39-layer dump instead (`SYCL_LAYER_IL`, `SYCL_LAYER_N`, `SYCL_LAYER_ALL=1`, `SYCL_LAYER_VARIANT=k`).

`SYCL_LAYER_VARIANTS=1` makes the layer case time every table variant of each matrix (with `SYCL_CHECK_TIME=1`; `SYCL_CHECK_TIME` alone no longer runs that sweep); `SYCL_LAYER_DUMP`/`SYCL_LAYER_N`/`SYCL_LAYER_IL` pick the expert dump and layer, `SYCL_LAYER_VARIANT=k` forces one variant.

`tools/sycl/y5b_layer.sh out "16 18 ..." 3` times any of them on layer 18 from the built `sycl_kernels` (`SYCL_LAYER_ONLY`, `SYCL_LAYER_NOSAMPLE`; `tools/sycl/y5b_layer_summary.py` takes medians), `tools/sycl/y5b_mutate.py` runs the Y5b mutations on a disposable copy.

`tests/test_sycl_kernels.cpp` (ctest `sycl_kernels`, needs the model; `SYCL_CHECK_TIME=1` times every layout and batch configuration (n = 512 and 2048, small n, expert tiles; `tools/sycl/y2_table.py` summarizes the log), `SYCL_CHECK_NMAX=n` skips larger batch sizes, `SYCL_CHECK_CASE=text` runs only dense cases whose name contains it, `SYCL_CHECK_VERBOSE=1` prints mismatches).

The whole-forward comparison of the GPU path against the CPU (`sycl_gpu`) is [testing.md](testing.md).
