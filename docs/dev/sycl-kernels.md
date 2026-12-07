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

The file's types the GPU path lacked: Q4_K (the routed down experts), Q5_K (the DeltaNet's merged input `attn_qkv_gate`, and every matrix of the MTP block, its experts included) and BF16 (the indexer and n-gram projections). The F16 n-gram conv and the IQ4_NL table are not matrix products (Q4.10). The forward pass does not call these kernels yet (Q4.9): the GPU still refuses qwen4exp.

- **Q4_K and Q5_K** have the paths of the other quantized types: `sk_mv` (default "r4 sg16"), the multi-input kernel below 64 inputs, the `joint_matrix` kernels `mm_pre`, `mm_quant` and `mm_expert` (the table stops at "expert 1x4 x1", with the same indices as the other types; the sweep-only designs after it are not built for them) and the few-member `mv_experts`. Input: Q8_K (`sk_quant_q8_k`). Both are `d * scale * q - dmin * min` with a scale and a minimum per 32 values, so a sub-block's term also needs the **sum of its 32 input values**: `sk_mv` and the few-member kernel add them up themselves, the matrix kernels read them from a second packed array (`xs`, written by `pack_inputs`, indexed as the input scales), and `decode_weights` stores the minimum term beside the scales. Every kernel adds the same expression, `kterm`, which keeps the bit identities (`sk_mm` below 64 equals `sk_mv`; the few-member kernel equals `joint_matrix`; `sk_mm_experts2` equals two launches). The GGUF layout is read as it is; no planar layout.
- **BF16** (dense only) is the F32 kernels with a weight load that shifts the 16 bits into a float and an input rounded in the kernel exactly as the CPU's `quant_input` (ggml rounds the input of a BF16 product too): `mv_f32_a`, `mvn_f32_a` and `mm_f32`.

**Note for Q4.9 (one measurement, not a claim).** On random weights of 2,048 x 4,096 with 512 inputs, `sk_mm` took 6,022 us for BF16 against 1,242 (IQ4_XS), 1,473 (Q4_K) and 1,449 (Q5_K), about 5 times slower (AC power; load 1.91 at the start, 3.04 after the run, which includes the test itself). It matters where a long prompt goes through a BF16 matrix, above all `ple_key` (2,048 x 8,192).

Checks: `sycl_kernels_q4` (`tests/test_sycl_qk.cpp`), see [testing.md](testing.md).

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
