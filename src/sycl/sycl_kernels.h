#pragma once
// SYCL kernels (Y1, Y2): input quantization, single-token matrix-vector products and batch products, checked against the CPU by
// tests/test_sycl_kernels.cpp. Only compiled with SLUICE_SYCL. Every pointer must be memory the device can read
// (and, for outputs, write) at that address: malloc_shared/host memory, imported regions (map_shared) or
// expert cache pieces. Calls only enqueue on an in-order queue; sk_wait() waits for them.
//
// The kernels need -foffload-fp32-prec-div -foffload-fp32-prec-sqrt at the link (where the device image is finished;
// CMakeLists.txt passes them at the compile too, for consistency) and -fp-model=precise at the compile: otherwise device
// division and sqrt differ from the CPU's by up to 2 ulp, and a scale one ulp off changes quantized values.
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// Quantizes x (n floats) as the CPU's quant_q8_k (256-value blocks, n % 256 == 0) or quant_q8_0 (32-value blocks,
// n % 32 == 0): int8 values in q[n] and one float scale per block in d[n / block] (for Q8_0 the float of the f16
// scale). Bit-exact with src/quant.c (the CPU's Q8_K bsums are not produced).
void sk_quant_q8_k(const float *x, int8_t *q, float *d, int n);
void sk_quant_q8_0(const float *x, int8_t *q, float *d, int n);

// y[r] = dot(weight row r, input) for n_rows rows of a weight tensor of `type` (gguf type), rows row_bytes apart,
// n_in values each. T_F32 reads the float input x; T_Q8_0 reads Q8_0 input (q, d), T_IQ3_S, T_IQ4_XS and T_Q6_K
// read Q8_K input, as do T_Q4_K and T_Q5_K (Q4.8). T_BF16 reads the float input x and rounds it to BF16. Uses the default layout for the type.
void sk_mv(uint32_t type, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows);
// The same with layout v, 0 <= v < sk_mv_variants(type); the name describes rows per sub-group and sub-group size.
int sk_mv_variants(uint32_t type);
const char *sk_mv_variant_name(uint32_t type, int v);
int sk_mv_default(uint32_t type);
void sk_mv_variant(uint32_t type, int v, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows);

// Batch products (Y2). Weights as above (rows row_bytes apart, n_in % 64 == 0; Q8_0 weights need 16-byte aligned rows,
// F32 weights 16-byte aligned rows). Inputs: n inputs of n_in values, row t at x + t * n_in (F32) or as sk_quant_q8_0 /
// sk_quant_q8_k wrote them for all n * n_in values at once (q + t * n_in, d + t * n_in / 32 or / 256).
// Per (row, input, 32-value sub-block) the integer dot is exact; then acc += (d_w * dx) * float(sum * scale): the math of
// sk_mv, with only the float summation order changed. The int8 products run on joint_matrix 8x16x32.
// The pointers (also the tables below) must be device-readable memory, as for sk_mv.
//
// Dense: y[t * n_rows + r] = dot(weight row r, input t) for t < n, r < n_rows.
void sk_mm(uint32_t type, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows, int n);
// Routed experts. tiles[4 * i] = (group, first member, members, 0) for i < n_tiles, at most SK_TILE members each;
// member m takes input row in_idx[m] and writes output row out_idx[m] (y[out_idx[m] * y_stride + r]); its weights are
// table[group] (rows row_bytes apart). A tile never writes members beyond its count. n_inputs rows were quantized.
#define SK_TILE 64
void sk_mm_experts(uint32_t type, const void *const *table, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx,
                   size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows, int y_stride);
// Two matrices of the routed experts on the same inputs and tiles in one launch (Y5b: gate and up): weights table_a / table_b of types
// type_a / type_b (rows row_bytes_a / row_bytes_b apart), outputs y_a / y_b; every value equals what two sk_mm_experts calls write. One
// fused launch (one pack of the inputs) when both are one type and row size and the fused-expert kernel is the pick; else two launches.
// The inputs must be quantized in a format both types read (the model's gate and up share a type: sluice rejects others at load).
void sk_mm_experts2(uint32_t type_a, uint32_t type_b, const void *const *table_a, const void *const *table_b, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx,
                    const uint32_t *out_idx, size_t row_bytes_a, size_t row_bytes_b, const float *x, const int8_t *q, const float *d, float *y_a, float *y_b, int n_in, int n_rows, int y_stride);
// The same with a chosen kernel configuration v, 0 <= v < sk_mm_variants(type) (the name lists the design and tile shape);
// sk_mm and sk_mm_experts pick one from the batch size (sk_mm_default is the one for large batches).
int sk_mm_variants(uint32_t type);
const char *sk_mm_variant_name(uint32_t type, int v);
int sk_mm_default(uint32_t type);
void sk_mm_variant(uint32_t type, int v, const void *w, size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows, int n);
void sk_mm_experts_variant(uint32_t type, int v, const void *const *table, const uint32_t *tiles, int n_tiles, const uint32_t *in_idx, const uint32_t *out_idx,
                           size_t row_bytes, const float *x, const int8_t *q, const float *d, float *y, int n_in, int n_rows, int y_stride);
// Which kernel family the last sk_mm_experts / sk_mm_experts2 call launched (Y5d; one rule: the call launches exactly this): SK_EXP_MM the
// joint_matrix batch kernels, SK_EXP_MV the few-member kernel (at most SK_EXP_MV_TILES tiles of at most SK_EXP_MV_MEMBERS members each: the decode and the
// 2-3 token verify), which sums each row in the same sub-block order as mm_expert, so the two give identical bits.
#define SK_EXP_MV_MEMBERS 3
#define SK_EXP_MV_TILES 24
enum { SK_EXP_NONE = 0, SK_EXP_MM, SK_EXP_MV };
int sk_experts_last(void);
// Y5f planar IQ3_S routed-expert rows. OR-ed into the type argument of sk_mm_experts / sk_mm_experts2 / sk_mm_experts_variant (T_IQ3_S only), SK_PLANAR says the
// weight rows are in the planar layout of sk_iq3s_repack. Each row is cut into chunks of 512 values (two 110-byte GGUF blocks = 220 bytes, so n_in % 512 == 0 and every chunk
// starts on a word); a chunk holds its own streams in this order: qs (2 x 64 bytes), qh (2 x 8), signs (2 x 32), scales (2 x 4), d (2 x 2), each in block order: the same bytes, so a slot and its size
// do not change. A sub-block sb is found from its chunk (sb / 16) alone, not from the row length. Every value the kernels decode is the same as from the GGUF layout, so the outputs are bit-identical; the loads are aligned 32-bit ones.
#define SK_PLANAR 0x100u
// Rewrites `rows` rows of IQ3_S weights (n_in values each, n_in % 512 == 0) from the GGUF layout to the planar one, in place; sk_iq3s_unpack is the exact inverse.
void sk_iq3s_repack(uint8_t *data, size_t rows, uint32_t n_in);
void sk_iq3s_unpack(uint8_t *data, size_t rows, uint32_t n_in);
// 1 if the last expert call (sk_experts_last) read planar rows.
int sk_experts_planar_last(void);
// Test hook: 0 makes sk_mm_experts / sk_mm_experts2 always launch the joint_matrix kernels (as SK_EXP_NOMV=1 does), 1 allows the few-member kernel again.
void sk_experts_allow_mv(int on);
// 1 when sk_mm_experts would take the few-member kernel for these tiles (a decode step's small calls; tiles host-readable).
int sk_mm_experts_few(uint32_t type, const uint32_t *tiles, int n_tiles, int n_in);
// The key the cache orders experts by (Y5b): the persistent counts first, this session's token counts break ties.
static inline uint64_t sk_order_key(uint32_t persistent_count, uint32_t session_heat) { return ((uint64_t)persistent_count << 32) | session_heat; }
// Frees the batch kernels' device scratch (tests: the next call then allocates exactly what it needs).
void sk_mm_reset_scratch(void);
// Q4.10k-a: which path the last BF16 sk_mm took (tests; like sk_experts_last). SK_MMPATH_MV: sk_mv (one input) or the few-input kernel (2 .. SK_MM_MIN_N - 1); SIMT: the batch kernel without the matrix
// engine (fewer than 8 rows); XMX: the in-house matrix-engine kernel; ONEMKL: oneMKL's BF16 GEMM; OWN: sluice's own kernels (the default since KO-BF16-SWITCH W1). SK_MMPATH_NONE until the first BF16 call.
enum { SK_MMPATH_NONE = 0, SK_MMPATH_MV = 1, SK_MMPATH_SIMT = 2, SK_MMPATH_XMX = 3, SK_MMPATH_ONEMKL = 4, SK_MMPATH_OWN = 5 };
int sk_mm_bf16_last(void);
// The batch kernel (index of sk_mm_variant) that sk_mm picks for a dense product of n inputs of n_in values by n_rows weight rows.
int sk_mm_pick_dense(uint32_t type, int n, int n_in, int n_rows);
// 1 when this build has oneMKL (CMake found it and -DSLUICE_ONEMKL was not OFF), else 0.
int sk_have_onemkl(void);
// From this many inputs a BF16 sk_mm with at least 8 rows takes oneMKL (when the own kernels are off, SLUICE_BF16_OWN=0, the build has it and SLUICE_NO_ONEMKL is not "1"): the batch-kernel boundary SK_MM_MIN_N, because oneMKL was faster than the
// in-house kernel for every engine shape at every n from 64 up (docs/roadmap/epic-evidence/Q4/10k/a/numbers.md, "Part 1" and the sweep).
#define SK_ONEMKL_MIN_N 64
// Test only (T3): the rounding kernel of the oneMKL path on its own, out[i] = BF16 bits of x[i] (round to nearest even, ggml's NaN rule). Dies in a build without oneMKL.
void sk_onemkl_round(const float *x, uint16_t *out, size_t count);
// KO-BF16 (kernels_bf16.cpp): sluice's own BF16 GEMM for the products that oneMKL takes (64 inputs and 8 rows or more). sk_mm sends them there by default, with or without oneMKL (KO-BF16-SWITCH W1;
// SK_MMPATH_OWN); SLUICE_BF16_OWN=0, read per call by sk_bf16_own_on, turns that off. The configurations, the one a weight shape takes (never the batch), one of them by number (y [n][n_rows] = BF16(x [n][n_in]) . w^T; n_in a multiple of 64), and freeing its scratch (and its reservation).
int sk_bf16_own_on(void);
int sk_bf16_own_variants(void);
const char *sk_bf16_own_variant_name(int v);
int sk_bf16_own_pick(int n_rows, int n_in);
void sk_bf16_own_variant(int v, const void *w, size_t row_bytes, const float *x, float *y, int n_in, int n_rows, int n);
void sk_bf16_own_reset(void);
// KO-BF16-TUNE K0: the configuration that the last sk_bf16_own_variant call ran (sk_mm's included), -1 if none ran since the start or the last sk_bf16_own_reset.
int sk_bf16_own_last(void);
// KO-BF16-TUNE K2: the store that configuration 9 (E5) takes for a weight of n_rows rows and the output y: 1 the matrix unit's block store, 0 the per-lane store (the host rule of
// kernels_bf16.cpp; it reads n_rows and the address of y only). A y that is not 4-byte aligned dies.
int sk_bf16_own_e5_block(int n_rows, const float *y);
// KO-BF16-TUNE F1: the scratch of sk_bf16_own_variant. Bytes of the packed inputs for n inputs of n_in values: ceil(n / 64) * 4 * n_in * 32.
size_t sk_bf16_own_pack_bytes(int n_in, int n);
// Bytes of the split-K partial sums of the configuration that sk_bf16_own_pick takes for (n_rows, n_in) at n inputs: parts * n * n_rows * 4, or 0 when it is not split-K.
size_t sk_bf16_own_part_bytes(int n_rows, int n_in, int n);
// The engine's reservation (gpu_create, with the own kernels on: the default since KO-BF16-SWITCH W1, not with SLUICE_BF16_OWN=0): both blocks are allocated once at these sizes at the next own product and never replaced; a request above dies. sk_bf16_own_reset clears it.
void sk_bf16_own_reserve(size_t pack_bytes, size_t part_bytes);
// Test hook: the state of the two blocks. allocs and frees count every malloc_device and free of the two blocks since the process started.
typedef struct { int reserved; size_t pack_reserved, part_reserved, pack_held, part_held; long allocs, frees; } sk_bf16_own_scratch;
void sk_bf16_own_scratch_info(sk_bf16_own_scratch *out);
// Batches below this many inputs (the earlier GPU backend's tile threshold): sk_mm gives every input the result sk_mv gives it, bit for bit (one input: sk_mv; 2 or more: a
// multi-input kernel with sk_mv's default layout and summation order), so a token's result does not depend on the chunking (results.md SYCL Y4).
#define SK_MM_MIN_N 64

// Waits for all enqueued kernels; dies with the SYCL error if one failed.
void sk_wait(void);

// Float exactness self-test: div[i] = a[i] / b[i], sq[i] = sqrtf(a[i]), rcp127[i] = 127 / b[i], d127[i] = a[i] / 127 on the device.
void sk_fp_selftest(const float *a, const float *b, float *div, float *sq, float *rcp127, float *d127, int n);


// ---- Q4.9a: the hyper-connections of qwen4exp (kernels_misc.cpp), the non-matrix parts of model_q4_hc_mix and model_q4_hc_combine (src/model_qwen4.c); the two matrix
// products between them are sk_mm. A token's residual is hc streams of D floats, [n][hc][D]. Checked by tests/test_sycl_hc.cpp.
// y = rms_norm(x) * w per stream: the weight is w + s * D for stream s ([hc][D]). One sk_rmsnorm launch a stream (the unfused chain; sk_hc_norm_one below is the one-launch kernel).
void sk_hc_norm(const float *x, float *y, const float *w, int n, int hc, int D, float eps);
// Q4.10h-a: the same norm in one launch for all hc streams (sk_hc_norm_one); with the quantization of the rows fused, as sk_rmsnorm_quant makes it (sk_hc_norm_quant: wtype T_Q8_0 or another quantized
// type, q and d laid out as sk_quant_q8_0 / sk_quant_q8_k make them for rows of hc * D values); and the combine fused in front of the norm of the rows that follow (sk_hc_combine_norm): res[n][hc][D] += block
// * 2 * sigmoid(inject) in place for all n rows (as sk_hc_combine), then y[n - crop][hc][D] = norm of the rows from `crop` on (the rows before it are combined only), y quantized into q and d when
// wtype is not 0. The norm is bit-equal to sk_hc_norm's. In place on res; inject [n][hc], block [n][D].
void sk_hc_norm_one(const float *x, float *y, const float *w, int n, int hc, int D, float eps);
void sk_hc_norm_quant(uint32_t wtype, const float *x, float *y, const float *w, int n, int hc, int D, float eps, int8_t *q, float *d);
void sk_hc_combine_norm(uint32_t wtype, float *res, const float *block, const float *inject, float *y, const float *w, int n, int crop, int hc, int D, float eps, int8_t *q, float *d);
// rows [n][R + n_inject] (the down product) -> lo[n][R] = silu(rows / hc) and inject[n][n_inject] = rows[R ..] / hc (inject may be NULL when n_inject is 0). Bit-exact with the CPU.
void sk_hc_split(const float *rows, float *lo, float *inject, int n, int R, int n_inject, int hc);
// mixed[n][D] = mean over the streams of xn * sigmoid(gate), both [n][hc][D].
void sk_hc_gate_mix(const float *xn, const float *gate, float *mixed, int n, int hc, int D);
// res[n][hc][D] += block[n][D] * 2 * sigmoid(inject[n][hc]), in place.
void sk_hc_combine(float *res, const float *block, const float *inject, int n, int hc, int D);
// Q4.10n: the n-gram layer's GPU part (the CPU twin is q4_ple in src/model_qwen4.c). sk_ple_gate: per row (token, stream) of the key [n][hc][D]: kn = rmsnorm(key) * wk[s], qn = rmsnorm(res) * wq[s],
// sc = dot(kn, qn) / sqrt(D), z = sigmoid(sign(sc) * sqrt(max(|sc|, 1e-6))), gated = value[t] * z, out = rmsnorm(gated) * wc[s] (out may be key); z [n][hc] is written too. Weights [hc][D]; D a multiple of
// 256 up to 2048. sk_ple_conv: the dilated depthwise causal convolution (K taps, dilation dil, history hist [hc * D][H] with H = (K - 1) * dil, advanced in place, w [hc * D][K]) over the normalized
// rows `norm` [n][hc * D], then res += value[t] * z[t][s] + silu(conv); bf16 != 0: the conv inputs are rounded to BF16 first (BF16 weights).
void sk_ple_gate(const float *key, const float *res, const float *value, const float *wk, const float *wq, const float *wc, float *z, float *out, int n, int hc, int D, float eps);
// Q4.10i: the indexer's keys of qwen4exp (the CPU twin is model_idx_prepare, src/model_idx.c), bit-equal to it (docs/dev/sycl-misc.md). sk_idx_keys: out[t][o] = F16(dot_bf16(w[o], bf16(x[t]))) for n rows x of n_in floats
// (a multiple of 32) against D BF16 weight rows, summed in the CPU's order (32 lane accumulators, (c1 + c3) + (c2 + c4), hsum8). sk_idx_pool: the pooled keys of blocks b0 .. b0 + nb - 1 from the raw F16 keys
// raw [cell][D] (C cells a block): the mean of the block's cells, the rms norm with wn (double sum as the CPU), the rotation of the first n_rot values with rope[b - b0][n_rot] (the model_rope_table row of
// position b * C), stored as F16 into pool [block][D]. D at most 256.
void sk_idx_keys(const float *x, const uint16_t *w, uint16_t *out, int n, int n_in, int D);
void sk_idx_pool(const uint16_t *raw, uint16_t *pool, const float *wn, const float *rope, int b0, int nb, int D, int C, int n_rot, float eps);
void sk_ple_conv(float *res, const float *norm, const float *value, const float *z, float *hist, const float *w, int n, int hc, int D, int K, int dil, int H, int bf16);
// Q4.9f rollback points: sk_ple_conv, and snap [n_keep][hc * D][H] gets the history after undoing k = 1..n_keep tokens at [k - 1] (the layout of m->ple_snap), read before hist advances. 0 <= n_keep <= n.
void sk_ple_conv_snap(float *res, const float *norm, const float *value, const float *z, float *hist, const float *w, int n, int hc, int D, int K, int dil, int H, int bf16, float *snap, int n_keep);

// ---- Y3a: the remaining non-attention kernels (kernels_misc.cpp). Each follows the earlier GPU shader of the same name and its CPU
// twin in src/model.c; tests/test_sycl_kernels.cpp checks each against the CPU on real-shaped inputs (norm, conv and DeltaNet
// parameters from the model). *_variant(v, ...) runs layout v, 0 <= v < *_variants(); the plain call uses the fastest measured.
// Pointers must be device-readable (see above).

// rms_norm_mul of src/model.c over `rows` rows of n values: y = x * (1 / sqrt(mean(x * x) + eps)) * w * post * mul. w (n values),
// mul (y's layout), add and sum are optional (NULL), post is a constant (0 means 1). With add set, x + add is normed and also
// written to sum. Row r of x (and add, sum) is at x + (r / inner) * x_outer + (r % inner) * x_inner floats, y and mul likewise with y's
// strides (inner 0 means 1). The sum of squares is exact to about 2^-44 relative (compensated float), so the scale equals the CPU's
// double-sum one except in rare rounding-boundary cases (results.md SYCL Y3a). x == y (in place) is allowed.
typedef struct {
    const float *x; float *y; const float *w, *add; float *sum; const float *mul;
    int n, inner, x_outer, x_inner, y_outer, y_inner, rows;
    float eps, post;
    int mul_silu; // nonzero: mul holds z and the factor is silu(z) (the gated DeltaNet norm), exact as the CPU's vec_silu
} sk_rms;
void sk_rmsnorm(const sk_rms *p);
int sk_rmsnorm_variants(void);
const char *sk_rmsnorm_variant_name(int v);
int sk_rmsnorm_default(void);
void sk_rmsnorm_variant(int v, const sk_rms *p);
// The same, and the rows of y are quantized as sk_quant_q8_0 (wtype T_Q8_0) or sk_quant_q8_k (any other quantized weight type):
// q[row * n + i], d[row * n / block + b]. y must be contiguous rows (y_outer == n, inner 1), n % block == 0. y is written too.
void sk_rmsnorm_quant(uint32_t wtype, const sk_rms *p, int8_t *q, float *d);
// The kernel sk_rmsnorm_quant launches for these arguments (one rule; it launches exactly this), and the kernel its launch switch called last (set in each launcher).
enum { SK_RMSQ_ROW128 = 1, SK_RMSQ_WG16, SK_RMSQ_WG256, SK_RMSQ_WG256_K };
int sk_rmsnorm_quant_pick(uint32_t wtype, const sk_rms *p, const int8_t *q, const float *d);
int sk_rmsnorm_quant_last(void);

// Elementwise steps (ew.comp), n values. op: 0 attention gate y[i] = x[i] * sigmoid(b[i + (i / d + 1) * d]); 1 expert activation
// y = silu(x) * b (polynomial exp, bit-exact with the CPU's vec_silu); 2 sigmoid; 3 DeltaNet gamma y = softplus(x + b[i % d]) * c[i % d];
// 4 silu. In place (y == x) is allowed. Sigmoid, softplus use the exp_acc port (within 1 ulp of expf).
void sk_ew(int op, const float *x, float *y, const float *b, const float *c, size_t n, int d);
int sk_ew_variants(void);
const char *sk_ew_variant_name(int v);
void sk_ew_variant(int v, int op, const float *x, float *y, const float *b, const float *c, size_t n, int d);
// ops 2, 3 and 4 of one DeltaNet layer in one launch: beta = sigmoid(beta) (n_vh values), gamma = softplus(alpha + dt[i % V]) * a[i % V],
// z = silu(z) (n_z values).
void sk_ew_ssm(float *beta, const float *alpha, float *gamma, const float *dt, const float *a, float *z, size_t n_vh, int V, size_t n_z);
// The same with the gate of z chosen: z_sigmoid 0 silu (qwen35moe), nonzero sigmoid (qwen4exp's gated DeltaNet norm).
void sk_ew_ssm_gate(float *beta, const float *alpha, float *gamma, const float *dt, const float *a, float *z, size_t n_vh, int V, size_t n_z, int z_sigmoid);
// Tests only (SLUICE_TEST_Q4_DELAY_ITERS): a kernel of one work-item that spins for `iters` iterations reading *word, so that the kernels enqueued after it start late. It writes *word only when the
// spin's wrapped sum equals 12345678, which practically never happens.
void sk_test_spin(int *word, int iters);
// ew op 0 or 1 followed by quantization of the result as sk_quant_*(wtype): only q and d are written (n % block == 0).
void sk_ew_quant(int op, uint32_t wtype, const float *x, const float *b, int8_t *q, float *d, size_t n, int dd);

// DeltaNet conv of attn_linear (conv_task, then vec_silu): row = [state (K - 1) | qkv[t][ch]], out[t][ch] = silu(sum_i row[t + i] * w[ch][i]),
// state keeps the last K - 1 values. K <= 8. With l2_heads > 0 the first l2_heads heads of S channels of every token are then L2-normed
// (rms_norm with eps l2_eps, then times l2_post) as the CPU does after the conv.
void sk_conv(const float *qkv, float *state, const float *w, float *out, int n, int channels, int K, int l2_heads, int S, float l2_eps, float l2_post);
int sk_conv_variants(void);
const char *sk_conv_variant_name(int v);
void sk_conv_variant(int v, const float *qkv, float *state, const float *w, float *out, int n, int channels, int K, int l2_heads, int S, float l2_eps, float l2_post);

// Gated DeltaNet update (gdn_task) for n tokens in order, state [heads][128][128] updated in place; conv is the conv output [n][channels]
// (q, k of group h % groups, v of head h), out [n][heads][128]. Per state row and token in order; only the two dot products' summation
// order differs from the CPU. The plain call picks the fastest layout for n (a small-batch one below 4 tokens).
void sk_gdn(float *state, const float *conv, const float *gamma, const float *beta, float *out, int n, int groups, int heads, int channels);
// Y5e rollback points: the same arithmetic as sk_gdn / sk_conv, and the states after undoing 1..n_keep tokens stored to snap (layouts of dn_snap / conv_snap in src/model.c).
void sk_gdn_snap(float *state, const float *conv, const float *gamma, const float *beta, float *out, int n, int groups, int heads, int channels, float *snap, int n_keep);
void sk_conv_snap(const float *qkv, const float *state, float *snap, int n, int channels, int K, int n_keep);
int sk_gdn_variants(void);
const char *sk_gdn_variant_name(int v);
void sk_gdn_variant(int v, float *state, const float *conv, const float *gamma, const float *beta, float *out, int n, int groups, int heads, int channels);

// NEOX rope of the first n_rot dims of each q head, in place; k (kv_heads heads, not modified) rotated the same way and v of every token stored as F16 at cell
// pos0 + t in the layout of kv_key / kv_value (src/model_impl.h). rope holds cos, sin per pair for each token, [t][n_rot / 2][2].
void sk_rope(float *q, float *k, const float *v, const float *rope, uint16_t *kv_k, uint16_t *kv_v, int n, int heads, int kv_heads, int dim, int n_rot, int n_ctx,
             int pos0);
int sk_rope_variants(void);
const char *sk_rope_variant_name(int v);
void sk_rope_variant(int v, float *q, float *k, const float *v_, const float *rope, uint16_t *kv_k, uint16_t *kv_v, int n, int heads, int kv_heads, int dim, int n_rot, int n_ctx,
                     int pos0);

// Routing of ffn(): softmax of the n_expert (<= 256) logits of each token (polynomial exp, the CPU's vec_softmax), the top 8 in descending
// order with the lower id first among ties, the 8 weights divided by their sum (at least 6.103515625e-5). ids[t * 8 + i], weights[t * 8 + i].
void sk_route(const float *logits, uint32_t *ids, float *weights, int n, int n_expert);
int sk_route_variants(void);
const char *sk_route_variant_name(int v);
void sk_route_variant(int v, const float *logits, uint32_t *ids, float *weights, int n, int n_expert);

// End of a layer: out[t][i] = sum over s < 8 of weights[t][s] * down[t * 8 + s][i] (fused, in slot order) + sigmoid(shared_gate[t]) * shared_down[t][i], plus sa[t][i].
// sa (the attention's residual sum of qwen35moe) may be NULL: qwen4exp's combine adds the block to its streams elsewhere (sk_hc_combine), so the output is the experts and the shared expert only.
void sk_combine(const float *down, const float *weights, const float *shared_down, const float *shared_gate, const float *sa, float *out, int n_tok, int D);
int sk_combine_variants(void);
const char *sk_combine_variant_name(int v);
void sk_combine_variant(int v, const float *down, const float *weights, const float *shared_down, const float *shared_gate, const float *sa, float *out, int n_tok, int D);

// ---- Y3b: attention (kernels_attn.cpp). The scan of attn_full in src/model.c for n tokens at positions pos0 .. pos0 + n - 1 (token t attends cells
// 0 .. pos0 + t; no other masking): out[t][head] = softmax(q[t][head] . K^T / sqrt(dim)) V, head_dim 256, 8 query heads per KV head (kv_head = head / 8).
// q, out: floats [n][heads][dim]. kv_k, kv_v: F16 in the layout of kv_key / kv_value (src/model_impl.h), n_ctx cells per KV head; only cells < pos0 + n
// are read. Flash-style: one pass over the KV per tile of tokens, online softmax (exp_acc), joint_matrix half 16x16x16 with q and p split into
// two halves each (hi + lo) so the products carry float precision; n small runs split-K (cells over work-groups, then a reduction), which uses
// a scratch grown on demand (sk_attn_reset_scratch frees it). Results equal the CPU's up to float rounding (bound in results.md SYCL Y3b).
typedef struct {
    const float *q;
    const uint16_t *kv_k, *kv_v;
    float *out;
    int n, pos0, heads, kv_heads, dim, n_ctx;
} sk_attn_args;
void sk_attn(const sk_attn_args *p);
int sk_attn_variants(void);
const char *sk_attn_variant_name(int v);
int sk_attn_default(int n);
// nsplit 0: automatic (split-K when the tile count is small), else forced (1 = none).
void sk_attn_variant(int v, const sk_attn_args *p, int nsplit);
void sk_attn_reset_scratch(void);
// Test-only: y[i] = the attention softmax's exp (bit-identical with the exp_acc port) on the device.
void sk_attn_exp(const float *x, float *y, size_t n);

// Test-only: y[i] = port(x[i]) on the device for i < n. port 0: exp_poly (the bit-exact port of the CPU's v_exp: silu, softmax), 1: exp_acc (the port of the
// shader's expf stand-in: sigmoid, softplus, DeltaNet decay), 2: sycl::log (softplus' log). tests/test_sycl_kernels.cpp pins each port, and through it each call site.
void sk_exp_ports(int port, const float *x, float *y, size_t n);

#ifdef __cplusplus
}
#endif
