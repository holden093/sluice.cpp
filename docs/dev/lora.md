# Runtime LoRA adapters

`src/lora.c`, `src/lora.h`, and `src/sycl/kernels_lora.{h,cpp}` implement runtime LoRA adapters without modifying model weights on disk or in memory.

## Format and validation

Sluice reads `llama.cpp`-compatible GGUF v3 LoRA files:

- `general.type` must be `"adapter"`.
- `adapter.type` must be `"lora"`.
- `adapter.lora.alpha` is optional F32 (defaults to `0.0`, matching `llama.cpp`).
- `general.architecture` is optional; when present it must match the loaded model's `general.architecture`.
- Tensors must be 2D pairs `<base>.lora_a` and `<base>.lora_b` in `F32`, `F16`, or `BF16`. Values are converted cleanly to `F32` at load time.
- Unpaired tensors, duplicate halves, unexpected suffixes, non-2D tensors, missing base tensors, and shape/rank mismatches are refused cleanly with an error message.
- Supported target tensors are `output.weight` and full-attention projections `blk.<L>.attn_q.weight`, `blk.<L>.attn_k.weight`, `blk.<L>.attn_v.weight`, and `blk.<L>.attn_output.weight`. Because the MTP draft head shares `output.weight`, output-layer adapters apply to drafting automatically.

## Tensor orientation and formula

In ggml column-major layout (`ne[0]` fastest-moving):

- Base weight `w`: `[n_in, n_out]` (row-major `[n_out][n_in]`)
- `lora_a`: `[n_in, rank]` (row-major `[rank][n_in]`)
- `lora_b`: `[rank, n_out]` (row-major `[n_out][rank]`)

Validation checks `w.ne[0] == lora_a.ne[0]`, `w.ne[1] == lora_b.ne[1]`, and `lora_a.ne[1] == lora_b.ne[0]`.

The effective scale matches `llama.cpp`'s `llama_adapter_lora_weight::get_scale`:

```text
scale_eff = (alpha != 0) ? (user_scale * alpha / rank) : user_scale
```

For each token row `t`, output row `o`, and active pair:

```text
tmp[r]  = sum_i A[r][i] * x[t][i]
y[t][o] += scale_eff * sum_r B[o][r] * tmp[r]
```

Multiple adapters stack additively in the order passed. An adapter with scale `0` is still validated at load time, but is excluded from active targets and from the fingerprint, making it a byte-identical no-op.

## Engine wiring

- **CPU (`src/model.c`):** `mat_mul` checks `if (__builtin_expect(m->lora_active, 0))` and calls `lora_apply`. This covers `output.weight` (main logits and both MTP heads) and full-attention `wq`/`wk`/`wv`/`wo` with negligible overhead when inactive.
- **GPU (`src/sycl/kernels_lora.{h,cpp}`, `src/sycl/gpu_sycl.cpp`, `src/sycl/gpu_q4_mtp.inc`):** When `model_set_lora` attaches an active `lora_set`, the backend copies each active pair's `F32` matrices into shared USM memory and allocates a single scratch buffer sized for `n_ubatch * max_rank`. `sk_lora_apply_rows` runs on `q4_attention`, `record_a_attn` (preserving gated floats in `a->big3` when `wo` has a LoRA), `record_head`, `q4_forward`, `q4_decode`, and `q4_mtp_gpu` (including reduced-vocabulary `row_ids`). When no active adapters are loaded, no GPU memory is allocated and no extra kernels run.
- **Cache and prefix reuse:** `lora_fingerprint` computes a SHA-256 hex digest over each active adapter's file SHA-256 and normalized IEEE-754 scale bytes in order. `lora_identity_mix` mixes that digest into `gguf_identity` for `prompt_cache` (`src/main.c`) and into `engine_real`'s `model_id` and `state_key` `adapters=` field (`bridge/engine_real.c`). `src/server/prefix.c` already keys reuse on both `key` and `adapters`.
- **CLI and config:** Repeatable `--lora PATH[:SCALE]` is accepted by `sluice` and `sluice-server`; the config key `lora` takes a comma-separated list of `PATH[:SCALE]` entries. Any `--lora` flag overrides the config list. If a full argument already exists on disk, colons stay part of the path (`scale = 1.0`); otherwise the suffix after the last `:` must be a finite number.

## Tests

- `tests/test_lora.c`: synthetic GGUF LoRA loader tests (F32/F16/BF16, stacking, `scale * alpha / rank`, `output.weight` and `attn_q/k/v/o` reference checks, refusal cases, scale-0 byte-identity, fingerprint invalidation).
- `tests/test_sycl_lora.cpp`: compares `sk_lora_apply` and `sk_lora_apply_rows` against CPU `lora_apply` across single/batched inputs, multi-adapter stacking, and ranks 8, 32, and 37.
