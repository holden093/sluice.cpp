# Activation Steering (`src/steer.{c,h}`)

Activation steering modifies hidden states during the forward pass using a per-layer direction vector loaded from disk. Steering is off by default; when no vector is loaded or `scale == 0.0f`, execution is a strict byte-identical no-op.

## Supported formats

1. **GGUF control vectors (`llama.cpp --control-vector` compatible)**
   - GGUF v2 or v3 files containing 1D tensors named `direction.<layer>` (0-indexed layer number).
   - Accepted tensor types: `F32`, `F16`, and `BF16`, converted to `F32` at load.
   - `general.alignment` metadata is honored (default 32 bytes).
   - Validation rejects truncated headers/data, duplicate `direction.<layer>` entries, unsupported types, layer indices `>= n_layer`, element counts not equal to `n_embd`, and non-finite (`NaN`/`Inf`) values.
2. **Raw `SLVS` v1 format**
   - 24-byte little-endian header: magic `"SLVS"`, `u32 version = 1`, `u32 n_layer`, `u32 n_embd`, `u32 site` (only `0 = ffn` is currently supported; `1 = attn` is refused at load time), `u32 flags = 0`, followed by `float[n_layer * n_embd]`.
   - Validation checks exact file size, matching model dimensions, valid site/flags, and finite values.

## Modes and numerical rules

- **`add` (`STEER_ADD`):** `h[r, j] += scale * v[l, j]`.
- **`project` (`STEER_PROJECT`):** vectors are unit-normalized in `double` at load (zero-norm vectors with `norm <= 1e-12` are safely skipped and marked inactive). At run time:
  - `dot = sum(v[l, j] * h[r, j])`
  - `h[r, j] -= (scale * dot) * v[l, j]`
- **Deterministic CPU/GPU summation order:** both `steer_apply_cpu` (`src/steer.c`) and `sk_steer_project` (`src/sycl/kernels_steer.cpp`) use a fixed 32-lane strided accumulation (`STEER_DOT_LANES = 32`), summing lane partials `0..31` in order. SYCL kernels are compiled with `-fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt`.

## Forward-pass hooks

- **Qwen3.6 (`qwen35moe`):**
  - CPU: `layer_tail` (`src/model.c`) right after the post-FFN residual add (`nf` rows of width `n_embd`).
  - GPU: `record_b` (`src/sycl/gpu_sycl.cpp`) right after `sk_combine` (`n` rows of width `n_embd`).
- **Qwen4 (`qwen4exp`, 4-stream hyper-connection residual):**
  - CPU: `model_q4_run_layer` (`src/model_qwen4.c`) right after the FFN `model_q4_hc_combine`, applied consistently to all `nf * hc` stream rows of width `n_embd`.
  - GPU: `q4_layer_run` (`src/sycl/gpu_sycl.cpp`) right after the FFN `sk_hc_combine` (`rf.n * hc` rows of width `n_embd`). When steering is active for a layer, the cross-layer combine+norm fusion (`sk_hc_combine_norm`) is bypassed for that layer only; when steering is off or inactive for that layer, the fused path runs with zero overhead.
- **MTP draft head:** steering is applied only to the main trunk layers, not the MTP draft head (skipped when `il == m->head` on CPU and when `si < 0` on GPU). Verification runs through the steered trunk, so output correctness is preserved.
- **Device buffer:** `gpu_sycl.cpp` allocates its `[n_layer][n_embd]` shared steering buffer lazily on first active steering use (zero allocation when off), waits before updating on vector reload, and frees it in `gpu_destroy`.

## Cache keying and server API

- `steer_fingerprint` computes a SHA-256 hex digest over `(file_sha256, mode, canonical_scale, layer_first, layer_last, site)`, canonicalizing `-0.0f` to `+0.0f`. When no vector is loaded or `scale == 0.0f`, the fingerprint is empty (`""` / `0`).
- **Prompt cache (`src/prompt_cache.c`):** mixes `model_steer_fingerprint_u64` into the cache file identity. When steering is off, the identity is unchanged for backward compatibility.
- **Server (`src/server/engine.h`, `src/server/request.c`, `bridge/engine_real.c`):**
  - Accepts optional per-request JSON number `steer_scale` (`-100` to `100`).
  - `state_key` appends `;steer=<hex64>` computed via the read-only, thread-safe `model_steer_fingerprint_at(m, effective_scale, hex)` whenever a vector is loaded and the effective scale is non-zero. Switching vector, mode, scale, or layer range invalidates server prefix reuse cleanly.
  - On the engine worker thread, `model_set_steer_scale` sets the request's effective scale (or the server startup default when omitted) immediately before decoding.

## Extraction tool (`tools/extract_steer.py`)

Pure Python (stdlib only) script that reads positive and negative raw little-endian F32 layer dump files, averages residual streams when `--streams > 1` (for example `--streams 4` for Qwen4 `--dump-layers`), computes normalized `mean(pos) - mean(neg)` per layer, and writes a GGUF v3 control vector (`direction.<layer>` F32 tensors).

## Tests

Defined in `cmake/steer.cmake`:
- `steer` (`tests/test_steer.c`): SHA-256 vector, CLI parsers, GGUF F32/F16/BF16 and raw `SLVS` loaders, refusals, `add`/`project` math, zero-norm skip, scale-0 byte-identity, and fingerprint invalidation.
- `extract_steer` (`tests/test_extract_steer.py`): multi-stream Qwen4-style dump round-trip with `tools/extract_steer.py`.
- `sycl_steer` (`tests/test_sycl_steer.cpp`, SYCL builds): compares `sk_steer_add` and `sk_steer_project` against `steer_apply_cpu` on single-token, batched, 4-stream Qwen4, odd-dimension, and scale-0 cases.
