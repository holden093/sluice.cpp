# The SYCL GPU backend

**GPU path.** The whole forward pass is SYCL (Level Zero). The detailed notes on `gpu_sycl.cpp`: the backend choice and fallback, the forward structure and per-layer flow and waits, imported memory, rollback and snapshots, the MTP draft head, and the timing and debug switches. The kernels it enqueues are in [sycl-kernels.md](sycl-kernels.md), [sycl-attention.md](sycl-attention.md) and [sycl-misc.md](sycl-misc.md); the expert cache behind the per-layer `ec_acquire` is [expert-cache.md](expert-cache.md); the numbers are in [../results.md](../results.md).

## Backend choice and fallback

`gpu_sycl.cpp` (Y4) is the SYCL GPU backend, the gpu.h interface: the default GPU path and `--gpu` run it and `--cpu` the CPU (no separate flag).

`dbg_attn` and `--cpu` use the CPU path; a GPU decode with `n_keep > 0` and 64 or more rows dies (`decode_rows`).

The backend is built for fixed counts: 8 experts used per token (`SY_MAX_ROUTED`; the CPU path's count is `n_used`, from the model), at most 256 experts per layer, 8 query heads per KV head and head size 256 (`model_impl.h`). `model_load` checks the model against them (`model_gpu_fit`) before any device work and refuses a model outside them with a message naming the count (`--cpu` still runs it); see model.md, Counts.

## Forward structure and per-layer flow

gpu_sycl.cpp mirrors record_a / handoff / record_b / record_head with the sk_* kernels, taking host pointers (weights, KV and state are the imported regions, activations one `map_shared` region, expert slots the `ec_acquire` pointers).

Per layer: part A up to the routing is enqueued and the CPU waits with `sk_wait` (with the default Level Zero v2 adapter a wait on any event of an in-order queue returns only when everything enqueued so far has finished; the legacy adapter, `SYCL_UR_USE_LEVEL_ZERO_V2=0`, returns after the event's own kernel: a Y5 option, not used; the shared expert is therefore enqueued after the handoff, `SLUICE_SYCL_HANDOFF=drain` enqueues it with part A), reads the ids, `ec_acquire`s, writes the pointer tables and tiles (up to `SK_TILE` members), and enqueues part B and the next layer's part A, then prefetches (batches of 1,024 tokens or more, governor off).

The prefetch calls in that flow are [expert-cache.md](expert-cache.md).

## Memory: map_shared and imports

`sycl_mem.cpp` finds the Level Zero GPU and provides `map_shared` memory (util.c: `map_locked` imported once into Level Zero with `ze_external_memmap_sysmem_ext_desc_t`, never released while the model lives: resident weights, KV, MTP expert tensors) and the cache pieces.

Weights, KV cache, recurrent state and the expert cache are imported into the GPU without copies.

## Rollback and snapshots (Y5e)

Rollback points (Y5e): a decode with `n_keep > 0` of fewer than 64 tokens (MTP verify: the current token plus up to 62 drafts) runs on the GPU too (`model.gpu_rollback`, set by `gpu_create`; `decode_rows` sets `model.gpu_keep`).

The snapshots `conv_snap`/`dn_snap` (model.c `ensure_snapshots`) are `map_shared` memory in this build, written by the kernels: `sk_gdn_snap` (the default `sk_gdn` layout with a `SNAP` template flag: the state rows still in registers are also stored after every token that has an `undo` in 1..n_keep) and `sk_conv_snap` (before `sk_conv` updates the state); `model_rollback` is the CPU `memcpy` of the old code, valid after the decode's final `sk_wait`, and truncates the KV by `n_past`.

Memory: n_keep x 30 layers x 2.09 MiB (62.8 MiB a slot), allocated and imported once at load when drafting is on (`model_params.draft_max`, at most 62 slots; `--draft-max` above 62 is refused by main.c and by `model_load` itself, limit `MODEL_MAX_DRAFT` in src/model.h, so a verify batch is at most 63 rows), none during a GPU decode.

Since Y5e the verify and rollback run on the GPU (a 2-4 row batch with rollback points; 63 MiB of snapshots a draft depth, GPU memory shared with the CPU).

The draft loop in main.c stops at a full context before printing, like the no-draft loop.

## MTP draft head

The MTP draft head (`model_mtp_step`, `model_mtp_catchup`) still runs on the CPU (measured 7.9 ms per generated token at draft 2, mostly its 417 MB output matrix, which the GPU reads at the same bandwidth: not moved).

## Timing and debug switches

`SLUICE_GPU_TIMING=1` / `SLUICE_GPU_PROFILE=1` print the CPU-side split / a per-step profile, `SLUICE_SYCL_NO_PREFETCH=1` turns the prefetch off.

The guards for this backend's behaviour (`sycl_gpu` T15, the draft-loop edge cases in `tests/test_cli.sh`) are listed in [testing.md](testing.md).
