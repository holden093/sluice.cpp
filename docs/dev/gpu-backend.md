# The SYCL GPU backend

**GPU path.** The whole forward pass is SYCL (Level Zero). The detailed notes on `gpu_sycl.cpp`: the backend choice and fallback, the forward structure and per-layer flow and waits, imported memory, rollback and snapshots, the MTP draft head, and the timing and debug switches. The kernels it enqueues are in [sycl-kernels.md](sycl-kernels.md), [sycl-attention.md](sycl-attention.md) and [sycl-misc.md](sycl-misc.md); the expert cache behind the per-layer `ec_acquire` is [expert-cache.md](expert-cache.md); the numbers are in [../results.md](../results.md).

## Backend choice and fallback

`gpu_sycl.cpp` (Y4) is the SYCL GPU backend, the gpu.h interface: the default GPU path and `--gpu` run it and `--cpu` the CPU (no separate flag).

`dbg_attn` and `--cpu` use the CPU path; a GPU decode with `n_keep > 0` and 64 or more rows dies (`decode_rows`).

**Kernel sets, schedule, buffers (E4c.5).** The backend runs a model on a registered kernel set (`gpu_impls` in model.c, picked by `gpu_impl_for` from the model's counts): qwen35moe's is the top-8 routing and combine (`sk_route`, `sk_combine` in kernels_misc.cpp: exactly 8 experts per token, at most 256 experts) with the attention kernels for 8 query heads per KV head of 256 dims (`sk_attn`). `model_load` checks that a set fits and that the layer schedule is each layer once, in order (`model_gpu_fit`) before any device work, and refuses anything else with a message naming the count (`--cpu` still runs it); a CPU-only build does not check. The decode loop follows the schedule (`m->sched`) and reaches each layer's GPU operations through `gpu_kinds[kind]`: part A (`record_a_gdn`, `record_a_attn`, each given the visit's layer and state slot `m->slots[slot]`: the kind's mixer between the shared `a_head` and `a_tail`), the handoff, the shared expert and part B; the kind table is indexed by `arch_kind`. The buffers size from the model: the activation region from `n_used` (`act_layout`; `gpu_sycl_act_bytes` is its test hook), the handoff's per-expert arrays and the prefetch candidates from `n_expert` (allocated at load, not on the stack; `gpu_scratch_lengths` gives their lengths and `gpu_sycl_scratch_sizes` is its test hook). The state (conv and DeltaNet state and their rollback snapshots, KV cells) is the schedule's slots (`m->slots`, `state_ops` in src/state.c): the kernels take the slot's pointers, and the GPU runs only schedules whose slot i is layer i. The kernels themselves still take their sizes from the set: a model with other counts needs a new kernel set and a line in `gpu_impls`. The prefetch pump and the handoff work in schedule positions (`issued[]` per position; the cache is asked for the position's visit, the ordering keys are the physical layer's): a layer visited twice is read ahead for each of its visits, and nothing in the pump assumes increasing layer numbers. The GPU still refuses a schedule that is not each layer once, in order (`model_gpu_fit`), because a revisit on the GPU is untested: the GPU's kernels take the slot's pointers and the cache orders by visits, but there is no GPU test model with a revisit (the synthetic GGUFs of the tests have Q8_0 experts, which the GPU backend does not take, and a model with IQ3_S or IQ4_XS experts of the kernel set's sizes would need its own writer), and the heat and ordering-key arrays are per physical layer, shared by a layer's visits, which is unmeasured. See model.md, Counts and GPU kernel sets.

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
