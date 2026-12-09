# The SYCL GPU backend

**GPU path.** The whole forward pass is SYCL (Level Zero). The detailed notes on `gpu_sycl.cpp`: the backend choice and fallback, the forward structure and per-layer flow and waits, imported memory, rollback and snapshots, the MTP draft head, and the timing and debug switches. The kernels it enqueues are in [sycl-kernels.md](sycl-kernels.md), [sycl-attention.md](sycl-attention.md) and [sycl-misc.md](sycl-misc.md); the expert cache behind the per-layer `ec_acquire` is [expert-cache.md](expert-cache.md); the numbers are in [../results.md](../results.md).

## Backend choice and fallback

`gpu_sycl.cpp` (Y4) is the SYCL GPU backend, the gpu.h interface: the default GPU path and `--gpu` run it and `--cpu` the CPU (no separate flag).

`dbg_attn` and `--cpu` use the CPU path; a GPU decode with `n_keep > 0` and 64 or more rows dies (`decode_rows`).

**Kernel sets, schedule, buffers (E4c.5).** The backend runs a model on a registered kernel set (`gpu_impls` in model.c, picked by `gpu_impl_for` from the model's counts): qwen35moe's is the top-8 routing and combine (`sk_route`, `sk_combine` in kernels_misc.cpp: exactly 8 experts per token, 8 to 256 experts) with the attention kernels for 8 query heads per KV head of 256 dims (`sk_attn`), a hidden size up to 2048 and a DeltaNet state of 128 (all sizes: GPU kernel set sizes, below). `model_load` checks that a set fits and that the layer schedule is each layer once, in order (`model_gpu_fit`) before any device work, and refuses anything else with a message naming the count (`--cpu` still runs it); a CPU-only build does not check. The decode loop follows the schedule (`m->sched`) and reaches each layer's GPU operations through `gpu_kinds[kind]`: part A (`record_a_gdn`, `record_a_attn`, each given the visit's layer and state slot `m->slots[slot]`: the kind's mixer between the shared `a_head` and `a_tail`), the handoff, the shared expert and part B; the kind table is indexed by `arch_kind`. The buffers size from the model: the activation region from `n_used` (`act_layout`; `gpu_sycl_act_bytes` is its test hook), the handoff's per-expert arrays and the prefetch candidates from `n_expert` (allocated at load, not on the stack; `gpu_scratch_lengths` gives their lengths and `gpu_sycl_scratch_sizes` is its test hook). The state (conv and DeltaNet state and their rollback snapshots, KV cells) is the schedule's slots (`m->slots`, `state_ops` in src/state.c): the kernels take the slot's pointers, and the GPU runs only schedules whose slot i is layer i. The kernels themselves still take their sizes from the set: a model with other counts needs a new kernel set and a line in `gpu_impls`. The prefetch pump and the handoff work in schedule positions (`issued[]` per position; the cache is asked for the position's visit, the ordering keys are the physical layer's): a layer visited twice is read ahead for each of its visits, and nothing in the pump assumes increasing layer numbers. The GPU still refuses a schedule that is not each layer once, in order (`model_gpu_fit`), because a revisit on the GPU is untested: the GPU's kernels take the slot's pointers and the cache orders by visits, but there is no GPU test model with a revisit (the synthetic GGUFs of the tests have Q8_0 experts, which the GPU backend does not take, and a model with IQ3_S or IQ4_XS experts of the kernel set's sizes would need its own writer), and the heat and ordering-key arrays are per physical layer, shared by a layer's visits, which is unmeasured. See model.md, Counts and GPU kernel sets.

**GPU kernel set sizes (E4c.8 audit).** Every size the kernels assume is a field of the set (`gpu_impl`, model_impl.h) and is checked at load by `gpu_impl_for` (`impl_fits` in model.c), which refuses the model naming the dimension (`the GPU backend cannot run this model: its hidden size is 4096, the GPU backend handles at most 2048 (use --cpu)`); `tests/test_kernel_sets.cpp` has a case for each. The limits found, with where the kernel assumes them:

| Field (qwen35moe) | Limit | Where |
|---|---|---|
| `n_used` 8 | experts routed per token | kernels_misc.cpp route/combine; the buffers size from the model |
| `min_experts` 8, `max_experts` 256 | experts per layer | kernels_misc.cpp, `sk_route_variant` (`n_expert < 8 or > 256`) and `route_wg` (a work-group of 256) |
| `group` 8, `head_dim` 256 | query heads per KV head, head size | kernels_attn.cpp, `run_variant` (dim 256, 8 query heads per KV head) |
| `max_embd` 2048 | hidden size | kernels_misc.cpp: `sk_rmsnorm_quant` (the fused rmsnorm+quant row, `n > 2048`), `rms_wg` (the 2048-float row buffer and `KMAX`) |
| `embd_multiple` 512 | hidden size | kernels.cpp, the planar IQ3_S repack: the planar IQ3_S gate/up rows (n_in = hidden size) need `n_in % 512`. Strictly this binds only a model whose gate/up experts are IQ3_S; the field applies it to every model because the backend repacks IQ3_S experts and no other expert type is tested on the GPU |
| `ff_multiple` 64 | expert width (`n_ff`) | the batch kernels read `n_in` in 64s (kernels.cpp: the `n_in % 64` checks of `sk_mm_variant`, `sk_mv_variant` and `sk_mm`); the down projection is not planar. The GGUF K-quant formats make it a multiple of 256 anyway |
| `shexp_multiple` 64 | shared expert width | the same `n_in % 64`; read from the `ffn_up_shexp` tensor shape in `model_load`, right after the fit check and before any weight is loaded or imported |
| `ssm_state` 128 | DeltaNet state size (a model with DeltaNet layers) | kernels_misc.cpp: `conv_tile`, `gdn_sg`, `gdn_wg`, `sk_gdn_variant` and `sk_gdn_snap` (the 1/sqrt(128) scale); gpu_sycl.cpp, `record_a_gdn` (`S != 128`) |
| `ssm_inner` = heads x 128 | DeltaNet inner size | gdn writes [n][heads][128]; conv tiles split the channels in 128s (`conv_tile` in kernels_misc.cpp) |
| `min_conv` 2, `max_conv` 8 | DeltaNet conv width | kernels_misc.cpp: `sk_conv_variant` and `sk_conv_snap` (K 2 to 8; a width other than 4 runs the plain conv, `tile_ok`); gpu_sycl.cpp, `record_a_gdn` |

The rotary dimension count (`rope.dimension_count`: even, at most the head size; `sk_rope_variant` in kernels_misc.cpp) is checked at load for every backend (`model_load`). The DeltaNet limits apply only to a model whose schedule has DeltaNet layers. Not limits: the vocabulary (logits and the output matrix size from the model), the context length, the layer count (the timing array of gpu_sycl.cpp is guarded by `il < 128`), K-quant row widths (the GGUF format makes them multiples of 256). The attention output width (heads x 256) and the DeltaNet output width (`ssm_inner`) are multiples of 64 whenever the head size and `ssm_inner` rules hold.

## SYCL errors (E5.0)

A SYCL or Level Zero failure (`OUT_OF_RESOURCES` thrown by a submit under host memory pressure, `DEVICE_LOST`, an asynchronous error) ends the run with one error and exit status 1, never an abort with a core dump (src/sycl/sycl_guard.cpp, .h). Every `sk_*` entry that submits work starts with `sk_enter("name")`, which records the kernel name (a global) and, with `SLUICE_TEST_SYCL_FAIL` set, injects a failure; the entry points of the backend (`gpu_create`, `gpu_decode_rows`) catch `sycl::exception` and call `sk_fail`, which prints `error: GPU failure in <kernel> (layer N): <driver text>` and a `memory:` line (MemAvailable, VmRSS, VmLck, imports live of total) and calls `exit(1)`, so the atexit registry restores the terminal (the `--tui` screen is left first and the message is on the normal screen). `sk_wait` reports a synchronous exception the same way. The kernel queue has an async handler (`async_handler` in kernels.cpp) that records the first asynchronous error; `sk_wait` checks it after `wait_and_throw` and reports `GPU failure (asynchronous)` naming the kernel submitted last when it was recorded (the error belongs to some earlier submit). A `std::set_terminate` backstop (kernels.cpp) turns a SYCL exception that escaped every guarded entry (an `sk_*` called outside the two entries, as the kernel tests do) into `error: uncaught exception outside a guarded GPU entry` and exit 1; the tests treat that text as a failure. Entries nest (a wrapper calls its variant, `sk_mm_experts2` calls `sk_mm_experts`): `sk_enter` is a scope object whose outermost entry names the error, so a failure in `sk_attn` is reported as `sk_attn`, not as its variant. `SLUICE_TEST_SYCL_FAIL=escape:<kernel>` throws a non-SYCL exception that no guard catches, to reach the backstop; `oor:gpu_create` fails the creation of the backend. The host-only functions (`sk_iq3s_repack`, which runs on cache reader threads, `sk_iq3s_unpack`, `sk_experts_allow_mv`) have no `sk_enter`. Cost: one store and one predictable branch per entry (measured with tools/regress.py, results.md). The catch in `gpu_create` has the injection point `gpu_create`.

## Forward structure and per-layer flow

gpu_sycl.cpp mirrors record_a / handoff / record_b / record_head with the sk_* kernels, taking host pointers (weights, KV and state are the imported regions, activations one `map_shared` region, expert slots the `ec_acquire` pointers).

Per layer: part A up to the routing is enqueued and the CPU waits with `sk_wait` (with the default Level Zero v2 adapter a wait on any event of an in-order queue returns only when everything enqueued so far has finished; the legacy adapter, `SYCL_UR_USE_LEVEL_ZERO_V2=0`, returns after the event's own kernel: a Y5 option, not used; the shared expert is therefore enqueued after the handoff, `SLUICE_SYCL_HANDOFF=drain` enqueues it with part A), reads the ids, `ec_acquire`s, writes the pointer tables and tiles (up to `SK_TILE` members), and enqueues part B and the next layer's part A, then prefetches (batches of 1,024 tokens or more, governor off).

The prefetch calls in that flow are [expert-cache.md](expert-cache.md).

## Weight types and input formats (Q4.9b)

Each matrix reads its input in the format of its weight type, the pairing of `quant_input` in src/quant.c (`in_format` in gpu_sycl.cpp): Q8_0 weights read Q8_0 input (34-byte blocks of 32 values, here `q` and `d` arrays), the K-quants (Q4_K, Q5_K, Q6_K) and the IQ types (IQ3_S, IQ4_XS) read Q8_K (256-value blocks), BF16 and F32 weights read the float input (the BF16 kernels round it as the CPU does). Q8_0, Q8_K and the float rows of one input are `struct In`; `mm` picks the form its weight type reads and dies if the site did not make it. A site makes the forms its matrices need (`fmt_mask`): the layer's norm output (`a_head`: the fused norm and Q8_0 quantization when some matrix reads Q8_0, the plain norm otherwise, and a Q8_K pass into `qk0` when some matrix reads Q8_K), the post norm (the shared expert's gate and up), the DeltaNet's gated norm (rows of 128 values are not whole Q8_K blocks: the norm first, then the quantization of all rows), the attention's gate (`sk_ew_quant` takes the weight type, or `sk_ew` for a float consumer), the shared expert's hidden, and the output head. A model whose matrices are all Q8_0 (qwen35moe) takes exactly the earlier kernels in the earlier order: the golden outputs and `sycl_gpu` are unchanged.

`check_type` (at `gpu_create`) accepts the types the SYCL matrix kernels read: Q8_0, IQ3_S, IQ4_XS, Q4_K, Q5_K, Q6_K, F32 and BF16 (`gpu_sycl_type_ok`); every dense matrix of every layer, not only the experts, the router, the shared expert gate and the output, is checked now, with its input length (a multiple of 64 values for Q8_0, F32 and BF16, of 256 for the others). The routed experts of a layer must still be one type for gate and up, neither Q8_0 nor BF16 (`gpu_create` dies otherwise), and the router weights F32.

The embedding rows are decoded on the CPU into the residual (shared memory), by `quant_decode_row`, the function the CPU path uses (`gpu_sycl_embed`): the rows are the CPU's to the bit for Q8_0, Q5_K, BF16, F16 and F32, which `model_gpu_fit` accepts (any other type is refused with the type named). A device decode would gain nothing: a token's 2,048 values are far less work than the read of its row. qwen4exp is still refused on the GPU, with its hyper-connection message first (`model_gpu_fit`); the forward pass for it is Q4.9c to Q4.9f.

Tests: `sycl_dense_q4`, `sycl_dense_antirez` and `sycl_dense_q35` (`tests/test_sycl_dense.cpp`, [testing.md](testing.md)) run the backend's own dense path (`gpu_sycl_dense`) and embedding decode against the CPU on real weights; `kernel_sets` has the accepted types and the refusals.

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
