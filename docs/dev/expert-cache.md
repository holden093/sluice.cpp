# Expert cache

**Expert cache.** A fixed pool of slots in RAM, filled with `O_DIRECT` reads, so page-cache eviction cannot slow it. The detailed notes follow, moved without loss from the project notes: layout, slots and readers; prefetch and read-ahead; the room rule and budgets; depth, quota and the ordering key; pages and pieces; the repack hook; and the cache split. Measurements quoted here are in [../results.md](../results.md); operator settings are in [../runbook.md](../runbook.md).

## Layout, slots and readers

`src/expert_cache.c`: O_DIRECT expert cache. One cache has one slot size. Batch reads and prefetches use 32 reader threads per cache (`EC_READERS`, all CPUs); single-token reads use the pool.

## Prefetch and read-ahead

During a GPU prompt batch of at least 1024 tokens (`PREFETCH_MIN_TOKENS`, gpu_sycl.cpp), and only without `--mem-target-gib`, it reads experts ahead while the GPU runs the current layer, without blocking the decoding thread: `ec_prefetch` / `ec_prefetch_ahead` pick the slots and update the tables on the decoding thread, queue the reads (a queue in the cache struct, claimed task by task by the 32 readers) and return; `ec_acquire` waits for the reads of its own layer and the earlier ones (`ec_prefetch_wait` waits for all; `ec_prefetch`, `ec_set_slots`, `ec_flush_frees` and `ec_destroy` call it first), so no table is touched while a reader writes a slot.

Stats `prefetch_seconds` (busy time of the queue, added at a wait) and `prefetch_wait_seconds` (time the decoding thread was blocked).

`SLUICE_PREFETCH_BLOCKING=1` makes every prefetch wait for its reads (the old behaviour, used by tests).

The SYCL backend that calls these prefetch and acquire points is [gpu-backend.md](gpu-backend.md).

## Room rule and budgets

`ec_prefetch_ahead` keeps the slots earlier calls read ahead (`ahead` flag: not eviction victims, counted in the room rule, which also keeps a layer free for the next acquire; an acquire of layer L drops the unused ones of layers <= L) and protects the resident experts of the layer it is called for (`protect` flag, same status, until an acquire of that layer or a later one), so read-ahead never evicts anything resident for the layers up to the farthest one read ahead.

Budget at every call: pinned layer + slots held for the layers ahead (read ahead and unused, protected) + this call's loads <= n_slots, and <= n_slots - n_experts when the call is for a layer other than the expected next acquire (`expect`: the layer after the last acquired one, wrapping; the SYCL backend sets it to 0 with `ec_expect_next` before the first read-ahead call of a batch), protection and loads both stop where the budget ends; so an acquire of the expected layer finds n_experts slots that are free or neither read ahead nor protected, at any cache size from n_experts slots and any depth (a call with no room reads nothing, no die).

An acquire of any other layer (`--preload-mib` acquires only layers with picks) first waits for all reads and drops every read-ahead slot and protection (`ec_readahead_dropped` counts them, printed at ec_destroy under `SLUICE_GPU_TIMING`; 0 in normal passes).

An `ec_acquire` of a layer other than the expected one is the safety net described above; `ec_expect_next` must be called before the first read-ahead call of a batch.

## Visits and layers (schedule order)

The cache orders by **visits** and identifies weights by **layers**. `ec_create_visits(..., n_visits, visit_layer)` gives the cache its visits in schedule order (`visit_layer[v]` is the cache-local layer of the v-th visit of this cache; a layer may appear again, a revisit); `ec_create` is the plain case, one visit per layer in layer order. A request (`ec_acquire`, `ec_prefetch`, `ec_prefetch_ahead`, `ec_expect_next`) names a visit; the visit's layer gives the weights (the file spans), the slot map (a revisit finds the experts of the layer's earlier visit resident: hits), the repack hook's layer, `ec_set_key` (per layer) and the quota identity. Everything that was ordered by layer is ordered by visit: an acquire waits for the reads of visits <= its own and drops the unused read-ahead of visits <= its own (a slot read ahead for a later visit of the same layer stays: `slot.visit`), protection of resident experts lasts until an acquire of a visit >= the one they are held for (held for a later revisit as well: the larger visit), `expect` is the next visit and wraps at the cache's last visit (so after the revisit of a layer comes the next visit, not the layer after it), and `layer_pend` counts unfinished reads per visit. **Quota:** `ec_layer_quota` = (slots - 2 x experts) x visits of the layer / visits of the cache, at least 1: a layer visited k times weighs k (one visit each: (slots - 2 x experts) / layers, as before). With one visit per layer in layer order (qwen35moe) every decision is the one made before: the cache statistics of fixed runs (1,314 + 64 tokens at `--cache-mib` 600, 2048, 8192) are identical (docs/roadmap/epic-evidence/E4c/7). The model builds each cache's visits from the schedule (`visit_cache`, `visit_local`, `layer_visit0` in model_impl.h); the CPU forward pass acquires by the schedule position, and the cache split (`create_caches`) still keys the pools by physical layer. `tests/test_expert_visits.c` runs a 0 1 2 1 3 schedule.

## Depth, quota and the ordering key

Depth and quota per cache (`cache_policy` in gpu_sycl.cpp, from slots / experts per layer = layers' worth w): depth min(`PREFETCH_AHEAD` 3 or `SLUICE_PREFETCH_AHEAD`, max(1, floor(w) - 2)), quota on when q >= experts / 8 (`SLUICE_SYCL_QUOTA` 0/1 forces, `SLUICE_PREFETCH_AHEAD=0` or `SLUICE_SYCL_CLASSIC_BELOW=w` use the Y4 pattern of `ec_prefetch`); at `--cache-mib 600` (w 1.7) that is depth 1 with the quota off, and the candidate order and the victims follow the same key as Y4's counts: the cold 1,314 prompt with a counts file reads as many GiB as Y4 (2.45 GiB, hit 79.1% with the same file), without one 3.60 GiB (69.2%), also as Y4; forcing depth 3 there reads 10.6 GiB instead of 2.4 and runs 232 vs 336 tok/s.

Per-layer quota (`ec_set_quota`, called only by gpu_sycl.cpp for batches of >= 1,024 tokens with no governor; the governor and a CPU-only build keep the Y4 rules, a batch load is the next victim): during batches (in_batch acquires, both prefetch calls) a victim comes from a layer holding more than q = (slots - 2 x experts) / layers, the lowest-key expert first (`ec_set_key`; the one key, `g->key` in gpu_sycl.cpp, is `(m->expert_counts << 32) | session token count`: the persistent counts first, as in Y4, so a loaded `--expert-counts` / `--prompt-cache` file counts, the session's counts break ties; it also orders the read-ahead candidates, descending then id, and the cache keeps no other order), ties the coldest, never a pinned, read-ahead or protected slot; a batch load into a layer within its quota is kept (not pushed to the cold end); single-token decodes keep the global LRU.

Every layer then re-reads about the same share per prompt (layers 22-39 no longer re-read their whole 0.35-0.44 GiB), and the resident set after a prompt favours the hot experts (generation hit rate 95.0 vs 94.1% after the 1,314-token prompt); `ec_prefetch` (the classic path) drops the previous run's unused slots as before, and the next acquire waits for all of it.

Eviction is LRU, except that an expert first loaded during a multi-token batch is evicted first, so a long prompt cannot flush the hot set.

`sk_order_key` (sycl_kernels.h) builds the expert ordering key for both gpu_sycl.cpp sites; ctest `sycl_gpu` T9 tests the helper and T10 the keys sluice holds after real decodes (`gpu_sycl_order_key`, gpu_sycl_test.h).

## Pages, pieces, grow and shrink

The next acquire frees the unused slots but keeps their pages (releasing pages of memory the GPU imports stalls its next job); only a shrink (`ec_set_slots`) returns them.

With `SLUICE_SYCL` (and a device) the cache has no single region (a fixed cache, `model_params.fixed_cache`, has all its pieces made at load by `ec_preallocate`, in parallel by 4 allocator threads, so no import happens during a prompt; with the governor pieces grow lazily and `reserve_fresh` makes the pieces a load needs in parallel before its slots are taken; `pmu` protects the piece table): its slots live in 64 MiB pieces allocated when first needed (`ec_use_shared_pieces`, `ec_slot_ptr`; `ec_memory` dies).

A piece is sluice's own locked anonymous mapping (`map_shared`: `map_locked`, `mlock2(MLOCK_ONFAULT)`, like the host cache) imported once into Level Zero at the same address, never a re-import: it counts in RSS and cannot be swapped (`sycl::malloc_shared` pieces were swapped under memory pressure and `mlock` is a no-op on them), and a free (`unmap_shared`) leaves the process at once.

A shrink only empties the pieces above the kept ones (clearing map, slot, LRU, free-list and prefetch entries) and puts them on a pending list; `ec_flush_frees` frees them, and runs only at the end of `model_decode_rows`, so a free never lands inside a forward (a free of a malloc_shared piece waited for all GPU work in the context; an import release does not, but the rule stays).

Never free from the governor tick or inside a forward.

A grow before the flush takes pending pieces back.

Expert cache pieces cost ~28 ms each (`map_locked` + the Level Zero import, made one after another at load) and an import stalls the GPU, so a fixed cache has all of them made at load (`ec_preallocate`, `fixed_cache`; ~13.9 GiB resident at 8192 MiB) and the governor mode makes them in parallel before a load needs them (`reserve_fresh`).

## Idle release and regrow (E5.2)

`ec_idle_release(c, floor_slots)` (GPU idle, nothing pinned: else it returns -1 and changes nothing; a second call returns -1) remembers the slot limit and the live pieces, shrinks with `ec_set_slots` (never below `n_experts` slots, one layer's experts) and flushes the emptied pieces at once with `ec_flush_frees` (a new call site: until now the flush ran only at the end of `model_decode_rows`, which an idle session never reaches). `ec_regrow_begin(c, max_slots)` restores the limit (or at most `max_slots`: the governor's budget) and wakes the allocator threads for the pieces that were live (no wait); `ec_regrow_wait` returns when they are. The regrow of 113 pieces (7.1 GiB) takes 3.8 to 4.4 s on four allocator threads (measured, E5/2/round-2): almost all of it is the import (about 130 ms per 64 MiB piece, 14 to 15 s summed over the threads; the driver pins and zero-fills the pages), `mmap`+`mlock` is 1.5 to 2.2 s summed; the two per-piece figures agree and the scaling was measured in E5.3 (113 pieces, 7.1 GiB, one run each, AC on, PL1 35 W, load 2.1 to 3.7 at the start): with 1, 2, 4 and 8 allocator threads per cache the regrow took 3.01, 3.16, 3.22 and 3.43 s, while the import time summed over the threads grew 3.05, 5.03, 11.4 and 24.5 s: threads do not shorten the regrow, they only wait for each other (the single thread already makes a piece in 27 ms, the old 28 ms). Not our code: `import_one` runs outside the module's lock (`g_mu` guards only the bookkeeping) and nothing in `expert_cache.c` is held across `piece_alloc`. The cost is the pages being made: with `SLUICE_TEST_PREPOPULATE` (`madvise(MADV_POPULATE_WRITE)` before the import) the Level Zero import itself takes 0.05 s for all 113 pieces on one thread and the time moves to the populate (2.75 s summed on one thread, 7.3 s on four: the kernel populates and zeroes about 2.5 GB/s whatever the thread count). So the regrow is bound by page population (about 7.1 GiB in 3 s), serialized below us (the kernel's memory cgroup charge or zeroing under the scope the test runs in, or the driver's pin); no change was made: more threads do not help, an earlier start (the first key) already hides it, and E5.4 should look at huge pages (`MAP_HUGETLB` or a populated THP range) and at a run outside a cgroup before anything else. In the plain (non-shared) mode the pages of the shrunk slots are given back and come back when read. `model_release_cache(floor_bytes)` (model.c) does it for every cache and trims the scratch arena, dies inside a decode (`m->decoding`), returns the resident bytes given back; a release after a regrow that was begun and not awaited (a key typed and erased) completes that regrow first and gives the cache back again; `model_regrow_start/start_to/wait/cache` (a second start does nothing and does not reset the clock; `model_cache_given_back` is released with no regrow begun, what the status bar and `/stats` show); `model_decode_rows` regrows a released model by itself before the forward, so no piece is imported inside a forward (`SLUICE_TEST_ASSERT_NO_IMPORT` checks the import count around a decode). `model_set_cache_budget`, the governor's only door, keeps the request while released or regrowing and applies the last one when the regrow is complete (an API contract for callers other than the governor: in the program the governor's ticks run only inside decodes and `mem_tick_fn` returns while released, so pressure during a release is seen through `cap` at the regrow and by the first tick after it; only `idle_release` exercises the pending path) (the end of `model_regrow_wait`, before any forward); `model_set_regrow_hooks` gives the regrow the governor's budget (`cap`: whoever starts the regrow, a key, a turn or a decode) and tells it when it is complete (`done`: `gov_restart_wait`). The UIs call it from `term_idle_set` (term.c: the idle clock of the wait for input, `term_idle_busy` stops it during a turn; the first byte of a new message calls the regrow before the byte is handled, but an escape sequence and a line that starts with `/` do not); the server (E7) uses the same four calls between requests. A kernel note: freeing a piece waits for the GPU (`sycl::free`), which is why the release needs the GPU idle, and the container driver's unmap-within-a-second rule (`SLUICE_SYCL_UNMAP_DELAY_MS`) is unchanged.

## Repack hook

**Repack hook (Y5f):** `ec_set_repack(cache, fn, ctx)` makes `load_part` call `fn(ctx, layer, part, data, bytes)` on the reading thread right after each part's read and before the read counts as finished (pool tasks, reader threads, prefetch, read-ahead alike), so every acquire or wait that returns has hooked bytes in all its slots, once per read (a slot read again for another expert is hooked again); `ec_repacked` says a hook is set (the CPU path in model.c dies on such a cache); `expert_stats.repacks` counts the calls.

It must be set before the first read.

The planar IQ3_S gate/up repack that is set through this hook is in [sycl-kernels.md](sycl-kernels.md).

## Cache split (create_caches)

`create_caches` (SYCL build only, `SLUICE_FULL_SMALL_CACHE=0` turns it off) gives a slot-size group of at most 2 layers slots for all its layers when that grows it and the groups together take at most 1/8 of `--cache-mib` (8192 MiB: layers 34 and 38 get 512 slots, taken from the big cache, 5301 -> 5035 slots; 600/2048/4096 MiB unchanged), so a prompt pass no longer re-reads them (stall 80 ms + 12 ms -> 0).

At 8192 MiB 5301 + 286 + 256 slots become 5035 + 512 + 256, at 10240 MiB 6626 + 358 + 256 become 6444 + 512 + 256; 600-4096 and 16384 MiB are unchanged.

A CPU-only build's split is unchanged.
