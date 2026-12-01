# Plan: 2026-11-gpu

> History. This file keeps Phases 9 and 10: the iGPU trial and GPU prefill as it was written (6 to 7 November 2026). The names of that time stay. For the plan that holds today, read [plan](../../plan.md).

## Phase 9: iGPU trial

Test whether the Arc 140V speeds up one operation enough to justify a second backend. This is a time-limited trial, not a port. Expert work stays on the CPU, because experts change every token and would mean many small GPU jobs per token.

The iGPU shares RAM and a power budget with the CPU, so a gain measured alone can disappear under full load.

1. Use the Phase 1 timers and Phase 7 context sweep to choose the largest candidate at the recommended context: attention at long context, the LM head, or prompt batches. Record why.
2. Check the toolchain. The Mesa Vulkan driver is present, and `glslc` is not. Do not install system packages, so ask the user if the trial needs a shader compiler that is not available in the repository or user space.
3. Build a standalone test of that operation in `tools/`, not in the engine. Use shared memory without copies if the driver allows it, and record whether it does. Verify its results against the CPU version on real tensors, within float rounding.
4. Measure the operation alone, then with the CPU running real inference at the same time. Use the Measurement rules, and include temperature and a sustained run of at least 15 minutes.

**Go/no-go:** estimate the whole-system result from the concurrent measurement. Integrate only if generation or prefill gets at least 25% faster at the recommended context, with no loss in the other, and sustained speed holds. Otherwise keep the test in `tools/`, record the numbers, and stop.

If it passes:

1. Add the offload behind a flag, with the CPU path unchanged and still the default.
2. Make the reference test pass with the flag on.
3. Repeat the sustained run from Phase 7.
4. Then decide the default from the numbers.

## Phase 10: GPU prefill and expert streaming

The GPU backend (`src/gpu.c`, results.md "GPU backend") is the default. The target context is 131,072. Prefill of the 1,314-token prompt, warm, 8 GiB cache, `-b 2048`: about 127 tok/s, of which NVMe reads are 17-28% warm and about 40% cold. GPU time is 74% matrix kernels, 11% DeltaNet update, and 6% input quantization. The user's priority is speed. Do the steps in order and measure each against the commit before it, alternated, under the Measurement rules.

### Step 1: prefill baseline

Add `exp_prefill` to `tools/bench.py`: the long prompt warm and cold, and an 8,192-token real prompt (`cat README.md docs/plan.md docs/results.md src/model.c`, first 8,192 ids, as in results.md Phase 9), at `-c 131072`. Run each with `--mem-target-gib 16` and with a fixed `--cache-mib 8192`. Record the governor's lowest cache: other programs on this desktop take up to 11 GiB, and the governor then shrinks the cache to 1.25 GiB, which turns prefill into I/O. Report prompt tok/s, first token, the `io` and `gpu` stages, hit rate and peak RSS.

### Step 2: load the next layer's experts during the current one

A batch of 2048 tokens uses nearly all 256 experts of every layer, so the next layer's misses are known before its routing. Today the GPU waits at each handoff while the CPU reads that layer's misses.

1. Add `ec_prefetch(c, layer, ids, n)` to `src/expert_cache.c`. It loads absent experts into slots without pinning them, never evicts a pinned slot (`take_slot` already takes only the unpinned LRU tail), puts each loaded slot where the next `ec_acquire` of that layer will hit it, and counts its reads in the stats. Keep the cache single-threaded: it is called from the decoding thread only.
2. In `gpu_decode_rows`, after signalling the GPU for layer L, call `ec_prefetch` for layer L + 1 on the same thread before waiting for its routing. The GPU's work between the two handoffs (layer L's experts, then layer L + 1's attention or DeltaNet) is about 100 ms or more per layer at 2048 tokens, so the reads overlap it. Prefetch layer 0 before submitting. Prefetch only for batches of at least `SCAN_MIN_TOKENS`, and only the experts not in cache, in descending order of `expert_counts`.
3. Room: the cache must hold two layers. If a pool has fewer than two layers' slots, prefetch only what fits without evicting experts that layer L still has pinned. Raise the governor's minimum (`model_cache_limits`) to two layers if the step's numbers need it, and record why.
4. Use the same overlap on the CPU path (`--cpu`) only if it is simple. It is not required.
5. Tests: in `tests/test_expert_cache.c`, prefetched data equals the file, pinned slots survive a prefetch, and a later acquire hits. The output of a long prompt must equal the output without prefetching byte for byte, since it changes only when data arrives. ctest, including `reference` and `reference_gpu`.
6. Measure Step 1 again. Expect `io` to move under `gpu`, and prefill to approach the all-experts-cached figure (142 tok/s at `-b 512`).

### Step 3: reads in flight

Write `tools/io_probe.c`: `O_DIRECT` reads of real expert parts from the model file, at queue depths 1-64 and with threads against raw `io_uring` (`linux/io_uring.h`, no liburing; see Working rules). Report GB/s against the device's rated 5 GB/s. If depth helps, move `load_task` reads to `io_uring` with one submission per layer. Do not change system settings (`max_sectors_kb`, mount options, `chattr`) without asking. A nodatacow copy of the model (17 GiB more disk, it would skip btrfs checksums) also needs the user's approval, like the repacked file. Test its read rate with the probe first.

### Step 4: tiled matrix kernels

`mm.comp` re-decodes each weight sub-block for every 8-token tile, so a 2048-token batch reads every weight about 256 times, mostly from cache. Write a tiled variant: a group decodes, for example, 32 rows × 32 values into shared memory as int8, holds 32-64 tokens of int8 input in shared memory, and accumulates with `dotPacked4x8EXT`, keeping the integer math exactly as now. Use it for batches, and keep `mv_*` for single tokens. Extend `tests/test_gpu.c` with a batch of about 100 inputs and with expert tiles, time with `GPU_CHECK_TIME=1` (only the last of 6 submissions counts, after the clock rises), then run `reference_gpu`.

### Step 5: XMX through cooperative matrices

The driver lists `VK_KHR_cooperative_matrix` (`vulkaninfo`, property `cooperativeMatrix`). Read the supported int8 × int8 → int32 shapes with `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`. The integer part stays exact if each K step covers one 32-value sub-block: multiply in int32, convert, then scale by the weight's row scale and the input's token scale before adding to a float accumulator. This is the largest change of the phase. Do it only after Step 4, and keep Step 4's kernel as a fallback.

### Step 6: DeltaNet and small kernels

`gdn.comp` runs 512 or 2048 tokens in order in 256 groups (32 heads × 8 blocks of 16 rows). Try `ROWS` 4 or 8 for more groups first. A chunked delta rule (llama.cpp `delta-net-base.cpp`) is the larger option. Fuse `quant.comp` into the producing norm where it is the next step (6% of prefill). The reference test decides any change of order.

### Go/no-go and record

Keep a step only if prefill gets faster with no loss in generation at 8K, 32K and 131K, and `reference_gpu` passes. Append commands and numbers to results.md, failures included, and commit each step.
