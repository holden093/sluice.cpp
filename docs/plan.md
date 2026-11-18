# sluice plan (formerly the engine plan)

This is the execution plan for an agent working in this repository. Read `AGENTS.md` and `README.md` first, then follow the phases in order.

## Goal

A CPU inference engine for this laptop that beats llama.cpp on generation speed, prompt processing, memory pressure and stability, with `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`.

## Current state

The CLI generates text while streaming routed experts from NVMe. It matches llama.cpp within llama.cpp's own numeric noise. There is no MTP, prompt reuse, server or context management.

Machine: Core Ultra 7 258V (`cpu0-3` P-cores, `cpu4-7` E-cores, no SMT), 30 GiB usable RAM, Crucial P3 Plus NVMe, btrfs with `compress=zstd:1`, Fedora Silverblue-based OS. Linux memory pressure data is available at `/proc/pressure/memory`.

### Baseline numbers

8 threads, one or two runs each, normal desktop running. Treat differences under about 10% as noise.

Long prompt: 1,314 tokens, then 300 greedy tokens generated past end of turn. This is the favourable case for generation.

| Engine | Expert cache | Peak RSS | Prompt tok/s | Generation tok/s | Generation hit rate |
|---|---|---|---|---|---|
| llama.cpp | n/a | not measured | 46.5 | 8.2 | n/a |
| Engine | 14.3 GiB | 14.8 GiB | 23.0 | 12.9 | 99.5% |
| Engine | 8.2 GiB | 10.3 GiB | 21.7 | 11.1 | 95.2% |
| Engine | 4.5 GiB | 6.6 GiB | 20.9 | 8.0 | 83.1% |
| Engine | 2.7 GiB | 4.8 GiB | 20.5 | 5.9 | 70.3% |

Natural prompt, cold start, 14.3 GiB cache, 300 tokens: engine 8.06 and 8.66 tok/s, llama.cpp 7.72 and 6.79. Cold reads were 5.7 GiB and 8-9 s of about 35 s, at a 95.8% hit rate.

Prompt throughput by batch size, 150 tokens. Engine figures subtract cold-cache I/O. llama.cpp had a warm page cache.

| Batch size | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| llama.cpp tok/s | 7.8 | 11.8 | 11.2 | 15.5 | 19.3 |
| Engine tok/s, compute only | 11.7 | 12.3 | 16.5 | 12.3 | 19.9 |

llama.cpp with MTP, context 8,192, 300 greedy tokens:

| Drafted tokens | Code tok/s | Gain | Acceptance | Prose tok/s | Gain | Acceptance |
|---|---|---|---|---|---|---|
| off | 8.03 | | | 8.23 | | |
| 1 | 10.80 | +34% | 90% | 9.80 | +19% | 70% |
| 2 | 10.40 | +30% | 83% | 8.80 | +7% | 59% |
| 3 | 12.08 | +50% | 75% | 8.67 | +5% | 44% |

llama.cpp's non-tiled kernels reach 28 tok/s on the long prompt against 46 with tiled kernels.

SSD with `O_DIRECT`, 1.39 MiB random reads: 1.65 GB/s at 1 in flight, 4.7 GB/s at 8 in flight. 128 KiB random reads: 0.33 GB/s at 1 in flight. The engine reaches 1.2-2.3 GB/s today.

## Decisions already made

Do not reopen these without asking the user.

- C, a custom engine. The CPU came first; since 2026-11-07, by the user's decision, the integrated GPU (`--gpu`, see results.md) is the default and `--cpu` the fallback. llama.cpp is only a test reference and a source for the math, and is never linked into the engine.
- KV cache and recurrent state stay in RAM.
- The MTP head is fully resident (about 0.4 GiB locked). Measure a smaller pool once in Phase 8, but keep this default unless the numbers clearly disagree.
- Context grows incrementally. The search must track both RAM and speed.

## Working rules

- Finish one phase at a time, in order. A phase is done only when its checks pass, with the output seen.
- New functionality gets a test. A bug fix gets a test that fails before the fix. `ctest` must pass and `tests/verify_reference.sh` must pass after every phase that touches decode results.
- Never tighten or loosen the thresholds in `tests/compare_logits.py` to get a pass. Results cannot be bit-exact: see `AGENTS.md`. To debug a divergence, use `tools/layer_diff.py`.
- Append each phase's commands, numbers and result to `docs/results.md`, including failures.
- Commit at the end of each phase with a short message. Do not push.
- Write all outputs inside the repository. Do not modify `reference/`, and do not contribute anything upstream.
- Do not install system packages. The OS is image-based, and `liburing-devel` is absent, so use raw `io_uring` syscalls (`linux/io_uring.h` is present) or threads.
- Keep to the simplest code that meets the phase. Update `README.md` and `AGENTS.md` when the structure changes.
- Stop and tell the user if a command waits on a permission prompt, a go/no-go gate fails, a check cannot pass after real effort, or a phase needs a decision listed under "Questions for the user".

## Commands

```sh
cmake -S . -B build -G Ninja && cmake --build build
ctest --test-dir build
tools/build_reference.sh                      # llama.cpp, ref_dump, llama-server, pinned commit
tests/verify_reference.sh Qwen3.6-35B-A3B-UD-IQ4_XS.gguf build
tools/bench_cache.sh <model> <prompt.ids> build/ref_dump
python3 -I tools/bench_mtp_reference.py reference/llama.cpp/build/bin/llama-server <model> 300
```

## Measurement rules

- Run each setting at least 3 times and report the median and range. Alternate engines rather than running one block after the other. The machine is a live desktop with a load average of 5-8 and can throttle.
- Before a run, record load average and package temperature. Use `build/` output for dumps, and delete large dumps when finished.
- Use realistic work. Phase 1 adds a fixed prompt set: code, prose, and an agent-style prompt with a long system prompt, stopping at end of turn. Past-end-of-turn text is allowed only when two engines must do identical work, and must be labelled.
- Always report whether a run was cold or warm. A new engine process always starts with an empty cache, but llama.cpp may have a warm page cache.

## Phase 0: Baseline commit

1. Review `git status`, then commit the current tree. `.gitignore` already covers the model, `build/` and `reference/`.
2. Create `docs/results.md` with the date and reference commit.

Check: `ctest` and `tests/verify_reference.sh` pass from a clean `cmake` build in a new directory.

## Phase 1: Measure

The rest of this plan rests on estimates that this phase replaces.

1. Add per-stage timers to `--stats`: routing, experts, DeltaNet, attention, LM head, sampling, I/O wait, and time waiting in the pool.
2. Add `--warm-tokens N`, which decodes N tokens before timing starts. It gives warm-cache measurements without restarting.
3. Add `--bench-fill-context N`: after a short real prompt, fill the KV cache to N cells by repeating real cells, and set the position. A real 128K prefill would take hours. Output after this flag is meaningless, so it must only be used for timing and must disable `--dump-*`.
4. Add the fixed prompt set in `tests/data/bench/`.
5. Replace the sampler's full `qsort` over 248K tokens (`src/main.c`) with top-k selection. It costs every sampled token, and greedy benchmarks hide it.
6. Repeat the batch-size table 3 times per size, warm. Explain the dips at sizes 2 and 4, or show that they are noise.
7. Measure generation speed at context 1K, 8K, 32K, 64K and 128K using `--bench-fill-context`.
8. Check `ATTN_SKIP` in `src/model.c`: count how many values it skips and whether results change with it disabled. Keep it only if the reference test passes without a loss.

Check: results recorded, including the LM head's share of a token, attention's growth with context, and sampling cost. The reference test passes.

Revise later phases if the numbers contradict their assumptions, and record why.

## Phase 2: Rollback

Prompt reuse and MTP both need this.

1. `model_decode` keeps recurrent and conv snapshots for the last `n_keep` tokens of a batch. Conv state is cheap (96 KiB per layer). Recurrent state is 63 MiB per snapshot over 30 layers, so copy only when `n_keep` is above 0.
2. Return `h` for each row (the state after `output_norm`), and compute logits per row on request. Verification stops at the first mismatch, so later rows must not pay for the LM head.
3. Add `model_rollback(n)`, restoring KV position and states.
4. Add `model_state_save` and `model_state_load` for recurrent state, conv state, position and token history.

Check: a new test decodes `[a, b, c]`, rolls back 2, and decodes `[b, c]`. Its logits must match decoding `[a, b, c]` directly, within float rounding. With `n_keep` = 0, speed must not change measurably.

## Phase 3: Prompt reuse

Agent turns resend almost the same prompt, so this should be the largest visible gain in prefill.

Recurrent state cannot rewind to any position, so reuse works through checkpoints.

1. Keep checkpoints of recurrent and conv state at the end of each prompt and at fixed intervals. Limit them by a memory budget. Each costs about 63 MiB.
2. On a new prompt, find the longest common token prefix, restore the latest checkpoint within it, set the KV position, and decode only the rest.
3. Add `--prompt-cache FILE`, which saves token history, KV cells and checkpoints to disk between runs. Avoid rewriting unchanged KV data on each save, to limit SSD writes.
4. Include a model file identity check, so a stale cache is refused.

Check:
- A test compares logits from a reused prompt against the same prompt decoded from scratch, within float rounding.
- A corrupt or stale cache file is refused with an error.
- A second run with one changed final message processes only the changed part. Report seconds to first token before and after.

## Phase 4: Hot experts

### 4a. Remember them between runs

1. Count expert use per layer, and save counts on exit to a file beside the prompt cache, with a model identity check.
2. Add `--preload-mib N`, loading the hottest experts in parallel before the first decode. Begin with blocking at startup: about 8 GiB at 4.7 GB/s is about 2 s. Move it to the background only if startup delay matters in practice, because that needs locking in the cache.

Check: on a cold process, generation I/O time on the natural prompts falls by at least half, and a test covers a missing or mismatched counts file.

### 4b. Eviction policy

1. Record traces with `--dump-experts` on the fixed prompt set. Each token writes 8 ids per layer, in layer order, and the final layer of a batch covers only its last token.
2. Write `tools/sim_cache.py` to replay traces through LRU (with the current scan protection), an LFU variant and a recency-frequency hybrid, at 2.7, 4.5 and 8.2 GiB.
3. Compare hot sets across code and prose.
4. Implement a new policy only if the simulator shows at least 3 points of generation hit rate at 4.5 GiB, without a loss at 8.2 GiB.

Check: the simulator reproduces the real engine's LRU hit rate within 1 point, and any new policy matches the simulation within 2 points in a real run. If no policy qualifies, record that and move on.

## Phase 5: Prompt kernels

Target: the long prompt at 40 tok/s or better with a 14.3 GiB cache, measured warm for I/O separately. The reference reaches 46 this way.

1. Read `ggml/src/ggml-cpu/tiled/tiled.cpp` for the approach.
2. Add multi-row kernels for an expert with many routed tokens, for IQ3_S, IQ4_XS and Q6_K, and for Q8_0 matrices. Decode a weight row once and apply it to several inputs, with cache blocking.
3. Use them only where Phase 1 shows the time goes, and only above a measured break-even number of rows.
4. Reduce per-operation thread overhead if Phase 1 shows pool wait is significant.

Check: the reference test passes. A kernel test compares every new kernel with the existing single-row one on random and edge-case data. Single-token generation must not get slower.

## Phase 6: Prompt I/O

Target: at least 3.5 GB/s during prefill at caches of 8.2 GiB and smaller.

1. In multi-token batches, read the next layer's likely experts while the current layer computes. Compute threads handle reads today, so this needs a dedicated reader using `io_uring` or a thread.
2. Evict each layer's prompt-loaded experts after use, keeping the existing scan protection.
3. Test batch sizes of 512, 1024 and 2048, since larger batches should re-read less. Scratch memory also grows with batch size, so report it.
4. Only if the target is missed: add `tools/repack.c`, writing a private model file with each expert's three parts adjacent and page-aligned, so each expert is one read. It costs another 17 GiB on disk, so ask the user first.

Check: the reference test passes, RSS stays within budget, and the prompt time improves by a measured amount.

## Phase 7: Memory governor and context growth

1. Allow the expert cache to shrink and grow while running, by evicting and releasing pages.
2. Add `--mem-target-gib N`, covering fixed tensors, KV, snapshots, checkpoints and cache. KV has priority: as it grows, the cache gives way, down to its minimum of one layer per expert size.
3. Watch `/proc/pressure/memory` and `MemAvailable`. Under pressure, shrink the cache before the desktop is affected, then allow slow recovery.
4. Replace the `prompt + n_predict` startup check with growth up to `-c`. When context is full, end generation cleanly with a clear message. Compaction belongs to the future server work.
5. Sweep context at 32K, 64K, 96K and 128K, and report RSS, tok/s, hit rate and desktop pressure.

The result is a recommended default: the largest context that stays above the speed floor and under the memory target. See "Questions for the user".

Check: a test covers the governor's shrink and grow with the cache unit test's synthetic file. A stress run with a memory-hungry program alongside shows the cache shrinking, no OOM kill and no significant pressure. A 2-hour sustained run shows speed and temperature over time, which is also the first real measure of stability.

## Phase 8: MTP

### How MTP works

From `common/speculative.cpp` and `src/models/qwen35moe.cpp`. This model has one head, run repeatedly.

The head is one attention + MoE block (layer 40) with its own KV. Its input for token `x` at position `p` is `x` paired with `h`, the hidden state from the previous position, after the output norm.

1. **Catch-up.** Every token the main model decodes, prompt included, also goes through the head with the main model's `h` from one position earlier. The first token of a sequence uses a zero `h`.
2. **Draft.** Starting from the last token and the latest `h`, the head predicts a token and its own next `h`, up to `n_max` times.
3. **Verify.** The main model decodes `[last, d1 .. dn]` as one batch. Sample at each position in order and stop at the first token that differs from the draft. The sampled token there is kept, so the output distribution does not change.
4. **Roll back** rejected tokens from the main KV, recurrent state, conv state and head KV.

Costs to expect, from dot-product counts unless Phase 1 replaces them: the LM head is about 2.0M block dots against about 3.9M for a token's routed experts, so a draft step costs about a quarter of a token. Head KV is 2 KiB per token of context. Snapshots at `n_max` = 3 are about 190 MiB. Prompt time rises by about 5%, because the head runs on every prompt token and the last layer can no longer skip its FFN on non-final tokens.

### Steps

1. **Load the head.** Add Q3_K and Q4_K dot products and BF16 gate tensors. Layer 40 is skipped unless `--draft-max` is above 0. Its experts are loaded fully into a dedicated pool. Check: kernels match ggml's generic versions, and the reference test passes.
2. **Forward pass and catch-up.** Implement `graph_mtp`. Run catch-up after verification, on accepted rows only: llama.cpp runs all rows then removes the rejected ones, so this saves work with the same final state. Add head KV and `h` to saved prompt state. Check: extend `tools/ref_dump.cpp` to drive an MTP context, linking `libllama-common` for `common_batch` if the public API is not enough. Compare head logits and `h` per step with the noise-floor method.
3. **Draft loop.** Add `--draft-max N` and report drafted and accepted tokens in `--stats`. Check: greedy output has the same tokens as `--draft-max 0`, apart from what the noise floor allows. Acceptance on code and prose is within 5 points of the llama.cpp table.
4. **Decide.** Run the llama.cpp table on the engine at 8.2 and 4.5 GiB, cold and warm, on code and prose. Also compare a smaller head pool once.

   **Go/no-go:** at an 8 GiB cache with the best fixed draft length, MTP must gain at least 25% on code and lose nothing on prose. If it misses, keep it behind the flag, default it to off, report why, and skip step 5.
5. **Adapt.** Choose the draft length each round from recent acceptance and recent cache misses, and test a confidence cutoff. Keep a change only if it beats the best fixed setting on both prompts. Then set the default.
6. **Repeat at long context.** Rerun step 4 at the Phase 7 default context, because attention costs grow on both the main model and the head. Update the Phase 7 recommendation with MTP on.

### Optional experiments

Try these only if Phase 1 shows the LM head is a large share. Keep one only if the numbers support it.

- **Partial LM head for drafts.** Score only frequent tokens while drafting. A wrong draft only costs a rejection, and verification still uses the full head.
- **Bound on verification.** Skip unscored tokens in greedy mode when a bound proves they cannot win. It must not change results, and it could speed up generation without MTP.
- **Bounded head KV.** Keep only recent tokens in the head's KV, and measure the acceptance loss.
- **Read-ahead from drafts.** Use the draft's routing to load experts early, if routing proves predictive.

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

## Final deliverable

When all phases are done:

1. Update `README.md` with final results and recommended settings.
2. In `docs/results.md`, give the same comparison as the Baseline tables, under the Measurement rules, and say plainly which of the four goals were met.

## Out of scope

The server or OpenAI API, chat template parsing, tool calls, repetition penalties, vision, the NPU, multiple sequences, and iGPU work other than Phase 10 and the user-approved GPU backend. The server is the natural next project, so keep `model.h` free of CLI assumptions.

## Questions for the user

The agent should use these defaults and record them in `docs/results.md`, and stop to ask only where marked.

| Question | Default | Ask first? |
|---|---|---|
| Lowest acceptable generation speed for choosing the context size | 8 tok/s, matching llama.cpp without MTP | No |
| Memory target | 16 GiB in total, which leaves the desktop room | No |
| Repacked model file (17 GiB more on disk) | Not created | Yes |
| Shader compiler for the iGPU trial, if none is available without installing system packages | Not installed | Yes |
| Any change to a decision listed under "Decisions already made" | Keep | Yes |

## Known small issues

Fix these when working in the code nearby.

- `ec_destroy` does not unmap the cache memory, and `load_ctx.dest` is unused beyond being written.
- `ec_acquire` allocates on every call, on the hot path.
- `vec_sigmoid` and `vec_softmax` are scalar, and routing's top-8 selection is a slow nested loop.
- `model_decode` allocates its layer buffers on every call.
- `rope_apply` recomputes `powf`, sine and cosine per head, and these can be computed once per position.
