# Results

Note (Y6): the project is now called sluice (binary `build/sluice`, settings `SLUICE_*`, SYCL the default build, the Vulkan backend removed). The sections below are history and keep the names of their time: the binary `engine` (`build/engine`, `build-sycl/engine`), the `ENGINE_*` settings and the Vulkan backend.

Paths under `docs/roadmap/` in this history are the author's working notes and evidence; they are not published with the repository.

Started 2026-11-06. Reference: llama.cpp commit `669204ee2b9004845b34f26466a91d003edc98aa`.

Model: `models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`.

Defaults from "Questions for the user" in `docs/plan.md`, used unless noted: speed floor 8 tok/s, memory target 16 GiB, no repacked model file, no shader compiler installed, decisions under "Decisions already made" kept.

## Phase 0: Baseline commit

Commit `15bb26e`. Clean build in a new directory:

```sh
cmake -S . -B build-clean -G Ninja && cmake --build build-clean
ctest --test-dir build-clean
tools/build_reference.sh build-clean
tests/verify_reference.sh models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf build-clean
```

`ctest`: 1 of 1 passed. Reference test: PASS.

| Metric | Engine | Noise floor |
|---|---|---|
| Routing match | 0.8594 | 0.8340 |
| Min layer cosine | 0.985978 | 0.986164 |
| Min logit cosine | 0.996071 | 0.995361 |
| Top token match, 17 steps | 1.0000 | 1.0000 |

## Phase 1: Measure

Added stage and pool timers to `--stats`, `--warm-tokens`, `--bench-fill-context`, the prompts in `tests/data/bench/`, a top-k sampler in `src/sampler.c`, and `tools/bench.py`. Commands: `python3 -I tools/bench.py stages|batch|context 3`. All runs: 8 threads, 3 alternated rounds, median (range). Load was 7-10 throughout, including the user's unrelated test runs, so ranges are wide. llama.cpp ran with `REF_NO_DUMP=1`, since its dump callback splits the graph.

### Generation time per token

Warm, context 1,024 filled, 8.2 GiB cache, 14.47 tok/s (14.07-16.15):

| Stage | ms/token |
|---|---|
| DeltaNet | 22.8 |
| Experts | 21.4 |
| Attention | 8.0 |
| I/O (99.0% hit rate) | 5.8 |
| LM head | 5.4 |
| Sampling, greedy | 0.4 |
| Main-thread pool wait, overlaps the above | 13.1 |

- **LM head:** about 8% of a token, or 5.4 ms, against 21.4 ms for routed experts. The dot-count estimate was about half of the experts' work, and it measures closer to a quarter. The optional LM head experiments in Phase 8 are not justified.
- **Sampling:** top-k costs 0.26 ms per token against 38.25 ms for the full sort it replaced (`build/test_sampler`), which matters for every non-greedy token.
- **Pool wait:** 13.1 ms per token in this run, medians of 26-79 ms in the realistic runs below, and up to 415 ms in contended runs. Generation is sensitive to other load: code cold ranged from 1.95 to 9.54 tok/s while the pytest runs were active.

### Attention against context

8.2 GiB cache, 60 tokens, warm, using `--bench-fill-context`:

| KV cells | Gen tok/s | Attention ms/token | KV scan ms/token | Hit rate | Peak RSS GiB |
|---|---|---|---|---|---|
| 1,024 | 14.47 (14.07-16.15) | 8.0 | 3.1 | 99.0% | 10.11 |
| 8,192 | 9.11 (8.98-10.29) | 39.5 | 33.3 | 96.8% | 10.28 |
| 32,768 | 4.87 (4.73-4.91) | 140.7 | 135.4 | 96.9% | 10.75 |
| 65,536 | 2.81 (2.81-2.88) | 280.2 | 274.6 | 96.8% | 11.37 |
| 131,072 | 1.49 (1.37-1.59) | 579.6 | 572.8 | 97.4% | 12.62 |

The scan grows linearly, about 4.3 ms per 1,000 cells per token. It dominates beyond about 8K cells.

### Realistic prompts

8.2 GiB cache, context 8,192, stopping at end of turn. Warm means `--warm-tokens 500`.

| Prompt | Prompt tok/s | Gen tokens | Gen tok/s | Gen hit rate | Gen I/O ms/token |
|---|---|---|---|---|---|
| code, 32 tokens, cold | 11.47 (7.12-11.58) | 300 | 7.68 (1.95-9.54) | 95.1% | 31.1 |
| code, warm | 18.74 (18.54-21.01) | 300 | 7.39 (2.22-10.93) | 96.6% | 17.6 |
| prose, 30 tokens, cold | 10.40 (6.84-10.77) | 300 | 7.11 (6.68-11.42) | 96.8% | 21.8 |
| prose, warm | 16.60 (15.87-16.83) | 300 | 9.24 (8.41-14.33) | 99.4% | 5.1 |
| agent, 1,253 tokens, cold | 24.31 (23.40-26.64) | 39 | 8.89 (7.43-9.32) | 90.2% | 33.9 |
| agent, warm | 26.53 (25.65-28.46) | 39 | 10.88 (8.01-10.89) | 90.3% | 28.8 |

### Batch size

150 prompt tokens, warm. The engine had a 100% hit rate. llama.cpp had a warm page cache.

| Batch size | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| llama.cpp tok/s | 11.47 (10.89-13.20) | 19.52 (17.40-20.58) | 18.89 (17.41-19.38) | 22.89 (22.46-23.67) | 27.44 (26.06-27.55) |
| Engine tok/s | 17.85 (11.30-18.50) | 22.22 (18.14-25.38) | 23.04 (19.62-28.43) | 23.62 (20.20-30.68) | 26.81 (26.39-34.18) |

The engine's baseline dips at sizes 2 and 4 do not reproduce: it now rises steadily, so they were noise, probably from one run each and cold-I/O subtraction. llama.cpp's 2-to-3 step is inside the overlapping ranges.

### ATTN_SKIP

It skipped only 0.13-0.24% of values, not "most of the cost" as its comment claimed. Speed with it off was within noise (context 1,024: 15.49 against 14.24 tok/s; context 32,768: 4.64 against 4.74). The reference test with it off gave the same four metrics as with it on, to the printed digits, and passed. Removed.

### Small issues

- Fixed: `ec_destroy` unmap, unused `load_ctx.dest`, `ec_acquire` allocation, `vec_softmax` scalar, slow top-8 selection, `model_decode` allocation, `rope_apply` per-head recomputation.
- Not fixed, on purpose: `vec_sigmoid` stays scalar. A vectorized version gave a minimum layer cosine of 0.968365 against a floor of 0.986164 and failed the reference test. ggml uses libm's `expf` there. Thresholds were not changed.

### Plan revisions from these numbers

- **The 8 tok/s floor limits context to about 8K-10K cells today.** At 32K, generation is 4.87 tok/s. Phase 7's 32K-128K sweep can only pass if the KV scan gets much cheaper.
- **Added to Phase 5: a KV scan kernel.** Sixteen query heads share two KV heads, and each scans the whole KV separately, converting F16 each time. Handling all queries of a KV head per block of cells should reduce memory traffic and conversion. This is an unmeasured hypothesis, and it must pass the reference test.
- **Phase 5's pool item stays open.** Pool wait is significant, especially under other load.
- **Phase 8's optional LM head experiments are dropped**, since the LM head is only about 8% of a token.

## Phase 2: Rollback

Added `model_decode_rows` (snapshots for the last `n_keep` tokens, `h` per output row), `model_row_logits`, `model_rollback`, and `model_state_save`/`model_state_load`. `tests/test_rollback.c` runs on the real model.

| Check | Max logit difference (peak about 13.6) |
|---|---|
| Decode [p], [a, b, c], roll back 2, decode [b, c] | 0 |
| Roll back a whole batch | 0 |
| Roll back 1 of 3 kept | 0 |
| Last output row against direct decode | 0 |
| Middle output row against decoding only that far | 0 |
| State load, then decode | 0 |

A state whose KV cells were overwritten is refused. Generation with `n_keep` = 0 against the Phase 1 binary, `python3 -I tools/bench.py compare 3`, code prompt, warm, 8.2 GiB cache, load 5-7:

| Binary | Gen tok/s | Prompt tok/s |
|---|---|---|
| Phase 1 | 17.07 (16.96-17.84) | 33.16 (31.68-33.38) |
| Phase 2 | 16.79 (16.52-17.31) | 31.39 (29.68-32.29) |

The difference is within noise. `ctest`, 5 of 5 passed, including the reference test (routing 0.8508 against a 0.8340 floor, layer cosine 0.981601 against 0.986164, logit cosine 0.994497 against 0.995361, top token 1.0).

This quiet-machine run reached 17 tok/s, against 14.5 in Phase 1's context sweep at load 8, so load matters as much as many of the changes under test.

## Phase 3: Prompt reuse

Added `src/prompt_cache.c` and `--prompt-cache FILE`: checkpoints every 128 tokens and at each prompt's end, within a 1 GiB budget, which is 15 checkpoints at about 66 MiB each. When the budget is reached, older checkpoints are spaced more widely. The file has fixed offsets, so a save writes only changed cells and new checkpoints. It carries a model identity and CRC-32C checksums over the header, tokens, every KV cell and every checkpoint.

`tests/test_prompt_cache.c`, real model: logits after reuse, after a changed ending, from the live state and after loading the file all had a max difference of 0 from decoding from scratch. Refused with an error: another model, another version, and a corrupt header, token history, KV cell or checkpoint, and a truncated file. A second save with no changes wrote 0 bytes.

`python3 -I tools/bench.py reuse 3`, agent prompt of 1,252 tokens with its final message changed (the first differing token is number 1181), 8.2 GiB cache, 3 rounds, load about 8. Every process starts with an empty expert cache:

| Setting | Seconds to first token | Prompt s | Tokens reused | Cache file writes GiB |
|---|---|---|---|---|
| No cache | 39.66 (39.57-41.60) | 38.60 (38.54-40.60) | 0 | none |
| Cached | 6.70 (6.24-6.70) | 4.89 (4.81-4.90) | 1,152 | 0.12 |

This is 83% less time to first token. The cached run decoded 100 tokens. Reuse resumes from the latest checkpoint before the change, so up to 127 unchanged tokens can be decoded again. The first run, which fills the file, wrote 0.70 GiB in 0.68 s. `ctest`: 6 of 6 passed.

## Phase 4a: Remember hot experts

Added expert use counts per layer, `--expert-counts FILE` (default `FILE.counts` beside `--prompt-cache`), and `--preload-mib N`, which blocks at startup. A missing counts file starts empty. A corrupt or mismatched file is ignored with a warning, since it is only a hint. `tests/test_cli.sh` covers these, and that preloading does not change the output.

Counts came from one pass over code, prose and agent. `natural` was held out. Fresh process, 300 tokens, 3 rounds, load about 8, `python3 -I tools/bench.py preload_full 3`:

| Prompt, cache, setting | Seconds to first token | Gen tok/s | Gen I/O s | Gen GiB read | Gen hit rate | Peak RSS GiB |
|---|---|---|---|---|---|---|
| code, 8.2 GiB, cold | 3.86 (3.41-4.05) | 14.03 (13.71-14.25) | 4.51 (4.29-4.60) | 6.64 | 95.1% | 10.18 |
| code, 8.2 GiB, preload 8 GiB | 4.35 (3.86-4.37) | 14.68 (13.98-14.85) | 3.52 (3.50-3.58) | 4.93 | 96.3% | 10.19 |
| code, all experts, cold | 3.31 (3.06-3.32) | 13.11 (12.46-14.15) | 3.98 (3.87-4.46) | 5.70 | 95.8% | 12.03 |
| code, all experts, preload | 6.86 (6.16-8.42) | 15.24 (14.73-15.53) | 0.00 | 0.00 | 100.0% | 15.57 |
| prose, 8.2 GiB, cold | 3.81 (3.63-4.02) | 13.97 (13.15-14.52) | 3.08 (3.02-3.14) | 4.24 | 96.8% | 10.04 |
| prose, 8.2 GiB, preload 8 GiB | 4.32 (4.10-4.40) | 14.07 (13.77-15.42) | 2.01 (1.87-2.04) | 2.41 | 98.2% | 10.12 |
| prose, all experts, cold | 3.30 (3.26-3.30) | 13.68 (13.25-14.19) | 2.88 (2.86-2.96) | 4.21 | 96.9% | 10.57 |
| prose, all experts, preload | 6.69 (5.73-7.21) | 14.01 (13.97-17.42) | 0.00 | 0.00 | 100.0% | 15.57 |
| natural, 8.2 GiB, cold | 4.29 (4.00-4.37) | 13.35 (13.21-15.08) | 3.12 (2.77-3.13) | 3.92 | 97.1% | 10.10 |
| natural, 8.2 GiB, preload 8 GiB | 4.77 (4.47-4.85) | 15.03 (13.59-15.39) | 2.43 (2.39-2.46) | 3.28 | 97.5% | 10.16 |
| natural, all experts, cold | 3.58 (3.52-3.64) | 14.62 (13.20-15.18) | 2.72 (2.72-2.91) | 3.89 | 97.1% | 10.71 |
| natural, all experts, preload | 6.46 (5.93-7.65) | 15.84 (14.36-16.69) | 0.14 (0.12-0.16) | 0.08 | 99.9% | 15.69 |

**The check is met only with the full cache.** At 8.2 GiB, generation I/O falls 22-35%, short of the required half. An earlier 6 GiB preload gave 11-25% in `build/bench/preload.md`. With all experts resident (13.53 GiB, `--cache-mib 16000`), I/O falls to about zero, at a cost of 15.6 GiB RSS and 3-4 s more startup.

At 8.2 GiB a frequency count does not reach the target, because cold reads are mostly a long tail of rarely used experts. It also barely pays: about 0.5 s more to first token against about 1 s less generation I/O over 300 tokens. Preload stays opt-in. Its clear use is a whole-model preload when 15.6 GiB is acceptable.

Preload reached about 3-4.2 GB/s (6 GiB in 1.05 s when quiet), against 1.5-1.6 GB/s for generation misses. Generation misses read few experts at a time.

## Phase 4b: Eviction policy

Traces came from `--dump-experts` on code, prose and agent, 300-token limit, then `python3 -I tools/sim_cache.py trace.experts:N:512`. The real run and the LRU simulation agree to the printed digit at all nine points, so the 1-point check passes:

| Prompt | Cache MiB | Real LRU gen | Sim LRU gen | Sim LFU gen | Sim hybrid gen | Real LRU prompt | Sim LRU prompt |
|---|---|---|---|---|---|---|---|
| code | 2048 | 68.9% | 68.9% | 69.4% | 72.2% | 0.0% | 0.0% |
| code | 4096 | 86.1% | 86.1% | 84.8% | 86.1% | 0.0% | 0.0% |
| code | 8192 | 95.1% | 95.1% | 95.2% | 95.2% | 0.0% | 0.0% |
| prose | 2048 | 77.7% | 77.7% | 77.6% | 79.7% | 0.0% | 0.0% |
| prose | 4096 | 91.7% | 91.7% | 92.0% | 92.2% | 0.0% | 0.0% |
| prose | 8192 | 96.8% | 96.8% | 96.8% | 96.8% | 0.0% | 0.0% |
| agent | 2048 | 66.7% | 66.7% | 64.3% | 67.6% | 11.1% | 11.1% |
| agent | 4096 | 82.6% | 82.6% | 81.2% | 80.9% | 20.8% | 20.8% |
| agent | 8192 | 91.7% | 91.7% | 94.4% | 91.7% | 41.5% | 41.5% |

**No policy qualifies, so LRU stays.** At 4.5 GiB the best gain is hybrid on prose, +0.5 points, against the required 3. Hybrid's larger gain, +3.3 on code, is at 2.7 GiB, which is not the gate. Agent at 8.2 GiB gets +2.7 with LFU, but with 39 generated tokens and a loss of 1.4 at 4.5 GiB.

Hot sets differ by task. Across code and prose, 3,562 of 8,275 distinct experts used in generation are common (Jaccard 0.430). The hottest experts overlap very little: Jaccard 0.003 for the top 10%, 0.034 for the top 25%, 0.154 for the top 50%. In the code trace, 500 experts cover 45.6% of uses, 2,000 cover 78.3% and 4,500 cover 96.0%, and 1,051 of 6,725 are used once. This explains the limited preload gain in Phase 4a.

## Phase 5: Prompt kernels

**Machine state: from about 01:30 on 2026-11-07 the CPU was power-limited.** The battery reads 0% (critical, 6.3 V, charging at 1.7 W), and cores ran near 2.2 GHz under load. Phase 2's generation run reached 17 tok/s, and the same binary now reaches about 9. Alternated comparisons below are valid against each other, but absolute numbers are low and must be re-measured.

Changes:
- `IQ3_S` uses a hardware gather rather than scalar grid lookups. Integer results are identical.
- Four-input kernels for `IQ3_S`, `IQ4_XS` and `Q8_0` decode a weight row once. Used only with 4 or more inputs, so single-token generation keeps the single dots. `Q6_K` has none: it appears only in 3 of 40 layers' down projections.
- KV scan: all 8 query heads of a KV head scan together, split by cells and value slices across threads when there are few tokens. The KV is stored as `[head][cell]` for keys and `[head][slice][cell]` for values, so reads are contiguous.

Rejected: swapping row and token loops alone gave 32.85 (32.01-33.69) against 33.94 (31.32-36.56) tok/s, no gain, so reverted. Cache misses on weights were not the bottleneck. The polynomial `exp` in the attention softmax gave a minimum layer cosine of 0.978297 against a required 0.981164 and failed the reference test. With libm `expf`, all four metrics equal the previous run exactly, which also confirms the other changes are exact.

`tests/test_kernels.c`: every new kernel equals the single-input one exactly on random and edge-case data.

| Kernel | Single, ns per result | Four inputs, ns per result | Speedup |
|---|---|---|---|
| `Q8_0`, 2048 | 82 | 58 | 1.40x |
| `IQ3_S`, 2048 | 155 | 68 | 2.28x |
| `IQ4_XS`, 512 | 22 | 13 | 1.60x |

Against the Phase 4 binary, 3 alternated rounds, power-limited, load 9:

| Measure | Phase 4 | Phase 5 | Change |
|---|---|---|---|
| Long prompt tok/s, 1,314 tokens, warm | 19.37 (19.28-21.69) | 29.71 (29.61-30.62) | +53% |
| Experts in that prompt, s | 36.04 | 17.07 | -53% |
| DeltaNet in that prompt, s | 19.78 | 17.36 | -12% |
| Generation tok/s, 4K context, warm | 8.46 (8.01-8.57) | 9.24 (8.27-9.43) | +9% |
| Gen tok/s, 8K cells | 5.78 (5.71-6.49) | 6.45 (6.33-7.01) | +12% |
| Gen tok/s, 32K cells | 3.06 (2.95-3.12) | 4.28 (4.24-4.28) | +40% |
| Gen tok/s, 128K cells | 1.05 (1.03-1.05) | 1.83 (1.82-1.85) | +74% |

**The 40 tok/s target is not confirmed.** The measured 29.71 tok/s was power-limited. The same long prompt reached 36.88 tok/s on the Phase 4 binary before the limit, so the target looks reachable, but that is a projection and needs a healthy run.

Pool overhead: no change made. Waking workers costs about 0.3-0.5 ms per token. Pool wait comes from imbalance between P and E cores and from other load, which a cheaper dispatch would not fix.

Reference test: PASS (routing 0.8508 against 0.8340, layer cosine 0.981601 against 0.986164, logit cosine 0.994497 against 0.995361, top token 1.0).

## Phase 6: Prompt I/O

Machine still power-limited (battery 0%, about 2.2 GHz). Long prompt, 1,314 tokens, cold. Foreground is the Phase 5 binary. Background adds 8 reader threads loading all of the next layer's non-resident experts while the current layer computes, in batches of 128 tokens or more. `python3 -I tools/bench.py prompt_io 3`, alternated, load 8-12:

| Cache, batch | Reader | Prompt s | Main thread I/O wait s | GiB read | Hit rate | Read GB/s |
|---|---|---|---|---|---|---|
| 2.7 GiB, 512 | foreground | 52.11 (48.84-52.33) | 9.47 | 26.57 | 10.2% | 3.01 |
| 2.7 GiB, 512 | background | 51.33 (49.67-52.03) | 0.52 | 37.87 | 7.9% | 1.63 |
| 4.5 GiB, 512 | foreground | 50.47 (49.98-50.72) | 8.19 | 23.88 | 19.4% | 3.13 |
| 4.5 GiB, 512 | background | 50.42 (50.34-51.51) | 0.56 | 34.24 | 16.1% | 1.59 |
| 8.2 GiB, 512 | foreground | 48.39 (48.26-61.91) | 6.20 | 17.62 | 40.6% | 3.05 |
| 8.2 GiB, 512 | background | 50.50 (50.06-50.80) | 0.95 | 26.81 | 32.6% | 1.58 |
| 8.2 GiB, 2048 | foreground | 51.31 (50.34-51.52) | 4.16 | 11.88 | 0.0% | 3.07 |
| 8.2 GiB, 2048 | background | 52.59 (52.16-53.02) | 0.75 | 13.68 | 0.0% | 1.55 |

Foreground read rates are computed from the table's GiB and I/O seconds.

**The background reader is rejected: it does not improve prompt time.** It removes the wait, but reads 15-52% more data, evicts experts that would have been hits, and competes with the pinned compute threads for all 8 cores, which holds it to about 1.6 GB/s. The code is kept on the local branch `phase6-background-reader`.

**The 3.5 GB/s target is missed**, at about 3.0-3.1 GB/s with the CPU limit and load 8-12. A single run at lower load reached 3.38 GB/s, and Phase 4a's preload reached about 6 GB/s when quiet, so the drive is not the limit.

Other items:
- Item 2, evicting a layer's prompt-loaded experts after use: already the behaviour, since batch-loaded experts go to the cold end of the LRU list. No change.
- Item 3, batch size: 2048 reads 11.88 GiB against 17.62-26.57 at 512, for the same prompt time, within noise, and 0.24 GiB more RSS. The default stays 512.
- Item 4, repacked model file: **not created**, which needs the user's approval. I/O is at most 19% of prefill, so even a large rate gain would save little. I do not recommend it.

Reference test: unchanged, since no main-branch code changed in this phase. No prompt time improvement was achieved, so this phase's check is not met.

## Phase 7: Memory governor and context growth

Added `src/governor.c`, `--mem-target-gib`, a resizable expert cache (`ec_set_slots`, which returns evicted memory to the system), and context growth up to `-c`, with a clean stop and a message when full. `tests/test_governor.c` scripts the decisions. `tests/test_expert_cache.c` covers shrink and grow on the synthetic file, including returned memory and correct data after regrowth. Defaults recorded: speed floor 8 tok/s, memory target 16 GiB.

Context sweep, power-limited (see Phase 5), 16 GiB target, warm, 60 tokens, KV filled with copies, `python3 -I tools/bench.py sweep 3`, load 8-9:

| KV cells | Gen tok/s | Gen hit rate | Gen I/O s | Peak RSS GiB | Lowest cache budget GiB | Shrinks | Attention ms/token |
|---|---|---|---|---|---|---|---|
| 8,192 | 5.45 (5.28-6.47) | 97.9% (85.6-97.9) | 1.65 | 11.13 | 13.81 (3.63-13.81) | 0 (0-6) | 45.5 |
| 16,384 | 5.34 (4.89-5.43) | 98.3% (92.9-98.3) | 0.80 | 11.16 | 13.65 (5.64-13.65) | 0 (0-4) | 76.0 |
| 32,768 | 4.06 (3.97-4.23) | 97.8% | 0.78 | 11.60 | 13.34 | 0 | 128.9 |
| 65,536 | 2.64 (2.57-2.89) | 96.3% (88.7-97.8) | 1.87 | 11.84 | 6.51 (4.47-12.71) | 3 (0-5) | 242.0 |
| 98,304 | 2.30 (2.21-2.36) | 98.4% (93.4-98.4) | 1.32 | 12.71 | 9.67 (5.58-9.67) | 1 (1-4) | 322.2 |
| 131,072 | 1.79 (1.75-1.81) | 91.9% (88.9-94.0) | 1.93 | 12.91 | 4.46 (2.86-5.58) | 5 (4-7) | 437.4 |

All sizes stay well under the memory target. Shrinks with no competing program come from system pressure readings, so the governor sometimes gives up cache without a clear need. Its 5% threshold on `full avg10` may be too sensitive on this machine, where that value often rises when swap is in use.

**Recommended default context: not settled.** No filled size reached the 8 tok/s floor while power-limited, not even 8,192 cells. Filled cells are copies, so real attention could behave differently. On a healthy machine the same ratio as Phase 2's run (17 against about 9 tok/s) would put about 32K cells near the floor, which is a projection. The default stays 32,768 until a healthy run decides it.

Stress run: engine at a 16 GiB target generating 1,500 tokens, with `tools/memhog.py 1.2 90` taking 20 GiB alongside it, ending with `MemAvailable` near 2 GiB:

| Measure | Result |
|---|---|
| Engine exit | Normal (`rc=0`), and the hog finished too. A search of the kernel log for OOM messages returned nothing |
| Lowest cache budget | 1.25 GiB, the minimum, with 12 shrinks and 25 grows |
| Peak RSS | 13.06 GiB |
| Generation | 5.40 tok/s overall, 76.0% hit rate, 158.30 GiB read |
| Peak memory pressure, `full avg10` | 11.12% |

**The "no significant pressure" part of the check is not clearly met.** Pressure peaked at 11.12% while the hog was faulting in 20 GiB. It started at 2.66% before the hog began and read 0.00 during the hold and after the release, so it was transient, but it was not absent.

## Phase 8: MTP

Steps 1-3 done. Added `Q3_K`, `Q4_K` and `BF16` kernels (`tests/test_kernels.c` compares them with scalar versions that follow ggml's generic code), the head with fully resident experts, catch-up on accepted rows only, `--draft-max`, `--draft-p-min` (default 0, as in llama.cpp), `--dump-mtp`, and head KV and pending `h` in saved prompt state. `tools/ref_mtp.cpp` drives llama.cpp's MTP context, and `tests/compare_mtp.py` compares per step.

Head against llama.cpp, 3 draft steps per token, 12 steps:

| Metric | Engine | Noise floor |
|---|---|---|
| Min `h` cosine | 0.697200 | 0.692087 |
| Min logit cosine | 0.837718 | 0.833618 |
| Top token match | 0.8333 | 0.7500 |

Result: PASS. The noise floor itself is wide here. Greedy output with `--draft-max` 1 and 3 is byte-identical to `--draft-max 0` in `tests/test_cli.sh`.

Acceptance against the llama.cpp table, 300 tokens:

| Draft length | Code, engine | Code, llama.cpp | Prose, engine | Prose, llama.cpp |
|---|---|---|---|---|
| 1 | 91.0% (142/156) | 90% | 74.9% (128/171) | 70% |
| 2 | 85.5% (188/220) | 83% | 62.9% (166/264) | 59% |
| 3 | 77.4% (209/270) | 75% | 52.6% (183/348) | 44% |

Five of six are within the required 5 points. **Prose at length 3 misses, at +8.6 points.** The engine accepts more than the reference there. The cause was not investigated.

Decision table, `python3 -I tools/bench.py mtp 3`, power-limited, load 8-10, gen tok/s:

| Prompt, cache, start | Off | 1 | 2 | 3 | Best gain |
|---|---|---|---|---|---|
| code, 8.2 GiB, cold | 7.73 (7.20-7.76) | 8.14 (7.69-8.21) | 8.43 (7.62-8.44) | 8.88 (8.52-9.11) | +14.9% |
| code, 8.2 GiB, warm | 8.11 (8.08-8.17) | 8.31 (8.19-8.33) | 8.59 (8.49-8.63) | 9.27 (9.09-9.27) | +14.3% |
| code, 4.5 GiB, cold | 6.52 (6.43-6.56) | 7.07 (6.89-7.11) | 7.38 (7.32-7.40) | 7.99 (7.97-8.03) | +22.5% |
| code, 4.5 GiB, warm | 6.56 (6.55-6.58) | 7.12 (7.08-7.16) | 7.33 (7.30-7.42) | 7.91 (7.84-7.96) | +20.6% |
| prose, 8.2 GiB, cold | 8.43 (8.21-8.51) | 8.14 (8.08-8.15) | 7.79 (7.65-7.82) | 7.95 (7.81-8.02) | -3.4% |
| prose, 8.2 GiB, warm | 9.91 (9.88-9.98) | 8.88 (8.49-8.93) | 8.26 (8.23-8.28) | 8.41 (8.25-8.43) | -10.4% |
| prose, 4.5 GiB, cold | 7.25 (7.19-7.28) | 7.06 (7.04-7.14) | 6.81 (6.77-6.85) | 6.93 (6.88-6.94) | -2.6% |
| prose, 4.5 GiB, warm | 7.33 (7.28-7.41) | 7.10 (7.08-7.17) | 6.74 (6.63-6.78) | 6.93 (6.82-6.96) | -3.1% |

**Go/no-go: NO-GO.** At 8.2 GiB the best fixed length gains 14-15% on code against the required 25%, and every length loses on prose. MTP stays behind `--draft-max`, off by default, and step 5 is skipped.

Why, in ms per token, 8.2 GiB, warm:

| Stage | Code, off | Code, 3 | Prose, off | Prose, 1 | Prose, 3 |
|---|---|---|---|---|---|
| Experts | 33.9 | 34.2 | 31.2 | 34.3 | 41.4 |
| DeltaNet | 41.1 | 24.9 | 37.2 | 35.4 | 30.5 |
| Attention | 10.5 | 5.4 | 9.6 | 9.5 | 6.4 |
| Shared | 5.7 | 3.5 | 5.2 | 5.1 | 4.5 |
| LM head | 11.5 | 9.8 | 12.5 | 10.6 | 9.6 |
| MTP head | 0 | 11.2 | 0 | 8.5 | 14.7 |
| I/O | 15.5 | 13.6 | 0.2 | 3.7 | 4.7 |

Batching saves on DeltaNet and attention, but routed experts barely gain, since tokens in a short batch rarely share experts, and they get worse with rejected rows. The MTP head adds 8-15 ms per token. These gains and losses come from one power-limited run, and llama.cpp's larger gains in the baseline table started from a lower base and tiled kernels. A healthy re-run could shift the result, but a 10-point swing would be needed on code alone.

Other steps:
- **Smaller head pool:** not run as a real pool. The head used 190 of 256 experts on code and 206 on prose in 300 tokens, so a pool could save at most about 0.1 GiB, or 26% of 0.4 GiB. The default stays fully resident. This is an estimate from use counts, not the measurement the plan asks for.
- **Step 5, adaptive drafting:** skipped by the go/no-go.
- **Step 6, repeat at long context:** not run. `--bench-fill-context` copies cells, so a draft's acceptance there is meaningless, and a real long prompt is impractical while drafting is off by default.
- **Optional experiments:** the LM head ones were already dropped in Phase 1. The others were not tried.

## Phase 9: iGPU trial

**Stopped at step 2, waiting for the user.** Candidate from step 1's numbers: the attention KV scan. It is the largest cost past about 8K cells (118 ms per token at 32K, 427 ms at 128K while power-limited), while the LM head is about 8% and prompt batches depend on routed experts, which stay on the CPU.

Toolchain, checked on PATH: `glslc`, `glslangValidator`, `spirv-as`, `spirv-val`, `clspv` and `dxc` are all absent. `vulkaninfo`, `/usr/include/vulkan/vulkan.h`, `libvulkan.so.1` and the Intel Mesa driver are present. The plan says to ask before adding a shader compiler, so nothing was installed, and files inside container image layers were not used. No trial was run.

### Trial, 2026-11-07

**Go/no-go: FAILED. Not integrated.** The estimated generation gain at 32K is +28%, just over the 25% gate, but its rounds range from -17% to +121%. Prefill gets slower with the GPU busy. Sustained speed did not hold. The test stays in `tools/`.

Candidate confirmed: the attention KV scan. At 32K cells it is 71-75 ms of about 145 ms per generated token in this session's runs, about half. Prompt batches and the LM head were not chosen, for the reasons above.

Toolchain, per the user's decision: shaders compile in a container, and nothing was installed on the host. `tools/igpu/build_shaders.sh` runs `podman run --rm --network=host --security-opt label=disable -v tools/igpu:/src docker.io/library/alpine:3.22` with `apk add glslang spirv-tools`, then `glslangValidator -V --target-env vulkan1.2` and `spirv-val` on each shader (glslang 11:15.2.0). Only `tools/igpu` is mounted. The `.spv` files are committed next to their sources.

Device: `Intel(R) Graphics (LNL)`, integrated, Mesa 26.2.5, picked by device type. llvmpipe is skipped. The GPU test ran on the host.

What was built:
- `tools/igpu_attn.c`: the scan on the GPU in 5 compute shaders (score, reduce, softmax, mix, mix_sum), and on the CPU with the engine's kernels and chunking. All scans of one layer go in one submission. It verifies or measures. ctest runs `igpu_attn --synthetic`, which skips with code 77 when there is no integrated GPU.
- `engine --dump-attn FILE --dump-attn-from N --dump-kv FILE`: exports each attention scan's queries and results, and the attention layers' KV. The compute path is unchanged, and the reference test still passes.
- `tools/igpu_bench.py`: alternated rounds, with load, package temperature, GPU clock, throttle reasons and battery recorded for each run.

Data, kept under `build/igpu/`:
- `real8k`: a real 8,192-token prompt (README, plan, results, `model.c`), then 30 greedy tokens. Scans from position 7,680 on: 310 records, 86,720 heads.
- `fill32k`: the code prompt filled to 32,768 cells with `--bench-fill-context`, then 12 tokens.

**Results against the CPU** (`python3 -I tools/igpu_bench.py verify`). The tool's CPU scan equals the engine exactly, with a difference of 0. Between GPU and CPU, each 8-head group is compared:

| Data | Largest abs difference | Largest difference / head max | Lowest cosine |
|---|---|---|---|
| real8k | 2.890e-04 | 5.423e-05 | 1.000000000 |
| fill32k | 2.127e-03 | 1.683e-04 | 0.999999997 |
| synthetic, ctest | 1.825e-07 | 2.214e-06 | 1.000000000 |

The GPU `exp` is not libm `expf`, so any integration would still have to pass the reference test.

**Zero-copy works.** `VK_EXT_external_memory_host` imports an ordinary `mmap` buffer as memory type 1 (device-local, host-visible, coherent). The CPU writes the KV after import, and the GPU reads it correctly with no copy or flush. GPU alone at 32K, 3 rounds: import 14.69 (14.62-15.46) ms, Vulkan allocation with host caching 14.36 (14.35-14.60), without caching 14.28 (14.16-14.36). There is no difference, so import is used.

**The operation alone**, ms per token over all 10 attention layers, 3 alternated rounds of 20 s each, load 3-7, package 61-86 C (`alone`, `batch`):

| Cells | CPU decode | GPU decode | GPU decode, 15 ms gap per layer | CPU, 16-token batch | GPU, 16-token batch |
|---|---|---|---|---|---|
| 8,192 | 27.87 (18.42-29.77) | 4.94 (4.93-5.02) | 17.20 (17.00-17.33) | 7.55 (6.91-7.69) | 2.33 (2.20-2.34) |
| 32,768 | 78.53 (76.50-82.56) | 14.57 (12.44-14.64) | 38.63 (38.45-39.14) | 30.14 (29.72-30.21) | 10.55 (10.08-10.56) |
| 131,072 | 290.79 (238.87-302.19) | 53.41 (45.65-55.63) | 83.63 (83.60-113.08) | 120.33 (116.41-120.60) | 40.42 (40.38-42.50) |

Alone, the GPU is 5.4x faster at decode and 2.9x faster in batches. With gaps between layers, as the engine would leave them, it gets about 2.6x slower: the clock drops while idle and has to ramp up again.

**Concurrent, generation.** The engine generated 60 tokens at a filled context (`--mem-target-gib 16`, warm) while the tool ran the GPU scan alongside it on the same KV. The estimate replaces the engine's measured CPU scan time with the GPU loop's measured time during the same run: `1000 / (ms per token - CPU scan ms + GPU scan ms)`. This is an estimate, not a run of an integrated engine.

3 alternated rounds, load 8-12 (`concurrent`):

| Cells | Engine alone tok/s | With GPU always busy, measured | Estimate | With GPU paced (15 ms gap), measured | Estimate |
|---|---|---|---|---|---|
| 8,192 | 6.58 (3.88-11.89) | 3.41 (2.78-8.99) | 3.98 | 10.37 (5.09-11.36) | 10.66 |
| 32,768 | 6.07 (5.83-6.80) | 2.68 (2.47-3.67) | 3.83 | 3.30 (2.79-6.32) | 4.13 |
| 131,072 | 2.26 (1.75-2.97) | 1.19 (0.82-1.89) | 2.26 | 1.57 (1.52-2.76) | 2.89 |

A GPU that is always busy roughly halves the engine. Its CPU scan grows from 75 to 130 ms at 32K, and the throttle reports `pl1`: the two share the power budget and memory bandwidth.

The paced setting matters most, so it was repeated at 32K for 8 alternated rounds, with the 9 ms gap measured as the engine's non-scan time per attention layer. Load 8-11 (`paired`):

| Setting | Gen tok/s | CPU scan ms/token | GPU scan ms/token, concurrent | Peak temp C |
|---|---|---|---|---|
| Engine alone | 6.88 (4.31-7.90) | 71.03 (60.23-87.24) | n/a | 84 (73-92) |
| Engine + paced GPU | 6.57 (3.53-7.67) | 72.91 (60.42-97.43) | 32.91 (32.40-34.33) | 86 (72-91) |

The estimate is 8.81 (4.54-9.75) tok/s against 6.88, which is **+28%**. Per round, against that round's engine-alone run, the change ranges from -17% to +121%. Under load the GPU scan is 32.9 ms, against 14.6 ms alone.

**Concurrent, prefill.** The long prompt (1,314 tokens, warm) ran with the GPU running 16-token batches alongside (`prefill`, `prefill_paced`). The scan is only 0.5 s of a 28-31 s prompt here, so there is little to gain. The GPU work slows the CPU instead:

| Setting | Prompt tok/s |
|---|---|
| Alone, 3 rounds | 46.09 (42.57-47.09) |
| GPU batches at 8K / 32K / 128K, never idle | 31.04 / 30.43 / 34.59 |
| Alone, 5 rounds | 41.66 (41.10-45.25) |
| GPU batches at 16K, paced 34 ms per layer | 37.62 (36.98-44.80) |

Prefill would have to keep its scan on the CPU, with the GPU idle, to avoid a loss. A 32K fill would gain at most the scan share of its prompt time, which was not measured on a real 32K prompt.

**Sustained**, engine generating 300 tokens per run at 32K cells with the GPU loop running alongside (`sustained 20`, `sustained_full 15`):

| Run | Minutes | Gen tok/s by run | CPU scan ms | GPU scan ms | Power |
|---|---|---|---|---|---|
| Paced GPU | 0-16 | 6.2-7.8, flat | 61-77 | 32.2-34.4 | charging |
| Paced GPU | 16-21 | 5.76, 4.98, 4.87, 5.57 | 71-85 | GPU loop exited at 17.5 min | charger stopped at 80% |
| GPU never idle | 0-16 | 6.42, falling to 3.36-3.97 | 67, rising to 106-114 | 19-38 | on battery, `pl1` |

Speed did not hold in either run. In the paced run, the engine slowed at about 16 minutes while the GPU loop was still running, and it stayed slow after the loop stopped, so the GPU alone does not explain the drop. Why the GPU loop exited is unknown: the driver kept only its `TICK` lines, the kernel log shows no GPU error, and there was no core dump. The same loop run alone for 22 minutes (`igpu_attn --bench gpu --cells 32768 --gap-us 9000 --seconds 1320`) finished normally with `rc=0`, a median of 39.99 ms per token, and 30 s medians of 29-44 ms.

Power during the trial: the battery charged at 20-32 W from 9% to 80%, then read "Not charging" at 0 W, which looks like a charge limit. Cores ran at 2.3-4.3 GHz, so these numbers are not comparable with the power-limited runs above.

What was left undone: no integration, since the gate failed. There was no run at a real 32K prompt, and filled cells repeat the first 32 tokens, though the real 8K data matched just as well.

Later fix to Phase 3: a checkpoint is now also taken just before a prompt's last token, so resending an identical prompt reuses all but that token. `tests/test_prompt_cache.c` covers it.

## Phase 7 sustained run: cut short by power loss

`python3 -I tools/bench_sustained.py 2 build/bench/sustained.log --mem-target-gib 16`: repeated 1,000-token runs on the code prompt, context 2,048. **The laptop ran out of charge at about 66.5 minutes, so this is not the required 2 hours.** All 33 logged runs succeeded.

| Minutes | Gen tok/s, median (range) | Temp C | Hit rate | Max RSS GiB | Max `full avg10` |
|---|---|---|---|---|---|
| 2-23 | 8.55 (7.68-8.81) | 49-57 | 98.2% | 14.39 | 4.3 |
| 25-45 | 8.85 (8.39-8.92) | 49-58 | 98.2% | 14.39 | 0.4 |
| 47-66 | 8.82 (8.72-8.92) | 49-58 | 98.2% | 14.39 | 0.6 |

Speed was flat and showed no decline. This was under the power limit, so it says little about thermal throttling at full power.

The cause of the limit: the battery read 0% and critical at 6.3 V and charged at only 1.7 W, so the machine was running at the edge of its supply. After the restart it charged at 30 W. Why the charging rate changed is unknown. Reported as a machine problem for the user to check.

## Final comparison

**All of this was measured power-limited, on the 2026-11-07 run.** `python3 -I tools/bench.py final 3`, 8 threads, 3 alternated rounds, median (range), load 7-9, package 48-58 C. All runs generate past end of turn so both engines do identical work. Each process starts with an empty expert cache, and llama.cpp had a warm page cache.

Long prompt, 1,314 tokens, then 300 tokens:

| Engine | Expert cache | Peak RSS GiB | Prompt tok/s | Gen tok/s | Gen hit rate |
|---|---|---|---|---|---|
| llama.cpp | n/a | 17.05, includes the mapped model file | 37.07 (36.03-42.33) | 6.92 (6.88-7.52) | n/a |
| Engine | all experts, `--cache-mib 16000` | 14.71 | 25.95 (23.68-26.75) | 8.38 (8.13-8.40) | 99.5% |
| Engine | 8.2 GiB | 10.16 | 26.92 (26.19-27.79) | 7.17 (6.87-7.24) | 95.1% |
| Engine | 4.5 GiB | 6.50 | 26.74 (25.85-26.78) | 5.91 (5.86-5.94) | 83.0% |
| Engine | 2.7 GiB | 4.69 | 26.40 (26.09-26.80) | 5.27 (5.24-5.27) | 70.0% |

Short prompts, 300 tokens:

| Prompt | llama.cpp prompt tok/s | llama.cpp gen tok/s | Engine prompt tok/s, 8.2 GiB | Engine gen tok/s, 8.2 GiB | Gen hit rate | Engine RSS GiB |
|---|---|---|---|---|---|---|
| code | 20.39 (19.87-20.51) | 7.41 (7.39-7.51) | 12.73 (11.91-13.07) | 7.67 (7.49-8.08) | 95.1% | 10.24 |
| prose | 19.11 (18.95-19.20) | 7.52 (7.51-7.52) | 11.78 (10.59-12.37) | 8.29 (7.73-8.62) | 96.8% | 10.11 |
| natural | 19.65 (18.83-21.35) | 7.47 (7.19-7.50) | 11.85 (10.99-12.77) | 8.20 (7.98-8.54) | 97.1% | 10.16 |

Engine short-prompt speed includes reading experts from NVMe, and llama.cpp's has no equivalent cost with its warm page cache.

### The four goals

| Goal | Result | Basis |
|---|---|---|
| Generation speed | **Met, by a modest margin.** | +21% with all experts cached (8.38 against 6.92), +4% on the long prompt at 8.2 GiB (within noise), +3-10% on short prompts at 8.2 GiB. Below 8.2 GiB the engine is slower |
| Prompt processing | **Not met for a first read.** Met for repeats. | First read: 26-27 against 37 tok/s on the long prompt, 12-13 against 19-20 on short prompts, which are cold. A repeated prompt with a changed ending: 39.66 to 6.70 s to first token with `--prompt-cache`. llama.cpp's own reuse was not measured |
| Memory pressure | **Met.** | A chosen RSS from 4.69 GiB, locked memory, and a governor that shrank to its minimum under a 20 GiB competitor without failing. llama.cpp's 17.05 GiB counts its mapped file, which the kernel can reclaim, so the figures are not directly comparable. Pressure peaked at 11.12% in that stress run |
| Stability | **Not shown.** | 33 of 33 runs succeeded and speed stayed flat for 66.5 minutes, but the 2-hour run did not finish, and it ran power-limited |

### Plan checks not met or left open

- Phase 4a: generation I/O falls by half only with all experts cached, not at 8.2 GiB.
- Phase 5: 40 tok/s target not confirmed. A warm run under the power limit reached 29.71.
- Phase 6: 3.5 GB/s not reached, about 3.0-3.1 GB/s, and no prompt time gain.
- Phase 7: no recommended default context, since nothing reached the floor while power-limited. Stress pressure was not zero. Sustained run incomplete.
- Phase 8: go/no-go failed. Prose acceptance at length 3 is 8.6 points above the reference, outside the 5-point check. A real smaller head pool and the long-context rerun were not run.
- Phase 9: go/no-go failed. The GPU scan is 5.4x faster alone, but the estimated generation gain under concurrent load is +28% with a -17% to +121% spread, prefill gets slower with the GPU busy, and sustained speed did not hold. Not integrated. The whole forward pass on the GPU, `--gpu`, later passed: see "GPU backend".

## User decisions after the final comparison

On 2026-11-07 the user decided: no full re-measurement, the iGPU trial goes ahead using podman for any missing tool, and no repacked model file for now. The trial is handed to a new agent, with its brief in `docs/next-agent-prompt.md`.

## GPU-only trial

On 2026-11-07, after Phase 9, the user asked whether running a whole token on one device avoids the contention that failed Phase 9, with experts still streamed from NVMe. They approved a standalone test outside the plan's scope. The plan's "Decisions already made" are unchanged: nothing reached the engine.

**Result: the whole generated token on the GPU, with the CPU idle, is about 2-3x the engine's generation speed in the same rounds.** At 32K cells: an estimated 13.6 tok/s against 4.56 tok/s for the engine. This was measured in a standalone tool with timing stand-ins for the small steps, and it is not reference-tested, so it is an estimate, not a port.

### What was built

`tools/igpu_gpu.c`, with shaders in `tools/igpu/` (`mv.comp` compiled per weight type, `route`, `act`, `combine`, `gdn`, `rmsnorm`, `touch`, plus the Phase 9 scan). Same container build: `tools/igpu/build_shaders.sh`.

- The dense weights (1.87 GiB) and the expert cache slots are anonymous RAM imported with `VK_EXT_external_memory_host` and reached through buffer device addresses, with no second copy. Slots use the layout of `src/expert_cache.c` and are filled with `O_DIRECT`, as the engine fills them.
- One token is 1,013 dispatches and 594 barriers over all 40 layers. That covers the real kernels for every projection, routing, the 8 routed experts and the shared expert, the DeltaNet update, the attention scan (Phase 9 shaders), RMS norms and the LM head.
- **Timing stand-ins**, which read and write the same number of values but do not compute the model: conv and silu, L2 norm, the gamma and beta transform, the gated norm, RoPE and KV store, the attention gate, and argmax. Layers with Q3_K or Q4_K experts run the IQ3_S or IQ4_XS kernel on their bytes. KV contents are random F16.
- **Handoff:** each layer is two submissions. The first ends with routing, which signals a timeline semaphore. The CPU then reads the ids, looks up the slots, writes the slot addresses, and signals a second timeline that the next submission waits on. Expert ids are the engine's real ids from `engine --dump-experts` (64 generated tokens), mapped onto 24 slots per layer, so each token reads 8 distinct experts per layer.
- **Miss mode:** every 5th layer, the CPU reads one more expert from NVMe with `O_DIRECT` into a spare slot before signalling, 8 misses per token. Each miss reads a different expert.

### Checks, all on real tensors

`igpu_gpu --verify-kernels --verify-gdn` (also a ctest when `ENGINE_TEST_MODEL` is set). The inputs are chosen so that the engine's 8-bit input quantization is exact. The GPU must then equal the engine's dot product to float rounding:

| Kernel, tensor | Rows | Largest difference / largest value |
|---|---|---|
| IQ3_S expert gate, layer 0, from a cache slot | 512 | 1.4e-7 |
| IQ4_XS expert down, layer 0 | 2,048 | 1.1e-7 |
| Q6_K expert down, layer 34 | 2,048 | 1.3e-7 |
| IQ4_XS expert gate, layer 39 | 512 | 9.7e-8 |
| Q8_0 `attn_qkv`, `ssm_out`, layer 0 | 8,192, 2,048 | 2.0e-7, 1.2e-7 |
| F32 router, layer 0 | 256 | 7.5e-8 |
| Q6_K LM head, first 8,192 rows | 8,192 | 2.2e-7 |
| DeltaNet update, 4 steps, against `gdn_task`'s math | 524,288 state values | at most 3.7e-7 |

`--verify-moe` runs one real layer: a real hidden state from `--dump-layers`, routing on the GPU, the GPU's ids used to fill the table, then the experts. GPU routing picked the same 8 experts as the CPU on layers 0, 3, 20, 34 and 39, with weights within 9e-8. The layer output differs from the CPU path by 0.28-1.57% of its largest value, cosine at least 0.99973. That difference is expected: the CPU quantizes inputs to 8 bits, and the GPU uses F32. A port would still have to pass the reference test.

`--verify-handoff`: one token with and without the per-layer handoff gives bit-identical logits.

### Kernel speed

`igpu_gpu --profile --cells 32768`, each kernel alone, repeated. My first matrix kernel used one row per 64 threads and byte loads, and it ran at 13-44 GB/s. Keeping x in registers for 4 rows per thread, using 16- and 32-bit loads, and packing the IQ4_XS table cut the token from about 103 to about 55 ms. The checks above were rerun after each change and gave identical results.

| Kernel | First version | Final |
|---|---|---|
| Q8_0 2048×8192 | 0.464 ms, 38 GB/s | 0.207 ms, 86 GB/s |
| 8 experts gate and up, IQ3_S | 0.540 ms, 13 GB/s | 0.143 ms, 50 GB/s |
| 8 experts down, IQ4_XS | 0.207 ms, 22 GB/s | 0.137 ms, 33 GB/s |
| Q6_K LM head | 18.1 ms, 23 GB/s | 9.0 ms, 47 GB/s |
| Attention scan, 32K cells, one layer | 1.07 ms, 63 GB/s | same |
| DeltaNet update, one layer | 0.052 ms | same |

### Measured against the engine

`python3 -I tools/igpu_bench.py gpu_only_cool 4`: 4 alternated rounds, each run starting after waiting for the package to drop below 70 C, at most 3 minutes. The engine generates 60 tokens on the code prompt with the KV filled to N cells, an 8 GiB cache and 8 threads. The GPU tool runs for 20 s. Two other processes on the desktop were using 85-100% CPU throughout, not touched, so the engine is slower than in Phase 9's rounds (6.88 tok/s at 32K then).

| Setting | Tok/s | ms/token | Start temp C | Load |
|---|---|---|---|---|
| Engine, 8K | 6.39 (4.85-7.31) | 156.5 | 67 | 3.8 |
| GPU, handoff, 8K | 18.88 (18.85-18.91) | 52.98 | 68 | 5.7 |
| GPU, 8 misses per token, 8K | 15.68 (14.89-16.04) | 63.80 | 64 | 4.0 |
| Engine, 32K | 4.56 (3.85-5.47) | 219.6 | 66 | 3.6 |
| GPU, handoff, 32K | 16.50 (16.39-16.62) | 60.62 | 62 | 4.4 |
| GPU, 8 misses per token, 32K | 14.16 (13.64-14.55) | 70.60 | 68 | 3.6 |

An earlier 3-round set without cool-down (`gpu_only 3`) also covered 128K: engine 1.53 (1.35-2.21) tok/s, GPU with handoff 9.17 (8.66-10.77). A single submission per token, with no handoff, was 1-9 ms per token faster than with handoffs.

**Estimate at the engine's hit rate.** The engine's generation hit rate was 96.8%, which is 10.2 misses per token. A miss costs the GPU path 1.25 ms at 32K ((70.60 - 60.62) / 8) and 1.35 ms at 8K. Adding the engine's sampling time (0.26 ms):

| Cells | Engine, measured | GPU-only, estimated | Change |
|---|---|---|---|
| 8,192 | 6.39 tok/s | 1000 / (52.98 + 10.2 × 1.35 + 0.28) = 14.9 tok/s | +133% |
| 32,768 | 4.56 tok/s | 1000 / (60.62 + 10.2 × 1.25 + 0.26) = 13.6 tok/s | +198% |

Against the best engine run of the session at 32K (7.90 tok/s, in Phase 9's paired rounds), the 32K estimate is still +72%.

**Prefill:** not ported. The GPU kernels handle one token. Prefill would stay on the CPU, so it would be unchanged. The engine's KV layout and DeltaNet state are the ones these kernels read, so switching devices between prefill and generation needs no copy. A port would have to confirm that.

**Memory:** the same as the engine. Weights and cache slots are imported, not copied: 1.87 GiB of dense weights in this tool, against 1.94 GiB of fixed tensors and state in the engine.

**Sustained:** `gpu_only_sustained 20`, handoff mode at 32K, 20 minutes, 17,966 tokens, `rc=0`, median 60.28 ms per token (16.59 tok/s). By 5-minute block: 16.49, 12.19, 16.64 and 16.66 tok/s. During minutes 5-10 the GPU clock fell to a median of 1,150 MHz with `pl1`/`pl2` power limits, while the other desktop load ran. Afterwards it ran at 1,950 MHz again. The package peaked at 96 C, starting from 95 C because of that other load. Speed held apart from that one throttled block.

### What this does not show

- It is not a port. Stand-ins replace the small steps. Their real versions are small, but they could add a few ms per token.
- No reference test was run. The GPU uses F32 inputs where the CPU quantizes to 8 bits, so logits will differ from the engine's within the noise that `tests/compare_logits.py` measures, or not. That has to be tested, not assumed.
- Misses here are at most one per layer and read serially per layer. The engine reads a layer's misses in parallel.
- The engine numbers are low because of other desktop load. The GPU depended less on it.

Integrating this would mean a second backend: every layer's small steps, prefill hand-over, cache misses inside the engine, and the reference test. That is outside the plan and needs the user's decision.

## GPU backend (`--gpu`)

On 2026-11-07 the user asked to port prefill and generation to the GPU directly, without first measuring prefill in the standalone tool. `--gpu` runs the whole forward pass on the integrated GPU. The CPU path is unchanged and still the default.

**Result: faster than the CPU everywhere measured.** +76% generation at 32K cells, +217% at 128K, and +154% on the 1,314-token prompt. The reference test passes with `--gpu`, closer to llama.cpp than the CPU path.

### Design

- `src/gpu.c` and `src/shaders/` (compiled by `src/shaders/build.sh` in the same Alpine container, committed as `.spv`, and embedded by `cmake/embed_spv.cmake`). `src/model_impl.h` now holds the model's internal types, shared by `model.c` and `gpu.c`.
- No copies. Resident tensors and recurrent state now live in one page-aligned locked region. That region, each attention layer's KV, and the expert cache memory are imported with `VK_EXT_external_memory_host`. The cache is imported in 64 MiB pieces as slots come into use. The CPU and GPU paths share all state, so either can run any decode.
- Experts still stream from NVMe on the CPU. Each layer is two submissions. After routing, the GPU signals a timeline semaphore. The CPU polls it, pins and loads that layer's experts with `ec_acquire`, writes their addresses, member lists and an indirect dispatch size, then signals the GPU to continue. The previous layer's experts are released at the next handoff, when the GPU has finished with them. The memory governor runs at each handoff.
- Inputs are quantized as the CPU quantizes them (Q8_0, Q8_K), so dot products use the same integer math (`dotPacked4x8EXT`). Float sums are added in a different order. Exp follows the CPU where it matters: the AVX2 polynomial for silu and routing, and a close match to libm `expf` for the attention softmax, sigmoid and the DeltaNet decay.
- Falls back to the CPU for decodes that keep rollback points (MTP draft verification) and for `--dump-attn`.

### Checks

- `tests/test_gpu.c` (ctest `gpu_kernels`) runs every matrix kernel on real weights, for 1 and 13 inputs, against the CPU's `quant_input` and dot products. It covers Q8_0, F32, Q6_K, and IQ3_S, IQ4_XS and Q6_K experts read from cache slots. **It found a real bug.** The GPU's quantization scales were sometimes one ulp off, because Vulkan's division and even its float64 division are not correctly rounded. That flipped about 0.1% of int8 inputs. A build with this bug passed the reference test once, by luck, and failed after an unrelated change (layer cosine 0.9717). The fix divides the mantissas as integers and rounds to nearest even by hand (`div_exact` in `src/shaders/common.glsl`). Now every quantized byte and scale equals the CPU's, and every dot product is within 7.9e-7 relative.
- Reference test with `--gpu` (ctest `reference_gpu`): **PASS.** Routing 0.8412 against 0.8340, min layer cosine 0.987678 against 0.986164, min logit cosine 0.996881 against 0.995361, top token 1.0 over 17 steps. MTP part: PASS. The CPU path's figures were 0.981601 and 0.994497.
- Prompt cache with `--gpu`: the second run reused 1,252 of 1,253 tokens (first token 1.82 s against 27.64 s), and both outputs equal a plain `--gpu` run byte for byte. `--draft-max 2` with `--gpu`: 92.6% acceptance.
- Memory governor with `--gpu` and `tools/memhog.py 2.0 60`: exit 0, 36 shrinks to the 1.25 GiB minimum, no OOM, no GPU errors in the kernel log. With 15 shrinks under the hog, 700 generated tokens were identical to a run without it, so experts reloaded into released slots reach the GPU correctly.
- `ctest`: 12 of 12 passed.

### Tuning, `ENGINE_GPU_PROFILE=1` and `GPU_CHECK_TIME=1`

Generation at 32K went 8.08 → 10.79 → 11.88 → 12.28 → 13.0 → 13.6 → 14.2 tok/s in single runs, from these changes:
- a single-token kernel variant (an 8-row tile was mostly empty work);
- 16 lanes per weight row with a subgroup clustered add, instead of a shared-memory tree;
- packed int8 dots;
- word loads for Q8_0, and the IQ3_S grid in shared memory;
- subgroups pinned to 16. With 16 lanes and 16-wide subgroups, Q8_0 2048×8192 runs at 89 GB/s and 4096×2048 at 133 GB/s alone. 32-wide subgroups were 8-25% slower;
- polling the handoff semaphore instead of blocking (+5%);
- the attention mix and score kernels with weights and queries in shared memory (15 → 11.4 ms per token at 32K).

Kernel timings in a short run are only valid once the GPU clock has risen. The first `GPU_CHECK_TIME` numbers varied 2x until it timed only the last of 6 submissions.

### Measured against the CPU

`python3 -I tools/bench.py gpu 3`: 3 alternated rounds, median (range). 8 GiB cache, `--mem-target-gib 16` for generation, load 5.6-8.7, package 65-91 C, charger connected.

| Setting | CPU | `--gpu` | Change |
|---|---|---|---|
| Generation, 8,192 cells, 60 tokens | 10.90 (5.77-11.37) tok/s | 14.55 (12.23-15.63) | +33% |
| Generation, 32,768 cells | 6.81 (4.94-7.68) | 12.00 (11.60-12.86) | +76% |
| Generation, 131,072 cells | 2.94 (2.54-3.39) | 9.31 (7.68-9.67) | +217% |
| Long prompt, 1,314 tokens, warm | 41.96 (41.88-51.40) tok/s | 106.74 (105.73-108.06) | +154% |
| Long prompt, first token | 64.00 s | 27.99 s | -56% |
| code, 300 tokens, cold: prompt / generation | 14.92 / 11.50 | 16.17 / 12.49 | +8% / +9% |
| prose | 12.52 / 10.06 | 13.75 / 15.65 | +10% / +56% |
| natural | 14.93 / 12.75 | 18.79 / 14.58 | +26% / +14% |
| Peak RSS, short prompts | 10.11-10.25 GiB | 10.70-10.89 GiB | +0.6 GiB |

The short prompts gain least. They are cold, and their 95-97% hit rate leaves NVMe reads that take the same time on either path. The extra 0.42 GiB is GPU activations and attention scratch, sized for `-b 512`. Attention scratch grows with context, up to 256 MiB.

**Sustained:** `python3 -I tools/bench_sustained.py 0.34 build/bench/sustained_gpu.log --mem-target-gib 16 --gpu`, 1,000-token runs on the code prompt at context 2,048, 21.6 minutes. All 19 runs succeeded: 13.0-17.5 tok/s, with the first five at 13.0-15.6 and the last five at 14.1-17.5, hit rate 98.2%, RSS 14.90 GiB, package 67-91 C. There was no decline. This was not alternated with a CPU run. The 2-hour run of Phase 7 was not repeated, per the user's decision against a full re-measurement.

### Left open

- Elementwise steps follow the CPU's order but not bit for bit. Only the reference test bounds them.
- Prefill misses are read on the CPU while the GPU waits, as on the CPU path. Overlapping them is not done.

## User decision: GPU by default

On 2026-11-07 the user made the GPU the default. `--cpu` selects the CPU path, and `--gpu` stays accepted. Without an integrated GPU the engine stops and points to `--cpu`. The ctest `reference` now runs with `--cpu`, and `reference_gpu` runs the default. `ctest`: 12 of 12 passed.

Prefill on the GPU, 1,314-token prompt, single runs: 105.0 tok/s warm with an 8 GiB cache (I/O 3.5 s of 12.5 s), 79.2 cold (I/O 6.7 of 16.6 s), 141.9 with every expert cached. `-b 1024` gave 111.5 and `-b 2048` 127.1, mostly from less I/O, since each expert is then read once per larger batch. Of the GPU time, matrix kernels are 74%, the DeltaNet update 11%, and input quantization 6%.

## Prompt batch 2048 by default, and the model file on btrfs

The user made `-b 2048` the default (it was 512). At `-c 131072`, the 1,314-token prompt, warm, with `--mem-target-gib 16`, 2 alternated rounds:

| `-b` | GPU activations and scratch | Peak RSS | Prompt tok/s | I/O s |
|---|---|---|---|---|
| 512 | 0.40 GiB | 10.38, 12.97 GiB | 69.69, 73.93 | 8.74, 8.60 |
| 2048 | 0.88 GiB | 11.24, 13.63 GiB | 96.83, 111.60 | 3.37, 3.11 |

So the cost at full context is **0.48 GiB more GPU working memory** (0.88 against 0.40 GiB). Attention scratch is the same in both, 15 tokens per dispatch at 131K. The KV at 131,072 cells is 2.5 GiB in both and is touched only as it fills. Other programs were using about 11 GiB of RAM, so the governor shrank the cache to 1.25-2.74 GiB and absolute speeds are low. The gain comes mostly from I/O: a larger batch reads each expert once for more tokens. `ctest`: 12 of 12 passed.

The model file on btrfs (`/var`, `compress=zstd:1,ssd,discard=async`), checked with `filefrag -v` (`compsize` needs root):
- 12.9 MiB of 17.4 GB is in compressed extents (128 KiB each, scattered). The rest is in 194 uncompressed extents, mean 89 MiB, largest 914 MiB. No `+C` (nodatacow) attribute, so btrfs verifies a crc32c for each 4 KiB block read.
- btrfs has no counterpart to ZFS `recordsize`. Extents are variable and already large here, so a file-level "chunk size" would not change how experts are read. What does matter is the size and number of reads in flight: each expert is 3 `pread`s of 0.2-0.6 MB with `O_DIRECT`, at most 8 at once (the pool threads). The device takes at most 256 KiB per request (`max_sectors_kb`), with `nr_requests` 1023. Phase 6 measured 3.0-3.1 GB/s. The next step is in plan Phase 10.

## Prompt batch 4096 and 8192

At `-b 4096` the GPU path stopped with `gpu: dispatch of 65536 x 1 x 1 groups`, and at 8192 with 131072 groups, because elementwise, norm and quantization dispatches had one group per row or per 256 values. They now spread over a second grid dimension (`ew`, `rmsnorm`, `quant`, with a row bound in the shader). `test_gpu`: PASS. 16 tokens after the 8,192-token prompt are byte-identical at `-b 2048` and `-b 8192`.

The 8,192-token real prompt (`build/igpu/real8k.ids`, see Phase 9) at `-c 131072`, `--cache-mib 8192`, 2 alternated rounds, load 2.8-5.0:

| `-b` | GPU activations and scratch | Peak RSS | Prompt tok/s | NVMe read | I/O s | GPU s |
|---|---|---|---|---|---|---|
| 2048 | 0.88 GiB | 13.38 GiB | 116.86, 111.55 | 28.68 GiB | 12.30, 13.56 | 57.28, 59.05 |
| 4096 | 1.52 GiB | 14.02 GiB | 120.64, 114.29 | 18.97 GiB | 8.09, 9.51 | 59.37, 61.62 |
| 8192 | 2.79 GiB | 15.27-15.29 GiB | 117.91, 111.83 | 13.31 GiB | 6.29, 7.53 | 62.63, 65.31 |

Larger batches read less from NVMe, but GPU time grows by about as much, so the total barely changes: +2-3% at 4096 for 0.64 GiB more, nothing at 8192 for 1.91 GiB more. **The default stays 2048.** At this prompt length, prefill is GPU-bound (about 57 s of GPU time against 12 s of I/O), so plan Phase 10 Steps 4-5 (matrix kernels) matter more than the batch size. Step 2 (prefetch) would hide the remaining I/O at any batch size.

## Phase 10 Step 1: prefill baseline

`python3 -I tools/bench.py prefill` (`exp_prefill` added to `tools/bench.py`). Prefill is what this phase optimizes, so this records the baseline for the current build. All settings: `-c 131072`, `-b 2048` (default), GPU path (default), `--stats`, 16 generated tokens, greedy. Warm and cold follow the semantics of the "Measured against the CPU" table above (`python3 -I tools/bench.py gpu 3`): warm decodes the same ids first with `--warm-tokens`, cold runs a new process with an empty expert cache. Prompts: the 1,314-token `long` prompt (as in the GPU table), and `build/igpu/real8k.ids`, 8,192 real ids (Phase 9), sha256 `32524210452794ab2a891a38738553900464f4d87b160e9caf7716a884637dd3` (fixed, not regenerated). 3 alternated reps, median (range). Raw records in `build/bench/prefill.jsonl` (26 lines: 24 from this run plus 2 from the `ENGINE_BASE` demo below; `docs/roadmap/phase10-evidence/S1/round-1/parse_check.py` checks every line has all fields). AC connected, battery 100% (not charging), per-run load 2.70-7.25 and package temperature 57-88 C over the 24 matrix records (`docs/roadmap/phase10-evidence/S1/round-2/ranges.py`). No main.c change: `--stats` already prints everything the table needs, and records now also carry `ac_online` and `battery_status`.

| Prompt, cache | Prompt tok/s | First token s | I/O s | GPU s | Hit % | GiB read | Peak RSS GiB | Lowest cache GiB |
|---|---|---|---|---|---|---|---|---|
| long warm, 8 GiB fixed | 120.93 (116.04-123.12) | 28.59 | 1.81 | 8.89 | 61.3 | 4.61 | 13.50 | 8 (fixed) |
| long warm, gov 16 | 110.77 (100.40-111.45) | 28.49 | 3.03 | 8.84 | 27.7 (19.9-42.7) | 8.55 | 12.81 | 3.43 (2.74-5.36) |
| long cold, 8 GiB fixed | 86.86 (76.71-89.08) | 16.04 | 5.17 | 9.68 | 0.0 | 11.82 | 13.50 | 8 (fixed) |
| long cold, gov 16 | 85.44 (82.47-90.72) | 16.64 | 5.24 | 9.72 | 0.0 | 11.82 | 12.25 | 3.44 (2.20-4.30) |
| real8k warm, 8 GiB fixed | 113.23 (111.68-115.38) | 151.49 | 9.90 | 62.23 | 56.6 | 21.40 | 13.44 | 8 (fixed) |
| real8k warm, gov 16 | 115.33 (102.74-115.70) | 151.47 | 10.46 | 63.00 | 54.0 (43.8-72.2) | 22.60 | 15.77 | 4.29 (3.43-6.71) |
| real8k cold, 8 GiB fixed | 105.53 (100.12-110.87) | 78.93 | 13.92 | 63.18 | 41.7 | 28.68 | 13.44 | 8 (fixed) |
| real8k cold, gov 16 | 105.64 (103.80-107.81) | 78.80 | 12.70 | 63.88 | 46.9 (23.5-47.5) | 26.08 | 15.77 | 8.35 (4.30-8.39) |

First token is time after process start; warm runs pay the warm-up decode inside it. The cold 1,314-token prompt has 0 hits at `-b 2048` because the whole prompt is one batch. The governor shrank the cache to 2.20 GiB at the worst rep under `--mem-target-gib 16`, which is what the phase has to survive. `gov_shrinks` was 1-6 per run. Real8k warm at fixed 8 GiB reaches 113 tok/s close to the 116.9 of the `-b 2048` row in "Prompt batch 4096 and 8192" above, so the baseline is consistent.

**ENGINE_BASE alternation.** `run_matrix` now duplicates every `build/engine` setting per rep with the binary in `ENGINE_BASE`, labelled `(base)`, for later steps to measure against the previous commit. Each setting stays next to its `(base)` copy, but the order within the pair alternates by rep: even reps run the current binary first, odd reps the `(base)` copy. Without `ENGINE_BASE` the order is unchanged. The reason is first-run bias: with the old fixed order the review measured 92.53 against 115.80 tok/s with the same binary on both sides, and every later step compares current against base. Demo, 2 reps, long warm at fixed cache, `ENGINE_BASE` a copy of `build/engine` (`ENGINE_BASE=build/engine-base-copy python3 -I tools/bench.py prefill 2 long warm fixed`): current 95.04 and 127.77, base 131.43 and 123.74 tok/s, the pair order visible swapped between reps 0 and 1 (log `docs/roadmap/phase10-evidence/S1/round-2/prefill_demo.log`). The demo's four records were removed afterwards (the binary copy too), so `build/bench/prefill.jsonl` still holds only the 26 baseline lines.

**Generation baseline.** The GPU-path generation at 8K, 32K and 131K comes from the existing experiment `exp_gpu` (`python3 -I tools/bench.py gpu 3`, the run behind the "Measured against the CPU" table above); it already covers all three contexts on the GPU path, so nothing was added. Rerun now, 3 alternated reps (`build/bench/gpu.jsonl`, last 42 lines):

| Setting | GPU tok/s | CPU tok/s |
|---|---|---|
| gen, 8,192 cells | 12.96 (10.15-13.58) | 8.02 (7.39-8.78) |
| gen, 32,768 cells | 11.45 (11.29-11.66) | 5.53 (5.28-6.33) |
| gen, 131,072 cells | 7.98 (7.63-9.11) | 2.72 (2.57-2.94) |

These GPU medians sit slightly under the 14.55 / 12.00 / 9.31 of the earlier table at the same settings; the desktop was busier now: per-run load 3.29-9.78 over the 42 new `gpu.jsonl` records against 4.71-9.16 over the 42 records of the older run (the text above that table gives 5.6-8.7, a range of per-setting medians); `ranges.py` computes them. No failures. src/main.c was not touched, so `ctest` was not rerun; `python3 -I -m py_compile tools/bench.py` passes.

## Phase 10 Step 2: expert prefetch

**Design.** `ec_prefetch` reads the next layer's experts from NVMe while the GPU runs the current
one. `gpu_decode_rows` prefetches layer 0 after `vkQueueSubmit` and layer il + 1 after part B is
signalled, for batches of at least `PREFETCH_MIN_TOKENS` (src/gpu.c, set to 1024 by the sweep
below). Candidates are all 256 experts of the layer, ordered by `expert_counts` descending, ties
by id. Room is `n_slots - n_pinned - moved`; it never evicts a pinned slot or one of the layer's
own present experts. Loaded slots go in at the MRU end. Prefetch reads are charged to their own
stats (`prefetched`, `prefetch_bytes`, `prefetch_seconds`, `prefetch_used`), so `io` stays the time
the GPU waits; `--stats` prints a `prefetch` line. Round 2 added: the cache records the slots a
prefetch loaded (`pf_slot`), and the next `ec_acquire` (or `ec_prefetch`) frees the ones that were
not used (unmapped, back on the free list, memory returned, not counted as evictions). The
`--cpu` path and the governor minimum are unchanged. Single-token decode has no outstanding
prefetched slot, so `ec_acquire` does what it did before.

**Round-1 diagnosis, corrected.** The 8K generation setting has two prompt batches over
`SCAN_MIN_TOKENS`, both the 32-token `code` prompt: the warm-up prompt and the timed prompt. The
other 168 warm-up tokens are single-token decodes and `--bench-fill-context` only copies KV rows.
The candidate cap `min(256, tokens * 8)` is 256 at 32 tokens, so each batch read every expert of
every layer, while a 32-token batch routes about 82 per layer (round 1: 17351 read, 6588 used,
62% unused). Loaded slots went in at the MRU end and stayed above the hot single-token set:
evictions 840 -> 18436, generation hit 96.9% -> 85.9%. Under `--mem-target-gib 16` they filled
free slots, RSS rose, and the governor shrank the cache. The prefetch also ran on the decoding
thread and outlasted the GPU's layer at 32 tokens: the timed 32-token prompt took 3.19-4.40 s
against 0.28-0.37 s. (The round-1 text "the 200-token warm-up batch" was wrong.)

**Threshold sweep** (`docs/roadmap/phase10-evidence/S2/round-2/sweep.py`, `sweep-a/b/c.jsonl`; `ENGINE_BASE=build/base-src/build/engine`,
`PREFETCH_MIN_TOKENS` = 16 for the sweep, 2 reps alternated, `-c 131072 -b 2048`, 1 generated
token). Median prompt seconds, new / base, for cold and warm, at the fixed 8 GiB cache (F) and
with `--mem-target-gib 16` (G); `*` marks new above base:

| Prompt | cold F | cold G | warm F | warm G |
|---|---|---|---|---|
| code (32) | 12.92 / 6.51 * | 7.46 / 3.76 * | 4.55 / 0.43 * | 4.77 / 0.55 * |
| 64 | 8.67 / 6.36 * | 8.08 / 6.15 * | 3.92 / 0.64 * | 5.00 / 0.64 * |
| 128 | 10.19 / 9.57 * | 9.38 / 8.12 * | 6.17 / 1.19 * | 5.78 / 2.39 * |
| 200 | 10.17 / 10.48 | 7.73 / 7.96 | 3.54 / 1.80 * | 5.18 / 3.25 * |
| 256 | 8.98 / 8.12 * | 8.71 / 7.83 * | 3.70 / 2.33 * | 5.10 / 3.81 * |
| 512 | 9.71 / 11.27 | 9.09 / 10.91 | 5.29 / 4.77 * | 5.64 / 7.51 |
| 1024 | 15.42 / 16.52 | 10.93 / 14.59 | 8.37 / 9.73 | 9.86 / 10.16 |
| 1,314 | 14.57 / 16.36 | 13.79 / 15.53 | 9.15 / 10.84 | 10.55 / 12.59 |
| 2048 (real8k) | 19.64 / 22.75 | 19.95 / 20.88 | 13.75 / 15.39 | 13.72 / 17.11 |

Rule: the smallest measured N at which, from N up, new is not above base in all four columns.
That is 1024, so `PREFETCH_MIN_TOKENS = 1024`. The margin at 1024 warm G is small (9.86 against
10.16, 2 reps).

**Round-2 checks** (threshold 1024, prefetch on with or without the governor; the governor-on numbers are superseded by round 4 below):
- `ctest` 12/12 passed (`ctest.log`, 217 s); `test_expert_cache` PASS.
- Tests: T1-T6 kept, T7 rewritten (its older resident expert is a non-prefetched slot), T8 (room
  reduced by present experts), T9 (a second acquire is no new use and releases at MRU), T10
  (loaded slots stay mapped), T11 (unused prefetched slots dropped, not evicted). Fail-first
  (`failfirst-tests.log`): the old cache code fails T11 (`slots_used == 1`).
- Mutations (`mutations.log`, `mut/mut_*.log`; each applied to a scratch copy, then deleted):
  M1 room ignores `n_pinned` -> T2; M2 wrong expert offset -> T1 ("wrong byte"); M3 no `map`
  update -> T1 block; M4 no MRU move -> T4; M5 prefetch counted in `misses` -> T1 block; M6
  `fresh` cleared on a prefetched hit -> T7; R4b room ignores `moved` -> T8; R8 `prefetched` not
  cleared -> T9; R14 loaded slots at the cold end -> T10; no drop -> T11; drop before the hit
  loop -> T1 (not T11); drop counted as eviction -> T2 (not T11). `mut_M1_pinned_slot.log` is a
  first M1 patch that did not change behavior (exit 0), kept for the record. M7 (gpu.c
  prefetches layer il, scratch source copy): `prefetch 3156 experts, 252 used`, prompt I/O 1.97 s
  against 0.00 s (`stats-m7.log`, `stats-new.log`).
- Byte-for-byte (`cmp.log`): 1,314-token prompt and `real8k.ids`, `-c 131072 -b 2048
  --cache-mib 8192`, 32 greedy tokens, stdout and `--dump-logits` identical to base; the 1,314
  prompt once more with `--mem-target-gib 16`, identical. Dumps deleted.
- Stats check, long prompt warm at 8 GiB (`stats-*.log`): new prompt 8.90 s, I/O 0.00 s, hit
  100%, `prefetch 15087 experts, 12191 used`, `routing` 0.174 s; base 10.10 s, I/O 1.96 s, hit
  61.3%, `routing` 0.011 s. The drop adds about 0.16 s to routing.

**Prefill, new against base** (`prefill 4`, 4 reps alternated, `prefill.jsonl`,
`prefill-medians.md`; tok/s median (range)):

| Setting | New | Base | New I/O s | Base I/O s |
|---|---|---|---|---|
| long warm 8 GiB | 141.75 (94.35-148.46) | 129.77 (92.45-131.87) | 0.00 | 2.04 |
| long warm gov 16 | 145.16 (140.50-150.69) | 108.97 (106.68-109.34) | 0.00 | 3.84 |
| long cold 8 GiB | 105.55 (94.30-115.95) | 88.05 (83.77-92.54) | 0.02 | 5.95 |
| long cold gov 16 | 109.78 (107.60-123.44) | 91.32 (88.84-93.84) | 0.02 | 5.41 |
| real8k warm 8 GiB | 128.94 (112.44-131.87) | 119.78 (115.46-123.60) | 0.00 | 10.00 |
| real8k warm gov 16 | 132.13 (101.45-133.94) | 108.55 (83.59-118.82) | 0.00 | 13.72 |
| real8k cold 8 GiB | 122.47 (111.59-126.21) | 108.57 (103.23-109.96) | 0.09 | 14.85 |
| real8k cold gov 16 | 126.46 (121.48-127.40) | 102.44 (101.24-103.02) | 0.08 | 19.39 |

All eight settings are faster than base (the system was busier than in round 1; compare within
the table).

**Short prompts** (`short4.jsonl`, 4 reps alternated, median prompt s, new / base). No prefetch
runs below 1024 tokens (`prefetch 0 experts`), so the code path is the base's:
code cold F 3.03 / 3.13, cold G 3.02 / 2.94, warm F 0.62 / 0.53, warm G 0.50 / 0.55;
long@200 cold F 9.04 / 8.75, cold G 8.47 / 8.29, warm F 1.95 / 1.95, warm G 3.81 / 3.38.
Four medians are slightly above base; the ranges overlap (e.g. code warm F 0.53-0.83 against
0.42-0.57, long@200 warm G 3.55-3.92 against 3.16-4.05).

**8K generation** (`gen8k.py`, `gen8k2.jsonl`, 4 reps alternated, `prefetch 0 experts`):
governor 16: 14.85 (14.00-15.61) new, 14.55 (13.63-15.69) base tok/s, gen hit 97.7% both, RSS
11.59 both, lowest cache 13.13 both; fixed 8 GiB: 16.23 (15.73-16.26) against 16.29
(15.56-16.50), hit 96.9% both. Not slower.

**Generation after a prefetching prompt, round 2** (`docs/roadmap/phase10-evidence/S2/round-2/aftergen.py`): with the
governor on, generation was slower than base in three of four settings (long gov 5.89 vs 7.65
tok/s, real8k gov 5.50 vs 9.93, long 8 GiB 11.13 vs 12.07, real8k 8 GiB level). Review 2
(`docs/roadmap/phase10-evidence/S2/review-2/`) corrected the explanation given at the time. Every shrink came from system PSI
`full avg10 >= 5`, not from memory: MemAvailable stayed at 11.8 GiB or more in every sampled run,
and peak RSS was level (new 12.24-12.94 GiB, base 12.25-12.94). The prompt with prefetch spent
about twice as long over the PSI threshold (real8k gov: 219-279 over-threshold 10 Hz samples
against 119-139 for base, with a prompt 15 s shorter; PSI full total 4.75 s against 1.71 s in one
vmstat-bracketed run), so the governor shrank 9-13 times against 6-7, ending at 1.25-1.41 GiB
against 2.19-2.74, with gen hit 61-66% against 79-83.5%. The memory the drop releases
(`release_slot_memory`) is not the cause: a variant without it had 3.17M minor faults instead of
5.3M and the same shrinks and speed. The long 8 GiB figure is within noise: generation I/O is
level (2.55 against 2.52 GiB read, 1.29-1.70 against 1.42-1.56 s), and the low median came from
one run's GPU stage (6.205 s against 3.1-3.7 s). The kernel mechanism behind the extra PSI stall is
not established (round 3, the diagnosis, was cancelled).

## Round 4: prefetch only when the governor is off

Decision (user, 2026-11-09): the governor interaction is deferred. `gpu_prefetch_layer` returns
at once when `m->tick` is set, which only `--mem-target-gib` does, so with the governor the code
path is the base's; without it (`--cache-mib N`) prefetch runs as before for batches of at least
`PREFETCH_MIN_TOKENS` = 1024. Round 3's diagnostic instrumentation, `MADV_NOHUGEPAGE` experiment
and its test T16 were removed; `src/governor.*` and `tests/test_governor.c` equal HEAD. Kept from
round 3: tests T12-T14 (a shrink between prefetch and acquire, memory returned by the drop, two
prefetches without an acquire) and the `n_expert > 256` guard in `gpu_prefetch_layer`.

Checks on the final code (`docs/roadmap/phase10-evidence/S2/round-4/`, no source edit after them): `ctest` 12/12; mutations
M1-M6, R4b, R8, R14, the three T11 mutations, X1, X2, X4 and X6 each fail a named test
(`mutations.log`); M7 (prefetch layer il): `prefetch 3156 experts, 252 used`, prompt I/O 2.06 s
against 0.00 s (`stats-*.log`). G1 (remove the `m->tick` check, scratch copy): real8k with
`--mem-target-gib 16` prefetches 37654 experts, the real code 0 (`g1-gov.log`,
`g1-mutant-gov.log`); with `--cache-mib 8192` it prefetches 25314 (`g1-fixed.log`). `cmp` of
stdout and `--dump-logits` against base is identical for the 1,314-token prompt and `real8k.ids`
at 8 GiB and the 1,314 prompt at `--mem-target-gib 16` (`cmp.log`).

**Prefill, 4 reps alternated** (`prefill-medians.md`, tok/s median, new / base):

| Setting | New | Base | Ratio |
|---|---|---|---|
| long warm 8 GiB | 143.84 | 128.92 | 1.12x |
| long warm gov 16 | 110.43 | 108.07 | 1.02x |
| long cold 8 GiB | 84.72 | 82.91 | 1.02x |
| long cold gov 16 | 91.34 | 85.55 | 1.07x |
| real8k warm 8 GiB | 130.03 | 112.58 | 1.16x |
| real8k warm gov 16 | 109.57 | 108.75 | 1.01x |
| real8k cold 8 GiB | 122.89 | 107.53 | 1.14x |
| real8k cold gov 16 | 102.47 | 104.69 | 0.98x |

The fixed-cache settings are faster (the cold long one by 2%, with a wide range 62-123 against
77-93; this machine was loaded). The governor settings share base's code path; the one median
below base (real8k cold gov, -2%) is inside the ranges. The best number, 143.84 tok/s (long warm,
8 GiB), is 256 tok/s short of the 400 tok/s target (36% of it).

**Generation after a prompt** (`aftergen.out`, 4 reps, tok/s median (range), new / base):
long 8 GiB 11.33 (10.85-11.62) / 12.01 (11.23-12.43), gen hit 90.6 / 90.7, prefetch 9984 read,
8536 used; long gov 9.89 / 9.37, hit 85.7 / 84.0, shrinks 3 / 4, lowest cache 5.37 / 4.83 GiB,
prefetch 0; real8k 8 GiB 12.21 / 12.34, hit 91.3 / 91.5, prefetch 25314 / 21562; real8k gov 12.09 /
12.34, hit 91.5 / 94.2, shrinks 2.5 / 1.5, lowest 6.03 / 7.53, prefetch 0. The long 8 GiB median
is 5.7% under base with overlapping ranges and level hit rate, as in review 2 (a noise result);
the governor settings are the base code path.

**8K generation** (`gen8k.out`, prefetch 0 experts): governor 13.38 / 13.43 tok/s, fixed 14.75 /
14.09, hit 97.7 and 96.9 both, shrinks 0. **Short prompts** (`short4-medians.txt`, 4 reps, median
prompt s, new / base; prefetch is off below 1024 tokens): code cold 1.98 / 2.06 fixed, 1.81 / 1.81
gov; warm 0.29 / 0.28 and 0.29 / 0.29; long@200 cold 6.05 / 5.89 and 5.67 / 5.50, warm 1.90 / 1.75
and 2.65 / 2.64. The long@200 medians are 1-9% above base inside overlapping ranges, the same
code path.

**Go/no-go: kept.** Prefill is faster with a fixed cache and level with the governor, output is
byte-identical, 8K generation and the governor-on paths equal base. One residual: long 8 GiB
generation after the prompt reads 5.7% under base (within noise). The governor interaction (why
prefetch raises PSI stall time) is deferred, so prefetch is off whenever `--mem-target-gib` is
given. S2 alone does not approach the 400 tok/s target.

## Phase 10 Step 3a: read-rate probe

`tools/io_probe.c` (tool only; the engine is unchanged) reads the model's real routed-expert spans
as `load_task` does: per layer, 768 reads (expert, then gate/up/down), each the 4096-aligned span
of one part, `O_RDONLY | O_DIRECT`, all of a layer's reads done before the next layer starts. Each
measurement reads consecutive layers (6 layers, at least 2 GiB, 2.26 GB) and the starting layer
moves on each measurement. Methods: `pool 8` (the current `pool_run` pattern), `threads D` (plain
pthreads on CPUs 0-7, atomic claim, barrier per layer), `uring D` (raw `io_uring`, D reads in
flight; each measurement opens, uses and closes its ring on a new pthread on CPUs 0-7). One
untimed pass (`pool 8`, layers 0-5) precedes the timings. 3 reps, 15 settings per rep, reverse
order on odd reps. Evidence: `docs/roadmap/phase10-evidence/S3a/round-2/` (`probe.out`).
On AC, load average 6.8-8.4 during the run. `--check` locates each checked part again from the
tensor table and compares it with a buffered read (passes; mutants with a shifted read, expert
`e + 1` and reversed part order all fail it).

Round 1 reported `uring` flat at about 2.4 GB/s and concluded that only deeper `threads` queues
beat `pool 8`. That was an artefact: the probe opened a startup ring, and every ring measured
after it in the same process flattened (cause inferred, not traced; likely the task's io-wq
sizing). The fresh-process runs in round 2 (`fresh.log`) reach the same rates as the rings inside
the full run: median in-process / fresh-process GB/s at depth 8, 32, 64: 2.99 / 3.01, 4.73 / 4.73,
4.76 / 4.73. A separate finding: the first measurement in any process reads slower (about 3.5 GB/s
at depth 32 and 64 instead of 4.7, seen with `uring`; later measurements in the same process
reach 4.7), which is why the untimed warm-up pass was added (diagnostics in `old/`). I did not isolate which of ring-per-thread and the removal
of the startup ring matters on its own.

Per layer (IQ4_XS file): layers 0-33, 35-37: 1458176 raw bytes per expert, 376438784 span bytes,
need 2.94 GB/s at 400 tok/s (0.128 s per layer); layers 34, 38: 454033408 span bytes, 3.55 GB/s;
layer 39: 508559360 span bytes, 3.97 GB/s. Total 15.34 GB (14.29 GiB), batch average need
3.00 GB/s (5.12 s). These are 0.7-1% above the figures first expected. Device rating: 5 GB/s.

| setting | GB/s median (range) | ratio to pool 8 |
|---|---|---|
| pool 8 | 3.00 (2.99-3.02) | 1.00 |
| threads 1 / 2 / 4 | 0.85 / 1.64 / 2.47 | 0.28 / 0.55 / 0.83 |
| threads 8 | 3.05 (2.87-3.10) | 1.02 |
| threads 16 | 3.98 (3.55-3.99) | 1.33 |
| threads 32 | 4.78 (3.90-4.80) | 1.60 |
| threads 64 | 4.82 (4.43-4.82) | 1.61 |
| uring 1 / 2 / 4 | 0.83 / 1.61 / 2.37 | 0.28 / 0.54 / 0.79 |
| uring 8 | 3.07 (3.04-3.07) | 1.02 |
| uring 16 | 4.01 (3.94-4.06) | 1.34 |
| uring 32 | 4.79 (4.70-4.79) | 1.60 |
| uring 64 | 4.82 (4.80-4.82) | 1.61 |

Conclusions:
- S3b's condition (best at least 1.20x `pool 8`) is met by both families at depth 32 and above.
  Best `threads` is `threads 64`: 4.82 GB/s (range 4.43-4.82), 1.61x `pool 8`. Best `uring` is
  `uring 64`: 4.82 GB/s (4.80-4.82), 1.61x. They are equal within their ranges, and `threads 32`
  / `uring 32` (4.78 / 4.79) are within 1% of them, so the rate does not favour `io_uring`; the
  simpler change is a deeper pool (32-64 reads in flight). Also `io_uring` does not beat the
  pool at the same depth (1.02x at 8). To get the `uring` rate the engine would need a reading
  thread that owns its ring and keeps 32 or more reads in flight; for `threads`, 32-64 reader
  threads.
- Governor-minimum need (2.97 GB/s average, 3.95 worst layer; probe header 3.00 and 3.97): `pool 8`
  (3.00) just meets the average and not the worst layer; settings at depth 16 (3.98, 4.01) meet
  both by about 1%; depth 32 and 64 (4.78-4.82) meet both with 20% to spare.
- `--cache-mib 8192` need measured in S1: 1.12 GB/s (real8k warm) and 1.51 GB/s (long warm) are met
  by every setting from depth 2 up (1.6 GB/s), and by `pool 8`.

Prefill is unchanged by this step and is still 256 tok/s short of 400.

## Phase 10 Step 3b: batch expert reads through reader threads

Design: each `expert_cache` owns 32 plain pthreads (`EC_READERS`), created in `ec_create` with an
explicit affinity of every online CPU (without it they inherit CPU 0, because `pool_create` pins its
caller) and stopped and joined in `ec_destroy`. They sleep on a condition variable between runs. A
batch `ec_acquire` with misses (`in_batch` 1) and every `ec_prefetch` publish their `load_task`
list, wake the readers, which claim tasks from an atomic counter, and wait until every reader has
finished the run. `in_batch` 0 acquires (decode) still use `pool_run`, so single-token code is the
base's. Slot layout, LRU, prefetch rules and `ec_memory` are unchanged.

Checks: `test_expert_cache` (T14 now asserts the memory release in `ec_prefetch`; T15: 192 reads per
layer, 24 rounds of batch acquire, prefetch, shrink and grow, thread count restored after
`ec_destroy`) and all 13 ctest tests pass, including `reference` and `reference_gpu`. Stdout and
logits equal the base (05db139) for the 1,314-token prompt and `real8k.ids`, with `--cache-mib 8192`
and with `--mem-target-gib 16`. During a real8k prompt each of the 3 caches has 32 reader threads
allowed on CPUs 0-7, and the engine pool workers keep one CPU each, as at base.

`bench.py prefill 4`, new against base, median tok/s and `io` stage seconds (best prefill in the
run: 135.56 tok/s, 2.95x short of 400, 264 tok/s):

| setting | new tok/s | base tok/s | new io | base io |
|---|---|---|---|---|
| long warm, governor 16 | 120.44 | 114.11 | 1.73 | 2.33 |
| long cold, governor 16 | 103.71 | 94.85 | 2.74 | 4.07 |
| real8k warm, governor 16 | 116.27 | 114.92 | 5.42 | 5.81 |
| real8k cold, governor 16 | 112.04 | 104.95 | 7.95 | 12.48 |
| long warm, 8192 fixed | 129.50 | 133.46 | 0.00 | 0.00 |
| long cold, 8192 fixed | 127.97 | 129.31 | 0.01 | 0.01 |
| real8k warm, 8192 fixed | 121.80 | 122.12 | 0.00 | 0.00 |
| real8k cold, 8192 fixed | 121.37 | 120.90 | 0.07 | 0.03 |

With the governor, prefill is 1% to 9% faster and `io` time falls 7% to 36%. With 8192 MiB fixed it
is within 1% except long warm, which was re-measured with 6 reps (`bench.py prefill 6 'long warm'
'8192'`, review): new 132.00 (94.01-134.06) against base 131.93 (124.84-134.21) tok/s, prompt hit
100%, `io` 0.00 s both, `p:gpu` 9.72 against 9.75 s: equal. With all hits the readers do no reads
there. Generation at 8K (4 reps): governor 16 15.71 against 15.54 tok/s; fixed 8192 15.23 against
15.41 (the new range has one low rep, 7.36; base's lowest is 10.87).

Go/no-go: prefill is faster where reads block (governor), `reference_gpu` passes, and 8K generation
is equal within the ranges. Prefill is still far from 400 tok/s; reads are not its main cost any
more (`p:gpu` is 9-10 s of the 1,314-token prompt).

## Phase 10 Step 4: tiled matrix kernel for batches

`src/shaders/mt.comp` (`mt_q8_0`, `mt_iq3_s`, `mt_iq4_xs`, `mt_q6_k`) takes batches of 64 tokens or
more (`MT_MIN`), dense and routed experts. A group of 256 threads covers 64 weight rows by 64 input
rows (`MT_BM`, `MT_BN`; the handoff builds expert tiles of 64 members). It walks the rows 4
sub-blocks (`KB`) at a time: all threads decode the weight sub-blocks of the step once into shared
memory (int8 words, scale, integer sub-scales; about 24 KiB with the IQ3_S grid), load the inputs'
int8 words and scales, and each thread multiplies 4 rows by 4 inputs with `dotPacked4x8EXT`. The
integer math is the same as `mm.comp`'s: per 32-value sub-block `acc += (d_w * dx) * float(lo * s_lo + hi * s_hi)`.
For Q8_0, IQ3_S and IQ4_XS `s_lo == s_hi`, so the shader sums all 8 dot products and multiplies once
(the same integer); Q6_K keeps `lo` and `hi` apart. Only the order of the float additions changes: one
thread adds a (row, input) pair's sub-blocks in order, where `mm.comp` adds 16 lane partials with
`subgroupClusteredAdd`. F32 matrices and batches under 64 tokens keep `mm.comp` (8-input tiles);
`mv_*` and its dispatch are unchanged. Subgroups are 16 as for the other matrix kernels.

Tests (`tests/test_gpu.c`, ctest `gpu_kernels`; the check now runs n = 1, 13, 64 and 97, with the
input buffer sized by `n_ubatch` = 128): every quantized type on real weights at 64 (one whole tile)
and 97 (a whole tile and a partial one); an expert case through `tiles`, `in_idx`, `out_idx`, a
`table` of 4 experts and an indirect dispatch, 1, 40, 7 and 70 members (70 = one whole tile and
one partial), permuted input and output rows, output pre-filled with NaN, for the gate and down
matrix of layers 0, 34 and 39 (IQ3_S, IQ4_XS, Q6_K). 62 cases pass, relative difference 1e-7 to
5e-7 against the CPU (limit 1e-5), quantized inputs identical. Fail-first
(`failfirst.err`, in `docs/roadmap/phase10-evidence/S4/round-1/`): with the tests and the handoff
asking for tiles of 32 (the first size tried) but still dispatching the old kernel, which does 8
inputs per group, 28 cases failed: the 6 expert cases (inf: unwritten output rows) and the 22
quantized dense cases at n = 64 and 97 (max difference about 1); a run with tiles of 8 on the old
kernel (`harness-oldkernel.err`) passed all 62, so the new cases do not need the new kernel to be wrong.
Mutations (`mut/`, each rebuilt, each fails `gpu_kernels`): T1 last sub-block of a row dropped (28
cases fail), T2 count of a full tile in a partial tile (6, the expert cases), T3 `lo`/`hi` scales
swapped (8, the Q6_K cases), T4 barrier between staging and use removed (28), T5 table index minus
one (6), T6 `out_idx` row plus one (6). The restored shader and `.spv` files have the same
SHA-256 as before the mutations (`mut/orig.sha256`, `mut/after.sha256`).
`ctest --test-dir build` on the final code: 13 of 13 pass (`ctest.log`), including `reference`,
`reference_gpu` and `gpu_kernels`. The 37-token prompt of `reference_gpu` is under `MT_MIN`, so it does
not run the tiled kernel; a build with `MT_MIN` 2 run through `tests/verify_reference.sh --gpu`
(`reference_gpu_mtmin2.log`) passes too: min logit cos 0.995843 against the noise floor 0.995361,
routing match 0.8196 against 0.8340, top token match 1.0.

Kernel timing (`GPU_CHECK_TIME=1 GPU_CHECK_NMAX=2048`, last of 6 submissions; old is
`GPU_CHECK_OLD=1`, `mm.comp`; `kernel-timing.txt`): at n = 512 the new kernel is 2.5 to 4.4 times
faster, at n = 2048 2.6 to 4.5 (q8_0 attn_qkv 55.96 against 19.02 ms, ssm_out 27.71 against 9.52,
q6_k output (4099 rows) 45.85 against 12.33, IQ3_S expert gate 4.31 against 1.41, IQ4_XS expert down
6.46 against 1.45, Q6_K expert down 7.09 against 1.70). 34 G int8 multiply-adds in 19 ms is about 1.8 T
a second; with the scale and conversion work around every 8 dot products this vector path is
near its ceiling, and what is left is for the XMX kernel (S5). Tuning (`tune/`, `tune.sh`),
2048-token timing of the q8_0 qkv matrix in ms, and the long warm prompt in tok/s where measured:
64 rows x 32 inputs x KB 8 49.1 (mapping lanes over rows) then 34.4 (lanes over a row's sub-blocks);
64x64 KB 8 28.3; 64x64 KB 4 18.7 (219 tok/s); 64x64 KB 2 20.6; 64x128 KB 4 19.7 (200 tok/s); 64x32 KB 4
34.8 (186 tok/s); 4x8 and 8x4 register tiles per thread 57-61 (spills); 128x64 8x4 KB 4 26.4 (189 tok/s);
loading the next step into registers while computing 20.1; chained `dotPacked4x8AccSatEXT` 19.0 (same).
Removing the decode or the input loads in turn changed the time by under 20%: the compute loop
(shared-memory reads, 4 x 4 x 8 dot products and the float steps) sets the time.
`MT_MIN` from warm prompt times (3 reps, `tune/minsweep.txt`, fixed 8 GiB): at 32 tokens the tiled
kernel was slower (median about 0.5 against 0.4 s), at 64 and 128 equal, at 200 1.43 against 1.76 s,
at 256 1.70 against 2.24, at 512 2.87 against 4.28; `MT_MIN` is 64.

Prefill, 1,314-token prompt, warm, `--cache-mib 8192`, one run each, the power state was not logged per
run (see below): 211-219 tok/s with the tiled kernel against 127-131 for the base build (`d0e5201`).
`ENGINE_GPU_PROFILE=1`, long prompt, `-n 1`, cold, ms per decode averaged over 2 decodes
(`profile-compare.txt`): matrix kernels 3257 -> 1407 ms (q8_0 1374 -> 554, IQ3_S 943 -> 422,
IQ4_XS 714 -> 233, Q6_K 42 -> 14; F32 `mm` unchanged at 150), everything listed 4533 -> 2713 ms
(gdn 618 -> 637, quant 270 -> 285 are the next costs).
Greedy 32 tokens of the long prompt (`greedy-base.out`, `greedy-new.out`): the text is equal for
the first 20 tokens and then differs ("a software library designed for running Large" against "a
high-performance library designed for Large"); the logits of the two builds have cosine >= 0.9977
over steps 0 to 26 (the first 26 have the same top token; step 26, a top-two gap of 0.28 in base, is
where the top token changes and the later steps compare different contexts) (`logits-compare.txt`).
That is the size of the noise floor of `reference_gpu` (routing flips between near-equal experts),
not a kernel error: the matrix kernels pass `gpu_kernels` at 1e-7.

Speed, run after a power outage once AC was back (`bench.py prefill 4` with `ENGINE_BASE=build/base-s4-src/build/engine`,
`d0e5201`; raw `prefill.jsonl`, `prefill4.out`; tok/s median, new against base):

| Setting | new | base | gpu stage s (new / base) |
|---|---|---|---|
| long warm, 8192 fixed | 213.40 (169.52-222.23) | 131.36 (110.68-133.75) | 5.90 / 9.73 |
| long cold, 8192 fixed | 180.79 | 116.91 | 6.71 / 10.58 |
| long warm, governor 16 | 173.72 | 116.20 | 5.28 / 8.98 |
| long cold, governor 16 | 133.61 | 99.32 | 5.65 / 9.25 |
| real8k warm, 8192 fixed | 207.79 | 123.50 | 38.72 / 65.52 |
| real8k cold, 8192 fixed | 199.25 | 123.41 | 39.76 / 65.02 |
| real8k warm, governor 16 | 170.82 | 115.37 | 36.47 / 64.12 |
| real8k cold, governor 16 | 159.33 | 108.25 | 36.87 / 63.53 |

Every setting is faster (1.3 to 1.7 times). The best prefill is 213.4 tok/s (long warm, 8192 fixed; one rep
reached 222.2), 53% of 400 and 187 tok/s short. Load was 5-14 and the package 75-82 C, the same for both
binaries (alternating order). Generation at 8K (4 reps, `gen8k.py`, `gen8k.out`): governor 16 15.71
(15.44-16.63) against 15.41 (14.60-16.52) tok/s, fixed 8192 16.12 (16.03-16.13) against 16.15
(15.99-16.24): not slower. Short prompts, prompt seconds, median of 4 (`short4-medians.txt`): code cold
1.79 / 1.83 (fixed / governor) against 1.79 / 1.89, code warm 0.51 / 0.51 against 0.49 / 0.51 (equal within
the ranges), long@200 cold 5.31 / 5.58 against 6.14 / 5.90, warm 1.67 / 2.56 against 1.94 / 3.17.
Prefetch sweep (3 reps, `sweep-medians.txt`, `pf-medians.txt`): prompt seconds new against base at 512
tokens warm fixed 3.24 / 4.59, 1024 5.15 / 8.45, 2048 8.42 / 14.99; cold fixed 6.62 / 8.26, 6.53 / 9.68,
9.56 / 16.17. `PREFETCH_MIN_TOKENS` against the new kernel (same binary but for the constant): prefetch
on at 512 tokens (threshold 256) is 7% faster cold (5.33 against 5.74 s) but 43% slower warm (4.52 against
3.15 s); prefetch off at 1024 and 2048 (threshold 4096) is slower (7.65 against 6.49 s cold and 5.26 against
5.17 warm at 1024; 11.31 against 9.57 and 8.85 against 8.41 at 2048). 1024 still holds.

Where the wall time goes, warm 1,314-token prompt, `--cache-mib 8192`, new build (`ENGINE_GPU_TIMING=1`,
new: a timestamp pair at the start and end of each of the 81 command buffers, no barriers added; one line
per batch of 1024 rows or more; `gap-timing.txt`, 3 runs, the second line of each is the measured prompt):

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| wall prompt (decode) s | 6.82 | 6.35 | 6.12 |
| GPU busy, sum of buffers s (A / B / head) | 4.91 (3.45 / 1.45 / 0.01) | 4.91 (3.49 / 1.41 / 0.01) | 4.85 (3.44 / 1.41 / 0.01) |
| GPU idle between buffers s | 1.90 | 1.43 | 1.27 |
| CPU waiting for the GPU s | 4.67 | 4.33 | 4.17 |
| CPU handoffs (t_cpu) s | 0.32 | 0.33 | 0.30 |
| CPU in `gpu_prefetch_layer` calls s | 1.80 | 1.67 | 1.63 |

Wall = GPU busy + GPU idle (1.3-1.9 s, 21-28%); embed 0.002 s and recording 0.005 s are negligible. The
busy time includes the barriers inside each buffer and is not the sum of kernel times (the serialized
`ENGINE_GPU_PROFILE` total is higher). The CPU side adds up to the wall time: waiting 4.2-4.7 + handoffs
0.3 + prefetch calls 1.6-1.8. The idle gaps happen where the GPU has finished part A and waits for the
handoff: the handoff (about 8 ms a layer) always idles it, and the prefetch call (about 40 ms a layer;
what it does there was not profiled further) runs after the semaphore signal, so
if it outlasts the GPU's next part A the CPU is late to the next poll; that is the likely source of the
1.0-1.6 s of idle beyond the handoffs, not measured separately. With the governor (prefetch off, not warm: hit rate 34-43%) the idle is 2.1-2.2 s
against handoffs of 1.7-1.9 s, mostly NVMe reads in the handoff. So at most about 1.3-1.9 s of 6.1-6.8 s
is recoverable by overlap (a prefetch that does not delay the poll, or a poll thread apart from it); the
rest is GPU work: 4.9 s, of which gdn, quant and attention are the part the tiled kernel did not touch.

## Phase 10 Step 4b: keep the pages of dropped prefetch slots

**Round 1 (measurement).** A scratch copy of S4 (commit 3a97c81) timed every layer of the warm 1,314-token
prompt (`--cache-mib 8192`, `ENGINE_GPU_TIMING=1`, 3 runs; `docs/roadmap/phase10-evidence/S4b/round-1/part1-table.txt`).
The prefetch call is almost all reader time (non-read part 0.001 s in total). It takes 1.5-27 ms in layers
1-21 and about 74-91 ms from layer 22 on, against windows of 105-140 ms; only a few layers in run 3 run over (sum of
overruns 0.000 / 0.000 / 0.035 s, wall 6.24-6.45 s). A read two windows ahead would not help. So the prefetch call
does not make the CPU late to the next handoff, and a non-blocking prefetch would gain under 2% of wall time.
The GPU gaps before each part B (1.19-1.36 s in total) are mostly 20-55 ms per layer (from 1.9 ms, up to 290 ms in
the cold pass), and the handoff is 0.2-14 ms.

**Cause (review, `docs/roadmap/phase10-evidence/S4b/review/gap-breakdown.md`).** With GPU timestamps mapped to the CPU
clock, the 1.26-1.40 s of gaps in the warm pass is: notice 0.004-0.005 s, handoff 0.24 s, the `vkSignalSemaphore`
call 0.02-0.05 s, and launch latency (signal returns to part B starting) 0.97-1.12 s, 17-43 ms per layer. With
`release_slot_memory` returning at once (`RV_NODN`) the gaps fall to 0.02-0.05 s and the wall to 5.03 s (about 261
tok/s against 204-209), output identical. With no prefetch in the loop (`RV_NOPF`) the launch latency is 0.01 s but
the handoff takes the reads (1.1-1.45 s). The inferred mechanism (not traced in the kernel): releasing pages of
the cache memory that the GPU imports (`VK_EXT_external_memory_host`) makes the driver revalidate the import
before the next GPU job.

**Round 2 (the change).** Slots dropped from unused prefetches now keep their pages: `ec_acquire` and
`ec_prefetch` no longer call `release_slot_memory` after `drop_prefetched`. A per-slot `paged` flag marks slots
whose pages may be resident (set at load, cleared at release). `ec_set_slots` releases the evicted slots as
before and, when the size shrinks, every free slot still marked `paged`; an unchanged or larger size releases
nothing (the governor calls it every tick). Kept pages are not counted in `slots_used`. Tests: T13 and T14 now
assert with `mincore` that the resident count does not fall and that reuse adds at most one page per part;
new T16 checks that a shrink returns the kept pages and an unchanged size does not.
Output is byte for byte the same as S4 (stdout and `--dump-logits`, `long.ids` and `real8k.ids`, `--cache-mib 8192`
and `--mem-target-gib 16`).

Warm 1,314 tokens, `--cache-mib 8192`, `ENGINE_GPU_TIMING=1`, 3 runs alternated (`round-2/gt-summary.txt`):

| | base (3a97c81) | new |
|---|---|---|
| wall s | 5.95-5.98 | 4.71-5.04 |
| GPU idle between buffers s | 1.10-1.13 | 0.02-0.14 |
| handoffs s | 0.23-0.27 | 0.002-0.004 |
| tok/s | 219.6-221.0 | 260.6-278.8 |

`tools/bench.py prefill 4` medians (tok/s, new vs base): long warm fixed 262.7 vs 217.3; long cold fixed 233.6 vs 191.7;
real8k warm fixed 223.4 vs 205.2; real8k cold fixed 217.5 vs 199.9. Under `--mem-target-gib 16` (no prefetch, the
change cannot act except in `ec_set_slots`): long warm 166.8 vs 170.1, long cold 136.9 vs 136.3, real8k warm 174.3
vs 175.5, real8k cold 158.7 vs 166.5; ranges overlap in every case and the base itself ranges 152.8-179.0
(`ENGINE_GPU_TIMING` governor runs, 4 each: wall 8.02-8.23 s new, 7.17-8.60 s base). Peak RSS: 13.51 GiB both under
`--cache-mib 8192` (so the kept pages add nothing there beyond the 8 GiB cache); 13.89 vs 13.60 GiB under the governor
(ranges overlap). 8K generation: 16.45 vs 16.45 tok/s governor, 16.13 vs 16.13 fixed. Short prompts (32 and 200
tokens, no prefetch below 1024 tokens): within noise, including a 4-rep recheck of `long@200` cold. Distance
from 400 tok/s on the long warm prompt: about 137 tok/s (262.7 median; 276 at best).
Governor still shrinks (memhog 2.0 60 against real8k, one run per build): lowest cache 1.25 GiB both, shrinks 11
new and 19 base, engine and hog exit 0, no OOM in the kernel log. The engine's `VmRSS` stayed at its peak in both runs
(12.44 and 12.48 GiB), so the "1 GiB RSS fall" time could not be computed.

Kept: prefill is faster at `--cache-mib 8192`, no setting is slower beyond noise, generation and short prompts are
unchanged, `reference_gpu` passes, output is identical.

## Phase 10 Step 5: cooperative-matrix int8 kernel

Round 1 tried a first cooperative-matrix kernel and stopped (it was 0.55-0.98x of `mt.comp`). Round 2 tried a second,
stronger one, which passes Part 1 and is kept for Q8_0, IQ3_S and IQ4_XS. Q6_K stays on `mt.comp`. Evidence:
`docs/roadmap/phase10-evidence/S5/round-1/` (first trial, `trial/`) and `round-2/` (second trial, `trial/`, final run).

**Profile of the base** (S4b commit f068deb, long warm prompt, `--cache-mib 8192`, `-n 1 --warm-tokens 1314`; the profile
averages 3 decodes: the warm pass, the prompt and the one generated token; 3 runs agree within 0.5%;
`round-1/base-PROFILE-*.err`). Total 3271-3287 ms per decode (the profile adds a barrier per dispatch): `mt_*`
1453-1464 ms (44.4-44.5%: q8_0 664, iq3_s 494, iq4_xs 278, q6_k 18), gdn + conv 843-847, quant 352, mm_f32 191-194,
attention 187-189, mv 20. `ENGINE_GPU_TIMING` (`round-1/base-TIMING-*.err`): prompt 4.86-4.88 s (269.4-270.2 tok/s),
GPU busy 4.815-4.854 s, idle 0.019-0.044 s. So `mt_*` is about 44% of wall time.

**Device**: `VK_KHR_cooperative_matrix` rev 2, six shapes; the s8 x s8 + s32 -> s32 entry is M8 N16 K32, subgroup scope
(also u8; no mixed sign; two f16 and two bf16 shapes; `round-1/coopmat.txt`). It runs with `requiredSubgroupSize` 16
(the pipelines use the engine's existing subgroup-16 creation, so the Rule holds); glslang 15.2.0 in the container
compiles `GL_KHR_cooperative_matrix` and `spirv-val` passes.

**Where `mt.comp`'s time goes** (review measurements, q8_0 attn_qkv, n = 2048, `GPU_CHECK_TIME`, last of 6; reviewer's
`mtv.comp` variants, `S5/review/evidence/summary.txt`): full 18.9-19.2 ms; staging alone (compute loop removed) 9.8 /
10.3 (`q8_nocomp.err`, `q8_nocomp_r2.err`); compute with its barriers and no staging 13.6 / 13.1 (12.5 without the
output write; `q8_nostage*.err`). The two overlap by about 4 ms, so compute is the larger part. 16-byte weight loads cut
staging alone to 5.5 ms (`q8_nocomp_wraw.err`) but the full kernel only to 17.6 ms (`q8_wraw.err`).

**Round 1 trial** (`mx.v2/v3/v4.comp`, 128 threads, 64 x 64 tile): each 4096-MAC step stored its s32 tile to shared
memory (`coopMatStore`), then a subgroup barrier and a per-lane finish. It passed the check but was slower than
`mt.comp` at n = 2048 for every type (`round-1/trial/time-v2.err`, `time-v3.err`; v2 -> v3, a different subgroup layout,
helped: Q6_K output 33.5 -> 21.9 ms, Q6_K down layer 34 4.32 -> 3.05, IQ4_XS gate layer 39 2.21 -> 1.59, but did not
reach `mt.comp`; the shared-memory stride made no difference). At n = 512 its ratios to `mt.comp` were 0.33-0.84 (Q6_K
output 0.33, Q6_K down 0.35 and 0.34). The first-round figures that rested on the lost v1/e1/e2/mte2 sources are dropped.

**Round 2 trial** (`round-2/trial/`, sources `a1.comp` ... `a8.comp`; `mx2.comp` is the shared source and
each `<name>.comp` is that source with its defines prepended; each has `check-<name>.err` and `time-<name>.err`, whose
second line is the `coopmat ... on` line): 
- Epilogue: element-wise matrix operations in registers, no store of the s32 tile. For each cooperative step (8 rows x 16
  inputs x one 32-value sub-block) `C = A * B`, then `v = C * sc` (an int32 matrix of the same shape and use as C, loaded
  from shared memory with `coopMatLoad`, stride 0, column-major, so element [r][n] is the scale of weight row r; Q8_0
  skips it, its scale is 1), `acc += (wd * dx) * float(v)` where `wd` (stride 0, column-major) and `dx` (stride 0,
  row-major, element [r][n] = input n) are float matrices and `acc` is a float accumulator matrix. This keeps the
  extension's ordering freedom (the kernel never learns which (row, input) an element is) and the per-sub-block math.
  The accumulator is stored once at the end, through shared memory, since `out_idx` scatters the input rows. I chose it
  over "store several sub-blocks, one barrier" because it needs no shared round trip at all and it measured faster than
  round 1's store-and-finish (1.4-1.8x of `mt.comp`, against 0.55-0.98x).
- Threads: 256 (16 subgroups of 16), as `mt.comp`.
- Staging: Q8_0 weights with three 16-byte (`uvec4`) loads per 34-byte sub-block, aligned down to 16, bytes shifted in
  registers (no load past the row end: a sub-block always touches exactly 3 chunks and rows are multiples of 16 bytes);
  inputs as in `mt.comp` (16-byte loads); IQ3_S/IQ4_XS decode as `mt.comp`. Staging alone (matrix steps skipped, `a1n`):
  8.54 ms for q8_0 attn_qkv at n = 2048, against `mt.comp`'s 9.8-10.3 ms (`trial/time-a1n.err` against `time-base.err`:
  `mt.comp` 18.5 ms in that session).
- Shapes tried (BM x BN, subgroup tiles, KB; ratio to `mt.comp` at n = 2048 for q8_0 attn_qkv / q8_0 ssm_out / IQ3_S
  gate layer 0 / IQ4_XS gate layer 39 against `time-base.err`; the others are in the logs): a1 64 x 64, 2 x 1 tiles, KB 4:
  1.61 / 1.52 / 1.40 / 1.45; a2 KB 8: 1.06 / 0.95 / 1.03 / 1.06; a3 128 x 64, 2 x 2 tiles: 1.18 / 1.13 / 1.15 / 1.09;
  a4 64 x 128, 2 x 2 tiles: 1.31 / 1.30 / 1.30 / 1.21; a5 64 x 64 with 512 threads: 1.07 / 1.05 / 1.14 / 0.92; a6 KB 2:
  1.18 / 1.24 / 1.06 / 1.12; a7 32 x 64: 0.93 / 1.01 / 0.66 / 1.05; a8 64 x 64, 1 x 2 tiles: 1.54 / 1.43 / 1.44 / 1.34.
  The larger shapes and KB 8 lost (cause not investigated); a1 is kept. Times between runs
  vary by a few percent, so ratios are good to about 0.1.
- Q6_K (two products per sub-block, `hi = sum - lo`, in a1): 0.90 for the output matrix and 1.02 for the layer 34 expert down; not
  faster, so it is not in the engine kernel.

**Final kernel** (`src/shaders/mx.comp`, a1 without Q6_K; `gpu.c` selects it for non-F32 batches of `MT_MIN` rows or
more of Q8_0, IQ3_S, IQ4_XS, dense and expert tiles, same 64 x 64 tile as `mt.comp`, so `tile_rows`, `build_tiles` and
`batch_row_groups` did not change). Enabled when the device lists the extension, the feature and the s8 M8 N16 K32
subgroup-scope shape; `ENGINE_GPU_NO_COOPMAT=1` forces `mt.comp`; one stderr line `coopmat int8 8x16x32 on|off`.
Kernel timing, n = 2048 / 512 ms, `mt.comp` -> `mx.comp` (`trial/time-base.err`, `time-final.err`, `table-final.txt`):
q8_0 attn_qkv 18.53 -> 11.51 / 4.35 -> 2.93; ssm_out 8.90 -> 5.58; ffn_down_shexp 1.22 -> 0.87; attn_k 1.34 -> 0.91;
IQ3_S gate (layers 0, 34) 1.40 -> 0.98, 1.40 -> 0.97; IQ4_XS down (layer 0) 1.43 -> 0.93; IQ4_XS gate
(layer 39) 1.58 -> 1.13. Output of the check equals `mt.comp`'s to the printed digits (the float adds keep the same
order).

**Tests** (`round-2/ctest.log`, 14 of 14 pass, including `reference`, `reference_gpu`, `gpu_kernels` and the new
`gpu_kernels_mt`, which sets `ENGINE_GPU_NO_COOPMAT=1`; `gpu_kernels-on.err` starts with `coopmat ... on`,
`gpu_kernels_mt-off.err` with `off`). Fail-first (`failfirst-test_gpu.err`): with the integer scale removed from the
IQ types, 12 cases fail. `reference_gpu` with `MT_MIN` 2 in a scratch build (`reference_gpu_mtmin2.log`, exit 0): PASS,
the same numbers as S4's. Mutations (each rebuilt, `mut-<name>.err`/`.diff`): C1 s32 tile accumulated over two
sub-blocks before the scale: 20 `gpu_kernels` cases fail; C3 weight-row scale loaded as if per input: 20 fail; C4
barrier between staging and matrix loads removed: 20 fail; C5 last sub-block skipped: 20 fail; C6 members beyond a
partial tile's count written: 4 expert cases fail; C7 `ENGINE_GPU_NO_COOPMAT` ignored: `gpu_kernels_mt` still passes,
its log (`mut-C7-ctest.log`) says `on` against `off` above. C2 (Q6_K `hi` scaled by `s_lo`) does not exist: Q6_K is not
in the kernel. Greedy 32 tokens of the long prompt: byte-identical to the base (`greedy-*.out`).

**Speed** (`bench.py prefill 4`, `round-2/prefill4.out`, new / base medians in tok/s, ranges in the file): long warm
fixed 328.3 / 286.1 (best 343.3, not reproduced: see below); long warm governor 211.4 / 193.1; long cold fixed 223.2 / 200.0; long cold governor
155.6 / 154.3; real8k warm fixed 264.2 / 229.4 (best 274.9); real8k warm governor 203.0 / 185.5; real8k cold fixed
250.1 / 220.5; real8k cold governor 192.0 / 176.3. Nothing is slower. Per kernel in the long warm profile (new / base ms
per decode): q8_0 378-436 / 643-752, iq3_s 358-412 / 480-562, iq4_xs 220-249 / 270-315 (`round-2/*-PROFILE-*.err`).
`ENGINE_GPU_TIMING` long warm: 4.41-4.45 s on two of three runs (298 and 296 tok/s), 5.24 s on the third (GPU idle
0.7 s); base 4.89-5.23 s. 8K generation (`gen8k.out`): 13.16 / 13.25 governor and 13.21 / 13.11 fixed (new / base),
not slower. Short prompts (`short.out`, 4 reps): 32 tokens 0.45-0.51 s warm new against 0.41-0.48 s base, ranges
overlap (a 32-token batch does not use the kernel); 200 tokens faster (warm fixed 1.40 / 1.54 s). `MT_MIN`
(`mtmin/summary.txt`, 3 reps): at 32 tokens the tiled path with `mx.comp` is not faster than `mm.comp` (0.28-0.40 s
against 0.28 s), at 64 and 128 tokens `mx.comp` beats `mt.comp` (0.40 against 0.45 s; 0.65 against 0.73 s); kept 64.
The long warm 8192-fixed figure (328.3 / 286.1, +15%) did not reproduce. The reviewer's re-measurements with the same
command and base, alternated: 4 reps new 280.3 (209-332) / base 266.9 (263-278) (`S5/review-2/ev/prefill.out`,
`prefill-reps.txt`); 6 reps new 287.8 (243-321) / base 270.0 (251-284), new faster in 5 of 6 pairs
(`prefill-long6.out`, `prefill-long6-reps.txt`). So the gain on the long warm prompt is +5-7%, the median is about 110
tok/s short of 400 (not 72), and the faster direction holds. Real8k warm fixed reproduced (reviewer 261.6 / 233.7, mine
264.2 / 229.4, best 274.9), 136-138 tok/s short of 400.

Not tested: the `mx.comp` row guards (`gr < n_rows` on weight loads, `row < n_rows` on output), the tail step when
`n_in / 32` is not a multiple of `KB`, and the Q8_0 16-byte staging's assumption that `row_bytes` is a multiple of 16
(`n_in` a multiple of 256). No test has an `mx` matrix that violates them, because every Q8_0, IQ3_S and IQ4_XS tensor of
this model meets all three (reviewer's scan and surviving mutations T4-T6: `S5/review-2/ev/mutations-a.txt`).

Remaining, for the planner: the staging is still about 8.5 of the kernel's 11.5 ms (q8_0 attn_qkv), and the matrix
steps with the scale epilogue the rest; an `mt.comp` with 16-byte weight loads was not measured here (the reviewer's
variant: 17.6 ms against 18.9). Gains on `mt.comp` itself belong to the pending S4c step.

## Phase 10 Step 6a: DeltaNet kernel for batches (`gdn2.comp`)

Evidence: `docs/roadmap/phase10-evidence/S6a/round-1/`. Base: worktree `build/base-s6a-src` at 38d2e9a. AC connected for every run.

**Problem.** After S5 the gdn class was 29% of the warm 1,314-token prompt (1,300-1,312 ms over 30 layers, about 33 us a token). `gdn.comp` keeps one column of 16 state rows per thread, so each token needs two reductions of 16 values across the 128 threads, each with shared memory and 3 barriers.

**Design.** `src/shaders/gdn2.comp`: one subgroup of 16 owns `RPS` whole state rows; thread `l` holds columns `l`, `l+16`, ... (8 per row). A dot product is a sum in the thread plus one `subgroupAdd`, so there is no shared memory and no barrier. A group has `SGS` subgroups; group x is the head, group y a block of `SGS * RPS` rows. The pipeline requires subgroup size 16 (`P_GDN2`, like the matrix kernels). Per row and token the math is the same, in the same order: `row *= exp_acc(gamma)`; `delta = (v_j - dot(row, k)) * beta`; `row = fma(k, delta, row)`; `out = dot(row, q) * scale`. Only the order of the float sum inside each dot product changed. `gdn.comp` is kept for batches under `GDN2_MIN` = 4 tokens, so single-token decode runs the same kernel as before.

**Test.** `gpu_check_kernels` now has a gdn case (`check_gdn` in `src/gpu.c`): the model's 32 heads and 16 groups, S = 128, unit q and k per group, random v, gamma <= 0, beta in [0, 1), random initial state, n = 1, 13, 97 and 512 (and 2, 4, 8, 2048 with `GPU_CHECK_TIME=1`). It compares every output and the final state with a plain-float copy of `gdn_task`'s math, at 1e-5 relative to the largest value, for both kernels. Fail-first: with `gdn.comp` modified to decay after the update, the old kernel fails all 8 comparisons (`failfirst-G1-oldkernel.log`, 8e-2 to 2.2e-1); unmodified it passes at 4e-7 to 6e-7 (`test-oldkernel-sanity.log`). The new kernel passes at 4e-7 to 6e-7 (`timing-final.log`).

**Variants** (`GPU_CHECK_TIME=1`, us a token, last of 6 submissions, `variants/*.log`; the old kernel measured 33-35 us at both sizes in these runs):

| RPS x SGS | rows/group | n = 512 | n = 2048 |
|---|---|---|---|
| 1 x 8 | 8 | 20.2 | 27.2 |
| 1 x 4 | 4 | 20.7 | 30.7 |
| 2 x 8 | 16 | 12.0 | 14.9 |
| 2 x 4 | 8 | 10.1 | 15.7 |
| 2 x 2 | 4 | 10.0 | 17.1 |
| 2 x 1 | 2 | 11.4 | 16.7 |
| 4 x 8 | 32 | 11.2 | 15.5 |
| 4 x 4 | 16 | 13.8 | 16.2 |
| 4 x 2 | 8 | 11.7 | 15.6 |
| 8 x 8 | 64 | 11.4 | 11.5 |
| **8 x 4** | **32** | **11.7** | **11.3** |
| 8 x 2 | 16 | 12.2 | 11.3 |
| 8 x 1 | 8 | 11.8 | 11.4 |
| 16 x 2, 16 x 1 | | 39-40 | 37-38 |

Registers: 16 rows a subgroup (128 state floats a thread) spills. Loading the next token's q and k one step ahead was slower (8 x 4: 16.3 / 14.2; `variants/pf-*.log`) and was dropped. Chosen: RPS 8, SGS 4. Note: the first variant runs (RPS 1, 4, 8 in the first session) were invalid; `gdn2.spv` was not in CMake's configure-time glob, so the engine kept embedding the first build. After `cmake -S . -B build` every variant above was embedded and passed.

**Small batches** (`timing-final.log`, us a layer, old / new): n = 1 34.9 / 88.6; 2 68.7 / 85.6; 4 119.5 / 103.1; 8 239.5 / 147.1; 13 379 / 195; 97 3,193 / 1,282; 512 26,992 / 6,479; 2048 117,286 / 23,308. The new kernel loses at n = 1 and 2 (too few rows in flight), wins from 4, hence `GDN2_MIN` = 4. (The old kernel timed 33 us a token in the engine and 35-57 in `test_gpu`; the check's clock is not stable.)

**Mutations** (on `gdn2.comp`, each rebuilt, `test_gpu` run, `.spv` restored and sha256 compared, `mutation-G*.diff/.log`): G1 decay after the update: 8 of 8 comparisons FAIL; G2 one column missing in one row's first dot: 8 of 8 FAIL; G3 state not written back: outputs ok, final state FAIL at all n; G4 q and k of head `h` instead of `h % G`: 8 of 8 FAIL; G5 tokens 1 and 2 swapped: n = 1 ok, n = 13, 97, 512 outputs FAIL (state also at 13). Final `gdn2.spv` sha256 54ed153a... restored each time.

**Checks on the final code.** `src/shaders/build.sh` (30 .spv; only `gdn2.spv` is new, the others have the same sha256); `ctest`: 14 of 14 pass, including `gpu_kernels`, `gpu_kernels_mt`, `reference`, `reference_gpu` (`ctest-final.log`).

**Greedy 32 tokens, long prompt.** Not identical to the base (`greedy-*.out`): the first 26 generated tokens match, then the 27th differs ("a high-performance library" against "a software library"); at the step before it (the 26th token's logits) the base's top-2 logit gap is 0.31 and the new kernel's argmax already differs (`logits-compare.txt`). The prompt's last-token logits: new GPU against CPU max |diff| 0.76, mean 0.107; base GPU against CPU 0.71 and 0.096 (`logits-row0-vs-cpu.txt`), so the new kernel sits at the base's noise level. This is the summation order of the two dot products, which the brief allows; `reference_gpu` decides and passes.

**gdn time, warm 1,314 tokens** (`ENGINE_GPU_PROFILE`, 3 runs alternated, per prompt pass, `profile-timing-summary.txt`): base 1,300 / 1,304 / 1,312 ms; new (`gdn2` plus the 2 single-token decodes' `gdn`) 406 / 409 / 413 ms. `ENGINE_GPU_TIMING` prompt wall (3 runs): new 3.447 / 3.452 / 3.446 s (GPU busy 3.405-3.432 s), 381 tok/s; base 4.438 / 5.092 (GPU idle 0.7 s) / 4.412 s (busy 4.34-4.38 s), 296-298 tok/s.

**Speed** (`bench.py prefill 4`, `bench-prefill.out`, median new / base tok/s): long warm fixed 365.1 / 299.0 (new range 337.8-378.2); long warm governor 253.2 / 220.0; long cold fixed 343.9 / 275.3; long cold governor 177.9 / 157.5; real8k warm fixed 296.6 / 245.8; real8k warm governor 250.3 / 211.4; real8k cold fixed 291.8 / 242.5; real8k cold governor 222.6 / 191.9. Nothing is slower. **Best prefill: long warm 365 tok/s in the matrix (381 in the three timing runs), 35 tok/s (19) below 400; real8k warm 297 tok/s, 103 below 400.**

**Generation** (`gen.py`, 4 reps alternated, governor 16, new / base tok/s, `gen.out`): 8K 16.22 / 16.32; 32K 14.46 / 14.46; 131K 9.70 / 9.77. Equal within the ranges (single-token decode runs `gdn.comp`, unchanged). **Short prompts** (`short.out`, 4 reps, prompt seconds, new / base): code 32 tokens cold fixed 1.31 / 1.30, warm fixed 0.46 / 0.47; long@200 cold fixed 2.21 / 2.29, warm fixed 1.10 / 1.23. Not slower.

**What is left.** gdn is now about 410 ms of the 3.4 s prompt (12%); at 11 us a token the layer is bound by the serial chain per token (two subgroup reductions, loads), not by memory. A chunked delta rule would change the math order beyond the dot products and was not tried. 400 tok/s needs about 3.3 s for 1,314 tokens; the prompt is at 3.45 s.

## Phase 10 SY1: SYCL trial

Question: would a SYCL backend beat the Vulkan one on this iGPU? Standalone trials only; no engine file changed. Code in
`tools/sycl/` (README there), raw logs in `docs/roadmap/phase10-evidence/SY1/round-1/`.

**What was run.** Image `docker.io/intel/oneapi-basekit:latest`, digest `sha256:79a5e333ff6f773793d124b78047001c51cbcd53035e5100313abf2f771af95a`,
13.2 GB (`image.txt`, `pull.log`); rootless podman, `--device /dev/dri --group-add keep-groups`, no `--privileged`, repository mounted at
its own path. The GPU is visible without host changes: `sycl-ls` lists `[level_zero:gpu] Intel(R) Arc(TM) Graphics 20.4.4 [1.14.37020+3]`
(also OpenCL GPU) (`sycl-ls.txt`). Compiler `icpx` Intel oneAPI DPC++/C++ 2025.3.3 (2025.3.3.20260319). The Level Zero stack is the
container's own: `libze-intel-gpu1` 26.05.37020.3, loader `libze1` 1.27.0, IGC 2.28.4 (`l0-packages.txt`); only the kernel driver is the
host's. Vulkan numbers use the host Mesa driver (`Intel(R) Graphics (LNL)`). `joint_matrix` int8 combination reported: s8 x s8 -> s32,
M up to 8, N 16, K 32 (also u8/s8 mixes, and fp16/bf16 shapes; `bench-1.out`), the same 8x16x32 as Vulkan's. Subgroup sizes 16, 32; kernels
use 16. Every timing: median of 5 runs after 3 warm-ups, SYCL event profiling / Vulkan timestamp queries, except the oneDNN back-to-back figures (host wall clock over 20 calls, 3 repeats).

**Raw table** (sizes M = N = K; TOPS = 2MNK / time). Round 2 re-ran the GEMMs three times, alternated across backends
(`SY1/round-2/`: `tools/sycl/gemm_rounds.sh`, `rounds.log`, `jm-*-r*.out`, `vk-*-r*.out`, `dnnl-*-r*.out`, each run with its conditions line).
Each cell is the range over the three rounds of that round's median of 5 timed runs after 3 warm-ups; the configuration that was best
in each round is named. SYCL and Vulkan ran three tile configurations each (4x2 group 2x4, 2x4 group 4x2, 2x2 group 4x4). The round-1 best was 4x2 group 2x4 for both;
the round-1 runner-up was 2x4 group 4x2 for SYCL at 2048 and for Vulkan at both sizes, and 2x2 group 4x4 for SYCL at 4096
(`round-1/bench-1.out`, `vk-gemm-*.out`); all three configurations were run at both sizes. Every `joint_matrix` and Vulkan result passed the host check (sampled rows); each configuration's
correctness was also checked in round 1.

| | 4096^3 | 2048^3 |
|---|---|---|
| SYCL `joint_matrix` int8 GEMM (global loads, B in packed layout) | 20.02-20.31 TOPS; best in all 3 rounds: tile 4x2 group 2x4 (2x4 group 4x2: 19.73-20.11) | 15.67-23.70 TOPS; best: tile 2x4 group 4x2 (23.70), 4x2 group 2x4 (15.67), 2x4 group 4x2 (19.71) in rounds 1-3 |
| oneDNN 3.9 int8 matmul (`jit:gemm:any`), event median of 5 single calls | 41.5-50.1 TOPS (2.74-3.31 ms) | 21.1-27.8 TOPS (0.62-0.81 ms) |
| oneDNN, 20 calls back to back, wall per call (3 repeats per round) | 45.8-47.1 TOPS (2.92-3.00 ms) | 22.9-34.4 TOPS (0.50-0.75 ms; all but one repeat 29.4-34.4) |
| Vulkan cooperative matrix int8 GEMM (global loads, B column-major) | 8.76-8.81 TOPS; best in all 3 rounds: tile 4x2 group 2x4 | 8.32-10.37 TOPS; best in all 3 rounds: tile 4x2 group 2x4 (the second reviewer's rerun gave 6.51, `review-2/vk-2048.out`) |

Round 1 (single session, best of 10 configurations; `SY1/round-1/bench-1.out`, `dnnl-*.out`, `vk-gemm-*.out`) gave SYCL 18.99 / 30.55, oneDNN event
48.58 / 16.97 and Vulkan 8.72 / 10.99 TOPS at 4096 / 2048. The reviewer's reruns (`SY1/review/logs`) gave SYCL 20.2-20.3 / 30.7-34.1, oneDNN
48.6-50 at 4096, Vulkan 8.77-8.89 / 7.3-10.8. The SYCL 2048 figure therefore varies from 15.7 to 34.1 TOPS across sessions and rounds
(runs are 0.5-1 ms), and one SYCL configuration (tile 2x4 group 4x2, 4096) took 16.23 ms in round 1 and 6.83 ms in the review, so rankings
between SYCL configurations at 2048 are not stable. Most other configurations are far below the best (SYCL tile 4x4 1.2-1.4 TOPS; Vulkan 2.4-6.2 at 4096 and 3.1-7.0 at 2048, `round-1/vk-gemm-*.out`, `round-2/vk-*-r*.out`). A first Vulkan version (B row-major, host-visible memory) was replaced by the device-local, column-major-B one used here; its
measurements were not logged and are not reported.

**oneDNN, event time against back to back.** At 4096^3 the two timings are close but not equal and differ in both directions: round 2 gave
event medians of 2.74-3.31 ms against back-to-back wall times of 2.92-3.00 ms (`round-2/dnnl-4096-r*.out`; in round 3 the event is 11% slower
than the back-to-back, in round 1 faster), and the second reviewer's rerun gave an event median of 2.85 ms (48.2 TOPS) against back-to-back
3.29-3.33 ms (41.3-41.7 TOPS), 15% apart (`SY1/review-2/dnnl-4096.out`). So they differ by up to 11-15% either way, and the back-to-back
figure depends on the session. At 2048^3 the single-call event median (0.62-0.81 ms in round 2, 1.23 ms in the second reviewer's rerun
(`review-2/dnnl-2048.out`), about 1.0 ms in round 1, hence 16.97 TOPS there) is higher than the back-to-back wall time per call (0.50-0.75 ms
in round 2, 8 of 9 repeats 0.50-0.58 ms; 0.52 ms in the rerun after one 0.79 ms repeat). The likely cause, not measured here, is that each timed
run is one primitive that is submitted and waited for, so the GPU idles between calls and the call is short; an event covers GPU execution
only, and whether the primitive runs more than one kernel per execute was not checked (no `ONEDNN_VERBOSE` or Level Zero trace). The
back-to-back figure is the primitive's rate when calls follow each other. The practical int8 peak measured on this GPU is oneDNN at
4096^3: 41.3-50.1 TOPS (event 41.5-50.1 and back-to-back 45.8-47.1 in round 2; event 48.2 and back-to-back 41.3-41.7 in the rerun; 48.6-50 in
the first review).

Memory (`bench-1.out`, 1 GiB buffer, results checked against the host): read-sum 99.3 GB/s (10.82 ms); copy kernel 98.4 GB/s read plus
write, i.e. 49.2 GB/s of data copied (21.83 ms); `q.memcpy` device to device 101.0 GB/s read plus write (21.26 ms).

**Q8_0 kernel** (`tools/sycl/q8.cpp`, SYCL; `mx.comp` through `build/test_gpu`, last of 6 submissions): blk.0.attn_qkv.weight, Q8_0,
2048 x 8192 (8192 rows of 64 blocks of 34 bytes, file offset 977442592, read from the model; sha256 of the copied bytes in
`qkv-sha256.txt`), random int8 inputs with one float scale per 32 values (seed 20261111; saved to `build/sycl/q8_x_n*.bin`). The SYCL
kernel is a port of `mx.comp`'s scheme: 64 x 64 tile, 16 subgroups of 16, each 2 x 1 tiles of 8x16, 4 sub-blocks per stage staged in
shared local memory (weights by three aligned 16-byte loads and byte shifts per 34-byte block, inputs into the packed B layout), one
`joint_matrix_mad` per sub-block, then `(wd * dx) * float(int32)` added to a float accumulator per sub-block, in that order (no sum of
int32 tiles across sub-blocks). Not tuned beyond that: one shape, no profiling. Three alternating rounds (`compare.log`):

| n | `mx.comp` ms (3 rounds) | SYCL ms (3 rounds) | median ratio SYCL / `mx.comp` | `mx.comp` TOPS | SYCL TOPS |
|---|---|---|---|---|---|
| 512 | 3.059, 3.029, 2.986 | 7.125, 7.132, 7.198 | 2.35 (slower) | 5.67 | 2.41 |
| 2048 | 12.325, 12.948, 12.300 | 27.754, 27.898, 27.346 | 2.25 (slower) | 5.57 | 2.47 |

Accuracy (`sycl-q8-n*-r*.out`): against a float host computation of the same math (sub-blocks in order, every one of the 8192 rows, 32
inputs spread across n; 262,144 outputs), max absolute error 3.8e-6 (n = 512) and 2.9e-6 (n = 2048), which is 1.6e-7 and 1.4e-7 of the
largest output (the engine's `test_gpu` metric; its tolerance is 1e-5); max error divided by the sum of the absolute terms 1.7e-7 and
1.9e-7. PASS in all six runs. `mx.comp` in the same sessions: 3.2e-7 and 2.7e-7 of the largest value (`vk-r*.err`). The `mx.comp` time is what `test_gpu` prints with `GPU_CHECK_TIME=1`
(`src/gpu.c:1150-1166`): one command buffer holding one input quantization, then `25600 / n` repeats of the kernel (50 at n = 512, 12 at
n = 2048) with a barrier after each, and a copy to the host; it is submitted 6 times and the wall time of the last submission is divided by
the repeats, so it includes one input quantization and the copy, spread over the repeats. The SYCL time is the median of 5 single-dispatch
event times with the inputs already quantized. The reviewer's back-to-back SYCL check (`SY1/review/logs/q8-wall-*.out`: 7.02-7.11 ms at
n = 512, 28.06-28.74 ms at n = 2048, 20 calls per wall measurement) matches the event medians, so the 2.25-2.35x ratio stands. In this session `mx.comp` ran at 3.0 / 12.3 ms against 2.93 / 11.51 in the Step 5 record above.

**Conditions** (program output lines `[load ... pkg_temp_C ...]` in each log): AC power throughout (`ADP1/online` 1; `BAT0/status` Charging or
"Not charging", never Discharging; `round-1/power.txt`, `round-2/power.txt`, `round-2/rounds.log`). Q8_0 runs (round 1, `compare.log`): load
average 1.7-2.7 from non-engine host processes, package temperature 62-72 C before the timings, up to 81 C at one round start. Round-2 GEMM
runs: load average 2.34-2.86 (round starts and per-run lines); per-configuration lines, SYCL `jm-*` package temperature 65-78 C, Vulkan `vk-*` 60-72 C, oneDNN `dnnl-*` conditions lines per repeat; the exact values are in the logs. Nothing else of the engine ran at the same time.
One machine, one day.

**What the numbers say.**
- For this kernel the SYCL port is 2.25-2.35x slower than `mx.comp` (n = 512 and 2048), with the same numerical result. IGC reports
  `.spill size 4416` for the port in 128-GRF mode (`SY1/review/logs/igc-summary.txt`), which explains the gap. SYCL tile 4x4 GEMMs
  compile to a non-unrolled loop with one `dpas` (hence 1.2-1.4 TOPS).
- `mx.comp` on attn_qkv runs at 5.6-5.7 TOPS (review rerun: 3.18 ms at n = 512, 12.74 ms at n = 2048), about 11-12% of oneDNN's 48.6-50 TOPS
  at 4096^3.
- Mesa 26.2.6 emits DPAS for `VK_KHR_cooperative_matrix` (128 GRF, no spills; 8 `dpas.8x8` per K step in the plain GEMM,
  `SY1/review/logs/vk-asm-native.txt`) but lowers `coopMatLoad` from global memory to per-lane 4-byte loads (32 `load.ugm.d32` plus about
  170 address and ALU instructions per K step), where IGC uses 2D block loads (`load_block2d`, 6 per K step for tile 4x2,
  `igc-summary.txt`). That matches the plain GEMM being 2.2-3x faster in SYCL at the same design (SYCL 20 against Vulkan 8.8 at 4096).
- `mx.comp`'s Q8_0 loop body is 1488 instructions for 8 DPAS, about 186 per DPAS: 291 predicated, 286 compares (bounds checks and decode
  selects), 91 sends, 114 mul and 64 mad for the per-32-value scale step; each subgroup holds 2 x 1 accumulator tiles
  (`SY1/review/logs/mx-q8-loop.txt`).
- Per the review, most of the gap to peak is kernel design (instructions per DPAS, small register tile, per-sub-block scale step), with
  Mesa's load lowering secondary; the two were not split exactly (no `mx.comp` variants were built).
- Headroom: `mx.comp` 5.6-5.7 TOPS against 8.3-10.4 for the plain Vulkan loop, 15.7-23.7 (2048) and 20 (4096) for the plain SYCL loop
  and 41.5-50.1 for oneDNN at 4096. This trial does not show how much of the SYCL raw rate survives a Q8_0 kernel with staging and
  per-sub-block scaling (this port kept 2.5 of 15.7-23.7 TOPS at 2048, and spills).
- Memory: a 1 GiB read streams at about 99 GB/s, a copy at about 98 GB/s read plus write. `mx.comp` on n = 512 reads 17.8 MB of weights
  in 3.0 ms (5.9 GB/s), so it is not memory-bound at these sizes.
- No recommendation here; the lead and the user decide.

Not run: SYCL versions of the other kernels (IQ3_S, IQ4_XS, `mm`, DeltaNet); a profiler (timeline) run of the SYCL Q8_0 kernel (the compiler figures above are from the reviewer's IGC and Mesa output); AOT compilation for the
device (JIT only); an end-to-end token path.

## SYCL Y0: shared memory

Probe `tools/sycl/y0probe.cpp` (built and run in `docker.io/intel/oneapi-basekit:latest` with `tools/sycl/build.sh` and `run.sh`; on AC power; logs in `docs/roadmap/sycl-evidence/Y0/round-1/probe-*.log`). Part 1 only; no engine file changed. Stop rule fired (two ways).

- **Commit at allocation.** `sycl::malloc_host(14 GiB)` took 2.4 s and dropped MemAvailable from 21.7 GiB to 7.7 GiB at once. The mapping is a shared mapping of `/dev/dri/renderD128` (an xe GEM object, VmFlags `io pf`, so VM_IO/VM_PFNMAP): the driver allocates the pages at allocation, outside RSS, mlock and the LRU (Rss, Locked and Anonymous are 0 in smaps; `docs/roadmap/sycl-evidence/Y0/review/rprobe-alloc.log`). The process VmRSS did not change (275.6 MiB before, `probe-alloc.log`; 243 MiB after) and VmLck stayed 0. Touching 1 GiB changed nothing. Freeing returned all of it.
- **Chunks do not help.** 224 x 64 MiB `malloc_host` chunks (14 GiB): same, MemAvailable 22.5 to 8.1 GiB. Both schemes commit everything.
- **Release does not work for `malloc_host`.** `munlock` returned 0, but `madvise(MADV_DONTNEED)` on a 4 MiB slot returned -1 `EINVAL`; MemAvailable did not rise (8292 to 8293 MiB) and the data stayed. The reviewer's probe (`docs/roadmap/sycl-evidence/Y0/review/rprobe.cpp`, `rprobe-all.log`) tried every method on a 512 MiB range of a 2 GiB allocation: MADV_DONTNEED with and without munlock, MADV_FREE and MADV_PAGEOUT: EINVAL; MADV_REMOVE: ENODEV; punch-hole through `/proc/self/map_files`: EPERM; partial `munmap`: rc 0, nothing returned. Kernels were correct after each. Freeing some chunks does not help either: of 32 x 64 MiB filled chunks, `sycl::free` of 8 (512 MiB) left MemAvailable at 21218.3 MiB, unchanged after `q.wait()` and 3 s (`rprobe-chunkfree-wait.log`), and re-allocating 8 chunks cost nothing (the USM pool kept them). The three pool switches (UR_L0_DISABLE_USM_ALLOCATOR=1, UR_L0_USM_ALLOCATOR=0, SYCL_PI_LEVEL_ZERO_DISABLE_USM_ALLOCATOR=1) changed nothing (`rprobe-chunkfree-nopool.log`). Memory came back only when every chunk was freed (about 1.5 of 2 GiB at once).
- `madvise(MADV_HUGEPAGE)` and `mlock2(MLOCK_ONFAULT)` return 0 on it, but VmLck stays 0 (no effect on RSS accounting).
- **O_DIRECT `pread`** (2 MiB spans, 256 MiB, tensor area of the model): works into `malloc_host` and into mmap memory, contents equal, buffered spot check 0 mismatches. 0.9 / 5.7 / 7.9 GB/s (malloc_host, reps 0-2) against 5.4 / 2.3 / 2.4 (mmap-anon): the page-cache-cold, first-touch cost dominates; page-fault cost is lower on `malloc_host` (already committed). Misaligned destination and misaligned file offset (+1, +512) also succeeded on this filesystem (a test of the misaligned error cannot rely on EINVAL here).
- **Kernel access.** A SYCL kernel read CPU-written data (0 of 64 sums differ) and the CPU read kernel-written data (0 mismatches), on `malloc_host` memory. After the failed release, kernels read and wrote the range correctly, no device lost. Kernel time 0.111 s before, 0.114 / 0.139 s after, 0.142 / 0.115 / 0.116 s over three release+refill cycles: no stall seen, but no memory was actually returned, so this does not test S4b's case.
- **CPU speed.** AVX2 read-sum over 1 GiB: `malloc_host` 30.8-31.6 GB/s, mmap 32.0-32.6 GB/s (about 3% lower, five reps). The memcpy figures in `probe-cpu.log` are invalid (the compiler removed the copy); ignore them. The engine's `quant_dot_*` kernels were not run on it.

Consequence for the user (round 1): with `sycl::malloc_host`, `--mem-target-gib` cannot shrink the expert cache by slots or by freeing some chunks; memory is returned only when the whole set is freed, and a 14 GiB region costs 14 GiB at start. Round 2 below found other schemes that do return memory.


### Round 2: probes of other memory schemes

Probe `tools/sycl/y0r2.cpp` (built with `tools/sycl/build.sh ... -march=native -lze_loader`; run with `tools/sycl/run.sh`, and `run_udmabuf.sh` for udmabuf; AC power; logs in `docs/roadmap/sycl-evidence/Y0/round-2/`). Level Zero headers `/usr/include/level_zero/ze_api.h` and `libze_loader.so.1.27.0` in the container (`l0-paths.log`). "Returns memory" = MemAvailable rises by at least 400 MiB after freeing 8 of 32 x 64 MiB filled chunks. MemAvailable also moves by a few hundred MiB for unrelated reasons; the `device` run started from a different baseline (10.7 GiB) and its figures are the least reliable.

| Scheme | 14 GiB commits at allocation | free 8 of 32 returns (MiB) | kernel access | CPU read (1 GiB AVX2, 5 reps) |
|---|---|---|---|---|
| `sycl::malloc_shared` | yes (-14.4 GiB; 224 x 64 MiB also) | yes: 520 right away, 460 after 3 s | 0 mismatches both ways | 31.4-32.4 GB/s vs mmap 33.1-33.8 (about 4% lower) |
| `sycl::malloc_device` | yes (-14.4 GiB) | 0.5 right away, 1054 after 3 s (unreliable baseline) | kernel write, memcpy back: 0 mismatches; not CPU-accessible | skipped |
| `zeMemAllocShared` (SYCL native context) | yes (-14 GiB) | yes: 513 right away, 489 after 3 s | 0 mismatches both ways | 31.8-32.5 GB/s (same as `malloc_shared`) |
| `zeMemAllocHost` (SYCL context) | yes (-9.8 GiB; that run started from a low 14.0 GiB baseline, `round-2/commit-l0host.log`) | no: 0 right away, -19 MiB after 3 s | 0 mismatches both ways | 31.6-32.1 GB/s |
| `zeMemAllocHost` (plain `zeContextCreate`) | not measured | no: 0 right away, -253 MiB after 3 s | 0 mismatches both ways | not measured |
| `zeMemAllocHost` import of engine mmap memory (`ZE_extension_external_memmap_sysmem`) | no for the mmap; the import commits (faults) the imported pages | **not proven.** Round 2 measured the rise before any kernel ran (417 / 505 / 517 MiB); the reviewer's cycle probe (`docs/roadmap/sycl-evidence/Y0/review-2/rv.cpp`, `rv-cycles*.log`) shows the next kernel re-faults the released pages (cycle 0: all 512 MiB; cycle 1: 256; cycle 2: 128; rise after kernels -251 to 190 MiB). Blocking free (`zeMemFreeExt`) behaves the same | 0 mismatches both ways | same memory as the engine's own mmap (returned pointer equals the input) |
| same, `zeMemAllocDevice` | import copies to device memory (-14.2 GiB for 14 GiB) | n/a | kernel sees different data: 32 of 32 mismatches | unusable |
| udmabuf dma-buf imported with `ze_external_memory_import_fd_t` | no (memfd pages on touch; import added 2 GiB for 32 x 64 MiB, i.e. pinned at import) | yes only after `zeMemFree` + close of the dma-buf + `fallocate(PUNCH_HOLE)`: 509 MiB | 0 mismatches both ways | not measured |

- **`malloc_shared` and `zeMemAllocShared` returned memory per chunk in round 2** (520 and 513 MiB right away; measured before a kernel ran, see round 3 below for the kernel-first repeat, which holds: 494-527 MiB). Unlike `malloc_host`. A 14 GiB single allocation still commits 14 GiB at once, so a cache built from lazily allocated chunks would grow and shrink with use. `madvise` on a malloc_shared range still fails (DONTNEED, FREE, PAGEOUT EINVAL, REMOVE ENODEV, MemAvailable +0.0, `madv-shared.log`).
- **L0 directly:** SYCL kernels on `zeMemAllocHost`/`zeMemAllocShared` memory from the SYCL native context work (0 mismatches); `zeMemAllocHost` does not release per chunk with either the SYCL context or a plain `zeContextCreate` context, so the failure is in the driver, not in SYCL's pool.
- **Import of memory the engine owns.** `zeDeviceGetExternalMemoryProperties`: import and export types 0x2 = dma-buf only (no opaque fd). The driver has 59 extensions (`extprops.log`), including `ZE_extension_external_memmap_sysmem` (documented in the container's `ze_api.h:11221`; the host's driver 26.35 also reports it, `docs/roadmap/sycl-evidence/Y0/review-2/host-ext.log`) and `ZEX_mem_ipc_handles`; `zexDriverImportExternalPointer`, `zexDriverReleaseImportedPointer` and `zexDriverGetHostPointerBaseAddress` resolve. `zexDriverImportExternalPointer` on a 256 MiB mlocked mmap region returns 0, `q.memcpy` from it is fast (31.8 GB/s), but a kernel on the pointer fails with `UR_RESULT_ERROR_DEVICE_LOST` (`ptrimport.log`). **`ze_external_memmap_sysmem_ext_desc_t` chained into `zeMemAllocHost` works for a one-time import** (`memmap-host.log`, reviewer's `rv-odirect-*.log`): the engine's own mmap (anonymous, MAP_NORESERVE, MADV_HUGEPAGE, mlock2 ONFAULT) is imported in 64 MiB chunks, the returned pointer equals the mmap address, kernel and CPU access both ways have 0 mismatches, O_DIRECT reads into it work in both orders (read then import, import then read; 0 of 768 spans differ, no speed penalty against pre-faulted mmap: 1.6-2.3 against 1.7-2.2 GB/s). Importing the whole untouched 14 GiB commits the pages: MemAvailable changed by -7.5 to -13.6 GiB over six runs (RSS up to 14.3 GiB); importing one untouched 64 MiB chunk cost 64 MiB. `madvise(DONTNEED)` on an imported chunk returned EINVAL because the range was still mlocked (VM_LOCKED); the test did not show pinning. **Release and re-import is not working in this driver:** (1) the memory returned by `zeMemFree` + `munlock` + `MADV_DONTNEED` is re-faulted by the next kernel (finding above); (2) repeated release/re-import of the same region crashes: SIGSEGV in `libze_intel_gpu.so.1` called from `setArgValueOnZeKernel` (`libur_adapter_level_zero_v2`) on the first kernel after the 6th re-import, in 4 of 4 six-cycle runs, with and without blocking free (`docs/roadmap/sycl-evidence/Y0/review-2/rv-cycles*.log` exit 139, backtrace `rv-cycles-gdb.log`; container driver 1.14.37020, compiler 2025.3; the cause (import count, same-address re-import, deferred frees) was not isolated, and a 3-cycle `zeMemFree`-only run also exits 139 at process exit). Not tested on the host's 26.35 driver. So the import is usable once, for memory that is never released (weights), and not as a releasable cache.
- **udmabuf** (`/dev/udmabuf` is root:kvm with an ACL for the user; opening it read-write from Python and from the container with `--device /dev/udmabuf` worked, `run_udmabuf.sh`). A 2 GiB `UDMABUF_CREATE` fails with EINVAL (size limit); 64 MiB buffers work, and `zeMemAllocDevice` with the dma-buf fd imports (rc 0). CPU writes through the memfd mapping and the kernel reads them (0 mismatches), and the reverse (0 mismatches). A punch-hole of 512 MiB while imported returns rc 0 but frees nothing (+12.8 MiB), and kernels then read the old data (8 of 32 slots mismatch the CPU, which sees zeros). Only after `zeMemFree` and closing the dma-buf does the punch return memory (509 MiB), and re-created slots work (0 mismatches). It needs a module-limited per-slot dma-buf and the host device node; the memmap import above needs neither.
- **S4b check** (kernel over the live part, 3 reps before; release 8 of 32 chunks; 4 kernels after; refill and re-import; 3 reps), steady-state times of about 0.026 s (32 chunks) and 0.020 s (24 chunks):
  - memmap host import: the stall follows every release, not once: first kernel after each release 0.034-0.071 s against 0.022-0.025 s steady over six cycles (`docs/roadmap/sycl-evidence/Y0/review-2/rv-cycles*.log`), and also after `zeMemFree` alone without `munlock`/`MADV_DONTNEED` (0.040 / 0.032 / 0.043 s); a control with the same pointer set and no release shows none (`rv-ctrl.log` 0.023-0.024 s). It is tied to freeing imports (driver revalidation), not to the page release. The round-2 probe's single release gave 0.114 / 0.090 / 0.087 s.
  - `malloc_shared`: 0.0208 s first kernel after releasing 8 (no stall) in round 2; round 3, which runs a kernel first and repeats over 20 cycles, does show a first-kernel stall (below). `zeMemAllocShared`: 0.0197 s, then 0.0188-0.0190 s; after refill 0.0262-0.0313 s.
- **Probe 5 (whole-cache reallocation timing)** not run: schemes that return memory exist.

Not tested: file-backed or hugetlb memory through the memmap import, and whether the host Level Zero stack (Fedora's compute runtime, not the container's) behaves the same. (O_DIRECT reads into the imported mmap and repeated release cycles were tested by the reviewer: `docs/roadmap/sycl-evidence/Y0/review-2/rv-odirect-*.log`, and the `rv-cycles*.log` crash above.)


### Round 3: `sycl::malloc_shared` in 64 MiB pieces, measured kernel-first

Probe `tools/sycl/y0r3.cpp` (built with `tools/sycl/y0r3_build.sh`, which also compiles the engine's `quant.c`, `tables.c`, `util.c`; run with `tools/sycl/run.sh` in the oneAPI container; AC power; logs in `docs/roadmap/sycl-evidence/Y0/round-3/`). After every release a kernel runs over the live pieces before MemAvailable is read. MemAvailable and Shmem are system-wide and drift by a few hundred MiB between readings.

- **a. Commit.** A piece is committed when allocated: one 64 MiB piece -64.2 MiB; 224 pieces (14 GiB) -13371 MiB (-13.06 GiB) in the loop; touching 32 of them afterwards +64 MiB (nothing). Lazily allocating 8 pieces at a time cost -519 / -514 / -514 MiB, so a lazily grown cache costs only the pieces allocated (`a-alloc.log`). PASS.
- **b. Release.** 32 pieces filled, free 8, 4 kernels over the other 24, then 3 s: MemAvailable rose 494 / 527 / 519 MiB over 3 runs (400 required). PASS (`b-release.log`).
- **c. Cycles.** 20 cycles x 3 runs of: free 8 / allocate 8 new / fill them with O_DIRECT reads of real model spans (2 MiB, 4096-aligned) / kernel over all 32 / every byte checked (a full-word kernel sum of each piece against a CPU sum, and the 8 new pieces also compared byte for byte against a second O_DIRECT read). No crash, 0 bad bytes in 60 cycles. Freeing 8 returned 445-513 MiB right away in run 1 (418-516 in run 2; 66-530 in run 3). The rise after the kernel and 1 s, minimum over the 20 cycles: run 1 443 MiB, run 2 178.9 MiB, run 3 -42.9 MiB (177.5 MiB in cycle 3). In run 3 cycle 2 the free returned 66.5 MiB and the next 8 allocations cost only 31.2 MiB; in cycle 3 the figures are 193.0 and 200.7 MiB. That looks like a deferred or pooled release followed by reuse of the freed memory; the reviewer did not see it in 33 cycles (`docs/roadmap/sycl-evidence/Y0/review-3/rv-c-1.log`, `rv-big-1.log`). The memory level against the post-fill base stayed within +728 to -471 MiB, not monotonic and not growing past 32 pieces (runs 2 and 3 drifted down by 0.2-0.5 GiB while system Shmem moved by 0.3-0.5 GiB independently, `c-cycles-*.log`). In most cycles allocating 8 new pieces dropped MemAvailable by about 513 MiB (mean -504 / -490 / -450 MiB), but freed addresses are reused: new pieces came back at the freed addresses, 54-55 of 56 in cycles 4-7 of the reviewer's big run (`rv-big-1.log`), so a pointer kept past a free reads another piece's data. PASS.
- **d. O_DIRECT into pieces.** 512 MiB of real spans, 3 reps: malloc_shared 1.49 / 2.65 / 2.56 GB/s against plain mmap 7.05 / 2.19 / 2.15 GB/s. The first mmap rep was fast because the same file offsets had just been read into malloc_shared (the reviewer's re-run: 1.78 against 6.27 GB/s, `docs/roadmap/sycl-evidence/Y0/review-3/rv-d.log`), not because the destination pages were warm. 0 of 256 spans differ from the file in every rep, kernel sums equal CPU sums (`d-odirect.log`). PASS.
- **e. Kernel after a free (S4b).** There is a stall: the first kernel after each free took 0.041 / 0.048 / 0.094 s (min / mean / max, run 1), 0.038 / 0.044 / 0.048 (run 2), 0.039 / 0.048 / 0.073 (run 3) against steady 0.026-0.034 s in run 1 and up to 0.0427 (run 2) and 0.0518 s (run 3) over the same 24 pieces (mean about 1.5x, about +15-20 ms per free of 8 pieces). It does not grow with the cycle and no device was lost. This differs from round 2's single measurement (no stall).
- **`sycl::free` is a context-wide GPU sync.** It blocks until all GPU work in the context has finished: with 6 kernels in flight on another queue, freeing 8 pieces took 0.183-0.323 s in 20 of 20 cycles and the other queue's last kernel was complete when the free returned (`docs/roadmap/sycl-evidence/Y0/review-3/rv-xq-1.log`; those 6 kernels take 0.41-0.57 s in total); data stayed correct and memory came back. A free between layers would drain the in-flight GPU work, so Part 2 frees pieces only at the end of a decode, where the GPU is idle.
- **f. CPU speed.** AVX2 read-sum (1 GiB, 5 reps): malloc_shared 31.8-32.2 against mmap 33.1-33.5 GB/s (about 3-4% lower). The engine's `quant_dot_for(Q8_0)` over 246722 rows of n=4096 (870 MB of model bytes), 5 reps: 10.67-10.72 against 10.65-10.77 GB/s of weights (equal within noise); the results are bitwise equal (`f-cpu.log`). Note: `memcmp` of the two copies equal.
- **g. Mixed.** A 2 GiB anonymous mmap region (weights, read from the model) imported once with the memmap extension, plus 32 malloc_shared pieces in the same process and SYCL context: one dispatch over 32 weight chunks and 32 cache pieces is correct (0 bad), and 5 cycles of freeing 8 cache pieces and refilling kept both correct (0 bad); the weights' RSS did not change (+0.1 / 0.0 MiB); kernel writes into both and CPU reads 0 mismatches (`g-mixed.log`). PASS.

Not tested: the host's Level Zero stack (only the container's driver 1.14.37020). The reviewer's 14 GiB / 224-piece run with 32 reader threads passed (`docs/roadmap/sycl-evidence/Y0/review-3/rv-big-1.log`).

### Part 2 (round 4): the SYCL memory layer in the engine

Build: `ENGINE_VULKAN` (default ON) and `ENGINE_SYCL` (default OFF); both ON is a configure error (gpu.c imports the cache as one region, the SYCL cache is pieces). `ENGINE_SYCL=ON ENGINE_VULKAN=OFF` builds `src/sycl/sycl_mem.cpp` with `icpx -fsycl` inside the library and links with icpx (one link, no separate object: libsycl is needed by every executable that links the library); the C sources stay C11 (`icx` by default, `C_COMPILER=gcc` works). Without Vulkan `src/sycl/gpu_stub.c` replaces gpu.c: the default GPU falls back to the CPU with one stderr line, and the GPU-only tests are not registered. `tools/sycl/engine_build.sh` configures `build-sycl/` in the container, builds and runs ctest.

Design (details in AGENTS.md): fixed regions (resident weights with the recurrent state, KV, MTP expert tensors) stay `map_locked` memory, imported once (whole region, one `zeMemAllocHost` with `ze_external_memmap_sysmem_ext_desc_t`; the 64 MiB chunk fallback exists but was not needed in the tests), pointer checked equal, released only at model destroy. Import commits the imported pages, so a 128K-context KV (about 2.5 GiB) is committed at start. The expert cache is pieces of 64 MiB, each `floor(piece/slot_bytes)` whole slots, allocated when `take_slot` first needs a slot in them (lazy). In rounds 4-7 a piece was `sycl::malloc_shared` memory; since round 8 it is the engine's own locked anonymous mapping (`map_shared`) imported into Level Zero (see Round 8), because malloc_shared pieces were swapped under memory pressure. A shrink keeps the lowest `ceil(n/slots_per_piece)` pieces, evicts every slot in the higher ones (clearing map, slot, LRU, free list and prefetch records) and parks the pieces on a pending list; hot experts are not moved into lower slots. `ec_flush_frees` frees pending pieces and runs only at the end of `model_decode_rows` (GPU and CPU paths), never from the governor tick; a grow before the flush takes pending pieces back. With no device, plain memory is used (stderr note).

Tests (container, driver 1.14.37020; `docs/roadmap/sycl-evidence/Y0/round-4/`): `failfirst-build.log` (test built against HEAD sources: undeclared `map_shared`, `ec_use_shared_pieces`, ...); `sycl_mem-run.log` PASS (fixed region import, O_DIRECT spans of the model equal the file, kernel read of CPU data and CPU read of kernel data; 160 slots allocate 3 pieces, MemAvailable -193 MiB for 190 expected; shrink empties 7 pieces and frees none, flush frees 7 and MemAvailable rises 457 MiB for 443 freed; reuse after free, pending pieces taken back without allocating; one dispatch over cache slots and a fixed region correct). Container ctest (`ctest-container-all.log`): 8 of 10 pass; `io_probe` fails (io_uring_setup not implemented in the container, environment) and `reference` cannot run (host `ref_dump` needs GLIBC_2.43, the container has 2.39). Host build (Vulkan ON, SYCL OFF, `ctest-host.log`): 14 of 14 pass.

Mutations (each fails `sycl_mem`, `mutations/*.log`, `*.diff`): A1 (cache not shared pieces) "FAIL: piece layout" (a check, not a device loss); A2 (flush frees nothing) "MemAvailable did not rise by the freed size"; A3 (O_DIRECT read +512 bytes) "wrong byte at file offset 1234"; A4 (piece one slot short) "piece layout"; free during the shrink "MemAvailable rose before the flush"; stale `map` entry left "tables after the shrink" (`ec_check`).

Output identity (round 4, superseded by round 5 below): the container `--cpu` output differed from the host's. Round 4 blamed the toolchain and libm (glibc 2.39 against 2.43, gcc 13 against 16); that was wrong. The reviewer's isolation (`docs/roadmap/sycl-evidence/Y0/review-4/w/out/failure1-isolation.log`, short `--cpu` runs, cmp against the host build of 315d62c): the container gcc 13 / glibc 2.39 builds of 315d62c and of this tree with SYCL off are byte-identical to the host; a build with C by gcc but linked by `icpx -fsycl` differs; icx-compiled C differs (icx defaults to `-funsafe-math-optimizations -freciprocal-math`, flush-to-zero denormals); the same icpx-linked build with `-no-intel-lib=libimf` added to the link is identical. The cause is the icpx link: it links Intel's libimf statically, so the binary defines its own `expf`, `exp`, `logf`, `powf` in place of glibc's (vec_sigmoid and the softmax use libm `expf` on purpose), plus icx's fast-math when icx compiles the C.




### Round 5: build fix, real-path deferral test, long checks (AC power throughout, `ADP1/online` 1, `round-5/power.log` and the start/end lines in `long-run-*.log`, `speed.log`)

- **Build.** C by gcc (`tools/sycl/engine_build.sh` defaults `C_COMPILER` to gcc; icx changes float results and is not checked for), only `src/sycl/*.cpp` and `tests/test_sycl_mem.cpp` get `-fsycl`, and every target linked by icpx gets `-fsycl -no-intel-lib=libimf`. Fail-first, the round-4 configuration (gcc C, icpx link without the option, `failfirst-nm.log`, `failfirst-cmp.log`): the binary defines `T exp`, `T expf`, `T logf`, `T powf` and `sincosf` that libm also defines, and the short `--cpu` logits differ from the host's. Fixed (`build-nm.log`): `nm` shows `U expf@GLIBC_2.27` (also `exp`, `logf`, `powf`), 0 symbols defined by both the binary and libm/libc, and `LD_DEBUG=bindings` binds the engine's `expf`, `logf` and `powf` to `/lib/x86_64-linux-gnu/libm.so.6`; `ldd` still lists libimf, libsvml, libirng and libintlc, loaded only because `libur_loader.so.0` (the SYCL runtime) needs libimf, not by the engine, and the runtime's own `expf`/`exp` bind to glibc too. The short run (`-f tests/data/verify_prompt.txt -n 8 --temp 0 -c 4096 --cache-mib 6144 --cpu`) is now identical to the host's, logits and stdout (`fixed-cmp.log`).
- **Deferral through the real path** (`tests/test_sycl_mem.cpp`, M2, runs when the model path is given): a tick inside `model_decode_rows` calls `model_set_cache_budget`; the 34 live pieces drop to 24 with 11 pending and none freed, 39 later ticks all see `pending > 0` and `freed` unchanged, and after the decode returns `freed` rose by the pending count and `pending == 0`. Piece counts decide it (`model_cache_pieces`), not MemAvailable. Mutations (`mutations/`): Mno_flush ("the decode did not free the pending pieces when it returned") and Mtick_flush (flush from `model_set_cache_budget`; "the shrink inside the decode emptied no piece") both fail it. The engine itself in the container, `--cpu`, 1,314-token prompt, `--mem-target-gib 7` (3 shrinks) and 6 (1 shrink): stdout and `--dump-logits` identical to the run without the option (`memtarget-cmp.log`); with `ENGINE_PIECE_LOG=1` (the debug line is behind that variable) stderr shows `shrink ... N pending, none freed here` inside decodes and the frees only at `decode N done: flush freed K pieces` (`memtarget-7-pieces.log`: 21 pieces freed after decode 1, 17 after decode 4, 13 after decode 20). Targets 4 and 3 shrank to the minimum before the cache held any piece (0 shrinks, nothing to free).
- **Stale tables and imports.** C5 prefetches into slots of pieces a shrink empties, and shrinks a cache with free slots in them; `ec_check` stays 0 after the shrink and the flush and every slot refilled afterwards lies in a live piece (`ec_piece_contains`) with the file's data. Mutations Mstale_pf, Mstale_free, Mstale_map (a cleared table skipped), A2 (flush frees nothing) and Mfree (free at the shrink) each fail (`mutations/*.log`; A1, A3 and A4 of round 4 were not re-run). `model_free` now unmaps the MTP head's `mem_gate/up/down` with the sizes they were mapped with; M1 loads a model with `mtp = 1` (26 imports) and frees it, imports back to 0; Mmtp (skip one release) fails ("model_free left imported regions behind"). The MemAvailable checks settle and poll for up to 15 s (system-wide drift made one fail in 8 runs), and the shrink also checks deterministically that pending pieces are still known to the runtime (`ec_pending_unfreed`). 20 consecutive `ctest -R sycl_mem` runs in the container pass (`sycl_mem-20.log`).
- **Driver crash, container only (corrected in round 6).** With the model test in the container (driver 1.14.37020), `zeMemFree` of the imported regions followed by `munmap` made the process segfault at exit inside `libze_intel_gpu.so.1` (3 of 3 runs); waiting 1 s or 2 s between the two, or not munmapping, avoids it, while 20, 200 and 500 ms, a blocking free, a small kernel, `zeContextSystemBarrier` and a queue wait do not (`round-5/driver-free-munmap-experiment.log`). The host driver (NEO 26.35, Level Zero 1.17) does not crash with an immediate `munmap`: 13 of 13 runs exited 0 in the reviewer's check (`review-5/w/out/nodelay-host-driver-2.log`, `nodelay-host-driver.log`) and in round 6 (`round-6/nodelay-host.log`: 10 of 10 `test_sycl_mem` runs with the model, including M1/M2 `model_free`, and 3 of 3 engine `--cpu` runs, variable unset). The 2 s deferred munmap is therefore opt-in: `ENGINE_SYCL_UNMAP_DELAY_MS` (read once; unset or 0 = immediate), set to 2000 by `tools/sycl/engine_build.sh` for the container only.
- **Container tests.** `tools/sycl/engine_build.sh` now runs with `--security-opt seccomp=unconfined` (podman's default profile blocks `io_uring_setup`, which `io_probe` needs) and builds `ref_dump` and `ref_mtp` with the container's gcc 13 in `reference/llama.cpp/build-container` (`tools/build_reference.sh` takes `REF_LLAMA_BUILD` and `REF_GENERATOR`, defaults unchanged). Container ctest, SYCL on, Vulkan off, model given: 10 of 10 pass, including `io_probe`, `reference` (`--cpu`, `compare_logits` PASS) and `sycl_mem` (`ctest-container-all.log`). Host ctest, Vulkan on: 14 of 14 (`ctest-host.log`).
- **Byte-for-byte** (`-n 32 --temp 0 -c 131072 -b 2048 --cache-mib 8192 --ignore-eos`, `cmp` of stdout and `--dump-logits`, `cmp-long.log`, `cmp-real8k.log`): host build against a build of 315d62c, `--cpu` and default GPU, on the 1,314-token prompt (`build/bench/long.full.ids`) and real8k (`build/igpu/real8k.ids`, 8,192 tokens): identical in all four; container SYCL build `--cpu` (device present, pieces on) against host `--cpu`, both prompts: identical.
- **Speed** (reviewer's result, `review-5/w/out/long/speed.log`: real8k, `-n 128`, 5 alternating reps, AC; host `--cpu` against host-native SYCL `--cpu` with pieces on): generation median 9.99 tok/s host, 10.64 SYCL (host 9.87 / 9.99 / 11.08 / 11.34 / 9.83, SYCL 10.47 / 11.07 / 12.09 / 10.64 / 7.26, the last SYCL rep an outlier); prompt 39.19 / 39.27 / 38.30 / 37.41 / 38.53 host against 39.50 / 37.83 / 38.52 / 38.81 / 35.35 SYCL, within noise; the SYCL expert I/O time is lower. Not slower. (The round-5 container comparison was inconclusive.)


### Round 6: native host build, deterministic memory checks

- **Native build.** From round 6 SYCL builds and tests run on the host with `tools/sycl/host_build.sh` (gcc for C, the oneAPI `icpx` for `src/sycl/*.cpp`, `build-sycl/`, `LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib` for every run of a `build-sycl` binary). `tools/sycl/engine_build.sh` (container, `build-sycl-container/`) only reproduces container results. The container-configured `build-sycl/` was removed once before the first native configure (build output only, `round-6/host-build.log`). The native binary checks (`round-6/build-nm.log`): `ldd` lists libimf, libsvml, libirng and libintlc, pulled in by `libur_loader` (the SYCL runtime), not by the engine; no symbol defined by the binary is also defined by libm or libc; `nm` shows `U expf@GLIBC_2.27` (also `exp`, `logf`, `powf`); `LD_DEBUG=bindings` binds the engine's `expf`, `logf` and `powf` to `/lib64/libm.so.6` (libm precedes libimf in the DT_NEEDED order, which guarantees it).
- **Memory checks no longer use MemAvailable.** It failed 4 of 20 host runs (the reviewer; it moves with other processes and with the driver returning memory from earlier ones), so ctest decides on deterministic checks only: piece counters; every live piece resolves in the runtime with at least `piece_bytes` (`sy_usable_bytes`); `ec_pending_unfreed == pending` before the flush and `sy_free_calls` unchanged across a shrink and up by exactly the pending count after the flush; the recorded addresses of the freed pieces stop resolving; and the render node's `drm-total-gtt` in `/proc/self/fdinfo`. Process memory sources (`round-6/process-mem-probe.log`): `/proc/self/smaps` Rss over the piece mappings is 0 (the mappings are `io pf` GEM objects) and VmRSS does not move, so neither tracks the pieces; `drm-total-gtt` does in this test's access pattern (pieces allocated and CPU-touched in a row, then freed), to within one piece (it grows in 64 MiB steps: +131072 KiB for 3 pieces of 64800 KiB, +327684 KiB for the next 5, and returns to its base after the free), and is asserted to within one piece in that test; it does not track the pieces in the engine (review-6: 262-525 MiB with about 3 GiB live), so the governor does not use it; MemAvailable is printed only.
- **The host runtime returns freed pieces about 10 s after `sycl::free`.** On the host (runtime 2025.3, driver 26.35), after the flush the freed addresses still resolve at their full size and `drm-total-gtt` and MemAvailable stay unchanged for 10-11 s, then drop together (`C2 freed pieces stopped resolving after 11 s`). The cause is unestablished (`UR_L0_DISABLE_USM_ALLOCATOR=1` and `UR_L0_USM_ALLOCATOR=0` do not change the 11 s, review-6); a shrink returns memory to the system about 11 s after the end of the decode that freed the pieces, not at once, and the governor counts the freed bytes as `returning` for 15 s (round 7); the post-flush checks poll up to 40 s. Round 3-5 container probes saw the memory come back at the free.
- **Mutations** (each on a disposable copy built natively, `round-6/mutation-*.log`, `mutations-summary.log`, diffs in `mutations/`; none on a MemAvailable check): Mleak (`piece_free` removed from the flush, counters still updated) "the flush did not free exactly the pending pieces"; Mfree (free at the shrink) "the shrink called sy_free"; Mno_flush "the decode did not free the pending pieces when it returned"; Mtick_flush "the shrink inside the decode emptied no piece"; Mstale_pf, Mstale_free, Mstale_map `ec_check` messages (prefetch record, free list entry, map entry); A2 "the flush did not free exactly the pending pieces"; Mmtp and Rres_leak "model_free left imported regions behind"; Rpend_count "a pending piece is taken back instead of allocating"; Rslot_owner `ec_check` "slot 72 in use beyond n_used 72"; Rkeep_floor "a shrink must not free pieces". Mfree would not be caught by `ec_pending_unfreed` on the host, since a freed piece stays resolvable for about 11 s; `sy_free_calls` catches it.
- **Acceptance.** 50 consecutive host runs of `ctest -R sycl_mem` with the model, all pass (`sycl_mem-50.log`, AC at start and end). Native ctest with the model: 10 of 10 (`ctest-sycl.log`, including `io_probe`, `reference` and `sycl_mem`); host Vulkan ctest: 14 of 14 (`ctest-host.log`).
- **Long cmp and shrink run** (superseded: the account of why targets of 8 or less never shrank, and the retry loop that found a pressure-driven shrink at target 10, were wrong. The cause was that the governor's reading did not see the cache pieces, finding 1 of review-6, fixed in round 7 below). The 1,314-token cmp of the native SYCL `--cpu` build against the host build, logits and stdout identical, stands (`round-6/cmp-long.log`).

### Round 7: the governor sees the cache pieces

- **Cause (review-6 finding 1).** `mem_tick_fn` computed `non_cache = RSS - cache`; the SYCL cache pieces are `io pf` GEM mappings outside RSS, so `non_cache` was too small and the target never bounded the process (target 7: "cache now 7.00 GiB", MemAvailable down 13.2 GiB against 8.1 GiB on the host build). Round 6's "targets of 8 or less never shrank" was this, not "the process already exceeds them at load". `g.shrinks` counts pressure steps only (governor.c), so a target-driven budget cut leaves it at 0: the criterion is the budget and the process memory, not `shrinks`.
- **Fix.** `model_cache_piece_bytes` (live piece bytes, pending pieces included since they are still allocated, and cumulative freed bytes; 0 on the host build) feeds `gov_non_cache(rss, piece_bytes, cache) = rss + piece_bytes - cache`, so the host build's formula is unchanged. `gov_returning` tracks bytes freed and not yet back in MemAvailable (11 s on the host, cause unestablished) for `RETURN_WINDOW` = 15 s. Rule for pressure: inside a pressure episode (returning > 0 and less than 15 s since the last pressure) only `mem_available + returning < 1.5 GiB` counts and PSI is ignored; outside an episode `returning` is ignored. The first version of the rule ignored PSI and added `returning` to MemAvailable whenever `returning > 0`; the memhog acceptance run below showed that frees made by the target path (KV growth squeezing the cache) then hid outside pressure and delayed the first step to 38 s in one SYCL run (median +9.6 s over the host build, `round-7/memhog-attempt1/`), so the rule was changed to the episode form. `governor` report line: "highest process memory seen" is RSS plus piece bytes. `ENGINE_GOV_LOG=1` prints one `gov ...` line per tick (wall-clock stamp, process MiB, budget, pressure steps, returning, available, PSI), `ENGINE_PIECE_LOG=1` the piece lines.
- **Unit tests** (`tests/test_governor.c`, `tests/test_sycl_mem.cpp` M2; fail-first in `governor-failfirst.log`): `gov_non_cache` (host, SYCL and clamp cases), a target-7 governor with pieces gets target minus the true non-cache, `gov_returning` (first call records only, 15 s window, restart on a second free), the episode rule (first step at once, no step while returning covers it, a step when it does not, PSI ignored only inside an episode, the target path unchanged by `returning`), and the piece-byte accessor across the in-decode shrink (no drop, no free before the flush; after it freed bytes within the pieces freed).
- **Engine run** (`memtarget.log`, native SYCL `--cpu`, 1,314-token prompt, `-n 32 -c 131072 -b 2048 --cache-mib 8192 --ignore-eos --mem-target-gib 7`, one run each, idle MemAvailable about 28.5 GiB, AC): SYCL, "cache now 2.29 GiB, lowest 1.85 GiB, 0 shrinks, highest process memory seen 7.37 GiB", MemAvailable fall 7572 MiB; host build, "cache now 4.62 GiB, highest 7.16 GiB", fall 7333 MiB (0.23 GiB apart); SYCL without the option: fall 13079 MiB. The SYCL budget is well below 7.00 GiB and at most 7 GiB minus the non-cache (the process holds 4.78 GiB outside the cache because importing the KV region commits the whole 128K-context KV, about 2.5 GiB, and the weights; accepted by the plan for Y0: the SYCL budget at target 7 is lower than the host's by about that up-front KV commit), and the process stays under 7.5 GiB, but it does **not** roughly match the host build's 4.62 GiB: the host leaves the untouched KV uncommitted, so its non-cache is about 2.4 GiB. This is the cost of committing the KV at import (round 4), not a governor error. The piece log shows one shrink to 2283 MiB inside decode 17 ("1 pending, none freed here") and the free at "decode 17 done: flush freed 1 pieces". Stdout and logits of both target-7 runs are identical to the SYCL run without the option (dumps deleted). (This run used the first version of the returning rule and no `ENGINE_GOV_LOG` line; the episode rule only differs when `returning > 0`, which needs a pressure step, and none happened. It was not repeated.)
- **Pressure acceptance** (`memhog-summary.log`, `memhog-runs.log`, `memhog-attempt1/`): real8k, `-n 300 --temp 0 -c 131072 -b 2048 --mem-target-gib 16 --stats --ignore-eos --cpu`, `tools/memhog.py 1.0 60` started 3 s after generation began (floor 1.0 GiB, so MemAvailable passes under 1.5 GiB), alternated host/SYCL, 2 reps. With the final rule: time from hog start to the first pressure step host 19.0 and 19.9 s (median 19.4), SYCL 17.0 and 19.2 s (median 18.1); lowest MemAvailable host 1114 and 943 MiB, SYCL 742 and 1254 MiB (SYCL's worst 0.2 GiB below the host's worst); all engine and memhog exit codes 0; no OOM line in `journalctl -k`. Not clean: in SYCL run 2 `memhog.py` stopped itself for safety (system PSI full above 25%, peak 27.3%) instead of holding 60 s; SYCL runs showed PSI full avg10 of 19.6% and 27.3% during the engine run against 2.9% and 2.2% for the host runs, and ran longer (46-53 s against 31-33 s after the hog started). The higher stalls were the swapped `malloc_shared` pieces (review-7: engine major faults 47,593 and 112,949 against 1 and 0 for the host build, system pswpout up to 3,371,123 pages, PSI full total over the same window 2.69 s and 4.67 s against 0.23 s and 0.24 s); round 8 fixes it. Note also that host run H1's own memhog line recorded a peak full pressure of 20.65% (`round-7/memhog-runs.log`), so the "host 2.9%" quoted above came from the engine-run window only and was selective; compare cumulative stall time over equal windows (round 8).

### Round 8: the cache pieces are locked, not swappable

- **Cause (review-7 finding 1).** `sycl::malloc_shared` pieces are GEM (`io pf`) mappings that `mlock` cannot lock (VmLck stays 0), so under `tools/memhog.py` the kernel swapped them and the engine faulted them back: major faults 47,593 and 112,949 (host 1 and 0), system pswpout up to 3,371,123 pages, PSI full total 2.69 and 4.67 s (host 0.23 and 0.24 s), and the runs were longer. The host cache is `map_locked` (`mlock2(MLOCK_ONFAULT)`) and is not swapped.
- **Locking probe** (`tools/sycl/y0r8.cpp`, `round-8/probe-*.log`, native host stack, driver 26.35): (a) `mlock2(ONFAULT)` and plain `mlock` on a `malloc_shared` piece both return 0 and do nothing: VmLck rises 0.0 MiB, smaps `Locked: 0 kB`, `VmFlags ... pf io` (as round 1 found for `malloc_host`); (a) fails. (b) A piece made the way the fixed regions are, a 64 MiB `map_locked` mapping imported with `ze_external_memmap_sysmem_ext_desc_t` (pointer equal), freed by `zeMemFree` then `munmap`: VmLck rises 64.0 MiB, smaps `Anonymous 65536 kB, Locked 65536 kB, VmFlags lo lf`, VmRSS counts it; kernel write and CPU read, CPU write and kernel read, 0 mismatches; O_DIRECT reads of real model spans equal the file (0 of 32 differ, 0.79 GB/s); 20 cycles of allocating 32 fresh pieces, kernel over all, free 8, kernel, re-allocate 8, kernel: 0 mismatches and no crash on the host driver (the round-2 crash after the 6th re-import was the container driver 1.14.37020); first kernel after a free 0.0261 s against 0.0229 s steady (the round-2 container figure was 0.034-0.071 s); `zeMemFree` of 8 pieces 5.3 ms and of one piece with a 0.9 s kernel in flight 0.4-0.6 ms (no wait for the kernel); MemAvailable rose 413 MiB at the first sample (0.0 s) and passed +512 MiB after 4.0 s (noise from other processes, baseline moved by +680 MiB over 20 s). Pressure (holding 14 GiB of touched pieces while `memhog.py 1.0 30` runs, `probe-*-pressure.log`; an 8 GiB hold is in `probe-8gib/`): b-import system pswpout +95 pages, probe major faults 0, re-read of the pieces afterwards 0.45 s, 0 faults, 0 mismatches. The control (plain unlocked mmap) swapped +6,820 pages and the unlockable a-mlock2 piece +3 pages, so this probe pressure is weak and cannot tell the schemes apart by swap alone (an 8 GiB hold: control +119, b +2, a +647); the engine-level memhog series below is the real test. (b) passes every probe item and was implemented.
- **Change.** A cache piece is `map_shared(piece_bytes)` (locked anonymous mapping imported into Level Zero) and is freed with `unmap_shared` (release the import, unmap); all round 3-7 invariants stay (lazy pieces, whole-piece free only in `ec_flush_frees` at the end of `model_decode_rows`, pending list, cleared tables, grow before flush takes pieces back). Pieces now count in RSS, so the governor must not add them again: `model_cache_outside_rss` (live and freed bytes of caches whose pieces are outside RSS) replaces `model_cache_piece_bytes` in the reading and is 0 now; `returning` therefore stays 0 on this path, as on the host build, because a freed piece is unmapped at once (the governor's `returning` machinery stays for memory that returns late). `sy_free_calls` also counts released imported regions.
- **Tests** (`failfirst.log`: the new VmLck checks of `test_sycl_mem` M2 failed on the round-7 code with "VmLck did not grow by the live piece bytes: the pieces are not locked", a real assertion failure): after the first decode VmLck grew by the live piece bytes (+2143.4 MiB for 2143.4 MiB of pieces, on top of 2046.9 MiB for the fixed regions), nothing is outside RSS, and after the flush VmLck fell by the freed pieces' bytes (694.2 MiB). C1/C2 now assert on VmLck instead of `drm-total-gtt` (imported pieces do not show in gtt) and the freed addresses stop resolving at once; the 40 s poll is gone. Governor: a test that a pressure tick without a step extends the episode (R6). Fail-first for the episode rule against the attempt-1 rule and against R6 (`governor-failfirst-episode.log`): assertions at test_governor.c:127 and :160. Mutations (`mutations-summary.log`, sha256 of the mutated file and of the final tests in the logs): Lk_nolock "VmLck does not track the pieces allocated: they are not locked", Lk_nounmap "VmLck did not fall by the freed pieces: they were not unmapped", Lk_double "locked anonymous pieces are in RSS: nothing may be added to the governor's reading", and the 19 round-7 mutations plus R6 all fail on a named check (A2 and Mleak are now the same edit, the single `piece_free` in `ec_flush_frees`). 20 consecutive `governor` and `sycl_mem` runs pass, host ctest 14/14, native ctest 10/10, `expf`/`logf`/`powf` bound to libm.
- **Target-7 run** (`memtarget.log`, native SYCL `--cpu`, 1,314-token prompt, one run each): "cache now 2.31 GiB, lowest 1.84, highest process memory seen 7.44 GiB", which is the target minus the final non-cache (4.69 GiB: the 128K-context KV commit and weights); piece log: shrinks inside decodes ("none freed here") and frees only at "decode N done: flush freed K pieces" (decodes 11, 18, 24); MemAvailable fall 7838 MiB against 13202 MiB without the target; stdout and logits identical to the run without the target.
- **Pressure series** (`round-8/memhog/`, raw `.samples .err .out .hog .times .oom` for each of H1 S1 H2 S2 H3 S3, `run.log`, `summary.log`, `analyze.py`; real8k, `-n 300 --mem-target-gib 16 --cpu`, `memhog.py 1.0 60` 3 s after the first token; AC throughout, idle swap used 1.3-1.7 GiB, a spread of 0.35 GiB). Host against SYCL: engine major faults +235/+92/+29 against +52/+493/+783 (SYCL under the 1,000 limit in every run); PSI full total from hog start to +25 s 1.09/0.98/1.03 s against 0.95/0.89/0.95 s, and to engine exit 1.16/1.22/1.38 s against 1.34/1.40/1.37 s (medians 1.22 and 1.37 s, +0.15 s); first pressure step 20.7/24.4/22.3 s against 20.3/22.2/24.1 s (medians 22.25 and 22.21 s); lowest MemAvailable 2522/2166/1629 MiB against 2252/1871/1733 MiB (SYCL's lowest 0.1 GiB above the host's lowest); lowest cache 7163/8969/5739 MiB against 7415/7467/7489 MiB; every engine and memhog exit code 0, memhog completed in all six runs, no OOM lines. **One criterion missed:** system pswpout per run was 1,151,818/1,110,180/1,065,606 pages for the host runs and 1,259,615/1,243,002/1,326,853 for SYCL, so SYCL exceeds the host maximum plus 65,536 pages (1,217,354) in all three runs (by up to 109,499 pages, 428 MiB). This series swapped about 4.3 GiB in the host runs too (in review-7 the host runs swapped 10 and 6,154 pages), and the engine's own major faults stayed below 800, so the swapped pages were other processes' (the machine's state differed from review-7's); the engine's own part cannot be separated with system-wide counters. The 60 s PSI window could not be compared: `samp.py` stops when the engine exits (28-35 s after the hog start), so the 25 s window and the window to the engine's exit are reported instead. One series, not re-run.

## SYCL Y1: kernel check harness, input quantization, single-token matrix kernels

Evidence: `docs/roadmap/sycl-evidence/Y1/round-1/`. Native host build (`tools/sycl/host_build.sh`, `build-sycl/`), AC online for every timing run.

- **Float flags.** Device division and sqrt are not IEEE-correct by default (up to 2 ulp off the CPU, SY1/scout-7), and a quantization scale one ulp off changes quantized values. The flags in force for `src/sycl/kernels.cpp`: compile `-O3 -DNDEBUG -march=native -std=gnu++17 -fsycl -fp-model=precise -foffload-fp32-prec-div -foffload-fp32-prec-sqrt`; link `-fsycl -no-intel-lib=libimf -foffload-fp32-prec-div -foffload-fp32-prec-sqrt`. No `-ffast-math`, no `-fno-fast-math`, no other device fp flag. Two things differ from the scout: (1) the two offload flags are needed **at the link as well** (device code is finished there; with them only at the compile, the self-test shows 303,836 of 1,048,576 `a/b` results wrong); (2) `-fp-model=precise` is also needed at the compile: with the offload flags at both places but not `-fp-model=precise`, `a / 127.0f` (a constant divisor) differed on 49,162 of 1,048,576 values (the compiler turns it into a multiplication by a reciprocal). The CPU reference of the self-test is built with `-fp-model=precise` and volatile operands. The C sources stay gcc; `nm`/`LD_DEBUG` unchanged from Y0 (`build-nm.log`: no exp/expf/logf/powf defined in the engine, the engine's own calls bind to libm).
- **Harness** `tests/test_sycl_kernels.cpp` (ctest `sycl_kernels`, skips with 77 without a Level Zero GPU or a model), mirroring `gpu_check_kernels` for n = 1: the same 8 dense cases (q8_0 `attn_qkv`, `ssm_out`, `ffn_down_shexp` of layer 0, `attn_k` of layer 3; f32 router, `ssm_alpha`, shared expert gate; q6_k `output` first 4099 rows) and the routed-expert gate and down of layers 0, 34 and 39 through the real cache (`ec_acquire`), same seeds and `fill_inputs`, the CPU reference is `quant_input` and `quant_dot_for` (src/quant.c, called directly), same compare (max diff / max value <= 1e-5, quantized input scales and bytes exact). Added: the fp self-test (2^20 random floats: `a/b`, `sqrt`, `127/b`, `a/127` on the device equal the CPU's bit for bit), and a quantization case with crafted blocks (exact halves, the largest magnitude tied between a negative and a positive value, a single largest value), because random data almost never lands on an exact half. Every weight pointer is checked to be device memory (`sy_usable_bytes`). `SYCL_CHECK_TIME=1` times every layout of every case (100 dispatches per submission, 6 submissions, the last one's wall time / 100, after a warm-up) and the quantization; `SYCL_CHECK_VERBOSE=1` prints the first mismatches. Every layout of every type is checked for correctness, not only the default.
- **Kernels** `src/sycl/kernels.cpp`, C interface `src/sycl/sycl_kernels.h` (used only by the test; engine integration is Y4); an in-order queue of the memory layer's device and context. Quantization to Q8_K and Q8_0 is bit-exact with `quant_q8_k` / `quant_q8_0` (one sub-group per block; Q8_K picks the lowest index of the largest magnitude with a butterfly exchange; `sycl::rint` = round half to even; Q8_0 scale = float of the f16 of `amax/127`). The matrix-vector kernels follow `mm.comp` per 32-value sub-block (integer dot with `sycl::ext::oneapi::dot_acc`, then `(d_w * d_x) * float(lo*s_lo + hi*s_hi)`; F32 float4 dots), reduce over the sub-group with `reduce_over_group`. The IQ3_S grid is copied once to device memory (the host table is not visible to device code); `kvalues_iq4nl` is a constant. Q6_K decode builds 32-bit words from the aligned words around each (blocks are 210 bytes, so they start 0 or 2 bytes into a word) and rebuilds four 6-bit values at once with SWAR; the first version, using 16-bit loads as `mm.comp` does, ran at 12-16 GB/s, 3 to 4 times slower than Vulkan, and this change made Q6_K 4 times faster.
- **Layouts tried** (all in the code, all checked, timed by the test): quantized types R in {1, 2, 4} weight rows per sub-group of 16 (work-group of 4 sub-groups) and R in {1, 2} per sub-group of 32 (work-group of 2); F32 layout A (lane takes 32-value sub-blocks, 8 float4 loads, as `mm.comp`) and layout B (consecutive lanes read consecutive float4s, coalesced) for R in {1, 2, 4} at 16 and R in {1, 2} at 32. Not tried: 2D block loads (`sycl::ext::intel::experimental`), local-memory staging of the IQ3_S grid, a coalesced layout for the quantized types (blocks of 34 to 210 bytes). Per-type totals over the type's cases (microseconds, mean of 3 runs, `speed-summary.txt`): Q8_0 r1 sg16 283.9, r2 sg16 286.2, r4 sg16 284.7, **r1 sg32 270.0**, r2 sg32 276.1; F32 A r1 18.3, **A r2 17.7**, A r4 26.5, B r1 27.9, B r2 29.4, B r4 51.7, B r1 sg32 21.3, B r2 sg32 21.2; Q6_K **r1 sg16 134.4**, r2 144.9, r4 151.8, r1 sg32 139.6, r2 sg32 149.8; IQ3_S r1 sg16 38.3, r2 32.2, r4 41.1, **r1 sg32 29.0**, r2 sg32 35.0; IQ4_XS r1 26.8, r2 23.3, **r4 22.8**, r1 sg32 33.8, r2 sg32 26.0. The bold layout is the default (sub-group 32 won for Q8_0 and IQ3_S; the lead is asked to approve it, since the brief set 16 unless 32 measured faster; both are recorded). The differences between layouts are small (under 10%) except F32 B r4 and Q6_K before the decode change.
- **Tests.** Fail-first: before the kernels existed the build failed (`failfirst-build.log`: CMake "Cannot find source file: src/sycl/kernels.cpp"). Final: `tools/sycl/host_build.sh` ctest 11 of 11 (Y0's 10 plus `sycl_kernels`, `ctest-sycl.log`); host Vulkan build `cmake -S . -B build` ctest 14 of 14 (`ctest-host.log`); `ctest -R sycl_kernels` 10 consecutive runs all pass (`repeat-10.log`). All cases ok with max diff / max value below 4e-7; quantized values and scales differ in 0 places.
- **Mutations** (`mut.sh`, `mut.py`; each on a disposable copy of `kernels.cpp` linked ahead of `libenginecore.a`, copies deleted, `mut-*.log` and `mut-*.diff` kept; M0 is the control, an unchanged copy built the same way: passes). F0 (the two offload flags removed at compile and link): the fp self-test fails (`a/b` 303,836, `sqrt` 85,085, `127/b` 284,863, `a/127` 49,162 differing) and the quantization of q6_k, iq3_s and iq4_xs cases fails (scales differ); Q1 (`rint` -> `round`): fails only the crafted ties case (q8_k 13 values, q8_0 14), none of the random-input cases, which is why that case exists; Q2 (scale from the magnitude, not the signed largest value): 8 quantization cases fail; M1 (last sub-block of a row dropped): 55 matrix lines fail; M2a (Q6_K scales swapped): 15; M2b (IQ3_S scale nibbles swapped): 10; M3a (`iq3s_grid` index + 1): 10; M3b (`kvalues_iq4nl` index + 1): 10; M4 (row stride + 4): 71; M5 (sub-group reduction missing lane 15 or 31): 47. Every one fails named harness cases.
- **Speed** (single-token matrix kernels, microseconds per dispatch; SYCL 3 runs and Vulkan 3 runs alternated, AC, `time-sycl-*.log`, `time-vulkan-*.log`, mean of 3; SYCL default layout). The Vulkan numbers come from a scratch copy of `src/gpu.c` built under `build/y1/` (`GPU_CHECK_TIME=1` in `test_gpu` times only n >= 512, so the copy times n = 1 and the quantization alone; `src/gpu.c` is unchanged). Both time the same dispatch repeated 100 times and take the last of 6 submissions / 100, but SYCL submits 100 kernels one by one (launch cost included), Vulkan records them in one command buffer. The 100 repeats re-read the same weights, so cases under about 10 MB can run from cache (ssm_out 147 GB/s and router 267 GB/s are above the measured 99 GB/s memory bandwidth); only `attn_qkv` (17.8 MB) is a DRAM-rate figure.

  | case | weight bytes | Vulkan us | SYCL us | SYCL / Vulkan | SYCL GB/s |
  |---|---|---|---|---|---|
  | q8_0 attn_qkv, layer 0 | 17,817,840 | 210.4 | 190.3 | 0.90 | 93.6 |
  | q8_0 ssm_out, layer 0 | 8,918,940 | 71.2 | 60.7 | 0.85 | 146.9 |
  | q8_0 ffn_down_shexp, layer 0 | 1,118,340 | 11.0 | 11.8 | 1.07 | 94.8 |
  | q8_0 attn_k, layer 3 | 1,113,110 | 18.8 | 7.2 | 0.38 | 155.3 |
  | f32 router, layer 0 | 2,099,860 | 20.8 | 7.9 | 0.38 | 266.9 |
  | f32 ssm_alpha, layer 0 | 261,640 | 21.0 | 6.4 | 0.30 | 40.9 |
  | f32 shared expert gate, layer 0 | 8,400 | 7.9 | 3.4 | 0.43 | 2.5 |
  | q6_k output, 4099 rows | 6,891,420 | 140.7 | 104.2 | 0.74 | 66.1 |
  | iq3_s expert gate, layer 0 | 449,020 | 22.2 | 14.3 | 0.64 | 31.5 |
  | iq3_s expert gate, layer 34 | 450,760 | 22.8 | 14.7 | 0.64 | 30.7 |
  | iq4_xs expert down, layer 0 | 554,610 | 19.9 | 9.9 | 0.49 | 56.2 |
  | iq4_xs expert gate, layer 39 | 555,330 | 35.2 | 13.0 | 0.37 | 42.8 |
  | q6_k expert down, layer 34 | 857,380 | 20.8 | 14.1 | 0.68 | 61.0 |
  | q6_k expert down, layer 39 | 862,110 | 20.1 | 16.2 | 0.80 | 53.3 |

  Per-type totals of these cases (Vulkan / SYCL us, ratio): Q8_0 311.4 / 270.0 (0.87), F32 49.7 / 17.7 (0.36, with layout A r2), Q6_K 181.6 / 134.4 (0.74), IQ3_S 45.0 / 29.0 (0.64), IQ4_XS 55.2 / 22.8 (0.41). SYCL matches or beats Vulkan on every type except `ffn_down_shexp` (1.07). Input quantization alone: SYCL 2.1 to 4.0 us for 512 to 4096 values (Q8_0 2.1-2.4, Q8_K 2.7-4.0), Vulkan 6.9 to 10.2 us. Many of these dispatches are small enough that launch overhead and latency, not bandwidth, set the time; the large Q8_0 tensor sits at 94% of the 99 GB/s bandwidth, so Q8_0 decode cannot get faster than it is.
- **Fixes.** `sy_queue()` and `sy_ze_context()` initialize the device lazily and abort with a message if there is none, instead of dereferencing a null queue. Stale review-8 comments fixed in `src/expert_cache.h`, `src/expert_cache.c`, `tests/test_sycl_mem.cpp`, `src/sycl/sycl_mem.h`. One more stale comment ("expert caches are sycl::malloc_shared pieces", `src/model.c:134`) is outside this step's allowed files and was left.

## SYCL Y2: batch matrix kernels with `joint_matrix`

Evidence: `docs/roadmap/sycl-evidence/Y2/round-1/` (`logs/`, `speed_table.md`, `prefill_estimate.md`, `igc-summary.txt`, `mutation-logs/`, `ctest-*.log`, `build-nm.log`, `exploration/`). Host build (`build-sycl/`, icpx 2025.3.3, Level Zero driver 1.17), `ADP1/online` = 1 for every timing run. Same weights as the Vulkan check (`GPU_CHECK_TIME=1 build/test_gpu`).

- **Interface** (`src/sycl/sycl_kernels.h`). `sk_mm` (dense: `y[t * n_rows + r]` for n inputs against all rows) and `sk_mm_experts` (tiles `(group, first member, members <= SK_TILE = 64, 0)`, per-member `in_idx` and `out_idx`, per-group weight table, `y_stride`) for F32, Q8_0, IQ3_S, IQ4_XS and Q6_K, plus `sk_mm_variant` / `sk_mm_experts_variant` to run one configuration (`sk_mm_variants`, `sk_mm_variant_name`). Inputs are the quantized rows of Y1's `sk_quant_*` kernels for all n at once. All pointers are device-readable memory. `n < SK_MM_MIN_N` (3) inputs: `sk_mv` per input.
- **Math** (the rule of `mx.comp:227-233`). One `joint_matrix` int8 8x16x32 step is one 32-value sub-block of 8 weight rows and 16 inputs; its s32 tile is converted and scaled before it joins the float accumulator: `acc += (wd * dx) * float(sum * sc)` per element (Q8_0: `sc` = 1; Q6_K: two steps with the first or second 16 values zeroed, `sum_lo * s_lo + sum_hi * s_hi`). No s32 is summed across sub-blocks. Only the float summation order differs from the CPU. The element a lane holds was checked (`build/y2/coord.cpp`, not kept: lane l holds column l, element i is row i of the 8x16 accumulator) and the harness verifies the results.
- **Designs.** Every call first runs `pack_inputs`: the quantized inputs go into the matrix unit's layout in global scratch (per tile and block of 16 members, per sub-block a 512-byte B operand `[k / 4][member][4]` and the 16 members' float scales; unused members zero; `in_idx` is applied here), 55-100 us at n = 2048. Two kernel families then share the epilogue:
  - **fused** (`mm_quant`): the sub-group's lanes decode their rows of KB = 4 sub-blocks into int8 in sub-group-private local memory (no work-group barriers), A is loaded from there, B by 2D block loads from the packed inputs.
  - **pre** (`decode_weights` + `mm_pre`): a pass decodes every weight to int8 (`a[group][row][k]`) plus scales (`[group][row / 8][sub-block][row % 8]`, float wd and int scales, 0.55-0.65 ms for attn_qkv: it is memory bound), then `mm_pre` runs with no local memory and no barriers, A and B both by 2D block loads. The whole-tile path (`pre_step<..., GUARD = false>`) has no per-block liveness test; partial tiles take the guarded copy.
  - F32 (`mm_f32`): a register-tiled SIMT kernel (64 rows x 64 members, 256 threads, 4x4 outputs a thread, K step 16 through local memory, fma order); `mm_f32_thin` for at most 8 rows (the shared-expert gate has 1): a sub-group takes a member and 8 rows, lanes stride over K, sub-group reduction. `joint_matrix` has no exact fp32 shape here; fp16 and bf16 are not exact.
  - Output: one 32-byte vector store of the 8 rows a lane holds (`store8`, scalar fallback when unaligned or at the row tail). Replacing the 8 scalar stores by it took `ffn_down_shexp` (2048 rows, K = 512) from 1,364 to 594 us and attn_qkv from 7.7 to 5.4 ms.
  - Dispatch (`mm_pick`): `pre` (2x2 tiles, 4x2 sub-groups) once a weight matrix serves enough members, else `fused` (1x4 tiles, 4x2 sub-groups). Members a matrix (dense: n; experts: members / groups): Q8_0 384 when the matrix is over 4 MiB else 128, IQ3_S, IQ4_XS and Q6_K 64, from the crossovers in `logs/` (`pre` pays the decode pass, `fused` decodes again for every 64 members: attn_qkv n = 256 fused 1,039 us vs pre 1,286, n = 512 pre 1,852; IQ3_S expert gate n = 64 pre 82 vs fused 99; Q6_K output n = 97 pre 737 vs fused 1,056).
  - Threshold against `sk_mv`: n = 1 mv 178 us vs batch 245 (attn_qkv, fused), n = 2 350 vs 305, n = 4 753 vs 260; ssm_out n = 2 108 vs 114, n = 4 214 vs 107: `SK_MM_MIN_N` = 3 (`logs/` small-n timing, `TIME small` lines).
- **Configurations tried** (attn_qkv, 8192 x 2048, n = 2048, back-to-back us and TOPS = 2 rows n cols / time; `logs/explore-*`, `explore-t1-first-fused-configs.log`, `sycl_time_*.err`; spill = bytes of scratch in the IGC dump, `igc-summary.txt`). Tile TM x TN is accumulator tiles of 8 rows x 16 members a sub-group, wgRxC the sub-groups a work-group.
  | design | us | TOPS | spill |
  |---|---|---|---|
  | fused 1x4 wg4x2 / wg8x1 | 9,340 / 10,750 | 7.4 / 6.4 | 0 |
  | fused 2x2 wg4x2 | 15,290 | 4.5 | 0 |
  | fused 2x4 wg4x1 | 11,270 (final build) / 107,800 (an earlier build) | 6.1 / 0.64 | 384 |
  | fused 4x2 wg4x1, wg2x2 | 101,400 / 98,800 | 0.68 / 0.70 | about 5,000 |
  | fused 2x4, 256 GRF | 11,130 | 6.2 | 0 |
  | fused 1x4, B staged in local memory by the work-group (wg8x1, 4x1, 16x1; 2x4, 2x2) | 13,700 / 15,100 / 10,800; 80,900 / 90,200 | 5.0 / 4.5 / 6.4; 0.85 / 0.76 | spills for 2x4, 2x2 |
  | fused 1x4, next stage's B prefetched (`joint_matrix_prefetch`) | 12,100 | 5.7 | 0 |
  | pre 2x2 wg4x2 (scalar stores) | 7,730 | 8.9 | 0 |
  | pre 2x2 unroll 2 / 4 / 8 | 7,720 / 7,720 / 7,650 | 8.9 / 8.9 / 9.0 | 0 |
  | pre 4x2 wg4x1 / wg2x2 | 8,290 / 8,150 | 8.3 / 8.4 | 256 (Q8_0) |
  | pre 2x4 wg4x1 | 54,600 | 1.3 | 2,200 |
  | pre 1x4 wg8x1 | 8,780 | 7.8 | 0 |
  | pre 2x2 wg4x2, vector stores (final) | 5,381 | 12.8 | 0 |
  Diagnostics on the fused 1x4 kernel (same log): no decode 8,300 us, no scaling 10,230, neither 7,900, neither and the B block always the same (cached) 5,330 (12.9 TOPS): the decode and the scaling are not the limit; the data path and the output store are. The plain int8 GEMM of SY1 itself gives 10.8 TOPS at 2048^3 and 19.7 at 4096^3 on this host today (`bench sel`), so K = 2048 shapes are limited to about that by the matrix unit's feed, not by this design. Spills are the one thing that ruins a configuration (0.6-1.3 TOPS): the tiles that run at 8-13 TOPS have none.
- **Spills** (`igc-summary.txt`: `NEO_CACHE_PERSISTENT=0 IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=dir`, then `tools/sycl/igc_summary.sh dir mm_`; the L0 driver's compile cache must be off or nothing is dumped). The defaults (`pre` 2x2, `fused` 1x4, F32 kernels, pack, decode) are `spill=0` at 128 GRF for every type. Spilling configurations kept in the tables for the record: `pre` 2x4 (2,176-2,240, Q6_K 256) and 4x2 (Q8_0 256, Q6_K 2,304), `fused` 2x4 (Q8_0 384, Q6_K 3,520). 256 GRF removes the spills but not the loss (6.2 TOPS).
- **Tests** (`tests/test_sycl_kernels.cpp`, ctest `sycl_kernels`, 927 checks, about 2.7 s). Dense n = 1, 13, 64, 97, 512, 2048 on every dense case of `gpu.c:1393-1401` and the experts' dense cases, every configuration of the type and `sk_mm`; routed-expert tiles (experts {5, 17, 60, 101}, members {1, 40, 7, 70}, 97 inputs, `in_idx = (mb * 7 + 3) % 97`, `out_idx = (mb * 5 + 1) % total`, NaN-filled output, guard rows after it that must stay NaN) for layers 0, 34, 39, gate and down, and the same with members {130, 70, 64, 9} (the other `mm_pick` branch); both through `sk_mm_experts` and every configuration. The CPU reference is `quant_dot_for` on the CPU-quantized inputs, all inputs up to n = 128, else the first and last 16; quantized inputs are checked equal (all n rows). Tolerance max diff / max value <= 1e-5; the largest seen is 2.1e-6 (F32) and 8.6e-7 (quantized). `SYCL_CHECK_TIME=1` adds n = 2, 4, 8, 16, 32, 128, 256 and the timings (single dispatch with a wait, and 12 dispatches back to back in the queue, wall clock). Fail-first: the final test source against a kernel that returns before launching anything (`mutation-logs/STUB.log`): 742 FAIL lines, exit 1, first `q8_0 attn_qkv, layer 0 [pre 1x4 wg8x1] n=1 ... inf FAIL` (a harness failure, the build succeeds). Note: the harness and the kernels were written in the same pass and run together; the stub run is the recorded fail-first.
- **Mutations** (`tools/sycl/y2_mutate.py`; patches of `kernels.cpp` applied to a copy in the evidence directory, built in a disposable tree, log kept, copy deleted; all against the final harness, exit 1):
  | mutation | result (first FAIL line, `mutation-logs/Xn.log`) |
  |---|---|
  | X1 s32 of two sub-blocks summed before the scale | 432 FAIL, `q8_0 attn_qkv [pre 1x4 wg8x1] n=1`, 0.69 |
  | X2 Q6_K high half scaled by the low scale | 195 FAIL, `q6_k output [pre 1x4 wg8x1] n=1`, 0.88 |
  | X3 row scales applied to the wrong rows (`Ds[7 - e]`) | 691 FAIL, `q8_0 attn_qkv [pre 1x4 wg8x1] n=1`, 0.84 |
  | X4 last K step skipped | 658 FAIL, `q8_0 attn_qkv [pre 1x4 wg8x1] n=1`, 0.076 |
  | X5 expert tile writes members beyond its count | 108 FAIL, `experts gate type 21, layer 0 [sk_mm_experts] n=118`, guard rows written (5,120 values) |
  | X6 `out_idx` ignored | 108 FAIL, same case, 1.43 |
  | X7 `in_idx` ignored in the B packing | 108 FAIL, same case, inf (NaN output) |
  | X8 A loaded column-major for IQ3_S | 90 FAIL, `expert gate type 21, layer 0 [pre 1x4 wg8x1] n=1`, 2.2 (built and ran) |
  X3 is a row-scale permutation, not a literal swap of the row and input scale roles (they have different shapes). Correction (round 2): X1, X3 and X8 patch the `pre` family only; X4 patched both families (its diff also changes `mm_quant`'s `nsb` line); X2, X5 and X6 patch both; X7 patches the shared packing. The reviewer's mutations of the final code cover the `fused` family: F1 (X1 fused), F3 (literal role swap), F4 (X4 fused only), F7 (B operand of tile 0's blocks), F8 (A of IQ3_S column-major), P3 (literal swap in `mm_pre`), P5 (scale records of the wrong 8-row block), P6 (`mm_pre` whole-tile path skips its last B block): all killed (`docs/roadmap/sycl-evidence/Y2/review/mutations/`). Round 2 re-runs X1-X9 on the final code (below).
- **Speed** (`speed_table.md`; three alternated runs, Vulkan `test_gpu` / SYCL `test_sycl_kernels`, medians with ranges; the Vulkan time includes one input quantization and the copy divided by the repeats, the SYCL time is pack + decode + kernel without the Y1 quantization; "us single" in `speed_table.md` includes the submission). Ratio = Vulkan / SYCL back-to-back, TOPS = 2 rows n cols / SYCL time:
  | case | n | Vulkan us | SYCL us | ratio | TOPS |
  |---|---|---|---|---|---|
  | q8_0 attn_qkv, 8192 x 2048 | 512 / 2048 | 3,220 / 12,912 | 1,881 / 5,381 | 1.71 / 2.40 | 9.1 / 12.8 |
  | q8_0 ssm_out, 2048 x 4096 | 512 / 2048 | 1,497 / 6,014 | 982 / 3,349 | 1.53 / 1.80 | 8.8 / 10.3 |
  | q8_0 ffn_down_shexp, 2048 x 512 | 512 / 2048 | 203 / 1,438 | 128 / 723 | 1.59 / 1.99 | 8.4 / 5.9 |
  | q8_0 attn_k | 512 / 2048 | 194 / 1,023 | 108 / 380 | 1.79 / 2.69 | 10.0 / 11.3 |
  | f32 router | 512 / 2048 | 2,292 / 8,885 | 364 / 1,629 | 6.30 / 5.45 | 1.5 / 1.3 |
  | f32 ssm_alpha | 512 / 2048 | 286 / 1,249 | 151 / 327 | 1.89 / 3.82 | 0.4 / 0.8 |
  | f32 shared expert gate (1 row) | 512 / 2048 | 59 / 172 | 34 / 170 | 1.73 / 1.02 | 0.06 / 0.05 |
  | q6_k output, 4099 rows | 512 / 2048 | 3,327 / 13,071 | 1,783 / 6,274 | 1.87 / 2.08 | 4.8 / 5.5 |
  | IQ3_S expert gate, layer 0 / 34 | 2048 | 1,064 / 1,119 | 476 / 531 | 2.24 / 2.11 | 9.0 / 8.1 |
  | IQ4_XS expert down, layer 0 | 2048 | 1,047 | 788 | 1.33 | 5.5 |
  | IQ4_XS expert gate, layer 39 | 2048 | 1,228 | 533 | 2.30 | 8.1 |
  | Q6_K expert down, layer 34 / 39 | 2048 | 1,767 / 1,758 | 948 / 1,011 | 1.86 / 1.74 | 4.5 / 4.3 |
  Per type at n = 2048 (sum of the cases): Q8_0 2.18x, F32 4.85x, Q6_K 2.02x, IQ3_S 2.17x, IQ4_XS 1.72x. The shapes with K = 512 (`ffn_down_shexp`, IQ4_XS and Q6_K expert down) are the slowest in TOPS (4-6); the cases `f32 shared expert gate` is one row (bandwidth bound). The timed routed-expert tile case (118 and 273 members over 4 experts, `TIME mm-experts` lines) runs at 1.5-3.4 TOPS: the tiles are few and short; Vulkan has no timing for it (scout-8). Distance from the plain GEMM: best case 12.8 TOPS (attn_qkv) is 58% of SY1's 22.1 TOPS at 4096^3 (the GEMM itself gives 10.8 at 2048^3 today) and 26-31% of oneDNN's 41-50 TOPS.
- **Prefill estimate (round 1, superseded).** Round 1 applied the dense ratios to the routed-expert classes and claimed about 658 ms saved on the quantized kernels, about 880 ms with F32. That was wrong (see Round 2: the experts run as tiles of about 41 members on average, 2-3 TOPS, where SYCL and Vulkan are about equal).
- **Y1 review fixes.** Wording in `AGENTS.md`, the `CMakeLists.txt` comment, `sycl_kernels.h`, `kernels.cpp` header: the offload flags take effect at the link and are passed at the compile for consistency, `-fp-model=precise` is required at the compile; `src/model.c` comment: expert cache pieces are locked anonymous mappings imported once, not `sycl::malloc_shared` (that comment only, no other `model.c` change).
- **Final checks** (native, `ctest-sycl.log`, `ctest-sycl-kernels-x5.log`, `ctest-host-vulkan.log`, `build-nm.log`): ctest `build-sycl` 11/11 passed (142 s); `ctest -R sycl_kernels` 5 consecutive runs passed (2.7 s each); host Vulkan `build/` ctest 14/14 passed; `nm`/`LD_DEBUG`: no symbol defined by the binary is also defined by libm/libc, `U expf@GLIBC_2.27` (also exp, logf, powf), the engine's `expf`, `logf` and `powf` bind to `/lib64/libm.so.6` (unchanged from Y0/Y1).
- **Not done / limits.** The mutations were run before the last two small edits (`SK_MM_MIN_N` 4 -> 3 and removal of an unused variable), the harness and the speed runs after the F32 thin kernel but before `SK_MM_MIN_N`; the sizes timed are unaffected. IQ4_XS expert down (K = 512) is only 1.33x faster than Vulkan at n = 2048. `joint_matrix_load_checked` was not tried (the tails are handled by zero padding in the pack and decode passes). A decode pass whose result stays resident across calls (the same weights used by gate and up share the packed input but not the weights) was not tried. Large-GRF mode and `joint_matrix_prefetch` are measured slower (above). The F32 kernels are not tiled by `mm_pick` beyond rows <= 8.

### Round 2: routed experts at the real member counts, row padding, decode cost

Evidence: `docs/roadmap/sycl-evidence/Y2/round-2/` (`counts-1314.txt`, `counts-2048.txt`, `experts-*.i32`, `logs/`, `speed_table.md`, `prefill_estimate.md`, `vulkan-copy.diff`, `igc-summary.txt`, `mutation-logs/`, `ctest-*.log`, `build-nm.log`, `exploration/`). `ADP1/online` = 1 before and after every timing run.

- **Real member counts.** `build/engine ... --tokens build/bench/long.ids --warm-tokens 1314 -n 1 -b 2048 --dump-experts` (the dump holds layers 0..38 of the prompt batch with n x 8 ids each, layer 39 one row because only the last token is needed, then the 40 rows of the generated token; the warm pass is not dumped). Top-8 of 256 experts: 1,314 x 8 / 256 = 41 members an expert on average, but very uneven. At 1,314 tokens, per layer: median 7-24 members, maximum 327-1,017, 1-60 experts with no member, 37-57 experts over 64 members, 301-339 tiles of 64 (`counts-1314.txt`). At 2,048 tokens (real8k): median 10.5-59, maximum 274-1,387, 0-48 empty experts, 382-418 tiles (`counts-2048.txt`). Round 1's "about 82 members an expert" was wrong.
- **Representative layer 18.** 217 experts present, 311 tiles, median 14.5 members, 39 empty experts: its tile count (311) is the median of the 39 layers' (301-339), its empty-expert count is the median, and it is a layer with IQ3_S gate and up and IQ4_XS down like 37 of the 39 (layers 34 and 38 have Q6_K down).
- **Harness.** `check_layer` (tests/test_sycl_kernels.cpp, in ctest through `SYCL_LAYER_DUMP`, +0.6 s): the members of the layer's present experts as the handoff builds them (sorted by expert, tokens ascending, `in_idx` the token for gate and up and the id slot for down, `out_idx` the id slot), `build_tiles`, the layer's real gate, up and down tensors for all 217 experts (`ec_acquire`), `sk_mm_experts` and every configuration, checked against the CPU on a sample (each expert's first and last member and every 61st, all rows), quantized inputs equal, every member written (no NaN). `SYCL_CHECK_TIME=1` times every configuration; `SYCL_LAYER_ALL=1` times `sk_mm_experts` on the 39 layers.
- **Vulkan on the same work.** A disposable copy of the tree (`vulkan-copy.diff`, `src/gpu.c` itself unchanged) with `layer_time`: the same members and tiles through `mx`/`mt` as `record_b` dispatches them (one quantization and four indirect dispatches in a command buffer, the quantization-only buffer subtracted), on the whole layer (no subset needed). It is not CPU-checked (the kernels are the ones `gpu_kernels` checks).
- **Layer 18 (1,314 tokens), gate / up / down us.** Vulkan 6,199 / 7,123 / 8,827 (22,148 total). SYCL round 1 `fused 1x4 wg4x2`: about 10,100 / 10,200 / 9,250 (29,500: 33% slower); `pre` configurations 14,400-15,500 / 14,700-15,600 / 15,400-17,100 (the decode pass alone is about 9 ms: 217 experts x 1 MiB decoded). After tuning (below): 6,000-6,500 / 6,100-6,500 / 7,000-7,500, 19,100-20,100 total.
- **What limits the tile path** (attn_qkv-style toggles on layer 18 gate, `logs/` and `exploration/kernels-exploration-r2.cpp`): the pack pass is 0.55 ms; without the decode the fused kernel took 6.4 of 10 ms, without decode and scaling 5.7, with additionally the B operand always the same block (cached) 1.4 ms. So about 4 ms of the 10 are the B loads, issued one block at a time and used at once, and 3.6 ms the decode. Tried: lane-to-row mapping (`rowwise`, no change for IQ3_S/IQ4_XS, 2x better for Q6_K), K stage 2/4/8/16 (4 best), B staged in local memory by the work-group (9.5-12.7 ms: no gain), unrolled stage loop (no change), tiles 2x2 (17 ms) and 2x4 (12 ms, spills), 4x1/8x1 and TN = 1 (do not compile: `__spirv_AccessChain`), work-group shapes (1x1 21 ms, 2x1 12, 4x2 10, 8x1 8.9, 16x1 8.8). What helped: issuing all live blocks' B loads and scales of a sub-block before using any (10.1 -> 9.4 ms; with a 16-sub-group work-group 6.6-7.0), and `joint_matrix_prefetch` of the next stage's blocks (6.4). Last, skipping the pack of blocks with no member (-0.3 ms for gate).
- **Configurations tried for 1-200 members a matrix** (dense and layer cases, `logs/sycl_time_*.err` `TIME small` lines and `sycl-layer-*.err`): `fused` 1x4 kb4 wg4x2 (dense default), 1x4 kb4 wg16x1, 1x4 kb4 wg16x1 + prefetch, 1x4 kb2 wg16x1 + prefetch, 1x4 kb4 wg16x1 + prefetch + row-wise decode, 2x2 kb4 wg4x2, 2x4 kb4 wg4x1 (spills 5,800-9,500 bytes now: the early B loads need registers), `pre` 1x4, 2x2, 2x2 unroll 4, 2x4 (spills), 4x2 (spills). Routed experts default: `fused 1x4 kb4 wg16x1 prefetch rowwise` (spill 0 for all types); dense `fused` stays 1x4 kb4 wg4x2 (the prefetch/16-sub-group configuration is mixed on a single big matrix: attn_qkv n = 256 922 vs 1,062 us, attn_k n = 256 105 vs 66, ffn_down_shexp n = 256 148 vs 73; noisy single runs).
- **`mm_pick` after tuning.** Dense: unchanged (Q8_0 `pre` from 384 members for a matrix over 4 MiB else 128, IQ3_S, IQ4_XS and Q6_K from 64; `fused` 1x4 wg4x2 below). Routed experts: `fused` (row-wise, prefetching) unless a group averages 256 members or more (1,536 members over 4 experts: `pre` 2x2 515 us vs fused 556 for gate, 733 vs 765 for down: `pre` is picked there; unreachable at `-b 2048`, where the mean is 64) and only when the table is compact. `groups` in `sk_mm_experts` is `max(group) + 1` = the table length; the handoff's table holds present experts only, so it is the number of experts present (217 on layer 18). `pre` decodes groups 0..max(group), reading `table[g]` for every one, so `sk_mm_experts` now counts the distinct groups in the tiles and does not pick `pre` when the table is not compact (a gap would be an unreferenced, possibly invalid entry); `sk_mm_experts_variant` with a `pre` configuration still requires a compact table (header comment).
- **Layer sums (1,314 tokens, 39 layers, gate + up + down): superseded by Round 3, which reports them by GPU clock state.** Round 2 gave a mixed median (SYCL 841 ms, 66 ms saved); the spread was PL1 throttling, not noise: SYCL 758-763 ms at the full 1,950 MHz clock, 918-928 ms throttled; Vulkan about 900-913 ms in both. Scout-8's classes (mx_iq3_s 524-535 + mx_iq4_xs 323-325 + mt_q6_k 24-26 = 871-886 ms) match Vulkan within 3%. At 2,048 tokens (one run each, clock not recorded): Vulkan 1,194 ms, SYCL 1,097 ms.
- **Prefill estimate, redone (round 2, superseded by Round 3's range).** Routed experts measured at a mixed clock, dense classes estimated from the dense ratios (Q8_0 ratio 0.516 at 1,314, 268 ms saved; F32 ratio 0.215, 219 ms saved); the 487 tok/s figure was a central value of the two clock states.
- **Row padding (review medium 2).** `decode_weights` padded rows to 8, `mm_pre` row groups are `8 * TM` (16 for 2x2, 32 for 4x2): the last row group read A rows and scale records past the decoded region (4099 rows: rows_pad 4104, reads up to 4127), hidden by `scratch()`'s 25% slack. Now `pre_rows_pad` pads rows (A and scale records) to 32, used at all three sites; `scratch()` allocates exactly what is asked; `mm_run` dies when the chosen configuration's last row group (`MmVariant::rr`) exceeds the decoded rows; the scale arrays `lopre`/`hipre` are only allocated for the types that use them. Harness: `q6_k output, first 8 / 4101 / 4120 rows` (4099 already) at n = 97 and 512 under every configuration, after `sk_mm_reset_scratch()` so the call allocates exactly. Mutation X9 (pad restored to 8): the process dies at `q6_k output, first 4099 rows [pre 2x2 wg4x2]` with "configuration 'pre 2x2 wg4x2' reads rows up to 4112 of 4104 decoded rows" (`mutation-logs/X9.log`).
- **Mutations on the final code** (`tools/sycl/y2_mutate.py`; each log starts with the sha256 of the mutated `kernels.cpp`, of `tests/test_sycl_kernels.cpp` and of the unmutated `kernels.cpp`): X1 474 FAIL lines, X2 361, X3 1,110, X4 1,072 (all first at `[pre 1x4 wg8x1] n=1` of `q8_0 attn_qkv` or `q6_k output`), X5 159 (`experts gate type 21, layer 0 [sk_mm_experts]`, guard rows written), X6 185, X7 182 (same case), X8 94 (`expert gate type 21, layer 0 [pre 1x4 wg8x1] n=1`), X9 dies at the assertion, stub fail-first 1,161 FAIL lines; each exits 1. Still only the `pre` family for X1, X3, X8, as in round 1 (the reviewer's F-mutations cover `fused`).
- **Decode cost** (final code, `logs/decode-cost-q8.txt`: `SK_MM_NOKERNEL=1` runs only the pack and decode passes; three runs, `TIME mm` back-to-back): `decode_weights` + pack is 600-605 us at n = 512 and 650-670 us at n = 2048 for attn_qkv (the pack alone 10-60 us): 33% of the 1,804 us at n = 512 and 12% of 5,381 at n = 2048 (re-timed table); Q6_K output (4099 rows) 398 us at n = 512 and 500 at n = 2048: 23% of 1,741 and 8% of 6,388. The reviewer measured 645 of 5,438 / 584 of 1,881 / 491 of 6,408 us on an instrumented copy: consistent.
- **Scratch of the `pre` path** (for Y4). Per call, `malloc_device` memory, grown and never shrunk: decoded int8 `groups x rows_pad x n_in` bytes; scale records `groups x rows_pad x (n_in / 32)` x 4 B for `wdpre`, the same again for `lopre` (not Q8_0) and for `hipre` (Q6_K only); plus the packed inputs `n_tiles x 4 x (n_in / 32) x 512 B` (x2 for Q6_K `pre`) and their scales `n_tiles x 4 x (n_in / 32) x 64 B`. For a 256-expert table: gate or up (512 rows x 2048): 256 MiB + 32 MiB + 32 MiB (IQ3_S/IQ4_XS) = 320 MiB; down (2048 rows x 512): 256 + 32 + 32 = 320 MiB (Q6_K down +32 = 352 MiB). The governor does not see it. After the tuning, routed experts take the `fused` path at every batch the engine runs (`-b 2048` gives a mean of 64 members an expert, the `pre` threshold is 256), whose scratch is the packed inputs only (layer 18 gate: 311 tiles x 4 x 64 x 512 B = 38 MiB + 5 MiB of scales). So the 320 MiB is reachable only by a call with 256 or more members an expert; I left it as a Y4 item (count the scratch in the governor's process memory, or keep experts off `pre` and bound the dense `pre` scratch, which is one matrix: 17 MiB for attn_qkv).
- **Speed table re-timed** (`speed_table.md`, three alternated runs; dense rows changed only by the packing skip and noise): per type at n = 2048 Q8_0 2.13x, F32 4.90x, Q6_K 1.98x, IQ3_S 2.10x, IQ4_XS 1.68x (round 1: 2.18, 4.85, 2.02, 2.17, 1.72); every row of the table was re-timed.
- **Final checks** (native; `ctest-sycl.log` 11/11 passed, 151 s; `ctest-sycl-kernels-x5.log` 5 consecutive passes, 4.5 s each; `ctest-host-vulkan.log` 14/14; `build-nm.log`: no symbol defined by the binary is also defined by libm/libc, `U expf@GLIBC_2.27` (also exp, logf, powf), the engine's `expf`, `logf`, `powf` bind to `/lib64/libm.so.6`; `igc-summary.txt`: the defaults `pre` 2x2, `fused` 1x4 wg4x2, `fused` 1x4 wg16x1 prefetch (row-wise or not) and the F32 kernels are `spill=0`; spilling configurations kept in the tables: `pre` 2x4 and 4x2, `fused` 2x4).
- **Limits (round 2).** The Vulkan copy does not CPU-check its results. Layers 0..38 only (layer 39 sees one token). Dense `pre` mutations for X1, X3, X8 only. Not tried: persistent decoded weights, `joint_matrix_load_checked`, sub-block interleaving of the decode with the matrix steps inside the fused kernel. (The "SYCL spread inside the saving" limit of round 2 is explained in Round 3.)

### Round 3: results by GPU clock state, expert configurations, the Vulkan copy, prefetch bound, fixture

Evidence: `docs/roadmap/sycl-evidence/Y2/round-3/` (`timing/` raw samples and stamped stderr of every run, `clock_summary.md`, `clock_runs.txt`, `logs/`, `igc-summary.txt`, `mutation-logs/`, `mutations/`, `vulkan-copy.diff`, `ctest-*.log`). Tools: `tools/sycl/y2_clock_timing.py`, `tools/sycl/cut_layer.py`.

- **Cause of the spread: GPU PL1 throttling.** The sampler (`y2_clock_timing.py`; 20 ms, read only: `/sys/class/drm/card1/device/tile0/gt0/freq0/act_freq`, `cur_freq`, `throttle/reasons`, and `/sys/class/power_supply/ADP1/online`; `card1` is the xe device on this host, `ls /sys/class/drm/*/device/tile0/gt0/freq0/` lists only it; `max_freq` 1950) stamps every sample and every stderr line of every run with `time.monotonic()`; a layer's interval is between the stamps of its and the previous layer's `layer-sum` line, and only samples with `act_freq` >= 1000 count (idle reads 0). A layer is **full** when the median busy `act_freq` is 1,950 MHz, **throttled** when it is below 1,700 and `throttle/reasons` showed `pl1`, else **mixed**. AC stayed 1 before and after every session; the reviewer saw single 0 samples in 54,000.
- **Layer sums by clock state** (1,314 tokens, layers 0..38, gate + up + down, the expert default; 4 sessions A-D, 12-13 alternated runs each: `clock_runs.txt`, `clock_summary.md`):
  | backend | state | runs / layers | sum |
  |---|---|---|---|
  | SYCL | full | 7 whole runs (398 layers) | 762, 762, 763, 763, 763, 765, 767 ms (mean layer 19.6 ms) |
  | SYCL | throttled | 4 runs with 29-38 of 39 layers throttled (153 layers in all) | 919, 921, 902 and 894 ms in total; mean throttled layer 23.7 ms -> 925 ms (x 1.21 on the full clock, = 1,950 / 1,600 MHz) |
  | Vulkan copy | full | 15 runs, 35-39 full layers each | 899-914 ms (mean layer 23.1 ms -> 901 ms) |
  | Vulkan copy | throttled | did not occur (3 layers in 585, 23.3 ms each) | - |
  | Vulkan copy | mixed | 32 layers | mean 25.5 ms (clock ramps after idle), no whole run |
  SYCL saves about **138 ms (15%) at full clock** (763 vs 901) and is about **24 ms (3%) slower under PL1** (925 vs 901). Throttling started after about 3-5 minutes of sustained GPU work and ended after the GPU rested; no host setting was changed. Vulkan's 35-second runs may have been too short to throttle; the reviewer saw its clock vary between 1,500 and 1,950 MHz with the time unchanged (899-913 ms), which I did not re-measure.
- **Why the SYCL kernel is clock-sensitive and Vulkan's is not** (what was measured). The SYCL layer time scales with the clock (x 1.21 for 1,950 -> 1,600 MHz), so the fused expert kernel is bound by issue/latency inside the GPU core clock; Vulkan's `mx`/`mt` is not, so it is bound by something outside it (memory, L2 or fabric bandwidth, or a latency that does not scale). Instruction count does not explain it: IGC's default expert kernel (`mm_quant` MAP 1, PF 1, 16 sub-groups) is 2,653 / 2,831 / 2,840 instructions (IQ3_S / IQ4_XS / Q6_K), spill 0, 16 `dpas` a stage; Mesa's `INTEL_DEBUG=cs` (`logs/vk-intel-debug-cs-shaders.txt`, unnamed shaders, so which one is `mx_iq3_s` is not certain) lists SIMD16 shaders of 1,328-5,073 instructions, the likely `mx_*` ones 3,083-4,832, spill 0 (one 3,824-instruction shader has 174:317 spills:fills, probably a `mt_*`), all at 128 GRF. So the SYCL kernel has fewer instructions and still more core-clock-bound time; the next-stage prefetch is not the cause (PF off was slower at the full clock and the same throttled, below). I did not find a smaller cause.
- **Energy.** `/sys/class/powercap/intel-rapl*/energy_uj` is `Permesso negato` for a normal user and the xe device has no `hwmon` directory (`/sys/class/drm/card1/device/hwmon*` does not exist; no hwmon entry has an `energy*_input`), so energy per sum was not measured. No sudo was tried.
- **Lower-power configurations of the fused expert kernel** (sums = whole-run totals at full clock, and the mean throttled layer x 39; `clock_summary.md`; the number is the variant index of `SYCL_LAYER_VARIANT`, forced for gate, up and down):
  | configuration | full clock | throttled (PL1) |
  |---|---|---|
  | **default** 16 sub-groups, KB 4, prefetch, row-wise (9) | 763 ms | 925 ms |
  | PF off, 16 sub-groups, row-wise (15) | 819 | 941 |
  | 16 sub-groups, prefetch, decode by consecutive rows = MAP 0 (7) | 817 | 979 |
  | KB 2, 16 sub-groups, prefetch, row-wise (14) | 850 (x 39 of 4 layers) | 985 |
  | 8 sub-groups, prefetch, row-wise (12) | 1,010 | not seen |
  | 4 sub-groups, prefetch, row-wise (13) | 1,153 | not seen |
  | the dense default `fused` 1x4 wg4x2 (5) | 1,161 (1 layer) | 1,333 |
  Every alternative loses at the full clock (+7% to +50%) and none gains when throttled (the closest, PF off, is 941 vs 925), so the **expert default stays** the 16-sub-group prefetching row-wise configuration (spill 0 for all types, `igc-summary.txt`). Spilling configurations in the tables (kept for the record): `pre` 2x4 and 4x2, `fused` 2x4.
- **Prefill estimate by clock** (`prefill_estimate.md` logic, numbers redone; Vulkan classes from scout-8): routed experts, measured: full clock SYCL 763 vs Vulkan 901 ms (138 ms saved), throttled 925 vs 901 (24 ms lost). Dense Q8_0 + F32, estimated from the dense ratios as in round 2: 268 + 219 = 488 ms saved at the full clock (the dense speed table was not clock-tagged); throttled, the dense SYCL time (287 + 60 = 347 ms) scaled by the inferred 1.21 (not measured) gives 420 ms, 414 ms saved. Totals of the 3,250 ms prompt: **full clock about 626 ms saved, 2.62 s, about 500 tok/s; throttled about 390 ms saved, 2.86 s, about 460 tok/s**; 487 tok/s is only a central figure between them. Nothing else changed in these numbers (no Y1 quantization, other kernels, handoff).
- **The Vulkan copy** (`vulkan-copy.diff`, `logs/vulkan-copy-nmax128.err`): binary `build/y2/vk-tree/build/test_gpu` built from a copy of the tree with `src/gpu.c` replaced by `gpu.c` plus `layer_time`; command `GPU_CHECK_NMAX=2048 GPU_LAYER_DUMP=<experts-1314.i32 of 39 layers> build/y2/vk-tree/build/test_gpu models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (`GPU_LAYER_N` defaults to 1,314, `GPU_LAYER_IL` for one layer); it prints `gpu 0.71 GiB activations and scratch, 2048 tokens per attention dispatch`. Round 2's runs used `GPU_CHECK_NMAX=3072`, which prints `1.06 GiB ... 3072 tokens`: that is why the scratch lines differ (the activations scale with `n_ubatch`); the timing is the same (903-912 vs 899-913 ms). With the default `GPU_CHECK_NMAX` (128; `tests/test_gpu.c`) the buffers are **too small, not only slow**: the quantized inputs of a layer's gate (1,314 x 2,048 = 2.69 MB) overrun `qbig` (`n_ubatch * 8192` = 1.05 MB), and the reviewer's 1,555-1,572 ms is a corrupt/slow run; the layer needs `n_ubatch * 8192 >= n_inputs * n_in` (`n_ubatch >= 657` for the down matrices of 1,314 tokens). The copy now dies with a message when it is too small (checked: NMAX 128 exits 1 with it). The copy was deleted after the runs; the diff and logs are the record.
- **Row-pad comments** (`kernels.cpp`, `MmArgs.apre` and `decode_weights`) now say 32 (`PRE_ROWS`).
- **Prefetch bound.** The fused kernel prefetches only a whole next stage (`sb0 + 2 * KB <= subs`; `joint_matrix_prefetch<KB * 8, 64>` has a constant row count), so nothing past the block is addressed when `subs % KB != 0`. Harness case `q8_0 experts, n_in 2112 (66 sub-blocks)` through `sk_mm_experts` and every configuration the variant API exposes (including the PF ones with KB 4 and KB 2): exact against the CPU. A prefetch has no visible result: the bound is shown by reading the guard; no mutation is expected to kill it, and none was run.
- **Fixture.** `tests/data/experts-l18-1314.i32` (layer 18 of the 1,314-token dump, 1,314 x 8 int32 = 42,048 bytes), cut with `python3 tools/sycl/cut_layer.py <dump> 1314 18 tests/data/experts-l18-1314.i32` (the dump: `build/engine -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tokens build/bench/long.ids --warm-tokens 1314 -n 1 --temp 0 -c 131072 -b 2048 --cache-mib 8192 --dump-experts dump.i32`). ctest sets `SYCL_LAYER_DUMP` to it; a missing or short file is a FAIL (`logs/ctest-fixture-missing.log`: `layer case FAIL: cannot open ...`, exit 8; `logs/ctest-fixture-present.log`: passes). Fail-first: the round-2 binary with a missing dump passes silently (`logs/failfirst-missing-fixture-round2.*`: `layer case skipped`, PASS, exit 0). `SYCL_LAYER_DUMP` may also name a full 39-layer dump (`SYCL_LAYER_IL`, `SYCL_LAYER_ALL=1`, opt-in, outside ctest).
- **Mutations on the final files** (kernels.cpp sha256 `3a3169b2...`, test sha256 `f190c945...`, in every log): `tools/sycl/y2_mutate.py` X1-X9 and STUB, exit 1 each (X1 479 FAIL lines, X2 473, X3 1,471, X4 1,433, X5 224, X6 258, X7 255, X8 94, X9 dies at the `reads rows up to 4112 of 4104` assertion, STUB 1,522); the reviewer's R1-R4 (`rev_mutate_r3.py`: paths adapted to round 3 and the fixture, the mutation sites unchanged because the expert default is still MAP 1 / PF 1) fail 207 / 342 / 82 / 452 lines, each including 6 `layer 18` real-count lines.
- **Checks.** `ctest-sycl.log` 11/11 (140 s), `ctest-sycl-kernels-x3.log` 3 passes (4.9 s), `ctest-host-vulkan.log` 14/14. The link did not change: no nm/LD_DEBUG re-run.
- **Limits.** Throttled Vulkan layers were not observed. The dense speed table is not clock-tagged; the throttled dense scaling (1.21) is inferred, not measured. Which clock state a real engine prefill runs in is unknown (no engine-level SYCL prompt run yet).

## SYCL Y3a: rmsnorm, elementwise, conv, DeltaNet, rope, routing, combine

All non-attention, non-matrix kernels of the Vulkan pipeline as SYCL kernels (`src/sycl/kernels_misc.cpp`, interface in `sycl_kernels.h`, shared in-order queue `sk_queue()` from `kernels.cpp`), each with a kernel-level check against the CPU in `tests/test_sycl_kernels.cpp` (`check_y3a`; Vulkan had these only end to end). Evidence: `docs/roadmap/sycl-evidence/Y3a/round-1/` (`logs/`, `clock/`, `mutation-logs/`, `fail-first/`). Run natively on the host (Arc 140V, ADP1/online 1 in every run; one measurement with AC 0 is discarded by the script). Nothing in `src/gpu.c` uses these yet (Y4 integrates them).

### Kernels, layouts, fusions
Every kernel has several layouts (`*_variant(v)`, all tested against the CPU); the plain call uses the fastest measured. Times: harness medians at the engine's real shapes, n = 1,314 tokens, full clock (1,950 MHz) unless noted; `clock/sycl-table-s1s2.md` has every row (two sessions, three clock classes; only `full` and short-kernel `mixed` intervals occurred, no `throttled`, see Not measured).
- **rmsnorm** (`sk_rmsnorm`; D = 2,048 rows, q/k heads of 256, L2 rows of 128, gated rows of 128). Layouts: wg256 (Vulkan's work-group a row, compensated sum), wg128 float4, wg64 float4, wg128, sg16 row (a sub-group a row, no barrier), sg16 row float4, and wg256 plain float (the Vulkan sum). Rows of 2,048: wg128 float4 0.22-0.24 ms (n=1314; the default), wg256 0.28-0.30, sg16 0.30; rows of 256 or fewer: sg16 q_norm 0.44-0.45 ms vs wg256 1.85 (4x), gated 0.63 vs 3.9 (6x), L2 0.43 vs 3.6; the default picks sg16 for n <= 256. Post norm with residual 0.46 ms. wg256 plain float is as fast as wg256 compensated (the arithmetic is free next to the memory traffic, about 90-115 GB/s here). `sk_rmsnorm_quant` fuses the Q8_0 / Q8_K quantization of the rows (row through local memory; Q8_0 a thread a block with a padded row buffer): attn norm + Q8_0 0.38 ms vs 0.48 for norm + `sk_quant_q8_0`, + Q8_K 0.36 vs 0.39, post norm + Q8_0 0.53 vs 0.70, + Q8_K 0.50 vs 0.62. `mul_silu` makes the gated norm multiply by silu(z) on the fly (exact polynomial): 0.69 ms, and the 30 per-prompt `ew` op 4 passes over z (0.45 ms each) disappear.
- **ew** (`sk_ew` ops 0-4): 1 value a thread vs 4 values a thread (default): routed hidden (op 1, 5.4 M values) 0.62 ms vs 0.67, shared hidden 0.03-0.04 ms. `sk_ew_ssm` (ops 2, 3, 4 of a DeltaNet layer in one launch, 3 launches -> 1). `sk_ew_quant` (op 0 or 1 fused with Q8_0/Q8_K quantization, `hid` is never written): routed hidden + Q8_K 0.51 ms vs 0.65 (ew) + 0.31 (`sk_quant`) = 0.95; attention gate + Q8_0 0.93 ms vs 0.63 + 0.54 = 1.18; shared hidden + Q8_0 0.054 vs 0.093.
- **conv** (`sk_conv`, K = 4): thread a value + separate L2 norm (1.59 ms conv + 2.0 ms with L2), head tile of 8 tokens (default) 0.91-0.94 ms for conv + silu + the q/k L2 norm in registers (sub-group owns the 128 channels of a head, slides the window over 8 tokens), head tile 32: 0.99-1.05. The conv state is written by a second tiny kernel after all reads.
- **gdn** (`sk_gdn`, n = 1 and any n): see the table below; default `sg16 4 rows x4 contiguous`: 5.9-6.1 ms a layer at n = 1,314 (4.5 us a token), 16-17 us at n = 1.
- **rope** (`sk_rope`, q in place, k and v to the F16 cache): work-group a token 0.196 ms, flat grid (default) 0.195 ms at 1,314. **route** (`sk_route`): work-group a token (route.comp) 0.34 ms vs a sub-group a token with 16 experts a lane and a compensated sum (default) 0.032 ms (10x). **combine** (`sk_combine`): scalar 1.19-1.21 ms, float4 1.20-1.21 (default): bound by the 86 MB of expert outputs it reads.

**gdn layouts at n = 1,314** (ms a layer, full clock, 8 runs each; `clock/sycl-table-s1s2.md`, `logs/gdn-first-layouts.log`): Vulkan's `gdn.comp` port (work-group of 128, 16 rows) 23.8; Vulkan's `gdn2.comp` design (sub-group of 16, 8 rows, strided columns, 4 sub-groups) 60.8; 4 rows x 8 sub-groups contiguous columns 6.22; **4 rows x 4 sub-groups contiguous 5.89-6.10 (default)**; 4 rows x 2 sub-groups 5.81; 4 x 16 6.34; with the next token's loads and decay issued early ("pipelined") 6.37; manual xor butterfly instead of `reduce_over_group` 6.39; both 6.81; 2 rows x 8 sub-groups 10.5. First round (`logs/gdn-first-layouts.log`): 8 rows a sub-group with contiguous columns 330 ms and 16 rows 267 ms at n = 1,314 (412-522 ms at 2,048; register pressure), 4 rows with strided columns 63 (IGC reported `spill=576` and the layout was removed). The 4-row contiguous layouts are within 10% of each other (run-to-run noise is about that). The Vulkan figure is 13.1 ms a layer (gdn2, `clock/vk-profile-s1.txt`).

### Exactness (what the tests require)
- **rmsnorm**: the sum of squares is a compensated float sum (error-free `two_sum` per lane, sub-group butterfly, local-memory merge): the scale `1 / sqrt(sum / n + eps)` is within 1 ulp of the CPU's double-sum one by construction (the compensated float sum and the double sum each carry their own rounding error, order 2^-42..2^-47 relative, so when the exact sum lies that close to a float rounding boundary the scales differ by 1 ulp). **Measured bit-exact on the tested shapes**: every output of every compensated layout equals the CPU's (6 shapes x 5-6 batch sizes x 6 layouts, 0 differing floats on those fixed seeded inputs, which the test pins as a measurement, mutation NV1 fails it) and so do the fused quantized bytes and scales (compared with the CPU quantization of the device norm output). Real data, round 2: 51,246 rows (the outputs of layers 0-38 of the 1,314-token prompt from a CPU `--dump-layers` run, each through the default layout with the next layer's `attn_norm`): 0 rows with a differing output, so 0 rows with a differing scale, largest output difference 0 ulp (also 0 without weights). The `wg256 plain float` layout (the Vulkan sum order) measured the float-vs-double bound: up to 1.6e-7 max diff / max value, 25-30% of outputs one ulp off; tested at 1e-5.
- **ew**: op 1 and 4 (`exp_poly` port) bit-exact with `vec_silu` on its vector part (values below n - n % 8; its tail uses `expf`); ops 0, 2, 3 and the DeltaNet gamma/beta (`exp_acc` port): max diff / max value <= 1.3e-7 (bound 5e-7), and per element for the two sigmoid ops <= 2.4e-7 (bound 8e-7; `sycl::native::exp` fails it, mutation N2); gamma and the combine amplify a one-ulp exp error through softplus near 0 and through cancelling sums, so only the norm bound applies to them. Fused ew + quantization: quantized bytes equal the CPU quantization of the unfused device result; for op 1 also of the CPU result (0 differing values).
- **conv**: bit-exact with the CPU (conv + `vec_silu` + L2 with `rms_norm_mul` and `vec_scale`): 0 differing outputs, state exact, n = 1, 2, 3, 13, 97, 512, 2048 (n below K - 1 mixes the old state in).
- **gdn**: outputs and final state within 1e-5 as Vulkan's `check_gdn` (measured 4e-7 at 2,048 tokens, only the two dots' summation order differs).
- **rope**: q bit-exact with the CPU's separate-multiply formula, the F16 key and value cache words bit-exact (all cells compared, untouched ones stay 0xffff).
- **route**: top-8 ids exact (ties: equal logits, pairs, six levels, ties across place 8: lower id first), weights <= 6e-8 off.
- **combine**: <= 6.1e-8 max diff / max value (bound 5e-7).

### Tests
`check_y3a` in `tests/test_sycl_kernels.cpp`: per kernel and layout n = 1, 13, 97, 512, 2,048 (and 1,314 when timing), real weights (attn_norm, post_norm, q_norm, k_norm, ssm_norm, ssm_conv1d, ssm_dt, ssm_a of layers 0 and 3), seeded random activations with spikes and extreme values (+-100 for the sigmoids), NaN-filled outputs (an untouched output fails), strided/in-place/odd-size cases (n = 1, 3, 37, 1,023), routes with ties. 761 `ok` lines in the Y3a part, 0 FAIL (`logs/y3a-final.log`). The whole `sycl_kernels` test takes 27 s (Y3a alone 17 s).
- Fail-first: the final test against stub kernels (all no-ops): 331 FAIL lines, exit 1, the only `ok` line is the fp self-test (`fail-first/stub-final-test.log`).
- Mutations (`tools/sycl/y3a_mutate.py`, disposable tree `build/y3a/tree`, copies deleted; each log starts with the sha256 of the mutated file, the test and the unmutated file): N1a rmsnorm without epsilon (215 FAIL, first `rmsnorm attn D`), N1b denominator n - 1 (285, same), N2 sigmoid with `sycl::native::exp` (21, `ew op2 beta`, worst element 1.2e-6), E1 swapped operands in ew op 1 (52, `ew op1 routed hidden`), C1 conv window one token late (32, `conv+silu`), G1 decay after the update (144, `gdn output`), G2 state not written back (64, `gdn final state`), R1 route ties the other way (10, `route weights (+ids exact)`), R2 7 of 8 experts (10, same), K1 combine without one weight (10, `combine`), P1a rope sin/cos swapped (20, `rope q`), P1b rope cell + 1 (10, `rope k, v -> kv cache`), F1 fused norm + Q8_0 with scale 128 (10, `rmsnorm attn D +quant q8_0`). All 13 fail a named case; the logs' sha256 prefixes are in `submission.json`.
- Checks on the final code: native `ctest` 11/11 (`logs/ctest-native-1.log`), `ctest -R sycl_kernels` 3 consecutive runs pass (`logs/ctest-sycl_kernels-run*.log`), host Vulkan `ctest` 14/14 (`logs/ctest-vulkan.log`), IGC dump of every kernel the test builds: 49 kernels, all `numGRF=128 spill=0` (`logs/igc-summary-final.txt`).

### Speed against Vulkan (GPU kernel sums, 1,314-token prompt, `tools/sycl/y3a_summary.py`)
Vulkan: `ENGINE_GPU_PROFILE=1` on `build/engine` (Vulkan build), the prompt part from a 1-token and a 5-token run as in scout-9, best of two sessions: one in two Vulkan sessions had gdn2 at 5,546 ms for the 3 decodes (about 5x the usual 786; the A2 outlier of scout-9 again, cause not found), the other 390 ms a prompt. SYCL: harness per-shape times x the engine's call counts (40 attn norms, 40 post norms, 30 gated norms with silu(z), 10 q_norms, 10 k_norms, 1 output norm; 30 conv+silu+L2; 60 beta/gamma, 10 attention gates, 40 routed and 40 shared activations; 30 gdn; 40 route; 40 combine; 10 rope).

| class | Vulkan prompt ms (runs) | SYCL prompt ms | Vulkan decode ms/token | SYCL decode ms/token |
|---|---|---|---|---|
| rmsnorm (+ the 30 L2 norms in Vulkan; they are inside conv in SYCL) | 166.7 (161) | 53.5 | 4.63 | 0.77 |
| ew (+ z silu in Vulkan; it is inside the gated norm in SYCL) | 71.3 (180) | 33.3 | 2.66 | 0.48 |
| conv | 63.1 (30) | 27.6 | 0.76 | 0.27 |
| gdn (gdn2 / gdn) | 391.1 (30) | 183.0 | 3.12 | 0.50 |
| route | 15.1 (40) | 1.3 | 2.02 | 0.37 |
| combine | 50.9 (40) | 48.5 | 0.94 | 0.11 |
| rope | 4.0 (10) | 2.0 | 0.23 | 0.02 |
| **total** | **762.3** | **349.1** | 14.36 | 2.51 |

The prompt kernels (without attention) drop from about 762 to about 349 ms, **about 413 ms less of the 3.4-3.5 s GPU time** (0.46x), or about 0.44 s with the fused norm + quantization and ew + quantization (attn norm + Q8_0 saves 0.1 ms x 40, post norm + Q8_0 0.17 x 40, routed hidden 0.44 x 40, attention gate 0.25 x 10; about 31 ms, not counted in the table). The remaining non-attention time is mostly memory-bound kernels near 90-115 GB/s (rmsnorm, ew, conv, combine) and gdn (5.9 ms a layer, 4.5 us a token, latency of the two dots). Decode (Vulkan: `ENGINE_GPU_PROFILE` of a 60-token run at a mixed, low clock, median 1,100-1,350 MHz; SYCL: kernels launched back to back at 2-10 us each, not a forward pass): launch-bound, 14.4 -> 2.5 ms a token in this estimate. SYCL per-class totals per clock state are in `clock/sycl-table-s1s2.md` (columns full / throttled / mixed with the number of measurements).

### Not done / not measured
- Integration into the SYCL forward pass (Y4); no end-to-end test through the SYCL engine (the reference test still decides there).
- No throttled (PL1) timing: no run lasted long enough for `pl1` (each timing session about 1 minute of GPU work), so the table has full and mixed rows only. Memory-bound kernels (rmsnorm, ew, conv, combine) should not depend on the core clock; gdn and the latency-bound kernels may.
- Vulkan has no per-shape times: its profile sums a pipeline over its shapes, so the comparison is per class with the engine's call counts, not per shape.
- Fusions not tried: ew op 2/3 into the beta/alpha matrix kernels, combine into the down projection; `nm`/`LD_DEBUG` not run (no link option changed; `kernels_misc.cpp` joined `enginecore` with the same compile options as `kernels.cpp`).

### Round 2: which exp each kernel uses, rmsnorm wording

Review of round 1 (REWORK): the 5e-7 / 8e-7 bounds caught `sycl::native::exp` but not a swap of `exp_acc` and `exp_poly` (reviewer's XV1: `sigmoid_acc` with `exp_poly`, XV2: `route_sg` with `exp_acc`, both passed). Evidence: `docs/roadmap/sycl-evidence/Y3a/round-2/`.
- **Port sweep** (`sk_exp_ports`, test-only entry in `sycl_kernels.h`; ports 0 `exp_poly`, 1 `exp_acc`, 2 `sycl::log`): 4,194,304 inputs over [-104, 89] plus edges. Device `exp_poly` equals the host copy of `v_exp` bit for bit (0 differ) and that copy equals `vec_silu` (0 differ); device `exp_acc` equals a host copy (0 differ), which is within 1 ulp of glibc `expf` (max 1 ulp, 0 inputs further off). The two ports differ on a large share of the inputs (count and percentage in `logs/y3a-final.log`, line `exp sweep`).
- **One bit-exact case per call site**, against a CPU reference with the same port, on inputs where the ports differ (the count is in each log line and must be > 0): ew op 2 and op 0 (all 3 layouts; 270,848 and 252,939 values differ), `ew_ssm` beta, combine's sigmoid (routed weights 0, `sdown` 1, `sa` 0, all 3 layouts; 484 of 2,048 gates differ), route in both layouts (per token one expert at the max, one at max - d in the same group of 8, the other 254 at max - 200; weights bit for bit against `vec_softmax`, 0 double-rounding midpoints in 32,768 weights; 2,298 weights differ between the ports), gdn decay in every layout (beta 0, final state bit for bit against the same multiplies with `exp_acc`; 446,003 of 524,288 values differ between the ports), `silu_poly` (bit-exact against `vec_silu` already, mutation XV7 fails it).
- **softplus**: `sycl::log` is not bit-equal to glibc `logf` (log probe: 18,426 of 2^20 inputs differ, max 1 ulp), so a bit-exact case is impossible. It is pinned where the exp port's difference is amplified by the rounding of `1 + e` into 8 or more ulp of the result (1,224 values in ew op 3, 177 in `ew_ssm` gamma): there the device result must be within 1 ulp of the `exp_acc` reference, hence at least 7 ulp from the `exp_poly` one.
- **Mutations** (`tools/sycl/y3a_mutate.py`, final code, logs with the sha256 of the mutated file and of the test, `mutation-logs/`, `submission.json`): XV1 fails `ew op2 sigmoid`; XV2 `route softmax (sub-group layout)`; XV3 (`softplus_dev` with `exp_poly`) `ew op3 softplus`; XV4 (gdn decay, sub-group layouts) and XV5 (gdn.comp layout) `gdn decay`; XV6 (`route_wg`) `route softmax (route.comp layout)`; XV7 (`silu_poly` with `exp_acc`) `rmsnorm gated ssm *silu(z)` and the ew silu cases; NV1 (reviewer's plain float sum) `rmsnorm q_norm strided`. The 13 round-1 mutations fail again on the final code (N1a, N1b, C1, E1, G1, K1, P1a, P1b, F1 on their round-1 cases; N2 now on `ew op2 sigmoid`, G2 on `gdn decay` and R1/R2 on `route softmax`, which run before the older cases). Fail-first: XV1 and XV2 against the round-1 kernels (only the test entry added) fail a named case, not the build (`fail-first/XV1.log`, `XV2.log`).
- **rmsnorm on real data**: `build/engine --cpu ... --dump-layers` of the 1,314-token prompt (CPU), the outputs of layers 0-38 through the device default layout with the next layer's `attn_norm` weights, against `rms_norm_mul` per row (`SYCL_CHECK_LAYERS=...`, optional in the test): 51,246 rows, 0 rows with a differing output (so 0 rows with a differing scale), largest output difference 0 ulp, also 0 without weights. The wording in the rmsnorm bullet above and in AGENTS.md is now: scale within 1 ulp of the CPU's by construction, measured bit-exact on the tested shapes and on these rows; the ctest case keeps 0 differing floats on its fixed inputs as a pinned measurement.
- **AGENTS.md gdn note** corrected to match this section (4-row strided layout `spill=576`; 8- and 16-row contiguous slow from register pressure; the `gdn2.comp` port `spill=0`).
- Checks on the final code: native ctest 11/11, `ctest -R sycl_kernels` 3/3, `SYCL_CHECK_Y3A_ONLY=1` 791 ok / 0 FAIL, host Vulkan ctest 14/14, IGC dump 50 kernels all `spill=0` (the test-only exp entry included). No kernel changed, so no timing rerun.

## SYCL Y3b: attention (flash-style prefill kernel, split-K decode)

Rounds 1 and 2. `src/sycl/kernels_attn.cpp`, interface `sk_attn` / `sk_attn_variant` in `sycl_kernels.h`. Evidence: `docs/roadmap/sycl-evidence/Y3b/round-1/` (first kernel) and `docs/roadmap/sycl-evidence/Y3b/round-2/` (the tests, mutations and speed tables below, and the compensated softmax denominator).

### Design
- Model facts checked in code: 16 query heads, 2 KV heads (8 query heads per KV head), head_dim 256, 10 attention layers; K `[kh][cell][256]` F16, V `[kh][8 slices][cell][32]` F16; score scale `1/sqrtf(D)`; token t of a batch at pos0 attends cells 0 .. pos0 + t. `scan_cells` has no other mask (no sliding window, no sinks).
- One kernel, `attn_flash<TQ, BK, SGS>`: a work-group owns TQ consecutive tokens x the 8 query heads of one KV head (NQ = 8 TQ columns), and in split-K mode a chunk of cells. It streams the KV in blocks of BK cells, once per tile. Phase 1: S^T[cell][query] with `joint_matrix` half 16x16x16 (A = 16 cells x 16 dims straight from the KV, B = q^T packed, fp32 accumulate). The CPU's q is float, so q = hi + lo (two halves, 22 bits) and both parts are multiplied; K is exact F16. `attn_packq` packs q^T into global scratch first, so local memory holds no Q. Phase 2: online softmax per query column (running max and sum), p = `exp_fast`, a copy of `exp_acc` that adds the exponent to the bit pattern (bit-identical: 0 of 1,048,576 inputs differ; 495,665 of them differ from `exp_poly`, which the test pins); 2048 p is kept as two halves. Phase 3: O = alpha O + P V, A = P (hi, lo) from local memory, B = V straight from the KV (the load does the VNNI transform). The accumulator rescale (alpha = exp(m_old - m_new)) goes through a local-memory tile (store, scale, load): scaling the accumulator through `get_wi_data` and then using it in `joint_matrix_mad` gave wrong results in the compiler used (identical micro-tests passed; the cause is not known). The denominator l is summed with Kahan compensation (round 2: the plain fp32 sum over thousands of blocks was the long-context error). Output O / (2048 l).
- Tails: K rows and V tiles past the last valid cell are zero-staged in local memory, so no cell >= pos0 + n is read (the test puts NaN halves there).
- Split-K: `nsplit` chunks of BK-aligned cells in separate work-groups write (m, l, O); `attn_reduce` (one work-group per tile, KV head and query column) combines them. `pick_split` gives enough work-groups (about 256) for small batches, at most 16 splits and 512 cells per split. Round 1 also cut every scan at 32,768 cells to bound the error; round 2 removed that cap (the error came from the plain fp32 sum of l, now compensated). Timing without the cap at full or mixed clock: 2,048 tokens at ctx 32,768 3,082 ms (full) against 3,186 ms with it (mixed); at ctx 131,072 14.07 s (mixed, 1,750 MHz) against 18.03 s (throttled); no run showed the cap faster. The reviewer's R4 mutation (cap removed) is moot.
- 256 GRFs per thread (`grf_size<256>`; with 128 the kernels spill). IGC spills (`igc-summary.txt`): 0 for the two defaults; non-default variants tq4 bk128 sg8 3,584 B, tq8 bk64 sg16 1,472, tq8 bk128 sg16 2,624, tq4 bk256 sg16 576 (never selected; these are the round-2 dump's sizes, `Y3b/round-2/igc-summary.txt`, the round-1 dump had 3,520 / 1,408 / 2,560 / 512).

### Tiles tried (8,192-token prompt's last batch: n = 2,048 at pos0 6,144, one layer, full clock, no sampler)
| design | ms |
|---|---|
| v0: Q^T in local memory, 8 groups of 16 cells per block, rescale by `get_wi_data` (wrong), spills (128 GRF) | 379 (tq4 bk64 sg8) |
| + 256 GRF: tq4 bk128 sg8 / tq4 bk128 sg16 / tq2 bk128 sg8 | 281 / 165 / 214 |
| + exp_fast, row pad BK + 2 (bank conflicts) | 141 (tq4 bk128 sg16) |
| + K/V scratch aliased (local memory 121 -> 99 KiB) | tq4 bk256 sg16 109, tq2 bk128 sg16 104 |
| + Q^T in global scratch (local memory about 52 KiB, two work-groups resident), phase 1 split into (16 cells x 16 queries) units so all 16 sub-groups work | tq4 bk128 sg16 **77**, tq2 bk128 sg8 81, tq2 bk256 sg16 92, tq4 bk256 sg16 130, tq8 bk64/128 sg16 136/149 (spills), tq4 bk128 sg8 143, tq2 bk128 sg16 117 |
GRF 128 variants: tq2 sg8 101, tq4 sg16 93 (worse). Breakdown of the 77 ms with phases switched off (tq4 bk128 sg16): QK^T 32, PV 27, exp 5.6, rescale 5, the rest (phase 2 memory traffic, barriers, epilogue) 23. Occupancy was the main lever (local memory per work-group under 64 KiB); XMX use is still about 3 TFLOP/s of the hi/lo work, far under peak. A K = 32 / 32 x 64 `joint_matrix` shape and keeping S in registers (A = Q, B = K^T through a transposed load) were not tried.
Defaults (`sk_attn_default`): n <= 4 tq2 bk128 sg16, otherwise tq4 bk128 sg16, measured at ctx 1,314 and 8,192 for n = 13, 97, 512 (`bench-mid-n.log`: tq4 bk128 sg16 best at n = 13 (155 us / 1,103 us) and n = 512; tq2 bk128 sg8 ties at n = 97).

### Tests (`check_y3b`, ctest `sycl_kernels`)
Random F16 K/V (seeded, key spikes every 331 cells so the running max moves), q float with spikes, contexts (pos0 + n) 64, 1,314, 8,192, 32,768, 131,072 for n = 1, 13, 97, 512, 2,048 (n <= context), prefix-0 batches n = 97, 512, 2,048, partial tiles (n = 13, 97), forced splits (1, 2, 3, 4, 7, 16), NaN-filled output (all outputs must be finite, every one written), NaN halves in the cells past the last valid one, all 8 variants for contexts up to 8,192 and the default above. Four to ten tokens per case are compared with the CPU scan (`scan_cells` / `softmax_cells` / `mix_dims` copied with the quant.c kernels), with the Vulkan shaders' math reimplemented in float on the host, and with a double-precision reference. Error = max over (token, head) of max |dev - ref| / max |ref| of that head. Pass: finite; SYCL vs CPU <= 4e-6 + 1e-9 x context; SYCL vs CPU <= 1.5 x (Vulkan math vs CPU) + 2e-6 (round 1: 4x; the worst measured ratio is 1.5 at 1,314 cells n 13); and for contexts >= 32,768, with the default split and with one forced split, every n in {1, 13, 97, 512, 2,048}: SYCL vs exact <= 2.5 x (Vulkan math vs exact) + 2e-6 (F = 2.5, A = 2e-6 chosen from the fixed kernel's worst case 4.2e-6 against 2.5 x 1.5e-6 + 2e-6 = 5.8e-6 at 131,071 / n 1 / 1 split, and so that round 1's kernel fails). Exp pin: the softmax exp equals `exp_acc` bit for bit on 1 Mi inputs. Real KV from an engine run (`--dump-kv`) was not used.

Fail-first (round 2): the new long-context cases against the unchanged round-1 kernel (`round-2/fail-first.log`, sha256 of both files in it): 12 cases FAIL (default split 2.5e-5 vs exact at 32,256 / n 512, 2.0e-5 at 129,024 / n 2,048; one split 1.4e-4, 1.1e-4, 7.4e-5, 1.0e-4, 7.1e-5 at 131K), no build error. Round 1's STUB mutation ran after the kernel was written, so that one was not test-first; the round-2 cases were. Note: `fail-first.log` ran test sha256 f5b2d283..., and `tests/test_sycl_kernels.cpp` was edited afterwards (final b067ef63...); the reviewer reran the final test source against the unchanged round-1 kernel (`Y3b/review-2/mutation-logs/R1K.log`): 13 FAIL lines, the same cases (e.g. pos0 32,256 n 512 at 2.45e-5 against exact). That rerun is Y3b's fail-first evidence.

Max error over the variants on the final kernel (`round-2/y3b-final-run.log`; the 32,768 and 131,072 rows are the default kernel only, 1-split rows in the log; at 1,314 / 8,192 the max over 8 variants):
| context | n | SYCL vs CPU | Vulkan math vs CPU | SYCL vs exact | CPU vs exact | Vulkan math vs exact |
|---|---|---|---|---|---|---|
| 1,314 | 1 / 13 / 97 / 512 | 2.3e-6 / 3.5e-6 / 2.8e-6 / 2.6e-6 | 2.3e-6 / 2.4e-6 / 2.5e-6 / 2.8e-6 | 0.9e-6 / 2.1e-6 / 1.3e-6 / 2.1e-6 | 1.9e-6 / 3.3e-6 / 2.9e-6 / 2.5e-6 | 1.2e-6 / 3.3e-6 / 2.4e-6 / 2.3e-6 |
| 8,192 | 1 / 13 / 97 / 512 / 2,048 | 4.9e-6 / 5.6e-6 / 6.3e-6 / 6.8e-6 / 5.5e-6 | 5.1e-6 / 5.6e-6 / 5.7e-6 / 6.4e-6 / 4.7e-6 | 0.9e-6 / 1.6e-6 / 1.8e-6 / 2.5e-6 / 2.0e-6 | 4.8e-6 / 5.4e-6 / 6.4e-6 / 6.1e-6 / 5.0e-6 | 1.6e-6 / 4.6e-6 / 4.4e-6 / 5.9e-6 / 5.0e-6 |
| 32,768 | 1 / 13 / 97 / 512 / 2,048 | 7.5e-6 / 7.8e-6 / 8.2e-6 / 9.3e-6 / 1.2e-5 | 6.9e-6 / 8.7e-6 / 7.0e-6 / 9.1e-6 / 1.1e-5 | 1.4e-6 / 2.3e-6 / 1.9e-6 / 3.0e-6 / 3.0e-6 | 7.3e-6 / 8.4e-6 / 8.4e-6 / 8.8e-6 / 1.1e-5 | 1.1e-6 / 7.3e-6 / 8.4e-6 / 7.6e-6 / 7.5e-6 |
| 131,072 | 1 / 13 / 97 / 512 / 2,048 | 9.1e-6 / 1.0e-5 / 1.1e-5 / 1.9e-5 / 1.2e-5 | 9.5e-6 / 9.4e-6 / 1.2e-5 / 1.7e-5 / 1.1e-5 | 3.2e-6 / 2.9e-6 / 3.2e-6 / 5.7e-6 / 5.5e-6 | 1.0e-5 / 9.9e-6 / 1.1e-5 / 1.7e-5 / 1.0e-5 | 1.5e-6 / 7.2e-6 / 9.7e-6 / 8.1e-6 / 6.8e-6 |
| 131,072, 1 split forced | 1 / 13 / 97 / 512 / 2,048 | 1.1e-5 / 1.0e-5 / 1.1e-5 / 1.9e-5 / 1.2e-5 | same | 4.2e-6 / 5.3e-6 / 5.5e-6 / 5.7e-6 / 5.5e-6 | same | same |
Accuracy: up to 8,192 cells SYCL is as close to the exact result as the Vulkan math or closer; at 32K-131K cells it is within 2.5 x Vulkan's + 2e-6 of the exact result (worst 5.7e-6 against 8.1e-6; at n = 1 131K it is 3.2e-6 / 4.2e-6 against Vulkan math's 1.5e-6, the one place where the math is not better). "SYCL vs CPU" is mostly the CPU's own float error (CPU vs exact is as large). Cause of round 1's growth: the fp32 running sum of l (rounding error accumulated over thousands of blocks, 1e-4 at 130K); with the Kahan compensation one serial scan gives 4.2e-6. Cost of the compensation: none measurable (below).

### Mutations (disposable tree `build/y3b/mut-tree`, logs with sha256 in `round-2/mutation-logs/`, final source)
| mutation | first failing case |
|---|---|
| STUB (`run_variant` returns at once; still after the kernel) | every case: non-finite output (131 FAIL lines) |
| L1 plain fp32 sum for l (compensation removed) | pos0 32,256 n 512, 2.4e-5 vs exact (13 FAIL lines: the long-context cases only) |
| A1 mask off by one | pos0 51 n 13 (91) |
| A2 no accumulator rescale | pos0 1313 n 1 (106) |
| A3 scale missing / A3b squared / A4 K of the wrong KV head | pos0 63 n 1 (130 each) |
| A5 last KV block skipped / A8 values from the next slice | pos0 63 n 1 (131 each) |
| A6 `exp_poly` in the softmax | only "attention softmax exp = exp_acc port bit for bit" (495,665 inputs differ) |
| A7 split-K reduction drops the last partial | pos0 1313 n 1 (60) |
| R4 (32,768 cap removed) | moot: the cap no longer exists |

### Speed (per layer-call; 10 attention layers; `round-2/timing/`, 20 ms clock sampler, ADP1 = 1 at every job start; sessions of one pair of jobs after 2.5-7 minutes of rest, because PL1 throttles after about 40 s of sustained load; the table lists full-clock (median busy 1,950 MHz, no pl1) jobs unless stated)
| shape | SYCL final (ms, 10 layers) | SYCL round-1 kernel | Vulkan (host build, `ENGINE_GPU_PROFILE`, same session type) |
|---|---|---|---|
| prompt 1,314 | 72.3 | 74.2 | 263.3 ms per prompt |
| 8,192 prompt, per batch (ctx 2,048 / 4,096 / 6,144 / 8,192) | 149.0 / 333.9 / 523.1 / 749.0 = 1,755 | 148.7 / 333.4 / 549.3 / 744.0 | 525 / 1,422 / 2,310 / 3,129 = 7,386 ms (prompt of 8,192; 4,256 for 6,144, 1,947 for 4,096, 525 for 2,048) |
| decode n = 1, ctx 1,314 / 8,192 / 32,768 / 131,072 | 0.97 / 2.21 / 7.82 / 27.7 ms | 0.98 / 2.18 / 7.60 / 27.7 | 1.50 ms per token at 1,314; 2.38 at 2,048; 3.83 at 4,096 (5.7 at 8,192, 6,144 pair not reliable); 4.7-5.7 at 8K (scout-9) |
| 2,048 at ctx 32,768 / 131,072 | 3,082 (full) / 14,069 (mixed) | 3,186 (mixed) / 18,031 (throttled) | not measured |
The compensation costs nothing measurable (all full-clock pairs within 1-5% either way, the sign varies). Jobs not at full clock are in the logs by state (the first session S, tag-S files: 2,048-8,192 batches at 1,550-1,750 MHz, and the Vulkan 6,144 / 8,192 `-n 40` runs of tags V6144 / V8192 at 1,800-1,900 MHz, replaced by the full-clock reruns W6144 / W8192). ADP1 read 0 once in the 32,768 / 2,048 pair and once in the first 1,314 job of session S (both noted; the other jobs read 1 throughout). Vulkan prompt figure: prompt = (t_A - tok x (d_A - pd)) / 2 with pd = 2 ceil(N / 2,048) prompt decodes (round 1 used 2 for every N, which made its 8K Vulkan figures wrong); the per-token term is unreliable at 6,144 (1.8 ms, a full-clock but noisy pair).
Corrections to round 1: the "2,054 / 2,066 ms" of scout-9 is the attention time of one 2,048-token batch (the batch at pos0 6,144 in scout-9's run), not of the whole 8K prompt; the whole 8,192-token prompt costs about 7.4 s of Vulkan attention (the reviewer measured 7,560 ms; this round 7,386 ms), against 1.76 s for SYCL: 4.2x faster. The 1,314-token prompt is 3.6x faster (263 against 72 ms).
Estimated time saved (attention kernel sums): 1,314-token prompt about 190 ms; 8,192-token prompt about 5.6 s (7,386 - 1,755 ms); decode per token about 0.5 ms at 1.3K context and 2-3 ms at 8K (Vulkan's 8K decode figure is scout-9's 4.7-5.7 ms; SYCL 2.2 ms). The stretch (700-800 tok/s prefill) needs the 8K prompt's attention near 500 ms; 1.76 s remains (a sixth of the Vulkan time but still about 6% of a 27 s prompt). The SYCL cost per batch grows with the context (the work does), which is expected, not a defect; round 1's "flat per cell-token" explanation was an artifact of the wrong baseline.

### Not done / not measured
- Real KV and queries from an engine run (`--dump-kv`, `--dump-attn`) as a test input; a Vulkan attention timing at 32K/131K.
- A KV layout change; K = 32 / 32 x 64 `joint_matrix` shapes; S and P kept in registers; a SIMT decode kernel (decode pads 8 real query columns to 16).
- `nm` / `LD_DEBUG` comparison (link options unchanged; one source added).
- The cause of the `get_wi_data` result (the rescale is a local-memory tile).

## SYCL Y4: the full forward pass on SYCL

Round 1. `src/sycl/gpu_sycl.cpp` (the gpu.h interface of `src/gpu.c`), a barrier event in `kernels.cpp` (`sk_mark` / `sk_wait_mark`), `tests/test_sycl_gpu.cpp`. Evidence: `docs/roadmap/sycl-evidence/Y4/round-1/` (`logs/`, `speed/`, `memhog/`; files over 4 MiB, the logits dumps, were deleted after use and are listed with their sha256 in `logs/deleted-large-files.sha256`). Base: HEAD `cdbcbb8` plus the uncommitted Y4 files; native host build (`tools/sycl/host_build.sh`), AC (`ADP1/online` 1) except where stated.

**Decision (lead, Y4 start).** In a build with `ENGINE_SYCL=ON` (Vulkan off) the default GPU path and `--gpu` run the SYCL forward pass; `--cpu` runs the CPU. There is no `--sycl` flag: SYCL replaces Vulkan, which stays frozen. With no Level Zero GPU the SYCL build prints a note and decodes on the CPU. The SYCL engine is run with `tools/sycl/engine.sh` (sets `LD_LIBRARY_PATH`).

### Design
- Operation by operation as `record_a` / `handoff` / `record_b` / `record_head` (scout-10's table). Fusions used: `sk_rmsnorm_quant` for norm + quantization (attention-input norm and the DeltaNet gated norm with `mul` = silu(z)), `sk_ew_ssm` (sigmoid, gamma, silu(z) in one launch), `sk_ew_quant` (attention gate, shared and routed expert silu*up with their quantization). `sk_mm` / `sk_mm_experts` / `sk_attn` pick their kernels as measured in Y2/Y3b (`mm_pick`, `sk_attn_default`); nothing is overridden.
- Buffers: weights, KV, recurrent state and the expert slots are the engine's imported memory, the kernels get the host pointers (`ec_acquire` pointers fill the per-matrix pointer tables). The activations are one `map_shared` region (locked, imported once, 0.65 GiB at `-b 2048`, in RSS, so the governor's reading counts them without a change). Not counted by the governor: the batch kernels' device scratch (`malloc_device`, Y2 R1 low 2); which kernels use it follows `mm_pick` (Y2: the expert `pre` variants only at 256 or more members per expert, which the real batches do not reach; the dense `pre` path for large batches); its size was not measured in this round.
- Handoff (round 1 as written; **corrected in round 2: see "SYCL Y4 round 2" below, the event wait was a full wait**): part A of a layer is enqueued with a barrier event after `sk_route` (`sk_mark`); the shared expert kernels are enqueued behind it.
- Only difference in what the GPU computes for the last layer: as on Vulkan, `down`, `combine` and the experts' elementwise steps run on all `n` rows while the tiles cover only the output rows; rows before them are never read.

### Tests
- ctest, SYCL build (`logs/ctest-sycl-final.log`): 13 tests, 12 pass, **1 fails**: `cli`, check "draft output survives a saved prompt cache" (`--draft-max 2 --prompt-cache` run's 40 greedy tokens differ from the plain run's at byte 57, token 17). Cause established: not a state or cache error. Logits of both runs differ by float noise (max |diff| 0.35 at the first token already: the restored run decodes the last prompt token alone with the single-token kernels, the plain run inside the batch, and the batch `joint_matrix` kernels sum in another order than `sk_mv`; `logs/pc/`), and at token 17 the top two logits are 0.0206 apart. The same check passes on the Vulkan build (14/14), where batch and single-token kernels give the same first-token logits (max |diff| 0.0); with `--cpu` the SYCL build passes it. I did not change `tests/test_cli.sh`. The earlier `ctest-sycl.log` (before the profile hooks) failed the same check.
- Vulkan build, same tree (`logs/ctest-vulkan.log`): 14/14.
- `reference` (CPU) and `reference_gpu` pass in the SYCL build. `tests/verify_reference.sh` detects a SYCL build (`ENGINE_SYCL:BOOL=ON` in the build directory's cache) and then starts the engine to see whether it reports `(SYCL)`; `reference_gpu` is registered in both builds. `compare_logits.py` is unchanged. Margins against the noise floor (`logs/reference_gpu.log`, `logs/reference_gpu-vulkan.log`):

| | SYCL | Vulkan | noise floor |
|---|---|---|---|
| routing match | 0.8407 | 0.8378 | 0.8340 |
| min layer cos | 0.987002 | 0.985313 | 0.986164 |
| min logit cos | 0.995058 | 0.993918 | 0.995361 |
| top token match | 1.0000 (17 steps) | 1.0000 | 1.0000 |
| MTP step: min h cos / logit cos / top | 0.838787 / 0.916661 / 0.8333 | 0.694146 / 0.836937 / 0.8333 | 0.692087 / 0.833618 / 0.7500 |

- `sycl_gpu` (new, `tests/test_sycl_gpu.cpp`, `logs/test_sycl_gpu-final.log`): a GPU model against a CPU model on a 40-token batch (3 output rows), a batch of 8 (8 rows) and three single tokens at position 48 (cosine 0.997-0.9993, top token equal except one case with a CPU top-2 gap of 0.053); a decode with `n_keep > 0` on a GPU model runs on the CPU (`gpu_logits` 0) and `model_rollback` restores it; a cache shrink inside a GPU decode empties 4 pieces, none is freed at the 39 later ticks, all 4 are freed when the decode returns.
- Output against the CPU and the Vulkan engine (`-n 32 --temp 0 -c 131072 -b 2048 --cache-mib 8192 --ignore-eos --dump-logits`; `logs/outputs-summary.log`; cosine over all 33 steps, max |diff| over all logits):

| prompt | pair | min cosine | max abs diff | greedy tokens |
|---|---|---|---|---|
| 1,314 | SYCL / Vulkan | 0.996670 | 1.69 | identical (33 steps) |
| 1,314 | SYCL / CPU | 0.977913 | 4.17 | differ from step 30 (4162 vs 15899, SYCL top-2 gap 0.0615) |
| 1,314 | Vulkan / CPU | 0.979937 | 4.09 | differ at step 30 as well (gap 0.1956) |
| real8k | SYCL / Vulkan | 0.995944 | 1.38 | identical |
| real8k | SYCL / CPU | 0.992243 | 1.76 | identical |
| real8k | Vulkan / CPU | 0.994618 | 1.82 | identical |

- Governor and prefetch. `--mem-target-gib 7` on the SYCL GPU path, 1,314 tokens, `-n 32` (`logs/gov/t7.err`): output identical to the fixed-cache run, peak RSS 7.48 GiB, "highest process memory seen" 7.49 GiB (target + 0.49), cache 1.60 GiB; every shrink happened inside decode 1 ("none freed here", 20 piece-log lines) and the piece frees ran only at the end of decodes (`flush freed` lines). `tools/memhog.py 1.0 60` 3 s after the first token, real8k, `-n 300 --mem-target-gib 16`, GPU path, Vulkan (V) against SYCL (G) alternated (`memhog/`, copies of Y0's `prun.sh`/`samp.py`/`analyze.py`; the machine had 5.2-6.0 GiB of swap used by other processes throughout, unlike Y0 round 8's 1.3-1.7): all engine and memhog exit codes 0, no OOM lines; engine major faults V +1131/+123, G +955/+658 (G3 +551, V3 +437); PSI full total to hog start + 25 s V 4.21/1.57 s, G 1.83/1.22 s; lowest MemAvailable V 550/866 MiB, G 1227/862 MiB; first pressure step V 8.6/15.0 s, G 21.0/18.2 s; lowest cache 1277 MiB in all four. **Engine VmSwap is not 0**: 1 s samples of `/proc/PID/status` in the third pair give a maximum of 108,072 kB for G3 and 94,332 kB for V3 (memhog G3 stopped itself for safety at 36% PSI; V3 completed); the engine's locked regions are not swapped, so this is its ordinary unlocked heap, similar on both. Under this much outside swap (pswpout in the millions of pages in both builds) the series cannot separate the engine's own swapping beyond that; it shows the SYCL path does no worse than Vulkan on faults and stalls.
- Mutations (disposable copy of the tree in `Y4/round-1/mut-copy`, deleted; `mutate.py`, logs with sha256 of the mutated file and of the test in `logs/mutation-*.log`; all fail `sycl_gpu`, the test source `tests/test_sycl_gpu.cpp` sha256 8560f410...):

| mutation | first failing check |
|---|---|
| S (no GPU backend, the stub of HEAD) | "the model has no GPU backend" (fail-first for the new test) |
| W1 skip the handoff wait | T1 output 0: cosine NaN against the CPU (ids read before the routing wrote them) |
| W2 tiles from the previous layer's ids | T1 output 0: cosine 0.8907 |
| W3 `ec_flush_frees` inside the forward | T3: "a piece was freed (or none pending) during the GPU decode" |
| W4 KV written to the wrong layer | T1 output 0: cosine 0.9085 |
| W5 output rows offset by one | T1 output 0: cosine 0.8315 |
| W6 rollback not falling back (model.c) | T2: "rollback of 2 tokens: 0 kept" and `gpu_logits 3` |

  W2's first version did not mutate anything (it overwrote the held ids before reading them) and the test passed; the log kept is the corrected mutant. The test was written after `gpu_sycl.cpp` (the implementation was first checked with the existing `reference_gpu`), so S is the only test-first evidence and it ran the final test source.

### Speed (end to end, `tools/bench.py` with `ENGINE=build-sycl/engine ENGINE_BASE=build/engine`, `-c 131072 -b 2048`, per clock state by `tools/sycl/y4_clock.py`: full = median busy `act_freq` >= 1,900 MHz and no pl1, throttled = < 1,700 and pl1, else mixed; `speed/*-by-clock.txt`)
Not 4 alternated reps in every cell: the first prefill run stopped after 47 of 64 runs because the charger went out (`power: AC online=0`, `speed/prefill.err`), one more rep was run later on AC, and the tool lets each cell fall in a different clock state, so n is 1-4 per cell and the clock states differ between the two engines. Cells marked AC 0,1 had a sampled `ADP1/online` 0 in their window. tok/s, median (range), prompt speed:

| setting | SYCL, full clock | SYCL, other | Vulkan, full clock | Vulkan, other |
|---|---|---|---|---|
| 1,314 warm, cache 8192 | 475.6 (466-557) n=3 | 472 mixed n=1 | 411.9 n=1 | 374.1 mixed n=1; 280.7 (265-296) throttled n=2 |
| 1,314 cold, cache 8192 | 214.0 (176-244) n=4 | | 291.2 n=1 | 267.9 (215-270) throttled n=3 |
| 1,314 warm, governor 16 | 389.9 (374-451) n=3 | 553.5 mixed n=1 | | 237 (207-268) mixed n=2; 259.5 throttled n=2 |
| 1,314 cold, governor 16 | 163.6 (160-172) n=4 | | | 130.4 mixed n=1; 136.1 (135-152) throttled n=3 |
| 8,192 warm, cache 8192 | 587.4 n=1 | 520.6 (520-552) throttled n=3 | 335.2 n=1 | 293.5 (292-296) mixed n=3 |
| 8,192 cold, cache 8192 | 458.5 n=1 | 443.0 (438-446) throttled n=3 | 313.8 n=1 | 270.9 (265-276) mixed n=3 |
| 8,192 warm, governor 16 | 424.7 n=1 (AC 0,1) | 407.6 (404-422) mixed n=3 | 244.6 n=1 | 194 mixed n=1; 214.8 (207-222) throttled n=2 |
| 8,192 cold, governor 16 | 306.4 n=1 | 329.7 (320-334) mixed n=3 | 201.7 n=1 | 193.4 (191-196) throttled n=2 |

  Generation (`bench.py gpu 3 gpu`, tok/s, 60-token prompt filled to the cell count, `--mem-target-gib 16`): 8K SYCL 16.0 (15.3-18.5, full, n=3) against Vulkan 14.4 (13.6-15.1, full, n=2); 32K 14.3 (12.1-15.4, full, n=3) against 12.9 (full, n=1) and 12.5 (11.9-13.1, mixed, n=2); 131K 11.8 (11.7-11.9, full, n=2) and 10.1 (mixed, n=1) against 9.3 (8.7-9.95, mixed, n=2) and 9.4 (throttled, n=1). Short prompts cold to end of turn: code 16.3 against 13.5, prose 18.2 against 14.3, natural 17.5 against 15.0 tok/s (all full clock). 1,314-token prompt warm at `-b 512 -c 4096`: 253.1 (SYCL, full) against 178.7 (Vulkan, mixed 1,550 MHz).

  Against the Goal: warm prefill is above Vulkan in every cell with a matching clock state, and above 400 tok/s in the 1,314-token warm cache-8192 cell (476 at full clock, 1.19 x 400) and in the 8,192-token warm and cold cache-8192 cells (587 and 458 full, 521 and 443 throttled). The 700 stretch is 1.47 x away for the 1,314-token prompt (needs +47% over 476) and 1.19 x for the 8,192 one (+19% over 587, n=1). Cold 1,314-token prefill with a fixed cache is slower than Vulkan's (214 against 268-291, below): the loss is I/O-side.

  Where the time goes (1,314-token warm, `ENGINE_GPU_TIMING=1`, full clock, `logs/prefetch-cost.log` and the first run): decode 2.42-2.75 s = enqueue 0.012 s + waiting for the GPU 0.46-0.60 s + handoffs 0.001-0.002 s + prefetch calls 1.77-2.22 s (CPU blocked in `ec_prefetch` while the GPU runs; the prefetch pays: with `ENGINE_SYCL_NO_PREFETCH=1` the decode is 3.00-3.13 s and the handoffs 1.3-1.4 s of reads). The drain wait (`ENGINE_SYCL_HANDOFF=drain`) gave 2.43 s against 2.42 s with the event wait on the same prompt (542.6 and 540.3 tok/s, one run each), so the event wait gains nothing measurable here; generation was 10.67 against 9.83 tok/s in that pair (one run each, not a result). Cold 1,314-token decode (one run each): SYCL 9.27 s with prefetch calls 9.06 s against Vulkan 6.48 s with 5.59 s; both read 13.8 GiB through the prefetch, SYCL's prefetch I/O time is 4.32 s against 5.72 s, so the extra 4.7 s is spent in the prefetch calls outside the reads. The cause was not found (no strace/perf here); piece allocation and import for the 8 GiB cache (about 128 pieces of 64 MiB, `map_locked` + Level Zero import, done in the first touch) are the candidate, untested. `ENGINE_GPU_PROFILE=1` (steps run one at a time, `logs/profile-long.err`, `logs/profile-real8k.err`; percent of the profiled GPU time): 1,314 tokens: experts gate/up/down 23.8/12.8/14.8 (51.4), DeltaNet matrices 12.2, DeltaNet update 8.0, gated norm + quant 7.4, attention matrices 3.1 and scan 4.0, router 2.7, shared expert 2.3, combine 2.3, everything else under 1.5 each; 8,192 tokens: experts 14.6/11.4/13.4 (39.4), attention scan 15.2, DeltaNet matrices 12.2, update 8.0, gated norm + quant 7.7, router 3.0, combine 2.5. The profiled sum for one 1,314-token prompt (about 1.98 s) is below the unprofiled decode (2.42 s), which suggests about 0.4 s per prompt of GPU idle time or launch gaps (an inference, not measured directly): Y5 should look at the gaps between layers (the CPU handoff is 0.002 s, the prefetch call 44-55 ms a layer is about as long as a layer's GPU work).

### Other changes in this round
- The Y3b fixes above (spill sizes, section intro, fail-first note).
- `tools/bench.py`: `ENGINE`, `BENCH_OUT` environment variables, `t_start`/`t_end` in each record, a label filter for `gpu`; `tools/sycl/y4_clock.py`, `tools/sycl/y4_compare_logits.py`, `tools/sycl/engine.sh`; README.md, docs/runbook.md and AGENTS.md describe the SYCL build, the launcher and the new variables (`ENGINE_SYCL_HANDOFF`, `ENGINE_SYCL_NO_PREFETCH`, `ENGINE_GPU_TIMING`, `ENGINE_GPU_PROFILE` in the SYCL build).

### Not done / not measured
- The `cli` check above fails (see Tests); not fixed, not worked around.
- Speed cells are not 4 reps each in matching clock states; the real8k full-clock cells are n=1.
- The cause of the slower cold 1,314-token prefill is not established.
- No removal of `gpu_stub.c` (it still serves a build with neither backend); the Vulkan build was not touched except CMake/tests.
- The nm / `LD_DEBUG=bindings` check of the link (Y0 R5 info 3) was not repeated; the link options did not change, one C++ source was added.


### SYCL Y4 round 2
Evidence: `docs/roadmap/sycl-evidence/Y4/round-2/` (`logs/`, `speed/`, `aot/ev.cpp`). Base: round 1's tree. Review verdict on round 1: REWORK (high: `cli`; medium: handoff test, cold prefill, gate order; low; info). Large logits dumps were deleted after use (sha256 in `logs/deleted-logits.sha256`).

**1. Batch/single invariance below 64 rows (the `cli` failure).** Cause (as the review found): `sk_mm` used `sk_mv` per input only below 3 inputs and the `joint_matrix` kernels above, which sum in another order, so a token's logits depended on how the tokens were chunked (step-0 max |diff| 0.35). Fix: for 2 <= n < `SK_MM_MIN_N` = 64 (Vulkan's `MT_MIN`) `sk_mm` runs `mvn_quant` / `mvn_f32_a` (kernels.cpp), the default `sk_mv` layouts with up to 4 inputs a launch (launches of 4, 2 and 1 inputs): the lane mapping and the sub-group reduction are `sk_mv`'s, so every row is bit-identical to `sk_mv` (the quantized types take 4 rows a sub-group instead of 1, which does not change a row's order and cuts the inputs' reloading. DeltaNet matrices of a 63-token prompt, profiled: round 1's joint_matrix kernels 0.09 s; this design with 1 row and 8 inputs 3.5 s; 4 rows and 4 inputs 0.42 s (final); 8 rows 0.45 s; 16 rows 1.0 s; 4 rows and 8 inputs 4.4 s. The AOT build's spills are listed in round 3; the claim "no spill" here covered the JIT build only and was wrong for the AOT build: the 4-input Q8_0 kernel spilled). `sk_attn` for 1 < n < 64 runs each token as a single-token call at its own position (the variant and the split-K count depend on n and change the summation order). `sk_mm_experts` was already invariant (the fused kernel for fewer than 256 members a group, one-member tiles equal batched tiles: 18 cases, `logs/failfirst-kernels-inv.log`), as were the norms, DeltaNet, rope, routing and combine (the model-level test below covers all of them).
- Tests, first written and run against the round-1 code (gpu_sycl.cpp sha256 4a58ed6a..., `logs/failfirst-sha256.txt`): `sycl_kernels` invariance cases (`SYCL_CHECK_INV_ONLY=1`; dense matrices of every type and expert matrices, n in 2, 3, 8, 17, 32, 48, 63 against `sk_mv` per input, expert sets against one-member calls): 85 FAIL lines (`logs/failfirst-kernels-inv.log`), the expert cases pass; `sycl_gpu` T4 (bit-identical output rows for a batch of n, n - 1 then 1, and n single tokens, n in 2, 3, 8, 32, 63, at a 5-token context and at 3,000): 8 failed (`logs/failfirst-sycl_gpu.log`; n = 2 passes on round 1 by construction). After the fix both pass (`logs/sycl_gpu-after-fix1.log`) and `cli` passes: SYCL ctest **13/13** with `tests/test_cli.sh` unchanged (`logs/ctest-sycl-final.log`); Vulkan 14/14 (`logs/ctest-vulkan-tail.log`).
- Cost (`logs/short-prompt-cost.log`, prompt time of an n-token prompt, 5 alternated runs against the round-1 kernels, median): 8 tokens 130 -> 130 ms, 32 tokens 220 -> 350 ms, 63 tokens 270 -> 570 ms. Prompts of 64 tokens or more and generation (n = 1 is `sk_mv`) are untouched: the output comparison against the CPU and Vulkan is the same numbers as round 1 (`logs/outputs-summary.log`), and the speed cells below did not change by the kernels.
- Not holding: nothing found; split-K at long context is covered by the 3,000-cell case (split count 5 for singles).

**2. The handoff wait (finding: "routing-only wait" untested).** Finding of this round (the cause is corrected in round 3: it is the default Level Zero v2 adapter, not the SYCL runtime in general): the round-1 `sk_mark` / `sk_wait_mark` pair did not wait for the routing only. `aot/ev.cpp` (in-order queue, default adapter): waiting on the event of an empty kernel enqueued before a 73 ms stall kernel returns after 74 ms, and on the event of an 18 ms kernel before it after 92 ms, i.e. when everything enqueued so far has finished; with `SYCL_UR_USE_LEVEL_ZERO_V2=0` (legacy adapter) the same waits return after 0.1 ms and 19.5 ms (`Y4/round-3/aot/ev-run.log`). So the "routing only" wait was a full wait, the shared expert overlapped nothing (the 2.43 against 2.42 s of round 1 was this), and a mutation that moved the mark before the routing was masked or not depending on the driver's batching (R1 passed the round-1 test; with a stall kernel it passed 4 of 5 runs). A flag written by a kernel and polled by the CPU gave wrong results (the flag became visible before the routing kernel's writes). Fix: the wait is `sk_wait` (honest), and the shared expert is enqueued after the handoff, so the wait covers part A up to the routing; `ENGINE_SYCL_HANDOFF=drain` enqueues the shared expert with part A (the round-1 order). `sk_mark` / `sk_wait_mark` are gone.
- Test B (`sycl_gpu` T5): a decode of 1,100 tokens plus six single tokens in the default order and in the drain order, bit-identical rows. Mutation R1 (the routing kernel enqueued after the wait, so the CPU reads stale ids) fails it in each of 5 runs (`logs/mutation-R1-run1..5.log`, `bit-identical 0`); W1 (no wait) aborts with `UR_RESULT_ERROR_DEVICE_LOST` (`logs/mutation-W1.log`).
- Test C (T6): a 1,100-token GPU decode prefetches 9,984 experts without a tick and 0 with one (the rows equal); R3 (prefetch with the governor on) fails it (`logs/mutation-R3.log`).

**3. Cold prefill.** Cause (review, confirmed): 127 piece allocations (27-30 ms each: `map_locked` + the Level Zero import) ran one after the other in `take_slot` inside `ec_prefetch` and the handoff, 3.4-3.8 s of a cold 1,314-token prompt, while the GPU waited. Fix (`src/expert_cache.c`, piece allocation only): `reserve_fresh` asks, before the slots of a load are taken, for exactly the pieces the load's fresh slots touch, and 4 allocator threads make them in parallel (the taker waits); the pieces beyond them, up to `ec_set_piece_ahead(8)` (set by `model_load`, not with the governor on) are made while the load reads from NVMe. Kept: lazy growth (nothing before the first slot; with the governor 0 pieces ahead, `cli` "governor holds rss" passes), live piece bytes in the governor's reading, frees only in `ec_flush_frees`, a fresh mapping per piece, `pmu` protects the piece table, counters and states (`sycl_mem.cpp` got a mutex for its import table); pending pieces are taken back, a busy one waited for, the shrink waits for busy pieces. Test: `sycl_mem` C4 (a layer in pieces of 4 slots: exactly 8 pieces, all made by the allocator threads; a prefetch of the next layer: 8 more); mutations A1 (acquire) and A2 (prefetch) allocate in `take_slot` again and fail it.
- Memory after load, before the first prompt (`logs/rss-after-load.log`, `-c 131072`, the same with `--cache-mib 8192` and `--mem-target-gib 16`): SYCL VmRSS 5.44 GiB, VmLck 5.27 GiB (resident weights, KV 2.5 GiB imported whole, activations 0.65 GiB; no expert piece), VmSwap 0; Vulkan VmRSS 2.1 GiB (its KV and cache are touched lazily, VmLck 19.2 GiB reserved). Pieces appear with the first slots; at most 8 (512 MiB) are made ahead and only without the governor.
- Cold 1,314-token decode, `ENGINE_GPU_TIMING=1`, one run each (alternating SYCL and Vulkan, `logs/cold-sycl-vs-vulkan*.log`): round 1 8.1-9.3 s with prefetch calls 7.0-9.1 s and prefetch I/O 4.2-4.3 s; parallel allocation only 5.2-5.7 s in standalone runs and 7.2-8.1 s alternating; with 8 pieces ahead 5.6-6.3 s alternating; Vulkan 4.7-5.4 s with prefetch I/O 4.4-4.6 s. [Superseded by round 3, which found the cause: piece imports while GPU work is in flight; the pieces are now all made at load for a fixed cache.] Round 2's result: cold 1,314-token prefill with a fixed 8192 cache was still slower than Vulkan: 236 (203-269) against 289 (258-342) tok/s at full clock, n = 4 each (`speed/cold-rerun/prefill-by-clock.txt`); the text then wrongly excluded piece allocation ("24 pieces ahead gave no change"). 8,192-token cold is far ahead (498 against 300).
- **AOT**: `-fsycl-targets=intel_gpu_lnl_m` (CMake cache variable `ENGINE_SYCL_TARGET`, default `intel_gpu_lnl_m`, empty = JIT) on every SYCL unit, the link and the SYCL tests. The first run of a freshly built JIT binary compiles every kernel: cold 1,314 prompt 16.1 s (enqueue 10.95 s) with `NEO_CACHE_PERSISTENT=0` against 5.7 s with AOT (`logs/firstrun-jit-vs-aot.log`; a second JIT run uses the driver's cache). Build of engine + the 3 SYCL tests from scratch: 22 s JIT, 66 s AOT (`logs/build-time-*.log`). `sycl_kernels` passes on AOT (`logs/sycl_kernels-aot.log`), mutation F_link (AOT link without `-foffload-fp32-prec-div/-sqrt`) fails it (`logs/mutation-F_link.log`: a/b differs in 303,836 of 2^20). The binary runs only on this GPU (a bmg-g21 AOT trivial program aborts with "No kernel named" here). nm / `LD_DEBUG=bindings` on the new link (`logs/nm-lddebug.log`): the engine defines no `expf`/`exp`/`logf`/`powf` and binds them to glibc's libm; libimf/libsvml are linked but unused for those symbols (as Y0 R5 info 3).

**4. `tests/verify_reference.sh`** in a SYCL build skips (77) only when the engine reports `no SYCL GPU` (forced with `ONEAPI_DEVICE_SELECTOR=opencl:cpu`: skipped, exit 77); a probe that dies (bad model path: exit 1, `ZE_AFFINITY_MASK=7`: driver abort, exit 1) fails (`logs/verify_reference-probe.log`).

**5. Swap criterion (replaces round 1's "engine VmSwap 0").** Zero KiB swapped in the locked regions (weights, KV, state, pieces, activations; from smaps) and low major faults; unlocked runtime and driver heaps may swap. The reviewer's run: peak swap SYCL 3.5 MiB against Vulkan 94 MiB, locked mappings swapped 0 KiB in both (`Y4/review/logs/memhog*.log`); this report's round 1 had measured ~105 MiB and ~92 MiB with a different machine state (5-6 GiB of other processes' swap).

**Tests and gates (final sources, `logs/final-sha256.txt`).** SYCL ctest 13/13, Vulkan 14/14. `reference_gpu` (`logs/reference_gpu-sycl.log`) against the noise floor and Vulkan's (round 1 table): routing 0.8421 (Vulkan 0.8378, floor 0.8340), layer cos 0.987189 (0.985313, 0.986164), logit cos 0.994917 (0.993918, 0.995361), top token 1.0 (1.0, 1.0); MTP step h cos 0.6926 (0.6941, floor 0.6921), logit cos 0.8344 (0.8369, 0.8336), top 0.8333 (0.8333, 0.75). Mutations (disposable copy, deleted; logs with sha256 of the mutated file and the tests in `logs/mutation-*.log`, `logs/mutation-logs.sha256`), all on the final sources except that `src/model.c` got the governor-only `ec_set_piece_ahead(0)` in `model_set_tick` afterwards (W6, which mutates model.c, was rerun): S (HEAD stub), W1-W6 and R1 (5 runs) and R3 fail `sycl_gpu`; I1 (`SK_MM_MIN_N` 3) fails the `sycl_kernels` invariance cases; I2 (attention as one batch) fails `sycl_gpu` T4; A1, A2 fail `sycl_mem` C4; F_link fails `sycl_kernels`. Fail-first: T4 and the kernel invariance cases ran against the round-1 code; T5/T6 and C4 are pinned by R1/R3 and A1/A2 on the final files (round-1 code passes them by construction).

**Speed** (`tools/bench.py` with `ENGINE=build-sycl/engine ENGINE_BASE=build/engine`, `-c 131072 -b 2048`, 4 alternated reps, power `ADP1/online` 1 except a few samples marked AC 0,1; clock state per run from the timed prompt's window (`first_token - prompt_s .. first_token`, `tools/sycl/y4_clock.py analyze`); every cell below was full clock (median busy `act_freq` 1,950 MHz, no pl1) except where stated; median (range) tok/s; `speed/prefill-by-clock.txt`, `speed/cold-rerun/prefill-by-clock.txt`, `speed/gpu-by-clock.txt`):

| setting | SYCL | Vulkan |
|---|---|---|
| 1,314 warm, cache 8192 | 530 (467-544) | 383 (344-402) |
| 1,314 cold, cache 8192 | 236 (203-269) | 289 (258-342) |
| 1,314 warm, governor 16 | 443 (382-532) | 239 (238-240) n=3; 210 mixed n=1 |
| 1,314 cold, governor 16 | 186 (130-190) n=3 | 149 (136-164) mixed 1,400 MHz |
| 8,192 warm, cache 8192 | 611 (540-618) | 310 (309-317) (AC 0,1 samples) |
| 8,192 cold, cache 8192 | 498 (475-520) | 300 (299-301) n=3; 266 mixed n=1 |
| 8,192 warm, governor 16 | 484 (461-519) | 224 (213-238) |
| 8,192 cold, governor 16 | 351 (326-356) n=3 | 222 (202-231) n=3 |

Generation (`bench.py gpu 3 gpu`, tok/s, prompt filled to the cell count, `--mem-target-gib 16`, full clock): 8K SYCL 17.0 (16.8-17.1) against Vulkan 15.1 (14.8-15.7); 32K 14.7 (14.2-15.2) against 10.9 (9.7-12.3); 131K SYCL 9.8 (9.4-10.2, n=2) and 9.2 (mixed) against Vulkan 8.6 (n=2 full) and 6.8 (throttled); short prompts to the end of turn: code 14.4 against 12.8, natural 16.7 against 15.8, prose 16.5 against 10.6 (full) / 13.2 (mixed). Generation is not slower than Vulkan in any cell. The 1,314-token warm prompt at `-b 512 -c 4096`: 245 against 178. Distance: the warm 1,314-token prompt is 1.33 x the 400 tok/s mark (530) and needs +32% for 700; the warm 8K prompt is 1.53 x 400 (611) and needs +15% for 700. Cold prefill with a fixed cache is I/O-bound (NVMe, ~3.2 GB/s for 13.8 GiB): 1,314 tokens cannot beat ~4.3 s, i.e. ~305 tok/s, whatever the GPU does.

**Not done / limits.** Cold 1,314-token prefill with a fixed cache is 18% slower than Vulkan (above; cause partly open). The speed tables mix the final kernels only for n >= 64 and n = 1: short-prompt cost is measured separately. The prefill cells with the governor on were measured before the model-level `ec_set_piece_ahead(0)` for the governor (they ran with no pieces ahead, the final behavior); the fixed-cache cold cells ran with 8 ahead (final). A governor memhog series was not repeated in round 2.


### SYCL Y4 round 3
Evidence: `docs/roadmap/sycl-evidence/Y4/round-3/`. Review-2 verdict: REWORK (2 medium, 5 low, 2 info). Large logits dumps are not kept.

**1. Cold prefill: the cause, and the fix.** Cause (review 2, confirmed by the numbers below): a cold prompt imported cache pieces (`map_locked` + Level Zero import, 28 ms each) while GPU work was in flight, and an import stalls the GPU: the CPU waited for the GPU 1.0-2.4 s and enqueued slowly (0.3-0.9 s); with every piece made before the prompt the wait is 0.05 s. Round 2's parallel allocation shortened the imports but left them inside the prompt, and its 8-piece lookahead did not move them out (hence "24 ahead gave no change"). Fix: `model_params.fixed_cache` (set by `main.c` when there is no `--mem-target-gib`) makes `model_load` call `ec_preallocate` on every cache: all pieces of the slot limit are made at load by the 4 allocator threads in parallel and `model_load` returns when all are live (`src/expert_cache.c`); nothing is imported afterwards. With the governor the cache grows lazily as in round 2 (`reserve_fresh`, parallel, before a load's slots are taken); the lookahead (`ec_set_piece_ahead`) is removed, and so are its risks (review-2 X2, X3). I did not add allocation after a decode for the governor mode: it is not needed for the cold fixed-cache target, and the governor's cold cells already beat Vulkan.
- Tests (`sycl_gpu` T7, written first and run against the round-2 code, `logs/failfirst-T7.log`: 2 FAILED, 0 of 104 pieces live after load, 104 allocated during the prompt): a fixed-cache model has every piece of its slot limit live after `model_load` (104 of 104) and `allocated` is unchanged across a 1,100-token prompt; a model with a tick has no piece before its first decode. Mutations P1 (pieces left lazy with a fixed cache) and P2 (preallocation with a tick) fail T7 (`logs/mutation-P1.log`, `mutation-P2.log`).
- Cold 1,314-token decode, `ENGINE_GPU_TIMING=1`, alternated with Vulkan, `--cache-mib 8192` (`logs/cold-after-prealloc.log`): SYCL decode 4.05, 3.33, 3.38 s (324, 394, 389 tok/s) with CPU wait for the GPU 0.05 s and enqueue 0.13-0.15 s, prefetch I/O 3.1-3.9 s; Vulkan 4.10, 4.23, 4.49 s (321, 311, 293 tok/s), GPU wait 0.39-0.82 s. Before (round 2, same flags): SYCL 5.6-8.3 s with the GPU wait 0.05-2.1 s. **Load time rises**: 2.2-2.5 s against 0.65 s for Vulkan (the pieces), so the time to the first token is 5.6-6.5 s for SYCL against 4.8-5.2 s for Vulkan in those runs: the import moved from the prompt into the load; 4 or 8 allocator threads made no difference (`load` 2.8-3.7 s in a second set of runs, noisy).
- Memory after load, before the first prompt (`logs/rss-after-load.log`, `-c 131072`): **fixed cache (`--cache-mib 8192`): VmRSS 13.9 GiB, VmLck 13.7 GiB** (5.4 GiB as below plus 104 pieces of 64 MiB = 8.1 GiB); governor mode (`--mem-target-gib 16`): VmRSS 5.44 GiB, VmLck 5.27 GiB, no piece; Vulkan 2.1 GiB (VmLck 19.2 GiB reserved, touched lazily). Breakdown of the 5.4 GiB (review 2, `Y4/review-2/logs/smaps-after-load.log`): KV 2,560 MiB (imported whole) + weights 2,045 + activations 660 + 82 unlocked runtime heap + ~67 small; Vulkan 2,095 = weights 1,985 touched + 82. All of SYCL's extra is locked anonymous memory in RSS, which the governor's reading counts. A fixed cache therefore holds its whole size from the start (the pieces were touched by the first prompt anyway).
- Cold speed (`speed/prefill-by-clock.txt`, 4 reps; **machine throttled in many cells: n per state is small**): 1,314 cold fixed cache, full clock: SYCL 274 (249-280) tok/s n=4 against Vulkan 214 (204-225) n=2 (and 207 throttled n=2). The target (cold 1,314 no slower than Vulkan) is met.

**2. Short prompts (2-63 tokens).** Profile of a 32-token prompt in both builds (`logs/profile-32-before.log`; SYCL steps run one at a time, Vulkan per pipeline): the extra time was the dense matrices. Per prompt SYCL spent about 0.1 s in the DeltaNet matrices alone (round 2 kernels), against about 0.1 s for all of Vulkan's `mm_q8_0`; the routed experts (SYCL 0.13 + 0.12 + 0.12 s over 3 decodes) equal Vulkan's `mm_iq3_s` + `mm_iq4_xs`; attention for n < 64 (per-token calls) costs about 0.02 s of 0.3 s. Round 3 kernel (`mvn_quant`, `mvn_f32_a`, `src/sycl/kernels.cpp`): one launch, a sub-group takes 4 rows (2 for F32) and goes over all inputs of its slice in chunks (2 inputs for Q8_0, 4 for Q6_K and IQ4_XS, 2 for F32), so each row's weights are read once per slice, with sk_mv's lane mapping, adds and sub-group reduction (bit-identical, the unchanged invariance cases and T4 pass). Work-groups also split the inputs into slices (at least 16 inputs each, up to 256 work-groups) so the small F32 matrices fill the GPU. Sweeps (`logs/mvn-sweep-*.log`, microbenchmark `SYCL_CHECK_TIME=1 SYCL_CHECK_INV_ONLY=1`): F32 with 4 inputs spilled and ran 1.1 ms (router, 63 inputs), 2 inputs 0.22 ms; Q8_0 with 2 rows 6 s in a 63-token prompt against 0.4 s with 4 rows; 4 rows with 8 inputs 4.4 s; IQ3_S spills at SIMD32 in every shape tried, so a dense IQ3_S matrix (none in the model; routed IQ3_S experts take `sk_mm_experts`) runs `sk_mv` per input; the slice parameters changed nothing for Q8_0 (compute-bound: 1.1 ms for attn_qkv at 32 inputs, 16 GB/s of weights; the per-sub-block float accumulation of sk_mv's order is the cost).
- Prompt time, 8/32/63 tokens, warm, 4 alternated reps, power on AC (`logs/short-final-summary.log`): SYCL 130 (130-160), 290 (290-300), 450 (440-450) ms; Vulkan 145 (140-160), 370 (290-400), 550 (500-620) ms (Vulkan was throttled in part of this run; in an earlier alternation of 3 reps, `logs/short-try2.log`: SYCL 130/300/470, Vulkan 120/280/500). So SYCL is at Vulkan's time within the noise at 8 and 63 tokens and 20 ms (7%) slower at 32 in the cooler run. Round 2's kernels: 130/350/570 ms. The remaining difference is per-token attention for n < 64 (about 60 us a call, 10 attention layers x n calls, about 20 ms at 32 tokens) which has to stay invariant. Not done: a multi-token variant of the n = 1 attention kernel.
- Spills of the AOT build (`intel_gpu_lnl_m`, from the build's RetryManager/spill warnings): none in the defaults: `mvn_quant<8u,4,32,2,2>` (Q8_0), `mvn_quant<14u,4,16,4,4>` (Q6_K), `mvn_quant<23u,4,16,4,4>` (IQ4_XS), `mvn_f32_a<2,16,4,2>`, the sk_mv defaults, `mm_pre<*,2,2,4,2>` and `mm_quant` defaults, `attn_flash` defaults and `gdn_sg` default. Flagged and not defaults (sweep variants of Y2/Y3): `mm_pre<14u,2,4,4,1,1>` (Q6_K variant 3, spilled ~4), `mm_pre<8u,2,4,4,1,1>` (Q8_0 variant 3, recompiled), `mm_quant<21u,2,4,4,4,1,0,0>` (IQ3_S variant 11), `attn_flash<4,256,16,256>` (spilled ~9), `gdn_sg<4,8,false,false,false>` (the gdn2.comp port, recompiled). Round 2's `mvn_quant<8u,4,32,2,4>` spilled ~4: replaced by the 2-input kernel above.
- Mutations (`logs/mutation-X1.log`): X1 (the small-batch kernel computes each sub-block term as `(int * d_w) * dx`, another arithmetic than sk_mv) fails the invariance cases (6,953 rows of attn_qkv differ at n = 2, and more) and T4. X2 (sub-blocks rotated over the lanes) passes: an equivalent mutant, the sub-group reduction does not depend on the lane order here.

**3-7. Corrections.** The full wait is the default Level Zero v2 adapter's behaviour; with `SYCL_UR_USE_LEVEL_ZERO_V2=0` an event wait returns after its own kernel (`aot/ev-run.log`, review-2 `logs/ev-legacy-adapter.log`). Y5 can use the legacy adapter (to be checked for exactness and speed) with an event wait on the routing, or a second queue for part B, to overlap the shared expert and the handoff; `sk_wait` stays. The rows of `ev.cpp` that did not support the numbers (a barrier or an empty kernel after an 18 ms kernel, ~300 ms) are removed. **Disclosure:** `tests/test_sycl_gpu.cpp` was edited after T4's fail-first log (sha256 a147e870... then 03d55f99...); the reviewer's mutations I2 (attention for n < 64 as one batch) and X1 on the final test source (`Y4/review-2/logs/mutation-I2.log`, `mutation-X1.log`) are its fail-first evidence; this round's I2 and X1 on the final sources fail it again. `tests/verify_reference.sh` in a SYCL build skips (77) only on the "no SYCL GPU" note and fails when the probe dies or does not report `(SYCL)` (runbook updated).

**Tests and gates (final sources, `logs/final-sha256.txt`).** SYCL ctest 13/13 (`logs/ctest-sycl-final.log`), Vulkan 14/14 (`logs/ctest-vulkan-tail.log`, after the last edit of the shared model.c/model.h/main.c). `reference_gpu` margins (`logs/reference_gpu-sycl.log`): routing 0.8421 (Vulkan 0.8378, floor 0.8340), layer cos 0.987189 (0.985313, 0.986164), logit cos 0.994917 (0.993918, 0.995361), top token 1.0; MTP step h cos 0.6926, logit cos 0.8344, top 0.8333. Mutations on the final sources (disposable copy, deleted; logs with sha256 of the mutated file and the tests, `logs/mutation-*.log`): W6, I2, R3, X1, P1, P2 fail a named check; R1 fails T5 in 5 of 5 runs. Not rerun this round: S, W1-W5, A1, A2, F_link, I1 (code they cover is unchanged except `kernels.cpp` and `expert_cache.c` additions; A1/A2 are in `Y4/round-2/logs`).

**Speed** (`tools/bench.py` ENGINE=SYCL ENGINE_BASE=Vulkan, `-c 131072 -b 2048`, 4 alternated reps, per clock state of the timed prompt's window; **the machine was warm and many cells ran throttled**, so n per state is 1-4; `speed/prefill-by-clock.txt`, `speed/gpu-by-clock.txt`): 1,314 warm fixed cache full clock SYCL 454 (393-515) n=2 against Vulkan 320 (293-347) n=2; 1,314 warm governor full SYCL 443 (366-519) against 233; 1,314 cold governor full 159 n=1 against 139 n=1; 8,192 warm fixed full 530 n=1 (505 mixed, 485 throttled n=2) against 316 n=1 (296 mixed n=3); 8,192 cold fixed 439 throttled n=3 / 429 mixed n=1 against 235 mixed n=3; 8,192 warm governor 487 full n=1 against 205 mixed n=1; 8,192 cold governor 295 full n=3 against 189 full n=1. Generation (`bench.py gpu`, tok/s): 8K, 4 more reps (`speed/gen8k/`): SYCL 17.2 (16.7-17.4) n=4 against Vulkan 13.2 (10.0-13.8) n=3 full clock; 32K SYCL 14.0 n=1 full (11.1 mixed n=2) against 12.8 n=1 full; 131K SYCL 9.5 (8.5-10.4) n=2 full against 7.4 mixed n=2; short-prompt generation code 13.5 against 8.6 (mixed), natural 16.7 against 8.5 (mixed), prose 15.9 against 12.2 (mixed). Generation code is unchanged this round (n = 1 is sk_mv); the first 8K cell (SYCL 13.6, n=2, against Vulkan 14.35, n=1) was the machine's thermal state, rerun above. Distance: warm 1,314 fixed 454-530 tok/s is 1.1-1.3 x 400 and needs +32-54% for 700; warm 8K 530 is 1.3 x 400 and needs +32% (round 2 measured 530 and 611 on a cooler machine).

**Not done / limits.** The governor mode's cache still grows lazily (imports during prompts; its cold cells beat Vulkan anyway). Short prompts at 32 tokens may be up to 7% slower than Vulkan in a cool state (attention for n < 64). The load takes about 1.7 s longer with a fixed cache. Speed cells have small n per clock state.

## SYCL Y5a: non-blocking expert prefetch

Round 1. Evidence: `docs/roadmap/sycl-evidence/Y5a/round-1/` (`logs/`, `speed/`, `timing/`, `cmp/`, `mutations/`, `mutate.py`, `submission.json`). Base: HEAD `cdbcbb8` plus the uncommitted Y4 files, built natively before the step (`build/y5a/base-sycl-engine`, `base-vulkan-engine`). Host: AC (`ADP1/online` 1), **busy**: load average 11-26 (an unrelated container stack) in every speed block, GPU `act_freq` 700-1950 MHz sampled, throttle reason `none` except one `pl1` run. Speeds are therefore ranges with n of 3-10, not clean medians.

**Design.** `ec_prefetch` and the new `ec_prefetch_ahead` choose slots and update the tables (map, LRU, `pf_slot`, flags, stats, piece rules) on the decoding thread, append one entry per expert to a read queue in the cache struct and return. The 32 readers claim tasks (entry t/3, part t%3) under `rmu`; per-layer counters of unfinished tasks say what is done. `ec_acquire` waits for the reads of its own layer and the earlier ones (all of them after an `ec_prefetch` run, which it drops whole, and before taking slots for misses); `ec_prefetch_wait`, `ec_prefetch`, `ec_set_slots`, `ec_flush_frees` and `ec_destroy` wait for all. `prefetch_seconds` is the queue's busy time (added at a wait), `prefetch_wait_seconds` the time the decoding thread was blocked, summed in `model_expert_stats`, printed as `N s waited` on the `prefetch` line. `ENGINE_PREFETCH_BLOCKING=1` restores the old behaviour (every prefetch waits). Read-ahead of several layers (`ec_prefetch_ahead`): slots read ahead carry an `ahead` flag, are not victims in `take_slot`, are counted by the room rule (`n_slots - pinned - read ahead - moved`, minus one layer when something is already read ahead, so the next acquire's misses always find slots); an acquire of layer L drops the unused ones of layers <= L only. The SYCL backend (`gpu_prefetch_pump`) queues layers up to il + `PREFETCH_AHEAD` (`ENGINE_PREFETCH_AHEAD`); `src/gpu.c` (frozen) keeps calling `ec_prefetch`, whose next acquire waits for all of it. The stale `sk_mark`/`sk_wait_mark` text is already gone from AGENTS.md in the working tree (no occurrence), so nothing to fix there.

**One ahead against more.** Warm 1,314, `--cache-mib 8192`, alternated, 3-4 reps each (`speed/ab1-3.log`), tok/s median (min-max, n): base 521 (483-544, 10), blocking switch 492 (399-539, 4), ahead 1 525 (385-543, 7), 2 535 (507-540, 7), 3 516 (439-543, 7), **4 542 (501-552, 10)**, 6 527 (489-536, 4), 10 530 (473-547, 3), 14 484 (455-490, 3), 18 450 (340-463, 3). Deeper lookahead takes slots from experts the pass needs soon (prefetched GiB per run 19.4 at 1, 20.4 at 4, 23.2 at 10, 25.1 at 18), so 4 is the default; the differences between 1 and 6 are inside the noise of this host. Note: these runs mix clock states; they were not separated.

**Where the time goes (`ENGINE_GPU_TIMING=2`, warm 1,314, `timing/`).** Base, totals (3 runs): wait for the GPU 0.70-0.80 s, prefetch calls 1.69-2.09 s (the CPU blocked in reads), handoffs 0.001 s; the no-prefetch base run's GPU wait is 1.74-2.10 s (GPU busy). New, per layer, mean over layers 0-21 / 22-39 (ms; wait for GPU, handoff incl. the wait for reads, prefetch-wait part of it, cycle): run 1 45.1 / 48.4, 3.6 / 49.6, 3.6 / 46.8, cycle 48.9 / 98.3; run 2 44.5 / 47.0, 4.8 / 43.8, 4.7 / 41.0, 49.4 / 91.1; run 3 43.2 / 56.8, 0.0 / 28.5, 0.0 / 25.4, 43.3 / 85.6 (sum of cycles 2.84, 2.73, 2.49 s; `prefetch waits` 0.92, 0.84, 0.46 s; the prefetch call itself is 0.002 s). The first 22 layers are cache hits and run at the GPU's pace (43-49 ms a layer); layers 22-39 read 0.4 GiB each at about 3.7-4.4 GB/s, about 85-100 ms, twice the GPU's work for the layer, so the CPU still waits 25-50 ms for them. The overlap is real (the old CPU wait inside prefetch calls, 1.7-2.1 s, is now 0.46-0.92 s of waiting in handoffs, and `sycl_gpu` T8 shows the decoding thread waiting 0.93-0.99 s of 2.1-2.4 s of reads) but the reads, not the GPU, are the bottleneck of those layers: a cycle cannot be shorter than the read time of the layer. Hiding them needs reading layers 22+ during layers 0-21, which asks the 8 GiB cache for slots it does not have without evicting experts it needs (depths 10-18 read more and lose).

**Speed.** `bench.py prefill 3`, SYCL new against base (`speed/bench-*.log`), tok/s median (range): long warm fixed 551 (550-551) against 515 (510-531), n=3 each, p:gpu 1.82 against 2.55 s; long cold fixed 399 (326-402) against 393 (389-394); long warm governor 591 (464-592) against 431 (429-590) (the governor's own decisions differ run to run: hit rate 83.5 / 63.7 / 54.5 in either build, prefetch is off with the governor); long cold governor 137 (136-142) against 138 (129-141); real8k warm fixed 632 (523-643) against 528 (523-636) (the low value is a throttled run in each); real8k cold fixed 637 (522-641) against 616 (510-618); real8k warm governor 487 (433-496) against 481 (480-499); real8k cold governor 341 (326-342) against 323 (322-341). Generation (`bench.py gpu 3`): 8K and 32K and 131K not slower (32K 83.1 (78.8-97.7) against 80.8 (80.7-81.4); 131K 59.8 against 59.2 tok/s; short prompts code/prose/natural prompt and generation equal within 1%); the one SYCL "gpu long prompt" cell (batch 512, no prefetch) reads 247 (247-269) against 267 (248-269) and is the same code in both builds. Vulkan build (frozen), `prefill` long warm fixed 350 (280-357) against 356 (292-402); warm governor 230 (212-249) against 249 (228-251) in 4 reps, where base also showed the 42.7% hit-rate state (228 tok/s) the new build shows in 3 of 4: the governor bimodality, not the prefetch. Vulkan output is byte for byte unchanged (below).

**Distance from 700.** Best sustained warm 1,314 fixed-cache figure in this round 551 tok/s (bench, load 15; 542 median of 10 in the alternation), +7% on this host's base (515-521). 700 needs +27%; the scout-11 estimate of 690 from hiding the 0.75 s of GPU idle was not reached because the idle came from reads that are slower than the GPU's layer, not from serialization alone. The idle that remains is the read time of layers 22-39 beyond the GPU's work, about 0.5-0.9 s per prompt.

**Checks.** `cmp` of stdout and `--dump-logits`, SYCL and Vulkan, long and real8k, `--cache-mib 8192` and `--mem-target-gib 16`, new against base: all 8 pairs identical (`cmp/cmp.log`). ctest SYCL 13/13, Vulkan 14/14. `test_expert_cache` T17 (the plan's T16 a-e plus f, g: acquire, set_slots, back-to-back prefetches, destroy, single-token acquire, an acquire of a lower layer after an `ec_prefetch` run, ahead after `ec_prefetch`) and T18 (read-ahead: two layers ahead, room rule with a pinned layer, slots read ahead are not victims, leaving them alone on an acquire of an earlier layer), each 20 times, 100 clean runs; `sycl_mem` C6 (the same against the piece cache); `sycl_gpu` T8 (rows bit-identical with the blocking switch, ahead 1, 4 and the default; decoding-thread wait under 90% of the read time). Fail-first: T17's first assertion fails with `ENGINE_PREFETCH_BLOCKING=1` (the old behaviour) at the final test source (`logs/T17-failfirst-blocking.log`, sha256 in the log); T18, f, g and C6 fail under the mutations below. Mutations (`mutations/*.log`, final test sources): W1 acquire without the wait, W2 set_slots, W3 prefetch, W3b ahead after an `ec_prefetch` run, W4 wait on claimed instead of finished, W5 entries reading slots from the shared scratch (this replaces "context on the caller's stack": the queue's entries live in the cache struct, so the nearest mutation is entries that point at scratch another call overwrites), W6 single-token acquire, W8 room rule without the pinned layer, W9 victims may be slots read ahead, W10 no layer kept free, W11 ahead waits for its reads (fails `sycl_gpu` T8), W12 acquire waits only for its layer after an `ec_prefetch` run: all caught by `test_expert_cache` (and the piece-cache test for W1, W3, W4, W5, W6). **W7 (flush without the wait) survives and is equivalent:** pieces become pending only in `ec_set_slots`, which waits for all reads first, so a read can never target a pending piece. No ASan build was run for W5.

**Not done / limits.** Two-layer or deeper read-ahead does not beat one by more than the noise (a hot/cold-aware policy that reads layers 22+ while hit layers run, within the cache, is the open part). Speed cells have n of 3-10 under load 11-26, clock states not separated. The per-layer table exists only for the new build (the base has no per-layer timing; its totals are above). The prefetch of the last layer uses `n_output` rows as before.

### SYCL Y5a round 2: read-ahead protection and the per-layer quota

Evidence: `docs/roadmap/sycl-evidence/Y5a/round-2/` (`base-src/` with the round-1 sources and sha256, `logs/`, `mutations/`, `speed/`, `timing/`, `cmp/`, `mutate.py`, `submission.json`). Host as in round 1: AC (`ADP1/online` 1), load average 5-29, GPU clock sampled once after each run (`speed/depth3.log`; no background sampler, rule), so the clock states are not separated; the figures below are medians with ranges.

**Disclosure (review low 2).** Round 1's final `tests/test_expert_cache.c` (84bd8e6e...) was edited after its 03:43 fail-first log (958cd094...: T18, f, g and a removed over-assertion); its fail-first stands on the reviewer's mutations and the `ENGINE_PREFETCH_BLOCKING=1` run (planner's Decision). Round 2's tests ran first against the copied round-1 `src/expert_cache.c` (c3ea6730...) and were not edited after their logs (test sha256 f03b0fa9..., `logs/ff-T*-base.log`).

**Protection (medium).** `ec_prefetch_ahead` marks the resident, unpinned experts of its layer `protect` (not victims, counted in the room rule, cleared by an acquire of their layer or a later one). Room = slots - pinned - read ahead - protected - (one layer when slots of other layers are held; slots of the call's own layer do not trigger it: with the first version the 286-slot cache of layers 34 and 38 got no room and both layers read on demand, 69 and 50 ms handoffs). Test T19 is the reviewer's probe: fails on round 1 (evictions during read-ahead), passes. Engine warm 1,314 misses (warm + timed pass): Y4 821, round 1 depth 4 1,051, round 2 depth 1/2/3/4: 646 / 640 / 639 / 915 (with the heat below; 834-847 before it).

**Quota.** q = (slots - 2 x experts) / layers per cache (8 GiB cache, 40 layers: 136 of 256, 53%). During batches a victim comes from an over-quota layer, the least used expert first, ties the coldest; a batch load into a layer within its quota is kept. The use counts (`heat`, tokens routed per expert, kept in gpu_sycl.cpp; `expert_counts` counts a batch once per expert and was useless as heat) are read live through `ec_set_heat`; they also order the read-ahead candidates. Before the heat the generation hit rate after a cold 1,314-token prompt was 93.7% against 94.1% (Y4); with it 95.0% (2 runs; real8k 94.7 (2 runs) against 93.5 (3 runs); gen tok/s 15.5 / 15.4 against 15.4 / 14.8 over 128 tokens, `speed/gen/`, `speed/gen2/`). T20: 8 layers x 64, slots for 6 layers, two layers ahead, 8 passes: warm-pass reads per layer 0 32 32 32 32 32 32 32 (the base source fails: layers fully cached beside layers read in full); T21 single-token acquires keep the global LRU with the quota on; T22 an acquire using part of a layer's read-ahead frees the rest (R2 `>=` is caught; the round-1 source passes it, the behaviour was there); T23 the least used expert goes first (fails on the base source: no `ec_set_heat`).

**Per-layer table, warm 1,314, `--cache-mib 8192`, `ENGINE_GPU_TIMING=2`** (ms, means over layers 0-21 / 22-39; columns: wait for the GPU, handoff including the wait for reads, prefetch wait inside it, cycle; `timing/`):
- Round 1 (depth 4): 44.3 / 47.3, 0.0 / 30.4, 0.0 / 27.6, cycle 44.5 / 78.0 (sum 2.38 s, 549 tok/s, load 29); second run 52.3 / 51.5, 0.0 / 35.5, 0.0 / 31.7, 52.5 / 88.7 (2.75 s, 476 tok/s, GPU at a lower clock). Layer 31's handoff 107-125 ms.
- Round 2 (depth 2): 41.7 / 43.7, 0.7 / 2.4, 0.6 / 2.4, cycle 44.3 / 47.7 (sum 1.83 s, 713 tok/s); second run 44.4 / 45.0, 0.7 / 0.0, 0.6 / 0.0, 47.0 / 46.4 (1.87 s, 698 tok/s). Longest handoff 14-31 ms. Reads (0.166 GiB a layer) now take less than the GPU's layer: no prefetch wait left in layers 22-39 beyond 0-2 ms.
- Y4 (no table; totals): prefetch calls 1.69-2.09 s blocking, GPU wait 0.70-0.80 s.

**Depth sweep** (`speed/depth3.log`, warm 1,314 fixed, alternated, 4 reps, tok/s median (min-max)): Y4 489 (446-543); depth 1 664 (561-682); **depth 2 687 (656-711)**; depth 3 698 (537-722); depth 4 616 (500-676, 915 misses). Depth 2 is the default (tightest range, fewest reads that evict).

**Prefill, `bench.py prefill 4`, new against Y4** (tok/s median (range), p:gpu s): long warm fixed 687 (458-718) against 514 (440-550), 1.78 against 2.56; long warm governor 495 (325-555) against 381 (373-457); long cold fixed 296 (290-300) against 299 (296-303) (read-bound: 14 GiB from NVMe, p:gpu 1.93 against 4.39); long cold governor 134 (121-147) against 129 (124-146); real8k warm fixed 685 (681-695) against 593 (556-610); real8k warm governor 472 (449-476) against 445 (407-463); real8k cold fixed 496 (489-505) against 487 (479-497); real8k cold governor 312 (303-322) against 315 (312-319). The governor cells do not use the quota or the read-ahead (prefetch off), their differences are the governor's own run-to-run decisions.

**Generation** (128 tokens, `--cache-mib 8192`, code prompt filled to context, 3 reps each, `speed/genfix.log`): 8K 16.4 (16.3-16.5) against 16.4 (16.4-16.7); 32K 14.9 (14.0-15.0) against 15.1 (14.2-15.2); 131K 11.3 (11.2-11.3) against 11.3 (10.3-11.3); hit rate identical to the digit in every cell (96.7 / 96.8 / 96.8%). After a prompt (above) the hit rate is higher. Short prompts (8-63 tokens) take no prefetch and no quota (the first prefetch call switches it on, and prefetch starts at 1,024 tokens): the code path is the Y4 one; bench `gpu code/prose/natural` was not re-run in round 2. Vulkan (same cache code, `ec_prefetch` switches the quota on): long warm fixed 363 (356-390) against 362 (359-362), real8k warm 316 (302-321) against 291 (287-322), generation at 8K 15.7 (10.5-16.1) against 10.5 (10.4-15.3) (clock-state mixed, hit rate 97.8 both).

**Distance from 700.** Warm 1,314 fixed cache: 687 median (656-711) at depth 2 in the sweep, 713 and 698 in the two timing runs, 687 in `bench.py`, against Y4 489-514: the range straddles 700, the median is 13 tok/s (2%) short, the best runs are over. Real8k warm 685.

**Checks.** cmp of stdout and `--dump-logits` against the Y4 builds, SYCL and Vulkan, long and real8k, `--cache-mib 8192` and `--mem-target-gib 16`: 8 of 8 identical. ctest SYCL 13/13, Vulkan 14/14; `test_expert_cache` 50 clean runs; ASan build 20 clean runs (the oneAPI icx runtime with a scratch `munlock` shim, as the reviewer's: the sanitizer makes `munlock` a no-op and `MADV_DONTNEED` then fails on a locked range; gcc's libasan is absent on this host). Mutations on the final sources (`mutations/`): W1, W8, R2, P1 (moved experts not protected), Q1 (quota off), Q2 (quota on single-token), Q3 (victim from a layer under quota), H1 (heat ignored): all caught.

**Not done.** Bench cells have n=4 under load 5-29 and the GPU clock was sampled once per run, not during it, so clock states are not separated. Read-ahead restricted to experts with nonzero recent counts was not needed (reads fit the GPU layer) and not tried. Short-prompt timing was not re-run.

### SYCL Y5a round 3: no starvation at small caches, the quota is SYCL only

Evidence: `docs/roadmap/sycl-evidence/Y5a/round-3/` (`base-src/` round-2 sources with sha256, `logs/`, `mutations/`, `speed/`, `small/`, `cmp/`, `mutate.py`, `submission.json`; sampler `tools/sycl/y5a_ab.py`, a Python thread reading `act_freq` and `throttle/reasons` every 50 ms during each run). Every SYCL table below is one clock state: median `act_freq` 1,950 MHz (the GPU's maximum) in all runs, throttle reasons `pl2` (and `pl4`) set but no frequency drop; the load average was 8-17. Vulkan runs mix clock states (500-1,950 MHz, listed in `speed/vk.log`).

**Room rule (high).** Every `ec_prefetch_ahead` call works inside one budget: pinned layer + slots held for the layers ahead (read ahead and unused, plus protected) + its own loads <= n_slots, and <= n_slots - n_experts when the call is for a layer beyond the next acquire (the cache follows the last acquired local layer, wrapping, so the start of a decode with the pump reading layers 0..depth before acquire 0 is the "next acquire" case). Protection of present experts takes from the same budget in ids order, the rest stay ordinary victims. A call with no budget reads and protects nothing: depth shrinks by itself. Consequence: the next acquire always finds n_experts slots that are free or neither read ahead nor protected, at any cache size from n_experts slots. I tried the reviewer's simpler variant (b), the reserve on every call, first: it starves the engine's small second cache (286 slots, layers 34 and 38 of the model, 217 experts each): warm 1,314 misses 1,259 against 821 and 618 tok/s median (`speed/depth-designb.log`), so design (a) is the one in force (misses 640).

**Quota switch (medium).** `ec_set_quota(c, on)`; only gpu_sycl.cpp calls it, per decode: on for batches of >= 1,024 tokens with prefetch on and no governor, off otherwise. `ec_prefetch` (the Vulkan path) never switches it on, its room and victim rules are the Y4 ones. Vulkan counters (hits, misses, evictions, prefetched) are identical to the Y4 build in every cell: warm 1,314 55,195 / 2,891 / 9,381 / 15,085, real8k warm 109,005 / 2,687 / 35,141 / 45,756, generation 128 tokens after the 1,314-token prompt 47,082 / 2,441 / 5,259 / 9,984 (`speed/vk.log`, 5 reps each, one counter set per cell); stdout and `--dump-logits` byte-identical (below). Vulkan speed: 5 alternated pairs under mixed clock states, medians (tok/s) warm 1,314 prefill 381 against 358, real8k warm 306 against 313, generation after the prompt 11.6 against 11.9 / 11.9 against 12.2 (one run in each build at 500-1,350 MHz drags the means; the code path and the counters are Y4's, so I take these as clock noise but could not separate them at n=5).

**Tests** (`tests/test_expert_cache.c` sha256 187b9f6a..., frozen before the logs; fail-first against the copied round-2 `src/expert_cache.c` 617d0475..., `logs/ff-T*-base.log`): T26 sweep (6 layers x 32 experts, one and two caches, sizes 32, 33, 47, 65, 97, 127, 167, 192, depths 1-4, random routing and heat, decode tokens, shrink to the minimum and regrow, `ec_check` and bytes after every step): dies on the round-2 source ("expert cache has no free slot"), passes; T28 (the reviewer's mechanism: protecting every present expert of a layer beyond the next acquire at 33 slots): dies on round 2, passes; T24 (quota off keeps the Y4 cold-end rule also after `ec_prefetch` calls; quota on keeps batch loads within quota): fails on round 2; T25 (the quota scan skips protected slots), T27 (no read-ahead slot lost, acquire after starved calls works): pass on the round-2 source (the behaviour existed or my scenario does not reproduce the die; M6 and the sweep are their evidence). T20, T21, T23 call `ec_set_quota` through a weak symbol so the same file links against the round-2 source (no `ec_set_quota` there; they are covered by mutations Q1/Q2/M2/M7 on the final source). Mutations on the final source, all caught: W1, W8, R2, P1, Q1, Q2, Q3, H1, M1, M2, M3, M5, M6, M7, S1 (no reserve beyond the next acquire), S2 (protection outside the budget), V1 (`ec_prefetch` switches the quota on); M2, M6, M7 three runs each. `test_expert_cache` 50 clean runs. ASan (oneAPI icx, scratch `munlock` shim as in round 2): 20 runs, **19 clean and 1 failed** on the old RSS check at line 197 (`rss_small < rss_full`, load average 19; the same check failed 2 of 20 in one earlier batch and 0 of 40 in two others; it measures process RSS under the sanitizer runtime and is not touched by this step). ctest SYCL 13/13, Vulkan 14/14.

**Small caches.** `--cache-mib 600 -n 4 -c 8192` on `long.ids`: round-2 build dies ("expert cache has no free slot"), the final build runs at depths 1, 2, 3 and 4 with stdout and logits identical to the Y4 build. `--mem-target-gib 4` (`ENGINE_GOV_LOG=1`, budget 1,277 MiB, cache pool 2.03 GiB at the end, hit rate 5.7%) runs to the end; I did not see the log say "floor" explicitly, so "at its floor" is the budget being below the minimum, not a printed state.

**Depth** (`speed/depth.log`, warm 1,314 fixed cache, 4 reps alternated, 1,950 MHz, tok/s median (min-max), misses): Y4 544 (414-556), 821; depth 1 702 (629-720), 646; depth 2 749 (617-769), 640; **depth 3 757 (745-765), 639**; depth 4 736 (665-749), 915. Depth 3 is the default (fastest and tightest; the sweep and the 600 MiB run pass at every depth).

**Prefill SYCL against Y4** (`speed/main1.log`, `main2.log`, 4 reps alternated, tok/s median (range), all at 1,950 MHz): long warm fixed 767 (760-776) against 554 (544-559); long cold fixed 389 (303-400) against 384 (300-395); long warm governor 450 (449-500) first run, then 592 / 583 / 586 / 588 / 585 against Y4 587 / 583 / 581 / 414 / 590 in a 5-rep rerun (`speed/gov.log`; the governor's own eviction timing is bimodal in both builds, the quota and read-ahead are off there); long cold governor 131 (125-142) against 133 (126-146); real8k warm fixed 737 (708-750) against 595 (552-641); real8k cold fixed 624 (599-637) against 550 (532-565); real8k warm governor 479 (465-504) against 490 (410-511); real8k cold governor 334 (323-361) against 330 (323-338).

**Generation** (128 tokens, 4 reps, 1,950 MHz, `speed/gen.log`): after the 1,314-token prompt 16.9 (16.8-17.0) against 16.7 (16.7-16.7) tok/s, hit rate 95.0% against 94.1%; after real8k 15.9 (15.9-16.2) against 15.9 (15.7-16.1), hit rate 94.6% against 93.5%. Filled to a context (`speed/fill.log`, 3 reps): 8K 17.6 against 17.6, 32K 16.1 against 16.2, 128K 12.1 (10.8-12.2) against 12.1, hit rate 96.7 / 96.8 / 96.8% in both. Short prompts, warm, 4 reps (`speed/short.log`; the clock was not sampled for these): 8 tokens 130 ms in both, 32 tokens 300 ms in both, 63 tokens 460-510 against 460-530 ms.

**Distance from 700.** Warm 1,314 fixed cache: depth 3 median 757 (745-765), 8% above 700 (Y4 544). Real8k warm 737. Cold prompts stay NVMe-bound (389 and 624).

**Checks.** cmp of stdout and `--dump-logits` against the Y4 builds, SYCL and Vulkan, long and real8k at `--cache-mib 8192` and `--mem-target-gib 16`, and long at `--cache-mib 600`: 10 of 10 identical (`cmp/cmp.log`).

**Not done.** The Vulkan speed pairs could not be separated by clock state. The mechanism cases T25/T27 pass on the round-2 source. "Next acquire" is tracked by the last acquired layer; an acquire order that jumps (not the engine's) can make a call look like the next acquire: the sweep covers the pump pattern, not arbitrary orders.

### SYCL Y5a round 4: any acquire order, depth from the cache size

Evidence: `docs/roadmap/sycl-evidence/Y5a/round-4/` (`base-src/` round-3 sources with sha256, `logs/`, `mutations/`, `preload/`, `small`-size tables under `speed/`, `cmp/`, `mutate.py`, `submission.json`). The round was cut off by a usage limit and finished in a second session; every source file was unchanged between the checks listed here (test sha256 586a2e57..., `logs/test-frozen.sha256`). **Load and clock.** `tools/sycl/y5a_ab.py` (a measurement script, now in the allowed files; it alternates builds, samples `act_freq`/`throttle/reasons` every 50 ms in a Python thread and records the load average before and after each run; configs `long-warm`, `real8k-cold`, `-gov`, `-gov4`, `fillNk`, `long-gen`, `p8/p32/p63` select the cell, `AB_CACHE`, `AB_N`, `AB_REST` the cache size, generated tokens and pause) is the source of every table. The host was never quiet: the load average of the runs was 5-36 (an unrelated container stack), so **every cell is a loaded block**; per the lead's decision no run was repeated for that, builds alternate within one session, and the clock state (median `act_freq` 1,300-1,950 MHz per run, listed in the logs) is given per cell range. There was no quiet (load <= 3) window, so no quiet set exists. Noise at this load: about +-8% between runs of one build (e.g. Y4 at 2,048 MiB 322-412 tok/s over 6 reps). Review-3's measured figures at 1,900-1,950 MHz under load 8-15 (warm 1,314 about 618 vs Y4 506, real8k warm about 600 vs 557 tok/s) sit next to round 3's 757/737 vs 544/595.

**Acquire order (high).** The cache keeps `expect`, the cache-local layer the next acquire should be (default 0; every acquire sets layer + 1, wrapping; `ec_expect_next` sets it, gpu_sycl.cpp calls it with 0 for every cache before the first read-ahead call of a batch). The read-ahead call for `expect` gets the full room n_slots - pinned - held, a call for any other layer reserves one layer. An `ec_acquire` of a layer other than `expect` first waits for all reads and drops every read-ahead slot and every protection (`ec_readahead_dropped`, printed by `ec_destroy` under `ENGINE_GPU_TIMING`), so the rule holds whatever the order. Invariant: an acquire of `expect` finds n_experts slots that are free or neither read ahead nor protected, at any cache size from n_experts slots and any depth; any other acquire sees the whole cache. Engine: the reproduction (`--cache-mib 600 -n 4 -c 8192 -b 2048 --preload-mib 8`, counts files counts-gen.bin, l0.bin, l1.bin of review-3) runs at `ENGINE_PREFETCH_AHEAD` 1, 2, 3, 4 and the default, stdout identical to the Y4 build, dropped count 0 in all 15 runs (`preload/summary.txt`); with the expect-next call removed from gpu_sycl.cpp (mutation X2) the same runs report 129 and 132 dropped slots.

**Callers of `ec_acquire` / `ec_prefetch_ahead`.** model.c:576 `model_preload`: layers with picks only, out of order, single-token mode, before any read-ahead (the net finds nothing held); model.c:1411 CPU forward (also rollback/verify and the MTP head, which go through it): layers 0..L-1 in order; gpu_sycl.cpp:272 handoff: in order, `expect` set to 0 at the start of the pass; gpu_sycl.cpp read-ahead call in `gpu_prefetch_layer`: increasing layers from the pump; src/gpu.c:885, 1408, 1428 (Vulkan): in order, never `ec_prefetch_ahead` (only `ec_prefetch`, gpu.c:930); prompt cache restore: no acquire. Two caches: the engine builds that layout (the model's 286-slot second cache holds layers 34 and 38); T26 runs a two-cache shape (layers split by parity) and the engine runs use it.

**Depth rule (medium).** `cache_policy` in gpu_sycl.cpp, per cache at the start of a decode, w = slots / experts per layer: depth = min(`PREFETCH_AHEAD` 3 or `ENGINE_PREFETCH_AHEAD`, max(1, floor(w) - 2)) (pinned layer + d layers ahead + one acquire reserve = d + 2 layers); the quota is on when q = (slots - 2 x experts) / layers >= experts / 8, else off; `ENGINE_PREFETCH_AHEAD=0` (or `ENGINE_SYCL_CLASSIC_BELOW=w`) uses the Y4 pattern (`ec_prefetch`, one layer). The 600 MiB cache (424 slots, w 1.7) gets depth 1, quota off; 2,048 (w 5.7) depth 3, quota off (q 23); 4,096 (w 11) and 8,192 depth 3, quota on. Size table, warm 1,314 (`speed/size*-long.log`, 3 reps alternated, tok/s median (range), prompt GiB read by demand; all loaded, load 17-36): 600 MiB: Y4 403 (392-443), final 398 (395-413), forced depth 1/2/3/4 415/425/436/427 (the rule caps them all at 1; the bypass build D1 with the rule removed, depth 3: 232 tok/s and 10.58 GiB read against 336 and 2.37 in the same session, `speed/d1mut.log`); 2,048: Y4 373 (322-412, 6 reps), final 388 (310-411); 4,096: Y4 387 (377-420), final 435 (424-442); 8,192: Y4 401 (316-440), final 563 (450-607), depths 1-4: 580, 598, 537, 512. Real8k warm (`speed/size*-r8k*.log`): 600: Y4 469 (461-479) then 412 (373-474) in a second set, final 454 (401-457) then 446 (393-488), Y4-pattern mode 454 (437-477), 13.17 GiB read against 12.90 (hit 72.8 against 73.4%); 2,048: Y4 444 (370-477), final 489 (448-514); 4,096: 431 (311-462), 460 (298-554); 8,192: 544 (430-554), 520 (422-566). **Not proven faster or equal everywhere:** at 600 MiB the final build reads 2% more (13.17 vs 12.90 GiB, real8k) and its medians sit 0-5% under Y4's in four of five 600 MiB sets, inside the +-8% noise; at 8,192 MiB real8k warm the final median is 4% under Y4's in one set (520 vs 544) while an earlier set showed 737 vs 595. I report the table and did not find a depth that removes the 2% at 600 MiB.

**Governor and cold** (3 reps, `speed/main1.log`, `main2.log`, `gov4b.log`, load 14-25): long cold fixed 262 (261-275) vs Y4 149 (87-168, Y4 at 600-1,550 MHz in that set); real8k cold fixed 481 (445-502) vs 452 (432-485); long warm governor 16: 308 (290-370) vs 322 (305-326); cold governor 16: 121 (114-134) vs 85 (66-112); real8k warm gov16 329 (309-357) vs 337 (313-341); real8k cold gov16 209 (185-241) vs 210 (201-210); long warm governor 4 (prefetch and quota off): 263 (238-266) vs 283 (253-285) in 3 reps, 249 (242-297) vs 252 (206-274) in a 6-rep rerun with identical hit rate and GiB read (10.83); real8k warm gov4 317 (305-330) vs 307 (306-315).

**Generation** (128 tokens, 1,950 MHz mostly, load 7-17, `speed/gen.log`, `fill.log`): after the 1,314-token prompt 14.4 vs 13.9 tok/s median, hit rate 94.9 vs 94.1%; after real8k 13.1 vs 12.6, 94.6 vs 93.5%; filled to 8K 14.3 vs 14.0, 32K 13.5 vs 13.6, 128K 9.2 vs 9.7 (3 reps each, hit rate 96.7 / 96.8 / 96.8% in both). Short prompts (`speed/short.log`, 5 reps, the GPU idle between runs so the sampled clock is 450-700 MHz): 8 tokens 0.12-0.15 s both, 32 tokens 0.29-0.32 vs 0.29-0.48, 63 tokens 0.44-0.58 vs 0.44-0.49 s.

**Vulkan** (`speed/vk.log`, `vkgen.log`): `--stats` cache counters (hits, misses, evictions, prefetched) identical to the Y4 build in every run: warm 1,314 55,195 / 2,891 / 9,381 / 15,085, real8k warm 109,005 / 2,687 / 35,141 / 45,756, generation after the prompt 47,082 / 2,441 / 5,259 / 9,984; stdout and logits byte-identical. Speed, 5 alternated pairs under load 6-17 and clocks of 1,000-1,950 MHz: prefill warm 1,314 386 vs 371, real8k warm 282 vs 289; generation after the prompt 10.7 vs 12.1 and, over 8 further pairs, 10.3 vs 11.8 tok/s median with overlapping ranges (8.6-14.1 vs 8.8-13.9). **I cannot show the Vulkan generation is not slower:** the cache behaviour and counters are Y4's (the quota is off, `ec_prefetch` keeps the Y4 rules), the spread of both builds is +-25% at this load, and the medians favour Y4 by 10-13% in both sets.

**Tests** (`tests/test_expert_cache.c` sha256 586a2e57...; fail-first against the copied round-3 `src/expert_cache.c` 8294fb26...): T26 now adds the `--preload-mib` pattern (a single-expert non-batch acquire of a random layer before each pass), 5 seeds, quota off and on, depths 1-4, sizes from n_experts up: dies on the round-3 source ("expert cache has no free slot"), passes; T29 (an out-of-order acquire drops 64 read-ahead slots, counted, and the next passes succeed) and T31 (the call for the expected next acquire gets the full room mid-pass and after the wrap) need `ec_expect_next` / `ec_readahead_dropped`, which the round-3 source lacks (weak symbols: the log shows the assertion on the missing API; N1-N4 and X1 on the final source are their evidence). Mutations on the final source, all caught: W1, W8, R2, P1, Q1, Q2, Q3, H1, M1, M2, M3, M5, M6, M7, S1, S2, V1, N1, N2, N3, N4, X1 (N2 and N4 three runs each); X2 (engine, expect-next call removed) raises the dropped count to 129 / 132; D1 (depth rule bypassed) shows 232 vs 336 tok/s and 10.58 vs 2.37 GiB at 600 MiB. `test_expert_cache` 50 clean runs (about 6 s each); ASan (oneAPI icx, scratch `munlock` shim) 20 of 20 clean this time (the old RSS assertion at line 197 flaked in earlier rounds under load; it did not here, load 26). ctest SYCL 13/13, Vulkan 14/14. cmp of stdout and `--dump-logits` against the Y4 builds: 10 of 10 (SYCL and Vulkan, long and real8k at 8,192 and `--mem-target-gib 16`, long at 600) plus SYCL long at 600, 2,048 and 4,096 (`-n 4 -c 8192`) and the 15 preload runs.

**Not done / limits.** No quiet-host figures. The 600 MiB and 8,192 MiB real8k cells are within noise of Y4 but not shown equal; Vulkan generation not shown equal. The `--mem-target-gib 4` run stays the governor-at-low-target cell (prefetch and quota off). The round-3 text "whatever the cache size and the depth" is replaced by the condition above (acquire of the expected layer; any other acquire drops the read-ahead).

### SYCL Y5a round 5: one ordering key, the safety net tested with slots held

Evidence: `docs/roadmap/sycl-evidence/Y5a/round-5/` (`base-src/` round-4 sources with sha256, `logs/`, `mutations/`, `acc/`, `counts/`, `forced/`, `preload/`, `cmp/`, `speed/`, `forced-depth.diff`, `mutate.py`, `submission.json`). Speed method (Lead decision): `tools/sycl/y5a_ab.py` now alternates the builds with the order swapped on odd reps, samples `act_freq` every 50 ms, records the load average before and after each run, and has an `ana` mode (`y5a_ab.py ana LOG NEW BASE`: paired new/base ratio of the median, bootstrap 95% CI, exact sign-flip permutation p; a cell is *slower* when the CI lies wholly below 1 and p < 0.05). The host was loaded in every block (load 6-36, an unrelated container stack); builds alternate in one session, so the runs are valid. Pairs per cell: 4 for the tables, 8 for close calls. With 4 pairs the smallest possible permutation p is 0.125, so a 4-pair cell cannot be called "faster" or "slower" by the rule, only "not distinguishable"; the ratios and CIs are given for that reason.

**Ordering key (medium 1).** `g->key[layer * E + e] = (m->expert_counts << 32) | session token count`, rebuilt at the start of a batch that reads ahead and updated in the handoff. The read-ahead candidates are ordered by it (descending, then id), the cache's quota takes the lowest key of an over-quota layer first (`ec_set_key`), and the cache keeps no other order. The persistent counts (a loaded `--expert-counts` / `--prompt-cache` file, as in Y4) therefore come first, the session's counts break ties. 600 MiB, cold 1,314-token prompt (`-n 4 -c 8192 -b 2048 --stats`), fresh copy of the counts file for every run (`counts/fresh-copy-runs.txt`, 3 runs each, deterministic): with the counts file Y4 hit 79.1% / 2.45 GiB read, round 4 69.2% / 3.60, final 79.1% / 2.45; without a file all three 69.2% / 3.60. **The engine rewrites the counts file it was given at exit**, so every run with `--expert-counts review-3/preload/counts-gen.bin` (also rounds 3-5 of the executor and the reviewers) changed it: the 2.39 GiB / 79.6% of the review (original file) was reproduced by my first run of this round (Y4 and final both 2.39 / 79.6), and the file read 2.45 / 79.1% after more runs. I cannot restore the original; `counts/counts-gen.snapshot.bin` (sha256 in `counts/SHA256`) is the file as it was at the end, and the reviewer's `l0.bin` and `l1.bin` were rewritten the same way (their runs still work, they now hold counts in other layers too). The counts-file speed cells below ran on that shared, drifting file (GiB read varies 2.38-2.47 between reps in Y4 and final alike); fresh copies per run would have been better.

**Real8k warm at 600 MiB** reads 12.91 GiB against Y4's 12.90 GiB (hit 73.4% both); that is +0.01 GiB, so the "<= 12.90" criterion is missed by 0.1% in the printed figure, while the whole run's demand misses are lower (22,657 vs 23,209 over warm + timed pass: hit 70.1 vs 69.4%).

**Size table** (`speed/s600..s8192.log`, `c600`, `c8192`, 4 pairs, final vs Y4; ratio of median prompt tok/s [CI], p; GiB read and prompt hit equal to Y4's in every cell unless noted; all not distinguishable). No counts file, 600 MiB: long cold 1.109 [0.764-1.258], long warm 1.017 [0.985-1.145], real8k cold 1.004 [0.937-1.076] (14.11 vs 14.87 GiB read, hit 70.9 vs 69.3%), real8k warm 0.998 [0.949-1.065]; 2,048: 0.983 [0.792-1.074], 1.031 [0.964-1.327], 1.061 [0.941-1.120], 1.093 [1.031-1.209] (4/4 pairs faster, p 0.125); 4,096: 1.055 [0.750-1.933], 1.160 [1.078-1.314] (4/4), 1.002 [0.978-1.022], 1.012 [0.967-1.118]; 8,192: 1.127 [0.890-1.628], 1.096 [0.914-1.240], 0.951 [0.756-1.136], 1.035 [0.977-1.183]. With the counts file: 600 MiB long cold 1.032 [0.962-1.085], long warm 0.956 [0.887-1.039], real8k cold 0.985 [0.963-1.061], real8k warm 0.989 [0.974-1.014]; 8,192: 1.057, 1.149 [1.111-1.626] (4/4), 1.063, 1.034 [1.004-1.109] (4/4). Against round 4 at 2,048-8,192 (same logs, `ana new r4`): ratios 0.95-1.02, none distinguishable (8,192 long warm 0.951 [0.814-1.028], 1/4 pairs faster). **Close calls, 8 pairs** (`speed/p600`, `pc600`, `p8192`, `cl600`): 600 MiB long warm 0.971 [0.945-1.035] p 0.594; with the counts file 0.958 [0.945-0.995] p 0.234 (final faster in 1 of 8 pairs); real8k warm 600 1.020 [1.009-1.056]; real8k cold 8,192 0.945 [0.810-1.130]; classic mode (the Y4 call) at 600 long warm 0.988 [0.863-1.007] p 0.102. By the rule none is slower; but long warm at 600 MiB is below 1 in 7 of 8 and 7 of 8 pairs and its CI upper bound is under 1 with the counts file: I read it as a small real gap of 3-4% that the permutation test, dominated by two outliers, does not confirm, and I did not find its cause (the Y4 pattern gives the same, so it is not the depth rule).

**Governor** (`speed/gov.log`, 4 pairs, prefetch and quota off): `--mem-target-gib 16` long cold 1.086, long warm 1.086 [0.828-1.160], real8k cold 0.984, real8k warm 0.951 [0.870-1.036]; `--mem-target-gib 4`: long cold 1.029 [1.004-1.043] (4/4), long warm 1.189 [1.024-1.383] (4/4), real8k cold 0.993, real8k warm 0.950 [0.928-1.078]; none distinguishable.

**Generation** (128 tokens, 6 pairs, `speed/gen.log`, then `genfinal.log` on the final build): after the 1,314-token prompt 14.4 vs 14.6 tok/s (ratio 1.000 [0.941-1.087]; final build 12.7 vs 13.3, 0.988 [0.908-1.019]), gen hit 94.9 vs 94.1%; after real8k 13.7 vs 14.2 (0.995; final 0.993), 94.6 vs 93.5%; filled to 8K 15.5 vs 15.3 (0.998; final 1.006), 96.7% both; 128K 2 pairs 1.006, 96.8% both. **Filled to 32K, 8 pairs, the first set was a real call: final 13.2 vs Y4 14.2 tok/s, 0/8 pairs faster, ratio 0.988 [0.912-0.991], p = 0.008, i.e. SLOWER by the rule** (`speed/fill32.log`). The gpu_sycl.cpp of that run rebuilt the 10,240-entry ordering key at the start of *every* decode, single tokens included; I moved the rebuild inside the batches that read ahead (it is only used there) and repeated the 8 pairs: 13.7 vs 13.6, ratio 1.028 [0.966-1.040], 6/8 faster, p 0.81 (`speed/fill32b.log`; round 4's build in the same session 0.998). I cannot show the rebuild was the cause of the first result (10,240 64-bit stores per token should cost microseconds), only that the slowdown did not reproduce after the change; treat 32K as the cell to watch. Short prompts (6 pairs, `speed/short.log`): 8 tokens 0.14 vs 0.15 s, 32 tokens 0.32 vs 0.33, 63 tokens 0.49 vs 0.49.

**Vulkan** (`speed/vk.log`, 6 pairs): `--stats` cache counters identical to the Y4 build in every run (warm 1,314 55,195 / 2,891 / 9,381 / 15,085; real8k warm 109,005 / 2,687 / 35,141 / 45,756; generation after the prompt 47,082 / 2,441 / 5,259 / 9,984), speed not distinguishable (generation after the prompt 12.0 vs 12.5 tok/s, ratio 1.008 [0.863-1.087]; warm 1,314 0.946 [0.822-1.374]; real8k warm 1.037 [0.882-1.187]).

**Safety net tests (medium 2).** T32 (`tests/test_expert_cache.c`, sha256 884976ff...): the PRELOAD pattern without `ec_expect_next` (a single-expert acquire of a random layer, then a pass whose first pump reads ahead before acquire 0), the MID pattern (an out-of-order acquire in the middle of a pass) and both, depths 1-4, quota off and on, the eight sizes from 32 slots up (32, 33, 47, 65, 97, 127, 167, 192) at 6 layers x 32 experts, 6 passes each, `ec_check` and bytes after every step, 192 configs, 25,758 read-ahead slots dropped by the net per run, about 7 s per run (the whole file about 9 s; 50 runs take 8 minutes). T26 kept (the preload pattern with `ec_expect_next` before every pass). On the round-4 source the case passes (the net exists there, so there is nothing to fail first: its evidence is the mutations). Mutations on the final source with `mutate.py` (adapted from review-4's rmut4.py: same edits, built into a scratch copy of the tree, the test binary run 3 times): CONTROL passes; Xa (net keeps protections), Xe (net does not wait for in-flight reads) and X1 (net removed) fail ctest in 3 of 3 runs each; Xe fails the T32-only run 10 of 10 and the whole file 10 of 10 (`mutations/Xe-rate.txt`), X1 fails `EC_TEST_ONLY=32` on its own (`mutations/X1-only32.log`); Xb, Xc, Xd caught; round 4's set (W1, W8, R2, P1, Q1-Q3, H1, M1-M3, M5-M7, S1, S2, V1, N1-N4) all caught. T23 and T25 now need `ec_set_key` (weak symbol: they fail on the round-4 source on the assertion for the missing API).

**Depth runs forced at 600 MiB** (not shipped: the final source with `int d = (int)layers_worth - 2;` replaced by a fixed 2, 3, 4, `forced-depth.diff`; `build/y5a/fdN-engine`): `--cache-mib 600 --preload-mib 8` with counts-gen.bin, l0.bin and l1.bin, rc 0, no "no free slot", stdout identical to Y4, 9 of 9 (`forced/summary.txt`). The round-4 preload runs at 600 MiB ran at depth 1 by `cache_policy` (gpu_sycl.cpp:344-346) whatever `ENGINE_PREFETCH_AHEAD` said; review-4 ran real depths 2-4 at 2,048 and 4,096 MiB and the fixed-depth-3 build at 600, this round's forced builds cover 600 MiB at 2, 3, 4. The normal build at depth 1, 3 and the default, same three files: rc 0, identical, 0 dropped (`preload/summary.txt`, 15 + 9 runs).

**Checks.** cmp of stdout and `--dump-logits` against the Y4 builds: SYCL and Vulkan, long and real8k at 8,192 and `--mem-target-gib 16`, long at 600 with and without counts-gen.bin: 12 of 12, and the six SYCL ones again after the last gpu_sycl.cpp edit (`cmp/cmp.log`). ctest SYCL 13/13 (again after the last edit) and Vulkan 14/14. `test_expert_cache` 50 clean runs, ASan (icx, scratch `munlock` shim) 20 of 20 clean (the old RSS flake did not appear). **Not done / limits.** Original counts files lost (above). No quiet host (load >= 6). The 600 MiB long-warm gap of 3-4% is unexplained. Real8k warm 600 MiB reads 12.91 vs 12.90 GiB. The speed tables were measured on the build before the key-rebuild edit, except `genfinal`, `fill32b`, the cmp/ctest/preload reruns and the acceptance reruns, which are on the final one.


## SYCL Y5b: routed-expert kernels, gate+up in one launch, ordering-key tests

Evidence: `docs/roadmap/sycl-evidence/Y5b/round-1/` (round 1), `round-2/` (rework) and `round-3/` (T10 third group, R4). Base: HEAD cdbcbb8 with the uncommitted Y4 + Y5a work (`round-1/fingerprint-before.txt`, `round-1/base-src/`, `round-2/base-src/`). Every timing below is from a log in those directories; all engine and kernel runs were under host load 3-22 from another session (load average and GPU clock recorded per run; the layer logs say `clk_med`; the figures here are medians of runs with clock median 1,950 MHz unless stated; ADP1/online = 1).

**What stays in the variant table** (`sk_mm_variant_name`, kernels.cpp `MM_QUANT_VARIANTS`, all run against the CPU by `check_experts` in ctest `sycl_kernels`): 16 `mm_expert<T,1>` = the default expert kernel (`MM_FUSED_EXPERT_DEF`; the base design plus the second weight table of the fused gate+up launch); 17 hybrid (`mm_expert_hybrid`: single-tile experts with 16, chains of up to 4 tiles by `mm_expert_shared`); 18 `mm_expert<T,2>` at 256 GRFs; 19 `mm_expert<T,2>` at 128 GRFs; 20, 21 `mm_expert_down` (decode-once over K, work-groups of 1 and 2 sub-groups); 22, 23 the same behind `mm_expert<T,1,true>` for single-tile experts. 17-23 are sweep-only, never picked. The shipped `sycl_kernels` was run 20 times (`round-2/hang/exit-codes.txt`, all exit 0; runs 1-12 with `SYCL_CHECK_NMAX=64`, runs 13-20 the full test); round 1's two unfinished sweep runs of the early NT=2/3 builds did not recur, their cause is unknown, NT=3 and NT=4 were dropped and are not quoted.

**Decode each expert once per batch: measured, not shipped.** The base kernel (1x4 kb4, 16 sub-groups of 8 rows, one 64-member tile each) decodes an expert's weights again for every tile. Layer 18 (fixture `tests/data/experts-l18-1314.i32`, 1,314 tokens, 311 tiles for 217 experts, 94 second-or-later tiles; real8k = `build/scout-12/r8k-b1.i32` layer 18, 2,048-token batch, sha256 in `round-2/dumps.sha256`), per-matrix medians gate / up / down in ms (`round-2/layer18-*.txt`, `layer18-summary.txt`; `tools/sycl/y5b_layer.sh out "16 17 18 19" 3` reproduces them from the built `sycl_kernels`):

| variant | fixture | real8k 2,048 |
|---|---|---|
| 16 default | 6.2 / 6.0 / 7.0 (3.6 / 3.7 / 3.1 TOPS) | 8.4 / 8.3 / 10.0 (clock 1,950; 9.1 / 8.9 / 10.5 below it) |
| 17 hybrid | 7.5 / 7.6 / 7.4 | 11.8 / 11.3 / 13.6 |
| 18 NT=2, 256 GRFs | 7.4 / 7.3 / 8.2 | 9.6 / 9.6 / 11.5 |
| 19 NT=2, 128 GRFs | 58 / 58 / 51 | 89 / 85 / 74 |
| 20 / 21 decode-once over K (all experts), gate-up K=2,048 | 51 / 51 / down 21; 62 / 61 / down 16 | not run |
| 22 / 23 decode-once over K behind single-tile 1x4 | 24 / 24 / **9.5**; 29 / 29 / **9.2** | 22: 45 / 45 / **28.9** |

The gate and up columns of 20-23 run the down design at K = 2,048 and are not the proposal; the decode-once down trial is the `down` column: 9.2-9.5 ms against 7.0 ms for the default on the fixture (3 alternated rounds, each slower by 30%) and 28.9 against 10.0 ms on the real8k batch. It is slower, so it stays sweep-only (a paired 8-pair run was not needed to see a 30-190% loss). Local memory a sub-group needs for the down K = 512: IQ4_XS 4,096 (int8) + 512 + 512 = 5,120 B; Q6_K (two A halves) 8,192 + 512 + 1,024 = 9,728 B; layer 18's down is IQ4_XS (layers 34 and 39 have Q6_K down). With one sub-group per work-group that is 5 KB of the Xe core's local memory per resident sub-group; occupancy was not measured separately (`dpas=4`, 128 GRFs, no spill in the IGC dump); the real8k batch's hottest experts have up to 40 tiles that this design runs one after the other on one sub-group per row group, which is where it loses most.

**IGC dump** (JIT build, `ENGINE_SYCL_TARGET` empty, `NEO_CACHE_PERSISTENT=0 IGC_ShaderDumpEnable=1`, `round-2/igc-summary.txt`; SIMD16 throughout): `mm_expert<T,1>`, `<T,1,true>`, `mm_expert_shared`, `mm_expert_down` all 128 GRFs, spill 0. `mm_expert<T,2>` at 256 GRFs: 256 GRFs, spill 0. At 128 GRFs IGC first compiles a spill-free kernel with 2-4 `dpas` (the AOT log shows at most a `RetryManager` line), then recompiles with 3,520-4,864 B of spill (IQ4_XS 3,520, Q8_0 3,712, IQ3_S 4,160, Q6_K 4,864 per thread): the slowdown (58 vs 6 ms) is private-memory traffic from the spill, which the AOT log may not print at all (the 128-GRF NT=2 Q8_0/IQ3_S/IQ4_XS kernels spill 3.5-4.2 KB and print nothing; the warning set differs between builds of unchanged kernels): the JIT IGC dump (`tools/sycl/igc_summary.sh`) is the check. The accumulators of one tile are four 8x16 fp32 `jm_cf` = 4 x 8 = 32 GRFs (64-byte GRFs), two tiles 64, so NT=2 does fit 128 GRFs by this count; IGC does not manage it with the rest of the kernel live, and 256 GRFs halves the resident threads (18 is 20% slower than 16).

**Gate + up in one launch** (`sk_mm_experts2`, one `pack_inputs`; the second table runs in the second half of the row groups and writes its own output): `sk_mm_experts2` against two `sk_mm_experts` launches on layer 18, same inputs, medians of 12-15 timings per cell: fixture 12.30 -> 11.84 ms (-3.8%, fused faster in 11 of 15), second fixture log 12.10 -> 11.64 ms, real8k 18.03 -> 16.77 ms (-7%, 10 of 15). It stays the default. Mixed gate/up types or row sizes run two launches (`sk_mm_experts2` takes both types and row sizes); the engine itself rejects different gate/up types at load (gpu_sycl.cpp), so that path serves other callers.

**Ordering key.** `sk_order_key(persistent_count, session_heat)` (sycl_kernels.h) builds the key at both gpu_sycl.cpp sites. ctest `sycl_gpu` T9 is a unit test of the helper only (K1 heat-only and K2 counts-only helper fail it). T10 checks what the engine holds, in three groups (routed in the last pass; earlier heat, not routed; never routed, heat 0, rebuilt only by the pass-start rebuild): `gpu_sycl_order_key` (gpu_sycl_test.h) returns the key and heat for any (layer, expert); with nonzero preloaded `expert_counts`, after a 1,100-token random pass and a second 1,024-token pass over four distinct tokens, every key must equal `sk_order_key(counts, heat)`, with 4,008 experts routed in the last pass (handoff site) and 4,188 with earlier heat and not routed in it (rebuild site) of 10,240. Round 3 added a third group: 2,044 experts never routed this session (heat 0), whose key must be `counts << 32` (the pass-start rebuild is their only writer). Mutations at the call sites, 3 runs each, all fail T10: R4 (the rebuild deleted; round 3), R2 (handoff, heat-only), R3 (rebuild, heat-only), R2c, R3c (counts-only). The round-1 tree passes T10 by design (`round-2/t10-roundtwo-tree.log`).

**Tests and mutations** (logs and test sha256 in `round-1/` and `round-2/mutations/`): `check_y5b`: every row bit-identical for tiles of 64, 17, 40, 3 members and `sk_mm_experts2` equal to two launches bit for bit (layers 0, 34, 39, 273 and 556 members); `check_y5b_mixed`: gate/down tensor pairs of different types (IQ3_S + IQ4_XS on layer 0, IQ3_S + Q6_K on layer 34, IQ4_XS + Q6_K on layer 39; all read Q8_K inputs) through `sk_mm_experts2` equal two launches. Caught (round 3, `round-3/`: R4, R2, R3, R2c, R3c 3 of 3, K1, K2 1 of 1, ctest SYCL 13/13, Vulkan 14/14, cmp identical): E1 (second tile decodes nothing), E2 (member offset, shared kernel), E3 (gate/up outputs swapped), E4 (up uses gate weights), E5 (wrong member offset for later tiles, decode-once down kernel), M5 (mixed types run the fused kernel with the gate type), K1, K2, R2, R3, R2c, R3c, R4, F_link. ctest: SYCL 13 of 13 (`round-2/ctest-sycl.log`), Vulkan 14 of 14.

**Byte for byte.** stdout and `--dump-logits` of the base and final engines identical (`round-2/cmp/result.txt`, `round-1/cmp/sha256.txt`): the 1,314-token prompt and real8k, `--cache-mib 8192` and `--mem-target-gib 16`.

**Engine speed, base vs new, alternated pairs (round 1)** (`paired-*.txt`, bootstrap CI of the median ratio new / base, sign-flip permutation p; every run under load 6-22): warm 1,314 at 8,192 MiB, 14 pairs: 616.2 vs 640.8 tok/s, ratio 1.032 [0.994, 1.120], p 0.10 (not significant); real8k warm 4 pairs: 613.9 vs 627.7, 1.010 [0.907, 1.057]; 600 MiB warm 1,314, 4 pairs (load 21-22): 437.1 vs 438.6, 1.004; cold 1,314, 4 pairs: 395.1 vs 394.4, 1.002. Governor `--mem-target-gib 16` warm 1,314, 3 pairs (hit rates vary from run to run): 388.5 / 386.4 / 430.1 vs 434.9 / 434.7 / 406.5. Generation after the 1,314 prompt (8 runs each): 11.64 vs 11.85 tok/s median (range 10.9-12.4 vs 8.9-12.7, one slow run of the new engine under load); prompts of 8 / 32 / 63 tokens, 3 runs: 8.5-9.3 vs 7.8-8.8, 20.8-21.1 vs 21.2-21.6, 31.6-32.4 vs 28.0-32.7 tok/s prompt, generation 9.8-10.2 vs 10.0-10.7, 11.3-12.2 vs 10.9-11.9, 12.3-12.4 vs 12.3-12.9. The Vulkan build has no changed shared code (ctest 14 of 14 on the final tree). Distance from 700 tok/s: warm 1,314 is 640 at the median of the pairs, still about 60 tok/s (9%) short; the prompt gain of this step is at most the 3% above, and was not separated from load noise.

**Generation filled to 32K and 131K, base vs new** (128 tokens, `--cache-mib 8192`, `--bench-fill-context`, 4 alternated pairs, load 4.5-11, `round-2/gen-fill.txt`): 32K 14.77 vs 14.86 tok/s, 131K 10.89 vs 10.84 (medians). Vulkan warm 1,314 (current tree, 4 runs, load 9-15, `vulkan-cell.txt`): 344-351 tok/s; the Vulkan build compiles none of the changed files. Distance from 700 tok/s: warm 1,314 is about 640 at the median of the round-1 pairs; Y5b closes without the decode-once gain, the remaining distance goes to Y5c.

**Not done / not measured:** a quiet (load <= 3) engine run, real8k cold in this tree (the round-1 review's single pair stands), a paired 8-pair run of the down trial (the three alternated rounds all lose by 30% or more), a Vulkan base-vs-new pair (same code).

## SYCL Y5c: remaining prefill tuning (round 1)

Host load 12-25 the whole time (other jobs), so every speed figure is a paired comparison with the HEAD build (`git archive HEAD`, same flags), alternated base/new in the same session; clock median and load are in `docs/roadmap/sycl-evidence/Y5c/round-1/logs/index.txt`. ADP1/online = 1 in every run.

**1. Gated norm + quant (done).** The DeltaNet gated norm's 128-value Q8_0 rows ran at 256 threads a row. `rms_row128_q8` (kernels_misc.cpp) uses one sub-group a row (8 values a lane, 4 lanes a 32-value block, no local memory, no barriers); same compensated sum, silu port and block quantization. Class time in the serialized profile (warm 1,314, one pass): 197 ms -> 22.5 ms (the first try, only a 16-thread work-group, gave 135). New harness case `check_gated_quant` (sycl_kernels): quantized bytes and scales equal the CPU's for 128-, 256-, 512-, 2048-value rows (Q8_0 and Q8_K) at 1/3/64/1314 tokens.

**2. Stalls at layers 34 and 38 (done, by cache sizing).** Layers 34 and 38 are one slot-size group of 286 slots (1.12 layers); each pass re-read both in full. At 8192 MiB the group now gets 512 slots (taken from the big cache: 5301 -> 5035 slots, -5%). Per-layer handoff wait, warm 1,314: layer 34 79.8 -> 0.03 ms, layer 38 12.2 -> 0.02 ms (an earlier run showed 128 / 52 ms for the base); handoff total over the 40 layers 106.7 -> 51.1 ms. Not done: the early-start of those reads for sizes where the group does not fit (<= 4096 MiB), so 600/2048/4096 MiB are exactly as before (slot counts identical, tests T11). Generation after the 1,314 prompt (3 pairs, 64 tokens): hit rate 91.8 -> 91.5%, read 2.38 -> 2.44 GiB, 11.9 -> 11.9 tok/s mean (12.08 base, 11.89 new, inside the noise; the hit rate is a real, small cost).

**3. Layer 0 (not changed).** In `gpu_decode_rows`, `record_a(g, 0, ...)` is enqueued first (gpu_sycl.cpp:510) and `gpu_prefetch_pump(-1)` queues layer 0's reads after it (:525), before the first `sk_wait`; so the reads start after layer 0's part A is enqueued, not before it. Item 3 (reads before part A) was not changed: the stall is 160 MB of reads against a 17-22 ms part A, and the pump costs ~2.5 ms of CPU, so moving it before `record_a` would delay the GPU start by about as much as it gains; starting the reads at the end of the previous batch needs the next batch known. T12 passes at HEAD and guards only against mutation L1 (pump after the first wait).

**Speed (tok/s, base -> new, paired, prompt rate).**

| cell | pairs | base | new |
|---|---|---|---|
| warm 1,314 @8192 | 8 | 492 603 636 686 621 640 624 636 (median 630) | 754 414 575 679 693 712 751 652 (median 686; best clocks 1,950 MHz: 692-754) |
| real8k warm @8192 | 4 | 609 616 448 422 | 681 621 476 660 |
| cold 1,314 @8192 | 4 | 289 251 288 299 | 299 300 292 288 |
| warm 1,314 @600 | 4 | 418 363 438 441 | 444 438 429 433 |
| warm 1,314 @2048 | 4 | 417 397 378 415 | 386 366 398 407 |
| warm 1,314 @4096 | 4 | 481 483 480 493 | 476 490 490 493 |
| warm 1,314 governor 16 GiB | 4 | 319 425 514 327 | 309 507 544 372 |
| 8 / 32 / 63 tokens | 3 each | 6.3 6.4 7.3 / 15.5 14.4 15.6 / 24.7 24.8 25.2 | 7.0 7.0 6.6 / 15.7 15.8 14.0 / 23.9 24.4 24.7 |

Distance from 700: the median of the 8 warm pairs is 686 (-14); at the full 1,950 MHz clock and load < 15 the new build reached 712-754; the noisy pairs (clock 1,700-1,850 MHz, load 15+) are 414-692. The 700-800 stretch is reached in 3 of 8 runs, not reliably. F32 dense matrices (item 4): not done.

Tests: SYCL ctest 13/13, Vulkan 14/14. Byte-for-byte (stdout and --dump-logits, 16 tokens, 1,314 and real8k, `--cache-mib 8192` and `--mem-target-gib 16`, SYCL and Vulkan): identical in all 8 cells (`cmp/result.txt`). Mutations (all fail their test): G1 sum over 8 lanes (sycl_kernels gated cases), G2 uncompensated sum (same), C3 second group one half layer short (T11), L1 layer 0 reads after the first wait (T12), F_link (fp self-test and the gated cases). C1/C2 (early start of the reads) do not exist: that option was not built.

**Round 2 (tests and fixes after review).**
- `sk_rmsnorm_quant` now takes its kernel from one rule, `sk_rmsnorm_quant_pick` (sycl_kernels.h: `SK_RMSQ_ROW128`, `WG16`, `WG256`, `WG256_K`), and records the launch (`sk_rmsnorm_quant_last`); `check_gated_quant` asserts both for 128-value Q8_0 rows in place and aligned (the engine's call), 256-value Q8_0 (wg16), 512/2048 Q8_0 and Q8_K (wg256), and misaligned x/y or q rows (not row128). `rms_row128_q8` is not picked when `add` is set; harness cases with add on 128-value Q8_0 rows are bit-exact (y, sum, quantized bytes and scales). Mutations LP, LP2, ADD (drops `!a.add`), G1: each fails 3/3 runs (round-2/mut-*.log).
- T11 asserts the exact slot counts of the three caches at creation budgets 600, 2048, 4096, 8192, 10240 and 16384 MiB (10240 and 16384 are the budgets main.c gives create_caches at `--mem-target-gib 10` / `16`; HEAD = `ENGINE_FULL_SMALL_CACHE=0`): 600 388/257/256, 2048 1325/257/256, 4096 2650/257/256 (HEAD = new), 8192 HEAD 5301/286/256, new 5035/512/256, 10240 HEAD 6626/358/256, new 6444/512/256, 16384 9472/512/256 (HEAD = new). MD (`budget / 8` -> `budget / 2`) and C3 fail 3/3.
- `create_caches` sizes `want`/`boosted` by `n_groups` (xcalloc, freed at the end); no 16 bound. Shown by reading only: ASan could not be built here (`libasan.so.8.0.0` missing, `mut-ASAN_*.log.build`), so the planned past-the-end mutation was not run.
- Per-layer handoff stall, warm 1,314 @8192, one `ENGINE_GPU_TIMING=2` run per build (round-2/layer_table.txt, all 40 layers; load 11.2-12.7, clock median 1,900 base / 1,700 new): layer 0 13.4 -> 20.4 ms, layer 34 77.8 -> 0.0, layer 38 70.2 -> 0.0, all other layers 0.0; sum of handoffs 162.6 -> 21.5 ms; sum of layer cycles 2,142.8 -> 1,933.6 ms.
- The reviewer's figures (Y5c/review/review.json, ran list; the reviewer's, not mine): IGC JIT dump `rms_row128_q8` numGRF=128 spill=0 (and `rms_wg<16>` spill=0); generation after the 1,314 prompt median 10.4 -> 10.7 tok/s, hit rate 91.8 -> 91.5%, 2.38 -> 2.44 GiB (sub-1% I/O cost); generation at 8K / 32K / 131K: hit rate 92.4 = 92.4%, 92.2 = 92.2%, 91.3 = 91.3%, no slowdown; Vulkan pair 358.9 vs 365.9 tok/s with identical counters; warm 1,314 @8192 8 pairs median 599 -> 712 (8/8), real8k 492 -> 572 (6/8).
- Sanity (this round, 3 pairs warm 1,314 @8192, load 10-16, round-2/logs/index.txt): base 477 467 620, new 532 542 707 tok/s. cmp warm 1,314 @8192 stdout + `--dump-logits` vs HEAD: identical. SYCL ctest 13/13, Vulkan 14/14.
- Device lost at load (seen once by the reviewer): 30 alternated runs per build (8-token prompt, `-n 4`, `--cache-mib 8192`, load 10-17): base 30/30 rc=0, new 30/30 rc=0, no DEVICE_LOST; no xe lines readable in `journalctl -k` for the window (dmesg is not permitted). Not reproduced on either build.

**Round 3 (review-2 lows).** `sk_rmsnorm_quant_last` is now set inside each launcher (`rms_row128_q8`, and `rms_wg` by its WG/QK), so it records the kernel actually called; the reviewer's launch-side mutations (ROW128 arm -> `rms_wg<16>`, WG16 arm -> `rms_wg<256>`) fail `check_gated_quant` 3/3, as do LP and LP2 (round-3/mut-*.log). Layer-0 handoff rise (per-layer lines of `ENGINE_GPU_TIMING=2`, warm 1,314 @8192, 5 runs per build, round-3/logs/l0*-N.err; load about 7-35 (logs/index.txt of round-3, l0 and l0off lines), so no speed claim): layer 0 wait-gpu + handoff (ms) HEAD 48.7 46.3 26.1 (one run with 54.7 ms in the prefetch call, handoff 0.1) 30.8; new 29.8 40.1 38.1 36.9 33.8; new with `ENGINE_FULL_SMALL_CACHE=0` 35.3 38.9 35.4 37.8 (a fifth run lost 407 ms waiting for the GPU, a load spike). The whole handoff of layer 0 is the prefetch wait (handoff = prefetch wait in every run). Cause: layer 0's ~160 MB of reads take a fixed ~35-40 ms from the end of the pump; the faster gated norm (and the other part A work) shortens layer 0's part A on the GPU (wait-gpu HEAD 18-32 ms, new 5-19 ms), so less of the read is hidden and the wait moves from the GPU to the reads. The rise is real, is also there with the split off (so not the split), and layer 0's total wait is about unchanged (HEAD 26-49, new 30-40). No fix: moving the pump before `record_a` starts the reads ~0.3 ms earlier and delays the GPU start by the pump's ~2.5 ms; starting layer 0's reads at the end of the previous batch needs the next batch known. SYCL ctest 13/13; Vulkan ctest 14/14 on the rerun (the first run failed `reference` and `reference_gpu` with `vkAllocateMemory failed: -1` at load 20, round-3/ctest_vk.log; the Vulkan code is untouched and the rerun, ctest_vk_rerun.log, passed); cmp warm 1,314 @8192 stdout + `--dump-logits` vs HEAD identical.

## SYCL Y5d: single-token routed-expert kernels (round 1)

Evidence: `docs/roadmap/sycl-evidence/Y5d/round-1/` (`speed/`, `speed-before-iq3s-rule/`, `profile/`, `mutations/`, `logs/`). Base: HEAD 9725f75 + Y5c, binary `build/y5d/engine-base` (copy of `build-sycl/engine` before the change, sha256 in `logs/base-binaries.sha256`). Host load average was 4-26 (other jobs) in every speed run; paired runs alternate base/new within the session (pair i runs base first when i is even), ADP1/online = 1.

**Why the experts ran at 26-30 GB/s.** (1) For one token the routed experts went through the batch kernel `mm_expert` (`joint_matrix`): a `pack_inputs` launch, then per 4 sub-blocks a local-memory decode stage with two barriers, with the 16-member matrix steps used for one member; 16 matrices (8 experts x gate/up) cost 240-270 us, the same 15 us a matrix that a single dense `sk_mv` launch of one expert takes alone, so fusing launches alone gained nothing. (2) The `decode` of IQ3_S (eight grid gathers, a byte loop for the signs) and IQ4_XS (a select chain per nibble) is ALU work that the kernels pay once per weight: with the decode replaced by plain loads the same kernel ran at 72-85 GB/s (experiment, not kept). So these kernels are decode-bound, not memory-bound. (3) A sequential float sum per row needs a chain of 64 dependent adds (K = 2048); a naive cross-lane version of it cost 50-60 us per layer.

**Premise of the brief that did not hold: `sk_mv` order.** The brief asks for `sk_mv`'s per-row summation order. The base's expert path never used it: `mm_expert` (and every other batch kernel) adds `acc = acc + (d_w * d_x) * float(int dot)` sub-block by sub-block, 1 member or 64, while `sk_mv` adds lane-strided partials and reduces; for one gate matrix 242 to 431 of 512 rows differ in some bit between the two (`logs/g1-kernels.err`, "(info)" lines). Byte-identical output (the other requirement) needs the experts' order, so that is the order kept; changing it would have changed the decode's logits. This is not a change of order relative to the base.

**Design (`mv_experts<T, NI, R>`, kernels.cpp).** Used by `sk_mm_experts` / `sk_mm_experts2` (one launch for gate+up through `table2`, as `mm_expert`) when the call has at most `SK_EXP_MV_TILES` = 24 tiles of at most `SK_EXP_MV_MEMBERS` = 3 members (the decode, and a verify of up to 3 tokens) and the type is IQ3_S, IQ4_XS or Q6_K; IQ3_S with a tile of several members keeps `mm_expert`'s fused gate+up (318-354 us for 2-3 tokens on layers 0 and 34, `round-1/logs/time-y5d-summary.txt`; the same call with `mv_experts` measured about 500-620 us in a run before the rule whose log was not kept; the table's "joint_matrix" column is two unfused launches, 385-436 us), and so do batches beyond the limits (at most 9 tokens can fit 24 tiles of 3 members); a 2-3 token prompt batch takes `mv_experts` (T13 runs such batches) with identical bits. A sub-group of 16 lanes takes 4 rows: lane j decodes sub-block 16c + j of each row (consecutive lanes read consecutive bytes), the product `d_w * d_x` and the int dot go to local memory (a sub-group barrier), and lane r adds row r's 16 terms in order into its accumulator, the expression of `mm_expert`'s. No `pack_inputs` launch. IQ3_S signs: four sign bits become a byte mask by one multiply and the four magnitudes (odd, 1-15, never zero) are negated together; IQ4_XS values come from a 256-entry u16 table in local memory (two nibbles a lookup). Measured and dropped: one work-item a row (25-45 GB/s), a cross-lane `select_from_group` chain (50-60 us per layer extra), R = 2, 8, 16 rows a sub-group (R = 4 best; R = 16 3x slower on IQ3_S), the IQ3_S grid in local memory (no gain). No register spills (AOT build log, `logs/build-final*.log`: the only `spilled` lines are the old `attn_flash` and `mm_pre`).

**Per matrix (test `SYCL_CHECK_TIME=1 SYCL_CHECK_Y5D_ONLY=1`, back to back, weights warm, median of 3 runs, load 4-6, `logs/time-y5d-summary.txt`; "joint_matrix" is two unfused `mm_expert` launches for gate+up).**

| layer (types gate=up / down) | tokens | gate+up new | gate+up joint_matrix | down new | down joint_matrix |
|---|---|---|---|---|---|
| 0 (IQ3_S / IQ4_XS) | 1 | 110 us, 65.7 GB/s | 242 us, 29.7 | 46 us, 97.0 | 106 us, 41.9 |
| 34 (IQ3_S / Q6_K) | 1 | 131 us, 55.1 | 241 us, 30.0 | 89 us, 77.7 | 183 us, 37.6 |
| 39 (IQ4_XS / Q6_K) | 1 | 111 us, 80.3 | 234 us, 38.0 | 73 us, 93.8 | 189 us, 36.4 |
| 0 / 34 / 39 | 3 | 354 / 348 / 196 us (IQ3_S: the old kernel, fused) | 427 / 436 / 412 | 93 / 143 / 140 us, 66-68 | 155 / 250 / 232 |

**In the engine (`ENGINE_GPU_PROFILE=1`, us per generated token = profile of `-n 129` minus `-n 1`, same warm pass, median of 3, load 11-12; steps run one at a time and include a 6-10 us wait each; `profile/summary.txt`).** Experts gate+up 12,109 -> 8,047 (290.1 MB a token: 24 -> 36 GB/s), experts down 6,016 -> 3,703 (185.5 MB: 31 -> 50 GB/s), per layer 303 -> 201 us and 150 -> 93 us. The other steps are within the run-to-run spread (the table has the min-max: some base entries are noisy, e.g. deltanet matrices 3,719-15,500). Profile sum 53.1 -> 47.4 ms. **Launches per token: 1,093 -> 1,013** (`SYCL_UR_TRACE=2`, (n=3 - n=1)/2 of the `appendKernelLaunchUnlocked` lines halved, `profile/trace-*`): the two `pack_inputs` launches of every layer are gone.

**Speed, tok/s (greedy, 128 tokens, `--cache-mib 8192`, `-c 131072`, paired, `tools/sycl/y5d_paired.py`, summaries `speed*/summary.txt`).** Two complete sets exist. Set A (`speed-before-iq3s-rule/`) is clean: GPU clock median 1,950 MHz, load 4-12. Its binary lacks only the IQ3_S multi-member rule, which cannot change a single-token call (one member a tile) or a prompt batch beyond the limits; it does change the kernel of a 2-3 token IQ3_S gate+up, with identical bits. Set B (`speed/`) is the final binary (sha256 `speed/final-binary.sha256`), run later under heavy load (6-26) and PL1 throttling (clock median 1,325-1,950 MHz).

| cell | pairs | A base -> new (paired median gain) | B base -> new (paired median gain) |
|---|---|---|---|
| after the 1,314 prompt | 8 | 18.59 -> 20.98 (+2.34) | 15.67 -> 17.92 (+2.33) |
| real 8K prompt | 8 | 17.84 -> 19.87 (+1.95) | 16.06 -> 18.81 (+2.03) |
| 32K filled | 4 | 15.70 -> 17.41 (+1.68) | 14.43 -> 16.26 (+1.79) |
| 131K filled | 4 | 11.89 -> 12.79 (+0.90) | 10.48 -> 10.88 (+0.17) |
| prompt of 8 / 32 / 63 tokens, generation | 4 each | 21.41 -> 24.38 / 20.40 -> 23.42 / 19.13 -> 22.59 | 19.17 -> 24.03 / 21.23 -> 21.45 / 20.31 -> 23.80 |

Prefill must not be slower (prompt tok/s, median of the runs, base -> new): A, warm 1,314 756.3 -> 750.0 (paired median -0.9%, the pairs outside the two load-spike outliers are -2.4 to +0.5%), real8k 633 -> 625; 8 / 32 / 63 tokens 65.9 -> 65.7 / 104.1 -> 104.4 / 117.4 -> 116.2. B (throttled, load 6-26): warm 1,314 581 -> 614, real8k 551 -> 497 (paired median -0.9%, per-pair -25% to +16% with the clock between 1,300 and 1,950 MHz in either build), 8 / 32 / 63 tokens 62.9 -> 66.4 / 98.5 -> 101.3 / 123.1 -> 121.8. Prompt batches of more than 3 tokens normally take the same kernels as the base (they exceed 24 tiles or 3 members; none of the timed prompts is smaller), so no difference beyond noise is expected or shown; the noise at 8K is larger than any effect and I cannot say more than that (the clean set A has no prefill difference). The 131K cell of set B (+0.17) is within its spread (clock 1,400 vs 1,675 MHz median).

Per token (set A): 53.8 -> 47.7 ms after the 1,314 prompt (-6.1), 56.1 -> 50.3 at 8K (-5.8), 63.7 -> 57.4 at 32K, 84.1 -> 78.2 at 131K. **Distance from 30 tok/s (33.3 ms):** 14.4 ms at 1,314 (20.98 tok/s), 17.0 ms at 8K (19.87). **Distance from the bandwidth ceiling (scout-14, 100 GB/s): 26.5 ms at 1,314, 27.9 ms at 8K:** 21.2 and 22.4 ms above it. What is left in the experts: IQ3_S gate+up (45-65 GB/s, still decode-bound) and IQ4_XS gate+up (80-100 GB/s, near the ceiling); the serialized profile still shows 8.0 ms gate+up and 3.7 ms down per token against 2.9 and 1.9 ms at 100 GB/s.

**Tests.** `check_y5d` (tests/test_sycl_kernels.cpp; `SYCL_CHECK_Y5D_ONLY=1` runs only it): gate+up and down for 1, 2 and 3 tokens on layers 0 (IQ3_S/IQ4_XS), 34 (IQ3_S/Q6_K) and 39 (IQ4_XS/Q6_K), eight random ids a token from a pool of 11, scattered input and output rows, NaN-filled outputs: every value bit-identical to `mm_expert` (the base's kernel, forced by name); the kernel family is asserted with `sk_experts_last()` (few-member where the rule says so; the old kernels for IQ3_S gate/up with several members, for an 8-token batch of 62 experts and for a 70-member expert). The old `check_inv_experts` now compares batch tiles with one-member calls, i.e. the old kernel with the new one. `sycl_gpu` T13: logits of 32 single-token decodes and four 3-token batches after a 40-token prompt, kernel on and off: 0 of 10,926,080 logits differ, and the on run's last call was the few-member kernel. Fail-first: `logs/ff1-kernels.*` (test sha256 79751f65...) failed on the dispatch assertion ("kernel mm" where "mv" was required) with the instrumentation only and no kernel; **the test source changed twice after that log** (79751f65 -> fc810c48 when the `SYCL_CHECK_TIME` timing block was added, fc810c48 -> d1b4741a when the 8-token control (pool parameter) and the per-case expected kernel for the IQ3_S multi-member rule were added), so round 2 records a fresh fail-first of the final source (d1b4741a, `docs/roadmap/sycl-evidence/Y5d/round-2/logs/ffr-kernels.err`, base `kernels.cpp` + instrumentation only: fails on "kernel mm" only, 0 values differ); the T13 test was written after the kernel and has no separate fail-first log: its dispatch assertion is shown to fail by mutation X5g, and the `ff2-gpu-nomv.*` run is not a failure (the test's own switch overrides `SK_EXP_NOMV`). Mutations (disposable copies, `tools/sycl/y5d_mutate.py`, logs and test sha256 in `mutations/*/`): X1 the 4th expert reads the 3rd expert's weights, caught by `check_y5d` (477 gate values differ); X2 the 16 terms of a chunk added in another order, caught by `check_inv_experts` (3,870 differ); X3 gate/up outputs swapped, caught by `check_y5d`; X4 the last row block skipped, caught by `check_inv_experts` (64 differ); X5 dispatch back to the old kernel, caught by `check_y5d` ("kernel mm") and X5g by `sycl_gpu` T13 ("did not run the few-member expert kernel"); F_link (no `-foffload-fp32-prec-*` at the link) caught by the float self-test. A first X3 (outputs swapped without a guard for the missing second table) died with DEVICE_LOST instead of a mismatch and was replaced (`mutations-before-tile-guard/X3-first-device-lost`; `mutations-before-tile-guard/` and `mutations-before-iq3s-rule/` hold the runs of the two earlier source states). All seven final mutations ran against the final sources.

**Byte for byte.** Greedy 128 tokens, `--cache-mib 8192`, base binary vs new, stdout and `--dump-logits` (129 steps, 128,133,120 bytes, prompt step included, sha256 in `speed/*-cmp/runs.jsonl`): identical after the 1,314 prompt and at real 8K, for the three binaries I built (before the tile guard, before the IQ3_S rule, final; the final in `speed/long-cmp`, `speed/real8k-cmp`). Prefill of the 1,314 prompt is in that logits file (first step) and in T13/`check_y5d` (batch kernels unchanged).

**ctest.** SYCL 13/13 on the final tree (`logs/ctest-sycl-final3.log`, 592 s; earlier trees 13/13 too). Vulkan 14/14 (`logs/ctest-vk-final.log`, run before the IQ3_S rule edit, which touches only SYCL sources that the Vulkan build does not compile).

**Not done / not measured.** The 30 tok/s stretch is not reached (20.98 tok/s at 1,314). IQ3_S gate+up is still decode-bound; the L1/ALU work of its grid lookups and the other 5 ms/token of Q8_0 dense matrices, the head (5.9 ms) and the 12 small steps are untouched. No GPU timestamps, no JIT IGC dump of `mv_experts` (the AOT build reports no spill; `tools/sycl/igc_summary.sh` was not run). The brief's "launches where cheap" went only as far as the two `pack_inputs` launches a layer. `--expert-counts` was not used in any run, so there were no counts files to copy. The 2-3 token verify rows were measured by the kernel test only, not end to end (Y5e). Set B is under heavy load and throttling; its absolute numbers are low.

## SYCL Y5e: MTP verify and rollback on the GPU (round 1)

### Design (written before the code)

Base: `decode_rows` sends every decode with `n_keep > 0` to the CPU (scout-14: 134-198 ms a round against 53 ms for one GPU token), so MTP is slower than no MTP in all 24 measured cells.

**Checkpoints.** The CPU path keeps per recurrent layer `conv_snap[k-1]` and `dn_snap[k-1]`, the state after undoing k tokens (index k-1 for k = 1..n_keep), and `model_rollback(n)` copies index n-1 back. The GPU path keeps exactly this layout, so `model_rollback` is unchanged and works for both paths:
- The snapshot arrays are `map_shared` memory (imported into Level Zero, host-visible) when the SYCL backend is active, so the GPU kernels write them and the CPU `memcpy` of the rollback reads them after the decode's final `sk_wait`.
- `sk_gdn` gets a snapshot variant (`SNAP` template flag, separate launch path; the n = 1 / no-keep kernels are untouched): while a sub-group still holds its state rows in registers it also stores them to the snapshot after every token t with `undo = n - 1 - t` in `[1, n_keep]` (and the state before the batch when `n_keep == n`). The values are the registers themselves, so the stored bytes equal what the single-token decodes leave in the state.
- `sk_conv_snap` (new small kernel, run before `sk_conv` updates the state) writes for k = 1..n_keep the K-1 columns `n-k .. n-k+K-2` of `[old state, qkv]` per channel (the loop at model.c `attn_linear`).
- KV: attention rows beyond `n_past` are never read (`sk_attn` reads cells below `pos0 + n`), so truncation is `n_past`/`n_kv_valid` in `model_rollback`, as on the CPU.
- GPU decodes with `n_keep > 0` are used only for `n < 64` (the batch-invariance range: each row equals the single-token result), else the CPU path runs as before. Model field `gpu_rollback` (set by the SYCL `gpu_create`; Vulkan and the stub leave it 0) enables it, so the Vulkan build keeps its behaviour.

**Memory cost**: a slot is one DeltaNet state (32 heads x 128 x 128 x 4 B = 2,097,152 B) plus one conv state (3 x 8,192 channels x 4 B = 98,304 B) a recurrent layer, 30 layers: 65,863,680 B = 62.8 MiB a slot. Draft depth 1 keeps 1 slot (62.8 MiB), depth 2 two (125.6 MiB), depth 3 three (188.4 MiB), `map_shared` memory counted in `resident` (RSS). Round 2: allocated and imported once at load when drafting is enabled (`model_params.draft_max` = `--draft-max`, at most 63 slots), so no import happens during a decode; a CPU-only or `--draft-max 0` run allocates nothing. (Round 1 allocated at the first verify: 60 imports during generation.)

**Draft head.** Measured first (below); only moved to the GPU if the CPU head costs more than a few ms.

### Result (round 1)

Evidence: `docs/roadmap/sycl-evidence/Y5e/round-1/`. Native host build (`tools/sycl/host_build.sh`), ADP1/online = 1 in every run, the GPU at 1,950 MHz in nearly every run (per-run clock median and load average: `speed-summary.txt`, `speed/*/runs.jsonl`); the host load average (1 min) was 3.5-18.8 from other jobs, so builds were alternated (base first in even pairs) in one session per cell.

- **What changed.** `decode_rows` runs a decode with `n_keep > 0` and fewer than 64 tokens on the GPU when the backend keeps rollback points (`gpu_rollback`, SYCL only); `sk_gdn_snap` / `sk_conv_snap` write the snapshots; the old `model_rollback` restores them. `main.c` is unchanged. The MTP head stays on the CPU (below).
- **Tests.** `sycl_gpu` T14 (a)-(d): greedy 64 tokens at depth 1, 2, 3, code and prose prompt, equal to no-draft token for token; every draft replaced by a wrong token (every round rejected): equal; all verify decodes on the GPU (`gpu_logits == rows`, counted); the recurrent state, the KV cells and `n_past` after a kept batch of 2-4 and a rollback of 1-3 equal the one-by-one decode in every bit (6 cases). Fail-first on the base: 42 failures (`t14-failfirst.log`, test sha256 `8dc680f0...`), pass on this tree (`t14-pass.log`, same sha256). T2 was edited (it asserted the CPU fallback; it now asserts the GPU run). `tools/sycl/y5e_cmp.py` runs the engine itself (`cmp-final.log`): stdout at `--draft-max` 1, 2, 3 equals `--draft-max 0` for the code and prose prompts (6 of 6). A seeded sampled run (t0.6, top-p 0.95, top-k 20, seed 7, draft 2) equals its no-draft output too (`sampled/`): the draft loop samples every verify row in order with the same sampler, so with equal logits the sample stream is the no-draft one. With the old CPU verify the logits differed from the GPU's, so a seeded sampled output of the base build is not expected to equal the new build's.
- **Mutations** (`mutations/*/`: patch, build log, test sha256, run log, exit code; each copy deleted): M1 state of the wrong token, M2 `n_past` (KV) not truncated, M3 conv state not restored, M4 verify on the CPU, M7 gdn points stored one token late, M8 conv points one column late: all caught by `sycl_gpu` T14 (exit 1; 12-43 FAIL lines). M5 accepted count off by one in `main.c`: caught by `y5e_cmp.py` (stdout differs). F_link (`-foffload-fp32-prec-*` dropped at the link): caught by `sycl_kernels`. **M6 (draft head on the GPU) was not run: the head was not moved.**
- **ctest**: SYCL 13/13 pass (`ctest-sycl.log`, includes `reference`, `reference_gpu` with the `--dump-mtp` step, `rollback`, `cli`), Vulkan 14/14 pass (`ctest-vulkan.log`).
- **Unchanged paths.** No-draft generation and prefill, base against new, greedy 128 tokens, after the 1,314 prompt and real8k: stdout identical and the logits file (128,133,120 bytes: prefill and every step) identical (`speed/long-greedy-d0-cmp`, `speed/real8k-greedy-d0-cmp`). Paired speed, 8 pairs, generation tok/s median base / new: 1,314 prompt 21.71 / 21.95; real8k 21.02 / 21.07; 32K fill 18.10 / 18.06 (4 pairs). Prompt tok/s medians equal within the load-driven bimodality of that machine (long 755 / 755; real8k 707 / 666: the per-pair values are 611-722 for both builds). The kernels of those paths are untouched (the `SNAP` kernel is a separate instantiation; the AOT build log shows no spill for it or for `sk_conv_snap`; **the JIT IGC dump was not made**, the build is ahead-of-time).
- **Draft head.** Measured, not moved: `--stats` at draft 2 on the code prompt shows 'mtp head' 7.9 ms per generated token (about 20 ms a round: 2 draft steps with the 417 MB Q6_K output matrix, and a catch-up of the accepted rows). The GPU runs that matrix at 71 GB/s (5.9 ms, scout-14), the CPU is memory-bandwidth bound on it too, so a GPU head would save about 1-2 ms a step and cost a second handoff path for the head's resident experts; bit-equal draft tokens with the CPU head would not be guaranteed. Left for a later step if wanted.
- **Where a round goes** (profile, code prompt, draft 2, `ENGINE_GPU_PROFILE=1`, steps serialized): a 3-row verify costs about 91 ms against 45.7 ms for a single token (1.98x); per kind, 3 rows against 1: DeltaNet matrices 20.9 / 13.0 ms (1.6x), output head 10.2 / 5.65 (1.8x), routed experts gate+up 24.3 / 8.35 (2.9x), experts down 8.6 / 3.5 (2.5x). The small-batch dense kernels (`mvn_*`, 2-63 inputs) read the weights about 1.6-1.8 times the single-token time instead of once, and the 3 rows route to mostly different experts. That is what keeps a round at 95-125 ms for 2-2.7 tokens.

Generation tok/s, median of the pairs (base = CPU verify, new = this tree; `speed-summary.txt` has min-max, acceptance, clock, load). Acceptance = accepted / drafted of the new build (the base's own acceptance differs slightly because its CPU logits differ).

| cell | d0 base / new | d1 new | d2 base / new | d3 new | acceptance d1 / d2 / d3 |
|---|---|---|---|---|---|
| 1,314 prompt, greedy | 21.71 / 21.95 | 21.88 (base 11.95) | 11.84 / 20.35 | 17.27 (base 12.88) | 85 / 76 / 55% |
| real8k, greedy | 21.02 / 21.07 | 20.60 (base 10.30) | 10.54 / 20.30 | 21.08 (base 13.18) | 97 / 92 / 82% |
| code, greedy (scout, 200 tokens) | not paired | not paired | not paired | not paired | 92 / 85 / 79% (scout, CPU verify) |
| code, t1.0 p0.95 k20 | 20.70 / 20.82 | 23.57 | 13.59 / 21.41 | 21.74 | 90 / 77 / 67% |
| code, t0.6 p0.95 k20 | 20.40 / 20.44 | 23.38 | 14.02 / 21.89 | 22.28 | 90 / 81 / 72% |
| code, t0.7 p0.8 k20 | 19.88 / 19.80 | 22.72 | 13.85 / 21.80 | 23.37 | 93 / 85 / 82% |
| prose, t1.0 | 21.74 / 21.73 | 21.50 | 11.32 / 18.89 | 17.43 | 65 / 54 / 43% |
| prose, t0.6 | 22.18 / 22.10 | 21.61 | 11.82 / 19.37 | 16.90 | 65 / 57 / 40% |
| prose, t0.7 | 21.77 / 21.65 | 20.95 | 11.57 / 17.53 | 15.77 | 63 / 48 / 35% |
| 32K fill (output meaningless), greedy | 18.10 / 18.06 | - | 5.79 / 13.27 | - | - / 70 / - |

No presence penalty in any cell (not implemented in `src/sampler.c`). Paired cells: 8 pairs (1,314, real8k), 4 pairs (modes, 32K); d1 and d3 of the modes are the new build only, 3 runs. The code and prose cells are the 32- and 30-token scout prompts with 232 warm tokens and 200 generated tokens, `-c 8192`; the other cells `-c 131072 -b 2048`.

**Conclusion.** The verify now runs on the GPU: with drafts the new build is 1.5-2.0x the base (CPU verify) and equal to the no-draft output byte for byte, but drafting still beats no drafting only on code (+13-15% at depth 1: 22.7-23.6 against 19.8-20.8 tok/s; depth 3 is within the noise of 3 runs of depth 1: 21.7-23.4), is even on prose at depth 1 and loses 12-27% at depth 2-3, and gains nothing after a long greedy prompt. **The best generation measured is 23.6 tok/s (code t1.0, depth 1), 6.4 tok/s from the 30 tok/s line; no-draft generation stays at 20-22 tok/s (8-10 from the line).** `--draft-max` stays 0 by default; the useful setting for code is 1. The next gain is in the 2-4 row kernels (above), not in the verify path.

### Y5e round 2 (review rework)

Evidence: `docs/roadmap/sycl-evidence/Y5e/round-2/`.
- **Context edge (Medium).** The draft loop in `src/main.c` printed the token sampled for position `n_past` before testing `n_past >= n_ctx`; the no-draft loop tests first. At `-c 241` drafting printed one token more. Fixed: the draft loop now checks the token budget, then the context, then EOS, then prints, as the no-draft loop does. Test `tools/sycl/y5e_ctx.py` (code prompt, `-c` 239-243, `-n 400`, depths 0-3, stdout byte for byte, the no-draft run must stop on the context): fail-first on the round-1 binary 15 of 15 (`ctx-failfirst.log`, script sha256 `2b3323c2...`, not edited afterwards), PASS 15/15 after the fix (`ctx-pass.log`).
- **Snapshots at load (Low).** `model_params.draft_max` (set from `--draft-max`) makes `model_load` allocate and import the snapshots once (`ensure_snapshots`, at most 63 slots), so a verify never allocates or imports; a decode that needs more slots (a CPU decode or 64+ rows) still regrows them. Test T15 (`sycl_gpu`; `SYCL_GPU_ONLY_T14=1` runs T14 and T15): after load `snap_cap == 3` and `sy_live_imports()` is the same before and after 48-token generations at depth 1, 2 and 3 (53 verify decodes). Fail-first on the round-1 behaviour (the load-time call removed in a scratch copy): snapshots 0 slots after load, 60 regions imported during generation (131 -> 191) (`t15-failfirst.log`); on the fixed tree 191 -> 191 (`t15-pass.log`); same test sha256 `234f9cf6...` in both.
- **Reviewer's evidence recorded.** JIT IGC dump (reviewer, `review/igc-gdn.txt`, `igc-conv.txt`): `sk_gdn_snap` kernel (`gdn_sg<4,4,true,false,false,true>`) numGRF=128 spill=0 inst=781 (the plain kernel 709), `sk_conv_snap` spill=0 inst=190; this replaces the round-1 statement that the JIT dump was not made. Reviewer mutations on the new kernels, all caught by T14 (`review/mutations/`): R1 `sk_gdn_snap` undo index one token late (14 FAIL lines), R2 `sk_conv_snap` window one column late (24), R3 verify using the plain `sk_gdn` without GPU snapshots (18), each with 6 (d) failures. The round-1 M1-M3 mutate `model_rollback`, which Y5e did not change; M7/M8 and R1-R3 cover the new kernels.
- **Checks on the final tree.** SYCL ctest 13/13 (`ctest-sycl.log`), Vulkan ctest 14/14 (`ctest-vulkan.log`), `y5e_cmp.py` PASS 6/6 (`cmp-final.log`), no-draft cmp pair against the original base (1,314 prompt, greedy 128): stdout and the 128,133,120-byte logits file identical (`speed/long-greedy-d0-cmp`). Speed, code prompt greedy, 4 pairs against the round-1 binary, ADP1/online = 1, GPU clock median 1,500-1,950 MHz, **host load average 8.4-12.4 (heavy, from other jobs, so absolute rates are 20% below round 1)**: draft 1 round-1 17.42 / now 18.80 tok/s (acceptance 91.3%, 104 rounds), draft 0 18.25 / 18.41 tok/s: no change (`speed-summary.txt`).

### Y5e round 3 (review rework)

Evidence: `docs/roadmap/sycl-evidence/Y5e/round-3/`.
- **T15 counts every import.** `sy_total_imports()` (cumulative, in `sycl_mem`) is compared before and after generation as well as `sy_live_imports()`. Fail-first, 3 runs each, test sha256 `467bab8f...` in `t15-failfirst.sha256`: the reviewer's S1 (`n_keep < snap_cap`: free and re-import at every full-depth verify) fails 3/3 (720 imports during generation, live count unchanged), the round-1 behaviour (no load-time allocation) fails 3/3 (60 live, 180 cumulative). The tree passes as part of ctest `sycl_gpu` (`ctest-sycl.log`; the round saved no separate T15 pass log, and the `t15-pass.log` this line cited before Y5f does not exist).
- **Context edge in ctest.** `tests/test_cli.sh`: the code prompt at `-c` = prompt + 21..25, `-n 200`, `--draft-max` 1-3 against no-draft stdout (the no-draft run must stop on the context). Fail-first on the round-1 binary: 15/15 FAIL (`cli-failfirst-r1.log`); reviewer's mutation A (`>` for `>=` in the draft loop) fails ctest `cli` (15 FAIL lines), B (`room` without the `- 1`) fails it (11 FAIL lines) (`mutations/A`, `mutations/B`); the tree passes.
- **`--draft-max` 64 and above** is documented, not capped (AGENTS.md): the 64+-row verifies run on the CPU path and regrow the snapshots.


## SYCL Y5f: planar IQ3_S routed gate+up slots, output head layout (round 1)

Evidence: `docs/roadmap/sycl-evidence/Y5f/round-1/` (`logs/`, `mutations/`, `submission.json`). Base for every pair: f088d76 (`build/y5f/engine-head`, sha256 `99eea4f3...`); new: `build/y5f/engine-new` (`b7590cf8...`). Power `ADP1/online` = 1 in every run; the host was loaded (load average 5-15, other jobs) and the GPU clock moved between runs, so builds alternate within a session and every run records load and clock (`runs.jsonl`, `y5f_summary.py`). Method: `tools/sycl/y5f_paired.py` (8 pairs, base first on even pairs), `--warm-tokens` as before, greedy, 128 tokens.

### Part 0: is HEAD faster than 9725f75?

Yes, but by less than the Y5d/Y5e reviews said. 8 alternated pairs, 9725f75 (`build/y5f/engine-base`) against f088d76 (`logs/p0-summary.txt`):

| cell | 9725f75 median tok/s | f088d76 median tok/s | per-pair difference median | f088d76 faster in |
|---|---|---|---|---|
| 1,314 prompt, generation | 18.09 | 19.93 | +2.15 (+1.70 on the 4 pairs with both clocks at 1,950 MHz) | 7 of 8 |
| real 8K, generation | 16.28 | 18.89 | +2.12 | 8 of 8 |

The reviewed margin was +2.5; the measured median is +1.8 (1,314) and +2.6 (real 8K) on medians, +2.1 per pair, under load 7-17 and with GPU clocks between 1,400 and 1,950 MHz in the loaded pairs. Absolute tok/s is 18-20, not the ~22 of the Y5d/Y5e speed tables. **The 4.4 ms (other classes slower than scout-14) is not explained.** The per-class profile of the two builds (3 runs of -n 129 minus -n 1 each, `logs/p0-profile.txt`) is dominated by noise (the min-max ranges of the same class overlap by more than the difference in most rows, and the GPU clock sampled at run start was 450-1,450 MHz in several runs, `logs/p0prof/runs.txt`); in it the routed experts are clearly faster (down 6.2 -> 2.4 ms) while several other classes read higher (dense Q8_0 matrices 13.4 -> 15.3, attn_norm+quant 0.9 -> 1.9, DeltaNet update 1.8 -> 2.4 ms), but the ranges overlap and the class grouping moved between builds (Y5c's fused gated norm), so I do not attribute them to a regression, to host load or to the clock. Not determined.

### Part 1: planar IQ3_S layout

Design. Routed gate and up experts of the layers with IQ3_S (39 of 40; layers 0-38) are repacked once after each NVMe read: `ec_set_repack` (`src/expert_cache.c`) calls a hook on the reading thread right after each part's read and before the read counts as finished (`load_part` is the one place every slot fill goes through: pool tasks, reader threads, prefetch, read-ahead), so no cache path can hand out an unhooked slot. `gpu_sycl.cpp` installs it on the caches that hold IQ3_S gate/up layers (two of three), where it runs `sk_iq3s_repack` on the part's rows in place. Layout: per 512 values (two 110-byte GGUF blocks = 220 bytes, word aligned) the streams qs (2 x 64 B), qh (2 x 8), signs (2 x 32), scales (2 x 4), d (2 x 2), in that order; a sub-block is found from its index alone (no row-length argument), every load is an aligned 32-bit one. Slot size, slot count and cache capacity are unchanged (the permutation keeps the 110 bytes per block). `decode` and `decode_x` read it (`T_IQ3_S_P`); `mv_experts` and every `mm_quant`/`mm_pre` configuration up to "expert hybrid" are instantiated for it (`mv_iq3_s_p`; the sweep-only designs are not), and `decode_weights`. Dense IQ3_S (not used by the model) and the CPU keep the GGUF layout; a cache with the hook dies if the CPU path would read it, and `--draft-max 63` or more (64-row CPU verifies) and `--dump-attn` turn the layout off at load with a note (round 2). The repack runs next to the read: on the 32 reader threads for batch reads and prefetches, but on the pool, inside the decode's wait, for single-token misses, so there it is on the critical path (measured by the Y5f review: generation I/O per 128 tokens median 0.69 -> 0.72 s at real 8K, no difference at 1,314).

Kernel (`SYCL_CHECK_TIME=1 SYCL_CHECK_Y5F_ONLY=1`, 3 runs, gate+up of 8 experts, 7.2 MB, `logs/t3-time.log`): layer 0 GGUF layout 127.6-131.3 us (55-57 GB/s) -> planar 86.0-100.4 us (72-84 GB/s); layer 34 134.1-167.9 us (43-54 GB/s) -> planar 84.8-87.2 us (83-85 GB/s). Scout-15's probe predicted 82-86 us (decode + planar loads); reached.

Engine (profile runs, `logs/profile-summary.txt`, 3 reps, noisy): experts gate+up 7.66 -> 5.05 ms/token (-2.6; 281.2 MB at 55.7 GB/s instead of 36.7), output head 5.70 -> 5.28 ms (Part 2), the other classes within the noise of the method.

Speed, `y5f_paired.py` against f088d76, final binary (`logs/speed-summary.txt`; both clocks at 1,950 MHz in every pair except 6 of the 8 real-8K pairs; load 5-15):

| cell | f088d76 median | new median | per-pair difference median | new faster in |
|---|---|---|---|---|
| 1,314 generation (8 pairs) | 21.21 | 22.66 | +1.45 | 8 of 8 |
| real 8K generation (8 pairs, clock below 1,950 in 6) | 19.95 | 20.25 | +1.03 | 6 of 8 |
| code d0 generation (4) | 21.20 | 22.70 | +1.49 | 4 of 4 |
| code d1 generation (4) | 24.65 | 25.54 | +0.87 | 4 of 4 |
| cold 1,314 generation (8) | 17.21 | 18.04 | +0.81 | 8 of 8 |
| warm 1,314 prefill (8) | 741.3 | 756.7 | +18.3 | 6 of 8 |
| cold 1,314 prefill (8) | 296.8 | 295.8 | -2.0 (min -128, max +71: NVMe-bound, noise) | 3 of 8 |
| real 8K prefill (8, clock below 1,950 in 6) | 576.9 | 564.6 | -1.5 (min -81, max +113) | 4 of 8 |

Prefill is not shown faster or slower beyond the spread: warm 1,314 +2.1% on medians, cold 1,314 0.3% and real 8K 2.1% below on medians with pair differences from -128 to +113 tok/s (load and clock; the real-8K pairs ran mostly below 1,950 MHz). The planar change does not touch the prefill kernels' arithmetic, only the decode of IQ3_S slots, and the repack cost lands on the reader threads (prefetch, batches) or the pool (single-token misses); I could not show a prefill slowdown, but the real-8K median being 2.1% lower is recorded, not explained. Generation is faster by 0.9-1.5 tok/s in every cell where the clock was 1,950 MHz (Part 1's gate+up saving 2.6 ms of 44 ms/token = 5.9% plus the head 0.4 ms).

Tests (written first). `test_sycl_kernels` `check_y5f` (planar vs GGUF layout, bit for bit, on real layers 0 and 34: the decode shape of 8 experts with 1 member (few-member kernel), 70 members of one expert and 300 members of 3 experts through the default pick and through every configuration up to "expert hybrid"; repack round trip exact; `sk_experts_planar_last()` is 1 for planar calls and 0 for GGUF calls). Fail-first on the stage with the API present and the kernels ignoring the flag: 115 FAIL lines, bits differing, "planar ran 0" (`logs/t1-failfirst.log`, test sha256 `9062c855...`; the test later gained the timing block and the head case, see below). `test_expert_cache` T33 (hook on pool reads, batch reads, prefetch, read-ahead, hits, reloads after eviction; the hook sleeps first and adds 1 to each byte, so a missed hook, a late hook or a second hook show as -1/+1 bytes): fail-first against f088d76's sources with the new test file (`logs/t4-failfirst.log`, sha256 `b6ecb0fc...`): assertion `ec_set_repack missing`; passes in the tree (`logs/t5-pass.log`). `test_sycl_gpu` T16 (planar run against `ENGINE_SYCL_PLANAR=0` run: rows of a 1,100-token batch twice, single tokens and a 3-row batch bit-identical; hook calls == 3 x experts read in each hooked cache, 0 with the hook off; the gate and up slots of 4 experts of layers 0 and 34 equal `sk_iq3s_repack` of the file's bytes, 16 of 16): no fail-first run, because it does not compile against f088d76 (`ec_stats().repacks`, `sk_iq3s_repack`); its mutations (P5) below show it fails when the invariant breaks. T16's first run failed on my own wrong expectation (it counted the unhooked IQ3_S-less cache for layer 39: 0 hook calls); fixed in the test before any logged pass (disclosed; `logs/t7-*`).

Mutations (`tools/sycl/y5f_mutate.py`, disposable copies in `build/y5f/mut`, deleted; `mutations/<name>/{patch.diff,build.log,run.log,exit-code.txt,test.sha256}`): all caught.
| mutation | test | what fails |
|---|---|---|
| P1 hook skipped for prefetched slots | T33 | `layer 2 expert 0 part 0 byte 0: 18, want 19` |
| P2 hook after the part counts as read | T33 | `layer 1 expert 0 part 0 byte 0: 43, want 44` |
| P3 planar sub-block read one place off (both decodes) | `check_y5f` | mv 5154 bits differ, every configuration differs |
| P4 batch kernels still read the GGUF layout | `check_y5f` | batch configurations differ (NaN 482) |
| P5 repack twice (gpu_sycl hook) | T16 | rows differ, 16 of 16 slots not planar-of-file |
| P5b hook called twice (cache) | T33 | `byte 0: 70, want 69` |
| H1 head default `r1 sg32` | `check_y5f_head` | 148,034 and 150,404 logits differ |
| F_link (no `-foffload-fp32-prec-*`) | fp self-test | a/b differing 303,836 |

### Part 2: output head

The head (Q6_K, 248,320 rows) ran `sk_mv` "r1 sg16". "r4 sg16" has the same lane mapping (sub-block i, i+16, ... per lane, one reduction per row), so it gives the same bits: `check_y5f_head` compares all 248,320 logits of two inputs, 0 differ. It is now the default (`DEF_Q6_K = 2`). `r1 sg32` (the other fast layout of scout-15) changes the lane mapping and the logits (H1: 148,034 differ), so it is not used. Fail-first: default still r1 -> 2 FAIL lines (`logs/t8-failfirst.log`, test sha256 `ce0cfdf5...`). Head in the engine profile 5.70 -> 5.28 ms/token (-0.4). Kernel GB/s in scout-15's test: 71.0 -> 77.8.

### Checks

SYCL ctest 13/13 (`logs/ctest-sycl.log`), Vulkan ctest 14/14 (`logs/ctest-vulkan.log`). Byte for byte against f088d76 (`logs/cmp`, final binary): stdout and `--dump-logits` (includes the prefill's output row) identical for 1,314 (128,133,120 bytes), real 8K, code d1 and d2 (198,656,000 bytes), and 1,314 with `--mem-target-gib 16`. (Round 1 had `--dump-attn` die; round 2 turns planar off for it, see below.) `--draft-max 63` prints the note and runs (`logs/dump-attn-planar.log`, `draft63.log`).

### Distance from the ceiling

1,314 generation 22.66 tok/s = 44.1 ms/token on this host and load. 30 tok/s would be 33.3 ms: 10.8 ms short. What is left (scout-15): NVMe misses 4.4 ms (a bigger cache, end-of-Y5 sweep), dense Q8_0 and head at 78-89 GB/s of an assumed 100 GB/s ceiling, 40 waits. 30 tok/s is not reachable on this machine with these kernels; a GPU draft head (needs Q3_K/Q4_K kernels) is estimated at about 1 ms per draft step (scout-15), not done.

### Y5f round 2 (review rework)

Evidence: `docs/roadmap/sycl-evidence/Y5f/round-2/`. SK_PLANAR comment in `sycl_kernels.h` now describes the 220-byte chunks. Repack wording corrected (pool for single-token misses, measured cost above). `model_gpu_always(m)` reads `m->draft_max` / `m->dump_attn` (set from `model_params` at load; no file-level variable), placed above create_caches' comment block. `--dump-attn` turns planar off with a stderr note instead of dying; `tests/test_cli.sh` runs `--dump-attn` and compares its stdout and dump with the `ENGINE_SYCL_PLANAR=0` run.


## Power and cache sweep (Y5s)

Full sweep run by the user with `tools/sycl/sweep_power.sh` on 2026-11-17 (results `docs/roadmap/sycl-evidence/sweep/20261117-103058/`, analysis `docs/roadmap/sycl-evidence/Y5s/analysis/report.md` and `analysis.json`). 5 package limits (PL1/PL2 W, set on both RAPL zones) x 4 caches (`--cache-mib` 4096, 8192, 10240 and `--mem-target-gib 16`) x 6 cells, `-c 131072 -b 2048` (code d1: `-c 8192`, `--draft-max 1`); tok/s: warm and cold 1,314 prompt and real 8K prompt (prefill), 128 tokens after 1,314 and at real 8K (gen1314, gen8k), code d1 (200 tokens). W and J/token are of the phase measured (package energy_uj between the engine's own phase boundaries); "J/tok gen" is generation, "J/tok (8k)" is the real-8K prefill. Probes ran alongside gen1314 and long (tick lateness p99, compile p50, 512 MiB touch p99).

| limit | cache | warm 1314 | cold 1314 | real8k | gen1314 | gen8k | code d1 | prefill W (8k) | J/tok (8k) | gen W (8k) | J/tok gen | T max | fan | RSS GiB | probe tick p99 ms | compile p50 s | touch p99 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 35-37 | 4096 | 515 | 396 | 615 | 12.6 | 11.8 | 14.7 | 33.7 | 0.055 | 25.6 | 2.18 | 92 | 3000 | 9.9 | 0.64 / 0.88 | 0.4 / 0.4 | 0.78 / 0.81 |
| 35-37 | 8192 | 737 | 302 | 583 | 21.6 | 21.0 | 23.2 | 32.2 | 0.055 | 29.0 | 1.38 | 91 | 3000 | 13.6 | 1.47 / 0.45 | 0.4 / 0.3 | 0.80 / 0.86 |
| 35-37 | 10240 | 750 | 374 | 589 | 23.4 | 21.3 | 26.6 | 31.3 | 0.053 | 28.6 | 1.34 | 87 | 2950 | 15.6 | 0.67 / 0.88 | 0.4 / 0.4 | 0.83 / 0.83 |
| 35-37 | gov | 485 | 125 | 444 | 20.9 | 22.9 | 26.6 | 26.9 | 0.060 | 28.9 | 1.26 | 88 | 2950 | 15.3 | 0.60 / 1.32 | 0.3 / 0.4 | 0.81 / 0.62 |
| 25-30 | 4096 | 510 | 405 | 594 | 12.7 | 11.9 | 14.9 | 29.5 | 0.050 | 24.1 | 2.01 | 84 | 2700 | 9.9 | 1.31 / 0.99 | 0.4 / 0.4 | 0.81 / 0.82 |
| 25-30 | 8192 | 653 | 295 | 615 | 21.6 | 20.4 | 22.7 | 29.8 | 0.048 | 24.5 | 1.20 | 84 | 2950 | 13.6 | 0.39 / 0.47 | 0.4 / 0.3 | 0.80 / 0.78 |
| 25-30 | 10240 | 603 | 227 | 631 | 23.4 | 21.3 | 27.1 | 28.2 | 0.045 | 24.5 | 1.15 | 86 | 2950 | 15.6 | 0.66 / 0.73 | 0.4 / 0.3 | 0.73 / 0.85 |
| 25-30 | gov | 377 | 134 | 418 | 21.3 | 20.0 | 25.8 | 25.6 | 0.061 | 24.6 | 1.23 | 86 | 2950 | 15.9 | 0.12 / 0.61 | 0.3 / 0.4 | 0.73 / 0.65 |
| 20-25 | 4096 | 508 | 403 | 500 | 12.1 | 11.7 | 14.2 | 19.8 | 0.040 | 19.8 | 1.69 | 85 | 2700 | 9.9 | 0.62 / 0.39 | 0.4 / 0.4 | 1.01 / 0.95 |
| 20-25 | 8192 | 528 | 397 | 514 | 19.7 | 18.9 | 20.8 | 19.9 | 0.039 | 19.8 | 1.04 | 80 | 2650 | 13.6 | 0.40 / 0.40 | 0.4 / 0.4 | 1.38 / 0.70 |
| 20-25 | 10240 | 580 | 340 | 466 | 20.2 | 19.5 | 23.8 | 19.9 | 0.043 | 19.8 | 1.01 | 83 | 2650 | 15.6 | 0.48 / 0.54 | 0.5 / 0.4 | 1.42 / 0.86 |
| 20-25 | gov | 536 | 119 | 408 | 19.4 | 17.6 | 23.5 | 19.8 | 0.049 | 19.8 | 1.13 | 85 | 2650 | 15.9 | 0.61 / 1.23 | 0.4 / 0.4 | 1.00 / 0.98 |
| 15-20 | 4096 | 451 | 391 | 392 | 10.4 | 9.9 | 12.1 | 15.0 | 0.038 | 14.9 | 1.51 | 73 | 2650 | 9.9 | 2.36 / 2.00 | 0.7 / 0.7 | 1.61 / 1.36 |
| 15-20 | 8192 | 421 | 374 | 405 | 16.0 | 15.3 | 16.7 | 14.9 | 0.037 | 14.9 | 0.98 | 65 | 2350 | 13.6 | 1.86 / 0.98 | 0.6 / 0.7 | 1.49 / 1.55 |
| 15-20 | 10240 | 417 | 232 | 396 | 16.1 | 15.4 | 18.7 | 14.9 | 0.038 | 14.9 | 0.97 | 70 | 2350 | 15.6 | 1.39 / 2.84 | 0.6 / 0.7 | 1.95 / 1.62 |
| 15-20 | gov | 333 | 113 | 302 | 16.5 | 14.0 | 18.9 | 15.0 | 0.050 | 15.0 | 1.07 | 69 | 2350 | 15.8 | 0.53 / 0.97 | 0.5 / 0.5 | 1.31 / 1.30 |
| 10-15 | 4096 | 185 | 200 | 197 | 6.9 | 6.9 | 8.3 | 10.0 | 0.051 | 9.9 | 1.44 | 62 | 2250 | 9.9 | 2.00 / 2.21 | 0.9 / 0.9 | 2.28 / 1.84 |
| 10-15 | 8192 | 216 | 156 | 225 | 9.5 | 8.8 | 10.5 | 9.9 | 0.044 | 10.0 | 1.14 | 60 | 2300 | 13.6 | 1.37 / 2.38 | 0.8 / 0.8 | 2.01 / 2.67 |
| 10-15 | 10240 | 226 | 172 | 209 | 9.8 | 9.4 | 10.9 | 9.9 | 0.048 | 10.0 | 1.05 | 58 | 2300 | 15.6 | 2.21 / 0.98 | 0.8 / 0.8 | 1.86 / 2.63 |
| 10-15 | gov | 209 | 117 | 202 | 9.3 | 9.0 | 11.8 | 10.0 | 0.049 | 10.0 | 1.11 | 59 | 2300 | 15.9 | 1.22 / 2.58 | 0.8 / 0.8 | 1.71 / 2.14 |

Change against 35/37, median over the 4 caches:

| limit | warm 1314 | cold 1314 | real8k | gen1314 | gen8k | code d1 |
|---|---|---|---|---|---|---|
| 25-30 | -15.5% | 0.1% | 1.0% | 0.3% | -1.5% | -0.4% |
| 20-25 | -12.0% | -1.5% | -15.2% | -7.9% | -9.3% | -10.3% |
| 15-20 | -37.1% | -5.2% | -32.4% | -23.3% | -27.4% | -28.5% |
| 10-15 | -66.9% | -48.8% | -63.0% | -55.6% | -56.9% | -55.4% |

Responsiveness, median over caches and the two probed cells (engine off in brackets):

| limit | tick p99 ms | task p99 ms | compile p50 s | touch p50 s | touch p99 s |
|---|---|---|---|---|---|
| 35-37 | 0.77 (1.46*) | 2.9 (3.5) | 0.40 (0.30) | 0.73 (0.63) | 0.81 (0.66) |
| 25-30 | 0.64 (0.15) | 2.6 (3.3) | 0.40 (0.30) | 0.68 (0.63) | 0.79 (0.92) |
| 20-25 | 0.51 (0.15) | 3.0 (2.7) | 0.40 (0.30) | 0.72 (0.62) | 0.99 (0.64) |
| 15-20 | 1.63 (0.20) | 5.5 (3.4) | 0.65 (0.30) | 1.37 (0.56) | 1.52 (0.65) |
| 10-15 | 2.11 (0.31) | 7.9 (3.1) | 0.80 (0.30) | 1.81 (0.59) | 2.08 (0.75) |

Memory: MemAvailable minimum during the runs 12.4 GiB (4096), 9.2 (8192), 7.6 (10240), 7.4 (governor); RSS max 9.9, 13.6, 15.6 GiB, governor 13.5-15.9.

### Data quality

- One run per cell (reps 1), 60 + 60 rows, every rc 0, PL1/PL2 read back equal to the target in every row. The host carried other load throughout (load average median ~10, max 21), so noise is large: prefill differences under ~15% and generation differences under ~6% between single cells are within noise (probed vs unprobed repeats: warm 1,314 |p90| 12.5%, gen1314 |p90| 6.3%; one governor warm run varied by 46%). Conclusions use medians over the 4 caches.
- The user stopped thermald before the run and restarted it after. Limits read at the start: MSR 35/37 W and MMIO 35/37 W (PL4 96 W), so every 35/37 row had both zones at 35/37. A read-only check after the run, with thermald active again, read MSR 35/37 W and MMIO PL1 30 W / PL2 37 W (`docs/roadmap/sycl-evidence/Y5s/analysis/report.md`, section 4, thermald); earlier the same MMIO PL1 had read 20 W at 02:55 and 30 W at 03:23 on 2026-11-17, so thermald changes the value over time. The effects of thermald running were not measured.
- The run took 2.0 h (10:30:58 to 12:30:39) at `--reps 1`; the script's estimate for that (3.6 h) was too high.
- Compile probe resolution is 0.1 s; the 35/37 engine-off tick probe is an outlier (host load).
- Energy: 27,769 samples over 7,181 s, one wrap per zone, MSR and MMIO agree to < 1 J.

### Findings

- Generation draws 28.5 W at the median at 35/37 (maximum 29.6 W; 27.4 W median at 25/30, max 29.0 = PL2): 35/37 is effectively uncapped for generation, so 25/30 costs it nothing (gen1314 +0.3%, gen8k -1.5%, code -0.4%) and cold 1,314 / real 8K prefill are equal (0.1%, +1.0%). The cap acts in prefill only: warm 1,314 -15.5% median (noise-sensitive), ~4 W and 6 C less.
- Below 20 W the desktop gets slower, not faster: at 15/20 and 10/15 a short compile takes 2-2.7x its idle time, the 512 MiB touch 2.4-3x, the 4 ms task p99 doubles (CPU and GPU share the package budget). From 35/37 to 20/25 the engine costs the desktop the same small amount (compile +0.1 s, touch +0.05-0.1 s, tick p99 < 1 ms). 20/25 misses the 10% rule (generation -8 to -10%, real8k -15%); 15/20 is -23 to -37% and 10/15 -49 to -67%.
- The cache matters more than the cap: 4096 halves generation (12.6 vs 21.6 tok/s at 35/37) and lowers prefill ~30%; 10240 adds 8% generation and 15-19% on code d1 over 8192 for +2 GiB RSS (15.6 vs 13.6) and 1.6 GiB less MemAvailable at the minimum; probes show no clear cache effect.
- The governor (`--mem-target-gib 16`) is not a middle ground: RSS 13.5-15.9 GiB (up to 16.3 at its peak, above the 10240 fixed cache), warm prefill -20 to -40%, cold 1,314 at 113-134 tok/s against 227-405 for the fixed caches, generation similar to 8192.
- With thermald running it sets the MMIO PL1 itself; it has read 20 W and 30 W on 2026-11-17, and 30 W after the run (`docs/roadmap/sycl-evidence/Y5s/analysis/report.md`, section 4), while the MSR zone stays 35 W (the sweep itself ran with thermald stopped, both zones 35/37). The hardware applies the lower of the two, so the effective PL1 is the lower zone: a setting of 25 W on both zones holds only while thermald's MMIO PL1 is at least 25 W (it has read 20 W, and then the effective limit is 20 W, expected to be close to the quiet setting (20/25 W; not measured with thermald's values, and PL2 would differ from the quiet setting's 25 W)), and a 35 W setting is capped at the MMIO value (30 W when thermald sets 30 W). Not measured with thermald running.
- Cold 1,314 barely depends on the cap (GPU waits on NVMe, clock median 0-800 MHz); 4096 was the fastest cold at 35/37 (396 vs 302 at 8192), unexplained with one run each.

Decision (user, 2026-11-17): documented default **25/30 W + `--cache-mib 8192`**; alternatives 35/37 W + 10240 MiB (maximum speed) and 20/25 W + 8192 (quiet); avoid 15/20 W and below; documented only (no persistent unit). See `docs/runbook.md` section 11.

## P1: presets and model profiles (round 1)

What changed. Model-specific values moved from the code into data files: `profiles/qwen35moe.profile` holds the chat template pieces, the thinking-on and thinking-off assistant prefixes (`<think>\n` and `<think>\n\n</think>\n\n`, as in the GGUF's `tokenizer.chat_template`), the stop-token names (`<|im_end|>`, `<|endoftext|>`; the GGUF's eos token always stops too), the plain sampling defaults and the presets `coder`, `planner`, `chat` (values in docs/runbook.md section 12). `src/profile.c` parses the `key = value` format (line-numbered errors) and resolves the layers (neutral fallback, architecture profile, GGUF `general.sampling.*`, per-model profile, preset, command line); `--preset`/`-P` prints each value with its source. A missing architecture profile is an error. New flags: `--preset/-P`, `--min-p`, `--presence-penalty`, `--think on|off`.

Changed defaults, stated plainly. Without `--preset` the plain default temperature is now the GGUF's recommended 1.0 (it was main.c's own 0.6); top-p 0.95 and top-k 20 are unchanged (the GGUF's values). Runs with `--temp 0` are unaffected: greedy output, thinking on and no drafting are as before. The neutral fallbacks in the code, used only when neither the profile nor the GGUF gives a value: temp 1, top-k 0 (off), top-p 1, min-p 0, presence penalty 0, `--draft-max` 0, `--cache-mib` 6144, thinking on. The plain default cache stays 6144 MiB (machine-dependent, not in the plain profile defaults); the presets set 8192.

Presence penalty and min-p (sampler.c, CPU). Presence: llama.cpp's rule with repeat 1 and frequency 0 (`llama_sampler_penalties_apply`): `logit -= penalty` once for every distinct token in a window of the last 64 generated tokens (llama.cpp's `penalty_last_n` default), applied to a copy of the logits before top-k, also when `--temp 0`. The prompt is not in the window (a decision; llama.cpp's CLI counts it). Drafting: an emitted token and an accepted draft enter the history, a rejected draft never does; the MTP draft token stays the argmax of the head without the penalty; verification samples each row with the penalized sampler after the previous accepted tokens are in the history. min-p: llama.cpp's rule (keep logit >= best + ln(p), at least one token), implemented as a cut of the set top-p keeps; sluice's order differs from llama.cpp's in an old way (temperature is applied before top-p here, last there), unchanged.

Still in the code, P2's work (the per-architecture interface): the `qwen35moe` check and the key prefix in model.c (`general.architecture` literal, every `qwen35moe.*` key), `N_ROUTED` (model_impl.h), the tensor names, the pre-tokenizer for `qwen35`, the MTP head layout. The slot-size boost rule in model.c is tuned to this model (not changed).

Evidence (docs/roadmap/next-evidence/P1/round-1/): greedy runs without `--preset` at HEAD dc1ff59 and now are byte-identical in stdout and in the dumped logits (1,314-token prompt + 128 tokens; `--chat` with a short prompt; both again with `--draft-max 1`; `cmp-greedy.log`). Unit tests `profile` (parser: valid file, every error with its line; layers on a fake GGUF key set and a test per-model file) and `sampler_penalty` (exact values, window, drafts, min-p), CLI test `presets` (values and sources of the three presets, flag over preset, unknown preset, missing architecture profile, `--think off` token ids equal the template text's, per-model override, GGUF layer, presence penalty with and without `--draft-max 1`, chat preset with drafting). Mutations M1-M8 each fail a named test (`mut-*/`). All 21 ctest tests pass (each run in its own 16 GiB scope).

P1 round 2 (after review 1). Decided by the lead: the layer order stays (plain: fallback < architecture profile < GGUF `general.sampling.*` < per-model profile; presets: architecture `[preset X]` < per-model `[preset X]`; a chosen preset beats all plain values; flags beat everything), documented with an example in runbook section 12 and tested (`profile`, `presets`; swapping the per-model plain layer and the preset layers fails both). The presence-penalty window stays generated tokens only (accepted drafts in, rejected out), not the prompt: vLLM and SGLang apply it that way and Qwen's recommended presence penalty of 1.5 comes from those servers; llama.cpp also counts prompt tokens, so for the first 64 generated tokens (the think-off block, the end of the user's message) llama.cpp would penalize more. Other changes: `--help` names no architecture and the unknown-preset error lists the presets of the loaded profile; the printed source of a value is the profile file path (`.../profiles/qwen35moe.profile [preset coder]`); `cmake --install` installs the binary and the profiles.

## I1a: interactive mode (`-i`)

Design. `src/repl.c` runs a loop of turns on one loaded model. The first turn of a conversation renders the optional system part and the user turn from the profile's `chat.*` pieces; later turns append only the user turn and the assistant prefix, so the KV cache and recurrent state carry over and earlier turns are never read again (the interactive test checks turn 2's prompt-token count and `context A -> B`). A reply ends at a stop token, `-n`, Ctrl-C or `n_ctx` minus the assistant suffix; the suffix (`<|im_end|>\n`) is then decoded, so the context holds the end of the turn. The drafting loop (`--draft-max`, `-P coder`) is a copy of main.c's with the same rollback and a decode of the last emitted token; greedy sessions with `--draft-max 2` give the stdout and context ids of `--draft-max 0`. Ctrl-C during a reply keeps the partial reply and closes the turn; before the first reply token (prefill, its last batch, or a one-batch turn) it drops the whole turn (state saved before every turn with `model_state_save` and restored; a session with the dropped turn equals one without it, byte for byte). The status bar uses the scroll-region escape on the last line, is redrawn from the generation loop, re-reads the window size at each redraw and is restored on every exit path (see runbook section 13).

Deviation from the template's thinking handling. The GGUF template renders an earlier assistant turn without its `<think>` block unless `preserve_thinking` is true. sluice keeps the thinking in the context (close to the `preserve_thinking=true` rendering (the template also trims whitespace)) because stripping it would mean re-reading the history after every reply. Cost: more context used per turn. Effect on output: the model sees its earlier thinking, so later replies can differ from the default rendering; this was not measured.

Tests (`tests/test_interactive.sh`, `tests/pty_drive.py`, ctest `interactive`): two greedy turns equal one-shot runs on the same ids and on the rendered text; state carried; `/reset`, `/system`, `/think`, `/preset`, unknown command, `/quit`, EOF; multi-line turns; the Ctrl-C hooks (reply and prefill); context-full and does-not-fit; the 90% warning; drafting equivalence; pseudo-terminal cases for the bar, SIGINT in a reply, at the prompt (5 repeats) and in a prefill, SIGTERM, SIGHUP, a `die()` path, a resize (5 repeats), `--status off` and `TERM=dumb`. Round 3 made the Ctrl-C rule one: the state is saved before every turn (about 63 MiB copied; measured in review 3: median 2.76 ms per turn, 23 ms for the first save, no RSS or VmLck growth over 50 turns, docs/roadmap/next-evidence/I1a/review-3/); Ctrl-C before the first reply token drops the turn, after it the partial reply is kept. Its cases: the last prefill batch of a long turn, a one-batch turn, an 8,392-token turn at `-b 8000`, a long turn dropped after an earlier long turn, and Ctrl-C right after the first reply token, each followed by a turn that equals the session without the dropped turn; round 4 added a pty check that a dropped turn leaves no stale Ctrl-C (no spurious hint, one Ctrl-C at the prompt does not quit). A reply interrupted inside its thinking keeps the partial thinking and is closed with the assistant suffix without a `</think>` (the context holds an unclosed think block). Evidence: docs/roadmap/next-evidence/I1a/round-1, round-2, round-3 and round-4. Round 2 fixed a lost-signal race (SIGINT or SIGWINCH taken by a worker thread, seen in the CPU-only build) and the truncated-turn state after a prefill interrupt.

## U3: tool calling and its reliability (round 1)

Date 2026-11-22. Model Qwen3.6-35B-A3B-UD-IQ4_XS, SYCL build, preset `coder` (temp 0.6, thinking on, drafting as loaded: the preset's draft_max 1), sluice at the U3a commit 73efddf plus the uncommitted U3 tree, `-i --tools auto --tools-root <repo> -c 32768 --seed 1`, one fresh process per task, piped input. Tasks: tools/tools_tasks.json (10 questions about this repository, each with the tools that make sense, the path fragments a good call names, and a regular expression for the answer); harness: tools/tools_reliability.py; raw output docs/roadmap/tui-evidence/U3/round-1/reliability/.

Measured with the round-1 code; the round-2 changes (secret and hidden entries below an approved path stay closed, the call limit and the fit of results) do not touch what these tasks do. Size: the plan's 06:00 rule (2026-11-22) had passed when U3 started (11:28; the implementation review had not begun), so this is the reduced run: 10 tasks, coder only. The 20-30 task run with coder and planner moves to the server plan's tool-calling step (H4).

| Check | Result |
|---|---|
| right kind of tool for the first call | 10 of 10 |
| valid call syntax (no malformed call) | 10 of 10 |
| right path (a `path=` or `pattern=` argument of some call contains an expected file or directory name; the text of a `search` is not a path and does not count) | 6 of 10 (the four misses, t01, t02, t03 and t10, searched the whole project for the text, found the answer and answered right; the first count of 9 of 10 matched the search text too and was wrong) |
| stops when done (the last pass has no call, at most 8 calls) | 10 of 10 |
| the final answer matches the task's expected answer (a regular expression; it does not prove the answer came from the tool result) | 10 of 10 |
| calls per task | mean 1.4 (nine tasks 1 call, t08 five) |
| generated tokens per task | median 361, mean 509 (thinking included) |
| wall time per task | median 49 s, mean 66 s (the model is loaded again for each task, about 10 s) |

Notes: the question tasks are easy on purpose (a name, a value, a list); a harder agent task (several files, a wrong first guess) is not measured. With the tool results of `build/` in the way, an early version of `find_files` walked the build directory first and ran into its 20,000-entry limit; the walk is now breadth first and skips build output (docs/dev/tools-calling.md). Whether the model keeps this reliability at 32 K context with long results, and with the planner preset, is what the server plan's run will measure.


## E2: soak runs, leak check, F1 and the reference under load (2026-11-23)

Commit 3737626 plus the E2 working tree (uncommitted when measured). Model Qwen3.6-35B-A3B-UD-IQ4_XS, `-P chat --temp 0 --think off -n 128 -c 16384`, `tools/soak.py` (rules in the runbook, section 13). The machine was shared with other work (load average 4 to 13), AC power not readable from `/sys` here. Files: `docs/roadmap/epic-evidence/E2/round-1/`.

| Run | Turns | RSS start (turn 2) → end | VmLck start → end | Imports total/live start → end | Max growth at a /reset | tok/s first → last 10% (short / long / think) | Governor | Result |
|---|---|---|---|---|---|---|---|---|
| a: SYCL, `--cache-mib 4096 --draft-max 2`, /reset every 50 | 500 | 8,500 → 8,855 MiB (peak 8,939) | 8,211 → 8,211 MiB | 161/161 → 161/161 | RSS +11.8 MiB, VmLck 0 | 11.3→12.2 / 10.2→10.6 / 11.1→12.0 | off | PASS |
| b: SYCL, `--cache-mib 8192 --draft-max 0 --mem-target-gib 14`, memhog (floor 3 GiB), /reset every 50 | 200 | 5,636 → 6,955 MiB (peak 13,456) | 5,356 → 6,742 MiB | 113/59 → 657/81 | net of live imports within 64 MiB (residual 1,748-1,792 MiB at every /reset) | 10.3→9.6 / 10.2→7.8 / 10.1→10.4 (not a rule under memhog) | live imports fell 23 times and rose 105 times (min 59, max 181); the run printed no governor exit line | PASS |
| c: CPU-only build, `--cache-mib 4096 --draft-max 2`, /reset every 25 | 100 | 7,303 → 7,990 MiB (peak 8,001) | 17,398 → 17,398 MiB | 0/0 | RSS +25 MiB, VmLck 0 (the KV pages of a higher context reached: 6,529 against 4,877 tokens, 21 KB per token) | 7.7→5.7 / 5.7→6.3 / 6.6→6.2 | off | rss rule PASS; tps rule FAILED: short turns 7.73 → 5.74 tok/s |

Notes. (a) The 355 MiB between turn 2 and the end is the first warm-up (cache and KV pages touched once); after the first /reset the growth is 11.8 MiB over 450 turns, total imports never change (the fixed cache imports all its pieces at load), live imports return to 161 at each /reset. (b) The first attempt (`soak-b-oom/`) was OOM-killed at turn 166: memhog was started inside the 20 GiB scope and its 13 GiB counted against the cap; soak.py now starts it in its own scope. The second attempt (`soak-b-rule1/`) failed my first governor rules (a fixed baseline for RSS and live imports; the governor moves whole 64 MiB pieces); the final rule compares net of live imports and passes on the third run. Total imports grow with every grow of the cache (657 at the end). (c) The tok/s of the short turns drops in one step at turn 11 (about 7 to 5-6, then flat at 4.4-5.9), the first short turn after the first long turn, where the context jumps from about 0.9K to 2.3K tokens: the step follows the context (and the load average, which was 13 against 4 earlier), not drift. The rule compared the first 10% of a turn type with the last 10% across all contexts, so it mixed contexts; E3 changed `tools/soak.py` to compare within one 2,048-token context band (6 turns at least). Applied to the stored run (`soak-c.csv`, short turns: 0.0-2K 7.29 -> 7.05, 2-4K 5.14 -> 4.42, 4-6K 5.00 -> 5.94, all within the 25% band); the earlier c run (`soak-c-rule1/`) had the same step and the same RSS (it failed only the rss rule before the KV allowance).

**Leak check (CPU-only, AddressSanitizer with the oneAPI icx runtime; gcc's `libasan.so.8` is not installed and nothing was installed).** The 10 `-i` sessions of `tests/test_leaks.sh` (cycles of /reset, /preset, /think, /system, /stats with drafting off and on; Ctrl-C keep with and without drafting; Ctrl-C drop in the first and in the last batch, after an earlier long turn; tools; context full). First run: 4 sessions with drafting failed (and the 2 one-shot runs that were in the first version of the script) with 16 MiB + 8 KiB leaked once at exit (`mtp_rows`, `mtp_pending`, allocated in `model_load`, never freed in `model_free`); fixed; second run 10/10 clean (`leaks-run1.log`, `leaks-run2.log`); mutation (the two frees removed): the same report (`mut-leak/run.err`). The one-shot runs (no `-i`) report about 100 MiB in a handful of allocations at exit (tokenizer, settings, profile, never freed before the process ends): one-time, no turns, not changed. No per-turn leak was reported in any session.

**F1 (the `dbig` case of `tests/test_interactive.sh`).** 20 runs alone: 20/20 PASS, 25.8-52.9 s each (`dbig-alone.log`). 10 runs under load (memhog to 4 GiB available and 4 CPU burners): 10/10 PASS, 32.7-52.7 s (`dbig-load.log`). It never failed, so the cause of the earlier failure is not found; the case now runs under `timeout 900`.

**Y5c, the reference hang (`reference_gpu`, SYCL build, 10 runs under the same load).** 9 PASS (123-338 s); run 9 aborted in the `--dump-mtp` step (where Y5c hung) with `UR_RESULT_ERROR_OUT_OF_RESOURCES` (a SYCL exception, not a hang, `ref-load-run9/test.log`). That step alone, 25 times under load: 24 PASS, 1 `UR_RESULT_ERROR_DEVICE_LOST` (`mtp-load.log`); 25 times without load: 25/25 PASS (`mtp-alone.log`). No hang in 60 runs; no gdb or eu-stack on this host, so no stack was taken (the watchdog that records process state after 900 s never fired). Two Level Zero errors in 35 loaded runs and none in 25 unloaded runs: the iGPU runtime is fragile when memory is nearly exhausted (MemAvailable 0.6 GiB at the worst moments); not changed.

## E3: R1 speed-regression reference and B1 llama.cpp on this laptop (2026-11-24)

### R1: `tools/regress.py` and its first reference

`tools/regress.py` (about 5 minutes, [tools](dev/tools.md), runbook section 9 step 7) runs two settings of the power sweep's cells, alternated, 3 reps: the warm 1,314-token prompt and the 8,192 real ids (`-c 131072 -b 2048 --cache-mib 8192 --draft-max 0`, 128 generated tokens), and checks four metrics against `tools/regress_ref.json`. The band for FAIL is the largest of the documented noise rule (15% prefill, 6% generation) and the relative range of the reps; WARN is a drop beyond half the band.

First reference, written 2026-11-24 11:55 on commit c7bce3c plus the uncommitted E3 files (the binary `build/sluice` built 23 November 14:15, sha256 6be0cc28...; no source change), median (range) of 3 reps: **prefill 1,314 760.64 (569.59-780.82) tok/s, generation after 1,314 22.78 (22.68-23.16), prefill real 8K 722.72 (695.96-726.11), generation at 8K 21.97 (21.51-22.24)**. Conditions, as recorded in the file: AC online, battery 80% not charging, RAPL PL1/PL2 35/37 W (MSR zone) and 30/37 W (MMIO zone, thermald's), package temperature 49-91 C over the six runs. **It was not a quiet machine**: the load average was 2.7 at the start (the harness UI, and an unrelated project's test suite that runs on this laptop in a loop; in about 6 hours the load average was never below 2.1, so the reference is marked `"loaded": true` and was written with `--force`) and 6-13 during the runs (the runs themselves are 8 threads). The reference ranges are therefore wide (the first 1,314 rep read 570 against 780 in the others), which widens the prefill 1,314 band to 28% (the reference's generation ranges are tight, 2-3%, so its generation bands stay at the 6% floor; the 13% seen for generation 1,314 in the verify run came from that run's own 19.88-22.76 range). Under a loaded reference a prefill 1,314 drop of up to about 28% is at most a WARN; rewrite the reference on a quiet machine (parked in `docs/roadmap/epic-evidence/decisions.md`). `regress.py` now marks every verdict "loaded ... repeat on a quiet machine before trusting it" when the run or the reference is loaded. Note that it is above the Y5s numbers (653/615 at 25/30 W): the cap here was the as-found 35/37 W (MSR zone).

What the check did when exercised (all `--force`, load 11-20 at the start because the previous run's own 8 threads are in the load average: wait about 5 minutes between runs):

| Run | Result |
|---|---|
| Same binary against the reference | prefill 1,314 -6.9% PASS, generation after 1,314 -0.6% PASS, real 8K prefill -13.1% (band 15%) WARN, generation at 8K -1.6% PASS |
| Reference multiplied by 1.5 (`ref_fake_x1.5.json`) | all four FAIL (-33% to -45%), exit 1, and the output names that PL1 of the MMIO zone differed from the reference's (thermald moved it from 30 to 28 W between runs) |
| `SLUICE_BASE=build/uf2_3aaff45_sluice`, paired, run 1 | prefill 1,314 +10.3% PASS, generation +14.2% PASS, **real 8K prefill -25.7% FAIL, generation at 8K -9.0% FAIL** (current 531-547 tok/s in all three reps, base 717-718) |
| the same pair, run 2, 4 minutes later | all four PASS (prefill 1,314 -4.8%, generation -0.8%, real 8K +3.9%, generation at 8K +1.6%; ranges 381-750 for the 1,314 prompt) |

The run 1 FAIL is **not a regression of the E2 commit**: it did not reproduce, and the same binary read 696-726 against the reference an hour earlier. Another tenant's tests were running (load 14-20 before start, 96 C package temperature), and three reps of a slow patch can hit one binary three times in a row. **Round 2 correction of the cause:** the real 8K prefill follows thermald's MMIO PL1, which changes under the runs (it is read at the start of each run and the output names a difference from the reference's). Real 8K prefill medians against that value: 30 W 710-723 (reference, run 2 of the pair) and 628 (verify run); 28 W 531-547 (pair run 1) and 615 (the x1.5 run); **20 W 527 (round 2 run, range 513-591, `docs/roadmap/epic-evidence/E3/round-2/regress.out`)**. The 1,314-token prefill (about 2 s) and generation hardly move (745 and 21.5-22.8 at 20 W). So the pair's FAIL was most likely the cap, not the other tenant: both binaries run in the same minutes, but the cap moved between the first pair's reps. The run was FAIL (-27%) against the reference at 20 W; a FAIL with a different MMIO PL1 than the reference's is a power-state difference, not evidence of a regression: set the cap equal (the runbook, section 11) before comparing. The lesson for use: a FAIL under load must be repeated; on a loaded machine three reps do not keep a 25% error out. `real8k.ids` (sha256 32524210...) is checked at the start and the script prints how to restore it. The synthetic check of the verdict rule (8 cases, `docs/roadmap/epic-evidence/E3/round-1/verdict_check.py`) passes.

### B1: llama.cpp on the same laptop

**Versions.** sluice: `build/sluice` of 23 November 2026 (commit c7bce3c, GPU path, `-c 131072 -b 2048 --cache-mib 8192 --draft-max 0`, 8 threads). llama.cpp: the pinned commit 669204e (0.9.0-dev), built into new directories `reference/llama.cpp/build-b1-cpu`, `build-b1-sycl`, `build-b1-sycl-f16`, `build-vulkan` (the test build `reference/llama.cpp/build` is untouched). CPU: gcc 16.2.1 on the host, Release, `GGML_NATIVE=ON`, OpenMP. SYCL: **built and run in the `docker.io/intel/oneapi-basekit:latest` container** (icpx 2025.3.3; digest sha256:79a5e333ff6f773793d124b78047001c51cbcd53035e5100313abf2f771af95a), because the host's oneAPI has no oneMKL and llama.cpp's SYCL backend requires it; `GGML_SYCL_DNN=OFF` (no oneDNN anywhere), `GGML_SYCL_F16` off ("sycl") and on ("sycl-f16"), both built. The container runs with `--device /dev/dri`, the container's Level Zero driver 1.14.37020 found `Intel Arc Graphics`. Vulkan: built in a rootless `registry.fedoraproject.org/fedora:44` container (digest sha256:f08613fffc95f5c85c019b2f4ac9e9fb9bb84b9cfd59275671b84169567b157e; gcc, cmake, ninja, vulkan-headers 1.4.341.0, vulkan-loader-devel 1.4.341.0, **glslc 2026.1-1.fc44**, installed inside the container only; source mounted read-only), and **run on the host** (Mesa 26.2.6 `Intel(R) Graphics (LNL)`, `uma: 1`, `matrix cores: KHR_coopmat`; nothing installed on the host). Builds: `docs/roadmap/epic-evidence/E3/round-1/logs/build-*.log`.

**Same inputs.** The GGUF is `Qwen3.6-35B-A3B-UD-IQ4_XS`. The 1,314-token prompt is `tests/data/bench/long.txt`; its llama.cpp tokenization (`llama-tokenize`) equals sluice's `build/long.ids` id for id. `real8k.ids` has no text, so its text was rebuilt from the model's own vocabulary (`detok.py`) and `llama-tokenize` returns exactly the 8,192 ids (checked). `llama-completion -f TEXT -n N --temp 0 --ignore-eos -c 131072 -b 2048 -ub 2048 -t 8 -no-cnv -s 1`: greedy, the same context size, the same batch, the engine's own timings (`prompt eval time`, `eval time`). `llama-bench` was not used because its prompts are synthetic fills.

**Flags that keep experts in RAM.** CPU: `-ngl 0`. SYCL and Vulkan: `-ngl 99 --n-cpu-moe 99` (attention and shared weights on the GPU, all routed experts in host memory and **computed on the CPU**; sluice computes its experts on the GPU, streaming from its RAM cache and NVMe, so the two do not run the same plan). The comparison is therefore at one memory budget: sluice with `--cache-mib 8192` (13.6 GiB resident) against llama.cpp with its experts in host memory. llama.cpp with all layers on the GPU (no `--n-cpu-moe`) was not run, for memory: it needs the whole 17 GiB model in GPU-visible memory, and the run with the experts on the host already left MemAvailable at 0.7-2.4 GiB (see below). **Options of this llama.cpp version not tried in the main table:** `--n-cpu-moe N` below 99 (some layers' experts on the GPU), `--moe-cache-mib` (an experimental GPU cache for host experts, the closest analogue of sluice's cache) and `--fit`. Two probes of the reviewer, **1 rep each, n=1, load 2.5-2.6 at start, watchdog not fired**, SYCL F16, warm 1,314 prompt, 128 tokens (`docs/roadmap/epic-evidence/E3/review/probe-b1.jsonl`): `--n-cpu-moe 99 --moe-cache-mib 8192`: 64.9 tok/s prefill and 1.64 tok/s generation (lowest MemAvailable 10.4 GiB); `--n-cpu-moe 28` (the experts of 12 layers on the GPU): 164.8 and 7.83 (lowest 13.7 GiB). Neither moves llama.cpp near sluice's 718 and 21.5 in that cell; `--fit` was not measured.

**Warm and cold.** Warm: the model file is read into the page cache first (`cat`, 16-17 GiB resident by `fincore`), llama.cpp keeps its default warmup run, sluice decodes `--warm-tokens` 1442 / 8320 tokens before timing. Cold (`long-cold`): the file's pages are dropped without root (`posix_fadvise(DONTNEED)`; `fincore` read 0 before every cold run), llama.cpp runs with `--no-warmup`, sluice starts a new process with an empty expert cache, 16 tokens generated. `fill32k`: generation at 32K, **a cell where the two programs do not do the same work, kept out of the README**. sluice uses its own `--bench-fill-context 32768` (a timing fill with copies, 64 tokens after a 1,314-token prompt: its "prefill" column is that prompt, not 32K tokens); llama.cpp has no such fill, so it **prefilled the real 8K text four times (32,768 tokens)** and then generated 64 tokens (its prefill column is a true 32K prefill). 131K was not run: a true 131K prefill takes at least four times the 32K one (565-578 s for Vulkan, 990-1,290 s for the CPU build, per rep), and the GPU backends hold the model in GPU-visible memory outside the process's RSS (next paragraph), so there is no memory room to spare (the rule for this step: skip 131K for the GPU backends unless 32K left MemAvailable above 8 GiB; Vulkan left 0.7-4.3 at 32K, so it is excluded; SYCL F16 stayed above 15 GiB, so 131K was allowed for it, but it was not run for time: at least four times its 32K prefill of 195-234 s per rep, with attention cost growing with the context).

**Memory.** "Peak process RSS" is `VmRSS` of the engine's process sampled every 0.2 s from `/proc` (also inside the container), with its file-backed part (`RssFile`); for sluice it is the mlocked cache and weights (13.6 GiB, the same as its own `peak rss` line), for the CPU and SYCL builds mostly the mapped model file (reclaimable). **Vulkan's process RSS is 0.2 GiB and means nothing**: its weights are not in the process's RSS and not in the page cache afterwards (`fincore` 0.0-0.9 GiB after the run), and the system's MemAvailable fell by 16-23 GiB, so they sit in GPU-visible memory the driver holds (an inference from those three readings, not looked at in the driver). "Held in RAM" is the drop of `MemAvailable` from the start of the run to its lowest sample (it counts the reclaimable page cache as available, so it is small for the mmap-based CPU and SYCL runs and the real cost for sluice and Vulkan, which hold anonymous or pinned memory). Vulkan took the machine down to **0.7-2.4 GiB MemAvailable in 11 of its 12 runs** (4.3 in the last), and its third 32K rep took 2,817 s of wall time for the same work as 565-578 s; the laptop then crashed (cause not diagnosed; the Vulkan jobs were the last before it). After the crash every model run has a watchdog (`watchdog.py`, kills the run's named scope when MemAvailable stays under 3 GiB; tested against `tools/memhog.py`: it fired at 8.82 GiB on a 9 GiB limit and ended the scope) and llama.cpp GPU backends run in a 14G scope. Vulkan was not rerun; its rows are from before the watchdog. **Caveat on the start state:** after the reviewer's two SYCL probes MemAvailable stayed 11-14 GiB below its start for minutes (26.5 to 11.9 GiB, back to 28 GiB about 7 minutes later; 26.6 to 15.4 GiB, still 16.2 GiB at the end of the review) with no process holding the memory; the cause is not known (the page cache, the GPU driver, or the other tenant's containers cycling at the same time). If the driver keeps memory after exit, the "Held in RAM" and `mem0` readings of the rotated runs can carry the previous run's memory. A rerun should record MemAvailable before each run and wait for it to recover. The only run after it that loaded llama.cpp was the CPU 32K cell (watchdog never fired; minimum 19.1 GiB; scope 16G, so its mapped 17 GiB file was partly evicted and re-read).

**Conditions.** AC online, battery "not charging", never discharging (80% when read at the R1 run), RAPL PL1/PL2 35/37 W (MSR) and 20-30/37 W (MMIO, thermald), cap not changed by this step. **The machine was shared**: an unrelated project's tests ran in a loop beside these runs (load average 2.2-7.7 at the start of the runs, package 46-93 C), so the llama.cpp rows (CPU in particular) are noisy and differences below about 15% (prefill) and 6% (generation) mean nothing; the engines were rotated (the first of the round changes every rep), 3 reps each, one model run per scope under the model lock. Raw records `docs/roadmap/epic-evidence/E3/round-1/b1/b1.jsonl` (57 runs, all exit 0), raw logs in `b1/raw/`.

Median (range) of 3 reps (generation counts 128 tokens, 16 for cold, 64 for 32K):

**long-warm**

| Engine | n | Prefill tok/s | Generation tok/s | Peak process RSS GiB | of it file-backed GiB | Held in RAM (MemAvailable drop) GiB | Load | Temp C | Wall s |
|---|---|---|---|---|---|---|---|---|---|
| sluice | 3 | 718.5 (615.1-762.2) | 21.50 (21.22-22.36) | 13.6 (13.6-13.6) | 0.1 (0.1-0.1) | 12.8 (10.6-13.5) | 3.5-4.5 | 54-66 | 34 (29-40) |
| cpu | 3 | 64.7 (63.5-67.3) | 6.74 (6.17-7.65) | 19.5 (19.5-19.5) | 16.6 (16.5-16.6) | 3.1 (0.1-3.5) | 3.5-4.8 | 52-85 | 43 (39-43) |
| sycl | 3 | 38.2 (38.0-67.0) | 6.01 (5.40-6.32) | 17.4 (16.8-17.4) | 17.2 (16.7-17.2) | 7.8 (1.9-9.3) | 4.1-4.5 | 53-79 | 129 (117-137) |
| sycl-f16 | 3 | 95.0 (89.6-139.8) | 5.55 (4.83-8.12) | 17.4 (17.4-17.4) | 17.2 (17.2-17.2) | 3.3 (2.1-5.3) | 4.2-4.4 | 57-89 | 115 (99-132) |
| vulkan | 3 | 189.2 (174.6-209.1) | 7.04 (6.31-7.10) | 0.2 (0.2-0.2) | 0.0 (0.0-0.0) | 16.9 (16.7-22.9) | 4.1-4.8 | 58-91 | 46 (44-121) |

**real8k-warm**

| Engine | n | Prefill tok/s | Generation tok/s | Peak process RSS GiB | of it file-backed GiB | Held in RAM (MemAvailable drop) GiB | Load | Temp C | Wall s |
|---|---|---|---|---|---|---|---|---|---|
| sluice | 3 | 688.3 (658.8-725.0) | 20.40 (20.28-20.41) | 13.6 (13.6-13.6) | 0.1 (0.0-0.1) | 13.6 (13.6-14.1) | 3.8-4.9 | 53-67 | 49 (49-61) |
| cpu | 3 | 51.4 (50.7-52.7) | 5.67 (5.35-5.81) | 19.6 (19.5-19.6) | 16.6 (16.5-16.6) | 3.2 (0.1-4.9) | 6.3-6.4 | 66-83 | 184 (181-193) |
| sycl | 3 | 42.7 (40.2-77.2) | 5.55 (5.52-6.41) | 17.3 (17.3-17.4) | 17.2 (17.1-17.2) | 8.2 (8.1-8.9) | 5.8-6.3 | 52-72 | 294 (203-307) |
| sycl-f16 | 3 | 176.8 (157.6-183.0) | 5.89 (4.21-6.26) | 17.4 (17.1-17.4) | 17.2 (16.9-17.2) | 2.6 (1.0-7.7) | 4.3-5.0 | 59-67 | 151 (150-156) |
| vulkan | 3 | 144.3 (137.5-151.4) | 6.23 (5.08-6.43) | 0.2 (0.2-0.2) | 0.1 (0.0-0.1) | 16.5 (16.0-19.4) | 3.9-4.5 | 60-71 | 102 (96-103) |

**long-cold**

| Engine | n | Prefill tok/s | Generation tok/s | Peak process RSS GiB | of it file-backed GiB | Held in RAM (MemAvailable drop) GiB | Load | Temp C | Wall s |
|---|---|---|---|---|---|---|---|---|---|
| sluice | 3 | 287.9 (268.8-291.4) | 12.45 (11.99-12.88) | 13.6 (13.6-13.6) | 0.1 (0.1-0.1) | 13.9 (13.9-14.1) | 3.8-5.6 | 46-65 | 13 (12-26) |
| cpu | 3 | 63.2 (62.7-67.5) | 6.47 (5.49-6.85) | 18.7 (17.9-18.9) | 15.7 (15.0-16.0) | 0.3 (0.1-2.3) | 4.0-4.6 | 47-93 | 30 (29-31) |
| sycl | 3 | 26.8 (25.1-35.6) | 0.51 (0.48-0.51) | 15.5 (14.4-16.9) | 15.3 (14.2-16.7) | 7.6 (0.7-7.9) | 4.3-5.4 | 52-81 | 92 (78-96) |
| sycl-f16 | 3 | 44.2 (38.9-52.7) | 0.41 (0.35-0.43) | 13.9 (12.8-15.1) | 13.4 (12.4-14.9) | 0.6 (0.5-1.6) | 3.8-4.1 | 59-60 | 79 (74-84) |
| vulkan | 3 | 141.4 (66.7-178.2) | 7.83 (2.18-8.34) | 0.2 (0.2-0.2) | 0.1 (0.0-0.1) | 15.7 (14.5-16.0) | 4.3-5.1 | 60-85 | 30 (25-40) |

**fill32k**

| Engine | n | Prefill tok/s | Generation tok/s | Peak process RSS GiB | of it file-backed GiB | Held in RAM (MemAvailable drop) GiB | Load | Temp C | Wall s |
|---|---|---|---|---|---|---|---|---|---|
| sluice | 3 | 678.8 (655.7-693.4) | 14.91 (13.62-15.00) | 13.6 (13.6-13.6) | 0.1 (0.1-0.1) | 10.2 (7.0-13.9) | 2.7-4.1 | 66-82 | 20 (18-25) |
| cpu | 3 | 29.4 (26.2-33.8) | 3.24 (1.99-3.25) | 19.6 (16.5-19.7) | 16.6 (13.4-16.6) | 3.4 (0.2-4.4) | 3.5-7.7 | 82-85 | 1140 (992-1292) |
| sycl-f16 | 3 | 224.3 (221.7-284.2) | 7.20 (6.81-14.39) | 17.3 (16.7-17.4) | 17.1 (16.5-17.2) | 1.2 (1.0-6.7) | 2.2-3.3 | 56-89 | 231 (195-234) |
| vulkan | 3 | 62.9 (60.4-89.6) | 7.37 (7.32-9.24) | 0.2 (0.2-0.2) | 0.0 (0.0-0.0) | 23.1 (16.8-23.2) | 4.0-4.6 | 66-85 | 578 (565-2817) |

Not run, with the reason: llama.cpp SYCL (F16 off) at 32K (it was already 2-4 times slower than SYCL F16 in the 1,314 and 8K cells; a 32K prefill would have taken it more than 15 minutes per rep); 131K for every llama.cpp backend; llama.cpp with all experts on the GPU. oneDNN builds of SYCL (not installed).

**Reading.**
- **Warm cells, this memory budget** (sluice `--cache-mib 8192`, experts computed on the GPU from its RAM cache; llama.cpp with `-ngl 99 --n-cpu-moe 99`, experts computed on the CPU): sluice was 3.8 times faster than the best llama.cpp backend on the warm 1,314 prompt (718 against Vulkan's 189 tok/s), 3.9 times on real 8K (688 against SYCL F16's 177), and 3.1 times at generation after 1,314 (21.5 against Vulkan's 7.0 tok/s; SYCL 6.0, SYCL F16 5.6 and the CPU build 6.7 are the same class). This says nothing about llama.cpp with every layer on the GPU (not run) or about the options in the paragraph above beyond the two n=1 probes.
- **Cold** (file dropped from the page cache, 16 tokens): sluice 288 tok/s prefill against 141 (Vulkan, range 67-178) and generation 12.5 against Vulkan's 7.8, i.e. about 2 times and 1.6 times; the CPU build did 63 and 6.5 (4.6 times and 1.9 times).
- **32K generation, not the same work**: sluice 14.9 tok/s (range 13.6-15.0) after its KV-copy fill (`--bench-fill-context`; the DeltaNet state is that of the 1,314-token prompt) against llama.cpp after a real 32,765-token prefill: Vulkan 7.4, SYCL F16 7.2 (range 6.8-14.4: one rep reached sluice's median), CPU 3.2. Three reps under load; the ratio of about 2 is indicative only.
- llama.cpp's SYCL backend is slower than its CPU build at generation and, without F16, at prefill (38-43 tok/s against 51-65); F16 doubles or triples its prefill (95-224). Its numbers vary by 2 between reps (38-67, 90-140): the other tenant, the JIT of the container and thermal state all play; do not use a single row.
- Cold costs sluice a factor 2.5 in prefill (288 against 718) and 1.7 in generation; llama.cpp CPU does not care (63 against 65, it has read the file in its load: 17-21 s) and the GPU backends pay in their load time (SYCL 25-52 s, Vulkan 7-20 s, not in the table), with cold SYCL generation at 0.4-0.5 tok/s for the first 16 tokens while the file is paged in.
- **Memory, like with like.** sluice: 13.6 GiB RSS, all of it locked anonymous memory (its cache, weights and KV; `RssFile` 0.1), lowering MemAvailable by 7-14 GiB (lowest reading 3.0 GiB, with another tenant holding memory). llama.cpp CPU and SYCL: 17-19.7 GiB RSS of which 16.5-17.2 is the mapped model file, i.e. reclaimable page cache, with a MemAvailable drop of only 0.1-9 GiB (medians 0.3-8.2) because the page cache counts as available; they pay in cache that other programs may evict. Vulkan: 0.2 GiB RSS but a MemAvailable drop of 16-23 GiB (pinned, not reclaimable). So sluice holds more non-reclaimable memory than llama.cpp CPU/SYCL and less than Vulkan; "13.6 GiB against 17 GiB" is not a like-for-like saving.

## E5: memory work, E5.2 to E5.5 (2026-11-29/30)

Machine: Core Ultra 7 258V, 32 GiB, AC, PL1 35 W (effective 30 to 20 W while a run goes on), GPU path, model `Qwen3.6-35B-A3B-UD-IQ4_XS`. Evidence in `docs/roadmap/epic-evidence/E5/{2,3,4,5}/`. Load at the start of every timed run is in the table notes; the machine is shared with a desktop, so "quiet" means load below 2.

| What | Result | Conditions |
|---|---|---|
| Idle release (E5.2) | 7,127 MiB of the expert cache returned (VmLck down by that) at `--cache-mib 8192` after the idle time; the first key of the next message starts the regrow | `E5/2/round-2/measure.py`, -i test path |
| Regrow of 113 pieces (7.1 GiB), huge pages asked for (E5.3, E5.4 before the change) | 3.0 to 4.2 s whatever the number of allocator threads (1, 2, 4, 8: 3.01, 3.16, 3.22, 3.43 s); kernel time 4.0 s of 4.35 s | load 1.7 to 3.7, `E5/3/round-1/threads*.txt`, `E5/4/round-1/probe-*.txt` |
| Same, pieces without `MADV_HUGEPAGE` (E5.4) | 1.2 to 1.3 s (reviewer: 1.07 to 1.10 s against 7.72 to 7.82 s with huge pages, 750 failed compactions per run, 3 alternating pairs) | the cause: a huge-page fault finds no free 2 MiB block, stalls in direct compaction and falls back (`thp_fault_fallback` +1,800, `compact_stall` +384 over a populate of 3.5 GiB) |
| Speed with the pieces without huge pages | 8K prefill median 836 against 755 tok/s with them, generation 23.55 against 23.6 (reviewer, 6 ABBA pairs, load 1.96); `tools/regress.py` paired against 21158e0 all PASS | `E5/4/review/r8k_pair.txt` |
| Time to the ready line, `-i` at `--cache-mib 8192` (E5.4) | 0.75 s with the cache started small and grown in the background, 1.8 s fixed (no huge pages), 6 to 8 s fixed before E5.4; the cache is full 1.75 s after launch; the warm turns are the same | `E5/4/round-1/gm-*`, load 1.8 to 2.2 |
| Governor against a fixed cache of the same size, warm prefill, before E5.5 | long (1,314 tokens) -35% (median of 4 pairs, 511 / 552 / 547 / 549 against 838 tok/s), real8k -36%; generation within 1% (long +0.3%, real8k -0.3%) | target 14 GiB (cache 8.55 GiB) against `--cache-mib 8704`, 4 alternating pairs, load 1.8 to 2.0, `E5/5/round-1/pairsA.summary` |
| Where it went (E5.5) | prefetch off whenever the governor was on (hit rate 66%, 4 GiB read synchronously): -33%; a tick every 0.25 s that waited for the read-ahead and resized the cache at every tick (140 ticks at 14.8 ms, 137 resizes in an 8K run): -2 to -6% and generation; the odd-sized layer groups lost their full-size pools when the governor scaled the cache from its creation size (handoff waits of 35 to 41 ms at layers 34 and 38): -4% | `probe-*.err`, `docs/dev/expert-cache.md` last section |
| Governor against fixed after E5.5 | long prefill -0.1%, generation +1.1%; real8k prefill +5.6% (two slow fixed runs; the other two pairs +0%), generation -0.8% (medians of 4 pairs, same conditions) | `E5/5/round-1/pairsG.summary`; the governor is the default in `--tui` and `-i` |
| Default governor in use (E5.5) | `-i` with no flags: target 24 GiB, the cache starts at 8192 MiB, no shrink in a calm run, 2 resizes; started at its most (17 GiB) it shrank four times to 2.7 GiB within 10 s because its own burst raised the PSI | `E5/5/round-1/def.*` |

A governed run under outside pressure is slower by design: in the reviewer's third pair of the E5.5 round another program's memory made the governor shrink (prefill -17%, generation -29% against the fixed cache); that is the governor doing its job (it gives the memory back), not a regression. In a cgroup the governor now counts the cgroup's limit as the memory it has (E5.5 round 2): a default `--tui` session in a 12 GiB scope runs five turns with `memory.peak` 9.2 GiB (`E5/5/round-2/test_governor_cgroup.log`); the round-1 binary reached the limit.

The warm-prefill gap of the governor, 20 to 40% in the plan, was real (35 to 37% at equal size); after E5.5 it is inside the noise (3% rule). Not measured: a fixed cache of 14.6 GiB against the governor at a target of 24 GiB (the fixed run took MemAvailable below 3 GiB and memwatch stopped it: this desktop has 9 to 12 GiB in other programs).

## E5.6: X1, expert cache ideas from ds4 (2026-11-30, round 2): the hot-list preload built, decay and seeded counters not

Question: do (b) hotness decay (halve the per-expert counters every 16, 64 or 256 decode tokens), (c) a built-in hot list, as seeded counters or, as ds4 does it, as a preload of the top-N experts at start, or (d) ds4's prefill read rule (selected experts sorted into file order, adjacent reads merged) improve the cache enough to build? Method: traces of the real routing on the GPU (`SLUICE_TEST_TRACE_EXPERTS` / `--dump-experts` with `SLUICE_TEST_TRACE_MARKS`): a mixed `-i` session of 9 turns that changes topic (code, prose, Italian, maths, a 1,731-token code paste, a 1,433-token documentation paste, maths in English, Italian, code again; 668 decodes) and the cold 1,314-token and 8K prompts with 128 generated tokens; replayed by `tools/sim_hot.py` at 4, 8 and 14 GiB with the real `take_slot` rule: the pools as `create_caches`, LRU, in batches of 16 tokens or more a fresh load is the next victim unless its layer is within its quota (decided at release, in the order of the pinned list), and in batches of 1,024 tokens or more the quota with the key `counts << 32 | heat`: from the cold end, any slot of any layer over its quota, the lowest key, ties the coldest. (Round 1 took the layer with the largest excess; that was wrong and hid the loss of key decay.) Validation against the real 1,314 prompt at 8 GiB: decode hit rate 95.05% simulated against 94.7% real, 2.9 against 3.03 GiB read in generation. What the replay does not model is the read-ahead (13.8 GiB prefetched against 12.0 GiB of simulated prefill misses), and the read-ahead also takes its order from the key, so a key decay would reorder it too; that effect is not in the numbers. The reviewer's partial rule gave 94.72% / 3,106 MiB; the remaining difference is the read-ahead.

Today's policy and the preload (`docs/roadmap/epic-evidence/E5/6/round-2/sim_hot.md` has every variant; "Preload MiB" is read once at start, not in the run; "nan" = the trace has no short prompts):

| Trace | Cache MiB | Policy | Decode hit | Prefill (>=1,024 tokens) hit | Short prompt hit | MiB read in the run | Preload MiB | Read + preload MiB |
|---|---|---|---|---|---|---|---|---|
| session | 4096 | today | 85.71% | 25.23% | 33.75% | 96873 | 0 | 96873 |
| session | 4096 | preload | 85.90% | 25.23% | 39.55% | 92956 | 4488 | 97444 |
| session | 8192 | today | 95.67% | 57.27% | 60.39% | 45416 | 0 | 45416 |
| session | 8192 | preload | 96.03% | 57.22% | 72.73% | 37367 | 8255 | 45622 |
| session | 14336 | today | 99.69% | 98.10% | 77.71% | 14041 | 0 | 14041 |
| session | 14336 | preload | 99.92% | 99.09% | 99.63% | 670 | 14167 | 14837 |
| long | 4096 | today | 84.73% | 0.00% | nan% | 20796 | 0 | 20796 |
| long | 4096 | preload | 85.28% | 19.44% | nan% | 18058 | 4573 | 22631 |
| long | 8192 | today | 95.05% | 0.00% | nan% | 14908 | 0 | 14908 |
| long | 8192 | preload | 95.73% | 49.65% | nan% | 8498 | 8340 | 16838 |
| long | 14336 | today | 99.22% | 0.00% | nan% | 12507 | 0 | 12507 |
| long | 14336 | preload | 99.91% | 98.93% | nan% | 181 | 14266 | 14447 |
| real8k | 4096 | today | 82.99% | 19.10% | nan% | 49997 | 0 | 49997 |
| real8k | 4096 | preload | 83.20% | 24.76% | nan% | 46995 | 4571 | 51567 |
| real8k | 8192 | today | 94.80% | 44.27% | nan% | 30829 | 0 | 30829 |
| real8k | 8192 | preload | 95.01% | 57.03% | nan% | 24321 | 8338 | 32660 |
| real8k | 14336 | today | 99.78% | 72.77% | nan% | 13716 | 0 | 13716 |
| real8k | 14336 | preload | 99.98% | 99.13% | nan% | 446 | 14237 | 14683 |

Gate: a variant builds if it reads 3% fewer MiB in the run (or hits 3 points more in decode) at some size and loses no more than 1% of the reads (or 1 point of hit rate) anywhere, against today, per trace and size. The code applies the "+3 points" clause it prints. Result (a positive percentage is fewer reads):

- keydecay16: no gain; loses 6.1% of the reads at session@8192. keydecay64: loses 3.4% at session@8192. keydecay256: no gain, no loss.
- lfu16: loses 1.5% (session@4096) and 6.1% (session@8192). lfu64: loses 8.9% and 2.7%. lfu256: loses 21.6% and 7.2%, 7.7 points of hit rate at session@4096.
- today+seed (counters seeded from the other traces, leave-one-out, scaled to 64): gains 4.2% on long@8192 but loses 2.3% on real8k@8192: fails. The decay variants with a seed fail the same way.
- preload (the cache filled at start from the same list, today's policy afterwards): fewer reads in the run everywhere, +4.0 / +17.7 / +95.2% on the session at 4 / 8 / 14 GiB, +13.2 / +43.0 / +98.6% on the cold 1,314 prompt, +6.0 / +21.1 / +96.7% on the 8K; decode hit rate +0.19 to +0.69 points; no loss anywhere: **passes**. The cold-prompt hit rate (prefill of 1,024 tokens or more) goes from 0% to 19% (4 GiB), 50% (8 GiB), 99% (14 GiB) on the 1,314 prompt. preload+seed adds up to 7 points of reads on the 1,314 prompt and loses 0.6 to 0.7 points of decode hit rate on the 8K: not worth a second mechanism. preload50 (half of each pool) passes too and gains half as much.

The cost of the preload: its bytes are about the size of the cache (8.3 GiB at 8 GiB, 4.5 at 4, 14.2 at 14), read once at start. Reads in the run plus the preload are 0.5 to 13% higher at 4 and 8 GiB (session@8192 +0.5%, 1,314 prompt@8192 +13%) and 6 to 15% higher at 14 GiB: the net bytes do not fall (the preload reads experts a trace never asks for); the gain is that the reads move out of the first prompt into the idle time after start. The built preload fills only free slots up to the governor's budget, so it never reads more than the cache holds.

Decision: (b) no; (c) seeded counters no; (c) as a preload **yes, built**. The preload is a setting, `--preload-hot on|off` (config key `preload_hot`), default on in `--tui` and `-i` on the GPU when `profiles/<arch>.hotlist` exists (`profiles/qwen35moe.hotlist`, made by `tools/make_hotlist.py` from the three traces: 10139 of the 10240 experts, counts 1 to 64; the same traces are the ones the gate was run on, so the gain on other prompts is the unmeasured part). Sluice before this: `--expert-counts FILE` only loads counts as a hint for the key, and `--preload-mib N` (with `--expert-counts` or `--prompt-cache`) calls `model_preload`, which acquires the top-N counted experts before the first decode of a one-shot run; `-i` and `--tui` refuse both. Built: `model_hot_list_load`, `model_preload_start`, `model_preload_step`: after the start-small growth has its pieces, the UI's idle loop (`term_bg_set`) loads chunks of 24 experts, layer by layer in rank order, between turns and never inside a turn (the `idle_busy` guard, a `die` self-check in `main.c`, and `model_preload_step` dies inside a decode); only free slots are filled, nothing is evicted, so the governor's budget and a prompt that came first are kept. After an idle release the plan is not redone (the first turn regrows the cache as before).

Paired measurement on the real model (`-i` piped, fixed `--cache-mib 8192`, delay 12 s before the first prompt, five turns of about 1,300 tokens, 4 alternating pairs, load 1.75 to 1.97, AC, PL1 35 W, the model file in the page cache; evidence `round-2/pm-*`): UI ready 0.79 to 0.83 s in both modes; the preload line (8.3 GiB loaded) arrives 4.64 to 4.77 s after launch; turn 1 (cold) prompt 4.26 to 4.30 s without, 1.92 to 2.45 s with (-44% on the median); turns 2 to 5 equal; turn 1 generation +3 to +5% tok/s. A user who types within the first 5 s meets a partly filled cache (the pty test `tui_preload` types at once: the answer is byte-identical and the preload never runs inside the turn). Held-out check by the reviewer (prompts on topics not in the traces, the shipped list, same set-up): a GPL licence text of 1,036 tokens, cold first prompt 4.25 s off, 1.68 s on; Python `json.decoder` code of 1,494 tokens, 3.24 s off, 2.41 s on (noisy load); second turns equal. Not measured: a cold page cache.

(d) The read rule, replayed on the misses of the batches of 1,024 tokens or more at gap 0 (only experts with consecutive ids merge; bridging gaps of one or three experts reads 3 to 74% more bytes, so it is out):

| Trace and cache | Prefill reads, sluice -> merged (gap 0) | Bytes |
|---|---|---|
| session 4096 | 38646 -> 13110 (-66.1%) | 18199 -> 18100 MiB (-0.5%) |
| session 8192 | 22086 -> 13461 (-39.1%) | 10433 -> 10399 MiB (-0.3%) |
| session 14336 | 981 -> 954 (-2.8%) | 461 -> 461 MiB (-0.0%) |
| long 4096 | 25602 -> 3738 (-85.4%) | 12093 -> 12008 MiB (-0.7%) |
| long 8192 | 25602 -> 3738 (-85.4%) | 12093 -> 12008 MiB (-0.7%) |
| long 14336 | 25602 -> 3738 (-85.4%) | 12093 -> 12008 MiB (-0.7%) |
| real8k 4096 | 85866 -> 23088 (-73.1%) | 40571 -> 40326 MiB (-0.6%) |
| real8k 8192 | 59151 -> 22755 (-61.5%) | 28033 -> 27891 MiB (-0.5%) |
| real8k 14336 | 28899 -> 4806 (-83.4%) | 13660 -> 13566 MiB (-0.7%) |

Reads fall by 3 to 85%, the bytes by 0 to 0.7%. The SSD side: `tools/ssd_read_sizes.py` (O_DIRECT, 32 threads, random offsets): 0.59 MiB reads 2.52 GB/s, 1.17 MiB and larger 4.5 to 4.7 GB/s; the real read pattern is not random and `tools/ssd_replay.py` replays it; the round-1 result stands (it saves about 0.2 s of a 4.3 s cold prompt at the measured rate): (d) not built. For E5.8: rank it low; a cheap variant, issuing the same reads in id order, can be measured alone.

Carried: the default target is capped by `memory.high` too (`gov_cgroup_limit`, unit test). New code: `ec_regrow_ready`, `model_hot_list_load/preload_*`, `term_bg_set`/`term_busy`, `profile_find_file`, `main.c` (`--preload-hot`, `setup_preload`), tests `preload` (unit), `repl_preload` and `tui_preload` (pty, in `grow_pty`), `sim_hot` (the victim rule and batches of 1,024 tokens), 14 mutants killed (round 3: the 12 listed in round 2 plus an idle release ending the preload and the preload's room rule).

## E5.7: memory sweep of the interactive modes and the defaults (2026-12-01)

Question: do the defaults of `--tui` and `-i` (governor 24 GiB or 75% of RAM capped by the cgroup, start at 8192 MiB, background growth, hot-list preload, idle release 300 s) and the one-shot cache (8192 MiB) hold up against fixed caches of 4, 8 and 12 GiB and the governor at 16 GiB? Method: `tools/sweep_mem.py` (runbook section 9, `docs/dev/tools.md`): one `-i` session per run (test path, piped input), the same eight turns in every mode (turn 1 about 1.5K tokens, the first prompt after the ready line plus 12 s of typing time, turn 2 the same size warm, turn 3 about 9.5K tokens of new text, turns 4 to 8 five short mixed turns of 90 to 128 generated tokens; `-c 16384`, `-n 128`, greedy, `--think off`, `--tools off`, hot-list preload on), run under `flock build/model-run.lock`, a named capped scope (16 GiB, 20 GiB where stated) and `tools/memwatch.py`; load below 2 at each start, AC, PL1 35 W (rows in `docs/roadmap/epic-evidence/E5/7/round-1/sweep/*.cond`); two repetitions of each cell, three for governor 16 (the first was disturbed: 6.3 s first prompt, 11.6 tok/s, load 10 during the run). The model file is in the page cache as the earlier runs left it (the page cache is not dropped without root), so "first prompt after launch" means: launched, 12 s of typing time (growth and preload done), file cached; the "prompt at once" rows send it at the ready line (the preload still running). The load column is the load average at the start and its maximum during the run (the run itself raises it).

| Mode | Scope | Ready s | Turn 1 (first prompt) prompt tok/s | Turn 2 (warm, 1.3K) prompt tok/s | Turn 3 (8K) prompt tok/s | Gen turn 1 / 2 tok/s | Gen at 8K tok/s | Gen turns 4-8 tok/s | Peak RSS MiB | Peak VmLck MiB | MemAvailable min MiB | Load start / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed 4096 (fixed4096-a) | 16G | 0.85 | 431 | 565 | 596 | 13.2 / 14.0 | 12.8 | 12 16 13 12 11 | 7970 | 7687 | 14548 | 1.8 / 9.3 |
| fixed 4096 (fixed4096-b) | 16G | 0.87 | 430 | 565 | 649 | 13.3 / 11.7 | 12.9 | 12 15 13 11 11 | 7969 | 7687 | 14898 | 1.6 / 9.7 |
| fixed 8192 (fixed8192-a) | 16G | 0.81 | 621 | 873 | 727 | 20.4 / 21.5 | 19.6 | 16 19 19 19 16 | 11753 | 11470 | 10368 | 1.8 / 7.7 |
| fixed 8192 (fixed8192-b) | 16G | 0.82 | 634 | 868 | 724 | 20.2 / 21.6 | 19.7 | 16 14 19 19 16 | 11751 | 11470 | 11083 | 1.7 / 2.9 |
| fixed 12288 (fixed12288-a) | 16G | 0.82 | 676 | 884 | 746 | 26.2 / 26.8 | 25.2 | 23 23 24 24 24 | 15726 | 15445 | 7103 | 1.6 / 4.6 |
| fixed 12288 (fixed12288-b) | 16G | 0.84 | 937 | 890 | 746 | 26.3 / 26.6 | 25.1 | 23 23 24 24 24 | 15727 | 15445 | 7104 | 2.0 / 5.5 |
| governor default (gov-a) | 16G | 1.01 | 594 | 868 | 728 | 20.2 / 21.5 | 19.9 | 17 20 20 19 17 | 12509 | 12227 | 10254 | 1.8 / 6.6 |
| governor default (gov-b) | 16G | 1.20 | 616 | 686 | 726 | 20.4 / 21.7 | 20.8 | 17 20 20 19 17 | 12510 | 12227 | 7643 | 1.8 / 9.9 |
| governor default (gov20-a) | 20G | 0.58 | 626 | 823 | 589 | 20.7 / 21.8 | 21.8 | 20 21 23 23 24 | 15540 | 15257 | 7387 | 1.8 / 5.1 |
| governor default (gov20-b) | 20G | 0.59 | 623 | 819 | 700 | 20.4 / 18.8 | 21.8 | 19 22 23 23 24 | 15540 | 15257 | 7406 | 1.7 / 5.7 |
| governor 16 (gov16-a) | 20G | 0.58 | 244 | 567 | 531 | 11.6 / 14.4 | 13.9 | 13 17 16 17 15 | 16545 | 16267 | 6504 | 1.9 / 10.2 |
| governor 16 (gov16-b) | 20G | 1.26 | 937 | 895 | 749 | 26.7 / 27.1 | 25.6 | 24 24 24 24 25 | 16549 | 16267 | 6432 | 1.7 / 2.3 |
| governor 16 (gov16-c) | 20G | 0.60 | 926 | 895 | 751 | 26.7 / 27.0 | 25.6 | 24 24 24 24 26 | 16549 | 16267 | 6356 | 1.9 / 4.9 |
| governor default, prompt at once (gov-d0) | 16G | 0.57 | 354 | 873 | 655 | 19.6 / 21.6 | 20.6 | 18 20 20 19 17 | 12446 | 12164 | 10425 | 1.7 / 8.7 |
| fixed 8192, prompt at once (fixed8192-d0) | 16G | 0.81 | 358 | 873 | 645 | 19.8 / 21.6 | 19.6 | 16 19 19 19 16 | 11751 | 11470 | 10720 | 1.9 / 9.1 |
| `--cpu` (cpu-a) | 16G | 1.85 | 49 | 48 | 38 | 13.6 / 13.9 | 10.4 | 10 10 10 10 10 | 11742 | 10809 | 11273 | 1.8 / 10.2 |

Greedy answers: the sha256 of the context ids is the same in all 15 GPU runs (`5b389355...`); `--cpu` differs (CPU and GPU float paths), as before. Two cells differ between repeats: fixed12288 turn 1 prompt 676 (a) against 937 (b) tok/s, and governor (16G) turn 2 686 (b) against 868 (a); both were repeated in round 2 (`round-2/sweep/fixed12288-c`: 848 and 884 tok/s; `gov-c`: 636 and 863), so the outliers are single disturbed readings (load 9.9 and the first prompt's cold start; the cause of the 676 is not established, the run started at load 1.6) and the text quotes the stable cells. The repeats ran on the edited runbook text (the sweep's messages are cut from it), so their ids sha256 is `670da8fc...` in both.

What the table says:

- Ready 0.6 to 1.3 s in every mode (start small): the cache size does not change the time to the prompt.
- The fixed cache sets the speed: generation 13 tok/s at 4 GiB, 20 at 8 GiB, 26 at 12 GiB (peak VmLck 7.7 / 11.5 / 15.4 GiB, MemAvailable minimum 14.5 / 10.4 / 7.1 GiB); warm prefill 565 / 870 / 885 tok/s on the 1.3K prompt, 600-650 / 725 / 746 on the 9.5K one.
- The governor default inside a 16 GiB cgroup has a target of 75% of the cgroup's limit (12 GiB; 15 GiB in the 20 GiB scope): it starts at 8192 MiB, grows to the target's room (VmLck 12.2 GiB) and matches the fixed 8192 row (20 tok/s) with a slightly lower first prompt rate (594-616 against 621-634 tok/s: the cache is still growing). In a 20 GiB scope the same default grows through the session, 20.5 tok/s at turn 1 to 24 tok/s at turn 8 (peak VmLck 15.3 GiB, MemAvailable minimum 7.4 GiB); it grows by one slow step per 30 s without pressure.
- Governor 16 starts at the full 13.2 GiB at once: 26.7 tok/s from turn 1, peak VmLck 16.3 GiB, MemAvailable minimum 6.4 GiB. In a 16 GiB scope it was killed by the kernel's OOM killer 7 s after the start; fixed in round 2 (below).
- The first prompt sent at the ready line takes 4.3 s (354 tok/s) against 2.5 s (595) after 12 s of typing time, in both the governor and the fixed 8192 rows: the preload (about 4.7 s after launch) is the difference (E5.6: 4.3 s without it).
- `--cpu`, its default (fixed 8192 MiB): 1.85 s to ready, 48 tok/s prefill, 13.6 tok/s generation at 1.3K and 10.4 at 9.5K, peak RSS 11.7 GiB.

Defaults, from the table: **no default changes**.

- Governor target (24 GiB or 75% of RAM, capped by the cgroup): confirmed. Inside a 20 GiB cgroup it grew to 15.3 GiB of locked memory with at least 7.4 GiB available throughout; an explicit 16 GiB target costs 6.4 GiB of headroom for 27 against 20 to 24 tok/s, which is a choice for a machine that is not shared, so it stays a flag.
- Start size (8192 MiB): confirmed. It gives the 8 GiB row's speed from the first prompt with the governor's slow growth after it; starting at 13 GiB (governor 16) buys 6 tok/s but takes 4 GiB more at once, before the governor has seen the system under load.
- Preload on: confirmed (4.3 s to 2.5 s on the first prompt once it is done; with a prompt at once it does not slow the turn, see E5.6).
- Idle release 300 s: unchanged; its cost was measured in E5.2 and E5.4 (7.1 GiB returned, regrow 1.2-1.3 s), the sweep sessions never idle that long.
- One-shot cache (8192 MiB, the profile's `cache_mib`): confirmed as the default for a shared desktop: 12288 gives +30% generation (26 against 20 tok/s) for 4 GiB more (peak RSS 15.7 GiB, MemAvailable minimum 7.1 GiB), which the runbook names as the choice for an idle machine (`--cache-mib 12288`).

Test helper (same step): the pty tests read a value after a change through one `wait_stable` (tests/pty_drive.py; `settle`, `wait_vmlck`, `stable_vmlck` use it; selftest `pty_helper`); the `tui_never` fault (the token count taken before the sleep, which does not read the pty) and a `tui_scroll` fault (one fixed 2 s wait on a streaming screen, which failed under load 7 to 10) are fixed; `tui` passed 5 of 5 and `idle_pty` 5 of 5 at the load the machine had (4 to 10). Two earlier 5-run series (`first/`, `second/`) failed in `tui_scroll` and are kept.

### E5.7 round 2: an explicit target near the cgroup limit

`--mem-target-gib 16` in a 16 GiB scope was OOM-killed 7 s after the start (log kept: `docs/roadmap/epic-evidence/E5/7/round-2/failfirst/cgroup_target.err`, the round-1 binary, `SLUICE_GOV_LOG`): the cgroup's room only fed the pressure test (shrink below 1.5 GiB available), the explicit target was not capped by the cgroup (the default is: 75% of the limit), and the background growth reads the governor once at its start, before any tick. Why the process also passed its own target (16549 MiB against 16384 in the 20 GiB sweep, 12.5 against 12.0 GiB in the fixed run below): the target counts the process's RSS plus the cache, read when the governor ticks, and the KV cache and the activations are not yet touched at the growth's one reading; the cgroup counts more (the same run: memory.peak 14.5 GiB against 12.5 GiB of process memory logged: the GPU runtime's and kernel memory, about 2 GiB). So the cap leaves a quarter of the limit, as the default does. Fix: (a) an explicit target above 75% of the smaller of memory.max and memory.high (all ancestors) is lowered to it with one warning line naming both numbers (`gov_cgroup_target_cap`); (b) `gov_update` caps the budget by the cache now plus the cgroup's room less 1.5 GiB (the desktop's share), so the single reading at the start of the growth already stops short of the limit and a shared cgroup is covered at every tick. Not re-checked per piece: a growth in flight (about 2 s) keeps the size it was given, and the preload (E5.6) only fills slots of pieces that exist, so it allocates nothing. Test: `governor_cgroup` now runs `cgroup_target` too (16 GiB scope, `--mem-target-gib 16`, 12 s of typing time then five turns): with the fix exit 0, the warning, target 12288 MiB, 5 turns, memory.peak 14529 MiB of 16384 (the round-1 binary fails it: OOM kill, `failfirst/`; the fixed run's log is `round-2/fixed/cgroup_target.err`); the unit test in `governor_script` covers the cap with fake cgroup files and the budget cap.

