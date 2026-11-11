# Results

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
