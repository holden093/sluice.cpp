# Results

This page summarizes the speeds, memory use, and quality numbers that hold today on the test laptop. Detailed phase logs, tuning series, and older measurements live in [the December 2026 archive](history/2026-12-results/results.md) and [the November 2026 archive](history/2026-11-epic/results.md).

## Test machine and conditions

All measurements come from one laptop unless noted otherwise.

- CPU and RAM: Intel Core Ultra 7 258V (4 performance cores and 4 efficiency cores, no SMT), 32 GiB LPDDR5X (~100 GB/s bus).
- GPU: integrated Intel Arc 140V (Xe2, Lunar Lake), running through SYCL and Level Zero.
- Storage: Crucial P3 Plus PCIe 4 NVMe SSD, btrfs with `compress=zstd:1`.
- Power: AC power, package limit PL1 35 W and PL2 37 W (`thermald` lowers effective PL1 to 20 to 30 W during sustained runs).
- Quiet load rule: 1-minute load average below 2.5 at run start.
- Noise rule: differences below about 15% in prefill and 6% in generation are noise on this laptop.

## Qwen4-35B-A3B: GPU speeds

Measured on 23 December 2026 on AC power with `--cache-mib 12288`, depth-1 drafting on (the default), BF16 n-gram table, greedy sampling, and a warm expert cache. Two sessions of 10 runs and 3 runs per file ran on a 1,314-token prompt with 64 generated tokens.

| Model file | Prefill (1,314 tokens) | Generation (64 tokens) | Slow runs |
|---|---|---|---|
| Unsloth UD-IQ4_XS (BF16 table) | 555 to 577 tok/s (median 573, 2.29 s) | 22.0 to 23.1 tok/s (median 22.8) | 0 of 13 |
| DASLab IQ3_S (BF16 table) | 585 to 606 tok/s (median 604, 2.17 s) | 21.5 to 22.3 tok/s (median 22.2) | 0 of 13 |
| antirez Q4_K-Routed-BF16 | 551 to 601 tok/s (median 592, 2.21 s) | 15.2 to 17.0 tok/s (median 16.9) | 0 of 13 |

A cold first prompt in a fresh process is slower because sluice reads experts and n-gram rows from SSD. On antirez's file (1,314 tokens, 2 runs), a cold prompt took 5.20 to 5.25 s (250 to 253 tok/s). Occasional long prompts still hit a slow mode; see [The program is slow](runbook/troubleshooting.md#the-program-is-slow).

## Qwen4-35B-A3B: long prompts on the GPU

Past 2,051 tokens, Qwen4 switches to GPU sparse attention: for each token, an indexer scores the blocks of the context and the attention reads only the best ones. Two changes of 28 December 2026 make very long prompts faster, and both are on by default:

- **The new scoring:** the scores of the blocks run on the GPU's matrix engine.
- **The short draft pass:** while the prompt is read, the draft head computes only what later drafts need and skips the rest.

Measured on 28 and 29 December 2026 with the default GPU build: batch size 2,048, BF16 n-gram table, depth-1 drafting (the default), greedy sampling, AC power, a warm cache, and a memory cap of 20 GiB for the program. The context was `-c 131072` for the long prompt and `-c 8400` for the short one; `--cache-mib` was 10240 (IQ3_S) and 8192 (antirez) for the long prompt and 12288 for the short one. The changes were switched off one after the other in the same program, and the runs were interleaved.

The desktop shares the processor and the GPU with sluice, so the table names its state. **Desktop app drawing** is how the laptop is used daily: other programs (mostly a chat program that redraws its window, in some runs a web browser, and the desktop's own display process) used 5 to 26 seconds of CPU time a minute. **Quiet** means below 5 seconds a minute. Compare only numbers with the same state.

| Prompt, model file, desktop | Before both changes | With the new scoring | With both (today) | Prompt time today | Generation today |
|---|---|---|---|---|---|
| 128,559 tokens, DASLab IQ3_S, desktop app drawing | 276 tok/s (272 to 284) | 367 tok/s (360 to 386) | **386 tok/s** (378 and 394, 2 runs) | 333 s | 24.0 tok/s (23.9 and 24.2) |
| 128,559 tokens, DASLab IQ3_S, quiet | not measured | not measured | 400 tok/s (1 run) | 321 s | 25.1 tok/s |
| 128,559 tokens, antirez Q4_K, desktop app drawing | not measured | 352 tok/s (351 to 357) | **375 tok/s** (374 to 377) | 343 s | 15.0 tok/s (14.9 to 15.0) |
| 128,559 tokens, antirez Q4_K, quiet | 301 tok/s (281 to 301) | 393 tok/s (389 to 394) | not measured | not measured | not measured |
| 8,192 tokens, DASLab IQ3_S, desktop app drawing | not measured | 432 tok/s (431 to 434) | **452 tok/s** (450 to 453) | 18.1 s | 26.0 tok/s (26.0 to 26.3) |
| 8,192 tokens, antirez Q4_K, desktop app drawing | not measured | 422 tok/s (412 to 438) | **461 tok/s** (458 to 461) | 17.8 s | 17.4 tok/s (13.2 to 17.5) |

Each cell is the median and the range of 3 runs unless it says otherwise. The quiet runs of antirez's file are from an earlier series of 28 December.

- **Both changes together** read the 128,559-token prompt of IQ3_S 40% faster than before (276 to 386 tok/s, desktop app drawing), and the ranges do not overlap. That is about 5.6 minutes instead of 7.8. Generation after it went from 21.5 to 24.0 tok/s (12%).
- **The new scoring alone** gives 33% there, and 31% on antirez's file on a quiet desktop. At 8,192 tokens it made no measurable difference ([every run](history/2026-12-long-prompts/results.md)).
- **The short draft pass alone:** the time of the draft head during the prompt fell from 23 to 4 s (IQ3_S) and from 24 to 5 s (antirez) at 128,559 tokens, and from 1.1 to 0.2 s and from 1.2 to 0.3 s at 8,192. The whole prompt was read 6% faster on antirez's file at 128,559 tokens, and 5% (IQ3_S) and 9% (antirez) faster at 8,192 tokens. The ranges of these interleaved runs do not overlap, but the differences are below the noise rule at the top of this page. For IQ3_S at 128,559 tokens the ranges overlap (360 to 386 and 378 to 394 tok/s), so no gain is claimed there. No gain in generation is claimed for this change.
- The long prompt is a list of names and numbers that is easy to draft (every draft was accepted), so other text generates more slowly.
- The goal for long prompts is 700 to 1,000 tok/s. It is **not reached**: at 128,559 tokens sluice is at a little over half of the lower end.

Prompts of 20,000 tokens were measured on 28 December 2026 on a quiet desktop with the new scoring, before the short draft pass (3 runs per file, `-c 20200`, `--cache-mib 12288`, 64 generated tokens, the other conditions as above):

| Model file and prompt length | Prefill median (range) | Prompt time | Generation |
|---|---|---|---|
| DASLab IQ3_S, 20,000 tokens | 431 tok/s (424 to 445) | 46.4 s | 23.8 tok/s (23.6 to 23.9) |
| antirez Q4_K, 20,000 tokens | 433 tok/s (413 to 437) | 46.2 s | 16.7 tok/s (16.7 to 16.7) |

One number is older: Unsloth UD-IQ4_XS reads 8,192 tokens at 423 tok/s (416 to 423), measured on 23 December 2026 with `--cache-mib 12288`, before both changes. The replaced numbers are in [the long-prompt archive](history/2026-12-long-prompts/results.md).

## Qwen4-35B-A3B: drafting, quality, and CPU speed

- Depth-1 drafting (`--draft-max 1`, on by default) runs the MTP head on the GPU and adds about 0.7 to 0.9 GiB of peak RSS (63 MiB rollback snapshots plus activations). In a single-run snapshot at `--cache-mib 8192` (256 tokens, 15 December 2026), it raised generation from 18.4 to 20.3 tok/s on Unsloth UD-IQ4_XS (73% accepted), 19.3 to 23.9 tok/s on DASLab IQ3_S (87% accepted), and 12.4 to 15.0 tok/s on antirez Q4_K (79% accepted).
- On the CPU (`--cpu`), Unsloth UD-IQ4_XS runs at 33 to 36 tok/s prefill and 9 to 12 tok/s generation across 1.3K to 20K context. The CPU-only Q8_0 and UD-Q8_K_XL files generate at about 6 tok/s.

Quantization quality measured with llama.cpp against ggml-org Q8_0 (lower KL is closer to Q8_0; PPL ratio 1.000 means equal perplexity):

| Model file and table | Prose (PPL ratio / mean KL / same top token) | Code (PPL ratio / mean KL / same top token) |
|---|---|---|
| Unsloth UD-IQ4_XS + IQ4_NL table (part 2) | 1.007 / 0.070 / 89.6% | 0.997 / 0.035 / 95.1% |
| Unsloth UD-IQ4_XS + Unsloth BF16 table | 1.007 / 0.071 / 89.6% | 0.997 / 0.038 / 94.9% |
| antirez Q4_K-Routed-BF16 | 1.016 / 0.062 / 90.4% | 1.007 / 0.029 / 95.7% |
| Unsloth UD-Q8_K_XL + Unsloth BF16 table | 1.000 / 0.028 / 93.7% | 1.000 / 0.017 / 97.1% |

## Qwen3.6-35B-A3B: speed across context lengths

Measured in December 2026 on `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` with `--cache-mib 8192`, drafting off (`--draft-max 0`), greedy sampling, and a warm expert cache. Contexts at 32K and 131K were filled with `--bench-fill-context`.

| Context length | Prefill | Generation |
|---|---|---|
| 1,314 tokens | 748 tok/s (719 to 803) | 24.4 tok/s (21.1 to 24.9) |
| 8,192 tokens | 789 tok/s (670 to 822) | 23.5 tok/s (22.9 to 23.7) |
| 32,768 tokens | not measured | 17.8 tok/s (19.8 with warmer cache) |
| 131,072 tokens | not measured | 12.9 tok/s (14.1 with warmer cache; 15.0 at 15 GiB target) |

## Qwen3.6-35B-A3B: comparison with llama.cpp

Measured on the same 32 GiB Lunar Lake laptop with the same `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` file and prompts (median of 3 runs, 23 to 24 November 2026, llama.cpp commit `669204e`). llama.cpp keeps MoE experts in host RAM on the CPU (`-ngl 99 --n-cpu-moe 99`) because the full model does not fit in GPU memory. sluice streams routed experts from SSD into an 8,192 MiB GPU-imported cache.

| Case | sluice | llama.cpp (best backend) |
|---|---|---|
| Prefill, 1,314-token prompt, warm | 718 tok/s | 189 tok/s (its graphics-API backend) |
| Generation after 1,314-token prompt, warm | 21.5 tok/s | 7.0 tok/s (its graphics-API backend) |
| Prefill, real 8K prompt, warm | 688 tok/s | 177 tok/s (SYCL with F16) |
| Prefill, 1,314-token prompt, cold file | 288 tok/s | 141 tok/s (its graphics-API backend) |
| Memory held in RAM (`MemAvailable` drop) | 12.8 GiB | 3.1 to 16.9 GiB, depends on backend |

The memory row does not compare like with like. sluice locks its memory (`mlock2`) until the governor shrinks it or idle release triggers, while llama.cpp maps the model file so the OS can evict pages under pressure.

## Memory modes and desktop behavior (Qwen3.6)

Measured across an 8-turn interactive session (1,527-token turn 1, 1,527-token turn 2, 9,532-token turn 3, then short turns, 128 generated tokens per turn):

| Mode | Warm prefill (turn 2 / 9.5K) | Generation (turns 1 to 2 / at 9.5K) | Peak locked RAM |
|---|---|---|---|
| `--cache-mib 4096` | 565 / 600 to 650 tok/s | 13.2 to 14.0 / 12.8 tok/s | 7.5 GiB |
| `--cache-mib 8192` | 870 / 725 tok/s | 20.3 to 21.5 / 19.6 tok/s | 11.2 GiB |
| `--cache-mib 12288` | 884 / 746 tok/s | 26.2 to 26.8 / 25.2 tok/s | 15.1 GiB |
| Default governor (20 GiB cgroup, 15 GiB target) | 820 / 590 to 700 tok/s | 20.6 to 21.8 / 21.8 tok/s | 14.9 GiB |
| `--cpu` (`--cache-mib 8192`) | 48 / 38 tok/s | 13.6 to 13.9 / 10.4 tok/s | 10.6 GiB |

Key startup and desktop numbers (`--cache-mib 8192`):

- Time until the chat UI is ready: 0.6 to 1.3 s (with background cache growth; 1.85 s on `--cpu`).
- Cold first prompt (1,527 tokens): 4.3 s without hot-list preload, 1.9 to 2.4 s with preload (after 12 s idle).
- Idle release (default 300 s): returns 7.1 GiB to the OS immediately; regrows in 1.2 to 1.3 s on the next keypress.
- Memory pressure (`/proc/pressure/memory` stall): 0 ms across all session phases when free RAM was plentiful (~23 GiB free at start; heavy competing desktop pressure was not tested).

## Where the time goes (one generated token)

Profiled on Qwen3.6-35B-A3B (`--cache-mib 8192`, `SLUICE_GPU_PROFILE=1`, warm cache, 65 generated tokens). GB/s is tensor bytes read divided by kernel time.

| Stage | MiB read per token | 1.3K ms (GB/s) | 8K ms (GB/s) | 32K ms (GB/s) | 131K ms (GB/s) |
|---|---|---|---|---|---|
| DeltaNet matrices | 1,035 | 10.95 (99) | 12.11 (90) | 12.06 (90) | 11.67 (93) |
| Output head | 398 | 4.80 (87) | 5.06 (82) | 4.98 (84) | 4.89 (85) |
| Routed experts (gate + up + down) | 465 | 7.41 (66) | 8.40 (58) | 8.36 (58) | 7.92 (62) |
| Attention matrices | 304 | 3.05 (105) | 3.23 (99) | 3.09 (103) | 3.12 (102) |
| Shared expert + router | 212 | 3.68 (60) | 4.34 (51) | 4.17 (53) | 4.11 (54) |
| Attention scan (KV cache) | grows with context | 1.14 | 2.72 | 7.69 | 27.64 |
| DeltaNet update + norms + routing + misc | small | 4.16 | 4.45 | 4.48 | 4.36 |
| Total wall time per token (plain run) | | 41.5 ms | 44.8 ms | 50.5 ms | 70.7 ms |
| Of which waiting on SSD (`io`) | | 4.6 ms (98.6% hit) | 6.6 ms (98.0% hit) | 6.9 ms (97.9% hit) | 7.9 ms (97.7% hit) |

Takeaways from the profile:

- Dense matrices (DeltaNet and attention) already run at 90 to 105 GB/s against a ~100 GB/s LPDDR5X bus. Only smaller weights or fewer bytes read can speed them up.
- At 131K context, the KV attention scan takes 27.6 ms (43% of GPU time) reading ~2.5 GB/token at ~90 GB/s. Quantizing the KV cache is the largest remaining lever for long-context decode.
- Four CPU threads on the P-cores (`-t 4`, default on GPU) match eight threads (`-t 8`) on GPU runs; `--cpu` stays fastest with `-t 8`.

## Detailed archive

Full per-step logs, rejected experiments (such as offline speculative expert prefetching in E5.9), BF16 kernel micro-benchmarks, and earlier phase tables are archived in:

- [December 2026 detailed results archive](history/2026-12-results/results.md): E5.8 to E5.12 profiling and tuning, Qwen4 CPU and GPU bring-up, BF16 kernel benchmarks, and LP-B3 sparse-attention optimization history.
- [December 2026 long-prompt archive](history/2026-12-long-prompts/results.md): Qwen4 prompts of 8,192 and 20,000 tokens before the faster block scores, and every run of the comparison of 28 December.
- [November 2026 epic archive](history/2026-11-epic/results.md): earlier Qwen3.6 bring-up and full llama.cpp backend matrix.
