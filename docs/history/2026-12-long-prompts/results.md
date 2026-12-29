> Archived measurements of Qwen4's long prompts on the GPU, December 2026. For the current numbers, see [Results](../../results.md#qwen4-35b-a3b-long-prompts-on-the-gpu).

# Qwen4 long prompts, December 2026

## 23 December 2026: with the n-gram read-ahead, before the faster block scores

Measured with `--cache-mib 12288`, default batch size 2,048, BF16 n-gram table, depth-1 drafting, and a warm cache.

| Model file and prompt length | Prefill median (range) | Prompt time | Gain from n-gram read-ahead |
|---|---|---|---|
| Unsloth UD-IQ4_XS, 8,192 tokens | 423 tok/s (416 to 423) | 19.4 s | +13% |
| DASLab IQ3_S, 8,192 tokens | 425 tok/s (424 to 425) | 19.3 s | +9% |
| antirez Q4_K, 8,192 tokens | 436 tok/s (425 to 441) | 18.8 s | +13% |
| antirez Q4_K, 20,000 tokens | 400 tok/s (393 to 408) | 50.0 s | +15% |

## 28 December 2026: the block scores on the matrix engine, every run

One program, two arms: before is `SLUICE_LP_SCORE_MX=0` (the plain kernel), after is the default. Three interleaved pairs (before and after, after and before, before and after), warm pass first in every run, greedy sampling, drafting on (the default), AC power, 1-minute load 2.39 to 2.49 at each start, memory cap 20 GiB. 128 tokens were generated after the long prompt and 64 after the short one.

| Model file and prompt | `-c`, `--cache-mib` | Arm | Prefill tok/s, pairs 1, 2, 3 | Generation tok/s, pairs 1, 2, 3 |
|---|---|---|---|---|
| DASLab IQ3_S, 128,559 tokens | 131072, 10240 | before | 300.33, 256.80\*, 260.35\* | 22.81, 22.24\*, 21.73\* |
| | | after | 358.83\*, 361.27\*, 361.09\* | 23.33\*, 23.61\*, 23.44\* |
| antirez Q4_K, 128,559 tokens | 131072, 8192 | before | 281.43, 301.44, 300.54 | 14.82, 15.21, 14.90 |
| | | after | 389.27, 393.34, 394.40 | 15.13, 15.18, 15.67 |
| DASLab IQ3_S, 8,192 tokens | 8400, 12288 | before | 419.52\*, 453.41, 449.95 | 26.50\*, 28.28, 28.29 |
| | | after | 438.41\*, 457.79, 456.74 | 27.21\*, 27.21, 27.37 |
| antirez Q4_K, 8,192 tokens | 8400, 12288 | before | 374.80, 461.21, 459.71 | 18.10, 18.15, 18.19 |
| | | after | 474.47, 473.37, 471.93 | 18.33, 18.34, 18.35 |

\* The desktop was in use: a chat program and the desktop's own display process used most of 261 to 341 s of CPU time in each long run, against 13 to 20 s in the quiet ones, and 12 to 16 s in each of the two short runs, against 1 s or less. These runs are slower than the quiet ones of the same kind. The desktop is the likely cause, not a proven one, so no gain is computed from the three long pairs of IQ3_S. They were measured again in the series at the end of this page.

One more pair of runs on IQ3_S at each length, with the same program and conditions, on a quiet desktop (1-minute load 2.35 to 2.44 at each start):

| Prompt | Arm | Prefill tok/s | Generation tok/s |
|---|---|---|---|
| 128,559 tokens | before | 294.31 | 23.17 |
| | after | 382.06 | 23.99 |
| 8,192 tokens | before | 449.39 | 27.69 |
| | after | 458.54 | 26.22 |

One more run, antirez before in pair 1 (290.20 tok/s), was disturbed by another program that started during it. It was repeated, and the table has the repeat.

## 28 December 2026: 20,000 tokens with the faster block scores, every run

The default only, no "before" arm. `-c 20200 --cache-mib 12288`, 64 generated tokens, the other conditions as above; 1-minute load 2.44 to 2.48 at each start. The desktop was quiet in all counted runs.

| Model file | Prefill tok/s, runs 1, 2, 3 | Prompt time, s | Generation tok/s |
|---|---|---|---|
| DASLab IQ3_S | 430.76, 424.24, 444.90 | 46.43, 47.14, 44.95 | 23.84, 23.62, 23.94 |
| antirez Q4_K | 412.93, 432.66, 436.65 | 48.43, 46.23, 45.80 | 16.65, 16.72, 16.70 |

Run 2 of IQ3_S is a repeat: another program started during the first try (426.70 tok/s, 46.87 s).

## 28 and 29 December 2026: the short draft pass, every run

One program, three arms: before both changes (`SLUICE_LP_SCORE_MX=0 SLUICE_Q4_MTP_FULL_CATCHUP=1`), with the new scoring (`SLUICE_Q4_MTP_FULL_CATCHUP=1`), and with both (nothing set, the default). The draft head's part of the prompt is in its own column. Warm pass first in every run, greedy sampling, drafting on (the default), AC power, 1-minute load 2.38 to 2.49 at each start, memory cap 20 GiB, a discarded warm-up run before the first run of each file. `-c 131072` with `--cache-mib 10240` (IQ3_S) or `8192` (antirez) and 128 generated tokens for the long prompt; `-c 8400 --cache-mib 12288` and 64 generated tokens for the short one. The rows are in the order of the runs.

The desktop column gives the CPU seconds a minute of all other programs during the run, without the kernel's own threads: below 5 is "quiet", above it "app drawing". The largest of the other programs was a chat program that redraws its window, or, in the first four runs, a web browser. The limit is a line drawn by hand: the first two default runs of IQ3_S have different labels at 4.8 and 5.0. No run was repeated and none failed.

| Model file, prompt tokens | Round | Arm | Desktop | Prefill tok/s | Draft head in the prompt, s | Generation tok/s |
|---|---|---|---|---|---|---|
| DASLab IQ3_S, 128,559 | 1 | before both | app drawing, 16.2 | 283.66 | 33.45 | 21.43 |
| DASLab IQ3_S, 128,559 | 1 | new scoring | app drawing, 7.6 | 386.15 | 22.86 | 24.85 |
| DASLab IQ3_S, 128,559 | 1 | both (default) | quiet, 4.8 | 400.36 | 4.05 | 25.05 |
| DASLab IQ3_S, 128,559 | 2 | both (default) | app drawing, 5.0 | 394.16 | 4.06 | 24.15 |
| DASLab IQ3_S, 128,559 | 2 | new scoring | app drawing, 10.0 | 367.10 | 22.87 | 23.13 |
| DASLab IQ3_S, 128,559 | 2 | before both | app drawing, 21.4 | 272.35 | 32.39 | 21.49 |
| DASLab IQ3_S, 128,559 | 3 | new scoring | app drawing, 21.9 | 359.97 | 22.72 | 23.13 |
| DASLab IQ3_S, 128,559 | 3 | before both | app drawing, 21.1 | 276.12 | 32.35 | 21.45 |
| DASLab IQ3_S, 128,559 | 3 | both (default) | app drawing, 22.3 | 378.37 | 3.98 | 23.91 |
| DASLab IQ3_S, 8,192 | 1 | new scoring | app drawing, 20.6 | 433.98 | 1.09 | 25.69 |
| DASLab IQ3_S, 8,192 | 1 | both (default) | app drawing, 20.4 | 453.27 | 0.23 | 25.97 |
| DASLab IQ3_S, 8,192 | 2 | both (default) | app drawing, 20.0 | 449.90 | 0.24 | 26.03 |
| DASLab IQ3_S, 8,192 | 2 | new scoring | app drawing, 20.1 | 431.72 | 1.11 | 25.67 |
| DASLab IQ3_S, 8,192 | 3 | new scoring | app drawing, 20.4 | 430.50 | 1.11 | 26.01 |
| DASLab IQ3_S, 8,192 | 3 | both (default) | app drawing, 20.8 | 452.20 | 0.24 | 26.27 |
| antirez Q4_K, 128,559 | 1 | new scoring | app drawing, 24.1 | 352.11 | 23.87 | 14.86 |
| antirez Q4_K, 128,559 | 1 | both (default) | app drawing, 24.4 | 374.70 | 4.91 | 15.01 |
| antirez Q4_K, 128,559 | 2 | both (default) | app drawing, 24.4 | 376.62 | 4.86 | 14.90 |
| antirez Q4_K, 128,559 | 2 | new scoring | app drawing, 24.0 | 350.97 | 23.57 | 14.84 |
| antirez Q4_K, 128,559 | 3 | new scoring | app drawing, 24.2 | 356.99 | 23.82 | 14.76 |
| antirez Q4_K, 128,559 | 3 | both (default) | app drawing, 24.5 | 373.92 | 4.96 | 15.01 |
| antirez Q4_K, 8,192 | 1 | new scoring | app drawing, 25.8 | 421.94 | 1.16 | 17.23 |
| antirez Q4_K, 8,192 | 1 | both (default) | app drawing, 22.8 | 461.26 | 0.30 | 17.43 |
| antirez Q4_K, 8,192 | 2 | both (default) | app drawing, 22.7 | 457.56 | 0.30 | 17.48 |
| antirez Q4_K, 8,192 | 2 | new scoring | app drawing, 22.9 | 412.37 | 1.16 | 17.13 |
| antirez Q4_K, 8,192 | 3 | new scoring | app drawing, 22.9 | 438.20 | 1.16 | 17.17 |
| antirez Q4_K, 8,192 | 3 | both (default) | app drawing, 22.7 | 460.75 | 0.29 | 13.19 |

All runs of one file and prompt gave the same text and the same drafts. The generation speed of the last run (13.19 tok/s) is far below its two neighbours; the cause was not looked for.

In IQ3_S's long runs the load of the desktop was not the same in every arm: 16 to 21 seconds a minute before both changes, 8 to 22 with the new scoring, and 5 to 22 with both. In the one round with the same load in all three arms (round 3, 21 to 22), the speeds were 276, 360 and 378 tok/s.

### The table that Results had for these runs

This table stood in [Results](../../results.md#qwen4-35b-a3b-long-prompts-on-the-gpu) until 29 December 2026: medians and ranges of 3 runs unless it says otherwise. The quiet runs of antirez's file are from the series of 28 December above.

| Prompt, model file, desktop | Before both changes | With the new scoring | With both | Prompt time with both | Generation with both |
|---|---|---|---|---|---|
| 128,559 tokens, DASLab IQ3_S, desktop app drawing | 276 tok/s (272 to 284) | 367 tok/s (360 to 386) | 386 tok/s (378 and 394, 2 runs) | 333 s | 24.0 tok/s (23.9 and 24.2) |
| 128,559 tokens, DASLab IQ3_S, quiet | not measured | not measured | 400 tok/s (1 run) | 321 s | 25.1 tok/s |
| 128,559 tokens, antirez Q4_K, desktop app drawing | not measured | 352 tok/s (351 to 357) | 375 tok/s (374 to 377) | 343 s | 15.0 tok/s (14.9 to 15.0) |
| 128,559 tokens, antirez Q4_K, quiet | 301 tok/s (281 to 301) | 393 tok/s (389 to 394) | not measured | not measured | not measured |
| 8,192 tokens, DASLab IQ3_S, desktop app drawing | not measured | 432 tok/s (431 to 434) | 452 tok/s (450 to 453) | 18.1 s | 26.0 tok/s (26.0 to 26.3) |
| 8,192 tokens, antirez Q4_K, desktop app drawing | not measured | 422 tok/s (412 to 438) | 461 tok/s (458 to 461) | 17.8 s | 17.4 tok/s (13.2 to 17.5) |

What it showed, with a desktop app drawing and ranges that do not overlap: both changes together read IQ3_S's 128,559-token prompt 40% faster, and the new scoring alone 33%. The short draft pass alone read the prompt 6% faster on antirez's file at 128,559 tokens, and 5% (IQ3_S) and 9% (antirez) at 8,192 tokens, all below the 15% noise rule; for IQ3_S at 128,559 tokens its ranges overlap, so no gain was claimed.

**Correction.** Results also gave 12% more generation speed for both changes together on IQ3_S (21.5 to 24.0 tok/s). That is not shown: at equal desktop load the difference was 5.0%, below the 6% noise rule.

## 29 December 2026: the attention without the copy, every run

One program, two arms: before is `SLUICE_LP_FLASH_GATHER=1` (the attention copies the keys of most picked blocks first), after is the default. Both have the faster scoring and the short draft pass. Three interleaved pairs (before and after, after and before, before and after) at 128,559 and 8,192 tokens, and three runs of the default at 20,000. Warm pass first in every run, greedy sampling, drafting on (the default), AC power, 1-minute load 2.31 to 2.49 at each start, memory cap 20 GiB, a discarded warm-up run before the first run of each file (and again when the file changed back). `-c 131072` with `--cache-mib 10240` (IQ3_S) or `8192` (antirez) and 128 generated tokens for the longest prompt; `-c 20200` and `-c 8400` with `--cache-mib 12288` and 64 generated tokens for the others. The rows are in the order of the runs.

The desktop column is as in the section above. Every run had the label "app drawing". No run was repeated and none failed. All runs of one file and prompt gave the same text and the same drafts.

| Model file, prompt tokens | Round | Arm | Desktop | Prefill tok/s | Generation tok/s |
|---|---|---|---|---|---|
| DASLab IQ3_S, 128,559 | 1 | before | app drawing, 22.4 | 373.33 | 24.05 |
| DASLab IQ3_S, 128,559 | 1 | after (default) | app drawing, 23.3 | 422.74 | 23.88 |
| DASLab IQ3_S, 128,559 | 2 | after (default) | app drawing, 23.7 | 423.87 | 22.60 |
| DASLab IQ3_S, 128,559 | 2 | before | app drawing, 22.2 | 370.66 | 23.84 |
| DASLab IQ3_S, 128,559 | 3 | before | app drawing, 26.9 | 369.66 | 23.74 |
| DASLab IQ3_S, 128,559 | 3 | after (default) | app drawing, 23.2 | 434.52 | 23.01 |
| DASLab IQ3_S, 8,192 | 1 | before | app drawing, 21.0 | 439.52 | 25.97 |
| DASLab IQ3_S, 8,192 | 1 | after (default) | app drawing, 20.9 | 523.82 | 26.57 |
| DASLab IQ3_S, 8,192 | 2 | after (default) | app drawing, 20.8 | 524.89 | 26.82 |
| DASLab IQ3_S, 8,192 | 2 | before | app drawing, 20.7 | 455.36 | 26.21 |
| DASLab IQ3_S, 8,192 | 3 | before | app drawing, 20.7 | 453.64 | 26.07 |
| DASLab IQ3_S, 8,192 | 3 | after (default) | app drawing, 20.7 | 525.18 | 26.63 |
| antirez Q4_K, 128,559 | 1 | before | app drawing, 24.2 | 374.83 | 15.18 |
| antirez Q4_K, 128,559 | 1 | after (default) | app drawing, 25.9 | 433.84 | 14.55 |
| antirez Q4_K, 128,559 | 2 | after (default) | app drawing, 25.7 | 432.57 | 14.79 |
| antirez Q4_K, 128,559 | 2 | before | app drawing, 24.2 | 377.44 | 15.02 |
| antirez Q4_K, 128,559 | 3 | before | app drawing, 24.1 | 380.05 | 14.53 |
| antirez Q4_K, 128,559 | 3 | after (default) | app drawing, 26.8 | 432.81 | 14.19 |
| antirez Q4_K, 8,192 | 1 | before | app drawing, 22.4 | 440.13 | 17.58 |
| antirez Q4_K, 8,192 | 1 | after (default) | app drawing, 22.6 | 509.41 | 17.70 |
| antirez Q4_K, 8,192 | 2 | after (default) | app drawing, 22.9 | 501.27 | 17.67 |
| antirez Q4_K, 8,192 | 2 | before | app drawing, 22.4 | 446.72 | 17.66 |
| antirez Q4_K, 8,192 | 3 | before | app drawing, 22.3 | 447.68 | 17.56 |
| antirez Q4_K, 8,192 | 3 | after (default) | app drawing, 23.1 | 515.51 | 17.68 |
| antirez Q4_K, 20,000 | 1 | after (default) | app drawing, 25.0 | 461.79 | 16.07 |
| antirez Q4_K, 20,000 | 2 | after (default) | app drawing, 23.8 | 529.34 | 15.63 |
| antirez Q4_K, 20,000 | 3 | after (default) | app drawing, 24.0 | 537.62 | 15.96 |
| DASLab IQ3_S, 20,000 | 1 | after (default) | app drawing, 20.5 | 518.10 | 22.99 |
| DASLab IQ3_S, 20,000 | 2 | after (default) | app drawing, 20.3 | 520.02 | 23.35 |
| DASLab IQ3_S, 20,000 | 3 | after (default) | app drawing, 20.4 | 518.19 | 23.34 |

The first 20,000-token run of antirez's file (461.79 tok/s) is far below the other two; the cause was not looked for.

**One run with a quiet desktop during the timed pass.** Made once, during the final check of the branch, with the default program of that day: DASLab IQ3_S, 128,559 tokens, a warm pass first, default drafting, `-c 131072 --cache-mib 10240`, memory cap 20 GiB, 128 generated tokens, 1-minute load 2.47 at the start. It read the prompt at **480.60 tok/s** (267.50 s) and generated at 24.24 tok/s. The CPU seconds of all other programs, minute by minute, were 23.1, 23.4, 22.3, 15.1, 2.4, 1.7, 1.7, 1.6 and 1.9 (9.99 a minute over the whole run): the desktop app drew during the load and the warm pass, and the timed pass was the last five (2.4, 1.7, 1.7, 1.6, 1.9). It is one run with no "before" arm, so it is not in the table above and no gain is computed from it.

**Where the time goes now.** One run of IQ3_S's 128,559-token prompt with the default, without drafting (`--draft-max 0`) and with `SLUICE_GPU_PROFILE=1`, the other conditions as above (desktop app drawing, 23.4): 442.88 tok/s, 289.9 s in the profiled batches. The profile runs the steps one at a time. Stages of 1.5 s or more:

| Stage | Seconds | Share |
|---|---|---|
| `moe_experts` | 66.9 | 23.1% |
| `deltanet` | 61.9 | 21.3% |
| `lp_attn_tokens` | 57.6 | 19.9% |
| `hc_mix` | 44.9 | 15.5% |
| `lp_idx_topk` | 12.6 | 4.3% |
| `moe_shared` | 8.8 | 3.0% |
| `attn_qkv_idxq` | 8.2 | 2.8% |
| `moe_route` | 6.0 | 2.1% |
| `idx_keys` | 5.2 | 1.8% |
| `lp_idx_score` | 5.0 | 1.7% |
| `attn_out` | 4.2 | 1.4% |
| `lp_attn_reduce` | 2.3 | 0.8% |
| `layer_end` | 1.9 | 0.6% |
| `ple` | 1.8 | 0.6% |
| `batch_setup` | 1.7 | 0.6% |

`lp_attn_tokens`, the attention over the picked blocks, took 105 to 107 s in the profiles of 27 December, before the three changes.
