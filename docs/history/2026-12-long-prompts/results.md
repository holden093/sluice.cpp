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
