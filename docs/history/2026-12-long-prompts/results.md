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

\* The desktop was in use: a chat program and the desktop's own display process used most of 261 to 341 s of CPU time in each long run, against 13 to 20 s in the quiet ones, and 12 to 16 s in each of the two short runs, against 1 s or less. These runs are slower than the quiet ones of the same kind. The desktop is the likely cause, not a proven one, so no gain is computed from the three long pairs of IQ3_S. They will be measured again on a quiet machine.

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
