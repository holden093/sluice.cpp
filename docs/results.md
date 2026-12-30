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

Measured on AC power with `--cache-mib 12288`, depth-1 drafting on (the default), BF16 n-gram table, greedy sampling, and a warm expert cache on a 1,314-token prompt with 64 generated tokens. The first block is 23 December 2026 (quiet desktop, 2 sessions of 10 and 3 runs). The second block is 30 December 2026 (3 alternating runs per file, desktop app drawing 54.0 to 103.8 CPU seconds per minute from other programs, cold n-gram rows during the prompt because `--warm-tokens 64` warms only the expert cache):

| Model file | 23 Dec prefill / gen tok/s (quiet) | 30 Dec prefill (desktop drawing) | 30 Dec gen / accept / peak RSS |
|---|---|---|---|
| Unsloth UD-IQ4_XS (BF16) | 573 (555–577) / 22.8 (22.0–23.1) | 387 (342–451) tok/s | 22.5 (21.1–22.6) / 77.1% / 16.34 GiB |
| DASLab IQ3_S (BF16) | 604 (585–606) / 22.2 (21.5–22.3) | 452 (386–480) tok/s | 22.1 (21.3–22.4) / 77.1% / 16.36 GiB |
| antirez Q4_K-Routed-BF16 | 592 (551–601) / 16.9 (15.2–17.0) | 347 (174–357) tok/s | 14.8 (14.1–16.0) / 93.8% / 18.66 GiB |

Without drafting (`--draft-max 0`, 30 Dec desktop drawing), generation medians were 18.8 tok/s (Unsloth), 19.7 tok/s (DASLab IQ3_S), and 12.1 tok/s (antirez). A cold first prompt in a fresh process reads experts and n-gram rows from SSD (antirez 1,314 tokens, 2 runs: 5.20 to 5.25 s, 250 to 253 tok/s). See [The program is slow](runbook/troubleshooting.md#the-program-is-slow) for slow modes.

## Qwen4-35B-A3B: long prompts on the GPU

Past 2,051 tokens, Qwen4 switches to GPU sparse attention: for each token, an indexer scores the blocks of the context and the attention reads only the best ones. Three changes of 28 and 29 December 2026 make long prompts faster, and all are on by default:

- **The new scoring:** the scores of the blocks run on the GPU's matrix engine.
- **The short draft pass:** while the prompt is read, the draft head computes only what later drafts need and skips the rest.
- **Attention without the copy:** the attention reads the keys of the picked blocks where they are; before, it copied them first. Most of the values are still copied. The results are the same, bit for bit.

Measured on 29 December 2026 with the default GPU build: batch size 2,048, BF16 n-gram table, depth-1 drafting (the default), greedy sampling, AC power, a warm cache, and a memory cap of 20 GiB for the program. The context was `-c 131072`, `-c 20200` and `-c 8400` for the three lengths. `--cache-mib` was 12288, but for the longest prompt 10240 (IQ3_S) and 8192 (antirez). "Before" is the same program with only the last change switched off (`SLUICE_LP_FLASH_GATHER=1`), in interleaved runs.

The desktop shares the processor and the GPU with sluice. **A desktop app was drawing in every run of the table**, as in daily use: other programs (mostly a chat program that redraws its window, and the desktop's own display process) used 20 to 27 seconds of CPU time a minute. One further run of the 128,559-token prompt on IQ3_S had a quiet desktop while the timed prompt was read (other programs used about 2 seconds of CPU time a minute): it read the prompt at about 480 tok/s. That is one run, so it is not in the table.

| Prompt, model file | Before the last change | Today | Prompt time today | Generation today |
|---|---|---|---|---|
| 128,559 tokens, DASLab IQ3_S | 371 tok/s (370 to 373) | **424 tok/s** (423 to 435) | 303 s | 23.0 tok/s (22.6 to 23.9) |
| 128,559 tokens, antirez Q4_K | 377 tok/s (375 to 380) | **433 tok/s** (433 to 434) | 297 s | 14.6 tok/s (14.2 to 14.8) |
| 20,000 tokens, DASLab IQ3_S | not measured | **518 tok/s** (518 to 520) | 38.6 s | 23.3 tok/s (23.0 to 23.4) |
| 20,000 tokens, antirez Q4_K | not measured | **529 tok/s** (462 to 538) | 37.8 s | 16.0 tok/s (15.6 to 16.1) |
| 8,192 tokens, DASLab IQ3_S | 454 tok/s (440 to 455) | **525 tok/s** (524 to 525) | 15.6 s | 26.6 tok/s (26.6 to 26.8) |
| 8,192 tokens, antirez Q4_K | 447 tok/s (440 to 448) | **509 tok/s** (501 to 516) | 16.1 s | 17.7 tok/s (17.7 to 17.7) |

Each cell is the median and the range of 3 runs. 128 tokens were generated after the longest prompt and 64 after the others.

- **The last change alone** reads the prompt 14 to 16% faster on both files and at both lengths, and the ranges do not overlap. Three of the four gains are just below the noise rule at the top of this page (15%), and one is just above it.
- **All three changes together:** on 28 December, with a desktop app drawing too, the 128,559-token prompt of IQ3_S was read at 276 tok/s (272 to 284) with the first two switched off and the third not yet made. Today it is 424 tok/s, about 50% faster: 5 minutes instead of 7.8. These are two sessions, so take it as a rough figure.
- **Generation:** no gain is shown after the 128,559-token prompt. The ranges with and without the last change overlap. After 8,192 tokens the differences (1 to 2%) are far below the noise rule.
- The long prompt is a list of names and numbers that is easy to draft (every draft was accepted), so other text generates more slowly.
- The goal for long prompts is 700 to 1,000 tok/s. It is **not reached**: at 128,559 tokens sluice is at about 60% of the lower end. Two follow-up changes on 30 December 2026 (faster top-k block selection and skipped mixer intermediate writes) raised a 128,155-token DASLab IQ3_S prompt from 408.9 (400.5 to 417.4) to 426.1 (420.4 to 431.8) tok/s (+4.2%, −12.7 s, 2 alternating pairs, desktop drawing 54.4 to 60.8 CPU seconds per minute).

One number is older: Unsloth UD-IQ4_XS reads 8,192 tokens at 423 tok/s (416 to 423), measured on 23 December 2026 with `--cache-mib 12288`, before the three changes. Every run of the table, the steps before, and the runs on a quiet desktop are in [the long-prompt archive](history/2026-12-long-prompts/results.md).

## Qwen4-35B-A3B: drafting, quality, and CPU speed

- Depth-1 drafting (`--draft-max 1`, on by default) runs the MTP head on the GPU and adds about 0.7 to 0.9 GiB of peak RSS (63 MiB rollback snapshots plus activations). In a single-run snapshot at `--cache-mib 8192` (256 tokens, 15 December 2026), it raised generation from 18.4 to 20.3 tok/s on Unsloth UD-IQ4_XS (73% accepted), 19.3 to 23.9 tok/s on DASLab IQ3_S (87% accepted), and 12.4 to 15.0 tok/s on antirez Q4_K (79% accepted).
- On the CPU (`--cpu`), Unsloth UD-IQ4_XS runs at 33 to 36 tok/s prefill and 9 to 12 tok/s generation across 1.3K to 20K context. The CPU-only Q8_0 and UD-Q8_K_XL files generate at about 6 tok/s.

Teacher-forced quality measured on `sluice` GPU (30 December 2026) against `sluice --cpu` `Q8_0` (32 seed + 128 forced prose tokens and 32 seed + 128 forced code tokens; exact fp64 KL `sum p * log(p / q)` in nats, lower is closer to `Q8_0`; small 256-token sample, where a single prose outlier of `max 3.187` lifts `DASLab IQ3_S`'s mean `0.1295` well above its median `0.0524`):

| Model file and table | Prose mean / med / max KL, top-1 | Code mean / med / max KL, top-1 | Combined KL, top-1 |
|---|---|---|---|
| antirez Q4_K-Routed-BF16 | 0.0528 / 0.0277 / 0.580, 89.8% | 0.0280 / 0.0031 / 0.400, 93.8% | 0.0404, 91.8% |
| Unsloth UD-IQ4_XS + IQ4_NL (part 2) | 0.0591 / 0.0337 / 0.684, 89.1% | 0.0291 / 0.0025 / 0.789, 93.8% | 0.0441, 91.4% |
| Unsloth UD-IQ4_XS + BF16 table | 0.0663 / 0.0325 / 0.851, 86.7% | 0.0371 / 0.0043 / 0.585, 93.0% | 0.0517, 89.8% |
| DASLab IQ3_XXS + BF16 table | 0.0910 / 0.0461 / 0.496, 85.9% | 0.0562 / 0.0059 / 0.554, 92.2% | 0.0736, 89.1% |
| DASLab IQ3_S + BF16 table | 0.1295 / 0.0524 / 3.187, 79.7% | 0.0585 / 0.0058 / 0.882, 91.4% | 0.0940, 85.5% |

Quantization quality measured earlier with llama.cpp against ggml-org Q8_0 (PPL ratio / mean KL / same top token): Unsloth UD-IQ4_XS + IQ4_NL (`1.007 / 0.070 / 89.6%` prose, `0.997 / 0.035 / 95.1%` code), Unsloth UD-IQ4_XS + BF16 (`1.007 / 0.071 / 89.6%`, `0.997 / 0.038 / 94.9%`), antirez (`1.016 / 0.062 / 90.4%`, `1.007 / 0.029 / 95.7%`), UD-Q8_K_XL + BF16 (`1.000 / 0.028 / 93.7%`, `1.000 / 0.017 / 97.1%`).

## Qwen4-35B-A3B: comparison with llama.cpp

Measured on 30 December 2026 on the same 32 GiB Lunar Lake laptop with the same `Qwen4-35B-A3B-UD-IQ4_XS` two-part file (29.83 GiB total, `IQ4_NL` n-gram table in part 2), 1,314-token prompt, 64 generated tokens, greedy sampling, `-c 4096 -b 2048`, AC power, and a 20 GiB memory cap (median and range of 3 alternating runs per arm). `llama.cpp` is commit `5595b906d` (CPU-only Release build) with `-lzm auto` and `-ub 512`. `sluice` runs with `--cache-mib 12288` and `--warm-tokens 64`. A desktop app was drawing in every run (47.5 to 76.8 CPU seconds per minute from other programs).

| Engine and mode | Prefill (1,314 tok) | Generation (64 tok) | Peak RSS |
|---|---|---|---|
| sluice GPU (default, `--draft-max 1`) | 413.2 tok/s (373.1 to 416.4) | 20.7 tok/s (20.3 to 23.1) | 16.33 GiB |
| sluice GPU (`--draft-max 0`) | 427.4 tok/s (375.4 to 493.8) | 16.9 tok/s (16.8 to 17.8) | 15.54 GiB |
| sluice `--cpu -t 8` (`--draft-max 0`) | 40.7 tok/s (40.4 to 40.7) | 13.1 tok/s (13.0 to 13.2) | 14.89 GiB |
| llama.cpp CPU (`-t 4`) | 38.6 tok/s (37.0 to 39.4) | 10.9 tok/s (9.7 to 11.3) | 20.01 GiB |
| llama.cpp CPU (`-t 8`) | 17.6 tok/s (15.3 to 18.3) | 6.2 tok/s (6.0 to 6.3) | 20.02 GiB |

Notes on fairness and other Qwen4 files:

- In this `sluice` run, `--warm-tokens 64` warmed the expert cache only; the n-gram row cache still read 9,096 cold rows (36.0 MiB, 0.59 s) during the prompt, accounting for most of the 0.89 s gap versus the 23 December BF16-table run above (alongside desktop drawing and the `IQ4_NL` vs `BF16` table).
- With the desktop app using about one core, `llama.cpp` at 8 threads contended across all 8 physical cores and ran much slower than at 4 threads. On the `sluice` CPU path, 8 threads beat `llama.cpp` at 4 threads on generation (13.1 vs 10.9 tok/s, +20.2%, clearly above the 6% noise rule) with 5.1 GiB lower peak RSS. On prompt reading, the ranges do not overlap (40.4 to 40.7 vs 37.0 to 39.4 tok/s), but the +5.4% median difference (40.7 vs 38.6 tok/s) is below the 15% prefill noise rule above.
- `Qwen4-35B-A3B-Q4_K-Routed-BF16` (60.85 GiB single file) loads in `llama.cpp` with `-lzm on`, but a 1-run probe at `-t 4` (1,314-token prompt, 15 generated tokens) ran at 31.4 tok/s prefill and 0.38 tok/s generation because active expert pages thrashed against the 20 GiB cap.
- `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` part 1 cannot load in `llama.cpp` `5595b906d` because it expects a matching part 2 file and has no standalone n-gram table flag.
- Memory does not compare like with like: `sluice` locks its cache in RAM (`mlock2`), while `llama.cpp` maps the model file so the OS can evict pages under pressure.
- The earlier Qwen3.6 comparison with `llama.cpp` (commit `669204e`, including hybrid GPU backends) is archived in [the November 2026 archive](history/2026-11-epic/results.md).

## NemoChonk Nano 95B-A7B Preview (experimental)

Measured on 30 December 2026 on `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` (40.0 GB) and optional `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (3.5 GB) with `-c 4096 -b 512` and greedy sampling (single run per case). Details and checksums are in [the NemoChonk model page](models/nemochonk.md).

| Case | Prefill | Generation | Peak RSS |
|---|---|---|---|
| Short prompt (9 tok), CPU, `--cache-mib 8192` | 3.77 tok/s | 4.63 tok/s | 13.34 GiB |
| Short prompt (9 tok), GPU, `--cache-mib 8192` | 5.44 tok/s | 6.30 tok/s | 14.09 GiB |
| Chat (25 tok), GPU, warm, `--cache-mib 10240`, no draft | 36.51 tok/s | 7.85 tok/s | 15.27 GiB |
| Chat (25 tok), GPU, warm, `--cache-mib 10240`, MTP depth 1 | 34.09 tok/s | 9.60 tok/s (80.8% accepted) | 17.10 GiB |
| Sparse attention (2,201 tok), GPU, `--cache-mib 8192` | 129.03 tok/s | 7.26 tok/s | 14.12 GiB |

With `--cache-mib 8192`, NemoChonk locks `10.48 GiB` of expert cache because each pool holds at least one layer. Depth-1 MTP drafting produced byte-identical output compared with undrafted decode on both cold and warm runs.

## Qwen4-35B-A3B: `.sluice` format (v1 calibration files)

Preliminary speed measurements of the native `.sluice` container format (`XE2_Q8`, `XE2_Q4`, `XE2_Q3`, `XE2_Q2` weights using `Q8_0` activations and direct `O_DIRECT` expert streaming without repacking) compared against DASLab `IQ3_S` on 30 December 2026.

**Important:** These two `.sluice` files are v1 calibration builds used to verify the loader, CPU-versus-GPU parity, and Lunar Lake Arc 140V speeds. Do not treat them as final model quality baselines; updated v2 files are generated separately.

Measured on AC power with batch size 2,048, the same external BF16 n-gram table, greedy sampling, `--warm-tokens 64`, 64 generated tokens, and a 20 GiB memory cap (median and range of 3 alternating runs per model per row; `--cache-mib 12288` for 1.3K to 20K and `10240` for 128.5K). A desktop app was drawing during every run (foreign CPU load 51.8 to 122.4 CPU seconds per minute, 1-minute load 6.61 to 21.09).

| Prompt and drafting | `qwen4_balanced.sluice` (v1) pp / tg (acc) | `qwen4_fast_dense.sluice` (v1) pp / tg (acc) | DASLab `IQ3_S` pp / tg (acc) |
|---|---|---|---|
| 1,314 tok, depth-1 draft | 403.2 (371.0–469.5) / 25.84 (25.81–25.94) (72.2%) | 455.6 (370.1–476.8) / 30.63 (29.84–31.91) (85.3%) | 370.7 (350.9–465.0) / 22.23 (22.07–22.42) (77.1%) |
| 1,314 tok, no draft | 492.7 (490.2–512.8) / 20.59 (20.37–21.56) | 511.9 (511.3–533.0) / 23.13 (23.04–23.61) | 395.0 (182.9–441.6) / 19.43 (18.55–19.65) |
| 8,192 tok, depth-1 draft | 410.8 (395.7–463.9) / 29.42 (26.88–29.58) (90.9%) | 480.9 (358.7–499.1) / 34.08 (33.97–35.09) (90.9%) | 341.3 (330.8–436.1) / 23.31 (20.78–25.71) (90.9%) |
| 8,192 tok, no draft | 469.2 (419.4–478.0) / 16.12 (12.69–21.93) | 524.1 (459.3–537.7) / 24.12 (22.43–24.77) | 466.0 (396.4–502.6) / 20.48 (18.18–20.56) |
| 20,000 tok, depth-1 draft | 407.3 (402.2–407.7) / 25.86 (24.62–26.70) (70.3%) | 509.0 (435.1–510.8) / 31.63 (28.11–32.35) (72.2%) | 420.1 (406.4–469.3) / 21.89 (21.00–23.28) (70.3%) |
| 128,559 tok, depth-1 draft | 422.2 (403.4–433.6) / 24.64 (23.28–25.81) (100.0%) | 413.1 (404.2–451.3) / 29.64 (27.13–29.66) (100.0%) | 398.3 (387.2–412.9) / 22.22 (22.12–23.62) (100.0%) |

Per-stage GPU profile at 1,314 tokens (no draft, 32 generated tokens, desktop drawing 60.8 to 61.9 CPU s/min):

| Stage | `qwen4_balanced.sluice` | `qwen4_fast_dense.sluice` | DASLab `IQ3_S` |
|---|---|---|---|
| Prefill `moe_experts.gate_up` / `down` | 0.314 s / 0.229 s | 0.299 s / 0.223 s | 0.462 s / 0.254 s |
| Prefill `deltanet.wqkv` / `wqkv_gate` | 0.119 s / 0.063 s | 0.120 s / 0.064 s | 0.169 s / 0.090 s |
| Prefill `hc_mix.down` / `moe_handoff` | 0.140 s / 0.006 s | 0.119 s / 0.144 s | 0.069 s / 0.275 s |
| Decode `moe_experts.gate_up` / `down` | 2.459 / 1.366 ms/tok | 2.388 / 1.282 ms/tok | 3.753 / 1.841 ms/tok |
| Decode `deltanet.wqkv` / `wqkv_gate` | 1.204 / 0.646 ms/tok | 1.129 / 0.645 ms/tok | 2.096 / 0.985 ms/tok |
| Decode `output` / `moe_handoff` | 1.978 / 21.122 ms/tok | 1.036 / 19.300 ms/tok | 1.730 / 18.294 ms/tok |

## Detailed archive

Full per-step logs, rejected experiments (such as offline speculative expert prefetching), BF16 kernel micro-benchmarks, and earlier phase tables are archived in:

- [December 2026 detailed results archive](history/2026-12-results/results.md): profiling and tuning logs, Qwen4 CPU and GPU bring-up, BF16 kernel benchmarks, and sparse-attention optimization history.
- [December 2026 long-prompt archive](history/2026-12-long-prompts/results.md): Qwen4 prompts of 8,192 to 128,559 tokens before each of the three changes of 28 and 29 December, and every run of the comparisons.
- [November 2026 epic archive](history/2026-11-epic/results.md): retired Qwen3.6 bring-up, memory-mode tables, and earlier llama.cpp backend matrix.
