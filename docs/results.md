# Results

This page summarizes the current `.sluice` v1 speeds on the test laptop. Superseded legacy GGUF measurements (including the retired `llama.cpp` GGUF comparison and NemoChonk GGUF runs) live in [the December 2026 GGUF-retirement archive](history/2026-12-gguf-retire/results.md). Earlier phase logs live in [the December 2026 archive](history/2026-12-results/results.md), [the December 2026 long-prompt archive](history/2026-12-long-prompts/results.md), and [the November 2026 archive](history/2026-11-epic/results.md).

## Test machine and conditions

All measurements come from one laptop unless noted otherwise.

- CPU and RAM: Intel Core Ultra 7 258V (4 performance cores and 4 efficiency cores, no SMT), 32 GiB LPDDR5X (~100 GB/s bus).
- GPU: integrated Intel Arc 140V (Xe2, Lunar Lake), running through SYCL and Level Zero.
- Storage: Crucial P3 Plus PCIe 4 NVMe SSD, btrfs with `compress=zstd:1`.
- Power: AC power, package limit PL1 35 W and PL2 37 W (`thermald` lowers effective PL1 to 20 to 30 W during sustained runs).
- Quiet load rule: 1-minute load average below 2.5 at run start.
- Noise rule: differences below about 15% in prefill and 6% in generation are noise on this laptop.

## Qwen4-35B-A3B: GPU speeds

Current measurements use the native `.sluice` v1 container format (`XE2_Q8`, `XE2_Q4`, `XE2_Q3`, and `XE2_Q2` weights using `Q8_0` activations and direct `O_DIRECT` expert streaming without repacking) with the standalone BF16 n-gram table.

> **Calibration status:** These two `.sluice` files are v1 calibration builds measured on 30 December 2026 to verify the loader, CPU-versus-GPU parity, and Arc 140V speeds. Final benchmarks for the published v2 `.sluice` files (`Qwen4-35B-A3B-XE2-Q4-D8.sluice`, `Qwen4-35B-A3B-XE2-Q3_L-D8.sluice`, and `Qwen4-35B-A3B-XE2-Q3_M-D4.sluice`) are pending.

Measured on AC power with batch size 2,048, the external BF16 n-gram table, greedy sampling, `--warm-tokens 64`, 64 generated tokens, `--cache-mib 12288`, and a 20 GiB memory cap (median and range of 3 alternating runs per model per row). A desktop app was drawing during every run (foreign CPU load 50.3 to 88.3 CPU seconds per minute, 1-minute load 4.54 to 22.23).

| Prompt and drafting | `qwen4_balanced.sluice` (v1) prefill / gen (accept) | `qwen4_fast_dense.sluice` (v1) prefill / gen (accept) |
|---|---|---|
| 1,314 tok, depth-1 draft | 534.2 (530.0–550.6) / 27.45 (27.18–27.92) tok/s (72.2%) | 542.9 (500.3–556.6) / 33.64 (33.23–33.78) tok/s (80.0%) |
| 1,314 tok, no draft | 551.5 (549.0–573.9) / 23.14 (22.83–23.22) tok/s | 558.8 (551.7–577.0) / 26.46 (26.43–26.63) tok/s |

Raising `--cache-mib` to `14336` on `qwen4_fast_dense.sluice` locked all `13.48 GiB` of routed experts in RAM with zero evictions, yet the short 64-token generation still measured `538.3 / 32.59` tok/s (depth-1) and `569.9 / 26.29` tok/s (no draft) — matching `--cache-mib 12288` — because both runs hit the same `98.5%` cold-expert hit rate (`0.35 GiB`, `4.1 ms/tok` I/O) on experts not visited during the prompt. See [The program is slow](runbook/troubleshooting.md#the-program-is-slow) for slow modes.

## Qwen4-35B-A3B: long prompts on the GPU

Past 2,051 tokens, Qwen4 switches to GPU sparse attention: for each token, an indexer scores 4-token blocks of the context on the GPU's matrix engine, and the attention reads only the best blocks directly in place. During long prompts, the efficiency cores read upcoming n-gram table rows ahead of time while the GPU computes.

Measured on 30 December 2026 under the same conditions as above (AC power, batch size 2,048, BF16 n-gram table, greedy sampling, `--warm-tokens 64`, 64 generated tokens, 20 GiB memory cap, desktop app drawing). `--cache-mib` was `12288` for 8,192 and 20,000 tokens and `10240` for 128,559 tokens. Each cell is the median and range of 3 alternating runs.

| Prompt and drafting | `qwen4_balanced.sluice` (v1) prefill / gen (accept) | `qwen4_fast_dense.sluice` (v1) prefill / gen (accept) |
|---|---|---|
| 8,192 tok, depth-1 draft | 518.0 (512.9–550.6) / 32.26 (31.82–32.56) tok/s (90.9%) | 539.4 (465.0–563.1) / 38.81 (32.84–40.07) tok/s (96.9%) |
| 8,192 tok, no draft | 577.3 (530.6–580.4) / 23.33 (22.90–23.34) tok/s | 588.5 (554.6–589.0) / 26.64 (26.16–27.14) tok/s |
| 20,000 tok, depth-1 draft | 539.7 (501.3–564.0) / 27.47 (26.25–27.55) tok/s (63.2%) | 558.2 (524.8–569.0) / 35.97 (35.12–36.21) tok/s (82.4%) |
| 128,559 tok, depth-1 draft | 502.8 (492.8–509.6) / 27.26 (26.93–27.96) tok/s (100.0%) | 499.5 (487.3–512.6) / 32.22 (31.72–32.25) tok/s (100.0%) |

Before the tuned Xe2 dense layouts, pre-decoded dense prefill kernels, fused input packing / `silu`+quantize+pack, and fused mixed-type expert launches, 128,559-token medians were `422.2 / 24.64` tok/s (`qwen4_balanced.sluice`) and `413.1 / 29.64` tok/s (`qwen4_fast_dense.sluice`), and 1,314-token depth-1 medians were `403.2 / 25.84` and `455.6 / 30.63` tok/s.

The long prompt is a list of names and numbers that is easy to draft (every draft was accepted), so other text generates more slowly. The goal for long prompts is 700 to 1,000 tok/s; at 128,559 tokens these v1 calibration runs reach about 500 tok/s.

## Per-stage GPU profile (1,314 tokens)

Measured on 30 December 2026 on the v1 calibration files (no draft, `--warm-tokens 64`, 32 generated tokens; desktop drawing 65.3 to 115.6 CPU s/min; `moe_handoff` in the decode block includes cold reads from the 64 warm-up tokens):

| Stage | `qwen4_balanced.sluice` (v1) | `qwen4_fast_dense.sluice` (v1) |
|---|---|---|
| Prefill `moe_experts.gate_up` / `silu_quant_pack` / `down` | 0.309 / 0.042 / 0.227 s | 0.309 / 0.043 / 0.222 s |
| Prefill `deltanet.wqkv` / `ssm_out` / `attn_out` | 0.098 / 0.053 / 0.028 s | 0.096 / 0.057 / 0.028 s |
| Prefill `hc_mix.down` / `hc_mix.up` | 0.064 / 0.105 s | 0.067 / 0.107 s |
| Decode `moe_experts.gate_up` / `down` | 2.585 / 1.363 ms/tok | 2.364 / 1.344 ms/tok |
| Decode `deltanet.wqkv` / `ssm_out` / `attn_out` | 1.376 / 1.068 / 0.497 ms/tok | 1.188 / 0.963 / 0.421 ms/tok |
| Decode `hc_mix.down` / `output` / `moe_handoff` | 1.046 / 1.899 / 20.979 ms/tok | 1.025 / 1.030 / 19.385 ms/tok |

## Detailed archive

- [December 2026 GGUF-retirement archive](history/2026-12-gguf-retire/results.md): retired legacy GGUF benchmarks, quality tables, `llama.cpp` comparison, and NemoChonk GGUF runs.
- [December 2026 detailed results archive](history/2026-12-results/results.md): profiling and tuning logs, Qwen4 CPU and GPU bring-up, BF16 kernel benchmarks, and sparse-attention optimization history.
- [December 2026 long-prompt archive](history/2026-12-long-prompts/results.md): Qwen4 prompts of 8,192 to 128,559 tokens before the sparse-attention optimizations, and every run of those comparisons.
- [November 2026 epic archive](history/2026-11-epic/results.md): retired Qwen3.6 bring-up, memory-mode tables, and earlier llama.cpp backend matrix.
