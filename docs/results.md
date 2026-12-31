# Results

This page summarizes the current `.sluice` v1 speeds, quality checks, and stability soak results on the test laptop for the published Qwen4-35B-A3B builds ([`holden093/Qwen4-35B-A3B-XE2`](https://huggingface.co/holden093/Qwen4-35B-A3B-XE2), recipes in [`holden093/sluice-quant`](https://github.com/holden093/sluice-quant)). Superseded legacy GGUF measurements (including the retired `llama.cpp` GGUF comparison and NemoChonk GGUF runs) live in [the December 2026 GGUF-retirement archive](history/2026-12-gguf-retire/results.md). Earlier phase logs live in [the December 2026 archive](history/2026-12-results/results.md), [the December 2026 long-prompt archive](history/2026-12-long-prompts/results.md), and [the November 2026 archive](history/2026-11-epic/results.md).

## Test machine and conditions

All measurements come from one laptop unless noted otherwise.

- CPU and RAM: Intel Core Ultra 7 258V (4 performance cores and 4 efficiency cores, no SMT), 32 GiB LPDDR5X (~100 GB/s bus).
- GPU: integrated Intel Arc 140V (Xe2, Lunar Lake), running through SYCL and Level Zero.
- Storage: Crucial P3 Plus PCIe 4 NVMe SSD, btrfs with `compress=zstd:1`.
- Power: AC power, package limit PL1 35 W and PL2 37 W (`thermald` lowers effective PL1 to 20 to 30 W during sustained runs).
- Quiet load rule: 1-minute load average below 2.5 at run start.
- Noise rule: differences below about 15% in prefill and 6% in generation are noise on this laptop.

## Qwen4-35B-A3B: GPU speeds

Current measurements use the two published `.sluice` v1 files paired with the standalone 4096-byte-aligned `BF16` n-gram table (`Qwen4-35B-A3B-PLE-BF16.gguf`, 38.15 GiB):

- **`Qwen4-35B-A3B-XE2-Q3_L-D8.sluice`** (16.79 GiB, recommended default: `XE2_Q8` dense + `{XE2_Q3, XE2_Q4}` GSQ-RCO routed experts)
- **`Qwen4-35B-A3B-XE2-Q4-D8.sluice`** (20.27 GiB, max quality: `XE2_Q8` dense + uniform `XE2_Q4` routed experts)

Measured on 31 December 2026 on AC power with batch size 2,048, greedy sampling, `--warm-tokens 64`, 64 generated tokens, and a 20 GiB memory cap (median and range of 3 alternating runs per row). A desktop app was drawing during every run (1-minute load average 6.35 to 22.50, foreign CPU 40.2 to 107.4 CPU seconds per minute).

| Prompt and drafting (`--cache-mib`) | `Q3_L-D8` (default) prefill / gen (accept) | `Q4-D8` (max quality) prefill / gen (accept) |
|---|---|---|
| 1,314 tok, depth-1 draft (`12288`) | 436.7 (421.1–450.6) / 31.07 (31.06–31.67) tok/s (90.9%) | 378.5 (271.3–380.8) / 26.16 (24.43–26.30) tok/s (87.9%) |
| 1,314 tok, no draft (`12288`) | 463.7 (439.2–468.5) / 23.62 (23.47–23.76) tok/s | 392.2 (391.5–393.0) / 19.66 (19.63–19.74) tok/s |

## Qwen4-35B-A3B: long prompts on the GPU

Past 2,051 tokens, Qwen4 switches to GPU sparse attention: an indexer scores 4-token blocks of the context on the GPU's matrix engine, and attention reads only the best blocks directly in place while the efficiency cores read upcoming n-gram table rows ahead of time.

| Prompt and drafting (`--cache-mib`) | `Q3_L-D8` (default) prefill / gen (accept) | `Q4-D8` (max quality) prefill / gen (accept) |
|---|---|---|
| 8,192 tok, depth-1 draft (`12288`) | 514.6 (510.9–515.4) / 31.50 (31.38–31.59) tok/s (85.3%) | 484.8 (480.9–487.1) / 27.01 (15.33–27.26) tok/s (90.9%) |
| 8,192 tok, no draft (`12288`) | 522.3 (519.9–522.4) / 23.85 (23.81–23.88) tok/s | 498.2 (497.7–501.1) / 19.77 (19.74–19.80) tok/s |
| 20,000 tok, depth-1 draft (`12288`) | 566.4 (540.4–570.2) / 30.75 (29.62–31.04) tok/s (80.0%) | 549.1 (454.2–559.3) / 23.80 (23.35–25.19) tok/s (67.6%) |
| 128,559 tok, depth-1 draft (`10240`) | 505.2 (496.5–513.4) / 25.72 (25.07–27.58) tok/s (77.1%) | 490.1 (480.8–492.2) / 21.34 (21.15–21.57) tok/s (67.6%) |

### Tight-RAM check (8,192 tokens, `--cache-mib 8192`)

Two alternating runs with depth-1 drafting and `-n 128` under the same desktop load:

| Model | Prefill range | Mean gen (accept) | Peak RSS |
|---|---|---|---|
| `Q3_L-D8` (default) | 447.2–456.9 tok/s | 23.36 tok/s (90.9%) | 12,694 MiB |
| `Q4-D8` (max quality) | 397.3–436.3 tok/s | 21.20 tok/s (95.4%) | 13,036 MiB |

## Quality and stability checks

Both models were tested on needle recall, the `sluice-agent` coding task suite, diverse drafting prompts, and a 16-minute mixed-context `sluice-server` soak (`-c 32768 --cache-mib 12288 --draft-max 1 --idle-release 60`, including a 75 s idle pause and post-idle regrow).

| Check | `Q3_L-D8` (default) | `Q4-D8` (max quality) |
|---|---|---|
| Needle recall (20K, 64K, 128K greedy; 64K, 128K thinking) | 10/10 | 10/10 |
| `sluice-agent` coding suite | 12/12 (100%), 484.2 s, 70/70 valid tool calls | 12/12 (100%), 600.8 s |
| Diverse MTP acceptance (greedy / default) and mean speed | 79.8% / 69.2% (28.32 tok/s) | 86.8% / 80.0% (24.49 tok/s) |
| 16-minute soak (requests / errors / RSS drift / `xe` kernel lines) | 211 / 0 / +0.1 MiB / 0 (regrow 4.27 s) | 191 / 0 / +0.1 MiB / 0 (regrow 4.39 s) |

## Per-stage GPU profile (1,314 tokens)

Measured on 31 December 2026 (no draft, `--warm-tokens 64`, 32 generated tokens):

| Stage | `Q3_L-D8` (default) | `Q4-D8` (max quality) |
|---|---|---|
| Prefill `moe_experts.gate_up` / `silu_quant_pack` / `down` | 0.295 / 0.037 / 0.214 s | 0.366 / 0.037 / 0.212 s |
| Prefill `deltanet.wqkv` / `ssm_out` / `attn_out` | 0.084 / 0.049 / 0.027 s | 0.075 / 0.044 / 0.026 s |
| Prefill `hc_mix.down` / `hc_mix.up` / `moe_handoff` | 0.061 / 0.096 / 0.215 s | 0.061 / 0.095 / 0.682 s |
| Decode `moe_experts.gate_up` / `down` | 2.992 / 1.458 ms/tok | 3.372 / 1.535 ms/tok |
| Decode `deltanet.wqkv` / `ssm_out` / `attn_out` | 1.497 / 0.933 / 0.400 ms/tok | 2.078 / 1.234 / 0.458 ms/tok |
| Decode `hc_mix.down` / `hc_mix.up` / `output` / `moe_handoff` | 1.224 / 1.146 / 1.866 / 15.691 ms/tok | 1.204 / 1.187 / 1.885 / 19.635 ms/tok |

## Detailed archive

- [December 2026 GGUF-retirement archive](history/2026-12-gguf-retire/results.md): retired legacy GGUF benchmarks, quality tables, `llama.cpp` comparison, and NemoChonk GGUF runs.
- [December 2026 detailed results archive](history/2026-12-results/results.md): profiling and tuning logs, Qwen4 CPU and GPU bring-up, BF16 kernel benchmarks, and sparse-attention optimization history.
- [December 2026 long-prompt archive](history/2026-12-long-prompts/results.md): Qwen4 prompts of 8,192 to 128,559 tokens before the sparse-attention optimizations, and every run of those comparisons.
- [November 2026 epic archive](history/2026-11-epic/results.md): retired Qwen3.6 bring-up, memory-mode tables, and earlier llama.cpp backend matrix.
