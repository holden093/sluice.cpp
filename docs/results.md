# Results

This page holds the numbers that are true today. Every number has its conditions. The long records of how each number was measured are in [history](history/2026-11-epic/results.md). Measurements of earlier phases are in the other [history](history/) folders.

## Machine and conditions

All numbers come from one laptop unless a row says otherwise.

- CPU and memory: Intel Core Ultra 7 258V (4 performance cores and 4 efficiency cores, no SMT), 32 GiB LPDDR5X.
- Storage: Crucial P3 Plus NVMe (PCIe 4), btrfs with `compress=zstd:1`.
- GPU: the integrated Intel Arc GPU (Xe2, Lunar Lake), used through SYCL and Level Zero.
- Power: AC power, package power limit PL1 35 W and PL2 37 W on the MSR zone. thermald lowers the effective PL1 to 20 to 30 W while a run goes on.
- Model: `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (17 GiB). See [the model page](models/qwen3.6-35b-a3b.md).
- Load: "quiet" means a load average below 2 at the start of a run. The laptop is also a desktop, so the load rises to 5 to 15 during a run. A run itself uses 8 threads.
- Noise rule: differences under about 15% in prefill and 6% in generation mean nothing on this machine.

## Qwen3.6-35B-A3B: speed

These numbers come from `tools/regress.py` ([tools](dev/tools.md)). The settings are `-c 131072 -b 2048 --cache-mib 8192 --draft-max 0`, greedy, 128 generated tokens, warm (the cache is full before the timing). Median and range of 3 repetitions, the tree that became commit 5041050 (run on commit 8f48e55 plus uncommitted changes), 1 December 2026, AC power. PL1 was 35 W on the MSR zone and 30 W on the MMIO zone (the lower zone applies). The load average was 1.7 at the start of the first run and 7.4 to 15.5 at the start of the other runs (the 8 threads of the run before count in the load average).

| Measure | Result |
|---|---|
| Prefill, 1,314-token prompt | 748 tok/s (719 to 803) |
| Generation after the 1,314-token prompt | 24.4 tok/s (21.1 to 24.9) |
| Prefill, real 8,192-token prompt | 789 tok/s (670 to 822) |
| Generation at 8,192 tokens of context | 23.5 tok/s (22.9 to 23.7) |

More conditions:

- Generation at 32K tokens of context: 14.9 tok/s (13.6 to 15.0). The context was filled with `--bench-fill-context 32768` (copies, not a real prefill). Commit c7bce3c, 23 November 2026, 3 repetitions, load 2.7 to 4.1.
- Generation at 131K tokens of context: 9.7 tok/s (4 repetitions, about 11 November 2026). The context was filled with copies, as for 32K. This is the first GPU path (before the move to SYCL), run with `--mem-target-gib 16` and not with `--cache-mib 8192`. Nobody measured it again with the current code.
- Cold start, 1,314-token prompt, model file not in the page cache: prefill 288 tok/s (269 to 291) and generation 12.5 tok/s (12.0 to 12.9) for the first 16 tokens. Commit c7bce3c, 3 repetitions.
- Time until the interface is ready: 0.6 to 1.3 s in the GPU memory modes, and 1.85 s with `--cpu` (see below).

## Qwen3.6-35B-A3B: memory modes

One interactive session of eight turns in each mode, started with the piped test path (`-i`). Turn 1 is a 1,527-token prompt sent 12 s after the interface was ready. Turn 2 has the same size with a warm cache. Turn 3 has 9,532 tokens. Turns 4 to 8 are short. 128 tokens are generated per turn. Date: 1 December 2026. Build: commit 8f48e55 plus the uncommitted changes of that day. The cgroup cap of commit 5041050 did not exist yet, which matters only for the `--mem-target-gib 16` row. Each run started with a load average below 2, on AC power, with PL1 35 W. The model file was in the page cache. Two repetitions per row (three for governor 16, one for `--cpu`). The two prompt-at-once runs below (4.3 s) were one run each. The session script is `tools/sweep_mem.py`. Its long messages come from `docs/history/2026-11-epic/sweep-text.txt`, a fixed copy of the old single-file runbook, so a rerun sends the same text. (Two repeated cells, mentioned below, used the edited runbook text of that day. Their context ids differ for that reason.)

| Mode | Prefill turn 1 / turn 2 / 9.5K tok/s | Generation turns 1 and 2 / at 9.5K tok/s | Peak locked memory GiB | Lowest MemAvailable GiB |
|---|---|---|---|---|
| `--cache-mib 4096` | 430 / 565 / 600 to 650 | 13.2 and 14.0 / 12.8 | 7.5 | 14.2 to 14.5 |
| `--cache-mib 8192` | 620 to 634 / 870 / 725 | 20.3 and 21.5 / 19.6 | 11.2 | 10.1 to 10.8 |
| `--cache-mib 12288` | 676 to 937 / 884 / 746 | 26.2 and 26.8 / 25.2 | 15.1 | 6.9 |
| Governor, default, 16 GiB cgroup (target 12 GiB) | 594 to 616 / 686 to 868 / 727 | 20.3 and 21.6 / 20.4 | 11.9 | 7.5 to 10.0 |
| Governor, default, 20 GiB cgroup (target 15 GiB) | 625 / 820 / 590 to 700 | 20.6 and 21.8 / 21.8 | 14.9 | 7.2 |
| `--mem-target-gib 16`, 20 GiB cgroup (measured before the cap existed, see below) | 925 / 895 / 750 | 26.7 and 27.0 / 25.6 | 15.9 | 6.2 to 6.4 |
| `--cpu` (fixed 8192 MiB cache) | 49 / 48 / 38 | 13.6 and 13.9 / 10.4 | 10.6 | 11.0 |

What the table shows:

- The cache size sets the speed. Generation is 13 tok/s with 4 GiB of cache, 20 with 8 GiB, and 26 with 12 GiB.
- The default governor starts the cache at 8192 MiB and grows it slowly while the system is calm. In a 20 GiB cgroup, generation grows from 20 to 24 tok/s over the eight turns.
- A prompt sent at the moment the interface is ready takes 4.3 s (354 tok/s). The same prompt after 12 s takes 2.5 s (595 tok/s). The difference is the preload of the hot experts (next section).
- Greedy answers are identical in all GPU modes. The `--cpu` answers differ, because the CPU and the GPU round floating-point numbers differently.
- Two cells varied between repetitions: the first prompt at 12288 MiB (676 against 937 tok/s) and the second turn of the default governor (686 against 868 tok/s). A repetition gave 848 and 863 tok/s. Treat them as noise.

### The default governor and the cgroup

The default target is 24 GiB for the whole process, or 75% of RAM on a smaller machine. A cgroup limit (for example a systemd scope) lowers it to 75% of that limit. An explicit `--mem-target-gib` above 75% of the cgroup limit is lowered the same way, with one warning. Test: `--mem-target-gib 16` in a 16 GiB scope runs five turns, with the target at 12 GiB and `memory.peak` at 14.2 GiB (14,529 MiB, 1 December 2026, the fixed binary of the tree that became commit 5041050). Before this cap the same run was stopped by the kernel after 7 s.

## Qwen3.6-35B-A3B: first prompt, preload and idle release

- Preload from the hot list. With the preload, the first prompt of about 1,300 tokens takes 1.9 to 2.4 s. Without it, the first prompt takes 4.3 s. Cache of 8192 MiB, the prompt sent 12 s after the interface is ready, 4 alternating pairs, load 1.75 to 1.97 at the start, AC power, PL1 35 W, 30 November 2026, the tree that became commit 8411a50. The cache is full about 4.7 s after the program starts. Later turns are equal. Generation in turn 1 is 3 to 5% faster with the preload.
- Held-out check by the reviewer (one pair for each text, same set-up, shipped hot list): a 1,036-token licence text took 4.25 s without and 1.68 s with the preload (load 2.6 and 4.9). A 1,494-token piece of Python code took 3.24 s without and 2.41 s with it (load 5.9, noisy).
- Start small and grow in the background. The interface is ready in 0.75 s at `--cache-mib 8192`. Before this change it took 1.8 s. The cache is full about 1.75 s after the start (without the preload). Load 1.8 to 2.2, 29 and 30 November 2026, commit 60081c3.
- Idle release. After the idle time (300 s by default), 7,127 MiB of the expert cache goes back to the system at `--cache-mib 8192`. The first key of the next message starts the regrow. The regrow of 7.1 GiB takes 1.2 to 1.3 s. It took 3 to 4 s while the pieces asked for huge pages. The idle release was measured on 29 November 2026 (the `-i` test path, load 1.7 to 3.7), the regrow time on 30 November 2026.
- Governor against a fixed cache of the same size, warm prefill: -0.1% for the 1,314-token prompt and +5.6% (two slow fixed runs) for the 8K prompt, and generation -0.8% to +1.1%. Four alternating pairs, load 1.8 to 2.0 at the start, a governor target of 14 GiB against `--cache-mib 8704`, 30 November 2026, the tree that became commit 4120585. The generation figures were -0.8% and +1.1%.

## Qwen3.6-35B-A3B: comparison with llama.cpp

The runs were made on the same laptop with the same model file and the same inputs. llama.cpp is the pinned commit 669204e. The experts of llama.cpp stay in host memory and run on the CPU (`-ngl 99 --n-cpu-moe 99`), because the model does not fit in GPU memory otherwise. sluice runs its experts on the GPU, with an 8192 MiB expert cache. Median of 3 repetitions, commit c7bce3c, 23 and 24 November 2026, load average 2.2 to 7.7 at the start of the runs, shared machine.

| Case | sluice | llama.cpp (best backend) |
|---|---|---|
| Prefill, 1,314-token prompt, warm | 718 tok/s | 189 tok/s (its graphics-API backend) |
| Generation after the 1,314-token prompt, warm | 21.5 tok/s | 7.0 tok/s (its graphics-API backend) |
| Prefill, real 8K prompt, warm | 688 tok/s | 177 tok/s (SYCL with F16) |
| Prefill, 1,314-token prompt, cold file | 288 tok/s | 141 tok/s (its graphics-API backend) |
| Memory held in RAM (MemAvailable drop) | 12.8 GiB | 3.1 to 16.9 GiB, depends on the backend |

The memory rows do not compare like with like. sluice holds locked memory that nobody else can use. The llama.cpp CPU and SYCL builds map the model file, and the system can take that memory back. The details, the other backends, and what was not measured are in [history](history/2026-11-epic/results.md).

## Speed-regression check

`tools/regress.py` compares four numbers (the table "speed" above) with a reference or with another binary, on a quiet machine. The band for a failure is the larger of the noise rule and the spread of the repetitions. A failure under load must be repeated. See [tests and benchmarks](runbook/tests.md).

## Where the older numbers are

- [CPU engine, phases 0 to 8](history/2026-11-cpu/results.md)
- [First GPU path (its graphics-API backend), phases 9 and 10](history/2026-11-gpu/results.md)
- [SYCL kernels and the power and cache sweep](history/2026-11-sycl/results.md)
- [Presets, interactive use, tools, soak runs, llama.cpp comparison, memory work](history/2026-11-epic/results.md)
