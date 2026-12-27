> Archived detailed measurement log from November and December 2026 (E5.8 to E5.12, Qwen4 bring-up, BF16 kernel tuning, and LP-B3 history). For the concise summary of current numbers, see [Results](../../results.md).

# Results

This page holds the numbers that are true today. Every number has its conditions. The long records of how each number was measured are in [history](../2026-11-epic/results.md). Measurements of earlier phases are in the other [history](..) folders.

## Machine and conditions

All numbers come from one laptop unless a row says otherwise.

- CPU and memory: Intel Core Ultra 7 258V (4 performance cores and 4 efficiency cores, no SMT), 32 GiB LPDDR5X.
- Storage: Crucial P3 Plus NVMe (PCIe 4), btrfs with `compress=zstd:1`.
- GPU: the integrated Intel Arc GPU (Xe2, Lunar Lake), used through SYCL and Level Zero.
- Power: AC power, package power limit PL1 35 W and PL2 37 W on the MSR zone. thermald lowers the effective PL1 to 20 to 30 W while a run goes on.
- Model: `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (17 GiB). See [the model page](../../models/qwen3.6-35b-a3b.md).
- Load: for measurements since 17 December 2026, a run is "quiet" when the 1-minute load saved at its start is below 2.5 (2 when rounded; [timing rules](../../dev/testing.md), "How (c) is tested"). Earlier measurements aimed at a load below 2, but some of their scripts accepted any load under 3.0 (an awk test that misread the decimal point under an Italian locale), so their sections quote the loads where they are known. The laptop is also a desktop, so the load rises to 5 to 15 during a run. A run itself uses 8 threads.
- Noise rule: differences under about 15% in prefill and 6% in generation mean nothing on this machine.

## Qwen3.6-35B-A3B: speed

These numbers come from `tools/regress.py` ([tools](../../dev/tools.md)). The settings are `-c 131072 -b 2048 --cache-mib 8192 --draft-max 0`, greedy, 128 generated tokens, warm (the cache is full before the timing). Median and range of 3 repetitions, the tree that became commit 5041050 (run on commit 8f48e55 plus uncommitted changes), 1 December 2026, AC power. PL1 was 35 W on the MSR zone and 30 W on the MMIO zone (the lower zone applies). The load average was 1.7 at the start of the first run and 7.4 to 15.5 at the start of the other runs (the 8 threads of the run before count in the load average).

| Measure | Result |
|---|---|
| Prefill, 1,314-token prompt | 748 tok/s (719 to 803) |
| Generation after the 1,314-token prompt | 24.4 tok/s (21.1 to 24.9) |
| Prefill, real 8,192-token prompt | 789 tok/s (670 to 822) |
| Generation at 8,192 tokens of context | 23.5 tok/s (22.9 to 23.7) |

More conditions:

- Generation at 32K tokens of context: 17.8 tok/s (17.74 to 17.79). The context was filled with `--bench-fill-context 32768` (copies, not a real prefill), 200 tokens warmed, 60 tokens generated, hit rate 96.6%. The tree on top of commit e198487, 2 December 2026, `--cache-mib 8192`, AC power, PL1 35 W, 3 repetitions, load 1.9 at the start of the first run (2.8 and 3.3 for the others). With a warmed cache (1,442 tokens, 65 tokens generated, hit rate 97.9%): 19.8 tok/s, one run. Before: 14.9 tok/s (13.6 to 15.0), commit c7bce3c, 23 November 2026, load 2.7 to 4.1, a different build of the GPU path.
- Generation at 131K tokens of context: 12.9 tok/s (12.88 to 12.98). Filled with copies, as for 32K, 200 tokens warmed, hit rate 97.0%, `-c` 131,584 in a 20 GiB scope. Same tree, date and power as the 32K row, load 2.0 at the start of the first run (2.7 and 2.6 for the others). With a warmed cache: 14.1 tok/s, one run. Before: 9.7 tok/s (4 repetitions, about 11 November 2026, the first GPU path, `--mem-target-gib 16`).
- New process, 1,314-token prompt, expert cache preloaded from the hot list: prefill 308 tok/s (306 to 416; the three repetitions gave 308, 416 and 306. The first started at load 1.9, the others at 4.5 and 4.4. Two of three agree, the 416 is unexplained), 6.2 s to the first token. The page cache of the model file was not dropped (needs root), and the hit rate in the prompt was 99.9%. The tree on top of commit e198487, 2 December 2026, `--cache-mib 8192`. Before the preload, the cold row was 288 tok/s (269 to 291) and generation 12.5 tok/s for the first 16 tokens (commit c7bce3c, 3 repetitions).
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
- The default governor starts its budget at 8192 MiB and grows it slowly while the system is calm. In a 20 GiB cgroup, generation grows from 20 to 24 tok/s over the eight turns.
- A prompt sent at the moment the interface is ready takes 4.3 s (354 tok/s). The same prompt after 12 s takes 2.5 s (595 tok/s). The difference is the preload of the hot experts (next section).
- Greedy answers are identical in all GPU modes. The `--cpu` answers differ, because the CPU and the GPU round floating-point numbers differently.
- Two cells varied between repetitions: the first prompt at 12288 MiB (676 against 937 tok/s) and the second turn of the default governor (686 against 868 tok/s). A repetition gave 848 and 863 tok/s. Treat them as noise.

### The default governor and the cgroup

The default target is 24 GiB for the whole process, or 75% of RAM on a smaller machine. A cgroup limit (for example a systemd scope) lowers it to 75% of that limit. An explicit `--mem-target-gib` above 75% of the cgroup limit is lowered the same way, with one warning. Test: `--mem-target-gib 16` in a 16 GiB scope runs five turns, with the target at 12 GiB and `memory.peak` at 14.2 GiB (14,529 MiB, 1 December 2026, the fixed binary of the tree that became commit 5041050). Before this cap the same run was stopped by the kernel after 7 s.

## Qwen3.6-35B-A3B: first prompt, preload and idle release

- Preload from the hot list. With the preload, the first prompt of 1,527 tokens takes 1.9 to 2.4 s. Without it, the first prompt takes 4.3 s. Cache of 8192 MiB, the prompt sent 12 s after the interface is ready, 4 alternating pairs, load 1.75 to 1.97 at the start, AC power, PL1 35 W, 30 November 2026, the tree that became commit 8411a50. The cache is full about 4.7 s after the program starts. Later turns are equal. Generation in turn 1 is 3 to 5% faster with the preload.
- Held-out check by the reviewer (one pair for each text, same set-up, shipped hot list): a 1,036-token licence text took 4.25 s without and 1.68 s with the preload (load 2.6 and 4.9). A 1,494-token piece of Python code took 3.24 s without and 2.41 s with it (load 5.9, noisy).
- Start small and grow in the background. The interface is ready in 0.75 s at `--cache-mib 8192`. Before this change it took 1.8 s. The cache is full about 1.75 s after the start (without the preload). Load average 1.8 to 3.42 at the start of the runs (some runs above 2), all runs on 29 November 2026, on the tree before it became commit 60081c3.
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

The memory rows do not compare like with like. sluice holds locked memory that nobody else can use. The llama.cpp CPU and SYCL builds map the model file, and the system can take that memory back. The details, the other backends, and what was not measured are in [history](../2026-11-epic/results.md).

## Qwen3.6-35B-A3B: where the time goes (E5.8)

Measured on 2 December 2026, on the tree on top of commit e198487 (Ubuntu 26.04 container, oneAPI 2026.2, GPU runtime 26.40, Level Zero loader 1.34), AC power, PL1 30 to 35 W (thermald lowers it), load average below 2 at the start of every run (1.82 to 1.99; each speed run waited for that). One model run per scope, raw records in `docs/roadmap/epic-evidence/E5/8/round-1/` (`breakdown/`, `threads/`, `psi/`, `readme/`). Older numbers from the Fedora build are not comparable and are archived there in `pre-t0/`. The run used `-c 131072 -b 2048 --draft-max 0 --ignore-eos` and greedy sampling. The tools are `tools/breakdown.py`, `tools/thread_probe.py` and `tools/psi_sampler.py` ([tools](../../dev/tools.md)); no program code was changed for this step.

### One generated token

Method: a warm start (1,442 tokens decoded first), then 65 generated tokens. The context was filled with copies (`--bench-fill-context`), so the attention reads a real-size KV cache. The time per kind of step comes from `SLUICE_GPU_PROFILE=1`: a run with 65 generated tokens minus a run with one, divided by 64. The profile runs the steps one at a time, so its total (35.2 ms at 1.3K) is close to the real GPU time (36.6 ms, the `gpu` stage of the plain run). The MiB read per token come from the tensor sizes of the file (`tools/breakdown.py bytes`); the GB/s column is those bytes divided by the time. Fixed cache `--cache-mib 8192`. One run for each cell.

| Part | MiB read per token | 1.3K ms (GB/s) | 8K ms (GB/s) | 32K ms (GB/s) | 131K ms (GB/s) |
|---|---|---|---|---|---|
| deltanet matrices | 1035 | 10.95 (99) | 12.11 (90) | 12.06 (90) | 11.67 (93) |
| output head | 398 | 4.80 (87) | 5.06 (82) | 4.98 (84) | 4.89 (85) |
| experts gate+up | 283.5 | 4.44 (67) | 5.09 (58) | 4.94 (60) | 4.78 (62) |
| experts down | 181.4 | 2.97 (64) | 3.31 (57) | 3.42 (56) | 3.14 (61) |
| attention matrices | 304 | 3.05 (105) | 3.23 (99) | 3.09 (103) | 3.12 (102) |
| shared expert | 131 | 1.95 (70) | 2.50 (55) | 2.37 (58) | 2.34 (59) |
| router matrices+quant | 81 | 1.73 (49) | 1.84 (46) | 1.80 (47) | 1.77 (48) |
| attention scan |  | 1.14 | 2.72 | 7.69 | 27.64 |
| deltanet update |  | 1.52 | 1.59 | 1.64 | 1.55 |
| all other kinds (norms, route, combine, rope, elementwise) | | 2.64 | 2.86 | 2.84 | 2.81 |
| profile total (steps run one at a time) | 2427 | 35.2 (72) | 40.3 (63) | 44.8 (57) | 63.7 (40) |
| real time per token, plain run | | 41.5 | 44.8 | 50.5 | 70.7 |
| of which waiting for the SSD (stage `io`) | | 4.6 | 6.6 | 6.9 | 7.9 |

The second table is the same four contexts with an explicit `--mem-target-gib 12` (15 at 131K), run inside a 16 GiB (20 GiB at 131K) scope, next to the fixed cache. With an explicit target the governor starts at its full size, so there was no growth phase. The cache was smaller because the target counts the whole process: the peak RSS was 12.15 GiB, against 13.68 GiB with `--cache-mib 8192`, which leaves a cache of about 6.5 GiB (12.15 minus about 5.7 GiB of other memory) against 8 GiB. This is **not** the default governor of an interactive session (no target given, no scope limit); that was measured separately, see "The real default governor" below:

| Context | Cache | tok/s | ms per token | hit rate | read from SSD (65 tokens) | `io` ms per token | peak RSS GiB |
|---|---|---|---|---|---|---|---|
| 1314 | `--cache-mib 8192` | 24.09 | 41.5 | 98.6% | 0.39 GiB in 0.3 s | 4.6 | 13.68 |
| 1314 | `--mem-target-gib 12` | 21.03 | 47.6 | 96.1% | 1.12 GiB in 0.69 s | 10.66 | 12.15 |
| 8192 | `--cache-mib 8192` | 22.33 | 44.8 | 98.0% | 0.58 GiB in 0.43 s | 6.62 | 13.68 |
| 8192 | `--mem-target-gib 12` | 19.4 | 51.5 | 95.4% | 1.32 GiB in 0.83 s | 12.76 | 12.15 |
| 32768 | `--cache-mib 8192` | 19.82 | 50.5 | 97.9% | 0.6 GiB in 0.45 s | 6.92 | 13.68 |
| 32768 | `--mem-target-gib 12` | 17.73 | 56.4 | 95.4% | 1.33 GiB in 0.84 s | 12.93 | 12.15 |
| 131072 | `--cache-mib 8192` | 14.14 | 70.7 | 97.7% | 0.65 GiB in 0.51 s | 7.91 | 13.69 |
| 131072 | `--mem-target-gib 15` | 15.02 | 66.6 | 99.1% | 0.27 GiB in 0.26 s | 4.06 | 15.12 |

What the numbers say:

- The dense matrices run at the speed of the memory bus. The DeltaNet matrices (1,035 MiB per token, 31% of the token at 1.3K) read at 90 to 99 GB/s and the attention matrices at 99 to 105 GB/s, against a bus of about 100 GB/s. There is no room for a better dense kernel; only fewer bytes would help.
- The routed experts read at 56 to 67 GB/s (gate+up and down, 465 MiB per token, 21% of the token). The router matrices read at 46 to 49 GB/s (80 MiB for the 40 layers; `tools/breakdown.py bytes` says 81 MiB because it also counts the router of the MTP head, which a normal decode does not read; 5%). The shared expert reads at 55 to 70 GB/s. These are the only parts clearly below the bus.
- The attention scan is the part that grows with the context: 1.1, 2.7, 7.7 and 27.6 ms at 1.3K, 8K, 32K and 131K. At 131K it is 43% of the profile. It is bound by memory too: about 2.5 GB of KV cache is read per token at 131K, which is about 90 GB/s.
- Waiting for the SSD (`io`) is 4.6 to 7.9 ms of the 41 to 71 ms of a real token with the fixed cache, 11% at 1.3K (0.39 GiB read for 65 tokens, a hit rate of 98.6%).
- With an explicit target of 12 GiB (16 GiB scope; a cache of about 6.5 GiB, because the target counts the whole process), generation after a short warm-up is 13% slower at 1.3K (21.0 against 24.1 tok/s), 13% at 8K and 11% at 32K, because the cache is smaller (peak RSS 12.15 against 13.68 GiB), the hit rate falls from 98% to 95 or 96%, and `io` doubles to 10.7 to 12.9 ms per token. At 131K the target is 15 GiB and the governor is 6% faster (15.0 against 14.1 tok/s, hit rate 99.1%). The earlier finding that the governor costs nothing (see above) compared caches of the same size (14 GiB against `--cache-mib 8704`). The gap here comes from the smaller cache that the target leaves (about 6.5 GiB against 8 GiB), not from the governor as such; the measurement of the real default is below.
- The profile total per token is 35 ms of GPU work at 1.3K. The real token is 41.5 ms: the remaining 6 ms are the waits for the SSD (4.6 ms) and the pool and handoffs.

### The real default governor

The default of an interactive session (`-i`, test path, `tools/sweep_mem.py` mode `gov`): no `--mem-target-gib`, no `--cache-mib`, the governor's budget starts at 8192 MiB, the size of the fixed cache (the cache itself is loaded from the idle floor up to that budget at the start), and grows while the system is calm. It ran in a 28 GiB scope, so nothing capped the target (24 GiB), with `tools/memwatch.py` stopping at 3 GiB of MemAvailable (it never fired). The first prompt was sent 90 s after the interface was ready. That wait grew nothing and shortened nothing. The governor grows only at its ticks, which run between the layers of a forward pass. It also runs at the regrow cap (at the start and after an idle release) and, with background growth off, at model load, but those calls can shrink the budget and, with the default idle release (300 s), never grow it; with `--idle-release` below 60 s one 5% step is possible. The loading of the cache at the start asks the governor for its budget, which sets its last tick (`src/main.c:662`, `src/governor.c:79`). The first forward pass came more than 60 s later, so `TICK_GAP` restarted the 30 s wait without pressure (`src/governor.c:78`). Growth by 5% every 5 s therefore began about 30 s into the turns, during the forward passes of the eight turns; the cache was not the same size in every turn. Against `--cache-mib 8192` with the same 90 s, 2 alternating pairs, AC power, PL1 35 W, load 1.86 to 1.96 at the start, MemAvailable 26.7 GiB at the start, 3 December 2026, the tree on top of e198487. Eight turns, greedy, the answers have the same ids hash in all four runs (`5b389355`). Raw records in `docs/roadmap/epic-evidence/E5/8/round-2/default/`.

| Mode (repetition 1 / 2) | Turn 2: prefill of a 1,441-token prompt, tok/s | Turn 2: generation at 3.1K of context, tok/s | Turn 3: prefill of a 9,532-token prompt, tok/s | Turn 3: generation at 12.8K of context, tok/s | Peak locked MiB | MemAvailable minimum GiB |
|---|---|---|---|---|---|---|
| default governor | 774.7 / 778.9 | 20.8 / 20.7 | 649.3 / 654.2 | 19.9 / 19.8 | 15,320 | 10.1 / 10.2 |
| `--cache-mib 8192` | 818.8 / 818.8 | 20.5 / 20.5 | 677.5 / 677.0 | 18.7 / 18.7 | 11,470 | 14.0 / 13.7 |

- The size the cache reached: not printed by the program. The peak locked memory was 15,320 MiB against 11,470 MiB with the 8192 MiB cache, so the cache was about 8192 + 3,850 = about 12.0 GiB (inferred from the difference of the two peaks, with the same other memory).
- Generation: +1% in turn 2, at 3.1K of context (inside the noise rule), and +6% in turn 3, at 12.8K of context (19.85 against 18.7). Prefill: -5% for the 1,441-token prompt and -4% for the 9,532-token prompt (inside the 15% noise rule, but the same sign in both pairs). Turns 4 to 8 (short turns) gave 17.4 to 22.9 tok/s with the governor and 15.0 to 18.5 with the fixed cache; the reason was not investigated.
- The cost is memory: the governor used 3.9 GiB more and the desktop kept 10 GiB free instead of 14.
- These interactive speeds (20.8 tok/s after 1.3K) are below the 24 tok/s of the benchmark runs above; the difference was not investigated (the sessions use the chat template and the interface loop).

### One prefill batch

The prompt batch of a warm prompt (the cache is full before the timing, so there are no misses in the prompt). One run each; `SLUICE_GPU_TIMING=1` gives the CPU side.

| Prompt | Cache | tok/s | handoffs s | wait for the GPU s | prefetch waits s (inside the handoffs) | run s | Largest kinds in the GPU profile (both batches) |
|---|---|---|---|---|---|---|---|
| long 1314 | fixed | 795.26 | 0.146 | 1.413 | 0.145 | 1.659 | deltanet matrices 25%, experts gate+up 17%, experts down 12%, output head 8% |
| long 1314 | gov | 693.6 | 0.393 | 1.393 | 0.391 | 1.892 | deltanet matrices 25%, experts gate+up 18%, experts down 12%, output head 8% |
| real8k 8192 | fixed | 784.12 | 0.027 | 2.768 | 0.025 | 2.906 | experts gate+up 19%, deltanet matrices 17%, attention scan 17%, experts down 14% |
| real8k 8192 | gov | 788.79 | 0.04 | 2.598 | 0.038 | 2.743 | experts gate+up 19%, deltanet matrices 17%, attention scan 16%, experts down 14% |

- A warm prefill is bound by the GPU: the CPU waits 1.4 s of 1.66 s (1,314 tokens) and 2.8 s of 2.9 s (8K) for it. The CPU enqueue time is 4 to 8 ms. The GPU profile shows the same kinds as in generation, with the routed experts at 29 to 33% (their reads are shared by all tokens of the batch) and the attention scan at 17% for the 8K prompt.
- With an explicit target of 12 GiB (16 GiB scope, a cache of about 6.5 GiB), the 1,314-token prompt is 13% slower (694 against 795 tok/s): the handoffs are 0.39 s against 0.15 s, all of it waiting for the prefetch. The 8K prompt is the same (789 against 784 tok/s). The prefetch waits are the part that merged reads or a repacked file could shorten: about 0.25 s of 1.9 s.

### Thread placement

The same prompts, `--cache-mib 8192`, `-c 16384`, 65 tokens generated on the GPU and 17 on `--cpu`, one run each, with `taskset` on the cores shown. The pool pins worker i to cpu i, so `-t 4` alone is the same as the P-cores. The energy counter of the package (`energy_uj`) can be read by root only, so there are **no watts** in this table; `tools/thread_probe.py` recorded the limit that applied (PL1 30 W on both zones for the GPU runs, 20 to 30 W in some `--cpu` runs), the GPU clock and the package temperature instead, in `threads/*.json`.

| Path | Cores, threads | Prefill 1.3K tok/s | Generation after 1.3K tok/s | Prefill 8K tok/s | Generation after 8K tok/s |
|---|---|---|---|---|---|
| GPU, all 8 (4 P + 4 E) | `-t 8` | 809.24 | 24.48 | 850.0 | 24.16 |
| GPU, P-cores only (cpu0-3) | `-t 4` | 809.83 | 24.31 | 854.67 | 23.9 |
| GPU, E-cores only (cpu4-7) | `-t 4` | 793.93 | 22.98 | 795.93 | 22.63 |
| `--cpu`, all 8 (4 P + 4 E) | `-t 8` | 49.37 | 13.9 | 39.49 | 12.55 |
| `--cpu`, P-cores only (cpu0-3) | `-t 4` | 39.42 | 13.85 | 36.32 | 12.62 |
| `--cpu`, E-cores only (cpu4-7) | `-t 4` | 41.05 | 13.93 | 34.35 | 12.8 |

- On the GPU path, four threads on the P-cores are as fast as eight (809.8 against 809.2 tok/s prefill at 1.3K, 24.3 against 24.5 tok/s generation, 855 against 850 at 8K, 23.9 against 24.2), all inside the noise rule. The E-cores alone are 6% slower in generation and 2 to 6% in prefill. The GPU clock was about the same (1.4 to 1.7 GHz average).
- On the CPU path, eight threads are the fastest in prefill (49.4 tok/s at 1.3K against 39.4 on the P-cores and 41.1 on the E-cores; 39.5 against 36.3 and 34.4 at 8K). Generation is bound by memory and is the same (12.6 to 13.9 tok/s).
- Proposal: keep `-t 8` for `--cpu`. For the GPU path, `-t 4` (P-cores) gives the same speed with half the threads; whether it saves power is **not known**, because the package power needs root. If the user wants it, run `tools/thread_probe.py` again with a root-readable `energy_uj` (or a power meter) and compare watts per token. The change would be the default thread count of the GPU path in `profiles/qwen35moe.profile` (or in the setting layers), with a test that the pool pins workers to cpu0-3.

### Desktop responsiveness (PSI)

`/proc/pressure` of memory, cpu and io was sampled during a scripted `-i` session (the test path): load, a first prompt of 1.5K tokens, three more turns, the idle release (`--idle-release 4`), and a regrow with a last turn. Same prompts, `--cache-mib 8192`, the current tree against the build before E5.5 (60081c3) and the build before E5.4 (21158e0), alternating, 2 repetitions (the numbers are the mean, the two runs in brackets). The loads at the start were 1.82 to 1.98. The total stall time of "some" (and "full" for io) in each phase, in milliseconds:

| Build | Phase | Seconds | memory some ms | cpu some ms | io some ms | io full ms |
|---|---|---|---|---|---|---|
| current (e198487 tree) | load | 0.8 | 0 (0-0) | 6 (7-4) | 0 (1-0) | 0 (1-0) |
| current (e198487 tree) | first prompt | 8.8 | 0 (0-0) | 106 (116-95) | 3842 (3853-3831) | 3071 (3053-3090) |
| current (e198487 tree) | turns 2-4 | 28.4 | 0 (0-0) | 309 (323-294) | 8941 (9000-8883) | 6660 (6626-6693) |
| current (e198487 tree) | idle | 8.6 | 0 (0-0) | 58 (60-57) | 15 (10-20) | 14 (10-18) |
| current (e198487 tree) | regrow and last turn | 7.1 | 0 (0-0) | 130 (144-117) | 1747 (1732-1762) | 1485 (1460-1510) |
| before E5.5 (60081c3) | load | 0.8 | 0 (0-0) | 4 (5-3) | 1 (3-0) | 1 (3-0) |
| before E5.5 (60081c3) | first prompt | 8.8 | 0 (0-0) | 93 (89-97) | 3828 (3842-3814) | 3063 (3059-3066) |
| before E5.5 (60081c3) | turns 2-4 | 28.3 | 0 (0-0) | 311 (324-298) | 9026 (9222-8830) | 6708 (6798-6618) |
| before E5.5 (60081c3) | idle | 8.6 | 0 (0-0) | 63 (63-63) | 6 (5-6) | 6 (5-6) |
| before E5.5 (60081c3) | regrow and last turn | 7.0 | 0 (0-0) | 105 (108-103) | 1759 (1737-1782) | 1506 (1485-1527) |
| before E5.4 (21158e0) | load | 2.3 | 151 (301-0) | 19 (25-12) | 2 (3-0) | 1 (3-0) |
| before E5.4 (21158e0) | first prompt | 7.7 | 0 (0-0) | 74 (75-73) | 3837 (3819-3854) | 3129 (3119-3138) |
| before E5.4 (21158e0) | turns 2-4 | 28.1 | 3 (6-0) | 285 (288-282) | 8832 (8800-8865) | 6799 (6775-6822) |
| before E5.4 (21158e0) | idle | 8.2 | 0 (0-0) | 25 (26-24) | 2 (4-1) | 2 (4-1) |
| before E5.4 (21158e0) | regrow and last turn | 6.4 | 0 (0-0) | 104 (104-105) | 1769 (1764-1773) | 1527 (1521-1533) |

- No build causes memory pressure: the stall is 0 ms in every phase (one run of 21158e0 had 301 ms during the load, once). CPU pressure is small (below 0.4 s in a 28 s phase of 3 turns). The I/O pressure is the same in all three builds: about 3.8 s in the 8.8 s of the first prompt and 8.9 s in the 28 s of turns 2 to 4, the expert reads from the SSD. After the idle release there is none.
- MemAvailable was 22.8 to 23.2 GiB at the start of each session and fell to 11.2 to 11.7 GiB at the lowest (`psi/*.memwatch`), in all three builds. With that much free memory, the costs of memory compaction and of huge pages (they appear when free memory is low or fragmented) cannot show in these runs. They say nothing about the observations of the user at low free memory.
- This test uses a fixed cache for all builds, so it does not show what the governor of E5.5 changes with a desktop that needs memory. It shows that the new work did not add pressure of its own. The memory pressure of a desktop that competes for memory was not measured.

### Ranked candidates

None of these is implemented. Gains are for the generation at 1.3K unless said, from the tables above.

1. **Attention scan at long context (8-bit KV cache, E6).** At 131K the scan is 27.6 ms of 63.7 ms (profile), reading about 2.5 GB at about 90 GB/s. Halving the bytes saves about 13.8 ms (22% of the profile, 14.14 to about 17.6 tok/s if the scan stays bound by memory). At 32K: 3.8 ms (8%). At 1.3K: 0.6 ms (1.6%). The limit is the bus, and the accuracy of an 8-bit cache.
2. **Cache size under the governor** (dropped). The slower generation of the explicit 12 GiB target (21.0 against 24.1 tok/s at 1.3K) came from its smaller cache (about 6.5 GiB against 8 GiB), not from a growth phase: the default governor starts at 8192 MiB, the same as the fixed cache, so a first prompt that comes at once pays no early-growth cost. The real default is not slower than `--cache-mib 8192` (see "The real default governor"). No gain remains here.
3. **Routed-expert kernels up to the bus rate.** Gate+up and down read 465 MiB per token in 7.4 ms (64 GB/s). At 95 GB/s that would be 5.1 ms, a saving of 2.3 ms (5.5% of 41.5 ms; 24.1 to about 25.5 tok/s). The limit: the expert reads are 8 per layer with different addresses (gather), so the 95 GB/s of the dense matrices may not be reachable.
4. **Merged prefill reads or expert repacking on disk (one read per expert).** The governed prompt of 1,314 tokens waits 0.39 s for the prefetch of a 1.89 s run (21%). The part that is above the fixed cache is 0.25 s (13% of the prefill). Repacking helps the same waits in generation (`io` 4.6 to 10.7 ms per token) only if the cost of a miss falls; the NVMe delivered 0.39 GiB in 0.3 s (1.3 GB/s) for 65 tokens, so the time per miss is mostly latency, not bandwidth. The gain is uncertain; measure the read count and size per miss first.
5. **Router matrices.** 80 MiB per token in 1.73 ms (49 GB/s). At 95 GB/s: 0.9 ms, a saving of 0.8 ms (2%). A small gain and a small change (these are small matrices with few rows, so the launch may dominate).
6. **Output head** (4.8 ms, 87 GB/s) and **dense matrices** (90 to 105 GB/s) are at the bus rate: no kernel gain. A smaller head (a cut of the vocabulary to the tokens that can occur) would save bytes, but it changes the output: not proposed.
7. **A drafting policy by content type** was not measured in this step (all runs used `--draft-max 0`). Every accepted draft token saves one read of the 2,427 MiB per token, but the saving depends on the acceptance of code against prose, which E5.8 did not test.
8. **Thread count on the GPU path:** no speed gain (see the thread table); a possible power saving is not known without root.


## Qwen3.6-35B-A3B: speculative expert prefetch in generation (E5.9, offline)

Question: while layer L runs in a generated token, can the program guess the experts of layer L+1 and start reading the missing ones from the SSD, so that a miss waits less after the routing? Nothing was built in the program except test hooks. The result is a measured **no** (decision below).

**What was recorded.** On the CPU path (the hooks need the hidden state, which stays on the GPU in the GPU path), 2 and 3 December 2026, the tree on top of commit 1c009d5: the 9-turn mixed session of E5.6 (888 one-token decodes), a code prompt and a prose prompt (300 tokens each, from an empty cache), and the 1,314-token and 8K prompts after the warm-up of E5.8 (`--warm-tokens`, 128 tokens each). Per decode, per layer: the true top-8 (`SLUICE_TEST_TRACE_EXPERTS` or `--dump-experts`, with `SLUICE_TEST_TRACE_MARKS`; `SLUICE_TEST_TRACE_WARM` adds the warm-up decodes), and the 16 best experts of two guesses: `SLUICE_TEST_ROUTE_PRED` (the router of layer L+1 applied to the output of layer L: guess a) and `SLUICE_TEST_ROUTE_PRED_POST` (the router of layer L+1 applied to the input of the router of layer L: guess d, ready at the routing of layer L, before its experts run, so it needs no extra wait of the CPU for the GPU). Guess b is the picks of the previous token at the same layer, and c is a and b taken in turn. `tools/spec_pred.py` computes the numbers; the raw records and tables are in `docs/roadmap/epic-evidence/E5/9/round-1/` (`rec/`, `spec_pred.md` with the per-layer recall). The CPU path picks its experts like the GPU path up to float noise, but the greedy text differs, so the miss rates differ from the GPU runs of E5.8.

**Precision and recall of the true top-8** (layers 1 to 39, one-token decodes; precision is the share of the guessed experts that were picked, recall the share of the picked experts that were guessed):

| Predictor | Guesses per layer | session: precision / recall | code: precision / recall | prose: precision / recall | long-warm: precision / recall | real8k-warm: precision / recall |
|---|---|---|---|---|---|---|
| a8 (a: router of L+1 on the output of layer L) | 8 | 83.9% / 83.9% | 82.3% / 82.3% | 86.9% / 86.9% | 85.2% / 85.2% | 75.1% / 75.1% |
| a12 (a) | 12 | 62.6% / 93.9% | 61.6% / 92.4% | 64.0% / 96.0% | 63.2% / 94.9% | 57.3% / 85.9% |
| a16 (a) | 16 | 48.3% / 96.7% | 47.8% / 95.6% | 49.0% / 97.9% | 48.6% / 97.3% | 45.4% / 90.8% |
| d8 (d: router of L+1 on the router input of layer L) | 8 | 81.0% / 81.0% | 78.1% / 78.1% | 84.6% / 84.6% | 82.9% / 82.9% | 70.8% / 70.8% |
| d12 (d) | 12 | 61.2% / 91.7% | 59.4% / 89.1% | 63.2% / 94.8% | 62.1% / 93.1% | 54.6% / 81.9% |
| d16 (d) | 16 | 47.6% / 95.2% | 46.6% / 93.2% | 48.6% / 97.1% | 48.1% / 96.2% | 43.7% / 87.4% |
| b (b: picks of the previous token) | 8 | 40.5% / 40.5% | 39.9% / 39.9% | 47.0% / 47.0% | 41.6% / 41.6% | 31.4% / 31.4% |
| c8 (c: a and b together) | 8 | 67.3% / 67.3% | 67.0% / 67.0% | 71.0% / 71.0% | 68.2% / 68.2% | 59.8% / 59.8% |
| c12 (c) | 12 | 57.1% / 85.6% | 56.0% / 84.1% | 59.8% / 89.7% | 57.9% / 86.9% | 50.4% / 75.7% |
| c16 (c) | 16 | 47.0% / 93.9% | 46.2% / 92.5% | 48.3% / 96.5% | 47.5% / 95.0% | 42.6% / 85.1% |

- Guess a finds 84% of the true top-8 with 8 guesses per layer and 97% with 16. Guess d (no extra sync) is 3 to 4 points lower. The previous token's picks (b) find only 31 to 47%. Combining them (c) is worse than a alone at the same size.
- The per-layer recall of a (8 guesses) is in `spec_pred.md`.

**Cache replay.** The cache policy of `tools/sim_hot.py` (validated in E5.6: 94.25% against 94.7% real decode hit) with the guesses loaded before each layer's routing into the coldest slots (the next victims, never a pinned slot), one-token decodes only. Per token at 8192 MiB: the session has 13.5 misses without a guess and 4.1 with guess a8 (guess d8: 5.3); the misses that the guess covered are 9.4 (d8: 8.2); the wasted reads (loaded and not used) are 7.6 (d8: 7.7) per token, which raises the bytes read from 16,856 to 26,463 MiB in the 888 tokens (+57%); experts that the guess evicted and that were missed later: 1.3 per token. With 12 guesses the reads triple (52,880 MiB). Full tables for 4096, 8192 and 14336 MiB: `spec_pred.md`.

**Time model** (inputs from E5.8). A layer visit with m reads waits `0.8 ms + m x 0.34 ms` (0.34 ms is one expert of 1.45 MiB at the 4.5 GB/s of reads of 1.17 MiB and more, `docs/results.md` E5.6; the 0.8 ms start is chosen so that one miss costs 1.1 ms, the E5.8 figure of 4.6 ms of `io` for 4.2 misses per token). Guesses start 0.75 ms (d: the experts of layer L, 0.25 ms, plus the attention or DeltaNet, post norm, router and route of layer L+1, 0.5 ms) or 0.5 ms (a: the same without the experts) before the routing, and share the SSD bandwidth with the reads that the routing still asks for. The guess has a cost: the post norm, the router matrices and the route kernel of the next layer, 2.7 ms per token for 39 layers (E5.8: 0.50 + 1.73 + 0.52 ms for 40 layers). Net gain in percent of a 41.5 ms token (E5.8 fixed cache at 1.3K), for guess d8 with 8 guesses (d12: 12 guesses). A gate T means that the guess is made only after a token that missed at least T experts, so it costs nothing in a warm cache:

| Trace | Cache | Misses/token without a guess | d8, every token (T=0) | d8, gate T=4 | d8, gate T=8 | d12, gate T=8 |
|---|---|---|---|---|---|---|
| session | 8192 MiB | 13.46 | 3.0% | 2.7% | 2.1% | 0.8% |
| session | 14336 MiB | 0.73 | -5.7% | -0.0% | 0.0% | 0.1% |
| code | 8192 MiB | 15.76 | 6.0% | 5.9% | 4.9% | 5.6% |
| code | 14336 MiB | 13.52 | 6.7% | 6.9% | 5.8% | 9.3% |
| prose | 8192 MiB | 10.10 | 2.8% | 4.1% | 4.0% | 4.5% |
| prose | 14336 MiB | 10.02 | 3.6% | 5.0% | 4.3% | 5.9% |
| long-warm | 8192 MiB | 1.01 | -5.6% | -0.3% | -0.0% | -0.0% |
| long-warm | 14336 MiB | 0.00 | -6.5% | 0.0% | 0.0% | 0.0% |
| real8k-warm | 8192 MiB | 2.65 | -5.2% | -1.2% | -0.2% | -0.2% |
| real8k-warm | 14336 MiB | 0.00 | -6.5% | 0.0% | 0.0% | 0.0% |

- At 8192 MiB, on the mixed session, the best case is +3.0% and only if every token makes the guess; then the warm runs lose 5.2 to 5.6%, and at 14336 MiB the session loses 5.7% (at 12288 MiB, the cache that the default governor reached in E5.8, it loses 4.4%, and the warm runs lose 5.9 and 6.0%; round 2 table below). With the gate that removes these losses (T = 8), the session gains 2.1% (T = 4: 2.7% and the 8K warm run loses 1.2%). With 12 guesses the session gains 0.8 to 1.2% (the extra reads fill the SSD).
- The one-shot code and prose runs gain 4 to 9% with the gate, at every cache size. They start from an empty cache: 10 to 16 misses per token, the same as the first answer after a launch or a topic change without the hot-list preload of E5.6 (which this replay does not model). They are the only cases where the guess pays.
- The warm runs (1,314 and 8K tokens after the E5.8 warm-up) have 0 to 2.7 misses per token on the CPU path; there is nothing to hide, and without the gate the guess costs 5 to 6.5%.
- Sensitivity: if the guess cost 1.0 ms per token instead of 2.7 (a fused, cheaper kernel), the session gains 3.9% (T = 8) to 7.1% (every token) at 8192 MiB, and the warm runs lose 0 to 1.5%. The result depends on the cost of the guess more than on the precision. With a start of 0.5 or 1.1 ms instead of 0.8 ms for a read, the numbers do not change by more than 0.1 point. A window of 0.4 ms instead of 0.75 ms (an extra wait of the CPU for the GPU) would lower the gain further.
- Not modelled: queueing of the true reads behind unfinished guess reads on the real SSD beyond the bandwidth term above, the CPU time of the reader threads, and the extra GPU to CPU copy of the guess.

**Round-1 reading of the gate (superseded by the decision below).** With the assumed cost of 2.7 ms per token the gate of the plan (at least 3% generation speed at the 8 GiB cache or at the governor's default size, with no loss above 1% in any measured case) was not passed: at 8192 MiB no setting reached 3% on the session without a loss above 1% on the warm runs (+3.0% with losses of 5.2 to 5.6% in warm runs, or +2.1% without loss), and at the governor's cache (about 12 GiB) the session lost 4.4% if every token guessed. Round 2 replaced the assumed cost with measurements; the decision of E5.9 is the one under "Round 2" below.

**Round 2: the cost of the guess, measured (E5.9).** The 2.7 ms of the first round was an assumption (GPU kernels for the post norm, router and route of the next layer). Three cheaper designs were looked at, with micro-benchmarks that are not a feature (`tools/sycl/spec_bench.cpp`, `tools/router_dump.py`; raw output in `docs/roadmap/epic-evidence/E5/9/round-2/bench/`, AC power, PL1 35 W (MSR) and 30 W (MMIO), load 1.97):

- **The router on the CPU.** The router of one layer is F32 2048 x 256 (2 MiB, the real type and size of the GGUF; 80 MiB for 40 layers). The guess (norm of 2048 values, 256 dot products, top-8) on a hidden state that a GPU kernel has just written into USM host memory takes **96 us per layer on an E-core** (p99 112 us; 3.9 ms for the 40 layers of a token) and 76 us on a P-core (p99 89 us; 3.0 to 3.2 ms per token). It is the same back to back and paced at one layer per 0.9 ms.
- **A flag that a GPU kernel writes and an E-core polls: not usable.** Measured with a persistent kernel that passes a counter back and forth (the CPU writes, the kernel sees it and writes another word, the CPU sees it): the round trip is a median of 5.4 ms (p90 23.3 ms, p99 24.5 ms), and the loads of the kernel did not reliably see the CPU's write at all (an atomic fetch_or never did, and a compare_exchange load worked in one of three runs). One direction alone (GPU to CPU): a kernel that stores a counter every 1.2 ms was seen in lumps of about ten values (238 of 2,000 values were seen one by one; the median excess delay over the fastest value was 8 ms), and 3,000 short kernels with one store each, submitted back to back, were seen as 69 lumps with 4.7 ms (median) to 24.6 ms (p99) between them. The values appear in lumps; why is **not resolved**. Two explanations fit these runs and none was tested: the stores wait in the GPU's cache and are written back only periodically or at the end of a batch of commands, or the runtime submits the kernels in batches so that the later kernels have not yet run when the CPU polls. A test would need a shared clock or the kernel's own timestamps. There is no shared clock, so the absolute delay is not measured; it is in the milliseconds, against a window of 0.75 ms. The CPU can instead use the wait that exists already: after the `sk_wait` of a layer's routing the CPU has the hidden state (`sa`) and the routing ids, and it is idle while the GPU runs part B and the next layer's part A (about 0.9 ms per layer). It computes the guess then, without a flag and without GPU work. This is the design called "CPU after the handoff" below; it was not built, so its fit into the real loop is estimated (96 us of a 0.9 ms wait), not measured.
- **Power.** A thread that polls a word on cpu7 during a GPU generation (1,314-token prompt warm, 128 tokens, `-t 4` on cpu0-3, `--cache-mib 8192`, two alternating pairs) changed nothing that can be read without root: effective PL1 30 W in all four runs, GPU clock 1,523 and 1,602 MHz without it and 1,643 and 1,574 MHz with it, generation 23.56 and 23.61 against 23.61 and 23.43 tok/s, E-cores 12% busy against 35%. `energy_uj` is root-only, so there are no watts. (A first pair where the poller outlived the program gave a lower average clock because the sampling window then included an idle GPU; it is kept apart in `power/first-poll-outlived/`.)
- **The router fused into the routing kernel (no kernel change, an estimate).** The router matrices are 80 MiB per token. At the dense rates of E5.8 (87 to 99 GB/s) that is 0.86 to 0.98 ms per token; at the 49 GB/s that the router matrices reach today it is 1.7 ms (the E5.8 figure of 1.73 ms). So the cost of a fused guess is 1.0 to 1.7 ms per token, if the norm and top-k are free.

Net gain of the guess d8 (8 guesses, the router of layer L+1 on the router input of layer L) at each cost, in percent of a 41.5 ms token, `tools/spec_pred.py` with the same recordings (the one-shot code and prose runs start from an empty cache; "gate T=8": the guess is made only after a token that missed at least 8 experts). The cache of 12,288 MiB is the size that the default governor reached in E5.8:

| Design (GPU cost per token, start before the routing) | Session 8192 MiB | Session 12288 MiB | Warm runs 8192 MiB | Warm runs 12288 MiB | Code and prose, one shot |
|---|---|---|---|---|---|
| GPU kernels, 2.7 ms (round 1), 0.75 ms | 3.0% (T=8: 2.1%) | -4.4% (T=8: 0.0%) | -5.6 and -5.2% (T=8: 0.0, -0.2%) | -5.9 and -6.0% (T=8: 0.0%) | 6.0 and 2.8% (T=8: 4.9 and 4.0%) |
| fused, 1.7 ms, 0.75 ms | 5.4% (3.1%) | -2.0% (0.1%) | -3.2 and -2.8% (0.0, -0.1%) | -3.5 and -3.6% (0.0%) | 8 and 5% (T=8: 6.1 and 4.6% at 8192 MiB) |
| fused, 1.0 ms, 0.75 ms | 7.1% (3.9%) | -0.3% (0.1%) | -1.5 and -1.1% (0.0%) | -1.8 and -1.9% (0.0%) | 10 and 7% (T=8: 6.9 and 5.0%) |
| CPU after the handoff, 0 ms (96 us on the CPU), 0.65 ms | 8.2% (4.3%) | 1.9% (0.2%) | 0.8 and 1.1% (0.0%) | 0.5 and 0.5% (0.0%) | 11 and 8% (T=8: 7.1 and 4.9%) |
| E-core and a GPU-written flag | not usable: the flag is seen after milliseconds, a window of 0.75 ms or less is gone | | | | |

(The full tables, with 14,336 MiB, the gates T = 0 to 16 and 12 guesses, are `round-2/replay/*.md`.)

**Decision, as the lead states it.** The default configuration is the governor, whose cache reached about 12 GiB here (the 12288 MiB column). There the best design in the table, the CPU after the handoff, gives +1.9% on the mixed session if every token guesses and +0.2% with the gate, and 0.5% on both warm runs (the 1,314-token and the 8K prompt); the fused rows give -2.0% and -0.3% on the session and -1.8 to -3.6% on the warm runs unless gated. On the mixed session the guess helps by about 3 to 8% only at a non-default fixed cache of 8192 MiB. On cold phases (the first answer after a start or a change of topic, the one-shot code and prose runs) it helps at every cache size, 12288 MiB included (5 to 12% with the CPU design), but those phases are a small share of a session and the hot-list preload of E5.6 is not modelled here. That is borderline at best. So the guess is **not built in E5**, and this holds for every row of the table, the optimistic one included.

**Starting point for the Qwen3.8 revisit (models epic M2), as a range.** The cost of the guess per token is between two bounds, and neither is measured in a running program. The optimistic bound is the guess on the CPU after the existing handoff: 0 ms on the GPU is a **lower bound**, not a measurement. It leaves out that the CPU reads about 80 MiB of router matrices per token over the bus that the GPU also uses (about 2 GB/s at 24 tokens/s), and the micro-benchmark ran with the GPU idle, so the 96 us per layer may be longer, and the GPU may be slowed a little, in a real generation. The other bound is the fused router at 1.0 to 1.7 ms per token (the rows "fused, 1.0 ms" and "fused, 1.7 ms"); it is just as plausible. A revisit has to measure the cost in a running program before it can choose between them. Where misses are common (Qwen3.8), the gain at the 12288 MiB cache moves with that cost, and the decision not to build in E5 does not depend on it.

The hooks stay as test hooks ([testing](../../dev/testing.md)): `SLUICE_TEST_ROUTE_PRED`, `SLUICE_TEST_ROUTE_PRED_POST` (CPU path, one-token decodes; one branch per layer visit when unset) and `SLUICE_TEST_TRACE_WARM`; the test `route_pred` checks them, and `tools/spec_pred.py` is described in [tools](../../dev/tools.md).

## Qwen3.6-35B-A3B: routed-expert decode kernels and the thread default (E5.10)

Measured on 3 and 4 December 2026, the tree on top of commit 4fdd589, AC power, PL1 30 to 35 W, load below 2 at the start of every timing run. Raw records in `docs/roadmap/epic-evidence/E5/10/round-1/`. **No kernel was changed**: nothing tried made the decode's routed-expert kernels faster in a way that can be measured. The thread default of the GPU path is now 4.

**Where the experts lose speed.** The scout (`SYCL_CHECK_E510_SCOUT=1 build/test_sycl_kernels MODEL`, [testing](../../dev/testing.md)) times one decode's launches on copies of real slots: 8 members of 8 experts, the planar IQ3_S gate+up (one launch, 7.21 MB) and the IQ4_XS down (4.46 MB), each matrix its own allocation, one chain on the in-order queue. "Warm" repeats one layer; "cold" goes round 37 layers (about 430 MB between two uses of one layer's weights), as a generated token does.

| Kernel (bytes a launch) | Warm | Cold | Dense read kernel, same bytes, cold (F32 / Q8_0 `sk_mv`) |
|---|---|---|---|
| gate+up, planar IQ3_S (7.21 MB) | 83 us (87 GB/s) | 106 us (68 GB/s) | 71 us (101 GB/s) / 73 us (98 GB/s) |
| down, IQ4_XS (4.46 MB) | 46 us (96 GB/s) | 58 us (76 GB/s) | 46 us (96 GB/s) / 47 us (95 GB/s) |

What this shows (each point is a run in `scout*.err`):
- The size of the launch is **not** the cause: F32 and Q8_0 `sk_mv` read 1.8, 4.5, 7.2, 14, 29 and 115 MB per launch, a different slice each call, at 95 to 102 GB/s (Q8_0 at 1.8 MB: 80 GB/s). The same F32 kernel on memory from `sy_alloc_shared` (where the copies live) also reads 96 to 102 GB/s: the memory type is not the cause either.
- Scatter is not the cause: the experts' matrices as separate allocations, as one allocation a layer, and as one slab for all layers give the same 106 us and 58 us.
- Writing the tile, table and index lines on the CPU right before each launch (as the decode does), with or without flushing them from the CPU cache, changes nothing (108 / 59 us, 106 / 58, 104 / 58).
- The kernels have no register spills (128 GRF, JIT IGC dump with `tools/sycl/igc_summary.sh`).
- With more members a launch gets faster per byte (gate+up 4 members 64 GB/s, 8: 68, 16: 80; down 66, 77, 92 GB/s): a straight line through the points has 13 to 15 us at zero bytes, but the dense kernels have no such cost at the same sizes, so this is the expert kernels' own prologue and drain.
- A generic lane-strided kernel on the same IQ4_XS bytes (`sk_mv`, laid out as one matrix of the 8 down matrices) is slower: 55 GB/s. The sequential sum order of the experts (needed for the byte-identical output) is not what costs speed.
- Warm, the down kernel already runs at the cold read floor (46 us); cold it needs 12 us more. The gate+up kernel is 12 us above the read floor (71 us) even when warm, which is the ALU time of the IQ3_S decode, and cold adds 23 us more. So the kernels expose memory latency when the weights are cold: a sub-group loads, decodes, waits at a barrier, sums in sequence, and the next loads come only after the barrier. This reading is from these measurements; it was not confirmed by a change that removes the latency.

If the kernels reached the cold read floor, the gain would be (106 - 71) + (58 - 46) = 47 us a layer, 1.8 ms a token (4%), less than the 2.3 ms (5.5%) that E5.8 estimated from the in-situ rates (which are a little lower because the E5.8 profile runs every step alone).

**What was tried, and rejected** (kept as `kernels.cpp.experiment-*` in the evidence directory; the output stayed bit-identical wherever `check_y5d` was run, so only speed was in question):
- persistent work-groups (8 to 64 per tile, each looping over its row groups): no effect; with the prologue (tile, table, input rows) read once: gate+up 107.5 us to 99.6 and 101.8, and 106.8 when the final form was measured again, so about 3 us of noise around no gain;
- an L1 prefetch of the next row group, or of the whole current group: worse with 16 or 32 persistent work-groups a tile (gate+up 129 to 145 us, down 69 to 73) and no better with 0 or 64;
- the IQ3_S grid (512 words) in local memory: 105 us against 106;
- keeping the terms of a whole row and doing one serial sum at the end instead of one after every chunk of 16 sub-blocks (fewer barriers): slower (gate+up 126 to 137 us, down 61 to 97 with a larger local array);
- sub-groups of 32 lanes: slower (gate+up 119 us, down 97).

**Decision.** No kernel change in E5.10. The remaining gap is in the structure of the IQ decode kernels, not in a launch shape that a small change fixes. A step that wants it needs a different decode design (for example a layout that decodes with less arithmetic, or several chunks of one row in flight), measured with this scout before and after.

**The thread default.** When the GPU backend decodes, the default is 4 threads (cpu0-3, the P-cores; the pool pins worker i to cpu i); `--cpu` and a CPU-only build (where the default run falls back to the CPU: with 4 threads it was 15% slower in prefill and 4% in generation than with 8) get 8, and `-t` and the config key `threads` override both (`tests/test_threads_default.sh`). Paired runs on the same tree, `--cache-mib 8192`, 3 repetitions alternating, load 1.85 to 1.95 at the start, median (range):

| Condition | `-t 8` | 4 threads (default) |
|---|---|---|
| prefill 1,314 tokens, warm | 794.7 (794.4 to 796.4) tok/s | 797.6 (796.9 to 799.6) |
| generation after it | 23.70 (23.60 to 23.87) | 23.63 (23.63 to 23.65) |
| prefill real 8K, warm | 797.5 (796.8 to 797.6) | 799.6 (799.0 to 801.7) |
| generation after it | 22.79 (22.67 to 22.85) | 22.44 (22.30 to 22.68) |
| 32K context, generation | 19.21 (18.95 to 19.25) | 19.06 (18.40 to 19.11) |

Generation is 0.3% (1.3K), 1.5% (8K) and 0.8% (32K) lower with 4 threads and prefill 0.3% higher; all are inside the noise rule of 6% and 15%, but the 8K generation ranges only touch, so a loss of about 1% is possible. The interactive default governor (20 GiB scope, `tools/sweep_mem.py` modes `gov` and `gov_t8`, two alternating pairs, first prompt 90 s after ready) gives the same numbers with 4 and with 8 threads (generation 20.8 / 20.7 and 20.6 / 20.8 tok/s after 1.3K, 19.8 / 19.8 and 19.7 / 19.7 at 12.8K of context; prefill 9.5K 652 / 655 and 656 / 656 tok/s; same answers). Watts were not measured (`energy_uj` is root-only); E5.8 saw the same PL1 and GPU clock with either count.

**Many cache misses (round 2).** The decode's cache-miss reads run on the CPU pool, so with many misses 4 threads can be slower. One alternating pair of runs (`--cache-mib 2048`, 2 repetitions each, load 1.8 to 2.0 at the start, AC power; warm 1,442 and 8,320 tokens, 128 tokens generated; the hit rate in generation is 73.6% and 66.7%), `-t 8` against the default of 4:

| Condition | `-t 8` | 4 threads | Change | SSD read time in generation |
|---|---|---|---|---|
| generation after 1.3K | 10.22 tok/s (10.19, 10.25) | 9.60 (9.58, 9.61) | **-6.1%** | 7.20 s against 7.89 s |
| generation after 8K | 9.13 (9.13, 9.13) | 8.43 (8.41, 8.45) | **-7.7%** | 8.47 s against 9.58 s |
| prefill 1,314 tokens | 429.7 (429.3, 430.1) | 426.6 (424.7, 428.6) | -0.7% | |
| prefill real 8K | 634.0 (633.8, 634.1) | 633.3 (632.7, 633.8) | -0.1% | |

So with a small cache and many misses, 4 threads lose 6 to 8% of the generation speed (more than the 2% that the review set as the limit; the numbers are close to each other, so this is not noise). At `--cache-mib 8192` and with the governor the loss was 0.3 to 1.5% (above). The rule of the default (4 on the GPU path) was not changed in round 2; round 3 below removes the loss without changing it. Raw records: `docs/roadmap/epic-evidence/E5/10/round-2/pair/`.

**The cache-miss reads on all 8 cores (round 3).** User decision: the computation stays on the 4 P-cores and the cache-miss reads may also use the E-cores.
- What the miss path did: a single-token (decode) miss was read by `pool_run` on the compute pool: one synchronous `O_DIRECT` `pread` a task (3 a missing expert: gate, up, down) and, for the planar IQ3_S gate and up parts, the repack of the bytes on the same thread. So at most as many reads were in flight as the pool has threads (4 by default, 8 with `-t 8`), and the repack work had the same limit. Batch misses and prefetches already used the 32 reader threads of the cache (all online CPUs).
- The change (`src/expert_cache.c`): the decode's misses are queued to the reader threads like a batch's (up to 24 reads in flight, on any of the 8 CPUs, the repack on the reading thread); the pool is only the computation. The readers sleep on a condition variable when nothing is queued, so the E-cores stay idle without misses. `-t` means the computation threads only, and there is no setting for the reader cores. The governor, the background growth and the idle release do not touch this path; the preload (`model_preload`) and the other callers of `ec_acquire` with one token take it too, so their misses are also read on the reader threads (correct: the queue is empty before, and the call returns when its reads are done).
- Paired runs, alternating, 2 repetitions each, load 1.7 to 2.0 at the start, AC power, warm 1,442 and 8,320 tokens, 128 tokens generated, generation in tok/s (mean of the two; change against the behaviour of round 1, `-t 8` with the old code):

| Cache, condition | round 1: old code, `-t 8` | new code, `-t 8` | **new code, default (4 computation threads)** | round 2: old code, default (4) |
|---|---|---|---|---|
| 2048 MiB, 1.3K | 10.16 | 10.17 (+0.0%) | **10.18 (+0.1%)** | 9.54 (-6.2%) |
| 2048 MiB, 8K | 9.03 | 9.12 (+1.1%) | **9.16 (+1.5%)** | 8.36 (-7.4%) |
| 8192 MiB, 1.3K | 23.56 | 23.38 (-0.8%) | **23.37 (-0.8%)** | 23.41 (-0.7%) |
| 8192 MiB, 8K | 22.62 | 22.62 (-0.0%) | **22.57 (-0.2%)** | 22.56 (-0.3%) |

At 2048 MiB the default is within 0.1 to 1.5% of `-t 8` (better, in fact: the new path has more reads in flight than 8 pool threads had). At 8192 MiB the 1.3K figure is 0.8% below the round-1 run, and the same 0.8% below with `-t 8` on the new code and 0.7% with the old code, so it is not the miss path (the 8192 MiB runs have a hit rate of 98.9%); the two repetitions of the round-1 runs (23.63, 23.50) and of the others (23.31 to 23.45) do not overlap, so a difference of under 1% exists between those runs and these; it is not explained, and it is the same for the old and the new code. Prefill is unchanged (430 / 634 tok/s at 2048, 796 / 797 at 8192, within 1% in every pair; the old default at 2048 and 8K was 624).
- The E-cores without misses: runs at `--cache-mib 12288` (hit rate 99.7%, 256 tokens, `tools/thread_probe.py`): the E-cores (cpu4-7) were 9 to 10% busy with the new code and 9 to 10% with the old, the P-cores 34 to 35%, so the readers add nothing when idle (the 9 to 10% is the desktop; mutant `busy_wait` makes the test fail).
- The `--cpu` path (the reviewer's pair, a CPU-only build of the final tree against the same tree with the `expert_cache` of commit 4fdd589, `--cache-mib 2048`, 1,314-token prompt, 128 tokens, load 1.77 to 1.95, AC power): generation 9.35 and 9.31 tok/s against 9.10 and 9.09 (+2.5%), prefill 47.2 / 46.3 against 46.4 / 46.6 (the same), SSD time in generation 6.69 s against 7.06 to 7.08 s, outputs byte-identical (`docs/roadmap/epic-evidence/E5/10/review-2/review.json`). The executor did not measure it.
- Tests: `tests/test_miss_path.c` (ctest `miss_path`): the parts of a decode's misses are read on reader threads and none elsewhere, the readers may run on every online CPU, and the process uses under 60 ms of CPU time in 400 ms of idleness. Mutants, each failing it: the misses read on the calling thread, the readers confined to 4 CPUs, a busy-waiting reader. `threads_default` is unchanged. The golden outputs of one GPU run are identical to those of round 1 (84 files).
One thing was not explained in E5.10: in `SLUICE_GPU_PROFILE=1` runs (steps run one at a time) the "router matrices+quant" step took 4.9 ms a token with 4 threads against 1.9 ms with 8; the other steps were the same and a normal run was not slower. E5.11 measured it again and it did not reproduce (1.9 ms with either count, see "the router step of a decode" below), so it was a profile-mode artifact, not a property of the decode. (All steps of these profile runs, with 4 and with 8 threads, are about 13% slower than the E5.8 profile runs of 2 December, so E5.8's absolute numbers are not comparable with them.)

## Qwen3.6-35B-A3B: the router step of a decode (E5.11)

Measured on 4 December 2026 (the tree on top of commit ff25f99), AC power, PL1 35 W, load 1.88 at the start. Raw records in `docs/roadmap/epic-evidence/E5/11/round-1/`. **No kernel was changed: a measured "no".** The matrix-vector product of the router is within 0.17 ms a token of the speed of a plain read of the same bytes, below the 0.3 ms that this step needed to go on.

Where the router work runs: all on the GPU (`a_tail` in `src/sycl/gpu_sycl.cpp`): the router matrix-vector (F32 2048 x 256, 2 MiB a layer, 80 MiB for the 40 layers), the two quantizations of the post-normed hidden state (Q8_K for the routed experts, Q8_0 for the shared expert), the shared-expert gate (F32, one row) and `sk_route` (softmax, top 8). The CPU does nothing in this step; its handoff comes after it (and is counted with the experts' reads, not here). The scout (`SYCL_CHECK_E511_SCOUT=1 build/test_sycl_kernels MODEL`, [testing](../../dev/testing.md)) times each kernel and the five in sequence on the weights of the 40 layers, cold (layer after layer: 80 MiB of router matrices between two uses of one) and warm (one layer again and again), and a dense F32 `sk_mv` over the same number of bytes (a different slice of the output matrix each call):

| Kernel | Cold | Warm |
|---|---|---|
| router matrix-vector, F32, 2.10 MB | 26.0 us (81 GB/s) | 7.5 us |
| dense F32 `sk_mv`, the same bytes | 21.8 us (96 GB/s) | |
| quantization to Q8_K / to Q8_0 (2048 values) | 2.4 / 2.3 us | 2.4 / 2.3 |
| shared-expert gate, F32, one row | 3.5 us | 3.2 |
| `sk_route` | 8.2 us | 8.2 |
| the five in sequence (one layer's step) | 43.0 us | 25 to 27 |

Per token (40 layers): the router matrix-vector 1.04 ms against 0.87 ms for a plain read at 96 GB/s, a gap of **0.17 ms** (0.4% of a token; both sides are `sk_mv`-class F32 products over 2 MiB slices cycled 40 deep, the dense side reads bytes of the Q6_K output matrix as F32, which costs the same to read). The five kernels together take 1.72 ms in the scout (they run back to back, and the sequence takes the sum of its parts: each kernel pays its own start). That does not equal either profile figure: the profile splits the five kernels into two steps, "router matrices+quant" (the router product, the two quantizations and the shared-expert gate; 1.73 ms in E5.8, 1.83 to 1.95 ms in the profile runs of this step) and "route" (`sk_route`; 0.52 ms in E5.8, 0.55 to 0.66 ms here), which add up to about 2.4 to 2.6 ms in this step's profile runs (2.25 ms in E5.8) because the profile waits for the GPU after every step; the scout's own sum of the same four kernels without `sk_route` is 1.37 ms, 0.5 to 0.6 ms below the profile's step. The rest of the 1.72 ms, about 0.85 ms (1.72 - 0.87), is the router product's gap (1.04 - 0.87 = 0.17 ms) plus the four small kernels (`sk_route` 0.33 ms, the two quantizations 0.19 ms and the shared-expert gate 0.14 ms, 0.66 ms in all), with rounding (their bytes are negligible; each kernel pays its own start). That is a question of the number of launches, not of the router matrices' reading speed. E5.8's 0.8 ms estimate for "router matrices up to the bus rate" came from its "router matrices+quant" step (1.73 ms: the router product, the two quantizations, the shared-expert gate and the profile's wait for the GPU), so it counted the small kernels' starts and the wait as matrix reading; `sk_route` was not part of it. Fusing these kernels (for example the quantizations into the post norm, as `attn_norm+quant` already is for the attention norm, or the shared-expert gate into the router product) is a candidate for a later step; its gain in a normal run was not measured (the profile runs every step alone).

Threads: the kernels run on the GPU, so the count of CPU threads cannot change them, and it did not: in `SLUICE_GPU_PROFILE=1` runs of this tree (1.3K, `--cache-mib 8192`, two repetitions) the profile step "router matrices+quant" (the router product, the quantizations and the shared-expert gate, without `sk_route`) took 1.95 and 1.92 ms with 4 threads and 1.89 and 1.83 ms with 8. The 4.9 ms seen with 4 threads in E5.10 did not come back in these runs; it was a profile-mode artifact (the same run showed the DeltaNet at 20 ms in one repetition here, a slow run). The scout, the profile records and the log are in the evidence directory.

## Qwen3.6-35B-A3B: merged reads of adjacent experts in the prompt (E5.12)

Measured on 4 December 2026 (the tree on top of commit 83ea83a), AC power, load below 2 at the start of each run. Raw records in `docs/roadmap/epic-evidence/E5/12/round-1/`. **Built: option (a), merged reads.** Option (b), repacking the experts on disk, was measured and not built: on its own it saves 2 to 3% of the read time, and with merged reads on top it saves about 0.1 s more at the defaults, so the new file is not worth it.

What changed: a prompt batch (and the read-ahead, which only runs for batches of 1,024 tokens or more) sorts the experts it must read in one layer by id and reads each run of consecutive ids, at most 8 experts, as one `preadv` for each of the three parts (gate, up, down). The weights of the experts of one tensor follow each other in the file, so a run is one range. A 4 KiB page that two neighbours share is read once and copied to the second slot. The bytes in every slot are the same as before; the generation (single-token) misses still read one part of one expert at a time, so that the 32 reader threads share them.

The read log (`SLUICE_TEST_READ_LOG`, `tools/read_log.py`) shows what the prompt reads: at the first prompt after launch, every read is a read-ahead read of a median 444 KiB, about 33 in flight; 7 GiB (15,096 reads) for a 1.5K prompt at 8192 MiB, 35 GiB for a 9.5K prompt. Merging at gap 0 cuts the number of reads by 52 to 100% (82% with the preload) and the bytes by 0.4 to 0.8% (the shared pages). A replay of the recorded reads against the model file (32 threads, O_DIRECT, best of 3) puts the read time of the same prompt at 8% less (1.5K, 8192 MiB with preload), 5% less (9.5K), 21% less at 4096 MiB; the SSD itself reads faster the second time (4.0 then 5.0 GB/s for 1 MiB reads), so the replay compares variants warm. What a prompt gains on the critical path is smaller than the replay, because the GPU computes while the reads run.

| First prompt after launch | Without merging | With merging | Change |
|---|---|---|---|
| cold 1,314 tokens, `--cache-mib 4096`, no preload (one-shot, 3 runs) | 4.28, 4.29, 3.17 s | 3.91, 3.90, 3.88 s | -8.9% (0.38 s; the 3.17 s run is a warm-SSD outlier, with the median of three 4.28 s) |
| cold 1,314 tokens, `--cache-mib 8192`, no preload (3 runs) | 4.28, 4.28, 4.27 s | 3.92, 3.89, 3.92 s | -8.9% (0.38 s) |
| 1.5K, governor default (preload on) | 2.41, 2.42 s | 2.32, 2.35 s | -3.3% (0.08 s) |
| 9.5K, governor default | 13.19 s (14.92 once) | 13.22, 13.24 s | no change |
| 1.5K, 8192 MiB with preload | 2.44 s (3.96 once) | 2.43, 2.33 s | -2 to -4% |
| 1.5K, 8192 MiB, preload off | 4.29, 4.28 s | 3.93, 3.95 s | -8.1% (0.34 s) |
| 9.5K, 8192 MiB, preload off | 14.64, 14.68 s | 14.36, 14.47 s | -1.7% |

The rule was: build only if an option saves 5% of a measured first prompt or of the cold 1,314-token prompt at 4096 or 8192 MiB, with no loss above 1% elsewhere. The cold 1,314-token prompt saves 8.9% at both sizes, so the rule passes there; at the defaults (preload on) the first prompt gains 0 to 3%, because the hot-list preload already loads most experts of a 1.5K prompt before it starts. Nothing is lost elsewhere: the speed-regression check (two runs of three, `tools/regress.py`, PL1 28 to 30 W) gives the prompt at 799.6 and 801.0 tok/s for 1,314 tokens, 781.0 and 779.2 for the real 8K prompt, and the generation at 23.20 and 23.22 tok/s (1,314) and 21.92 and 22.07 (8K), inside the noise band of the stored reference; the generation misses take the same path as before.

Checks: the golden outputs of 21 runs are byte-identical to those of E5.10 (the stderr timings differ), the full `ctest` passes (`build/` 59, `build-cpu/` 49), and the new case T35 of `expert_cache` (consecutive ids merge into runs, a gap ends a run, the experts are smaller than a page so that neighbours share pages, one hook call for each expert and part, a single token's reads stay single) fails on five mutants (a run across a gap, a wrong slot, no copy of the shared page, no hook call in a run, merging in a single token).

## Speed-regression check

`tools/regress.py` compares four numbers (the table "speed" above) with a reference or with another binary, on a quiet machine. The band for a failure is the larger of the noise rule and the spread of the repetitions. A failure under load must be repeated. See [tests and benchmarks](../../runbook/tests.md).

## Where the older numbers are

- [CPU engine, phases 0 to 8](../2026-11-cpu/results.md)
- [First GPU path (its graphics-API backend), phases 9 and 10](../2026-11-gpu/results.md)
- [SYCL kernels and the power and cache sweep](../2026-11-sycl/results.md)
- [Presets, interactive use, tools, soak runs, llama.cpp comparison, memory work](../2026-11-epic/results.md)

## Qwen4-35B-A3B on the CPU (Q4.5)

`sluice --cpu`, `--temp 0`, the 8-thread CPU path, UD-IQ4_XS, `--cache-mib 12288` (the experts of 17 GiB do not all fit: generation reads the rest from the SSD). Evidence: `docs/roadmap/epic-evidence/Q4/5/round-1/perf/`.

| Run | Prompt | Generation | n-gram reads |
|---|---|---|---|
| 1,314-token prompt, 32 tokens | 1,314 tokens in 31.4 s (41.9 tok/s), 21,024 rows, 10,016 distinct reads, 39.7 MiB | 12.1 tok/s (82 ms/token), expert cache hit rate 95.3% | 13.0 reads and 53 KiB per token, 0.032 s of 2.64 s (1.2%) |
| 37-token prompt, 64 tokens | 37 tokens in 2.6 s (14.1 tok/s) | 9.2 tok/s (108 ms/token), cold experts: 54% of the time is the expert I/O | 15.6 reads and 63 KiB per token, 0.069 s of 6.93 s (1.0%) |

The table reads are 0.7% of the prompt time and 1.0 to 1.2% of a generated token's, as the scout measured; the row cache hits 19% of the distinct rows of the long prompt's generation, 2% in the short one. The GPU measurement of the same run is in "Qwen4-35B-A3B on the GPU: first measurement (Q4.9e)" below.

### Qwen4 with the indexer: context 1.3K, 8K, 20K (Q4.6)

`sluice --cpu --temp 0`, 32 generated tokens, `--cache-mib 12288`; evidence `docs/roadmap/epic-evidence/Q4/6/round-1/perf/`. From 2,051 tokens on, the indexer picks the 512 best blocks of 4 cells (at most 2,051 cells) for each token and attention layer.

| Context (prompt) | Prompt | Generation | attention ms/token | indexer ms/token | KV cache + indexer cache (`-c`) |
|---|---|---|---|---|---|
| 1,314 tokens | 35.9 tok/s | 10.4 tok/s | 12.6 | 0.5 | 0.06 GiB (`-c 9000`: 0.20) |
| 8,192 tokens | 33.0 tok/s (248 s) | 8.6 tok/s | 20.3 | 2.7 | 0.20 GiB (`-c 9000`) |
| 20,000 tokens | 33.3 tok/s (601 s) | 10.4 tok/s | 19.0 | 2.6 | 0.44 GiB (`-c 20100`) |

The generation speed at 8K and 20K is within the noise of 32 tokens (95 to 97% expert cache hits; the 8K run was the slower one): the attention reads at most 2,051 cells, so a token does not get slower with the context, and the indexer adds 2.6 ms. Memory per token: KV 2 KiB and indexer 320 bytes (raw keys 256, pooled 64) for each of the 10 attention layers: 131,072 tokens 2.5 + 0.39 GiB, 1,048,576 tokens 20 + 3.1 GiB. Peak RSS at 20,000 tokens 15.2 GiB.

**The indexer's sparse selection on the device, functional checks (LP-B12, carl, OpenCL CPU device; not a GPU number).** The kernels of `src/sycl/kernels_lp.*` and their host sequence (`SLUICE_GPU_SPARSE=1`, [gpu-backend](../../dev/gpu-backend.md)) against the CPU's selection and list attention on the tiny Qwen4 (16 lengths from 36 to 2,000 tokens, 16,148 sparse (layer, position) pairs): 16,144 identical picks, the other 4 exact ties at the boundary (the CPU's libstdc++ tie order of that time against the device's by-block-id order); all identical with the CPU's order set to by-id, which is the CPU's own rule since LP-B1-tie (the same 16 lengths then give 16,148 of 16,148 identical); attention output within 2.0e-6 of the largest value of the CPU's over the same list; every token's output bit-equal for batches of 1, 4, 64, 17 and all at once. The tiny model against the oracle with the sparse path in the CPU forward's loop: q4k p44, x8, x20 and q8 x20 pass; q8 p44 fails the KL max (6.4e-2 against 3.6e-2) through one routing flip that a 1.5e-6 perturbation of the attention output alone also gives (2 of 8 seeds): [testing](../../dev/testing.md#the-sparse-path-on-the-opencl-cpu-device-lp-b12). AOT for `intel_gpu_lnl_m`: spill 0, 128 GRF for all five kernels. Scratch 42.0 MiB (unchunked, the score buffer alone would be 64 MiB a layer for a whole 8,192-token batch at an 8,192-token context, 2,048 blocks, and 156 MiB a layer for the same batch at a 20,000-token context, 5,000 blocks). The union of the picks of a tile of 8 consecutive tokens is 1.65 times, of 64 tokens 2.28 times the 512 blocks of one token (the real 8K prompt's reference scores). Speed: not measured (no GPU).


### Qwen4 MTP head on the CPU (Q4.7)

`sluice --cpu --temp 0 --ignore-eos -n 128 --cache-mib 12288 -c 4096`, one run per cell (the no-draft baseline was run twice: 11.4 and 11.6 tok/s on code, 10.2 to 11.6 on prose, so differences under 10% are within the noise); the head holds 0.55 GiB (with its experts, resident) when `--draft-max` > 0. The code prompt is the first 6,000 bytes of `src/model_idx.c`, the prose the first 6,000 bytes of `docs/overview.md`. Evidence `docs/roadmap/epic-evidence/Q4/7/round-1/perf/`.

| `--draft-max` | code tok/s | code acceptance | prose tok/s | prose acceptance |
|---|---|---|---|---|
| 0 | 11.6 | | 10.2 (11.6 earlier) | |
| 1 | 12.0 | 93.8% | 12.2 | 90.9% |
| 2 | 9.4 | 77.8% | 10.6 | 72.8% |
| 4 | 7.5 | 44.0% | 7.7 | 42.5% |

Acceptance on the 37-token prompt (64 tokens): 75% at 1, 60% at 2, 30% at 4 (9.5, 8.1 and 6.3 tok/s against 9.2); on 2,300 tokens (48 tokens): 96% at 1, 65% at 2. The output is byte-identical for every setting (`q4_draft`). On the CPU a draft step costs about as much as a trunk token (its own MoE with its experts, 512 MB of weights read per step), so only the first draft pays and only when it is accepted nine times in ten: the gain at 1 is 4 to 20%, inside the noise of the baseline; two or more lose. The Qwen4 profile keeps `draft_max = 0`.

### Qwen4 files against Q8_0: perplexity and KL (Q4.7d)

Conditions: llama.cpp 74e7f44650e264c311e777cd894e24f9847dc050 `llama-perplexity`, CPU only, mmap, `-t 8 -c 1024 -b 1024 -ub 1024`; the second half of every 1,024-token chunk is scored. prose: `wiki.test.raw` of wikitext-2-raw-v1 (sha256 `173c87a53759e020`...), 12 chunks, 6,132 positions. code: `src/*.c` and `src/sycl/*.cpp` of commit ae11be6 in sorted path order (sha256 `d099bc7e71d738a6`...), 8 chunks, 4,088 positions. Base: ggml-org's Q8_0.

| Text | File | PPL | PPL ratio to Q8_0 | KL mean (nats) | KL median | KL 99% | KL max | Same top token |
|---|---|---|---|---|---|---|---|---|
| prose | Q8_0 (base) | 6.604 ± 0.226 | 1 | 0 | 0 | 0 | 0 | 100% |
| prose | Unsloth UD-IQ4_XS | 6.650 ± 0.227 | 1.0070 ± 0.0062 | 0.0697 ± 0.0024 | 0.0216 | 0.783 | 4.50 | 89.58 ± 0.39% |
| prose | GSQ-RCO IQ3_S | 6.758 ± 0.234 | 1.0234 ± 0.0082 | 0.1184 ± 0.0039 | 0.0376 | 1.353 | 6.05 | 86.89 ± 0.43% |
| code | Q8_0 (base) | 2.117 ± 0.063 | 1 | 0 | 0 | 0 | 0 | 100% |
| code | Unsloth UD-IQ4_XS | 2.110 ± 0.062 | 0.9965 ± 0.0052 | 0.0350 ± 0.0019 | 0.0013 | 0.540 | 3.83 | 95.11 ± 0.34% |
| code | GSQ-RCO IQ3_S | 2.132 ± 0.064 | 1.0071 ± 0.0078 | 0.0621 ± 0.0037 | 0.0019 | 1.108 | 5.32 | 94.64 ± 0.35% |

- **PPL** (perplexity): how surprised the model is by the real next token, on average. Lower is better. **PPL ratio**: a file's PPL divided by Q8_0's; 1 is the same.
- **KL** (Kullback-Leibler divergence, in nats): how far the file's probabilities for the next token are from Q8_0's at one position. 0 is identical. The mean, median, 99th percentile and maximum are over all positions.
- **Same top token**: the share of positions where the file's most likely token is Q8_0's.
- **±** is the standard uncertainty that `llama-perplexity` prints: the spread of the positions divided by the square root of their number. It treats positions as independent, which text is not, so the true uncertainty is likely larger. Median, 99% and maximum have none.

GSQ against Unsloth, with two uncertainties of the difference (the two ± added in squares) as the line between "equal within uncertainty" and a difference:

| Text | Mean KL to Q8_0 | PPL ratio | Same top token |
|---|---|---|---|
| prose | GSQ worse (0.118 against 0.070) | equal within uncertainty (1.023 against 1.007) | GSQ worse (86.9% against 89.6%) |
| code | GSQ worse (0.062 against 0.035) | equal within uncertainty (1.007 against 0.997) | equal within uncertainty (94.6% against 95.1%) |

On 2026-12-07 the GSQ file of this comparison was dropped from the supported files; this comparison stays as the record of why. DASLab's GSQ-RCO IQ3_XXS and IQ3_S files (Hub revision 5ad37d06) are supported files again since 2026-12-11 (CPU path, Q4.12k-b1; the GPU since Q4.12k-b2): [supported files](../../models/supported-files.md).

### Qwen4 prompt kernels for DASLab's files (Q4.12k-b2-b)

Two changes, both bit-exact in the sense of the kernel rule (every check passes): the batch kernel of the Q8_0 hyper-connection matrices is chosen by the input count, and the IQ2_S, IQ2_XS and IQ2_XXS experts of the generic kernel decode straight into words (their kernel time -14 to -34%). Conditions: warm 1,314-token prompt and 64 generated, `--cache-mib 12288`, 10 interleaved rounds, medians of the fast runs, laptop with desktop apps open (2026-12-13).

Old build against new, warm prompt at the default batch: IQ3_XXS is 5 to 7% faster (+6.9% in 10 rounds, 7.6% at `-b 512`; +4.7% in the review's 4 pairs; +5.8% in 4 pairs on the final rule) and IQ3_S 3 to 8% (+7.9% and +2.8% at `-b 512` in 10 rounds; +3.8% in the review's 4 pairs).

**Unsloth and Qwen3.6 on the final rule** (4 interleaved pairs each, default batch, desktop apps open): Unsloth UD-IQ4_XS 592 tok/s against 578 before (median pair ratio 1.02, not slower), Qwen3.6 UD-IQ4_XS level (ratio 1.00). A first form of the rule, chosen by shape alone, had made Unsloth's prompt about 10% slower (its Q6_K hyper-connection matrices got a kernel 3 times slower); the table below was measured with that form, so its Unsloth column is too low and Unsloth is not compared with antirez here.

All four files on the first form of the change (a second series of 10 rounds):

| | antirez Q4_K-Routed-BF16 | Unsloth UD-IQ4_XS | DASLab IQ3_XXS | DASLab IQ3_S |
|---|---|---|---|---|
| warm prompt, default batch (tok/s) | 664 | 562 | 657 | 609 |
| warm prompt, `-b 512` (tok/s) | 503 | 483 | 514 | 518 |
| generation after the default-batch prompt (tok/s) | 12.5 | 19.8 | 20.2 | 19.7 |

**At the default batch DASLab against antirez is not settled**: the series before this one had both DASLab files 7 to 10% ahead, this one level (IQ3_XXS) and 8% behind (IQ3_S), and one file's runs spread by up to 30% under these conditions. At `-b 512` both DASLab files are a little ahead in both series (+1% to +5%). Generation is about 1.6 times antirez's on both DASLab files and on Unsloth's. The dense matrices of DASLab's files are quantized and stay slower than antirez's BF16 ones; dequantizing them to BF16 would save an estimated 280 to 300 ms of the 2.2 s prompt for 1.8 GiB more memory and would change the results, so it is not done. Full tables: `docs/roadmap/epic-evidence/Q4/12k/b2b/round-1/numbers.md`.

### Qwen4: DASLab's files against antirez's file on the GPU (Q4.12k-b2)

The starting point before any tuning for DASLab's files. Conditions: GPU path, runs of `sluice --tokens p1314.ids -n 64 --temp 0 --ignore-eos -c 1500 --cache-mib 12288 --stats --warm-tokens 1314`, DASLab's files with DASLab's BF16 n-gram table, 10 rounds with the three files' order rotating, medians of the runs that are not over 1.5 times the best of their series, laptop, one model at a time (2026-12-13).

| | antirez Q4_K-Routed-BF16 | DASLab IQ3_XXS | DASLab IQ3_S |
|---|---|---|---|
| warm prompt, default batch (tok/s) | 593 | 590 | 615 |
| warm prompt, `-b 512` (tok/s) | 461 | 451 | 485 |
| generation after the default-batch prompt (tok/s; 6 pairs of the review) | 12.6 | 19.1 | 19.3 |
| generation after the default-batch prompt (tok/s; 10 rounds) | 11.46 | 19.12 | 19.39 |
| generation after the `-b 512` prompt (tok/s; 10 rounds) | 12.55 | 19.11 | 19.61 |
| peak RSS, default batch (GiB) | 17.87 | 14.92 | 15.56 |
| expert cache with `--cache-mib 12288` (GiB) | 12.03 | 11.68 | 12.27 |
| expert hit rate, default batch / `-b 512` | 98.5% / 83.8% | 99.2% / 86.1% | 99.1% / 86.1% |
| expert bytes read during generation (GiB) | 0.86 | 0.34 | 0.41 |

The goal is that DASLab's file beats antirez's on both prompt and generation. **Generation does: 12.6 tok/s against 19.1 and 19.3** (6 of 6 pairs each, an independent series of 6 rounds; the 10 rounds above say the same, with antirez lower). **The warm prompt is about level for both DASLab files**: no difference is claimed. In the warm pass of `q4_profile` (no expert misses) DASLab's GPU prompt stages take 263 to 357 ms longer than antirez's (2.23 and 2.32 s against 1.97 s): mostly the dense matrices, which are Q4_K to Q6_K, IQ4_XS and Q8_0 there and BF16 (then oneMKL) in antirez's file, and on IQ3_XXS the gate/up experts (+123 ms). Why the end-to-end prompt times are level all the same was not examined (antirez's `sluice` prompt, 2.21 s, is slower than its profile pass). Full tables: `docs/roadmap/epic-evidence/Q4/12k/b2/numbers.md`.

### Qwen4 n-gram table: IQ4_NL against BF16 (Q4.8c)

The same llama.cpp method, texts, flags and Q8_0 base as the section above (the base files came out byte-identical). The model is Unsloth's UD-IQ4_XS part 1; only the table differs. llama.cpp read Unsloth's BF16 table from a copy whose three split-file header keys were changed so that it counts as part 2; the data was Unsloth's.

| Text | Unsloth UD-IQ4_XS with | PPL ratio to Q8_0 | KL mean | KL median | KL 99% | KL max | Same top token |
|---|---|---|---|---|---|---|---|
| prose | its IQ4_NL table (Q4.7d) | 1.0070 ± 0.0062 | 0.0697 ± 0.0024 | 0.0216 | 0.783 | 4.50 | 89.58 ± 0.39% |
| prose | Unsloth's BF16 table | 1.0068 ± 0.0060 | 0.0706 ± 0.0025 | 0.0218 | 0.872 | 5.47 | 89.61 ± 0.39% |
| code | its IQ4_NL table (Q4.7d) | 0.9965 ± 0.0052 | 0.0350 ± 0.0019 | 0.0013 | 0.540 | 3.83 | 95.11 ± 0.34% |
| code | Unsloth's BF16 table | 0.9965 ± 0.0053 | 0.0380 ± 0.0021 | 0.0013 | 0.562 | 2.32 | 94.91 ± 0.34% |

On both texts the two tables are equal within uncertainty in mean KL, PPL ratio and same top token. Median, 99% and maximum have no uncertainty.

### Qwen4 Q8_0 files on the CPU, and a GPU prediction (Q4.8d)

Conditions, 8 December 2026: `sluice --cpu`, greedy 64 tokens, `-b 512 --cache-mib 8192`, AC power, one run each. The machine was not idle (load average 7 to 17 at the start of the runs, other programs running): these are not speed claims.

| File | Prompt | Prefill tok/s | Generation tok/s | Hit rate, prompt / generation | Read from the SSD |
|---|---|---|---|---|---|
| ggml-org Q8_0 | 1,314 | 29.1 | 6.1 | 17.6% / 80.1% | 63 GiB |
| ggml-org Q8_0 | 8,192 | 30.1 | 6.2 | 26.8% / 84.7% | 261 GiB |
| UD-Q8_K_XL, BF16 table | 1,314 | 20.9 | 5.8 | 17.7% / 79.8% | 63 GiB |
| UD-Q8_K_XL, BF16 table | 8,192 | 23.3 | 6.3 | 27.0% / 84.8% | 260 GiB |
| UD-IQ4_XS | 1,314 | 32.5 | 10.2 | 38.8% / 90.9% | 22 GiB |
| UD-IQ4_XS | 8,192 | 34.5 | 9.2 | 53.8% / 92.0% | 83 GiB |

**Expert cache, predicted** (`tools/sim_cache.py` on the routing traces of these runs, LRU; at 8,192 MiB it gives the measured hit rates to within 0.1 points). Generation hit rate and expert MiB read per generated token, for the 8,192-token prompt:

| Cache MiB | ggml-org Q8_0 | UD-Q8_K_XL | UD-IQ4_XS |
|---|---|---|---|
| 4,096 | 71.7%, 289 | 71.7%, 289 | 84.5%, 80 |
| 6,144 | 79.9%, 205 | 80.0%, 204 | 88.6%, 59 |
| 8,192 | 84.6%, 157 | 84.7%, 156 | 91.9%, 42 |
| 10,240 | 86.9%, 134 | 87.1%, 132 | 94.9%, 27 |
| 12,288 | 88.8%, 115 | 89.0%, 113 | 97.8%, 12 |

**GPU generation speed, rough estimate** (superseded: measured since Q4.9e, see "Qwen4-35B-A3B on the GPU: first measurement (Q4.9e)" below; written when there was no Qwen4 GPU forward yet). Assumptions: a token reads every resident weight outside the MTP block once plus 8 of 256 experts a layer (3.5, 3.3 and 2.0 GiB for the three files) at 60 GB/s; its cache misses at 8,192 MiB come from the SSD at the rate of these CPU runs' generation (2.5, 3.1 and 2.1 GB/s); no other cost. The low end adds the two times, the high end takes the larger (full overlap).

| File | Estimate, tok/s |
|---|---|
| ggml-org Q8_0 | 8 to 15 |
| UD-Q8_K_XL | 9 to 17 |
| UD-IQ4_XS | 18 to 28 |

**Quality of UD-Q8_K_XL** with Unsloth's BF16 table against ggml-org's Q8_0, the method, texts, flags and base files of "Qwen4 files against Q8_0" (llama.cpp read a copy of the table with its split-file keys changed). **The base is itself an 8-bit file**: UD-Q8_K_XL's mean KL of 0.028 and 0.017 is the distance between two 8-bit files, not the distance from the full-precision model, which was not measured. The useful reading is the comparison with UD-IQ4_XS against the same base.

| Text | File | PPL ratio to Q8_0 | KL mean | KL median | KL 99% | KL max | Same top token |
|---|---|---|---|---|---|---|---|
| prose | UD-Q8_K_XL | 1.0001 ± 0.0039 | 0.0284 ± 0.0014 | 0.0074 | 0.370 | 4.35 | 93.66 ± 0.31% |
| prose | UD-IQ4_XS | 1.0068 ± 0.0060 | 0.0706 ± 0.0025 | 0.0218 | 0.872 | 5.47 | 89.61 ± 0.39% |
| code | UD-Q8_K_XL | 1.0004 ± 0.0038 | 0.0170 ± 0.0014 | 0.0005 | 0.232 | 3.94 | 97.11 ± 0.26% |
| code | UD-IQ4_XS | 0.9965 ± 0.0053 | 0.0380 ± 0.0021 | 0.0013 | 0.562 | 2.32 | 94.91 ± 0.34% |

### antirez's Qwen4 file on the CPU (Q4.8e)

`sluice --cpu`, 1,314-token prompt, greedy 64 tokens, `-b 512 --cache-mib 8192`, 8 December 2026, AC power, load average 3 to 11, one run (not a speed claim): prefill 24.6 tok/s, generation 7.8 tok/s, expert hit rate 36.9% (prompt) and 90.1% (generation).

**Quality** against ggml-org's Q8_0, the method, texts, flags and base files of "Qwen4 files against Q8_0". **The base is itself an 8-bit file**, and antirez's file keeps everything but the routed experts in BF16: the distance to the base is not a distance from the full-precision model, and it counts what the base's 8 bits lose as well.

| Text | File | PPL ratio to Q8_0 | KL mean | KL median | KL 99% | KL max | Same top token |
|---|---|---|---|---|---|---|---|
| prose | antirez Q4_K-Routed-BF16 | 1.0164 ± 0.0059 | 0.0619 ± 0.0027 | 0.0173 | 0.782 | 7.22 | 90.40 ± 0.38% |
| prose | UD-IQ4_XS | 1.0068 ± 0.0060 | 0.0706 ± 0.0025 | 0.0218 | 0.872 | 5.47 | 89.61 ± 0.39% |
| prose | UD-Q8_K_XL | 1.0001 ± 0.0039 | 0.0284 ± 0.0014 | 0.0074 | 0.370 | 4.35 | 93.66 ± 0.31% |
| code | antirez Q4_K-Routed-BF16 | 1.0075 ± 0.0053 | 0.0292 ± 0.0017 | 0.0010 | 0.438 | 2.25 | 95.67 ± 0.32% |
| code | UD-IQ4_XS | 0.9965 ± 0.0053 | 0.0380 ± 0.0021 | 0.0013 | 0.562 | 2.32 | 94.91 ± 0.34% |
| code | UD-Q8_K_XL | 1.0004 ± 0.0038 | 0.0170 ± 0.0014 | 0.0005 | 0.232 | 3.94 | 97.11 ± 0.26% |

### Qwen4-35B-A3B on the GPU: first measurement (Q4.9e)

**First measurement, before Q4.10 and Q4.10b: preliminary, unoptimised kernels, no claim.** The n-gram layer and the indexer's keys run on the CPU and the GPU waits for them in every layer; the expert reads are not prefetched in batches under 1,024 tokens (the prompt batches are 512); the dense attention reads every cell. One run per row unless the row says otherwise. Run: `sluice -m FILE --tokens oracle/p1314.ids -n 64 --temp 0 --ignore-eos -b 512 -c 1500 --stats` (the 1,314-token prompt and 64 greedy tokens), under the model lock in a 20 GB scope, `--cache-mib` as stated. Evidence and the source line of every figure: `docs/roadmap/epic-evidence/Q4/9e/numbers.md` (logs `speed-*.log`, conditions `speed-*.cond`).

Conditions: AC power, PL1 35 W (read after the runs), governor `powersave`, EPP `balance_performance`; the 1-minute load average at the start of a run was 5.3 to 10.4 (it still held the tests and runs just before); the page cache held 2.2 to 9.4 GiB before a run (`buff/cache`), over files of 32 GiB and more, so the experts are cold; one run after the other, no warm-up.

| Run | Prompt (tok/s) | Generation (tok/s) | Expert cache hit rate: overall / prompt / generation |
|---|---|---|---|
| Unsloth, GPU, cache 6144 MiB | 124.80 | 11.80 | 57.6% / 27.4% / 86.3% |
| Unsloth, GPU, cache 12288 MiB | 198.97 | 17.78 | 78.8% / 59.0% / 97.6% |
| Unsloth, CPU, cache 12288 MiB | 39.14 | 15.06 | 78.9% / 59.1% / 97.7% |
| antirez, GPU, cache 6144 MiB | 98.38 | 8.75 | 56.6% / 26.1% / 85.8% |
| antirez, GPU, cache 12288 MiB, run 1 | 94.15 | 5.81 | 78.3% / 58.4% / 97.4% |
| antirez, GPU, cache 12288 MiB, run 2 (same conditions) | 122.77 | 10.18 | 78.3% / 58.4% / 97.4% |
| antirez, CPU, cache 12288 MiB | 26.75 | 8.37 | 78.4% / 58.5% / 97.6% |

The 6144 MiB GPU runs used the cache size of the model tests, not a limit of the GPU path; the equal comparison with the CPU is the 12288 MiB rows. At that size the GPU prefill is 5.1 times the CPU's for the Unsloth file (198.97 against 39.14 tok/s) and 3.5 to 4.6 times for antirez's (94.15 and 122.77 against 26.75); generation is 1.18 times the CPU's for the Unsloth file (17.78 against 15.06 tok/s), and for antirez's file it is 0.69 and 1.22 times (5.81 and 10.18 against 8.37). The two runs of antirez's file under the same conditions differ by 30% in prefill and 75% in generation (the cause was not investigated: this measurement is not repeatable to better than that), so no ratio for that file is a result. The hit rates are the cache's (the same prompt, the same sizes): the generation rate of 97% shows the cache holds the generation's experts at 12288 MiB, 86% at 6144 MiB.

### Qwen4 BF16 matvec layout (Q4.10b-b)

First change of the speed work after the first measurement (Q4.10b-a): the BF16 single-token matvec runs `A r1 sg16` instead of `A r2 sg16` (docs/dev/sycl-kernels.md); the results do not change in any bit (the per-layer deviations and output metrics of the four `q4_gpu_*` reference runs are identical to Q4.9e's, line for line). Measured on antirez's file with the Q4.9e speed run (1,314-token prompt, 64 greedy tokens, 12288 MiB cache), three repeats of the old and the new binary interleaved (before, after / after, before / before, after), one run at a time with no other model run but not a quiet machine by the rule above (load average 2.4 to 8.8 at the start of the runs: the previous run of the chain and the desktop), governor powersave, AC with PL1 35 W; evidence and the source line of every figure: `docs/roadmap/epic-evidence/Q4/10b-b/numbers.md`. Preliminary and still unoptimised.

| | before | after |
|---|---|---|
| generation, tok/s, three repeats | 10.22, 10.65, 10.63 (median 10.63) | 9.82, 12.10, 12.04 (median 12.04) |
| step profile, one token, ms (mean of 3): cold cache (what `sluice` runs) | 94.25 | 82.51 |
| the same, warm cache | 84.43 | 74.20 |
| BF16 matvec stages of the profile, ms | 68.36 | 57.59 |

The first pair of repeats ran slow on both sides (the first run of the chain: prompt 78.4 and 121.1 tok/s), which is why the generation means are 10.50 and 11.32 (+7.8%) and the medians 10.63 and 12.04 (+13.3%); the other two pairs gave +13.6% and +13.3% (after against before of the same repeat). The estimate of Q4.10b-a was 11.57 ms saved of 92.7: measured 11.74 ms of the cold token and 10.78 ms of the BF16 matvec stages. Unsloth's file: generation 17.70 to 17.85 tok/s (+0.8%, three repeats each; it has few BF16 matrices). The multi-input path takes one row a sub-group too (`MVN_BF16_R` = 1): the two-input product on wqkv takes 371 us against 467 us.

### Qwen4 BF16 batch kernel on the matrix engines (Q4.10b-d)

For 64 or more inputs the BF16 matrices of antirez's file run on the matrix engines (`xmx bf16 8x16x16`, docs/dev/sycl-kernels.md) instead of the SIMT kernel. Same speed run (1,314-token prompt, 64 greedy tokens, 12288 MiB cache), the binaries of Q4.10b-b ("before") and of this step ("after") interleaved three times, one run at a time with no other model run, but not on a quiet machine by the rule above: the load average was 10 to 12 at the start of every run (the runs just before it and the desktop), and a busy `claude` process (30% CPU) shared the machine in the slow first before run (`ab/speed-antirez-before-r1.cond`: prompt 13.87 s); every figure and its log line: `docs/roadmap/epic-evidence/Q4/10b-d/numbers.md`. Preliminary and still unoptimised.

| antirez's file | before | after |
|---|---|---|
| prompt, s (tok/s), three repeats | 13.87, 10.02, 10.67 (94.7, 131.2, 123.2) | 7.69, 7.65, 7.46 (170.9, 171.9, 176.2) |
| generation, tok/s, three repeats | 12.03, 12.19, 12.19 | 12.22, 11.76, 12.22 |

The prompt takes 7.65 s at the median against 10.67 s (the first before run was slow, 13.87 s; without it 10.0 to 10.7 s): about 2.4 s less, not the 4.0 s of the estimate of Q4.10b-a. What remains of the 7.6 s is not the BF16 products any more (the per-shape kernel times at 512 inputs fell 3.5 to 7 times: wqkv 9.8 ms -> 1.6 ms, wqkv_gate 4.9 -> 0.74, ssm_out 4.8 -> 0.83, hc_down 2.34 -> 0.66 (3.5 times), hc_up 1.86 -> 0.50 (3.7 times)) but the other stages and the 4 s of expert reads of the prompt (hit rate 58%). Generation is unchanged (the batch kernel is not on its path). Unsloth's file: the same prompt 7.52 s -> 6.64 s at the median and generation 17.92 -> 18.00 tok/s; its BF16 matrices are not run on the GPU, so this is the machine's drift between the runs (a before run at 7.5 s and the after runs at 6.6 s, three repeats each: noise, not the step). The XMX kernel sums in another order: the free-run deviations of antirez's 120-token layer tests moved and their caps were re-recorded (docs/dev/testing.md).

### Qwen4 prompt processing: where the time goes (Q4.10p, measurement only)

The 1,314-token prompt, 12,288 MiB cache, three repeats, medians (`docs/roadmap/epic-evidence/Q4/10p/numbers.md`; the load average at the start of the 57 runs was 2.5 to 14.3, median 8.6: none was quiet by the rule at the top of this file; 9 of the 60 timed repeats were slow by 10 to 109% (antirez warm -b 512 repeat 1 4.17 s against 3.39 and 3.47 s, +23%, load 5.4; antirez cold -b 512 repeat 1 9.45 s against 7.70 and 7.84 s, +23%, load 2.5; antirez warm -b 1314 repeat 3 6.20 s against 2.96 and 3.04 s, +109%, load 11.4; the others in `numbers.md`, "Spread of the repeats"), the load at the start does not separate them from the normal runs, the median of three absorbs one slow repeat, and the non-slow repeats differ by 0 to 8.6%, median 1.9%: differences under about 5% are not established). The earlier Qwen4 prompt figures (172 tok/s) were cold; the Qwen3.6 figures (about 700 tok/s) are warm. Like with like, at `-b 512`: cold antirez 7.84 s (7.70 to 9.45), Unsloth 7.46 s (7.45 to 7.69), Qwen3.6 5.59 s (5.51 to 5.65) (3.5 to 4.2 s of each is the SSD: 11.8 to 13.4 GiB of experts); warm (the same prompt decoded once before) antirez 3.47 s (378 tok/s; 3.39 to 4.17), Unsloth 3.44 s (382; 3.39 to 3.57), Qwen3.6 1.99 s (660; 1.98 to 2.09). With the engine's default batch (one batch of the whole prompt): warm antirez 3.04 s (431 tok/s; 2.96 to 6.20), Unsloth 2.81 s (467; 2.80 to 2.81), Qwen3.6 1.35 s (971; 1.35 to 1.35). The warm gap of 1.48 s at `-b 512` is the n-gram layer on the CPU (582 ms, GPU idle), the hyper-connection mixers and combines (497 ms against 36), the expert I/O waited (460 ms against 140, both from sluice's stats) and the indexer keys on the CPU (132 ms); report in `docs/roadmap/epic-evidence/Q4/10p/report.md`.

### Prompt processing against the roofline of the GPU (Q4.10q, measurement only)

Practical peaks of this laptop's Xe2 GPU at 1,950 MHz (`tools/sycl/peak_bench.cpp`, 15 repetitions each): XMX BF16 31.8 TFLOPS, XMX INT8 63.6 TOPS, streaming read 107 GB/s. Antirez's warm 1,314-token prompt (`q4_profile`, 3 repeats, `docs/roadmap/epic-evidence/Q4/10q/numbers.md`; the load average at the start of the runs was high, not quiet, and one repeat of the default batch was 89% slow): the GPU is busy at most 89% of the wall at `-b 512` (3.38 s) and at most 73% at the default batch (2.93 s) (the RC6 residency is a lower bound of the idle time; the samples at zero clock give about 85% and 72%); the idle is the n-gram layer on the CPU (about 0.5 s) and the expert reads (about 0.28 s at the default batch); the clock stays at 1,950 MHz in every stage, including right after the CPU phase. The dense BF16 matrices run at 29% of their roofline and the routed experts at 33% (memory-bound: the Q4_K weights are re-read each batch); the matrix engines' peak is not the limit. Report with the revised fix order and target: `docs/roadmap/epic-evidence/Q4/10q/report.md`.

### Qwen4 n-gram layer off the GPU's critical path (Q4.10n)

The n-gram layer's rows are fetched and decoded on the E-cores while the embedding and layer 0 run, and its key and value products, gate and convolution are GPU kernels (docs/dev/gpu-backend.md); the GPU is no longer drained and idle for it. Antirez's warm 1,314-token prompt (12,288 MiB cache), the old path (`SLUICE_PLE_CPU=1`) against the new one on the same binary, three interleaved repeats (before, after / after, before / before, after); the load average at the start of the runs was 2.5 to 9 (not quiet by the rule at the top of this file), the package reached 96 C in the before runs and the sampler counted 51 throttle samples in one of them; every figure and log line: `docs/roadmap/epic-evidence/Q4/10n/numbers.md`.

| warm prompt, antirez | before | after |
|---|---|---|
| `q4_profile`, one batch (the default batch), s, three repeats | 3.22, 3.17, 3.68 (the last slow, +16%) | 2.59, 2.68, 2.80 |
| `sluice`, `-b 512`, s (tok/s) | 3.56 (369), spread 1% | 3.01 (437), spread 1% |
| `sluice`, default batch, s | 3.15, 4.37, 5.75 (two repeats +39% and +83% slow) | 2.68, 2.70, 2.54 |
| the n-gram layer's stage in the tapped pass, ms | 576 | 45 |
| GPU idle in the prompt (RC6 residency, a lower bound), ms (share) | 674 (21%) | 322 (12%) |

The prompt is 0.55 s shorter at `-b 512` and at the default batch (the clean repeats: 3.22 -> 2.68 s, 408 -> 490 tok/s at the default batch), which is the n-gram stage's 531 ms; the medians of the `sluice` default-batch runs (4.37 -> 2.68 s) are inflated by the two slow before repeats and are not the figure. The target of Q4.10q (700 tok/s warm at the default batch) is not reached: the prompt now takes 2.6 to 2.7 s (about 490 tok/s); the idle that remains (322 ms) is the expert reads. The free-run test of the whole forward for Unsloth first failed its R3 KL max at 120 tokens (10.69 against 5.95 with 3 noise seeds): one position, a routing near tie at layer 3, every kernel within its limit and the llama.cpp reference tests passing; R3 now uses 10 noise seeds (docs/dev/testing.md, "Q4.10n: R3 over 10 noise seeds"). Generation is unchanged within the spread (token time 76.0 ms mean before, 78.1 ms after, repeats 75 to 79 against 74 to 80 ms; `sluice -b 512` 11.95 to 12.23 against 11.64 to 12.40 tok/s).

### Qwen4 fused hyper-connection norm and combine (Q4.10h-a)

The four per-stream norm launches of every mixer are one launch (with the quantization of its output for Unsloth's quantized hyper-connection weights), and each combine is fused with the norm of the mixer that follows it, within a layer and from one layer to the next except before the n-gram layer, with `--dump-layers` and before the head mixer (docs/dev/gpu-backend.md; `SLUICE_HC_UNFUSED=1` keeps the old chain). The fused chain computes the same floats as the unfused one: the norm is bit-equal to the CPU's and the combine is the same operation, so the forward tests give the same figures with both (R3 KL max of `sycl_q4fwd_q4` at 120 tokens 10.69 against the limit 11.80 in the fused and the unfused run). Antirez's warm 1,314-token prompt (12,288 MiB cache), `SLUICE_HC_UNFUSED=1` against the default on the same binary, three interleaved repeats (before, after / after, before / before, after); the load average at the start of the runs was 1.8 to 12.7 (not quiet by the rule at the top of this file); every figure and log line: `docs/roadmap/epic-evidence/Q4/10h/numbers.md`.

| warm prompt, antirez | before | after |
|---|---|---|
| `sluice`, default batch, s, three repeats (median) | 2.71, 2.50, 2.43 (2.50; the first +12% over the best) | 2.40, 2.40, 3.18 (2.40; the last +33% over the best, load 10.5) |
| `sluice`, `-b 512`, s, three repeats (median) | 3.06, 3.03, 2.95 (3.03) | 3.08, 2.87, 3.99 (3.08; the last +39%, load 10.7) |
| `q4_profile`, default batch, untapped warm, ms, three repeats (median) | 2,694, 2,615, 2,560 (2,615) | 2,546, 2,499, 2,580 (2,546) |
| the hyper-connection stages of the tapped pass (mixers and combines), ms for the prompt (median) | 459 | 408 |
| the same stages in the decode, ms a token (median) | 12.56 | 10.46 |
| generation, `sluice` default batch, tok/s (median) | 11.77 | 11.45 |
| generation, `q4_profile`, untapped warm, ms a token (mean, median of 3) | 75.5 | 73.7 |

The prompt is about 0.1 s shorter at the default batch (2.50 s to 2.40 s, 4.0%) and not shorter at `-b 512` (3.03 s to 3.08 s); the saving is below the 0.1 to 0.3 s that Q4.10h estimated and below the 5% that the repeats of Q4.10p establish (one repeat of each variant was slow, so the medians are the figures, and the per-repeat ratios after / before are 0.89, 0.96 and 1.31 at the default batch). The README table's prompt figure is unchanged. The hyper-connection stages of the tapped prompt fall by 50 ms (459 to 408) and their decode time by 2.1 ms a token (12.56 to 10.46); generation is not slower (the token time 75.5 to 73.7 ms is under 5%, not established; `sluice` 11.77 to 11.45 tok/s at the default batch, where the after repeat 3 was slow at 9.20 tok/s, and 11.87 to 12.19 at `-b 512`). Unsloth, one pair at the default batch (a sanity check): the prompt 2.40 s to 2.33 s, generation 17.51 to 17.35 tok/s. What remains in the hyper-connection stages (408 ms for the prompt, 10.46 ms a token) is the two matrix products of each mixer and the split and gate-mix kernels between them; the products are Q4.10h-b's.

### Qwen4 expert read-ahead on the GPU prompt path (Q4.10e)

The qwen4exp prompt now reads experts ahead as the qwen35moe decode does (`q4_prefetch_setup` and the pump in `q4_moe`, docs/dev/gpu-backend.md): the GPU no longer waits for NVMe in the handoff of each layer. It applies to batches of 1,024 tokens or more (`SLUICE_Q4_PREFETCH_MIN`), so the default batch of a 1,314-token prompt reads ahead and the 512-token chunks of `-b 512` do not; `SLUICE_SYCL_NO_PREFETCH=1` turns it off. The logits are byte-identical with it on and off (`q4_gpu_prefetch`, at 6,144 and 2,048 MiB). Antirez's 1,314-token prompt, 12,288 MiB cache, `SLUICE_SYCL_NO_PREFETCH=1` (off) against the default (on), three interleaved repeats (off, on / on, off / off, on) and four more warm default-batch repeats; the load average at the start of the runs was 1.7 to 2.0 in the three repeats and 1.9 to 13.2 in the extra ones (two of those started above 12 after the 20-minute wait for a quiet machine expired, and they are the slow repeats of 5.6 to 6.6 s below); every figure and log line: `docs/roadmap/epic-evidence/Q4/10e/numbers.md`.

| antirez | off | on |
|---|---|---|
| warm, default batch, prompt s, three repeats (median) | 2.84, 2.47, 2.70 (2.70; the first +15% over the best) | 2.44, 2.45, 2.49 (2.45) |
| warm, default batch, seven repeats, prompt s (median) | 2.71 (2.47 to 6.60) | 2.49 (2.36 to 5.87) |
| cold, default batch, prompt s, three repeats (median) | 7.17, 9.32, 7.56 (7.56; the second +30%) | 7.15, 8.72, 5.68 (7.15; the spread is the cold start's) |
| warm, `-b 512`, prompt s (median of 3) | 2.98 | 3.00 (the chunks are under the threshold: the same path) |
| cold, `-b 512`, prompt s (median of 3) | 6.78 | 6.78 |
| warm default batch, the timed prompt's handoffs / cache misses | 0.355 s / 953 | 0.009 s / 0 |
| cold default batch, the timed prompt's handoffs / misses | 3.779 s / 7,979 | 1.617 s / 8 (1.609 s of it waiting for reads) |
| generation hit rate, warm default batch | 95.0% | 97.4% |
| generation, warm default batch, tok/s, median of 7 | 11.20 | 11.36 |
| peak RSS, expert cache (GiB) | 17.82, 12.03 | 17.83, 12.03 |

The warm prompt at the default batch is 8.1% shorter over seven repeats (2.71 s to 2.49 s, 485 to 528 tok/s; 2.70 to 2.45 s, 9.3%, over the first three), about 0.2 s, at the low end of the 0.15 to 0.25 s that was estimated; the cold prompt 5.4% shorter (7.56 s to 7.15 s), inside a spread of 5.68 to 9.32 s, so not established. Generation is not slower (11.20 to 11.36 tok/s; two of the on repeats were slow, 9.21 and 5.64 tok/s, with the same read volume as the fast ones, and an off repeat was 7.15), and its hit rate rises (95.0% to 97.4%). The memory is unchanged (the reads go into the cache's own slots). The quota (`ec_set_quota`) ran in the prompt batch only: 1 batch in a cold run, 2 in a warm one (the warm-up pass and the timed one), not one per generated token. With `SLUICE_SYCL_QUOTA=0` (information) the warm prompt took 2.54 s and the generation hit rate was 95.8%: the generation hit rate falls to the off level (95.0%), so the quota is where the 2.4 points of hit rate come from. Unsloth, three pairs (warm, default batch): the prompt 2.54 and 2.55 s off against 2.38 and 2.40 s on (about 6%; the first pair, 4.10 s against 2.23 s, had a slow off run), the generation 16.6 and 16.8 against 17.7 and 17.9 tok/s.

**The threshold.** The sweep at `-b 512` (warm and cold, N = 128, 256, 512 and 1,024 = off for 512-token chunks, two repeats alternated, antirez, 12,288 MiB) found no N below 1,024 that is not slower than off in every column: the warm prompt took 3.75 s at N = 128 and 256 and 3.45 s at 512 against 2.99 s off, the cold prompt 7.46, 7.44 and 7.34 s against 6.79 s. With the cache at 12 GiB (70% of the experts) a read-ahead of three layers reads all the experts a layer does not hold, and reads 42.4 GiB over the two prompts of a warm run (25,744 experts, 9,739 used at N = 128 and 256; one off prompt reads 1.59 GiB): the read-ahead competes with the reads the handoffs need, and the sweep does not say which resource it is. So the default stays 1,024: the default batch gains and `-b 512` neither gains nor loses, and **no threshold helps both batch sizes**. `-b 512` stays at 441 tok/s warm (the target of 500 is not reached by this step). For Q4.10e-b: the unused read-aheads (prefetched minus used) of one prompt are 2,013 experts in a cold run (about 52 a layer, 39 layers) and 4,026 over the two passes of a warm run; the handoff wait that is left is 1.609 s in a cold run (the five worst layers wait 80 to 110 ms each) and 0.008 s in a warm one.

### Qwen4 indexer keys on the GPU (Q4.10i)

The raw and pooled keys of the 10 indexer layers are two GPU kernels enqueued after each layer's mixer, with no `sk_wait` and no `model_idx_prepare` (docs/dev/gpu-backend.md, docs/dev/sycl-misc.md); `SLUICE_IDX_CPU=1` keeps the CPU's keys with their GPU drain. The keys are bit-equal to the CPU's: R9 of `sycl_q4fwd_*` finds 0 differing raw or pooled keys over every case (chained batches of 37, 1, 2, 3, 64, 300, 512, 1 and 63 rows, one batch of 1,314, a rollback case, three kinds of input, the first and the last indexer layer, both files), the GPU needed no tolerance: the CPU's double sum of squares is a double sum in the kernel, and the rope is the fused form gcc made (`docs/roadmap/epic-evidence/Q4/10i/numbers.md`, "Contraction findings"). The R-checks and every reference test keep their limits and give the same values as before (59 of 59 R-values equal to 9 digits for each file; the thinnest margin is Unsloth's R3 KL max, 10.69 against 11.80). The key code takes 0.022 ms at one row, 1.9 ms at 512 and 4.9 ms at 1,314 rows (a layer, hook time with the copy and the wait).

Antirez's warm 1,314-token prompt, `SLUICE_IDX_CPU=1` (off) against the default (on), ABBA interleaved (six repeats at the default batch, three at `-b 512`, 12,288 MiB cache, `SLUICE_GPU_TIMING=1`, load average 1.7 to 2.0 at the start of each run, the exclusive quiet lock held). The gain is **not established**:

| warm prompt, antirez | off | on |
|---|---|---|
| default batch, prompt s, six repeats (median) | 5.71, 2.29, 2.32, 6.03, 2.69, 2.51 (2.60) | 2.48, 2.55, 2.47, 7.27, 2.44, 2.20 (2.48) |
| default batch, generation tok/s (median) | 12.31 | 11.82 |
| `-b 512`, prompt s, three repeats (median) | 3.00, 2.93, 2.94 (2.94) | 2.85, 2.84, 3.04 (2.85) |
| `-b 512`, generation tok/s (median) | 12.68 | 12.74 |
| CPU time in the keys (`m->t.idx`, timed prompt), s | 0.111 to 0.138 | 0 |
| peak RSS, expert cache (GiB), default batch | 17.83, 12.03 | 17.83, 12.03 |

Both variants have the slow repeats of Q4.10p (5.7 to 7.3 s: repeat 1 of off, repeat 4 of both), and the pairs of the clean repeats go both ways (on / off 1.11, 1.07, 0.91 and 0.88): the default-batch medians are 4.8% apart and the generation medians 3.9% (under the 5% that the repeats establish; repeats 5 and 6 of on are the fastest generations). A seventh pair could not be completed: the memory watch stopped the run three times because the other programs on the machine hold more memory than before (MemAvailable 2.4 GiB at the start). The estimate was 0.09 s: the profile (`q4_profile`, the second off run and the second on run; not a quiet moment: load 11.6 and 13.4 at their start, a load average that counts disk waits, so information only) shows the stage "indexer keys + wq" falling from 176 ms to 93 ms for the prompt (83 ms), and the tapped warm prompt 2.290 s to 2.197 s, so the mechanism works and its size is the estimate's; the A/B cannot separate 0.09 s from its spread. Unsloth, one pair (information): the prompt 2.31 s off, 2.16 s on; generation 18.25 and 19.00 tok/s.

Round 2 (review of Q4.10i found five default-path prompts at 2.27 to 5.89 s against 2.38 to 2.66 s with `SLUICE_IDX_CPU=1`, and asked whether the GPU keys cause the slow prompt mode). Twelve interleaved pairs, the same warm 1,314-token antirez prompt at the default batch, the exclusive quiet lock, load below 2 at the start of every run, `SLUICE_GPU_TIMING=2` (`docs/roadmap/epic-evidence/Q4/10i/round-2/numbers.md`, Step 1): the prompt takes a median of 2.44 s with the GPU keys against 2.65 s with the CPU's (the fast runs alone: 2.44 s over 11 against 2.46 s over 8), on was not slower in 10 of the 12 pairs, and generation is 11.52 against 11.69 tok/s (medians, spread 7.4 to 12.8 and 10.6 to 12.6, under the 5% that repeats establish). The slow mode is not tied to the keys: it hit the CPU-key arm in 4 runs of 12 (5.06 to 6.72 s) and the GPU-key arm in 1 of 12 (4.90 s, the same pair as a 6.72 s off run), at the same actual GPU clock (mean 1736 MHz slow against 1737 fast with the CPU keys; no throttle sample), the same load and the same processes. `q4_profile` (six pairs, Step 1b) never entered the slow mode (untapped-warm prompt 2.14 to 2.42 s) and shows the keys stage falling from a median of 175.3 ms to 88.9 ms (the estimate was 90 ms), the warm prompt from 2.314 to 2.199 s. The suspects were checked: the double sum of squares is cheap (the whole key code is 4.9 ms a layer at 1,314 rows, hook time, so 49 ms for the 10 layers, far under the seconds the slow runs lose); the device kernels are built ahead of time (no JIT, and the warm pass runs first); the key path makes no wait and no allocation per call (`idx_waits` 0, scratch only in the batch's buffers); the expert reads are the same in both arms (hit rate 97.4%, 0.55 s of I/O). The cause of the slow mode itself (Q4.10p) is still not known: the GPU runs at full clock and is busy longer, and no clock, load or process data separates the slow runs. Nothing in the key path was changed in round 2.

### The slow prompt mode (Q4.10s)

About one warm 1,314-token antirez prompt in five takes about twice as long (17 of 92 runs, 18%; fast median 2.36 s, slow median 5.35 s; in runs of the same conditions; `docs/roadmap/epic-evidence/Q4/10s/numbers.md`, "Slow runs per loop"). Measured with the 100 ms sampler of `10s/sampler.py` and `SLUICE_SLOW_DIAG` in four loops under the exclusive quiet lock. In 15 of the 17 slow runs the GPU is busy at the full actual clock (idle RC6 residency median 3.9%, clock 1950 MHz), there is no memory pressure (PSI memory median 0.033 s in the prompt's window) and the main thread is as busy as in the fast runs; the per-layer times of seven slow runs with `SLUICE_SLOW_DIAG=2` are 2.1 to 2.4 times the fast runs' in total, with at least 39 of 40 layers over 1.5 times: the GPU runs every kernel of the pass at about half speed. The other two slow runs (9.02 s with memory pressure, PSI memory 2.2 s; 3.67 s, idle 28%) are host-side. `peak_bench` looped for 45 minutes never slowed (BF16 compute 28.3 to 30.3 TFLOPS, the 1 GiB read 83 to 107 GB/s), and run at once after a slow prompt it was normal; other GPU clients of this user take under 3% of the compute engine (compositor use is not visible to this user). Not correlated: thermal or throttle status, CPU load, memory reclaim counters, huge-page fallbacks. **The cause is not known and no sluice change fixes it**; it is not shown to be sluice's (it also appears with the CPU's indexer keys, Q4.10i). Timings of this laptop's GPU must therefore count slow runs apart: at least 10 interleaved pairs, medians of the fast runs and the number of slow runs per arm, no conclusion from a single pair.

### Qwen4 BF16 products through oneMKL (Q4.10k-a)

oneMKL is no longer part of sluice since KO-BF16-SWITCH W2 (23 December 2026): the build, the source and the tests no longer have it, and since KO-BF16-SWITCH W1 sluice's own BF16 kernels take these products by default (`SLUICE_BF16_OWN=0` takes the in-house kernel). This section was measured when oneMKL was the default ("on" below), and it is unchanged: a dated record.

In a build with oneMKL 2026.2 the large BF16 batch products (64 or more inputs, 8 or more rows) run on oneMKL's GEMM instead of sluice's XMX kernel; `SLUICE_NO_ONEMKL=1` keeps the in-house kernel. Antirez's warm 1,314-token prompt, off (the switch) against on (the default), interleaved pairs under the exclusive quiet lock (10 at the default batch, 4 at `-b 512`), 12,288 MiB cache; a run over 1.5 x the best run of its batch size is a slow run, counted and left out of the medians. The figures are the reviewer's series on c46567d8 plus this step (`docs/roadmap/epic-evidence/Q4/10k/a/review/logs/analyse.txt`):

| warm prompt, antirez | off | on |
|---|---|---|
| default batch, prompt s, median of the fast runs | 2.210 | 2.025 |
| default batch, slow runs of 10 | 2 | 0 |
| default batch, generation tok/s (median) | 12.48 | 12.44 |
| `-b 512`, prompt s, median of the fast runs | 2.860 | 2.675 |
| `-b 512`, slow runs of 4 | 0 | 0 |
| `-b 512`, generation tok/s (median) | 12.73 | 12.71 |

On was faster in every pair (10 of 10 and 4 of 4). The first series of the step itself (10 pairs a batch size, `docs/roadmap/epic-evidence/Q4/10k/a/numbers.md`, "Part 3 (i)") gave fast medians of 2.250 to 2.000 s (slow runs 1 off, 0 on) and 2.885 to 2.680 s (none slow). The bar for adoption was a saving of at least about 20% of the dense stage: the reviewer's series saves 0.185 s at both batch sizes (19.2% of a dense stage of 965 ms and 19.4% of 952 ms), which is accepted as meeting it (the step's own series saves 0.250 s, 26%, and 0.205 s, 21%). The dense stage (the BF16 matrix stages of `q4_profile`, 4 pairs; the stages also hold their norms, the gates and the indexer's keys) falls from a median 966 ms to 755 ms. The reference tests against llama.cpp pass with unchanged limits, and `sycl_q4layer_antirez` passes after eight free-run caps of antirez's file were raised to oneMKL's deviations (only the summation order differs; [testing](../../dev/testing.md)). The first measurements of this document that say the laptop had no oneMKL were true for them.

### Qwen4 format-generic expert kernel on the GPU (Q4.10k-b)

The format-generic routed-expert prompt kernel (for Q4_K, off unless `SLUICE_GENERIC_EXPERTS=1`) on the GPU, on real expert tensors with a prompt-like routing (N tokens x 8 experts of 256, back-to-back launches, median of 3 repeats under the exclusive quiet lock; `docs/roadmap/epic-evidence/Q4/10k/b/numbers.md`): Q4_K is level with the current kernel (gate+up 7,025 against 6,705 us at 512 tokens, 9,918 against 9,626 at 1,314; down 3,649 against 3,612 and 6,112 against 6,096) with bit-identical output, IQ3_S 18 to 23% slower; so the current kernels stay the default. The first untuned version was 1.7 to 2.2 times slower. On the warm 1,314-token prompt of antirez's file (10 interleaved pairs a batch size, no slow runs) it is not faster either: median 2.005 s with the current kernels against 2.020 s with the switch at the default batch, 2.685 against 2.720 s at `-b 512` (the switch was faster in 4 and in 0 of 10 pairs); `q4_profile` puts its gate+up stage at 440 against 430 ms. Generation is about 5% slower with the switch (12.61 to 12.00 and 12.66 to 12.03 tok/s), because the decode's small calls also go to it and it has no few-member kernel.

### Qwen4: the own BF16 prompt kernels against oneMKL (KO-BF16, 19 December 2026, measured, not tuned)

oneMKL is no longer part of sluice since KO-BF16-SWITCH W2 (23 December 2026), so the comparisons with it below cannot be repeated; since KO-BF16-SWITCH W1 the own kernels are the default and `SLUICE_BF16_OWN=0` takes the in-house kernel. The measurements of this section were made when the own kernels ran only with `SLUICE_BF16_OWN=1` and oneMKL was the default, and they are unchanged: a dated record.

On 19 December 2026 sluice's own BF16 kernels (`src/sycl/kernels_bf16.cpp`, then eight configurations of one draft) took the large BF16 products of a prompt (64 or more tokens in the product, 8 or more weight rows) only with `SLUICE_BF16_OWN=1` ([settings](../../runbook/settings.md)); the default was oneMKL (Q4.10k-a above). Each product takes one configuration, which the draft's starting rule picks from the weight's shape: 7 (`splitk8`) for 64 rows or fewer, 6 (`splitk4`) for 4,096 values a row or more with 512 rows or fewer, 1 (`direct 4x4 grf256`) for the rest. That was the rule in force on 19 December: since KO-BF16-TUNE K1 the direct shapes take configuration 8 (E3), and since KO-BF16-TUNE K2 the weights of 256 values a row or fewer, here 8192 x 256 (`hc_up`), take configuration 9 (E5) ([SYCL kernels](../../dev/sycl-kernels.md)); the table below was measured with the old rule; the tracked kernels with K1 and K2 are measured in [the section after this one](#qwen4-the-own-bf16-prompt-kernels-after-ko-bf16-tune-k1-and-k2-22-december-2026-measured). Split-K computes the product over 4 or 8 slices of the inputs and then adds the partial sums. Nothing was tuned: this is the draft as it is, measured against oneMKL. The "in-house kernel" is `mm_bf16_xmx<2>`, the kernel on the GPU's matrix engines (XMX) that sluice used before oneMKL and that `SLUICE_NO_ONEMKL=1` takes; it is not one of the own configurations.

Conditions of the table: 19 December 2026, the six sweeps from 11:45:57 to 11:59:33 CET, HEAD `67b94dd6` for both binaries (`build/sluice` sha256 `04841ee6…`, `build/bf16_own_bench` `9bcb4cb6…`), `Intel(R) oneAPI DPC++/C++ Compiler 2026.2.1 (2026.2.1.20261118)`, kernel 7.3.6-300.fc45.x86_64, AC power, `powerprofilesctl` not installed, a build with `SLUICE_ONEMKL=ON`, `SLUICE_SYCL_TARGET=intel_gpu_lnl_m` and `SLUICE_MARCH=native` on `Intel(R) Arc(TM) Graphics`, under the exclusive quiet lock; the 31 counted attempts of the session (the sweeps and the whole-prompt runs below) started at 1-minute loads of 2.08 to 2.49, with 0 kernel-log lines and 0 device losses (`docs/roadmap/epic-evidence/KO/bf16-measure/S4/round-2/numbers.md`). The bench `bf16_own_bench` ([tools](../../dev/tools.md#bf16_own_bench)) times the in-house kernel, oneMKL and the eight own configurations in one process, in that fixed order inside a case, on random weights (seed 777), one matrix a shape, so the weight stays in the GPU cache across the calls, unlike the engine's. A bench time is the median of 7 rounds of 16 back-to-back calls: the time per call back to back, not the latency of one call. "rows x inputs" is the weight's shape; n is the number of tokens in the product. Six sweeps of the 14 shapes at n = 512, 1,314 and 2,048: r1, r3 and r5 are one process each in the list order, r2, r4 and r6 one process a shape in the reverse order. A table time is the median over the sweeps; a sample over 1.5 times the best of its cell's sweeps is a slow sample and is left out (4 in the whole sweep, listed in the evidence file). The verdict is "faster" or "slower" only when every kept per-sweep ratio (own configuration over oneMKL in the same process) is on one side of 1 and the ratio of the medians lies outside the larger of the two cells' run-to-run spreads (max/min of the kept sweeps); otherwise it is "level" (inside the noise). Two readings: the headline uses every counted sweep; the other leaves out sweep r4, whose `.pre` lists a python process (not ours) at 51.4% CPU. r4 was quiet by the load rule and is counted; where a verdict depends on it, the table gives both ("level (slower without r4)").

| shape | rows x inputs | n | oneMKL us (min-max of 6 sweeps) | picked | picked us | picked / oneMKL (per-sweep range) | verdict | best own: configuration, ratio (range), verdict |
|---|---|---|---|---|---|---|---|---|
| dn_wqkv | 8192x2048 | 512 | 889.4 (874.4-924.2) | own 1 | 1571.0 | 1.766 (1.637-1.883) | slower | own 0, 1.703 (1.626-1.844), slower |
| dn_wqkv | 8192x2048 | 1314 | 2620.8 (2365.9-3045.2) | own 1 | 4062.4 | 1.550 (1.502-1.651) | slower | own 3, 1.518 (1.462-1.695), slower |
| dn_wqkv | 8192x2048 | 2048 | 3685.6 (3430.2-4281.1) | own 1 | 7654.7 | 2.077 (1.930-2.139) | slower | own 1, 2.077 (1.930-2.139), slower |
| dn_wqkv_gate | 4096x2048 | 512 | 478.2 (476.1-491.8) | own 1 | 812.4 | 1.699 (1.663-1.777) | slower | own 0, 1.668 (1.536-1.691), slower |
| dn_wqkv_gate | 4096x2048 | 1314 | 1337.2 (1317.2-1635.7) | own 1 | 2063.8 | 1.543 (1.489-1.579) | slower | own 3, 1.513 (1.429-1.682), slower |
| dn_wqkv_gate | 4096x2048 | 2048 | 1998.2 (1939.6-2284.3) | own 1 | 3819.6 | 1.912 (1.759-2.031) | slower | own 3, 1.877 (1.699-1.939), slower; other reading: best own 1 |
| ssm_out | 2048x4096 | 512 | 733.0 (694.3-743.6) | own 1 | 841.1 | 1.147 (1.124-1.208) | slower | own 0, 1.095 (1.034-1.149), level |
| ssm_out | 2048x4096 | 1314 | 1800.0 (1753.2-1895.2) | own 1 | 2567.6 | 1.426 (1.422-1.548) | slower | own 3, 1.266 (1.261-1.695), level |
| ssm_out | 2048x4096 | 2048 | 2886.2 (2843.5-2927.7) | own 1 | 4245.2 | 1.471 (1.362-1.653) | slower | own 3, 1.348 (1.213-1.664), level |
| dn_alpha | 32x2048 | 512 | 42.5 (40.7-53.2) | own 7 | 50.1 | 1.179 (0.987-1.262) | level (slower without r4) | own 7, 1.179 (0.987-1.262), level (slower without r4) |
| dn_alpha | 32x2048 | 1314 | 224.4 (221.7-252.4) | own 7 | 231.6 | 1.032 (0.916-1.058) | level | own 6, 0.964 (0.864-0.983), level |
| dn_alpha | 32x2048 | 2048 | 392.8 (385.2-428.1) | own 7 | 373.1 | 0.950 (0.874-0.965) | level | own 3, 0.878 (0.797-0.904), faster; other reading: best own 1 |
| dn_beta | 32x2048 | 512 | 42.0 (41.0-53.9) | own 7 | 49.6 | 1.180 (0.928-1.196) | level (slower without r4) | own 7, 1.180 (0.928-1.196), level (slower without r4) |
| dn_beta | 32x2048 | 1314 | 226.5 (220.0-239.3) | own 7 | 240.7 | 1.063 (0.983-1.115) | level | own 6, 0.943 (0.898-0.977), level |
| dn_beta | 32x2048 | 2048 | 391.1 (384.7-447.2) | own 7 | 373.2 | 0.954 (0.919-1.082) | level | own 1, 0.882 (0.775-0.900), level |
| attn_q | 8192x2048 | 512 | 889.5 (872.0-900.2) | own 1 | 1519.1 | 1.708 (1.684-1.751) | slower | own 0, 1.691 (1.620-1.723), slower |
| attn_q | 8192x2048 | 1314 | 2419.1 (2380.6-2526.1) | own 1 | 3851.8 | 1.592 (1.530-1.766) | slower | own 3, 1.475 (1.457-1.870), slower |
| attn_q | 8192x2048 | 2048 | 3511.6 (3427.5-3962.6) | own 1 | 7155.1 | 2.038 (1.960-2.138) | slower | own 3, 1.877 (1.836-2.384), slower |
| attn_k | 512x2048 | 512 | 94.5 (86.8-100.8) | own 1 | 123.0 | 1.302 (1.196-1.531) | slower | own 0, 1.299 (1.204-1.508), slower; other reading: best own 1 |
| attn_k | 512x2048 | 1314 | 370.1 (361.6-381.4) | own 1 | 414.9 | 1.121 (1.059-1.230) | slower | own 1, 1.121 (1.059-1.230), slower |
| attn_k | 512x2048 | 2048 | 594.5 (567.4-610.6) | own 1 | 617.4 | 1.038 (0.950-1.102) | level | own 1, 1.038 (0.950-1.102), level |
| attn_v | 512x2048 | 512 | 94.5 (91.1-105.2) | own 1 | 126.4 | 1.337 (1.145-1.454) | slower | own 3, 1.312 (1.113-1.431), slower |
| attn_v | 512x2048 | 1314 | 360.8 (355.3-367.9) | own 1 | 413.4 | 1.146 (1.107-1.271) | slower | own 1, 1.146 (1.107-1.271), slower |
| attn_v | 512x2048 | 2048 | 599.6 (592.7-616.5) | own 1 | 609.2 | 1.016 (0.935-1.067) | level | own 1, 1.016 (0.935-1.067), level |
| attn_o | 2048x4096 | 512 | 731.2 (725.0-746.8) | own 1 | 855.0 | 1.169 (1.127-1.200) | slower | own 0, 1.119 (1.071-1.140), slower |
| attn_o | 2048x4096 | 1314 | 1768.8 (1756.3-1828.6) | own 1 | 2549.6 | 1.441 (1.402-1.450) | slower | own 3, 1.291 (1.228-1.327), slower |
| attn_o | 2048x4096 | 2048 | 2881.0 (2833.3-2894.4) | own 1 | 4012.6 | 1.393 (1.368-1.489) | slower | own 3, 1.294 (1.238-1.620), level |
| hc_down | 260x8192 | 512 | 628.0 (601.5-690.1) | own 6 | 583.3 | 0.929 (0.842-0.972) | level | own 7, 0.850 (0.767-0.940), faster |
| hc_down | 260x8192 | 1314 | 1413.8 (1383.8-1468.3) | own 6 | 1367.0 | 0.967 (0.923-0.994) | level | own 1, 0.853 (0.824-0.873), faster |
| hc_down | 260x8192 | 2048 | 2246.5 (2100.8-2308.5) | own 6 | 2181.2 | 0.971 (0.945-1.090) | level | own 6, 0.971 (0.945-1.090), level |
| hc_up | 8192x256 | 512 | 275.5 (258.1-286.3) | own 1 | 465.5 | 1.690 (1.608-2.013) | slower | own 3, 1.681 (1.642-1.932), slower |
| hc_up | 8192x256 | 1314 | 639.7 (622.3-646.9) | own 1 | 1246.9 | 1.949 (1.927-1.988) | slower | own 3, 1.915 (1.892-1.937), slower |
| hc_up | 8192x256 | 2048 | 1035.0 (1023.4-1051.8) | own 1 | 2020.8 | 1.953 (1.937-1.980) | slower | own 3, 1.928 (1.900-1.973), slower |
| shexp_gate | 512x2048 | 512 | 95.2 (86.0-105.6) | own 1 | 126.8 | 1.331 (1.201-1.534) | slower | own 3, 1.331 (1.200-1.494), slower |
| shexp_gate | 512x2048 | 1314 | 370.0 (363.7-375.6) | own 1 | 424.0 | 1.146 (1.100-1.237) | slower (level without r4) | own 3, 1.142 (1.114-1.255), slower (level without r4); other reading: best own 1 |
| shexp_gate | 512x2048 | 2048 | 590.2 (560.0-607.1) | own 1 | 617.3 | 1.046 (0.944-1.143) | level | own 3, 1.000 (0.965-1.083), level |
| shexp_up | 512x2048 | 512 | 94.3 (90.8-99.4) | own 1 | 123.3 | 1.307 (1.239-1.425) | slower | own 3, 1.289 (1.249-1.380), slower; other reading: best own 1 |
| shexp_up | 512x2048 | 1314 | 364.4 (357.9-368.7) | own 1 | 414.9 | 1.138 (1.128-1.214) | slower | own 1, 1.138 (1.128-1.214), slower |
| shexp_up | 512x2048 | 2048 | 565.0 (552.1-579.3) | own 1 | 615.8 | 1.090 (1.020-1.130) | level | own 3, 1.082 (1.015-1.122), level |
| shexp_down | 2048x512 | 512 | 63.6 (61.6-73.6) | own 1 | 116.3 | 1.829 (1.476-1.958) | slower | own 1, 1.829 (1.476-1.958), slower |
| shexp_down | 2048x512 | 1314 | 229.1 (227.4-248.4) | own 1 | 427.9 | 1.868 (1.718-2.024) | slower | own 3, 1.729 (1.718-1.793), slower |
| shexp_down | 2048x512 | 2048 | 399.2 (392.6-418.7) | own 1 | 699.3 | 1.752 (1.564-1.823) | slower | own 3, 1.652 (1.482-1.718), slower |

Configurations: 0 direct 2x4, 1 direct 4x4 grf256, 2 direct 2x8 grf256, 3 direct 4x4 grf256 prefetch, 4 slm kb64, 5 slm kb128, 6 splitk4, 7 splitk8; the time of every configuration and of the in-house kernel per shape and sweep is in the evidence file.

The picked configuration is slower than oneMKL in 29 of the 42 cases, level in 13 and faster in none (without r4: 30, 12 and 0). The best of the eight configurations of that date was faster than oneMKL in 3 cases (dn_alpha at n = 2,048 with configuration 3; hc_down at n = 512 with configuration 7; hc_down at n = 1,314 with configuration 1), level in 14 and slower in 25 (without r4: 3, 13 and 26). On the large shapes (dn_wqkv, dn_wqkv_gate, ssm_out, attn_q, attn_o, hc_up, shexp_down) the picked configuration is slower in all 21 cases, at 1.147 to 2.077 times oneMKL's time, and it is slower in the same 21 of 21 cases in the reviewer's session (another session of 2 sweeps, quoted here and not merged into the table). The level cases are the 32-row shapes (dn_alpha, dn_beta) and the 260-row shape (hc_down) at every n, and the 512-row shapes attn_k, attn_v, shexp_gate and shexp_up at n = 2,048.

Three verdicts of the picked configuration depend on sweep r4. dn_alpha and dn_beta at n = 512 (configuration 7) are level over all sweeps and slower without r4, through two mechanisms: r4's oneMKL times (53.2 and 53.9 us, against 40.7 to 46.1 and 41.0 to 46.2 us in the other sweeps) widen oneMKL's spread to 1.307 and 1.315, and r4's own per-sweep ratio is below 1 (0.987 and 0.928), which by itself makes the verdict level under the rule. Whether the busy process caused the r4 times is not known: the process list is one snapshot at the start of the sweep. shexp_gate at n = 1,314 goes the other way: slower over all sweeps, level without r4.

The order control covers all 42 cases. The kernel order inside a case was fixed in the bench of that date; the shape order was varied between the forward and the reverse sweeps. The case fwd/rev (the picked/oneMKL ratio of the forward sweeps over that of the reverse sweeps) lies between 0.809 and 1.106 over the 42 cases, and 17 of the 84 forward/reverse median ratios (oneMKL and the picked configuration, per case) lie outside 1/1.10 to 1.10. In 7 cases the sweeps of one order alone give another verdict than all sweeps together; all 7 are level over all sweeps, and in none does one order give faster and the other slower (for example dn_alpha at n = 2,048: faster in each order alone, level over all sweeps). The largest oneMKL spread over the kept sweeps is 1.315 (1.287 without r4), the median over the 42 cases 1.083 (1.068 without r4).

Correctness (`docs/roadmap/epic-evidence/KO/bf16-measure/S3/round-1/numbers.md`, 19 December 2026, the same HEAD and build): the bench's 420 cells (14 shapes, 3 values of n, the in-house kernel, oneMKL and the 8 configurations) are correct by the kernel rule (largest difference over largest value at most 1e-5, against a double-precision reference on a sample of the outputs and against oneMKL's whole output; no value that is not finite) in each of two sweeps; the largest deviation from the reference is 6.896e-07 and the largest from oneMKL 1.085e-06. The split-K configurations 6 and 7 are never bit-equal to oneMKL (they add in another order, within the rule); on dn_alpha, dn_beta and hc_down at n = 512 the in-house kernel and configurations 0 to 5 are not bit-equal to oneMKL either, because there oneMKL sums in another order. The compiler's kernel information (zeInfo) shows no `spill_size` (the field for registers spilled to memory); three kernels (configurations 2, 4, 5) hold 1024 B private memory (memory of each lane kept in global memory, not in registers); configuration 0 and the two split-K reduction kernels run at 128 GRF (128 registers of the general register file, against 256 for the others). With the switch on, 15 of 24 tests reach the own path (a fault injected into the own path makes them fail); the 37-token tests do not, since below 64 tokens `sk_mm` never takes it ([testing](../../dev/testing.md)). The llama.cpp reference tests that reach it (`q4_gpu_forward_long`, `q4_gpu_antirez_forward_long`) pass in both arms with unchanged limits. At batch 2048 the generated text of the 1,314-token prompt with the switch differs from the default's at position 7, a near-tie (top-2 margin 0.126 logit with the switch, 0.436 without, 0.63 in llama.cpp, 0.30 in its t128 run) that float noise flips; no limit is touched. One device loss happened on the first switch-on run of `q4_gpu_antirez_forward_long`, in generation (`sk_combine`, n = 1, not the own path); its one rerun passed.

The whole prompt, first series (19 December 2026, task 5; dated figures): the warm 1,314-token prompt of antirez's file (`models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf`, `--warm-tokens 1346 -n 32 --temp 0 --ignore-eos -c 1378 --cache-mib 12288 --stats`), arm A the default (oneMKL), arm B `SLUICE_BF16_OWN=1`, the same binary, 6 interleaved pairs a batch size (12:00:54 to 12:47:09 CET, the session of the table). Batch 2048 (order A B): prompt median 2.175 s for A, 2.390 s for B, B / A 1.099 (B slower in 6 of 6 pairs; one B run of 3.93 s was counted as a slow run and left out of the median; 1.097 without the runs whose `.pre` lists a busy process not ours). `-b 512` (order B A): 3.045 s against 3.230 s, B / A 1.061 (B slower in 6 of 6 pairs; 1.090 without the busy runs). Generation is unchanged (B / A 0.996 at both batch sizes). The prompt hit rate of the expert cache is 100.0% at batch 2048 and 93.2% at 512 in both arms. The texts of the two arms are byte-equal at 512 and differ at 2048 (the near-tie above). The reviewer's session (2 sweeps, 4 pairs a batch size): B / A 1.013 at batch 2048 and 1.018 at 512, B slower in 2 of 4 pairs at each, no run left out. 6 and 4 pairs are below the 10 pairs that a timing claim needs (rule (d) of the [timing rules](../../dev/testing.md#verification-tiers)). The larger series below shows that the slow run of 3.93 s was not noise: at the default batch the own kernels have slow runs, so a median without them does not give their cost.

The whole prompt, second series (19 and 20 December 2026, task 6, `docs/roadmap/epic-evidence/KO/bf16-tune/T4/round-2/numbers.md`): the same prompt and command, the same `build/sluice` as the table (sha256 `04841ee6…`) for both arms, arm A the default (oneMKL), arm B `SLUICE_BF16_OWN=1`, 10 runs an arm and batch size, interleaved in a rotated order, under the exclusive quiet lock, on AC power; the timed runs of the two arms started from 22:57:34 CET on 19 December to 00:43:54 CET on 20 December, at 1-minute loads of 2.27 to 2.49; the series also held other runs. At `-b 512` the own kernels are level with oneMKL by the rule of the table: B / A 1.048 by the medians (3.140 s against 2.995 s; the ratio of each rotation's runs 0.905 to 1.090), and no run of either arm is a slow run. At the default batch (2048; the 1,314-token prompt is one chunk) the prompt times fall in two groups: the largest gap between neighbouring times is from 2.89 s to 3.56 s. oneMKL had 0 of 10 runs in the slow group (2.18 to 2.82 s, median 2.215 s). The own kernels had 4 of 10 (4.11 to 4.40 s, 1.76 to 1.88 times their best run of 2.34 s); the 1.5 times rule gives the same counts, and the one-sided Fisher exact p of 4 of 10 against 0 of 10 is 0.043. Over all runs the own kernels take 1.269 times oneMKL's prompt time by the medians (2.810 s against 2.215 s) and 1.398 times by the means (3.2530 s against 2.3270 s). Their 6 fast runs alone give 1.174 by the medians (2.600 s against 2.215 s); that describes only the fast group. At the default batch rule (d) allows no verdict, neither "level" nor "slower", because the slow-run counts differ by more than chance. The reviewer's own session (12 runs an arm at the default batch): the own kernels 3 of 12 slow, oneMKL 0 of 12; B / A 1.140 by the medians and 1.295 by the means over all runs; at `-b 512` 0 of 6 slow in each arm. The extra time is in the `gpu` stage of `--stats` (the reviewer's slow runs 3.80 to 4.24 s, fast runs 2.16 to 2.54 s). In the reviewer's slow runs the GPU was at full clock (1935 to 1950 MHz) and the package drew less power (23.4 to 25.2 W, against 27.8 to 31.1 W in the fast runs), with no throttle reason recorded. The cause is not known. The in-house kernel (`SLUICE_NO_ONEMKL=1`) has a slow mode of the same kind on record: Q4.10s above (before oneMKL) and Q4.10k-a above (3 slow runs of 20 at the default batch, against 0 of 20 with oneMKL). With oneMKL no slow run was seen at the default batch in these sessions: 0 of 20 in Q4.10k-a and 0 of 22 in the two sessions of 19 and 20 December.

The whole prompt, third series (21 December 2026, KO-BF16-TUNE F2, `docs/roadmap/epic-evidence/KO/bf16-tune/F2/round-1/numbers.md`): the same prompt and command, with `SLUICE_SLOW_DIAG=1` in every run, in one session (05:22:36 to 08:23:48 CET, under the exclusive quiet lock, on AC power, 1-minute loads of 2.27 to 2.49), three arms: A the default (oneMKL), N `SLUICE_BF16_OWN=1` with F1 (the scratch reserved once, below), O `SLUICE_BF16_OWN=1` in a build of the commit before F1; 24 triples at the default batch and 10 at `-b 512`, in a rotated order. A run over 1.5 times its arm's best run with the GPU busy through the batch is a run in the slow GPU mode (no counted run of this series was slow with the GPU idle). At the default batch the slow GPU mode came in 13 of 24 runs before F1 (O) and in 0 of 24 with F1 (N); oneMKL had 0 of 24. The one-sided Fisher exact p is 1.29e-05 for "N has fewer than O" and 1 for "N has more than A". With F1 the own kernels take 1.054 times oneMKL's prompt time by the medians over all runs (2.430 s against 2.305 s) and 1.063 by the means; by the rule of the table that is level (the ratio of each triple's runs 0.947 to 1.205, on both sides of 1). At `-b 512` no arm had a slow run (0 of 10 in each; p 1 for both tests), and the own kernels are slower than oneMKL by the rule: 1.053 by the medians (3.180 s against 3.020 s; each triple's ratio 1.039 to 1.063), the same with and without F1 (N / O 1.002). F1 changed no generated text: N and O give the same text at each batch size. This is one session, one prompt, one file and one machine: 0 of 24 does not show that the slow mode cannot come with F1, and why the reservation keeps it away is not understood.

Limits and what is not known: the bench runs random weights that stay in the GPU cache, not the engine's weights, which pass through once a chunk; it gives the back-to-back time per call, not the latency; the kernel order inside a case was fixed in the bench of that date (`--rot` came with KO-BF16-TUNE K0), so a drift within a case is bounded only by the shape order and the spread. The own kernels' scratch memory (the packed inputs and the split-K partial sums) is 26.21 MiB at n = 1,314 by the code (21.00 MiB of packed inputs and 5.21 MiB of partial sums, both for hc_down); `memory.peak` cannot resolve that much (it differed by 1188 MiB between two runs without the switch), and the scratch is in none of sluice's `--stats` kinds. Since KO-BF16-TUNE F1 (20 December 2026) the two blocks are reserved once when the GPU backend is created with the switch on and held from the first own product (antirez's file at the defaults: 75,628,544 bytes; the formula is in [SYCL kernels](../../dev/sycl-kernels.md)); the 26.21 MiB at n = 1,314 above was the largest trunk call and left out the draft head's `eh_proj` (43,515,904 bytes of packed inputs at 5,256 rows). The cause of the slow whole-prompt runs with the switch (above) is not known; the reservation is an empirical remedy, and in the third series above it went with 0 of 24 slow runs against 13 of 24 before it. The default is unchanged and nothing was tuned at that date; the kernels after the tuning steps KO-BF16-TUNE K1 and K2 are measured in [the next section](#qwen4-the-own-bf16-prompt-kernels-after-ko-bf16-tune-k1-and-k2-22-december-2026-measured). The shapes of the matrix unit that the device accepts are in [SYCL kernels](../../dev/sycl-kernels.md).

### Qwen4: the own BF16 prompt kernels after KO-BF16-TUNE K1 and K2 (22 December 2026, measured)

oneMKL is no longer part of sluice since KO-BF16-SWITCH W2 (23 December 2026), so the comparisons with it below cannot be repeated; since KO-BF16-SWITCH W1 the own kernels are the default and `SLUICE_BF16_OWN=0` takes the in-house kernel. The measurements of this section were made when the own kernels ran only with `SLUICE_BF16_OWN=1` and oneMKL was the default, and they are unchanged: a dated record.

The tracked own BF16 kernels (`SLUICE_BF16_OWN=1`) since KO-BF16-TUNE K1 and K2: the pick takes configuration 7 (`splitk8`) for 64 rows or fewer, 6 (`splitk4`) for 4,096 values a row or more with 512 rows or fewer, 9 (E5, `e5 swapped`) for 256 values a row or fewer, and 8 (E3) for the rest ([SYCL kernels](../../dev/sycl-kernels.md)). Before K1 the pick took configuration 1 where it now takes 8 or 9; the split-K picks did not change. The numbers below are of the tracked code (HEAD `568f20de`), not of the experiment builds of the tuning steps; the earlier speed figures of the faster kernels (KO-BF16-TUNE T2, T3 and M1) came from experiment binaries, and M1's whole-prompt figure also had a third kernel (C1at) that is not in the tree. Evidence: `docs/roadmap/epic-evidence/KO/bf16-tune/K4/round-1/` (`bench-numbers.md` for the table, `numbers.md` for the whole prompt).

Conditions: 22 December 2026, one laptop (`Intel(R) Arc(TM) Graphics`), AC power, `Intel(R) oneAPI DPC++/C++ Compiler 2026.2.1 (2026.2.1.20261118)`, kernel 7.3.6-300.fc45.x86_64, a build with `SLUICE_ONEMKL=ON`, `SLUICE_SYCL_TARGET=intel_gpu_lnl_m` and `SLUICE_MARCH=native` (`build/sluice` sha256 `bef517a1…`, `build/bf16_own_bench` `8dc2c71f…`), each series under the exclusive quiet lock. The bench (`bf16_own_bench`, [tools](../../dev/tools.md#bf16_own_bench)): one session of six sweeps from 05:06:01 to 05:24:45 CET, each sweep one process over the 14 shapes at n = 512, 1,314 and 2,048, with the kernel order of a case rotated (`--rot` 0, 3, 6, 9, 1, 4) and the shape order reversed in sweeps 2, 4 and 6 (`--reverse`); the six counted sweeps started at 1-minute loads of 2.29 to 2.45, with no process not ours above 50% CPU. The rules are those of the table above: a table time is the median over the sweeps; a sample over 1.5 times the best of its cell's sweeps is a slow sample and is left out (2 in the session, both of configurations that are not picked); "faster" or "slower" only when every kept per-sweep ratio is on one side of 1 and the ratio of the medians lies outside the larger of the two cells' spreads, otherwise "level". Correctness of every bench line (3,276 lines): no write past the output (`guard_hit=0`), no value that is not finite, the largest deviation from the reference 6.896e-07 and from oneMKL 1.085e-06.

| shape | rows x inputs | n | oneMKL us (min-max of 6 sweeps) | pick | pick us | configuration 1 us | pick / oneMKL (per-sweep range) | verdict | pick / configuration 1 (per-sweep range) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| dn_wqkv | 8192x2048 | 512 | 856.5 (846.3-859.4) | 8 | 1420.1 | 1483.0 | 1.658 (1.608-1.729) | slower | 0.958 (0.929-0.961) | level |
| dn_wqkv | 8192x2048 | 1314 | 2356.7 (2303.0-2619.7) | 8 | 3361.4 | 3706.7 | 1.426 (1.365-1.461) | slower | 0.907 (0.869-0.960) | faster |
| dn_wqkv | 8192x2048 | 2048 | 3469.8 (3302.0-3917.9) | 8 | 6574.2 | 6808.1 | 1.895 (1.838-1.938) | slower | 0.966 (0.944-1.061) | level |
| dn_wqkv_gate | 4096x2048 | 512 | 485.2 (468.2-496.4) | 8 | 742.1 | 770.8 | 1.529 (1.485-1.568) | slower | 0.963 (0.925-0.972) | level |
| dn_wqkv_gate | 4096x2048 | 1314 | 1311.5 (1286.2-1540.2) | 8 | 1836.2 | 1997.7 | 1.400 (1.334-1.460) | slower | 0.919 (0.893-0.968) | level |
| dn_wqkv_gate | 4096x2048 | 2048 | 1945.3 (1883.0-2090.3) | 8 | 3469.2 | 3605.1 | 1.783 (1.701-1.839) | slower | 0.962 (0.891-0.967) | level |
| ssm_out | 2048x4096 | 512 | 710.1 (707.2-722.6) | 8 | 869.1 | 824.1 | 1.224 (1.199-1.281) | slower | 1.055 (1.019-1.097) | level |
| ssm_out | 2048x4096 | 1314 | 1723.8 (1680.8-1842.6) | 8 | 2683.2 | 2495.9 | 1.557 (1.552-1.625) | slower | 1.075 (1.042-1.076) | level |
| ssm_out | 2048x4096 | 2048 | 2792.8 (2676.5-2803.1) | 8 | 4176.5 | 4007.9 | 1.495 (1.467-1.723) | slower | 1.042 (1.033-1.103) | level |
| dn_alpha | 32x2048 | 512 | 41.2 (40.9-44.3) | 7 | 49.3 | 95.0 | 1.197 (1.165-1.226) | slower | 0.519 (0.492-0.545) | faster |
| dn_alpha | 32x2048 | 1314 | 223.1 (221.0-235.5) | 7 | 229.4 | 247.5 | 1.028 (0.970-1.059) | level | 0.927 (0.899-0.955) | faster |
| dn_alpha | 32x2048 | 2048 | 389.3 (384.6-403.2) | 7 | 372.1 | 340.9 | 0.956 (0.923-0.962) | level | 1.091 (1.081-1.100) | slower |
| dn_beta | 32x2048 | 512 | 41.4 (40.9-42.4) | 7 | 49.5 | 94.4 | 1.196 (1.177-1.219) | slower | 0.524 (0.512-0.558) | faster |
| dn_beta | 32x2048 | 1314 | 220.7 (219.6-225.0) | 7 | 234.5 | 248.6 | 1.063 (1.008-1.119) | level | 0.943 (0.893-0.988) | level |
| dn_beta | 32x2048 | 2048 | 389.8 (386.5-404.3) | 7 | 379.2 | 342.1 | 0.973 (0.907-0.991) | level | 1.108 (1.078-1.135) | slower |
| attn_q | 8192x2048 | 512 | 861.2 (844.8-936.7) | 8 | 1406.7 | 1457.3 | 1.633 (1.571-1.784) | slower | 0.965 (0.900-1.031) | level |
| attn_q | 8192x2048 | 1314 | 2342.3 (2299.5-2957.5) | 8 | 3377.9 | 3788.6 | 1.442 (1.391-1.600) | slower | 0.892 (0.876-0.955) | level |
| attn_q | 8192x2048 | 2048 | 3456.3 (3341.5-4308.2) | 8 | 6891.2 | 7012.9 | 1.994 (1.710-2.104) | slower | 0.983 (0.863-0.993) | level |
| attn_k | 512x2048 | 512 | 94.3 (85.7-100.5) | 8 | 135.1 | 123.3 | 1.432 (1.361-1.598) | slower | 1.095 (1.005-1.110) | level |
| attn_k | 512x2048 | 1314 | 363.5 (358.1-370.5) | 8 | 444.5 | 414.1 | 1.223 (1.162-1.270) | slower | 1.074 (1.018-1.125) | level |
| attn_k | 512x2048 | 2048 | 567.6 (548.0-592.4) | 8 | 637.7 | 591.4 | 1.124 (1.073-1.189) | slower | 1.078 (1.027-1.110) | level |
| attn_v | 512x2048 | 512 | 97.0 (94.6-100.1) | 8 | 135.9 | 134.6 | 1.402 (1.345-1.648) | slower | 1.010 (0.978-1.113) | level |
| attn_v | 512x2048 | 1314 | 368.2 (352.4-373.4) | 8 | 462.7 | 420.8 | 1.257 (1.214-1.295) | slower | 1.100 (1.051-1.116) | level |
| attn_v | 512x2048 | 2048 | 572.5 (547.1-589.1) | 8 | 627.8 | 611.0 | 1.097 (1.057-1.187) | level | 1.027 (1.008-1.127) | level |
| attn_o | 2048x4096 | 512 | 708.4 (704.6-715.3) | 8 | 875.7 | 845.0 | 1.236 (1.216-1.307) | slower | 1.036 (0.986-1.071) | level |
| attn_o | 2048x4096 | 1314 | 1726.5 (1714.5-1774.7) | 8 | 2672.3 | 2482.4 | 1.548 (1.534-1.698) | slower | 1.076 (1.070-1.091) | level |
| attn_o | 2048x4096 | 2048 | 2779.1 (2755.4-2801.9) | 8 | 4127.9 | 3872.1 | 1.485 (1.481-1.705) | slower | 1.066 (1.029-1.107) | level |
| hc_down | 260x8192 | 512 | 639.8 (622.7-725.5) | 6 | 558.0 | 647.2 | 0.872 (0.759-0.959) | level | 0.862 (0.738-0.931) | level |
| hc_down | 260x8192 | 1314 | 1355.8 (1335.4-1546.0) | 6 | 1306.2 | 1181.7 | 0.963 (0.851-0.980) | level | 1.105 (1.095-1.117) | slower |
| hc_down | 260x8192 | 2048 | 2075.8 (2008.6-2213.6) | 6 | 2120.9 | 2173.5 | 1.022 (0.964-1.052) | level | 0.976 (0.947-0.987) | level |
| hc_up | 8192x256 | 512 | 274.5 (253.0-279.9) | 9 | 300.4 | 460.9 | 1.094 (1.067-1.194) | level | 0.652 (0.599-0.689) | faster |
| hc_up | 8192x256 | 1314 | 607.8 (582.2-612.4) | 9 | 689.9 | 1214.8 | 1.135 (1.111-1.181) | slower | 0.568 (0.539-0.586) | faster |
| hc_up | 8192x256 | 2048 | 1004.2 (984.2-1016.1) | 9 | 1126.2 | 1970.2 | 1.121 (1.113-1.138) | slower | 0.572 (0.562-0.585) | faster |
| shexp_gate | 512x2048 | 512 | 93.6 (85.8-95.9) | 8 | 135.2 | 120.4 | 1.444 (1.409-1.556) | slower | 1.123 (1.059-1.126) | level |
| shexp_gate | 512x2048 | 1314 | 361.5 (350.7-377.0) | 8 | 438.8 | 413.8 | 1.214 (1.158-1.263) | slower | 1.060 (1.003-1.089) | slower |
| shexp_gate | 512x2048 | 2048 | 556.5 (554.2-566.6) | 8 | 622.6 | 599.3 | 1.119 (1.053-1.253) | level | 1.039 (1.008-1.084) | level |
| shexp_up | 512x2048 | 512 | 98.6 (94.1-106.7) | 8 | 148.8 | 134.2 | 1.510 (1.403-1.622) | slower | 1.109 (1.038-1.142) | level |
| shexp_up | 512x2048 | 1314 | 361.1 (356.9-373.3) | 8 | 444.5 | 409.9 | 1.231 (1.198-1.318) | slower | 1.084 (1.063-1.107) | level |
| shexp_up | 512x2048 | 2048 | 571.0 (561.1-583.2) | 8 | 618.0 | 597.9 | 1.082 (1.036-1.216) | level | 1.034 (1.006-1.082) | level |
| shexp_down | 2048x512 | 512 | 71.2 (64.8-76.1) | 8 | 99.7 | 119.0 | 1.401 (1.260-1.611) | slower | 0.837 (0.800-0.877) | faster |
| shexp_down | 2048x512 | 1314 | 229.9 (227.5-235.4) | 8 | 317.0 | 404.4 | 1.379 (1.346-1.450) | slower | 0.784 (0.763-0.826) | faster |
| shexp_down | 2048x512 | 2048 | 398.9 (381.4-411.9) | 8 | 535.2 | 664.8 | 1.342 (1.301-1.417) | slower | 0.805 (0.787-0.835) | faster |

Totals over the 42 cases: the pick is faster than oneMKL in 0, level in 11 and slower in 31; configuration 1 in the same session is faster in 2, level in 7 and slower in 33. On the 33 cases where K1 and K2 changed the pick (from configuration 1 to 8 or 9) the pick is faster than configuration 1 in 7 (dn_wqkv at n = 1,314; hc_up at all three n, 0.568 to 0.652; shexp_down at all three n, 0.784 to 0.837), level in 25 and slower in 1 (shexp_gate at n = 1,314, 1.060). On ssm_out, attn_o and the 512-row shapes E3's median is 1.010 to 1.123 times configuration 1's, level by the rule except that one case. On the other 9 cases (dn_alpha, dn_beta, hc_down) the pick is the same split-K configuration as before K1; their "pick / configuration 1" compares it with a configuration never picked for them.

Remaining gaps to oneMKL, in us a prompt chunk ((the pick's median - oneMKL's) x the calls of one chunk), summed over the cases where the pick is above oneMKL: 44,681 at n = 512, 113,327 at n = 1,314 and 252,786 at n = 2,048 (configuration 1 in the same session: 61,892, 168,458 and 332,028). Of the pick's gap, the cases with the verdict "slower" hold 42,609, 112,722 and 244,107, the level ones 2,072, 604 and 8,679. The largest single gaps are all E3 at n = 2,048: dn_wqkv 93,132 us a chunk (1.895 times oneMKL), dn_wqkv_gate 45,718 (1.783), ssm_out 41,512 (1.495) and attn_q 34,350 (1.994); the whole list is in `bench-numbers.md`.

The whole prompt (one session, 05:25:03 to 08:21:33 CET): the warm 1,314-token prompt of antirez's file with the command of the third series above (`SLUICE_SLOW_DIAG=1` in every run), three arms: A the default (oneMKL), N `SLUICE_BF16_OWN=1` (the tracked kernels), B `SLUICE_BF16_OWN=1` in a build of the commit before K1 (`da6a5634`: configuration 1 for the direct shapes, the scratch reserved once); 24 rotated triples at the default batch and 10 at `-b 512`. Every counted run started at a 1-minute load of 2.27 to 2.49 with no process not ours above 50% CPU; no device loss. N and B gave the same generated text in every run (the kernels are bit for bit equal).

| batch | arm | runs | slow GPU-mode runs | other slow runs | median s (all runs) | mean s (all runs) | tok/s (1,314 / median) |
|---|---|---|---|---|---|---|---|
| default (2048) | A oneMKL | 24 | 0 | 0 | 2.155 | 2.212 | 609.7 |
| default (2048) | N tracked | 24 | 1 | 0 | 2.300 | 2.493 | 571.3 |
| default (2048) | B before K1 | 24 | 0 | 0 | 2.345 | 2.376 | 560.3 |
| `-b 512` | A oneMKL | 10 | 0 | 0 | 2.985 | 2.988 | 440.2 |
| `-b 512` | N tracked | 10 | 0 | 0 | 3.120 | 3.125 | 421.2 |
| `-b 512` | B before K1 | 10 | 0 | 0 | 3.155 | 3.154 | 416.5 |

At the default batch the one slow run with the switch on was an N run in the slow GPU mode (4.91 s). The one-sided Fisher exact p is 0.5 for "N has more slow GPU-mode runs than A" and 0.5 for "more than B", so rule (d) allows a verdict. By the medians over all runs N takes 1.067 times oneMKL's prompt time (means 1.127), 0.981 times B's (means 1.049), and B 1.088 times oneMKL's (means 1.074); all three pairs are level by the rule (N slower than A in 19 of 24 triples, per triple 0.933 to 2.273; N slower than B in 7 of 24). Without N's slow run (post hoc, not the rule's verdict) the three pairs stay level (N / A 1.063 by the medians of the fast runs). At `-b 512` no arm had a slow run (p 1 for both tests): N is slower than oneMKL by the rule, 1.045 by the medians (each triple 1.030 to 1.060), level with B (0.989), and B is slower than oneMKL (1.057). A sentinel, the build before the reservation of KO-BF16-TUNE F1, showed the slow GPU mode before and after the default-batch part; that says only that the mode was present in the session, not how often it hits an arm.

Limits: one session each for the table and the whole prompt, one prompt, one model file, one machine; the bench runs random weights that stay in the GPU cache. Two keys that the own path runs in this 1,314-token prompt at the default batch have no row in the bench table: 2,048 x 2,048 (1 call, E3) and 256 x 8,192 (1 call, `splitk4`), 2 of the prompt's 486 own calls (counted by task 6's final review with an instrumented copy, `docs/roadmap/epic-evidence/KO/bf16-tune/final/round-1/review/reach/summary.txt`); their time is inside the whole-prompt figure only. The times of other sessions (task 5's table above, the three whole-prompt series above, M1) are their sessions' figures; no ratio is taken across sessions. The slow GPU mode came once with the switch on in 24 runs; its cause is not understood.

## Qwen4 speeds with the own BF16 kernels as the default (23 December 2026, measured)

Since KO-BF16-SWITCH W1 and W2 sluice's own BF16 kernels take the large BF16 products of a prompt on the GPU, and oneMKL is gone. The first measurement is one timing session of that default (nothing set), 23 December 2026, 06:20:56 to 07:36:33 CET, `build/sluice` of commit 71a4bb1d (sha256 `cc52a70f…`), under the exclusive quiet lock, on AC power, every run in a 20G scope with the 1-minute load below 2.5 at its start (`docs/roadmap/epic-evidence/KO/bf16-switch/W3/round-1/numbers.md`). The files and tables are those of the [test runbook](../../runbook/test.md): antirez Q4_K-Routed-BF16; Unsloth UD-IQ4_XS with Unsloth's BF16 n-gram table (`--ngram-table Qwen4-35B-A3B-engram-BF16-unsloth.gguf`); DASLab IQ3_S with DASLab's BF16 table. The 1,314-token prompt (`p1314.ids`) with the command of the gate's snapshot of 16 December 2026 (`-c 1500 --warm-tokens 1314 --cache-mib 12288`, 64 generated tokens, greedy, drafting at its default), 10 rounds of the three files in a rotated order: 30 runs. A run is slow if its prompt takes more than 1.5 times the best run of its file in the session.

| File | Prompt tok/s, fast runs: min / median / max | Prompt s, median | Generation tok/s (64 tokens): min / median / max | Slow runs |
|---|---|---|---|---|
| antirez | 550.88 / 592.37 / 601.39 | 2.21 | 15.15 / 16.92 / 17.01 | 0 of 10 |
| Unsloth UD-IQ4_XS, BF16 table | 569.09 / 573.11 / 576.82 | 2.29 | 22.52 / 22.78 / 23.08 | 0 of 10 |
| DASLab IQ3_S | 602.71 / 604.03 / 605.66 | 2.17 | 21.96 / 22.19 / 22.34 | 0 of 10 |

No run was slow, of either kind (GPU-mode or host-side): 0 of 30, so the fast runs are all runs (mean over all runs: antirez 587.63, Unsloth 572.79, DASLab 604.18 tok/s). That does not show that slow prompts are gone ([troubleshooting](../../runbook/troubleshooting.md#the-program-is-slow)).

The long prompts, after them in the same session, with the commands of the 18 December runs below (warm, `-c` the length plus 64, 32 generated tokens):

| Prompt | Runs | Prompt tok/s | Prompt s | Generation tok/s (32 tokens) | First (dense) batch s | Later batches s |
|---|---|---|---|---|---|---|
| antirez, 8,192 tokens | 4 | 381.88, 384.59, 386.14, 394.04 (median 385.37) | 20.79 to 21.45 | 18.70 to 18.84 | 3.642 to 3.737 | 5.187 to 5.595 (median 5.423) |
| antirez, 20,000 tokens | 2 | 363.08, 370.47 | 55.08, 53.99 | 14.61, 14.71 | 3.844, 3.803 | 4.390 to 5.764 (median 5.332) |
| DASLab IQ3_S, 8,192 tokens | 2 | 399.41, 399.25 | 20.51, 20.52 | 27.29, 27.18 | 3.611, 3.591 | 5.155 to 5.338 |

These long-prompt figures are from before the n-gram read-ahead (task 7b, N1); the long-prompt numbers to expect since then are in [Qwen4 long prompts with the n-gram read-ahead](#qwen4-long-prompts-with-the-n-gram-read-ahead-23-december-2026-measured).

The 38 runs started at 1-minute loads of 2.30 to 2.49, with no process not ours above 50% CPU, no kernel-log line, no device loss and every exit status 0. The own scratch, reserved at the load and held with 0 frees in every run: antirez 49,283,072 + 6,240,000 bytes at `-c 1500` (67,108,864 + 8,519,680 at the long prompts), Unsloth with its BF16 table 6,291,456 + 0, DASLab IQ3_S 25,165,824 + 6,144,000 (33,554,432 + 8,388,608 at 8,192 tokens). At the defaults Unsloth with its BF16 table reserves 8,388,608 + 0 bytes, as without it.

**The review's session** (the same morning, 07:47:45 to 08:08:42 CET, the same binary and commands, under the same rules: 3 rounds of the three files and one antirez 8,192-token run, 1-minute loads 2.20 to 2.49 at the start of its runs, no slow run, 0 of 9; `docs/roadmap/epic-evidence/KO/bf16-switch/W3/round-2/numbers-both.md`). Its ranges are quoted beside those of the first session, not merged with them:

| Prompt and file | First session (10 runs) | The review's session (3 runs) |
|---|---|---|
| 1,314 tokens, antirez: prompt / generation tok/s | 550.88 to 601.39 / 15.15 to 17.01 | 557.25 to 589.79 / 15.23 to 16.63 |
| 1,314 tokens, Unsloth UD-IQ4_XS, BF16 table | 569.09 to 576.82 / 22.52 to 23.08 | 554.62 to 560.21 / 22.04 to 22.18 |
| 1,314 tokens, DASLab IQ3_S | 602.71 to 605.66 / 21.96 to 22.34 | 585.39 to 590.24 / 21.51 to 21.81 |
| 8,192 tokens, antirez: prompt tok/s | 381.88 to 394.04 (4 runs) | 359.13 (1 run) |

Every Unsloth and DASLab run of the review's session, and its antirez 8,192-token run, fell below the first session's ranges; its antirez 1,314-token runs fell inside them. The tables of the [README](../../../README.md#performance) and the [test runbook](../../runbook/test.md#expected-speeds) give the union of the two sessions' ranges, the lower end rounded down and the upper end to the nearest ten (to the nearest whole number for generation), so that no fast run lies below a stated range; one exception: the DASLab IQ3_S 8,192-token cell, measured in the first session only with two runs of 399.25 and 399.41 tok/s, read "about 400". Since the n-gram read-ahead the 8,192- and 20,000-token cells of the test runbook come from the [read-ahead session](#qwen4-long-prompts-with-the-n-gram-read-ahead-23-december-2026-measured) instead.

Limits: two sessions of one day, one machine, 10 and 3 runs a file at 1,314 tokens and 1 to 4 at the long prompts (the 20,000-token and the DASLab 8,192-token prompts in the first session only), AC power, the expert cache warm, one prompt. The own kernels on Unsloth with its BF16 table were not checked against llama.cpp; no reference exists on this machine (the 64-token greedy text of the 1,314-token prompt is byte-equal with the default and with `SLUICE_BF16_OWN=0`, `W3/round-1/unsloth-check.md`). The older figures below ("Qwen4 long prompts on the GPU", "Qwen4 generation speed to expect") are their sessions' figures; no ratio is taken across sessions. Qwen3.6 was not measured again (it has no BF16 matrix on the GPU). The only comparison with oneMKL is task 6's same-session one ([the own BF16 prompt kernels after KO-BF16-TUNE K1 and K2](#qwen4-the-own-bf16-prompt-kernels-after-ko-bf16-tune-k1-and-k2-22-december-2026-measured)): on antirez's 1,314-token prompt the own kernels took 1.067 times oneMKL's prompt time at the default batch (level by its rule) and 1.045 times at `-b 512` (slower). The figures of this section are higher than the oneMKL figures that the tables gave before, but those came from other sessions at an earlier state of the program: they show no gain over oneMKL.

## Qwen4 long prompts with the n-gram read-ahead (23 December 2026, measured)

Since task 7b's N1 (commit 43aae023) the E-cores read the n-gram table rows of each later batch of a prompt while the batch before runs on the GPU ([gpu-backend](../../dev/gpu-backend.md), "The read-ahead of the next batch's rows"); `SLUICE_PLE_AHEAD=0` turns it off. One timing session, 23 December 2026, 16:03:43 to 17:42:00 CET, one binary (`build/sluice` of commit 34e0674f, sha256 `a1f84688…`), the read-ahead on (nothing set) against off (`SLUICE_PLE_AHEAD=0`) in pairs whose order alternates (on, off / off, on), under the exclusive quiet lock, on AC power, every run in a 20G scope with the 1-minute load below 2.5 at its start (1.88 to 2.49 over the 38 runs), no process not ours above 50% CPU, no kernel-log line, no device loss, every exit status 0 (`docs/roadmap/epic-evidence/Q4/longprompt/ngram-ahead/N2/round-1/numbers.md`, the per-batch analysis in `batches.md` there). The commands are those of the long prompts of the [section above](#qwen4-speeds-with-the-own-bf16-kernels-as-the-default-23-december-2026-measured) (warm, `--cache-mib 12288`, `-c` the length plus 64, 32 generated tokens, greedy, drafting at its default, the default batch of 2,048, `--stats` and `SLUICE_SLOW_DIAG=1`), the files and tables of the [test runbook](../../runbook/test.md) (Unsloth UD-IQ4_XS with Unsloth's BF16 table, on the 8,192-token ids of `q4_gpu_forward_8k`, which equal antirez's); the 1,314-token control with the command of that section's 1,314-token runs. No run was slow (over 1.5 times the best run of its case): 0 of 38. In every pair the generated text was byte-equal on and off.

| Prompt | Pairs | On: prompt tok/s, median (range) | Off: prompt tok/s, median (range) | On / off | Prompt s, on / off (medians) | `(n-gram wait)` s, on / off (medians) | Batches from the read-ahead, dropped |
|---|---|---|---|---|---|---|---|
| antirez, 8,192 tokens | 6 | 436.37 (425.16 to 441.16) | 386.19 (367.01 to 387.07) | 1.130 | 18.77 / 21.21 | 0.697 / 3.155 | 3 of 4, 0 |
| antirez, 20,000 tokens | 2 | 400.47 (393.25 to 407.69) | 348.71 (345.16 to 352.26) | 1.148 | 49.96 / 57.36 | 0.760 / 6.533 | 9 of 10, 0 |
| DASLab IQ3_S, 8,192 tokens | 3 | 424.80 (423.56 to 425.39) | 389.17 (386.01 to 390.05) | 1.092 | 19.28 / 21.05 | 0.542 / 2.269 | 3 of 4, 0 |
| Unsloth UD-IQ4_XS, BF16 table, 8,192 tokens | 3 | 422.61 (415.55 to 423.38) | 373.82 (367.24 to 374.70) | 1.131 | 19.38 / 21.91 | 0.648 / 3.039 | 3 of 4, 0 |
| antirez, 1,314 tokens (one batch: a control) | 4 | 592.15 (589.84 to 592.96) | 588.93 (586.87 to 595.50) | 1.005 | 2.22 / 2.23 | 0.173 / 0.171 | 0 of 1, 0 |

On / off is the ratio of the medians of one session. In every case of more than one batch the ranges do not overlap. Generation after the prompt is level (on / off of the medians 0.998 to 1.007; one on run of antirez at 8,192 tokens generated at 15.48 tok/s, the other eleven runs of that case at 18.04 to 18.47).

**Per batch** (medians over the runs, s; the first batch has dense attention and is never read ahead): antirez 8,192 tokens on 3.708, then 4.449, 4.642, 4.698; off 3.709, then 5.301, 5.473, 5.494. A later batch got shorter by about the wait it lost: per later batch the wait fell by a median 0.819 s and the batch by 0.844 s (antirez 8,192; DASLab 0.574 and 0.582, Unsloth 0.796 and 0.826). At 20,000 tokens the wait fell by 0.634 and 0.649 s a later batch in the two pairs, the batch time by 0.648 and 0.976 s (the second pair's off run had one batch of 8.025 s, its other later batches 5.162 to 5.766 s). The table reads take longer while a batch runs on the GPU (`(n-gram reads)` antirez 8,192 tokens 5.364 s on against 3.471 s off), but they run on the E-cores and lengthen neither the later batches nor the first batch (on - off median +0.004 s). Which stage of a batch holds what is left was not profiled in this session.

**What the first batch still costs.** The first batch is never read ahead, so with the read-ahead on a prompt still waits for the rows of its first batch: 0.697 s (antirez 8,192 tokens), 0.760 s (20,000), 0.542 s (DASLab), 0.648 s (Unsloth). A prompt of one batch (up to 2,048 tokens) gains nothing (the control above). A first prompt in a fresh process (antirez, 1,314 tokens, `--warm-tokens 0`, two runs, the read-ahead on): 5.25 and 5.20 s (250.17 and 252.81 tok/s), of which it waited 0.624 and 0.601 s for n-gram rows, all 10,016 of its distinct rows read from the SSD; the warm prompt waited 0.173 s.

Limits: one session, one machine, AC power, the expert cache warm (except the cold runs), 2 to 6 pairs a case, one prompt a length. The estimate before the step (task 7b's plan) was about 450 tok/s at 8,192 tokens and about 415 at 20,000; this session measured medians of 436.37 and 400.47 tok/s, because the first batch's wait remains (0.697 and 0.760 s). These numbers replace the long-prompt figures of the section above as the numbers to expect; no ratio is taken across sessions.

## Qwen4 long prompts on the GPU (LP-B3)

### Today's numbers (after the 8-row phase 3, 18 December 2026)

Since 23 December 2026 the numbers to expect are in [Qwen4 speeds with the own BF16 kernels as the default](#qwen4-speeds-with-the-own-bf16-kernels-as-the-default-23-december-2026-measured) and, for the long prompts since the n-gram read-ahead, in [Qwen4 long prompts with the n-gram read-ahead](#qwen4-long-prompts-with-the-n-gram-read-ahead-23-december-2026-measured), which measured the 1,314-token prompt and the 8,192- and 20,000-token antirez and 8,192-token DASLab IQ3_S prompts again; the numbers of this section were measured when oneMKL took the large BF16 products of the dense first batch, and stay as a dated record. The 4,000-token run and the 20,000-token run in a fresh process of this section were not measured again.

Commit bd419e06 ("K1: phase 3 of the flash list attention multiplies 8-row matrices") changed the third phase of the list attention (`attn_tokens` in `src/sycl/kernels_lp_flash.hpp`): it multiplies the probabilities of the 8 query heads of a KV head as 8-row matrices into 8-row accumulators, where it multiplied 16 rows and dropped rows 8 to 15, which were copies of rows 0 to 7. The results are bit-equal: the generated texts of the 12 runs of the before-and-after series below, of the profiled pair and of the reviewer's 8 runs are byte-equal, the `lp_sparse` deviations are unchanged, and `lp_flash_bench` gives equal output hashes in its 9 `xmx` cases in each of two checks (its 9 `nomat` cases do not depend on the keys and values, so they prove nothing here).

Conditions are those of the LP-B3 table below: the GPU (the default), **`--cache-mib 12288`**, the default batch (2048), **drafting at its default (depth 1)**, 32 generated tokens, greedy, AC power, **warm** (`--warm-tokens`), the 1-minute load below 2.5 at the start of every run (read from the run's `.pre` file), under the exclusive quiet lock. The 8,192-token antirez row is the median of the 6 "after" runs of the before-and-after series below (`docs/roadmap/epic-evidence/Q4/longprompt/qsa-fix2/K1/round-1/numbers.md`); every other row is one run of the binary of bd419e06 (a snapshot; `docs/roadmap/epic-evidence/Q4/longprompt/qsa-fix2/D2/round-1/numbers.md`, with `*.pre`, `*.err` and `*.kern` of each run, kernel-log lines: none).

| Prompt | Prompt tokens a second (warm) | Prompt time | Generation after it (drafting on) | Runs, 1-minute load at the start |
|---|---|---|---|---|
| 1,314 tokens | 652 | 2.02 s | 18.3 tok/s | 1 run, 2.46 |
| 4,000 tokens | 433 | 9.23 s | 20.2 tok/s | 1 run, 2.42 |
| 8,192 tokens | 391 | 20.94 s | 18.5 tok/s | median of 6 runs, 2.43 to 2.49 |
| 20,000 tokens | 387 | 51.63 s | 17.0 tok/s | 1 run, 2.42 |
| DASLab IQ3_S, 1,314 tokens | 605 | 2.17 s | 25.6 tok/s | 1 run, 2.47 |
| DASLab IQ3_S, 8,192 tokens | 407 | 20.14 s | 26.2 tok/s | 1 run, 2.49 |

**The 8,192-token prompt before and after the change** (antirez, 6 interleaved pairs of the binary before and the binary after in one session, every run at a 1-minute load of 2.42 to 2.49, no slow run by the 1.5 times rule; `qsa-fix2/K1/round-1/numbers.md`): the prompt takes a median of 23.19 s before and 20.94 s after (353.36 and 391.38 tok/s; the after runs 20.42 to 21.66 s). Per timed batch of 2,048 tokens (medians, `SLUICE_SLOW_DIAG=1`): the first batch (dense attention) 3.750 and 3.681 s, the batch at position 2,048 5.834 and 5.287 s, at 4,096 6.078 and 5.424 s, at 6,144 6.142 and 5.398 s. Generation after the prompt: 18.35 and 18.48 tok/s. The reviewer's 4 pairs (loads 2.37 to 2.49) give medians of 23.59 and 20.54 s, and 6.208 and 5.297 s for the batch at 4,096 (`qsa-fix2/K1/round-1/review/numbers.md`).

**A 20,000-token prompt in a fresh process** (no warm-up pass, one run, load 2.47; `qsa-fix2/D2/round-1/cold20k.err`): 55.86 s (358 tok/s), generation 16.3 tok/s. The prefetch read 68.06 GiB of experts during the prompt, and the prompt waited 1.21 s for it. The expert cache reads with `O_DIRECT` ([expert cache](../../dev/expert-cache.md)), so these experts came from the SSD, not from the page cache. The command of the warm 20,000-token run (51.63 s, above) differs from this one only by its warm-up pass.

**Where a later batch's time goes now.** One profiled pair (`SLUICE_GPU_PROFILE=1`, one run each at loads 2.45 and 2.44: a diagnostic, not a speed claim; `qsa-fix2/K1/round-1/numbers.md`): in the batch at position 4,096 the list attention (`lp_attn_tokens`) takes 2.351 s before and 1.599 s after, of a profiled wall of 6.070 and 5.300 s; the next stages do not move (before and after: routed experts 0.997 and 0.998 s, n-gram layer 0.886 and 0.886 s, hyper-connection mixers 0.619 and 0.608 s, DeltaNet 0.570 and 0.569 s). `lp_flash_bench` ([tools](../../dev/tools.md#lp_flash_bench)) times one launch of 256 tokens on made lists and on the real lists of six (layer, position) slices of a picks dump. That dump was recorded in a CPU run of the Unsloth UD-IQ4_XS file on the same 8,192-token prompt (`docs/roadmap/epic-evidence/Q4/6/round-1/run1/eng.sel`), not with antirez's file, which the timing runs use. One session with both binaries, 3 runs, loads 2.48 to 2.49, medians of the runs (`qsa-fix2/K1/round-1/bench-numbers.md`):

| launch of 256 tokens, ms | before | after |
|---|---|---|
| made lists, every group in place | 22.34 | 16.59 |
| made lists, every group gathered | 30.07 | 19.49 |
| real lists, layer 19 from position 4,096 | 27.03 | 18.14 |
| real lists, the six slices | 24.42 to 27.97 | 17.54 to 18.67 |

The split of a launch after the change (the floor is the `empty` case alone, each other part the difference of two made cases): the floor (launch, packing of Q, epilogue) 1.41 ms; softmax, barriers and rescale 6.86 ms; the matrix work with every group in place 9.04 ms (14.39 before); the gather of every group 6.01 ms; the matrix work from local memory 5.93 ms (16.15 before).

**What is still slow.** A later batch of 2,048 tokens takes about 5.3 to 5.4 s, against about 3.7 s for the first batch with dense attention. The first phase still multiplies 16 query columns, because the device refuses matrix operands with 8 (and with 32) columns in that position, and each work-group handles one token, so no key load is shared between tokens.

**Not known.** The rows other than the 8,192-token antirez one are single runs, and the generation figures are over 32 tokens only. The 4,000-token run (9.23 s) is not faster than the single run of the same command after the gather change (9.01 s, another session). Its warm-up pass, which is not timed, had a slow first batch: 13.34 s, where its second batch took 5.69 s and the first batch of the timed pass 3.91 s (`qsa-fix2/D2/round-1/numbers.md`); the cause was not looked into.

### After the gather change (17 and 18 December 2026)

The gather change, commit cc8f64aa ("the gather of the flash list attention copies whole rows, 16 halves a load"), changed how the list attention (`attn_tokens` in `src/sycl/kernels_lp_flash.hpp`) gathers the K rows and V tiles of a group whose cells are not consecutive: since then a lane copies one whole row with 32-byte loads. The results were bit-equal to before: the 12 runs of the before-and-after series below printed the same text, and `lp_flash_bench` compared 18 cases with equal output hashes, of which the 9 `xmx` cases carry the claim (the 9 `nomat` cases do not depend on the keys and values).

Conditions are those of the LP-B3 table below: the GPU (the default), **`--cache-mib 12288`**, the default batch (2048), **drafting at its default (depth 1)**, 32 generated tokens, greedy, AC power, **warm** (`--warm-tokens`), the 1-minute load below 2.5 at the start of every run (read from the run's `.pre` file), under the exclusive quiet lock. The 8,192-token antirez row is the median of the 6 "after" runs of the before-and-after series below (`docs/roadmap/epic-evidence/Q4/longprompt/qsa-fix/F1/round-1/numbers.md`); every other row was one run of the binary of cc8f64aa (a snapshot; `docs/roadmap/epic-evidence/Q4/longprompt/qsa-fix/D1/round-1/numbers.md`, with `*.pre`, `*.err` and `*.kern` of each run, kernel-log lines: none).

| Prompt | Prompt tokens a second (warm) | Prompt time | Generation after it (drafting on) | Runs, 1-minute load at the start |
|---|---|---|---|---|
| 1,314 tokens | 594 | 2.21 s | 16.2 tok/s | 1 run, 2.48 |
| 4,000 tokens | 444 | 9.01 s | 20.2 tok/s | 1 run, 2.44 |
| 8,192 tokens | 371 | 22.08 s | 18.8 tok/s | median of 6 runs, 2.42 to 2.49 |
| 20,000 tokens | 340 | 58.77 s | 16.8 tok/s | 1 run, 2.46 |
| DASLab IQ3_S, 1,314 tokens | 608 | 2.16 s | 26.1 tok/s | 1 run, 2.42 |
| DASLab IQ3_S, 8,192 tokens | 363 | 22.56 s | 26.7 tok/s | 1 run, 2.43 |

**The 8,192-token prompt before and after the change** (antirez, 6 interleaved pairs of the binary before and the binary after, every run at a 1-minute load of 2.42 to 2.49, no slow run by the 1.5 times rule; `qsa-fix/F1/round-1/numbers.md`): the prompt took a median of 41.58 s before and 22.08 s after (197.02 and 371.01 tok/s; the after runs 21.72 to 30.21 s). Per timed batch of 2,048 tokens (medians, `SLUICE_SLOW_DIAG=1`): the first batch (dense attention) 3.577 and 3.636 s, the batch at position 2,048 10.351 and 5.605 s, at 4,096 12.172 and 5.766 s, at 6,144 12.426 and 5.795 s. Generation after the prompt: 17.24 and 18.84 tok/s. The reviewer's 4 pairs give medians of 42.815 and 21.565 s (`qsa-fix/F1/review/timing.md`).

**A 20,000-token prompt in a fresh process** (no warm-up pass, one run, load 2.13; `qsa-fix/D1/round-1/cold20kb.err`): 61.46 s (325 tok/s), generation 16.7 tok/s. The prefetch read 68.06 GiB of experts during the prompt, and the prompt waited 1.18 s for it. The expert cache reads with `O_DIRECT` ([expert cache](../../dev/expert-cache.md)), so these experts came from the SSD, not from the page cache. The command of the warm 20,000-token run (58.77 s, above) differs from this one only by its warm-up pass.

**Where a later batch's time went after the gather change.** One profiled pair (`SLUICE_GPU_PROFILE=1`, one run each at loads 2.38 and 2.48: a diagnostic, not a speed claim; `qsa-fix/F1/round-1/numbers.md`): in the batch at position 4,096 the list attention (`lp_attn_tokens`) took 9.378 s before and 2.267 s after, of a profiled wall of 13.170 and 6.158 s; the next stages barely moved (before and after: routed experts 0.979 and 1.008 s, n-gram layer 0.884 and 0.957 s, hyper-connection mixers 0.640 and 0.634 s, DeltaNet 0.620 and 0.634 s). `lp_flash_bench` ([tools](../../dev/tools.md#lp_flash_bench)) timed one launch of 256 tokens on made lists (`consec`: every group in place; `scatter`: every group gathered) and on the real lists of six (layer, position) slices of the picks dump of the Unsloth UD-IQ4_XS CPU run described above (layers 3, 19 and 39, positions 2,304 to 7,936). Two series of the same script and cases, 3 runs each, medians of the runs: the bench measurement before the change (17 December 2026, loads 2.43 to 2.45; `qsa-fix/M1/round-1/numbers.md`) and one after it (18 December 2026, loads 2.45 to 2.49; `qsa-fix/D1/round-2/numbers.md`).

| launch of 256 tokens, ms | before | after |
|---|---|---|
| made lists, every group in place | 26.28 | 22.43 |
| made lists, every group gathered | 137.20 | 30.34 |
| real lists, layer 19 from position 4,096 | 111.50 | 27.50 |
| real lists, the six slices | 82.36 to 117.77 | 25.35 to 28.47 |

Within each series, a launch on the real lists took 3.13 to 4.48 times the in-place launch before the change and 1.13 to 1.27 times it after (layer 19 from position 4,096: 4.24 and 1.23 times). The split of a launch (the floor is the `empty` case alone, each other part the difference of two made cases), before and after: the floor (launch, packing of Q, epilogue) 1.27 and 1.12 ms; softmax, barriers and rescale 9.91 and 7.26 ms; the matrix work with every group in place 15.67 and 14.47 ms; the gather of every group 114.84 and 6.10 ms; the matrix work from local memory 11.75 and 16.28 ms. The gather was most of a launch before the change and about a fifth of the all-gathered launch after it. (A 2-repetition check of the output hashes without a load record, `qsa-fix/F1/round-1/hashcmp.log`, is the evidence that the results are bit-equal, not a timing.)

**Not known.** One after run of the series took 30.21 s against 21.72 to 24.57 s for the other five (its batch at 6,144 took 9.807 s); the cause is not known. The rows other than the 8,192-token antirez one are single runs, and the generation figures are over 32 tokens only.

The table and the paragraphs below are the LP-B3 measurement (16 December 2026, and 15 December for the 6 GiB runs), before the gather change.

### The LP-B3 measurement (before the gather change)

Antirez's file (`Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf`) on the GPU (the default), the sparse selection and the list attention on the device (on by default for `-c` above 2,051), on AC power, **`--cache-mib 12288`** (the setting of the test runbook), the default batch (2048), **drafting at its default (depth 1)**, 32 generated tokens. One run each (the timing rules' snapshot), **warm**: `--warm-tokens` decodes the same prompt and 32 tokens first, then the state is reset and the prompt is timed with the expert cache warm. Evidence `docs/roadmap/epic-evidence/Q4/longprompt/laptop/round-2/logs/t12/` (load and clock before each run in `*.pre`, stderr in `*.err`, kernel-log lines `*.kern`: none). The 1-minute loads at the start of these runs were 2.84 to 2.99: the load test of that time accepted any load under 3.0 (the timing rules of [testing](../../dev/testing.md) now ask for a load below 2.5).

| Prompt | Prompt tokens a second (warm) | Prompt time | Generation after it (drafting on) |
|---|---|---|---|
| 1,314 tokens | 589 | 2.23 s | 16.5 tok/s |
| 4,000 tokens | 258 | 15.5 s | 16.4 tok/s |
| 8,192 tokens | 179 | 45.8 s | 16.2 tok/s |
| 20,000 tokens | 150 | 133.1 s | 13.9 tok/s |
| DASLab IQ3_S, 1,314 tokens | 568 | 2.31 s | 23.8 tok/s |
| DASLab IQ3_S, 8,192 tokens | 178 | 46.1 s | 21.2 tok/s |

In LP-B3 the warm prompt speed fell with the length, as it should for an attention that selects and reads more: 589 tok/s at 1,314 tokens, 179 at 8,192, 150 at 20,000. **The 1,314-token prompt is unchanged since Q4.10k-a** (2.0 to 2.2 s warm at 12 GiB): a first table of this step at `--cache-mib 6144` showed 366 tok/s (3.59 s) for it, which was the smaller cache and one slow run, not a commit. The reviewer's numbers for the same warm 1,314-token command: 6 GiB 2.8 to 3.0 s (the executor's own run 3.59 s), the default 8 GiB 2.5 s, 10 GiB 2.3 s, 12 GiB 2.0 to 2.2 s (undrafted 2.0 s, drafted 2.2 s: drafting adds at most about 0.15 s to the prompt); no commit since Q4.9f changed it (`round-1b`'s `review/` evidence). **Give `--cache-mib 12288` or more for the test.** The 6 GiB cost is probably the read-ahead's waits (2.6 s against 2.2 s over the run), a hypothesis.

**The earlier 8K figures of this step (121 tok/s, generation 11 tok/s, DASLab 8K: `round-1/logs/dl2`) are cold runs**: a fresh process (the expert cache empty), `-b 512`, `--draft-max 0`, no warm-up; cold, DASLab's 8K prompt read 59.8 GiB of experts from the SSD (hit rate 56%, 20.5 s of I/O), and the first antirez 20K run, cold at `-b 512`, took 212.8 s (94 tok/s, 268 GiB read, `round-1/logs/g1`); warm the prompt reads almost nothing (the warm 8K run: 0 expert misses in its batches). Where the 8K prompt's time went on 15 December 2026, before the gather change (6 GiB run, `round-1b/logs/t2/az-8192-diag.err`, `SLUICE_SLOW_DIAG=1`): the first 2,048-token batch (dense attention) took 4.3 s, the three batches past 2,051 (selection and list attention) 11.9 to 14.6 s each, with no expert misses and the host waiting 10 ms for the GPU at the end of each: the time was the GPU's compute (after the gather change, on 17 December 2026, those batches took about 5.6 to 5.8 s; after the 8-row phase 3, on 18 December 2026, about 5.3 to 5.4 s; both above). At 6 GiB, generation right after the 8K prompt was 16.4 tok/s drafted and 11.7 tok/s with `--draft-max 0`. LP-B3 measured no per-kernel split; `SLUICE_GPU_PROFILE=1` now prints a per-stage table for each qwen4exp batch of 256 tokens or more ([gpu-backend](../../dev/gpu-backend.md)). LP-B3 tuned nothing; the gather change of commit cc8f64aa and then the 8-row phase 3 of commit bd419e06 changed the list attention (above).

**Not slower where nothing changed, but not a warm comparison** (`round-1b/logs/t1/`, 1,314 tokens at `-b 512`, `--draft-max 0`, `-c 8192`, 6 GiB cache): the base (dcc618b1, 9 runs) and the new binary (8 runs) give 182.2 and 182.3 tok/s, generation 9.84 tok/s for both. These runs were **cold-ish and I/O-bound** (prompt hit rate 42%, 18.7 GiB read), so the comparison shows that the step changed nothing there, not the warm speed; the warm comparison is the reviewer's, above. The series' loop index was clobbered by the load wait, so it was not the planned 10 pairs.

**Correctness against the reference** (CPU and GPU, `tests/test_q4_forward.sh`, standard factor 2, with the reference's tie-order sample `i`, [testing](../../dev/testing.md#qwen4-reference-noise-floor-and-thresholds)): Unsloth 8K and 20K, antirez 8K and 20K pass on the GPU, antirez's 8K KL median with a user-approved entry (factor 3 for that one check, 2026-12-23: 2.3813e-03 with sluice's own BF16 kernels against the limit 2.9718e-03; it fails factor 2's 1.9815e-03, which on the GPU only the run with oneMKL, 6.05e-4, had been shown to meet); on the CPU all pass but antirez's 20K KL median (3.41e-2 against the limit 2.42e-2), which has a lead-approved entry (factor 3 for that one check). Device losses: 1 in 45 long-prompt GPU runs (`docs/roadmap/epic-evidence/Q4/longprompt/laptop/round-1b/device-loss.md`: runs of the sparse path on the real files, counted from the run scopes; the loss was the first antirez 20K run).

## Qwen4 generation speed to expect (the gate, 16 December 2026)

Since 23 December 2026 the generation speeds to expect are in [Qwen4 speeds with the own BF16 kernels as the default](#qwen4-speeds-with-the-own-bf16-kernels-as-the-default-23-december-2026-measured) (10 runs a file with the own BF16 kernels); this section is the gate's dated record, measured with oneMKL.

At the settings of the user's test (`--cache-mib 12288`, drafting at its default, the 1,314-token prompt `p1314.ids`, warm, greedy, 64 generated tokens, AC power), expect **about 14 tok/s on antirez's file and about 22 tok/s on DASLab IQ3_S**. The higher figures in the two sections below are single runs of another day.

| Measurement | antirez Q4_K | DASLab IQ3_S |
|---|---|---|
| The gate's snapshot (e5b1f6d9, 2 runs; `docs/roadmap/epic-evidence/GATE/round-1/numbers.md`) | 13.2, 13.7 | 19.6, 21.8 |
| The same command, Q4.9f's binary (dcc618b1), 2 runs | 15.1, 13.7 | 22.2, 22.4 |
| The same command, the gate's binary (e5b1f6d9), 2 runs | 14.6, 13.8 | 21.9, 22.3 |
| Q4.9f's own command (256 tokens, `-c 4096 --cache-mib 8192`), Q4.9f's binary, 2 runs | 14.4, 13.3 | 22.4, 22.5 |

Unsloth UD-IQ4_XS with Unsloth's BF16 table, the gate's snapshot (the same settings, 2 runs): prompt 536 and 550 tok/s, generation 21.4 and 21.9 tok/s.

With DASLab's IQ3 files the text of a fresh server turn can differ from `sluice --chat` ([batch size and bits](../../dev/sycl-kernels.md#batch-size-and-bits-measured-at-m12); the speeds are not affected).

The comparison (`docs/roadmap/epic-evidence/GATE/fix/round-1/generation.md`) found no difference between the two binaries and no cost of the sparse path at a short context. Q4.9f's own command gave 15.05 and 23.66 on 15 December and the figures above on 16 December, so the gap is on the machine's side. Which condition of the machine makes it is not established.

## Qwen4 MTP drafting on the GPU (Q4.9f)

One run each on the laptop, 15 December 2026, AC power, load below 2 at the start of each run: a snapshot, not a timing series (no repeats, no band). Greedy, 256 tokens after the 1,314-token prompt (`tests/data/bench/long.ids`), warmed with 1,442 tokens, `-c 4096 --cache-mib 8192`, the draft head on the GPU.

| File | `--draft-max` | Generation, tok/s | Accepted | Peak RSS, GiB | Text equal to drafting off |
|---|---|---|---|---|---|
| antirez Q4_K | 0 | 12.4 | | 13.9 | |
| antirez Q4_K | 1 | 15.0 | 79% | 14.7 | yes |
| DASLab IQ3_S | 0 | 19.3 | | 12.0 | |
| DASLab IQ3_S | 1 | 23.9 | 87% | 12.7 | yes |
| DASLab IQ3_S | 2 | 20.4 | 71% | 12.8 | yes |
| DASLab IQ3_S | 4 | 19.3 | 53% | 12.9 | **no** |
| Unsloth UD-IQ4_XS | 0 | 18.4 | | 11.5 | |
| Unsloth UD-IQ4_XS | 1 | 20.3 | 73% | 12.4 | yes |

- **Acceptance is not comparable across files:** DASLab's file carries Qwen's newer head, antirez's the older one.
- **DASLab at `--draft-max` 3 or more can change the text.** A verify batch is the draft depth plus one row, and for DASLab's IQ3 files a batch of 4 rows or more does not give the single-token bits ([batch size and bits](../../dev/sycl-kernels.md#batch-size-and-bits-measured-at-m12)). With the few-member kernel off (`SK_EXP_NOMV=1`) depth 4 gave the same text as depth 0.
- **Prompt rate** was between 445 and 592 tok/s over these runs with no pattern by depth.
- **Memory of drafting at depth 1:** 63 MiB of rollback snapshots and 0.16 GiB more activations; peak RSS 0.7 to 0.9 GiB above the run without drafting.
- **The profile's `draft_max` is 1** (user decision after the Q4.9f review): one draft a step gains 10 to 28% on the GPU in the runs here and the reviewer's, and 13 to 15% on the CPU (Q4.7). Depth 2 and more stay a flag.

Reviewer's snapshot, same settings, one run each, load 1.89 to 1.98, 15 December 02:31 to 02:47 (acceptance at depth 1 and 2 in brackets; output identical to depth 0):

| File | depth 0 | depth 1 | depth 2 |
|---|---|---|---|
| antirez Q4_K | 11.74 | 15.05 (79%) | 13.60 (68%) |
| DASLab IQ3_S | 20.49 | 23.66 (87%) | 20.64 (71%) |

Depth 2 is worth about +16% on antirez and +1% on DASLab, below depth 1 on both. These are single runs, not a timing series.
