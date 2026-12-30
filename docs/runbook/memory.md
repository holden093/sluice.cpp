# Runbook: Memory and power settings

The words that this page uses (expert cache, governor, idle release, preload, KV cache) are in the [glossary](../glossary.md).

## Choose the memory settings

1. If the machine is shared with a desktop, use the governor. In `sluice-server` (and auto-started `sluice-agent` / `sluice-cli`) on the GPU, it is on by default, so you give no flag. In a one-shot benchmark run, give `--mem-target-gib 16`. See [The governor](#the-governor).
2. If the machine is idle and you want the fastest long prompts, use `--cache-mib 8192` or a larger value. Prefetch is on for GPU prompt batches of 1,024 tokens or more, with the governor or without it.
3. Do not give both options. `--mem-target-gib` replaces `--cache-mib`.
4. If you give neither option in a CPU run (`--cpu`), the expert cache is fixed at 8192 MiB (the default `cache_mib`). Prefetch is on, as with any fixed cache. In `sluice-server` on the GPU, the memory governor is on instead.
5. If the run stops with `expert cache of N MiB is too small`, raise `--cache-mib` ([Troubleshoot](troubleshooting.md#troubleshoot)).
6. Choose the context with `-c` (default 32768). For Qwen4 with drafting (its default), the KV cache takes about 25 KiB per token of context (0.8 GiB at `-c 32768`, 3.2 GiB at `-c 131072`). Speed falls as the context fills.
7. Leave `-b` at its default of 2048, unless you have measured a better value. A larger batch reads each expert once per batch. Qwen4 on the GPU holds the n-gram rows of a batch twice in GPU working memory (the second buffer is for the rows of the next prompt batch, read ahead): `-b` x 16 x 128 x 4 bytes each, 16,777,216 bytes (16 MiB) at the default `-b 2048`. The start-up line `gpu ... GiB activations` includes both.
8. Leave `-t` alone. The default is the discovered P-cores when the GPU backend decodes (4 on Lunar Lake; 8 threads were as fast in runs with a cache of 8192 MiB or the governor, and the E-cores stay free; the cache-miss reads run on separate reader threads that use all cores, so a small cache does not need `-t 8` either) and all physical cores with `--cpu` or in a CPU-only build (8 on Lunar Lake). `-t N` and the config key `threads` change the count; `--cpus LIST|all` (config key `cpus`) chooses which CPUs the worker pool uses, and `--no-pin` disables pinning.
9. For the package power cap and the cache size for daily use, see [Recommended settings](#recommended-settings-power-cap-and-cache-and-the-power-sweep).
10. `--draft-p-min F` (default 0, as in llama.cpp) stops a draft below that top probability. Leave it at 0 unless you tune drafting. Qwen4 drafts at depth 1 by default ([settings](settings.md#settings-and-presetsname-keys)). With `--draft-max N` every step drafts N tokens: the numbers of this chapter (+13 to 15% at `--draft-max 1` and the rest of item 9) were measured in that mode, which is the default. `--draft-cost on` (config key `draft_cost`) lets a cost model choose the depth of each step with N as its upper bound (it measures the verify batches and the head, drafts nothing when drafting does not pay, and one plain step in 64 refreshes its numbers; `--stats` prints what it measured). It is off for every model and preset. The output is the same either way.

    The verify and rollback steps of drafting run on the GPU ([GPU backend](../dev/gpu-backend.md) explains how). Current Qwen4 measurements are in [Results](../results.md). Greedy output and seeded sampled output equal the output without drafting. (Earlier historical drafting sweeps are archived in [history](../history/2026-11-sycl/results.md).)

## The governor

The governor keeps the process near a target size. It makes the expert cache smaller when the context grows or when the system runs short of memory. It makes the cache larger again, slowly.

- Pressure means one of two things: available memory under 1.5 GiB, or memory stall time at or above 5% (the 10-second average `full avg10` of `/proc/pressure/memory`).
- That average stays high for seconds after a short stall. So after a change of the cache size, it counts again only if the stall counter (`total`) has grown by 5% of the time since that change (of 10 seconds at most). One stall is one step.
- For the first 20 seconds after the default governor starts, memory stalls alone do not shrink the cache from its starting budget. This keeps model load stalls from shrinking the cache before work begins. Available memory under 1.5 GiB still shrinks the cache at once, and ends that 20-second wait.
- Prefetch is on with the governor. The warm prefill is within 3% of a fixed cache of the same size. With prefetch off, it was 30 to 37% slower.

### The default in server mode

In `sluice-server` (and auto-started `sluice-agent` / `sluice-cli`) on the GPU, the governor is on by default. This holds when you give neither `--mem-target-gib` nor `--cache-mib`, on the command line or in `config.json`. The `cache_mib` of a preset does not count. Then:

- The target is 24 GiB for the whole process, or 75% of RAM on a smaller machine.
- The budget of the governor starts at 8192 MiB. With background growth on (the default, [Start small](#start-small)), the cache itself is loaded at the start from the idle floor up to that budget. The governor grows the budget by 5% every 5 s after 30 s without pressure, up to what the target and the free memory allow, and it grows only at its ticks inside a forward pass (a prompt batch or a generated token), so an idle session does not grow the cache. It also runs when the cache regrows (at the start, and after an idle release) and, with background growth off, at model load; those calls can shrink the budget and, with the default idle release of 300 s, never grow it. With `--idle-release` below 60 s, one 5% step is possible: the governor restarts its 30 s wait only after a gap of more than 60 s between two ticks, so after a short idle time the regrow can find the wait already over. If the first forward pass comes more than 60 s after the last tick, the 30 s wait without pressure starts again. So a wait before the first prompt grows nothing and shortens nothing: growth starts about 30 s into the turns, and again after any pause of more than 60 s. The governor shrinks the budget under pressure.
- `--mem-target-gib 0` turns the governor off. The cache is then fixed at `--cache-mib`, as before.
- `--cache-mib N` also keeps the fixed cache.
- A one-shot run (`-p`, `-f`, `--tokens`) keeps the fixed cache unless you give `--mem-target-gib`.

### Cgroup limits

A cgroup limit counts as the memory that the process has. At every tick, the governor does this:

- It reads `memory.max` and `memory.high` of its own cgroup and of every ancestor (cgroup v2). On the host, it finds the directory through `/proc/self/cgroup` under `/sys/fs/cgroup`. The value `max`, or a missing file, means no limit.
- It takes the smaller of two values: MemAvailable, and the room that the limits leave (the limit minus `memory.current`).

In a container, the path in `/proc/self/cgroup` can start with `/..`, which means that the own cgroup is outside the cgroup namespace of the container (for example a systemd scope that you start inside distrobox). sluice then looks at `/proc/self/mountinfo` for a cgroup2 mount of the host's tree (a mount whose root is only `/..` components, as distrobox and toolbox make). It finds the namespace root in that tree by its inode, goes up to the own cgroup, and reads the limits of the own cgroup and of its ancestors as on the host. If it finds no such mount, it prints one warning, `the memory limit of this process's cgroup (...) is outside this cgroup namespace and the host's cgroup tree was not found, so it is not used`, and it uses only the limit of the namespace root and the available memory of the system. In that case, set `--mem-target-gib` or `--cache-mib` yourself, a few GiB below the memory that you want the program to use.

The default target is 75% of the smaller of RAM and the smallest `memory.max` or `memory.high`. A default session in a 16 GiB scope targets 12 GiB. Before this rule, a target of 24 GiB let the OOM killer of the scope end the session after 3 minutes, while the system had 6.7 GiB free.

An explicit target above 75% of the limit of the cgroup is lowered to that value, with one warning line. A 16 GiB target in a 16 GiB scope was killed by the kernel after 7 s before this rule. The cache also never grows into the last 1.5 GiB of the room of a cgroup.

### What the governor does to the cache

In the order of importance:

1. It resizes the cache only between two decodes. If a limit arrives in the middle of a forward pass, it applies when the decode is done.
2. It ignores changes of less than 128 MiB, because the process memory moves by tens of MiB from tick to tick.
3. It does nothing when the limit is unchanged. (The old code waited for the read-ahead on every tick.)
4. It keeps the pools that hold every expert of their layers at their full size, whatever the budget. This model has two odd-sized groups of 3 layers. The other pools share what is left.

`--stats` shows the effect: `governor N calls (X ms in all), M ticks read the system (Y ms in all), K resizes of the cache` and `pools 0: A of B slots 1: 512 of 512 slots (all) ...`.

## Restore points of the server

The server keeps the state of the conversation at the end of each message ("restore points"), so that a client that goes back in the conversation does not make the model read the history again. One point of Qwen4 holds about 63 MiB at the default context of 32768 (about 67 MiB at 1,048,576; computed from the model's dimensions, not yet measured; the formula is in [the server's page](../dev/server.md#the-real-engine)). The key `restore_points_mib`, or the flag `--restore-points-mib` of [`sluice-server`](server.md) (default 512), limits the bytes of all points: with the default the server keeps about 8.

Without the governor (the CPU build, `--cache-mib`, or `--mem-target-gib 0`) the points are paid for by the expert cache when the server starts: it loads the cache with `cache_mib - restore_points_mib` (with the default profile 8192 - 512 = 7680 MiB), so the points never sit on top of the cache. When `cache_mib` is too small for the smallest cache plus the points, the cache stays at its smallest size, the points get what is left (possibly nothing) and the log says so. With the governor the points are part of the process memory that the governor keeps at the target (next section). A budget of 0, or one that is smaller than one point, gives no points and every turn starts from the start. The status shows `restore_points` (count, bytes, budget, bytes of one point).

## Memory in the server

[`sluice-server`](server.md) enables these memory features with the same flags, `config.json` keys, and defaults:

- **The governor.** On the GPU, without `--cache-mib` and `--mem-target-gib`, it is on with the default target above; the CPU build runs it only with `--mem-target-gib`. It looks at the memory between the layers of a forward pass, and at the end of every turn. It does not look while no request runs. Memory stalls during the first 20 seconds after the default governor starts do not shrink the cache from its starting budget, while available memory under 1.5 GiB still shrinks it at once. Give a fixed `--cache-mib` (for example 12288, as in the [test runbook](test.md)) when you want a fixed cache size.
- **What it takes, in this order.** First the expert cache, down to its smallest size (`--idle-floor-mib`, or the experts of one layer for each pool). Then restore points: the oldest after the first go first, the first one (the system prompt and the tools) last. It takes points when the target cannot hold the smallest cache and all of them, and, under memory pressure with the cache already at its smallest, at least one at each further step. The cache never goes below its smallest size. A turn that asks for a point that is gone starts from the start; it is slower, and its answer is the same. The log says `memory governor: dropped N restore points`.
- **Idle release.** After `--idle-release` seconds without a request (default 300, 0 never) the expert cache is given back. The next request starts the regrow while it is tokenized, and its first forward pass waits for the rest: at most the time of one regrow (about 1.2 to 1.5 s for 8 GiB on the GPU, [What it costs](#what-it-costs)). The restore points stay.
- **Start small and preload** (GPU): controlled by `--grow-background` and `--preload-hot`.
- **What you see.** `GET /v1/sluice/status` has `expert_cache` (size, target, phase, the last actions), `restore_points` and, with the governor, `governor` (target, smallest cache, shrink and grow steps, points dropped).

## Idle release

In `sluice-server` on the GPU, sluice gives the expert cache back after `--idle-release SECONDS` without a request.

- The default is 300. The value 0 means never. A negative or non-numeric value is an error, on the command line and in the config. A one-shot run never releases the cache.
- The GPU imports of the pieces are released too, and the memory returns to the system. `VmLck` falls by the size of the cache: 7.1 GiB at `--cache-mib 8192` (measured).
- `--idle-floor-mib N` sets the size that sluice keeps. The default is the smallest possible size: the experts of one layer for each cache.
- While the cache is released, the status bar shows `cache released N GiB`, and `/stats` says `expert cache  released: N MiB given back while idle ...`.
- `idle_release` and `idle_floor_mib` are also keys in `config.json` ([Unified `config.json`](settings.md#unified-configjson)).
- Set `--idle-release 0` to keep the cache always. Do this on a machine with memory to spare and prompts that must always be warm.

### What brings the cache back

- The first key of a message starts the regrow. A character that is not `/` is such a key. The regrow overlaps the typing, and sluice does not process the prompt before the regrow is done.
- Commands (a line that starts with `/`, for example `/stats`) and escape sequences (arrows, Page Up, the mouse wheel) do not start the regrow, because they do not need the cache.
- A key that you type and then erase starts the regrow.
- After the next idle period, the cache goes back again. After every turn, sluice sets the idle clock and its state again, however the input began. (A bracketed paste or a recalled message begins with ESC.)
- An escape sequence can arrive in two reads (over a slow link). If its parts arrive within 50 ms of each other, sluice does not take it for typing. This is the wait of the interface for the rest of a sequence. A longer gap counts as typing and regrows the cache. The cache then goes back after the next idle period.

### What it costs

The first prompt after a release is cold. Measured at `--cache-mib 8192`, four runs (AC power, PL1 35 W, load 2.1 to 3.0 at the start of each run):

- The regrow of the 113 pieces (7.1 GiB) originally took 3.8 to 4.4 s when pieces requested huge pages (3.6 s at load 7.8 and 5.4 s at load 1.35). With huge pages disabled, it takes 1.0 to 1.5 s (126 to 134 pieces including the third pool, 1.26 to 1.38 s in later checks). Expect 1.2 to 1.5 s.
- If you paste the message and send it at once, the program waits for all of the regrow. Typing hides a part of it.
- After the regrow, sluice reads the experts from the SSD again. A prompt of 1,500 tokens took 3.1 to 3.8 s (410 to 490 tok/s). The same prompt took about 2.45 to 2.9 s warm (560 to 660 tok/s, same runs, the warm turn after the regrow).
- The regrow time goes to the import of the pieces into Level Zero. Originally, the four allocator threads spent 14 to 15 s in total on it (about 130 ms per piece of 64 MiB, because the driver pins and zero-fills the pages, and the pieces asked for huge pages). With huge pages disabled, they spend about 5 to 7 s in total (40 to 55 ms per piece), of which 0.25 to 0.4 s in `mmap` and `mlock`. The regrow itself reads nothing from the SSD.

### Idle release with the governor

- The governor leaves the cache alone while it is released.
- Another program can create memory pressure while the cache is released. The regrow sees it. The regrow stops at what the governor allows then, so the pressure cuts the regrow at once. The first tick after the regrow shrinks the cache further if the pressure goes on. A pause or a regrow never delays a shrink.
- The regrow stops at what the governor allows then (given the memory that the system has free and the memory that the process holds). It does not go blindly to the size before the release. That size is the size that the governor held: a cache that the governor had shrunk does not regrow to `--cache-mib`.
- After the regrow, the 30 s of the governor without pressure start again. The cache therefore does not grow by a step right after a release. They also start again after any pause of more than 60 s between two decodes, because the governor decides growth only inside decodes. There is no background growth while you are away.
- The governor never shrinks the cache below `--idle-floor-mib` or below the experts of one layer for each cache.

## Start small

In `sluice-server` on the GPU, sluice loads the expert cache at the idle floor size (`--idle-floor-mib`, default the experts of one layer for each cache, about 1 GiB). The cache then grows in the background to `--cache-mib` (or to the budget of the governor with `--mem-target-gib`). The server is ready sooner: 0.75 s instead of 1.8 s to accept requests at `--cache-mib 8192`. It was 6 to 8 s before the pieces stopped asking for huge pages (see below). The cache is full about 1 s later.

- Type as soon as you like. If the growth is not done, the first prompt waits for it. This costs what the old load cost. sluice makes no cache piece while the first prompt runs: the background growth makes the pieces of every pool, also of the one that cannot start smaller (the pool of the odd-sized layers is a few full layers; its pieces are made by the same growth). With the governor, later steps that raise the budget make their new pieces inside the prompts that follow (a few at a time, in parallel).
- The growth itself is not capped by the free memory of the machine: a session that starts on a machine already short of memory holds the whole start budget until the governor's first ticks (they come only from forwards) or the idle release. Outside a cgroup only the cgroup room caps the growth.
- The status bar shows `cache growing` meanwhile.
- `--grow-background off` (or `grow_background = off` in the config) loads the full size at the start. A one-shot run always does this.

The pieces do not ask for huge pages. On a machine whose memory is in use, a huge-page fault stalls in compaction and falls back to 4 KiB pages. That made a regrow of 7.1 GiB take 4 s. Without the request, it takes 1.2 s, and the speed is the same.

## Keeping the desktop responsive during load

Model loading uses four defaults so starting sluice on a shared desktop does not freeze the screen or stall memory reclaim:

- **4 KiB pages by default.** Resident weights, the KV cache, GPU activation buffers, and expert cache pieces do not request transparent huge pages (`MADV_HUGEPAGE`). Avoiding huge-page faults prevents direct compaction stalls during load and cache growth without slowing prefill or decode.
- **64 MiB chunked GPU imports.** Fixed buffers imported for the GPU are registered in 64 MiB chunks, yielding the CPU between chunks so the graphics driver never blocks the desktop on one multi-gigabyte import.
- **Dropping weight-load page cache.** Dense model weights and resident draft-head experts are read with `POSIX_FADV_DONTNEED` so reading them into locked memory does not leave gigabytes of duplicate file cache behind. Embedding rows read during inference are left alone.
- **Low-priority, paced background cache growth.** When the server grows the expert cache in the background, the allocator threads run at lowered scheduling priority (without changing the main thread's priority) and pace allocations across the pool. If a prompt arrives before growth finishes, pacing lifts immediately so the request does not wait unnecessarily.

## Preload from the hot list

In `sluice-server` on the GPU, the idle loop fills the free slots of the cache with the most used experts. It starts when the cache has grown. The experts come from `profiles/<arch>.hotlist`. `profiles/qwen4exp.hotlist` is shipped, and `tools/make_hotlist.py` builds lists from routing traces. The loop loads a chunk at a time while waiting for requests, and never during a turn.

- For Qwen4-35B-A3B (`--cache-mib 8192`, desktop drawing), preloading hot experts from the list cuts a cold first prompt significantly (see [Results](../results.md) for current `.sluice` v1 measurements).
- `--preload-hot on|off` sets it (config key `preload_hot`). The default is on when the list exists. If the list is missing, `on` prints a warning.
- The log line `preload: X GiB of the hot list in Y s` shows with `SLUICE_TEST_IDLE_LOG=1`.
- Tests: `SLUICE_TEST_HOTLIST=FILE` replaces the list. `SLUICE_TEST_PRELOAD_SYNC=1` loads all of it before the first prompt.
- One-shot runs keep `--expert-counts` and `--preload-mib`.

## What you get and how to change it

These numbers come from `tools/sweep_mem.py` (see [results](../results.md)).

Interactive runs on the GPU, without flags:

- The prompt is ready in about 0.6 to 1.3 s.
- The budget starts at 8 GiB. The governor grows it slowly while the system is calm. In a 20 GiB cgroup, it reached 15 GiB of locked memory, and generation grew from 20 to 24 tok/s over eight turns, with at least 7 GiB of MemAvailable left.
- The preload makes the first prompt (1.5K tokens) 2.5 s instead of 4.3 s.
- sluice gives the cache back after 300 s without input.

Fixed caches, for comparison:

| Cache | Generation | Locked memory | Other |
|---|---|---|---|
| `--cache-mib 4096` | 13 tok/s | 7.7 GiB | |
| `--cache-mib 8192` | 20 tok/s | 11.5 GiB | |
| `--cache-mib 12288` | 26 tok/s | 15.4 GiB | 7 GiB of MemAvailable left |
| `--mem-target-gib 16` | 27 tok/s from the first turn | starts at 13 GiB | 6.4 GiB of MemAvailable left (measured in a 20 GiB cgroup, before the 75% cap of the cgroup limit) |

To turn a feature off:

- `--mem-target-gib 0` or `--cache-mib N`: no governor.
- `--grow-background off`: full size at load.
- `--preload-hot off`: no preload.
- `--idle-release 0`: no idle release.

A one-shot run (`-p`, `-f`, `--tokens`) and `--cpu` keep the fixed cache of 8192 MiB. (Earlier archived CPU measurements are in [the November 2026 archive](../history/2026-11-epic/results.md).)

## Recommended settings (power cap and cache) and the power sweep

These power-sweep values come from earlier archived runs on 2026-11-17 ([history](../history/2026-11-sycl/results.md), the section on the power and cache sweep). The sweep made one run per cell on a loaded host; read small differences as noise. For current Qwen4 speeds, see [Results](../results.md).

### The three settings

| Use | Package PL1/PL2 | Cache | Generation after 1,314 / at 8K / code d1 (tok/s) | Prefill warm 1,314 / real 8K (tok/s) | RSS | Notes |
|---|---|---|---|---|---|---|
| Default (computer in use) | 25/30 W | `--cache-mib 8192` | 21.6 / 20.4 / 22.7 | 653 / 615 | 13.6 GiB | about 28-30 W, peak 84 C. Generation within 1% of 35/37. Desktop as responsive as without a cap |
| Maximum speed (plugged in) | 35/37 W (as found) | `--cache-mib 10240` | 23.4 / 21.3 / 26.6 | 750 / 589 | 15.6 GiB | peak 87-92 C, fan 3000 rpm. 25/30 with 10240 gives the same generation |
| Quiet | 20/25 W | `--cache-mib 8192` | 19.7 / 18.9 / 20.8 (-9%) | 528 / 514 | 13.6 GiB | about 20 W, 1.0 J/token, peak 80 C, fan 2650 rpm |

- Do not use 15/20 W or below while you use the computer. Generation falls by 23 to 56%. A compile or a memory-heavy task on the desktop takes 2 to 3 times longer than with 25/30, because the CPU and the GPU share the package budget.
- Generation draws 28.5 W at the median at 35/37 (maximum 29.6 W). A cap of 25/30 therefore costs generation next to nothing. It acts in prefill.
- The cache size matters more than the cap: 4096 MiB halves generation. The governor does not cost speed against a fixed cache of the same size: warm prefill was -0.1% (1,314 tokens) and +5.6% (8K) and generation -0.8% to +1.1%, in four alternating pairs at a target of 14 GiB against `--cache-mib 8704` ([results](../results.md)). Before the governor was tuned, it was 30 to 37% slower.

### Set and check the cap

You run these commands. sluice never does.

The package has two RAPL zones, `intel-rapl:0` and `intel-rapl-mmio:0`. Set both. The hardware applies the lower limit.

thermald rewrites the MMIO PL1. It read 20 W at 02:55 and 30 W at 03:23 on 2026-11-17, 28 minutes apart, while the MSR zone stayed at 35/37. The lower zone wins. The effective PL1 is the lower of the two zones. A setting of 25 W holds only while the MMIO PL1 of thermald is at least 25 W. If it reads 20 W, the effective limit is 20 W. Expect a result close to the quiet setting (20/25 W). That case was not measured with the values of thermald, and PL2 differs from the 25 W of the quiet setting. A setting of 35 W is capped at the MMIO value (30 W when thermald sets 30).

```sh
# set 25/30 W on both zones (PL1 constraint_0, PL2 constraint_1)
for z in intel-rapl:0 intel-rapl-mmio:0; do
  echo 25000000 | sudo tee /sys/class/powercap/$z/constraint_0_power_limit_uw
  echo 30000000 | sudo tee /sys/class/powercap/$z/constraint_1_power_limit_uw
done
# check (the values are in microwatts); look again after a suspend/resume or a thermald restart
grep . /sys/class/powercap/intel-rapl:0/constraint_[01]_power_limit_uw /sys/class/powercap/intel-rapl-mmio:0/constraint_[01]_power_limit_uw
```

The effective PL1 is the lower of the two `constraint_0` values in that output. A cap of 25 W is in force when the MSR zone reads 25000000 and the MMIO zone reads 25000000 or more (for example 30000000, as thermald sets it now). If the MMIO value is lower (thermald has set 20 W before), that value is the real cap. In that case, set the cap again, read it back, and read it again before a long job.

The setting is not persistent. A reboot returns the values of the firmware and of thermald, and thermald or the firmware can rewrite the setting. Run the check before a long job. There is no systemd unit for it.

What the zones read, and why:

- The sweep of 2026-11-17 ran with thermald stopped. You stopped it before the run and restarted it after. The sweep started at MSR 35/37 W and MMIO 35/37 W (PL4 96 W).
- With thermald running, thermald sets the MMIO PL1 itself, and the value changes over time. It read 20 W (02:55) and 30 W (03:23) on 2026-11-17. A read-only check after the run, with thermald active again, read 30 W (MSR 35/37).
- To go back to the factory values, write 35/37 to both zones and restart thermald. Thermald can then lower the MMIO PL1 again (it read 30 W after the run). The MSR zone stays at 35/37, and the lower zone wins, so the effective PL1 is then 30 W.
- Writing the MMIO PL1 is redundant while thermald runs, because thermald sets that value itself. A reboot also returns the values of the firmware and of thermald.

```sh
for z in intel-rapl:0 intel-rapl-mmio:0; do
  echo 35000000 | sudo tee /sys/class/powercap/$z/constraint_0_power_limit_uw
  echo 37000000 | sudo tee /sys/class/powercap/$z/constraint_1_power_limit_uw
done
sudo systemctl restart thermald     # it may set the MMIO PL1 back to 30 W
```

The cache size is a flag of sluice: `--cache-mib 8192` or `--cache-mib 10240`.

### Run the sweep again

You start the sweep. Agents never run it with sudo. It needs the charger connected. Start it from your own login, not from a root shell. `sudo` clears the environment, so set the options of the script as `sudo SWEEP_RESULTS=/path tools/sycl/sweep_power.sh ...`.

```sh
tools/sycl/sweep_power.sh --dry-run                 # no root; prints every action in order, restore included
sudo tools/sycl/sweep_power.sh --quick              # about 3-5 minutes: one change to 25/30 W, one cell, restore
sudo tools/sycl/sweep_power.sh --reps 1             # the 2026-11-17 run: 5 limits x 4 caches x 6 cells x 1 rep, 2.0 h (10:30:58-12:30:39); the script's estimate said 3.6 h, so it overestimated here
sudo tools/sycl/sweep_power.sh                      # default 2 reps, about twice that
python3 -I tools/sycl/sweep_summary.py <results-dir>   # the table, as your user; <results-dir> is the one the run printed (`--results DIR`, else `SWEEP_RESULTS`, else its default under the unpublished working-notes tree)
sudo tools/sycl/sweep_restore.sh                    # after a crash: restores the saved values
tools/sycl/sweep_selftest.sh                        # no root: safety self-test on fake powercap trees
```

Safety rules of the sweep:

- During the run, the script writes only `constraint_0/1_power_limit_uw` (PL1/PL2) of the two zones. It reads back each write at once. A refusal or a mismatch aborts the run and restores the values.
- The restore also writes back every value that the script saved: the PL4, the time windows and `enabled`, with the values that it found.
- Before the first write, the script saves the values that it found (zones resolved to their `/sys/devices` directory and name) in a root-owned 0700 directory under `/var/lib/sluice-sweep`. It validates the file with the own check of the restore script. It runs root-owned copies of its two scripts.
- It restores on normal end, error, Ctrl-C, SIGTERM, SIGHUP and SIGQUIT. It ignores signals during the restore.
- It refuses a restore file that is not root-owned, is a symlink, is group-writable or world-writable, or has any path outside the whitelist.
- sluice and all measurements run as your user. Root only reads `energy_uj` and writes those files and its own state directories.
- If something else (thermald) rewrites the limits twice in one limit block, the sweep stops and restores.
- You stopped thermald for the run of 2026-11-17 and restarted it after. Stop it the same way before a new run if you want the same conditions.
