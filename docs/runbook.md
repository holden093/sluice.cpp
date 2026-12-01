# Runbook

For the person who sets up and runs sluice. It assumes you know Linux and a shell, not sluice's code. Every command runs from the repository root. sluice writes its messages and statistics to stderr and the generated text to stdout.

Every error message below begins with `error: ` and ends the run with exit code 1. A run with a bad option prints the usage text and exits with code 2.

## 1. Check the prerequisites

1. Check that the machine runs Linux on an x86-64 CPU.
2. Check the CPU flags.

   ```sh
   gcc -march=native -Q --help=target | grep avxvnniint8
   grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(f16c|fma)$'
   ```

   The build needs AVX-VNNI-INT8 (the code uses `_mm256_dpbssd_epi32`), F16C and FMA. The `gcc` command must print a line with `[enabled]` (on the test machine: `-mavxvnniint8 [enabled]`). Do not test AVX-VNNI-INT8 through `/proc/cpuinfo`: on the test machine the kernel lists `avx_vnni` and not `avx_vnni_int8`, although the feature is enabled. The second command must print `f16c` and `fma`. Without the feature, the build stops with a compiler error (the target option is not enabled for the intrinsic), not with an illegal instruction. An illegal instruction at run time means the binary was built on another machine and copied here; build it on this machine.
3. Check the build tools.

   ```sh
   cmake --version; gcc --version
   ls /opt/intel/oneapi/compiler/latest/bin/icpx; ls /usr/lib64/libze_loader.so.1 /usr/include/level_zero/ze_api.h
   ```

   CMake must be 3.20 or newer. The build needs a C11 compiler (gcc), the Intel oneAPI DPC++ compiler `icpx` with its runtime and UMF (`/opt/intel/oneapi`, or the directory in `-DSLUICE_ONEAPI_ROOT=` or in `$ONEAPI_ROOT`, or `icpx` on `PATH`), and the Level Zero loader and headers (package `level-zero-devel` on Fedora). The paths above are the Fedora ones. If one is missing, `cmake -S . -B build` stops and names what it did not find. Without oneAPI, build a CPU-only sluice with `-DSLUICE_SYCL=OFF` (section 3); every run is then on the CPU.
4. If you want the GPU path (the default), check that Level Zero sees the GPU.

   ```sh
   ls /dev/dri/renderD*; /opt/intel/oneapi/compiler/latest/bin/sycl-ls
   ```

   `sycl-ls` must list a `level_zero:gpu` device (on the test machine the Arc 140V). sluice uses the first Level Zero GPU. The device code is compiled ahead of time for Lunar Lake / Xe2 (`SLUICE_SYCL_TARGET`, section 3).
5. If the GPU is missing, sluice prints `note: no SYCL GPU (...), decoding on the CPU` and runs on the CPU. Add `--cpu` (section 4) to run on the CPU on purpose.
6. The routed-expert slots and the activations are locked memory that Level Zero imports. If imports fail, check the locked-memory limit (`ulimit -l`).
7. Check the free disk space for the model file (18.2 GB for the tested file).

   ```sh
   df -h models
   ```

8. Check the free RAM.

   ```sh
   free -h
   ```

   The test machine has 32 GiB. Sluice locks the memory it uses (`mlock2`). If that fails it prints `warning: mlock2 failed (...), memory can be swapped`; in that case raise the locked-memory limit (`ulimit -l`) or accept that the memory can be swapped.

## 2. Get the model file

1. Use the file `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`. It is the only file the project tests, and the tests expect it at `models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`.
2. Download the file `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (18.2 GB) from <https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF> and put it in `models/`.
3. After section 3, check that the file is a readable GGUF file by dumping the prompt's token ids.

   ```sh
   build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf -p "hello" --dump-tokens /dev/stdout
   ```

   It reads the header and the tokenizer, prints token ids, one per line, and exits without loading the weights. A file that is not GGUF stops with `error: <path> is not a GGUF file`. The architecture check (`only the qwen35moe architecture is supported`) happens when the model loads, in a normal run.

## 3. Build

1. Configure. A plain configure builds the SYCL backend: it picks gcc for the C sources and `icpx` for `src/sycl/*.cpp`, finds the oneAPI runtime and UMF, and sets the flags that the results depend on (`-no-intel-lib=libimf`, `-foffload-fp32-prec-div`/`-sqrt`, `-fp-model=precise`, ahead-of-time device code for `SLUICE_SYCL_TARGET`, default `intel_gpu_lnl_m`; the `-DSLUICE_SYCL_TARGET=` empty value gives a JIT build). Add `-DSLUICE_TEST_MODEL=<gguf>` for the model tests (section 8), `-DSLUICE_ONEAPI_ROOT=<dir>` to search another oneAPI install. If oneAPI is not found, cmake stops with a message naming what is missing.

   ```sh
   cmake -S . -B build
   ```

   For a CPU-only sluice without oneAPI: `cmake -S . -B build -DSLUICE_SYCL=OFF`. It builds `src/sycl/gpu_stub.c` instead of the SYCL backend and prints `note: this build has no GPU backend, decoding on the CPU`.

2. Build.

   ```sh
   cmake --build build
   ```

3. Check that `build/sluice` exists and that running it without arguments prints the usage text.

   ```sh
   build/sluice
   ```

4. The binary records the oneAPI library directories as an RPATH (and links `libumf` and `libhwloc`, which the Level Zero adapter needs and cannot find otherwise), so it runs without `LD_LIBRARY_PATH`. Check with `readelf -d build/sluice | grep RPATH`. If you move the oneAPI install, configure again. A build directory made by an older checkout (it has the old option names in its cache) should be reconfigured from scratch (`rm build/CMakeCache.txt`).

## 4. First run

1. Run a short prompt with statistics.

   ```sh
   build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --chat -p "Why is the sky blue?" -n 128 --cache-mib 8192 --stats
   ```

2. If you have no usable GPU, add `--cpu`.
3. Read the start-up lines on stderr. A GPU run prints one line `gpu         <device name> (SYCL), <n> GiB activations, ...`.
4. Wait for the text. The first run reads experts from NVMe and is slower than later runs; the file system keeps no cache for it, because sluice reads with `O_DIRECT`.
5. Read the `--stats` block that follows the text. Each line is below.

| Line | Meaning |
|---|---|
| `load` | Seconds to open the model and set up. |
| `first token` | Seconds from process start to the first generated token. |
| `prompt` | Prompt tokens, seconds and tokens per second. |
| `generation` | Generated tokens, seconds and tokens per second. |
| `resident` | GiB of fixed tensors and recurrent state held in RAM. |
| `cache` | GiB of the expert cache in use, and its size. |
| `experts` | Expert cache hit rate, with hits, misses and evictions. |
| `nvme reads` | GiB read from the drive, I/O seconds, and GB/s. |
| `prefetch` | Experts prefetched, GiB, seconds the readers were busy, how many were used, and seconds the decoding thread waited for unfinished reads (`waited`; the prefetch does not block the decoding thread, so `waited` below the seconds means the reads overlapped GPU work). It is 0 on the CPU path, for prompts under 1,024 tokens, and with `--mem-target-gib`. |
| `prompt`, `generation` (second pair) | Hit rate, GiB read and I/O seconds for each phase. |
| stage table | Seconds and share of the prompt and of generation per stage (`embed`, `routing`, `experts`, `shared`, `deltanet`, `attention`, `lm_head`, `io`, `gpu`, `sampling`, `other`, `mtp head`), then four sub-timers in parentheses. |
| `pool` | Thread-pool runs and the percentage of time the workers were busy, for prompt and generation. |
| `peak rss` | Highest resident memory of the process, in GiB. |
| `draft` | With `--draft-max`: drafted and accepted tokens and the acceptance rate. |
| `governor` | With `--mem-target-gib`, in one-shot runs only (`-p`, `-f`, `--tokens`); `-i` and `--tui` print no such line at exit: the target, the cache size now and at its lowest, shrinks, grows and the highest process memory seen (RSS, plus the SYCL cache pieces, which are outside RSS); a second line gives the governor's calls and its ticks (time spent reading the system) and how many times it resized the cache. |
| `pools` | The expert cache's pools (layers with the same expert size share one): each one's slot limit of its most; `(all)` when it holds every expert of its layers. |
| `preload` | With expert counts in use: GiB preloaded and seconds. |
| `prompt cache reused` | With `--prompt-cache`: tokens reused, GiB written, seconds, checkpoints. |
| `memory by kind` | Where the memory is (printed after the stage table and in `/stats`): for each kind the GiB resident now and allocated: resident weights, recurrent state, the unused tail of the resident region (locked too), MTP head experts (with `--draft-max`), KV cache (resident grows with the context: only touched pages are locked), rollback snapshots (drafting; locked memory with the GPU backend, listed as `snapshots (drafting, heap)` and not counted as locked on `--cpu` and in a CPU-only build), expert cache, activations (GPU), the scratch arena (a 64 GiB virtual reserve), other host buffers and, with `--prompt-cache`, the prompt-cache checkpoints. Two sum lines follow: the allocated bytes of the locked kinds against `VmLck` (a locked range counts whole in `VmLck`, so they agree to the page: measured +0.00 GiB) and the resident bytes of all kinds against `VmRSS`, each with the difference; the `VmRSS` difference (about 0.2 to 0.3 GiB) is what is not counted: the tokenizer tables, the profile and settings, the C library's heap overhead, the binary and its libraries, the GPU runtime and the page cache of file reads. `other host buffers` counts the model's own heap arrays (attention scores, token list, layer, slot and schedule arrays, the cache maps) and the GPU backend's (heat, keys, handoff arrays). The last line counts the GPU imports (live regions, GiB, imported minus released): they are views of the locked memory above, not extra memory, and equal `VmLck`. |

## 5. Choose the memory settings

1. If the machine is shared with a desktop, use `--mem-target-gib 16`. Sluice keeps the process near 16 GiB, shrinks the expert cache as the context grows or the system runs short of memory (available memory under 1.5 GiB, or memory stall time at or above 5%), and grows it back slowly. Prefetch is on (since E5.5; the governor's warm prefill is within 3% of a fixed cache of the same size, it was 30-37% slower with prefetch off). **In `--tui` and `-i` on the GPU the governor is on by default** (E5.5): when you give neither `--mem-target-gib` nor `--cache-mib` (on the command line or in the config file; the presets' own `cache_mib` does not count) the target is 24 GiB for the whole process, 75% of RAM on a smaller machine, the cache starts at 8192 MiB and grows by 5% every 5 s after 30 s without pressure up to what the target and the free memory allow, and shrinks under pressure. `--mem-target-gib 0` turns it off (a fixed `--cache-mib` cache, as before); **a cgroup limit counts as the memory the process has:** the governor reads `memory.max` and `memory.high` of its own cgroup and of every ancestor (cgroup v2, found through `/proc/self/cgroup`; `max` or a missing file is no limit) and takes the smaller of MemAvailable and the room they leave (limit minus `memory.current`), at every tick, and the default target is 75% of the smaller of RAM and the smallest `memory.max` or `memory.high` (a default session in a 16 GiB scope targets 12 GiB; before this a 24 GiB target let the scope's OOM killer end it after 3 minutes while the system had 6.7 GiB free); `--cache-mib N` also keeps the fixed cache. A one-shot run (`-p`, `-f`, `--tokens`) keeps the fixed cache unless you give `--mem-target-gib`.
2. If the machine is idle and you want the fastest long prompts in a one-shot run, use `--cache-mib 8192` (or a larger one). Prefetch is on for GPU prompt batches of 1,024 tokens or more, with the governor or without.
3. Do not give both options. `--mem-target-gib` replaces `--cache-mib`.
   **What the governor does to the cache, in the order it matters (E5.5):** it resizes the cache only between two decodes (a limit asked for in the middle of a forward is applied when the decode is done), ignores changes of less than 128 MiB (the process memory moves by tens of MiB from tick to tick), does nothing when the limit is unchanged (the old code waited for the read-ahead on every tick), and keeps the pools that hold every expert of their layers (the two odd-sized groups of this model: 3 layers) at their full size whatever the budget; the others share what is left. `--stats` shows the effect: `governor N calls (X ms in all), M ticks read the system (Y ms in all), K resizes of the cache` and `pools 0: A of B slots 1: 512 of 512 slots (all) ...`.
4. If you give neither option in a one-shot run (`-p`, `-f`, `--tokens`) or with `--cpu`, the expert cache is fixed at 8192 MiB (the profile's top-level `cache_mib`, 6144 before E4b), and prefetch is on, as with any fixed cache. In `--tui` and `-i` on the GPU the memory governor is on instead (item 1).
   **Idle release.** In `--tui` and `-i` the expert cache is given back after `--idle-release SECONDS` without input while no turn runs (default 300; 0 = never; a negative or non-numeric value is refused, on the command line and in the config; a one-shot run never releases). The GPU imports of its pieces are released too and the memory returns to the system (`VmLck` falls by the cache: 7.1 GiB at `--cache-mib 8192`, measured). `--idle-floor-mib N` sets the size it keeps (default: the smallest it can be, one layer's experts per cache). While released the status bar shows `cache released N GiB` and `/stats` says `expert cache  released: N MiB given back while idle ...`. **What brings it back:** the first key of a message (a character that is not `/`) starts the regrow, so it overlaps the typing, and the prompt is not processed before it is done. Commands (a line that starts with `/`, such as `/stats`) and escape sequences (arrows, Page Up, the mouse wheel) do not regrow it: they do not need the cache. A key typed and erased starts the regrow; after the next idle period the cache is given back again (after every turn the idle clock and its state are re-armed, however the input began: a bracketed paste or a recalled message begin with ESC). An escape sequence split over two reads (over a slow link) is not taken for typing as long as its parts arrive within 50 ms of each other (the UI's own wait for the rest of a sequence); a longer split is taken as typing and regrows the cache (it is released again after the next idle period). The trade-off: the first prompt after a release is cold. Measured at `--cache-mib 8192`, four runs (AC on, PL1 35 W, load 2.1 to 3.0 when each started, evidence E5/2/round-2 measure*.txt): the regrow of the 113 pieces (7.1 GiB) took **3.8 to 4.4 s** (a reviewer's runs: 3.6 s at load 7.8, 5.4 s at load 1.35: expect 3.5 to 5.5 s); when the message is pasted and sent at once all of it is waited, typing hides part of it. Then the experts are read from the SSD again: a 1,500-token prompt took 3.1 to 3.8 s (410 to 490 tok/s) against about 2.45 to 2.9 s warm (560 to 660 tok/s; the same runs, the warm turn after the regrow). Where the regrow time goes: the four allocator threads spend 14 to 15 s in total in the import of the pieces into Level Zero (about 130 ms per 64 MiB piece: the driver pins and zero-fills the pages) and 1.5 to 2.2 s in `mmap` and `mlock`; no SSD read is involved in the regrow itself. **With `--mem-target-gib`** (what the user sees): the governor leaves the cache alone while it is released; memory pressure from another program while the cache is released is seen by the regrow itself (it stops at what the governor allows then, so the regrow is cut at once), and the first tick after the regrow shrinks further if the pressure goes on (a pause or a regrow never delays a shrink); the regrow stops at what the governor allows then (given the memory the system has free and what the process holds), not blindly at the size before the release, and that size is the one the governor held (a cache it had shrunk is not regrown to `--cache-mib`); after the regrow the governor's 30 s without pressure start again, so the cache does not grow by a step right after a release (it also restarts them after any pause of more than 60 s between two decodes: growth is only decided inside decodes, there is no background growth while you are away). The governor never shrinks the cache below `--idle-floor-mib` nor below one layer's experts per cache. Set `--idle-release 0` to keep the cache always (a machine with memory to spare and prompts that must always be warm). `idle_release` and `idle_floor_mib` are also config keys (section 16).
   **Start small.** In `--tui` and `-i` on the GPU the expert cache is loaded at the idle floor size (`--idle-floor-mib`, default one layer's experts per cache: about 1 GiB) and grows to `--cache-mib` (or the governor's budget with `--mem-target-gib`) in the background, so the interface is ready sooner: 0.75 s instead of 1.8 s to the first prompt at `--cache-mib 8192` (it was 6-8 s before the cache pieces stopped asking for huge pages, see below), and the cache is full about 1 s later. Type as soon as you like: the first prompt waits for the growth if it is not done, which costs what the old load cost, and no cache piece is made while a prompt runs. The status bar shows `cache growing` meanwhile. `--grow-background off` (or `grow_background = off` in the config) loads the full size at the start; a one-shot run always does. **Why the pieces do not ask for huge pages:** on a machine whose memory is in use a huge-page fault stalls in compaction and falls back to 4 KiB pages, which made a 7.1 GiB regrow take 4 s; without the request it takes 1.2 s and the speed is the same.

   **Preload from the hot list (E5.6).** In `--tui` and `-i` on the GPU, once the cache has grown, the idle loop fills its free slots with the most used experts of `profiles/<arch>.hotlist` (for qwen35moe, `profiles/qwen35moe.hotlist`, built by `tools/make_hotlist.py` from routing traces), a chunk at a time while the prompt waits for input and never during a turn. At `--cache-mib 8192` the cache is full about 4.7 s after launch and the first cold prompt takes about 2 s instead of 4.3 s. `--preload-hot on|off` (config key `preload_hot`, default on when the list exists; `on` without a list warns); the log line `preload: X GiB of the hot list in Y s` shows with `SLUICE_TEST_IDLE_LOG=1`. Tests: `SLUICE_TEST_HOTLIST=FILE` replaces the list, `SLUICE_TEST_PRELOAD_SYNC=1` loads all of it before the first prompt. One-shot runs keep `--expert-counts` and `--preload-mib`.
   **What you get and how to change it (E5.7, measured with `tools/sweep_mem.py`, `docs/results.md` E5.7).** Interactive runs on the GPU, no flags: the prompt is ready in about 0.6 to 1.3 s; the cache starts at 8 GiB and the governor grows it slowly while the system is calm (in a 20 GiB cgroup it reached 15 GiB of locked memory, 20 tok/s growing to 24 over eight turns, at least 7 GiB of MemAvailable left); the hot-list preload makes the first prompt 2.5 s instead of 4.3 s (1.5K tokens); the cache is given back after 300 s idle. Fixed caches for comparison: `--cache-mib 4096` 13 tok/s (7.7 GiB locked), `8192` 20 tok/s (11.5 GiB), `12288` 26 tok/s (15.4 GiB, 7 GiB of MemAvailable left). `--mem-target-gib 16` starts at 13 GiB: 27 tok/s from the first turn, 6.4 GiB of MemAvailable left; an explicit target above 75% of the cgroup's memory limit (`memory.max` or `memory.high`, as the default's) is lowered to that with one warning line (a 16 GiB target in a 16 GiB scope was killed by the kernel after 7 s before this), and the cache never grows into the last 1.5 GiB of a cgroup's room. To turn things off: `--mem-target-gib 0` or `--cache-mib N` (no governor), `--grow-background off` (full size at load), `--preload-hot off`, `--idle-release 0`. A one-shot run (`-p`, `-f`, `--tokens`) and `--cpu` keep the fixed 8192 MiB cache (`--cpu`: 13.6 tok/s at 1.5K, 10.4 at 9.5K of context, 11.7 GiB RSS); `--cache-mib 12288` gives +30% generation for 4 GiB more.
5. If the run stops with `expert cache of N MiB is too small`, raise `--cache-mib` (section 10).
6. Choose the context with `-c` (default 32768). The KV cache takes about 20 KiB per token of context, so `-c 131072` takes about 2.5 GiB. Speed falls as the context fills.
7. Leave `-b` at its default of 2048 unless you have measured a better value. A larger batch reads each expert once per batch; at `-c 131072`, `-b 2048` takes 0.88 GiB of GPU working memory against 0.40 GiB at `-b 512`.
8. Leave `-t` at 8, the test machine's core count.
   For the package power cap and the cache size to use day to day, see section 11.
9. `--draft-p-min F` (default 0, as in llama.cpp) stops a draft below that top probability; leave it at 0 unless you tune drafting. Keep `--draft-max` off unless you work on code only. Since Y5e the verify and rollback run on the GPU (how it works: [GPU backend](dev/gpu-backend.md)). Measured at an 8 GiB cache (docs/results.md 'SYCL Y5e'): code +13-15% at `--draft-max 1` (22.7-23.6 tok/s against 19.8-20.8), +3-10% at 2 and +4-18% at 3 (3-run cells); prose -1 to -2% at 1 and -12 to -27% at 2-3; greedy text after a long prompt: no gain at any depth. Use 1 for code. Greedy and seeded sampled output equal the no-draft output.

## 6. Use the prompt cache

1. Add `--prompt-cache FILE` to the runs that share a prompt prefix.

   ```sh
   build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf -f prompt.txt --chat --mem-target-gib 16 --prompt-cache cache.bin --stats
   ```

2. Expect the first run to write the file. The file holds checkpoints every 128 tokens within a 1 GiB budget, and the first run for a 1,252-token prompt wrote 0.70 GiB in the Phase 3 test. A second run with the same prompt and a changed ending reuses the longest common prefix, resuming from the last checkpoint before the first difference, so up to 127 unchanged tokens can be decoded again.
3. Sluice also keeps a file of expert-use counts next to the cache file (`cache.bin.counts`). It uses the file to choose experts to preload with `--preload-mib N`. `--preload-mib` needs `--expert-counts FILE` or `--prompt-cache`.
4. If the run stops with `prompt cache <file> refused: <reason>. Delete it to start over`, delete the file and run again. The reasons the code gives are: file too short, not a complete prompt cache file, made by another sluice version, made for another model file, header is corrupt, state sizes do not match this model, file is truncated, token history is corrupt, cell checksums are corrupt, KV cell is corrupt, and checkpoint is corrupt.
5. If you replace the model file or rebuild with a changed sluice version, delete the cache file.
6. Do not combine `--prompt-cache` with `--warm-tokens` or `--bench-fill-context`; sluice refuses.
7. If the run prints `warning: ignoring expert counts <file>: <reason>`, the counts file is stale; the run goes on without it and writes a new one.

## 7. Environment switches and `--cpu`

| Switch | Effect | When to use it |
|---|---|---|
| `--cpu` | Runs everything on the CPU. | There is no usable Level Zero GPU, or you need the CPU result to compare. |
| `--dump-layers FILE` | Writes each layer's output (raw F32). | You compare layers with another implementation (`tools/layer_diff.py`). |
| `--dump-kv FILE` | Writes the attention layers' KV cells at the end of the run. | You debug the KV cache. |
| `--dump-attn-from N` | With `--dump-attn FILE`: only the scans at position N or later. | You debug attention on a long context without a huge dump. |
| `--dump-mtp FILE` | Writes, for each generated token, 3 draft steps of logits and h (raw F32). | You compare the MTP head with another implementation. |
| `SLUICE_GPU_PROFILE=1` | Prints GPU time per kind of step at exit. | You tune or diagnose speed. Every step waits for the GPU, so totals run slower. |
| `SLUICE_GPU_TIMING=1` | Prints the GPU busy and idle time of each big batch (the CPU-side split, with `prefetch waits`; `2` also prints a per-layer table: wait for the GPU, handoff including the wait for unfinished reads, enqueue, prefetch call, prefetch wait, cycle, in ms). | You check whether the GPU waits for the CPU. |
| `SLUICE_PREFETCH_AHEAD=N` | layers whose experts are read ahead of the layer being handed off (upper bound, default 3; how the depth actually used per cache is derived from it: [expert cache](dev/expert-cache.md); 0 uses the Y4 pattern; 4 reads more than an 8 GiB cache keeps and is slower). | You tune prefetch on a machine with a different NVMe or cache size. |
| `SLUICE_FULL_SMALL_CACHE=0` | turns off the cache split that gives the 1- and 2-layer slot-size groups slots for all their layers (budget rule and the slot numbers at 8192 MiB: [expert cache](dev/expert-cache.md); the split differs from about 8 GiB up to where the byte share already holds both layers, which includes `--mem-target-gib 10`: at 10240 MiB 6626 + 358 + 256 become 6444 + 512 + 256; 600-4096 and 16384 MiB are unchanged). | You compare against the older split, or need the few hundred MiB back for the big cache. |
| `SLUICE_SYCL_PLANAR=0/1` | 0 keeps the routed IQ3_S gate/up expert slots in the GGUF layout; default 1 stores them planar, repacked after each NVMe read (same bytes and slot size, same outputs bit for bit, generation about 1.4 tok/s faster; where the repack runs: [SYCL kernels](dev/sycl-kernels.md)). `--dump-attn` turns it off by itself (note on stderr). | You compare against the old layout. |
| `SLUICE_SYCL_QUOTA=0/1` | forces the per-layer quota off or on (default: on when the quota share per layer is at least an eighth of a layer). | You tune the cache for a size that was not measured. |
| `SLUICE_SYCL_CLASSIC_BELOW=W` | a cache that holds fewer than W layers' worth of slots (slots / experts per layer) reads one layer ahead with the Y4 call (`ec_prefetch`) instead of the read-ahead queue; default 0 (never). | Tuning only; at `--cache-mib 600` it measured the same as the default. |
| `SK_EXP_NOMV=1` | single-token and 2-3 token routed experts run the `joint_matrix` kernels (the Y5c path) instead of the few-member kernel (how it is picked: [SYCL kernels](dev/sycl-kernels.md)). Both give the same bits; the old path is 4-6 ms/token slower. | Timing the old path, or ruling the new kernel out when a result looks wrong. |
| `SYCL_LAYER_*` (test harness `test_sycl_kernels`, not sluice) | `SYCL_LAYER_DUMP`/`_N`/`_IL` choose the expert-id dump, its token count and the layer of the layer case; `SYCL_LAYER_ONLY=1` runs only that case, `SYCL_LAYER_NOSAMPLE=1` skips its CPU check, `SYCL_LAYER_VARIANT=k` forces table variant k; `SYCL_LAYER_VARIANTS=1` (with `SYCL_CHECK_TIME=1`) times every variant of each matrix - `SYCL_CHECK_TIME` alone no longer runs that sweep. `tools/sycl/y5b_layer.sh` drives them. |
| `SLUICE_PREFETCH_BLOCKING=1` | Every prefetch waits for its own reads, as before the reads were queued in the background. | You compare against the old behaviour; the tests use it. |

Set a switch in front of the command, for example `SLUICE_GPU_TIMING=1 build/sluice ...`. The code reads the two timing switches as numbers: any non-zero value turns them on.

## 8. Run the tests

1. Run the tests that need no model. They take about one second together.

   ```sh
   ctest --test-dir build -R '^(expert_cache|sampler|governor|kernels)$' --output-on-failure
   ```

2. To run every test registered without a model, run `ctest --test-dir build`. It also runs `names` (no old names left in tracked files) and, in a SYCL build, `cmake_config` (a plain configure selects SYCL; a missing oneAPI stops cmake with the `-DSLUICE_SYCL=OFF` message; it configures the repository three times under `build/check_cmake`, no build).
3. To enable the model tests, configure with the model path.

   ```sh
   cmake -S . -B build -DSLUICE_TEST_MODEL=$PWD/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
   ```

4. The reference (llama.cpp at a pinned commit, under `reference/`) is needed by `reference` and `reference_gpu`. You need not build it by hand: when `ref_dump`/`ref_mtp` are missing from the build directory, `tests/verify_reference.sh` runs `tools/build_reference.sh <build dir>` itself (builds llama.cpp in `reference/llama.cpp/build`, then the two helper programs into the build directory; a lock keeps parallel ctest runs from building twice; the default build is only the llama/ggml libraries and needs no network, `REF_SERVER=1 tools/build_reference.sh` also builds `llama-server` for `tools/bench_mtp_reference.py` and that downloads UI assets from huggingface.co; `reference` and `reference_gpu` write to `<build>/verify-cpu` and `<build>/verify-gpu`, so `ctest -j` is safe for them). If `reference/llama.cpp` does not exist the tests FAIL (they do not skip) and print the command to get it: `cd <repo> && tools/build_reference.sh build` (needs `git`, network access to github.com, a C++ compiler and Ninja). In a fresh build directory, `cmake -S . -B x -DSLUICE_TEST_MODEL=<gguf> && cmake --build x && ctest --test-dir x` therefore works with the checkout present.

5. Build sluice and the tests again.

   ```sh
   cmake --build build
   ```

   The SYCL build is the default (section 3). C is built with gcc, not icx (icx uses fast-math), and the icpx link needs `-no-intel-lib=libimf` (set in CMake), otherwise the binary carries Intel's `expf`/`exp`/`logf`/`powf` and the CPU results change. `tools/sycl/container_build.sh` reproduces the build in the oneAPI container (`build-container/`): it runs with `--security-opt seccomp=unconfined` because podman's default profile blocks `io_uring_setup`, which `io_probe` needs, builds `ref_dump`/`ref_mtp` with the container's gcc in `reference/llama.cpp/build-container` (the host `ref_dump` needs a newer glibc), and sets `SLUICE_SYCL_UNMAP_DELAY_MS=2000`: the container's driver 1.14.37020 crashes at exit if imported memory is munmapped within about a second of its free, the host driver does not (unset or 0 = immediate munmap). The SYCL kernel test `sycl_kernels` has a real-layer case that reads `tests/data/experts-l18-1314.i32` (the routed-expert ids of layer 18 for a 1,314-token prompt, 1,314 x 8 int32); regenerate it with `build/sluice -m <model> --tokens build/bench/long.ids --warm-tokens 1314 -n 1 --temp 0 -c 131072 -b 2048 --cache-mib 8192 --dump-experts dump.i32` and `python3 tools/sycl/cut_layer.py dump.i32 1314 18 tests/data/experts-l18-1314.i32` (the test fails if the file is missing). The attention check (`check_y3b`, part of `sycl_kernels`; `SYCL_CHECK_Y3B_ONLY=1` runs only it, `SYCL_CHECK_ATTN_DEFAULT_ONLY=1` only the default kernel selection, `SYCL_CHECK_CTXMAX=n` limits the context, `SYCL_CHECK_ONE=pos0,n,nsplit,all_variants` one case, `SYCL_CHECK_ATTN_BENCH=ctx,n[,variant|-1 all|-2 default[,nsplit]]` times a shape without a reference) builds a 131,072-cell random F16 KV (about 270 MiB shared memory) and takes about 35 s; time attention by clock state with `python3 -I tools/sycl/y3b_clock_timing.py run OUT TAG sycl:CTX,N ...` and `analyze OUT TAG`. The GPU throttles under sustained load (PL1): kernel timings must be taken per clock state (`tools/sycl/y2_clock_timing.py`). The Y3a kernels (rmsnorm, elementwise, conv, DeltaNet, rope, routing, combine) are checked in the same test (`SYCL_CHECK_Y3A_ONLY=1` runs only them, `SYCL_CHECK_CASE=rmsnorm|ew|conv|gdn|rope|route|combine` one kernel, `SYCL_CHECK_TIME=1` times every layout); `tools/sycl/y3a_clock_timing.py` times them per clock state, `tools/sycl/y3a_mutate.py` runs the mutation checks. Device code is built ahead of time for this GPU (Lunar Lake / Xe2): the CMake cache variable `SLUICE_SYCL_TARGET` (default `intel_gpu_lnl_m`; `-DSLUICE_SYCL_TARGET=` empty gives the JIT build, which compiles every kernel on the first run of a new binary) goes to every SYCL unit and the link; an AOT binary runs only on that GPU. A from-scratch build of sluice and the SYCL tests takes about 80 s (22 s JIT). Run it as `build/sluice <options>`. The default GPU path and `--gpu` run the SYCL forward pass (`src/sycl/gpu_sycl.cpp`), `--cpu` the CPU; there is no separate flag. The CPU waits for part A up to the routing, then does the handoff and enqueues the shared expert, the routed experts and the next layer's part A; `SLUICE_SYCL_HANDOFF=drain` enqueues the shared expert with part A instead (the wait then covers it; the handoff test `sycl_gpu` T5 compares the two), and `SLUICE_SYCL_NO_PREFETCH=1` turns the prefetch off, to time what it does for the CPU side. `SLUICE_GPU_TIMING=1` prints, for each batch of 1,024 tokens or more, the decode time split into CPU enqueue, waiting for the GPU, handoffs and prefetch calls; `SLUICE_GPU_PROFILE=1` makes every step wait for the GPU and prints the wall time per kind of step at exit (the steps run one at a time, so the total is above the unprofiled GPU time). `tools/bench.py` runs `build/sluice` (`SLUICE=path` picks another binary, `SLUICE_BASE=path` alternates with an older one; `BENCH_OUT=dir` moves its raw output); `python3 -I tools/sycl/y4_clock.py run OUT <bench command>` samples the GPU clock (`act_freq`, `throttle/reasons`, `ADP1/online`) around it and `analyze OUT OUT/prefill.jsonl prompt_tps ...` reports each run by clock state, as the GPU throttles under sustained load. The ctest `sycl_gpu` (`tests/test_sycl_gpu.cpp`) checks the SYCL forward pass against the CPU path, the rollback fallback and the deferred piece frees inside a GPU decode; `tools/sycl/y4_compare_logits.py A.logits B.logits` compares two `--dump-logits` files. `tools/sycl/y4_rss_after_load.py SLUICE ARGS...` prints the process memory right after the load. With a fixed cache (`--cache-mib N`, or the default, no `--mem-target-gib`) a SYCL build makes every expert cache piece (64 MiB each) at load by 4 helper threads in parallel, so no import stalls the GPU during a prompt (a cold 1,314-token prompt was 1.0-2.4 s slower with the imports inside it): the load takes about 1.7 s longer (2.2-2.5 s against 0.65 s), and **the process holds the whole cache from the start: about 13.9 GiB resident at `--cache-mib 8192 -c 131072`** (5.4 GiB without the cache pieces: weights 2.0, KV 2.5 imported whole, activations 0.65). With `--mem-target-gib` the cache grows lazily as the prompt needs pieces (parallel, 4 helper threads) and the process holds about 5.4 GiB after load. `tools/sycl/y4_rss_after_load.py SLUICE ARGS...` prints the process memory right after the load. Prompts of 2-63 tokens give each token exactly the result of decoding it alone (the small-batch kernels keep `sk_mv`'s summation order). Piece frees can be traced with `SLUICE_PIECE_LOG=1`. `SLUICE_GOV_LOG=1` prints one governor line per tick (process memory, budget, pressure steps, memory returning, MemAvailable, PSI). With the SYCL cache the pieces are in RSS like the host cache, so `--mem-target-gib` bounds the process as on the host build; importing the KV commits the whole `-c` context at start (about 2.5 GiB at 128K), which the target must leave room for. The expert cache pieces are locked anonymous memory imported into Level Zero (counted in RSS, not swappable); memory freed by a shrink leaves the process at the end of the decode and is back in MemAvailable at once. (Round 7's `sycl::malloc_shared` pieces returned about 11 s late and were swapped under pressure; the governor's `returning` mechanism for late returns stays but is unused now.)

6. Run the full set. It reads the model many times and takes a long time: about 15 minutes for the SYCL build on the test machine (`sycl_gpu` and `sycl_kernels` take most of it). Run it when the machine is on AC power and idle.

   ```sh
   ctest --test-dir build --output-on-failure
   ```

   The full list of tests, what each guards and the suite counts per build kind are in [testing](dev/testing.md). `gpu_present` runs the `sycl_mem` test with `LD_LIBRARY_PATH` unset and FAILS (it does not skip) when the build finds no Level Zero GPU, so a binary that cannot load the oneAPI libraries cannot turn all GPU tests into silent skips. On a machine that has no GPU, set `SLUICE_TEST_ALLOW_NO_GPU=1`: `gpu_present` then reports a skip (exit 77) and the GPU tests skip with their reason printed (`no Level Zero GPU (<reason>): skipped`). All passed on the test machine at the Y6 step (SYCL 18/18 in about 15 minutes; CPU-only 12 passed and `reference_gpu` skipped, of 13, in about 6 minutes).
   `ctest -j` is safe: the tests that load the model or hold GiBs share the ctest resource lock `model` and run one at a time, the light tests (`names`, `cmake_config`, `gpu_present`, `expert_cache`, `sampler`, `governor`, `kernels`, `io_probe`) run in parallel with them. Peak RSS of each model test (process tree, measured serially at Y6 round 5): `reference` 17.4 GiB, `reference_gpu` 17.4, `sycl_gpu` 11.0, `draft62` 11.6 (measured in round 8), `cli` 8.2, `prompt_cache` 6.6, `sycl_mem` 4.3, `rollback` 4.0, `sycl_kernels` 3.0 (light: `gpu_present` 1.2, `io_probe` 0.6). Without the lock four of them together exceed 32 GiB and the kernel kills the run. These peaks count reclaimable model pages (the page cache of the mapped model file); a full `ctest -j4` uses about 12-13.5 GiB, because `sycl_gpu` holds locked memory that cannot be reclaimed (MemAvailable fell to 9.0-11.4 GiB from about 22 GiB in the measured runs, and to 10.5 GiB in a run under an 18 GiB cap, which passed): start with at least 14 GiB available.

   When you run sluice tests or mutations from inside another application (an editor, OpenCode), run each in its own capped scope, so an out-of-memory kill stays inside it and does not take the application down (the rule: [AGENTS.md](../AGENTS.md#constraints)): `systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 timeout 1800 <command>` (one model test at a time, `ctest -j1` or `-j2`).
7. To run only the reference comparison by hand:

   ```sh
   tests/verify_reference.sh models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf build
   tests/verify_reference.sh models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf build --cpu
   ```

   Without `--cpu`, in a SYCL build (the build directory's `CMakeCache.txt` has `SLUICE_SYCL:BOOL=ON`) it starts sluice once on the verify prompt: it prints `no SYCL GPU: skipped` and exits 77 only when sluice reports the "no SYCL GPU" note; it exits 1 when sluice dies or runs without reporting `(SYCL)`. In a CPU-only build (`SLUICE_SYCL=OFF`) it prints a skip note and exits 77. ctest names the GPU run `reference_gpu`.
8. Do not tighten the thresholds in `tests/compare_logits.py`; the results cannot be bit-exact (the rule and its reason: [AGENTS.md](../AGENTS.md#verification-rules)).
9. After a change to a GPU kernel, `sycl_kernels` and `sycl_gpu` must pass (the rule: [AGENTS.md](../AGENTS.md#verification-rules)).

## 9. Benchmark

1. Connect the charger. `tools/bench.py` stops with `power: AC online=0, battery N% Discharging, stopped at <context>` when the charger is out or the battery is draining.
2. Close other heavy programs. Each record keeps the load average and the package temperature, and a busy desktop changes the results by tens of percent.
3. Run the prefill benchmark with 4 repetitions.

   ```sh
   python3 -I tools/bench.py prefill 4
   ```

   It measures the 1,314-token `long` prompt (`tests/data/bench/long.txt`) and the 8,192-token `build/igpu/real8k.ids`, warm and cold, with `--cache-mib 8192` and with `--mem-target-gib 16`, at `-c 131072 -b 2048`. The 8,192-token ids file is not in the repository (it was produced in Phase 9); add the filter `long` to run only the 1,314-token prompt: `python3 -I tools/bench.py prefill 4 long`.
4. To compare against an earlier build, copy the old binary and set `SLUICE_BASE`.

   ```sh
   SLUICE_BASE=/path/to/old/sluice python3 -I tools/bench.py prefill 4
   ```

   Each setting then runs next to a `(base)` copy, and the order inside each pair alternates from round to round, which removes the bias of the first run.
5. Read the median and range that the script prints. Raw records are in `build/bench/prefill.jsonl`. Treat differences smaller than the range as noise.
6. Other experiments are in `tools/bench.py`: `gpu` (generation at 8K, 32K and 131K cells, GPU against CPU), `reuse`, `mtp` and others; run `python3 -I tools/bench.py <name> 3`.
7. For a quick check that a change did not slow sluice down (about 5 minutes), use `tools/regress.py`:

   ```sh
   flock build/model-run.lock systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 timeout 1800 python3 -I tools/regress.py
   ```

   It runs the four sweep metrics (warm 1,314 and real 8K prefill, generation after each) in at least 3 alternated reps and prints PASS, WARN or FAIL per metric against `tools/regress_ref.json`. FAIL only means a drop beyond the noise band (the larger of 15% for prefill or 6% for generation and the reps' relative range). `SLUICE_BASE=/path/to/old/sluice` compares against a base binary in the same session instead. It refuses to start above load 2 and needs `build/igpu/real8k.ids` (not in git; the script says how to restore it). A different power limit than the reference's is named in the output: when PL1 or PL2 (the lower of the MSR and MMIO zones) differs from the reference's by more than 1 W, or changes between the readings taken before and after the runs, every would-be FAIL is printed as `WARN (power limit ...; not a regression verdict)` and the exit code stays 0, because a lower cap, not the code, may have caused the drop. Set the same cap before you compare, or rewrite the reference (`--write-ref`, on a quiet machine, after a change you accept as the new speed) and record it in `docs/results.md`.
   A verdict marked `loaded` (the run or the reference was taken above load 2) must be repeated on a quiet machine before you trust a FAIL: on a loaded machine one slow patch can hit three reps of one binary in a row (results.md, E3). `tools/regress.py` and `tools/bench.py` watch MemAvailable while a run is live (`tools/memwatch.py`: they kill the run below 3 GiB and log the lowest value; `--no-memwatch` or `BENCH_MEMWATCH=0` turns it off, `BENCH_MEMWATCH_GIB` sets the limit). For other model runs start the watchdog beside a named scope: `python3 -I tools/memwatch.py NAME.scope watch.jsonl --min-gib 3 &` and `systemd-run --user --scope --unit=NAME -p MemoryMax=16G -p MemorySwapMax=0 ...`.
   **Warning, if you repeat the llama.cpp comparison (E3 B1):** llama.cpp's graphics-API GPU backend (built with `-DGGML_VULKAN=ON`), run with `-ngl 99 --n-cpu-moe 99 -c 131072`, holds 16-23 GiB of GPU-visible memory outside the process's RSS and outside the cgroup cap, and left MemAvailable at 0.7-2.4 GiB on this 32 GiB laptop in 11 of 12 runs; the session crashed after those runs on 2026-11-24 (gnome-shell aborted; the cause was not diagnosed, this is the probable one). Run any llama.cpp GPU backend only under `tools/memwatch.py` (stop below 3 GiB), in a 14G scope, with a lower context or fewer GPU layers, and never two model runs at once (`flock build/model-run.lock`). The B1 harness (`b1.py`, `detok.py`) is in `docs/roadmap/epic-evidence/E3/round-1/`; it is not a committed tool.
8. For a long run to check speed and temperature over time, use `tools/bench_sustained.py <hours> <log>`. To test the governor under memory pressure, run `tools/memhog.py` beside sluice.

## 10. Troubleshoot

| Message | Cause | Action |
|---|---|---|
| usage text, exit 2 | Unknown option, missing value, no `-m`, or no prompt (`-p`, `-f` or `--tokens`). | Check the option against the usage text (`build/sluice`). |
| `error: open <path>: No such file or directory` | The model, prompt or output path does not exist. | Check the path (section 2). |
| `error: <path> is not a GGUF file` | The file is not GGUF (for example a partial download). | Replace the model file. |
| `error: unsupported GGUF version N` | The file is not GGUF version 3. | Use a GGUF v3 file. |
| `error: unsupported model architecture 'X' (supported: qwen35moe)` | The model is another architecture. | Use the Qwen3.6-35B-A3B file. |
| `error: unsupported pre-tokenizer 'X' (tokenizer.ggml.pre; supported: qwen35)` | The GGUF names a pre-tokenizer sluice does not have. | Use the Qwen3.6-35B-A3B file. |
| `error: the GPU backend cannot run this model: <reason> (use --cpu)` | The model has a size the GPU kernels are not built for; the reason names it: `it routes N experts per token, the GPU backend is built for 8`, `it has N experts per layer, the GPU backend handles at most 256` / `needs at least 8`, `it has N query heads per KV head, ... built for 8`, `its head size is N, ... built for 256`, `its hidden size is N, the GPU backend handles at most 2048`, `its hidden size N is not a multiple of 512` / `its expert width N is not a multiple of 64`, `its DeltaNet state size is N, ... built for 128`, `its DeltaNet inner size N is not H heads of 128`, `its DeltaNet conv width is N, the GPU backend handles 2 to 8`, `its shared expert width in layer L is N, not a multiple of 64`, or `its layer schedule is not each layer once, in order`. A CPU-only build does not check this (it decodes on the CPU). | Run it with `--cpu`. |
| `error: <file>: the rotary dimension count is N, it must be even and at most the head size M` | The GGUF's `rope.dimension_count` is odd or above the head size (checked at load, CPU and GPU). | The file is damaged or not a supported model. |
| `error: GPU failure in <kernel> (layer N): <driver text>` followed by `memory: MemAvailable ... GiB, VmRSS ... GiB, VmLck ... GiB, imports L live of T total` | The GPU driver failed a submit or a wait (`OUT_OF_RESOURCES`, `DEVICE_LOST`), usually because the host ran out of memory while sluice held imported memory. `GPU failure (asynchronous)` is an error the driver reported after the submit, found at the next wait (the kernel named is the last one submitted when it was recorded). Sluice exits with status 1 (no core dump) and restores the terminal first. | Free memory (close other programs), lower `--cache-mib` or use `--mem-target-gib`, or run with `--cpu`. If it repeats with memory free, report the line. |
| `error: tensor <name> extends past end of file` | The file is truncated. | Download it again. |
| `error: expert cache of N MiB is too small: one layer needs M MiB` | `--cache-mib` is under one layer's experts. | Raise `--cache-mib` to the M value or more, or use `--mem-target-gib`. |
| `note: no SYCL GPU (<reason>), decoding on the CPU` | Level Zero found no GPU with shared and host USM, or the device code does not match the GPU (the AOT target is Lunar Lake). | Check section 1 steps 4-5, or reconfigure with another `-DSLUICE_SYCL_TARGET=` (empty = JIT). |
| `error: --gpu: no GPU kernel for the weight type of ...` | The model file uses a weight type the GPU path does not support. | Use the tested model file, or `--cpu`. |
| `error: prompt of N tokens exceeds context M` | The prompt is longer than `-c`. | Raise `-c` or shorten the prompt. |
| `error: empty prompt` | The prompt has no tokens. | Give a prompt. |
| `context full at N tokens: generation stopped` | Generation reached `-c`. This is a message, not an error (exit code 0). | Raise `-c` for longer output. |
| `error: context full: A + B > C` | A decode step does not fit in the context. | Raise `-c`. |
| `error: prompt cache <file> refused: <reason>. Delete it to start over` | The cache file does not match the model or this sluice, or is damaged. | Delete the file (section 6). |
| `error: prompt cache file changed while in use` | Another process wrote the file during the run. | Run one sluice per cache file. |
| `error: --prompt-cache cannot be used with --warm-tokens or --bench-fill-context` | Incompatible options. | Drop one. |
| `error: --preload-mib needs --expert-counts or --prompt-cache` | `--preload-mib` has no counts file. | Add one of them. |
| `error: --bench-fill-context makes results meaningless, so it cannot be used with --dump-*` | Incompatible options. | Drop one. |
| `error: --draft-max N is above the limit of 62: ...` | Verify batches are at most 63 rows (the current token plus up to 62 drafts); drafting more is not supported. | Use `--draft-max` 62 or less (1 is the useful value on code). |
| `error: --draft-max needs a model with one MTP block, found N` | The model has no single MTP block. | Use the tested model, or drop `--draft-max`. |
| `error: --draft-max needs draft operations, which architecture X does not have (use --draft-max 0)` | The model's architecture has no draft operations (no drafting). | Drop `--draft-max`; the model decodes without drafting. |
| `warning: mlock2 failed (<reason>), memory can be swapped` | The locked-memory limit is too low. | Raise the limit with `ulimit -l`, or accept swapping. |
| `error: mlock2 expert slot: <reason>` | The cache could not lock a slot. | Raise the locked-memory limit. |
| `error: out of memory allocating N bytes` | The system cannot give the memory. | Lower `--cache-mib`, `-c` or `-b`, or free memory. |

If a message is not in this table, search `src/` for its text (`grep -rn 'die(' src/`) and read the code around it.

## 11. Recommended settings (power cap and cache) and the power sweep

Measured by the full sweep of 2026-11-17 (docs/results.md 'Power and cache sweep (Y5s)'; one run per cell, on a loaded host, so read small differences as noise).

### The three settings

| Use | Package PL1/PL2 | Cache | Generation after 1,314 / at 8K / code d1 (tok/s) | Prefill warm 1,314 / real 8K (tok/s) | RSS | Notes |
|---|---|---|---|---|---|---|
| **Default (computer in use)** | **25/30 W** | `--cache-mib 8192` | 21.6 / 20.4 / 22.7 | 653 / 615 | 13.6 GiB | about 28-30 W, peak 84 C; generation within 1% of 35/37; desktop as responsive as without a cap |
| Maximum speed (plugged in) | 35/37 W (as found) | `--cache-mib 10240` | 23.4 / 21.3 / 26.6 | 750 / 589 | 15.6 GiB | peak 87-92 C, fan 3000 rpm; 25/30 with 10240 gives the same generation |
| Quiet | 20/25 W | `--cache-mib 8192` | 19.7 / 18.9 / 20.8 (-9%) | 528 / 514 | 13.6 GiB | about 20 W, 1.0 J/token, peak 80 C, fan 2650 rpm |

- Do not use 15/20 W or below while the computer is in use: generation -23 to -56%, and a compile or a memory-heavy task on the desktop takes 2-3 times longer than with 25/30 (CPU and GPU share the package budget).
- Generation draws 28.5 W at the median at 35/37 (maximum 29.6 W), so a cap of 25/30 costs generation next to nothing; it acts in prefill. The cache size matters more than the cap: 4096 MiB halves generation. `--mem-target-gib 16` is not a middle ground (prefill -20 to -40%, similar memory).

### Set and check the cap (you run these; sluice never does)

The package has two RAPL zones, `intel-rapl:0` and `intel-rapl-mmio:0`. Set both; the hardware applies the lower limit. thermald rewrites the MMIO PL1 (it read 20 W at 02:55 and 30 W at 03:23 on 2026-11-17, 28 minutes apart; the MSR zone stays at 35/37), so the lower zone wins. The effective PL1 is the lower of the two zones: 25 W holds only while thermald's MMIO PL1 is at least 25 W. It has read 20 W, and then the effective limit is 20 W, expected to be close to the quiet setting (20/25 W; not measured with thermald's values, and PL2 would differ from the quiet setting's 25 W). A 35 W setting is capped at the MMIO value (30 W when thermald sets 30).

```sh
# set 25/30 W on both zones (PL1 constraint_0, PL2 constraint_1)
for z in intel-rapl:0 intel-rapl-mmio:0; do
  echo 25000000 | sudo tee /sys/class/powercap/$z/constraint_0_power_limit_uw
  echo 30000000 | sudo tee /sys/class/powercap/$z/constraint_1_power_limit_uw
done
# check (the values are in microwatts); look again after a suspend/resume or a thermald restart
grep . /sys/class/powercap/intel-rapl:0/constraint_[01]_power_limit_uw /sys/class/powercap/intel-rapl-mmio:0/constraint_[01]_power_limit_uw
```

The effective PL1 is the lower of the two `constraint_0` values in that output: 25 W is in force when the MSR zone reads 25000000 and the MMIO zone reads 25000000 or more (for example 30000000, as thermald sets it now). If the MMIO value is lower (thermald has set 20 W before), that is the real cap; set it again and read it back, and read it again before a long job.

The setting is not persistent: a reboot returns the firmware and thermald values, and thermald or the firmware may rewrite it. Run the check before a long job. There is no systemd unit for it.

What the zones read, and why. The 2026-11-17 sweep ran with thermald stopped (you stopped it before the run and restarted it after): it started at MSR 35/37 W and MMIO 35/37 W (PL4 96 W). With thermald running it sets the MMIO PL1 itself and the value changes over time: it has read 20 W (02:55) and 30 W (03:23) on 2026-11-17, and 30 W (MSR 35/37) in a read-only check after the run with thermald active again. Back to factory therefore means writing 35/37 to both zones and restarting thermald, which may lower the MMIO PL1 again (it read 30 W after the run; the MSR zone stays at 35/37 and the lower zone wins, so the effective PL1 is then 30 W). Writing the MMIO PL1 is redundant while thermald runs, because it sets that value itself. A reboot also returns the firmware and thermald values.

```sh
for z in intel-rapl:0 intel-rapl-mmio:0; do
  echo 35000000 | sudo tee /sys/class/powercap/$z/constraint_0_power_limit_uw
  echo 37000000 | sudo tee /sys/class/powercap/$z/constraint_1_power_limit_uw
done
sudo systemctl restart thermald     # it may set the MMIO PL1 back to 30 W
```

The cache size is sluice flag: `--cache-mib 8192` or `--cache-mib 10240`.

### Run the sweep again

You start it; agents never run it with sudo. It needs the charger connected. Start it from your own login, not from a root shell; `sudo` clears the environment, so set the script's option defaults as `sudo SWEEP_RESULTS=/path tools/sycl/sweep_power.sh ...`.

```sh
tools/sycl/sweep_power.sh --dry-run                 # no root; prints every action in order, restore included
sudo tools/sycl/sweep_power.sh --quick              # about 3-5 minutes: one change to 25/30 W, one cell, restore
sudo tools/sycl/sweep_power.sh --reps 1             # the 2026-11-17 run: 5 limits x 4 caches x 6 cells x 1 rep, 2.0 h (10:30:58-12:30:39); the script's estimate said 3.6 h, so it overestimated here
sudo tools/sycl/sweep_power.sh                      # default 2 reps, about twice that
python3 -I tools/sycl/sweep_summary.py <results-dir>   # the table, as your user; <results-dir> is the one the run printed (`--results DIR`, else `SWEEP_RESULTS`, else its default under the unpublished working-notes tree)
sudo tools/sycl/sweep_restore.sh                    # after a crash: restores the saved values
tools/sycl/sweep_selftest.sh                        # no root: safety self-test on fake powercap trees
```

Safety: during the run it writes only `constraint_0/1_power_limit_uw` (PL1/PL2) of the two zones, each write read back at once (a refusal or a mismatch aborts and restores); the restore also writes back every value it saved, that is the PL4, the time windows and `enabled` as well, with the values it found. Before the first write it saves the values found (zones resolved to their `/sys/devices` directory and name) in a root-owned 0700 directory under `/var/lib/sluice-sweep`, validates the file with the restore script's own check, and runs root-owned copies of its two scripts. It restores on normal end, error, Ctrl-C, SIGTERM, SIGHUP and SIGQUIT (signals are ignored during the restore), refuses a restore file that is not root-owned, is a symlink or group/world-writable, or has any path outside the whitelist. Sluice and all measurements run as your user; root only reads `energy_uj` and writes those files and its own state directories. If something else (thermald) rewrites the limits twice in one limit block, the sweep stops and restores. thermald was stopped by you for the 2026-11-17 run and restarted after it; stop it the same way before a new run if you want the same conditions.

## 12. Presets and model profiles

`-P NAME` / `--preset NAME` selects a preset: a named set of sampling, thinking, drafting and cache settings. The presets and every other model-specific value (the chat template, the thinking switch, the end-of-turn token names, the plain sampling defaults) are data in a profile file named after the GGUF's `general.architecture`, not code. A model whose architecture has no profile is refused with a message; there is no fallback to the Qwen profile.

```sh
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf -P coder --chat -p "Write a function that reverses a list." --stats
```

`--preset` prints each effective value and the layer it came from on stderr, once, before the model loads:

```
sluice: preset coder, effective settings and where each comes from:
  temp              0.6      <- /path/to/profiles/qwen35moe.profile [preset coder]
  draft_max         1        <- /path/to/profiles/qwen35moe.profile [preset coder]
  ...
```

### The presets of `profiles/qwen35moe.profile`

| Preset | Thinking | temp | top-p | top-k | min-p | presence penalty | `--draft-max` | `--cache-mib` |
|---|---|---|---|---|---|---|---|---|
| `coder` | on | 0.6 | 0.95 | 20 | 0 | 0 | 1 | 8192 |
| `planner` | on | 1.0 | 0.95 | 20 | 0 | 0 | 0 | 8192 |
| `chat` | off | 0.7 | 0.8 | 20 | 0 | 1.5 | 0 | 8192 |

The values are unsloth's recommended settings for this model (thinking precise coding; thinking general; non-thinking general), `--draft-max 1` for code (Y5e: +14-17% on code, -5% on prose) and the 8192 MiB cache of section 11. A preset does not turn `--chat` on: thinking and the template matter only with `--chat`.

### Flags

- `--temp F`, `--top-k N`, `--top-p F`, `--min-p F` (0 = off; llama.cpp's rule: keep tokens with logit >= best logit + ln(F)), `--presence-penalty F` (llama.cpp's rule with a repeat penalty of 1 and a frequency penalty of 0: F is subtracted once from the logit of every distinct token among the last 64 generated tokens, before top-k; the prompt is not in the window (why: [model](dev/model.md)); accepted drafts count, rejected ones do not), `--think on|off`, `--draft-max N`, `--cache-mib N`: each overrides the preset or the profile value, and `--preset` shows it as `flag --NAME`. The presence penalty is applied on the CPU in the sampler, also with `--temp 0`. With `--draft-max`, the draft token stays the argmax of the MTP head (the penalty is not applied to it); verification samples the main model's rows with the penalized sampler, so the output keeps the no-draft token sequence when the logits are equal.
- `--think off` (with `--chat`) ends the prompt with the template's closed empty block `<think>\n\n</think>\n\n` instead of the open `<think>\n`.

### Layers (each overrides the one below it)

The layer stack as a design statement is in [profiles](dev/profiles.md); what follows is where each key goes for you.

Plain values, lowest to highest:

1. Built-in neutral fallbacks, used only when nothing below gives a value: temp 1, top-k 0 (off), top-p 1, min-p 0, presence penalty 0, `--draft-max` 0, thinking on. (The cache size has no built-in value of its own for a model with a profile: the architecture profile's top-level `cache_mib = 8192` gives it, shown as `<- ...qwen35moe.profile`; 6144 is only the fallback for a profile that sets none.)
2. The architecture profile's top-level keys (plain defaults, the chat template pieces, `stop_tokens`).
3. The GGUF's `general.sampling.temp`, `top_k`, `top_p`, `min_p`, when present (this model: temp 1.0, top-p 0.95, top-k 20).
4. The per-model profile's top-level keys.
5. The preset the config file names with `preset` (a default: its values only fill what the config itself leaves open), then the config file's own values (section 16): its top-level keys, then its `[model NAME]` section for this model. They beat every plain value above, so a setting you make once applies to every model whatever the profile says.

Presets, lowest to highest: the architecture profile's `[preset NAME]` section, then the per-model profile's `[preset NAME]` section.

**A preset you choose (`-P`, `/preset`) beats all plain values (1-5) and everything in the config file; command-line flags beat everything.** The full order, lowest to highest: built-in < architecture profile < GGUF < per-model profile < preset named in the config file < config file (top level, then `[model NAME]`) < preset chosen with `-P` or `/preset` < flags. The preset the config names is only a default, so what you write in the config wins over it (otherwise every key the preset sets, and the shipped presets set all eight, would make your config lines dead); a preset you choose at run time must do what it says, and a config key that the preset does not set stays in force. The shipped presets set temp, top-p, top-k, min-p, presence penalty, `--draft-max`, `--cache-mib` and thinking; to change a preset for one model, its per-model file carries its own `[preset NAME]` section.

Without `--preset` the result is the plain values plus the flags: thinking on, no drafting, temp 1.0 / top-p 0.95 / top-k 20 from the GGUF. (Before profiles the plain default temperature was 0.6, main.c's own value; it is now the model's recommended 1.0. Runs with `--temp 0` are unaffected.) The printed source of each value is the profile file path with `[default]` or `[preset NAME]`, `gguf general.sampling.KEY`, `built-in fallback` or `flag --NAME`.

Example, `profiles/qwen35moe/Qwen3.6-35B-A3B.profile` (the model's `general.basename`):

```
# plain: applies when no preset is chosen (and to keys no chosen preset sets)
top_k = 40
# changes the coder preset for this model only
[preset coder]
temp = 0.5
top_k = 40
```

With `-P coder`, `temp` is 0.5 from `qwen35moe/Qwen3.6-35B-A3B.profile [preset coder]` and `top_k` is 40 from the same section; the plain `top_k = 40` alone would not have changed `coder`'s top-k of 20. Tests: `profile` and `presets` (a per-model `[preset coder]` value beats the architecture preset; a per-model plain value does not beat the preset).

### Where profiles are found

Search order for `<architecture>.profile` (for example `qwen35moe.profile`): if `SLUICE_PROFILE_DIR` is set, only that directory (an empty directory therefore gives the "no profile" error); otherwise `<directory of the running binary>/../share/sluice/profiles` if it exists (found through `/proc/self/exe`; `cmake --install --prefix P` lays out `P/bin/sluice` and `P/share/sluice/profiles`, so a binary installed under any prefix finds its own profiles, whatever the configure-time prefix), then the source tree's `profiles/` recorded at build time (what a build-tree binary uses). The per-model profile is looked for in the same directory as `<architecture>/<name>.profile`, `<name>` being the first that exists of `<basename>-<finetune>`, `<basename>`, `<size_label>` (the GGUF's `general.basename`, `general.finetune`, `general.size_label`; names with `/` are skipped).

### File format

`key = value` lines; `#` starts a whole-line comment (a trailing `# ...` becomes part of the value, and is an error for numbers); blank lines are ignored; `[preset NAME]` starts a preset section (keys before the first section are the plain defaults). String values understand `\n`, `\t` and `\\`. Keys: `temp`, `top_k`, `top_p`, `min_p`, `presence_penalty`, `draft_max`, `cache_mib` (numbers; `top_k`, `draft_max` and `cache_mib` are whole), `think` (`on` or `off`); only in the top level: `chat.user_prefix`, `chat.user_suffix`, `chat.assistant_prefix`, `chat.think_on`, `chat.think_off` (the prompt of `--chat` is `user_prefix + text + user_suffix + assistant_prefix + think_on|think_off`), `chat.system_prefix`, `chat.system_suffix`, `chat.think_close` (the vocabulary text of the token that ends a thinking block; `-i` only), `chat.assistant_suffix` (used by `-i` only: a system turn is `system_prefix + text + system_suffix` before the first user turn, and `assistant_suffix` ends each reply in the context), the tool keys `tool.supported` (`on`), `tool.system_head`, `tool.item_prefix`, `tool.system_tail`, `tool.system_join` (the tool list in the first system turn), `tool.call_open`, `tool.call_close`, `tool.function_open`, `tool.function_close`, `tool.param_open`, `tool.param_close`, `tool.name_end` (the call syntax the parser reads) and `tool.response_turn`, `tool.response_open`, `tool.response_close` (the user turn that carries the results); a profile without them offers no tools (section 15, [tools-calling](dev/tools-calling.md)), `stop_tokens` (comma-separated vocabulary texts; the GGUF's eos token always stops generation too, a name the vocabulary lacks is fatal). Errors name the file and line (`qwen35moe.profile:12: temp: 'abc' is not a number`): an unknown key or section, a line without `=`, a duplicate key or preset, a bad number or `on`/`off`, a bad escape, a string key inside a preset. A per-model file may only override presets the architecture profile defines.

### Add a per-model override

To change one value for one model, create `profiles/qwen35moe/Qwen3.6-35B-A3B.profile` (the `general.basename` of the GGUF) with only what differs:

```
top_k = 40
[preset coder]
temp = 0.5
```

None is shipped. The layer rules above say where a value must go (a preset's keys belong in the `[preset NAME]` section).

## 13. Conversations: turns, commands, editor

```sh
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tui -P chat -c 65536
```

`--tui` (section 14) is the one interactive interface: a loop of turns in one process on one loaded model. It takes the usual model, sampling and memory flags (`-P`, `--temp`, `--think on|off`, `-c`, `--cache-mib`, `--mem-target-gib`, `--draft-max`, `-n`, `--stats`) and `--system TEXT` (the system prompt). It cannot be combined with `-p`, `-f`, `--tokens`, `--chat`, `--dump-*`, `--prompt-cache`, `--expert-counts`, `--preload-mib`, `--warm-tokens` or `--bench-fill-context`. Without `-n` a reply ends at a stop token, Ctrl-C or a full context; with `-n N` at N tokens. For one answer use `-p TEXT` or `-f FILE` (add `--chat` for the chat template).

**`-i` is retired.** `sluice -i` (or `--interactive`) prints `-i is not a user option any more ...` and exits 1 before the model file is opened. The old line interface stays in the program only as a test path: with the test-only switch `SLUICE_TEST_REPL=1` `-i` runs as before (piped input, or a pseudo-terminal with the status bar and the line editor), which the scripted sessions of the `interactive`, `tools_model`, `config`, `presets` and `leaks` tests, `tools/soak.py` and `tools/tools_reliability.py` use (`tests/isolate_config.sh` sets it for every shell test). It is to be removed with the server plan's step E7.7. The rest of this section describes the rules that `--tui` and that test path share; `--status on|off`, the status bar and the terminal line editor below belong to the test path only.

**Turns.** The first turn renders the system part (when `--system` or `/system` set one) and the user turn with the profile's template; every later turn appends only its own user turn and the assistant prefix to the existing context, so the KV cache and the recurrent state carry over and earlier turns are never read again. After a reply sluice adds the assistant suffix (`chat.assistant_suffix`, `<|im_end|>` and a newline) to the context, as the template wants, so the next user turn starts cleanly. A reply that was stopped by Ctrl-C is closed the same way and its partial text stays in the context. One line is one turn; a line ending in `\` continues on the next line, and a line of `"""` starts a block that the next `"""` line ends. Piped input works the same way (no prompt is printed when stdin is not a terminal). The prompt is `> `.

**Line editor, pastes and files.** When stdin and stdout are terminals, `TERM` is not `dumb` and the status bar is on (`--status off` turns the editor off too), the prompt is a small built-in line editor (no readline). Raw mode and bracketed paste are switched on at the first prompt and stay on to the end of the session (keys typed while a reply is generated wait unechoed in the input queue and are read at the next prompt); only ISIG changes: off while a line is edited, on during a reply, so Ctrl-C there is a real SIGINT. Piped input (stdin not a terminal) has no editor, no raw mode and no escape sequence; everything below is for the terminal.

| Key | Effect |
|---|---|
| Enter | Send the line. The rule for pasted text: a message whose first character is a typed `/` is a command line, and the command is read from the whole line whatever the marks of the later characters (a typed `/` followed by a pasted `quit` is `/quit`; typed `/` + pasted `file PATH`, or typed `/fil` + pasted `e PATH`, is `/file PATH`). A message whose first character came from a paste, or that starts with a paste or file label, is never a command: a pasted `/* ... */`, `/reset`, `/quit`, `/system` or `/file PATH` goes to the model in full. A trailing `\` (continues the message on the next line) and a line of `"""` (starts or ends a block) count only when typed: pasted ones are literal text. A line recalled with Up keeps these marks. Characters typed into the middle of pasted text are typed; the pasted ones keep their mark. Piped input has no marks: a line starting with `/` is a command. |
| Alt-Enter, Ctrl-J | Insert a newline in the message without sending (the continuation shows as `. `). |
| Left, Right, Ctrl-B, Ctrl-F | Move by one code point (a pasted block is one step). |
| Home, End, Ctrl-A, Ctrl-E | Start / end of the input. |
| Backspace, Delete, Ctrl-D | Delete before / under the cursor; Ctrl-D on an empty line leaves the session. |
| Ctrl-U | Clear the whole input. |
| Up, Down | Previous / next line sent in this session (in memory only, 200 lines, consecutive duplicates once); Down past the newest returns to what was being typed. |
| Ctrl-C | While there is text: clears it. On an empty line: the hint, a second one within 3 s exits (as before). |

Tab and other control keys are ignored. Text is UTF-8: the cursor and Backspace move by code point, display width is 2 for East Asian wide and emoji ranges, 0 for combining marks and zero-width characters, 1 otherwise (no full width table and no grapheme clusters, so a flag or a family emoji counts by its code points). Long lines wrap at the window width and are redrawn on a resize; the redraw assumes the terminal does not reflow old text (an input taller than the scroll region is not redrawn correctly). The sent message stays on screen as typed, with pastes collapsed.

**Pastes.** A bracketed paste (the terminal marks it with ESC[200~ and ESC[201~) of more than 200 characters or more than 3 lines (exactly 200 characters or exactly 3 lines stay inline text; 201 characters or 4 lines collapse; characters count code points after cleaning, lines are newlines plus one, not counting a final newline) shows as one cyan label, `[pasted #N · 4,096 chars · 83 lines]`; the model gets the full text in its place. Shorter pastes are inserted as normal text. Text before, between and after pastes and several pastes per message work; Backspace right after a label removes the whole paste. N counts pastes of the conversation from 1 (a removed paste keeps its number; `/reset` starts at 1 again; a line recalled with Up keeps its old labels). Paste text is cleaned: CRLF and CR become LF; control characters other than newline and tab (ESC included, so no escape sequence from pasted text reaches the terminal), C1 controls and invalid UTF-8 are dropped; the model gets the text without them. A paste is cut at 4 MiB (the editor says so). `/paste N` prints paste N of this conversation in full. A recalled label from before a `/reset` still sends its full text but is not listed by `/paste`.

**Files.** `/file PATH` (the line must start with a typed `/`; the rest of `/file PATH` may be typed or pasted, short or long, and the command is read from the whole line's text; `~` expands) inserts a text file into the message being composed, shown as `[file NAME · 12.3 KB]` (B below 1 KiB, KB with one decimal above) on a new input line where typing goes on; the model gets the full text, which counts toward the context like a paste. Limit 1 MiB (1,048,576 bytes): a larger file is refused with a message, as are non-regular files, files with NUL bytes or invalid UTF-8, and unreadable or missing ones; nothing is inserted then. Files are not numbered and not listed by `/paste`. In a piped session `/paste` and `/file` print a plain message.

**Where raw mode is undone.** `term_restore()` (raw mode off, bracketed paste off, scroll region reset, bar line cleared) runs on `/quit`, Ctrl-D, the second Ctrl-C, `exit()`/`die()` and the fatal-signal handlers, which restore and then re-raise the signal (the handler list and how the restore stays signal-safe: [interactive](dev/interactive.md)). `kill -9` cannot be handled; `stty sane` repairs the terminal then.

**Thinking and the context.** With thinking on, a reply's `<think>...</think>` block stays in the context, because dropping it would mean re-reading the whole history. This differs from the GGUF's chat template: by default the template renders an earlier assistant turn without its think block, and only with `preserve_thinking=true` does it keep the blocks. sluice's context is close to the template with `preserve_thinking=true` (the template also trims whitespace around the reasoning, which sluice does not; with thinking off the kept `<think>\n\n</think>\n\n` is the template's empty-reasoning form). The effects: the thinking of earlier turns uses context, and the model sees its own earlier thinking, so later replies can differ from what the default rendering would give. On screen the thinking is dimmed on a terminal and between `[thinking]` and `[/thinking]` lines otherwise; `/think hide` prints only `[thinking hidden]` (it changes the display, never the context). A reply interrupted inside its thinking keeps the partial thinking in the context and is closed with the assistant suffix only: sluice does not add a `</think>`, so the context holds an unclosed think block followed by `<|im_end|>`. The template has no such form for an earlier turn; the next turn is rendered after it as usual.

**Commands** (a line starting with `/`):

| Command | Effect |
|---|---|
| `/help` | The list of commands. |
| `/quit` | Leave. Ctrl-D at the prompt does the same. |
| `/reset` | New conversation: the context is cleared (the expert cache stays warm), the system prompt stays. |
| `/preset NAME` | Sampling and thinking of that preset for the next turns; the effective values and their sources print on stderr as with `-P`, flags of the command line still win. Drafting (`--draft-max`) and the expert cache stay as loaded; sluice says so when the preset's values differ. An unknown name lists the presets and the session goes on. |
| `/think on\|off` | Thinking for the next turns (the assistant prefix of the template). |
| `/think show\|hide` | Show or hide the thinking text on screen. |
| `/system TEXT` | Set the system prompt and start a new conversation (no text clears it). |
| `/paste N` | Print paste N of this conversation in full. |
| `/file PATH` | Insert a text file into the message being typed (editor only). |
| `/stats` | Conversation tokens and turns, preset and thinking; session prompt and generated tokens; last and average prefill and generation tok/s; drafting; expert cache size, hit rate and bytes read from NVMe; RSS, KV size, MemAvailable; GPU clock and throttle reasons; the `memory by kind` report (one line per kind, the sum lines against VmLck and VmRSS, the GPU imports). |

An unknown command prints one line and nothing else happens. With `--stats` each turn also prints one stderr line (`turn N: prompt P tokens (context A -> B) ..., generated G tokens ..., stop eos|length|interrupted|context full`).

**Ctrl-C.** One rule. The state is saved before every turn (about 63 MiB copied; median 2.76 ms per turn, 23 ms for the first save, no RSS or VmLck growth over 50 turns). Ctrl-C before the first reply token, whether during the prefill (also its last batch), for a one-batch turn, or while the first token is being sampled, drops the turn: the state is restored, sluice prints `turn dropped, nothing was added` and returns to the prompt with the context exactly as before the turn. Ctrl-C after the first reply token stops the reply after the current token, closes the turn with the assistant suffix, keeps the partial reply and returns to the prompt. SIGINT and SIGWINCH are blocked in the pool, reader and allocator threads, and the handlers also wake the prompt through a self-pipe, so the main thread always sees them. At the prompt the first Ctrl-C prints `press Ctrl-C again or /quit to exit`; a second one within 3 seconds exits.

**Context.** `-c N` sets the context at start (default 32,768; the SYCL build reserves the whole KV, about 20 KB per token, so `-c 65536` is 1.25 GiB) and the startup line names it. Before a turn sluice checks that the turn, the assistant suffix and a minimum reply of 16 tokens fit; if not, it says so, suggests `/reset` and inserts nothing. At 90% the status bar shows `!ctx ... /reset` (and a line on stderr); a reply that reaches the limit stops with `context full at N tokens`. Nothing is truncated silently.

**Status bar.** On a terminal (stdout a tty, `TERM` not `dumb`) the last line is reserved with the scroll-region escape (DECSTBM) and redrawn in place; it is not in the scrollback. Fields, rightmost dropped first when the window is narrow: preset and thinking; `ctx used/limit (%)`; `gen` tok/s (live during a reply, the last reply's figure otherwise); expert cache hit rate; `avail` (MemAvailable); `GPU` clock and throttle state (from `/sys/class/drm/card1/device/tile0/gt0/freq0`, the files the sweep scripts read; the field is left out when they are unreadable). The window size is read at every redraw, so a lost resize signal is recovered. A field that needs attention starts with `!` and is bold: ctx at 90% or more, GPU throttled (with the reason), MemAvailable under 2 GiB. It is redrawn about 4 times a second during a reply (from the generation loop, never a thread), at every prompt and on a window resize. It is restored (raw mode and bracketed paste off, scroll region reset, bar line cleared) on `/quit`, Ctrl-D, the second Ctrl-C, `exit`, every error exit and the fatal-signal handlers, which restore and then re-raise the signal (handler list: [interactive](dev/interactive.md)). `--status off`, a pipe or a file as stdout and `TERM=dumb` all turn the bar off; `--status off` also turns off every other escape sequence (thinking is then shown with plain markers).

**Test switches** (the `interactive` test uses them; do not set them otherwise): `SLUICE_TEST_ASSERT_NO_IMPORT=1` makes a decode die when GPU regions were imported inside it (a regrow not awaited before the prompt), `SLUICE_TEST_IDLE_LOG=1` prints the idle release and regrow with their times (the regrow's clock runs from its first start; the piece times split into `mmap`+`mlock` and import) and E5.1's report of the released state to stderr, `SLUICE_TEST_TRACE_EXPERTS=FILE` (with `SLUICE_TEST_TRACE_MARKS=1`) writes the routed expert ids of an `-i` session for `tools/sim_hot.py`, `SLUICE_TEST_CGROUP_ROOT=DIR` with `SLUICE_TEST_CGROUP_REL=/a/b` reads the cgroup limits from a fake tree, `SLUICE_TEST_READ_DELAY_MS=N` makes every expert part read take N ms longer (read once), `SLUICE_TEST_HOLD_PMU_MS=N` with `SLUICE_TEST_HOLD_PMU_AFTER=K` makes the allocator that finishes the K-th piece hold the cache lock for N ms (an exit meanwhile must not hang), `SLUICE_TEST_DIE_AFTER_MS=N` calls die() from a thread N ms after the load (interactive runs), `SLUICE_TEST_GOV_JITTER_MIB=N` makes the governor's reading of the process memory move by up to N MiB from reading to reading, `SLUICE_TEST_GROW_HOLD=1` leaves a cache that started small until the first forward, `SLUICE_TEST_PIECE_DELAY_MS=N` makes every cache piece take N ms longer (a growth still in flight when a message or an exit comes), `SLUICE_TEST_PIECE_HUGE=1` asks the kernel for huge pages for the cache pieces again, `SLUICE_TEST_GOV_SCRIPT=FILE` feeds the governor scripted readings (read once; lines `SECONDS MEM_AVAILABLE_MIB PSI_PERCENT`, seconds since the first reading), `SLUICE_TEST_ALLOCATORS=N` sets the number of piece allocator threads per cache (1 to 16, default 4: the regrow scaling measurement), `SLUICE_TEST_PREPOPULATE=1` faults a piece's pages in before its import (with `SLUICE_TEST_IDLE_LOG`: measurement only), `SLUICE_TEST_GOV_EXTRA_MIB=N` adds N MiB to the governor's reading of the process memory at the regrow only (another process took it while idle: the governor's own room rule then gives the budget), `SLUICE_TEST_RELEASE_IN_DECODE=1` calls the release inside a decode (it must die); `SLUICE_TEST_REPL=1` lets the retired `-i` run (section 13; test only, removed with the server plan's E7.7; `tests/isolate_config.sh`, `tools/soak.py` and `tools/tools_reliability.py` set it; without it `-i` is refused with a message, exit 1); `SLUICE_TEST_MEM_TRACE=1` prints `mem N: imports total T live L` on stderr after each `turn N:` line (needs `--stats`; the SYCL import counters, 0 and 0 in a CPU-only build; used by `tools/soak.py`); `SLUICE_TEST_INTERRUPT_AFTER=N` acts as Ctrl-C after N generated tokens of the first reply that gets that far; `SLUICE_TEST_INTERRUPT_PREFILL=K` acts as Ctrl-C after the first batch of the K-th turn tried (a turn of more than one batch), `K:last` after its last batch; `SLUICE_TEST_DUMP_HISTORY=FILE` writes the token ids of the context, one per line, when the session ends; `SLUICE_TEST_CHAT_TRACE=FILE` writes one line per chat callback (`token`, `think N`, `reply_end`, `message out|err TEXT`, `turn_end 0|1`, `new_conversation`); `SLUICE_TEST_EXTRA_RESTORE=1` registers a second terminal restore (a window-title marker written before the bar's), `=oversize` makes the session stop with an error because the restore string it asks for is over the 96-byte slot. For `--tui` only: `SLUICE_TEST_TUI_FEED=FILE` adds the command `/feed`, which puts FILE into the conversation as a reply, piece by piece through the same screen code as generated tokens and without the model (markers in the file: byte 1 then `B` / `E` begin / end a thinking block, `H` holds until Ctrl-C, `T` ends a piece, i.e. one token, `S` writes 300 KB to stderr, `W` starts a thread that keeps writing lines to stderr, `M` a thread that writes 200 KB of filler and then 3000 numbered `MARKER` lines); `SLUICE_TEST_TUI_FEED_CHUNK=N` also cuts the pieces every N bytes and `SLUICE_TEST_TUI_FEED_MS=N` waits N ms after each piece (default 2); `SLUICE_TEST_TRIM_PAUSE_US=N` waits N microseconds inside the stderr trim (term_stderr_trim) so that a racing writer is certain (marker byte 1 then `W` in the feed starts such a writer thread); `SLUICE_TEST_POLL_LOG=FILE` writes, for every tick of a reply, the milliseconds since the previous tick and whether a reply was live. `SLUICE_TEST_TOOLS_PAUSE_US=N` (tools) waits N microseconds between the scope check of a tool call and the opening of its files, so `test_swap` in tests/test_tools.c can swap a symlink in that window. `SLUICE_TEST_SYCL_FAIL=KIND:WHERE[:N]` (the `sycl_fail` test; no effect when unset; a malformed value is refused): injects a GPU error at a kernel entry. KIND `oor` (OUT_OF_RESOURCES thrown by the entry), `lost` (DEVICE_LOST thrown by the entry), `async` (a failed host task, which the driver reports asynchronously at the next wait) or `escape` (an exception no guard catches, which reaches the terminate backstop: one line `uncaught exception outside a guarded GPU entry`, exit 1); WHERE a kernel name (`sk_mm_experts`, `sk_attn`, `sk_route`, `gpu_create` for the creation of the backend, ...) or `#N`, the Nth kernel entry of the process; the optional `:N` the Nth call of that kernel. Example: `SLUICE_TEST_SYCL_FAIL=oor:sk_mm_experts:5`.

**Soak test (`tools/soak.py`).** A long piped `-i` session (the tool sets `SLUICE_TEST_REPL=1` itself) that checks for leaks and drift. Run it inside the model lock and a capped scope (a 500-turn run takes about an hour; give `timeout` 10800):

```sh
flock build/model-run.lock systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 timeout 10800 \
  python3 -I tools/soak.py --sluice build/sluice --model models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --csv soak.csv --turns 500 --reset-every 50 -- --cache-mib 4096 --draft-max 2
```

Flags after `--` go to sluice (`--draft-max 0`, `--cpu`, `--mem-target-gib 14`). `--memhog 3` runs `tools/memhog.py 3 120` in a loop in its own scope next to the session so the governor shrinks and grows (use it with `--mem-target-gib`). The turns are short, about 1.3K tokens and thinking (with `/think`), with `/reset`, `/preset` and `/stats` in between; the CSV has one row per turn (VmRSS, VmLck, VmHWM, imports, tok/s). It prints a summary and exits 1 when a rule fails: at each `/reset` after the second, RSS and VmLck are within 16 MiB of the second one (the first `/reset` cycle holds the one-time warm-up step, about 400 MiB of RSS when the first long turns touch new pages; at least three `/reset` checkpoints are needed, so a 20-turn run uses `--reset-every 5`; the rule is `tools/soak_rules.py`, checked without a model by `tests/test_regress.py`) (plus the KV pages of a higher context reached since), live imports equal the baseline's, total imports do not change after turn 2 (the fixed cache makes all its pieces at load), and per turn type and 2,048-token context band (6 turns at least; speed falls with the context, so only like contexts are compared) the tok/s of the last 10% is at least 75% of the first 10%'s. With the governor (two exceptions to the rules above) the rules compare RSS and VmLck net of the live imports (64 MiB each) and the live imports only have to stay within 1 and the total, which may grow with every grow of the cache; the tok/s rule is skipped under `--memhog`. The governor's exit line (`shrinks`, `grows`) is not printed by `-i`, so the summary does not report them. Other work on the machine moves tok/s: the summary prints the load average.

**Leak check.** `cmake -S . -B build-asan -DSLUICE_SYCL=OFF -DSLUICE_SANITIZE=address -DSLUICE_TEST_MODEL=...` builds a CPU-only sluice with AddressSanitizer and LeakSanitizer (nothing is mlocked in that build, see [testing](dev/testing.md)); `ctest -R leaks` or `tests/test_leaks.sh model build-asan` runs the `-i` sessions under it. gcc's libasan needs the `libasan` package; on a host without it configure with `-DCMAKE_C_COMPILER=$ONEAPI_ROOT/compiler/latest/bin/icx` (its runtime is used). Never use this build for measurements.

## 14. Full-screen use (`--tui`)

```sh
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tui -P chat -c 65536
```

`--tui` shows the conversation on the terminal's alternate screen: the conversation on top, the input box under it, the status bar on the last line. It takes the flags of section 13 (`-P`, `--temp`, `--think`, `-c`, `--cache-mib`, `--draft-max`, `-n`, `--stats`, `--system`; `--status` has no effect) and the same commands (`/help`, `/quit`, `/reset`, `/preset`, `/think`, `/system`, `/paste N`, `/file PATH`, `/stats`; section 13), plus `/settings`. `--tui-mouse on|off` (default on) switches the mouse wheel and clicks on or off; with mouse reporting on, the terminal's own text selection needs Shift held. Replies, Ctrl-C, pastes and files follow the rules of section 13 and give the same token ids as `-i` for the same conversation (what is drawn never changes what the model gets). `-i` is refused before the model file is opened, alone or with `--tui` (section 13, exit 1); only with the test switch does `-i --tui` give `error: -i and --tui are two different interfaces ...`. `--tui` with `-p`, `-f`, `--tokens` or `--chat` is refused (`-p/-f/--tokens/--chat run once; --tui is interactive: use one or the other`), and `--system`, `--tools`, `--tools-root` and `--tools-max-calls` without `--tui` say `needs --tui` / `need --tui`, while `--status` without `-i` (which has the status bar) says `--status has no effect here: --tui ignores it and a one-shot run has no status bar`. **File and paste chips in `--tui`:** a `/file` chip is numbered like a paste, `[file #2 notes.txt · 1.5 KB]` (in `-i` it stays `[file notes.txt · 1.5 KB]`, and `-i`'s `/paste N` lists pastes only). `/paste N` opens paste or file N in a panel titled with the chip (`file #2 notes.txt`), and so does a left click on its chip in a sent message of the conversation (a chip cut by a line wrap is opened with the command); Esc closes the panel. Text that comes from outside (file names, file text, paths in messages) is shown safely: control characters, invalid UTF-8 and C1 characters appear as \ufffd, never as terminal commands, and a long title is cut to the panel.

**Refusal.** `--tui` needs a terminal on stdin and stdout and a `TERM` that is set and not `dumb`. Otherwise sluice prints `the full-screen interface needs a terminal. For one answer use -p TEXT or -f FILE (add --chat for the chat template).` and exits with status 1 before the model file is opened.

**Layout.** The status bar (the fields of section 13) is the last row. The input box is above it, one row at first; it grows with the lines of the message up to half of the window's rows and then scrolls to keep the cursor row visible. A rule (a line of `─`) separates it from the conversation, which fills the rest. The window must be at least 20 columns by 6 rows; below that sluice shows `terminal too small` until it is resized. A resize redraws everything at once, also during a reply. While a reply is generated the input box shows `generating - Ctrl-C stops the reply`.

| Key | Effect |
|---|---|
| PgUp, PgDn | Scroll the conversation by a page. |
| Home, End | With an empty input box: jump to the start / the end of the conversation (End follows the reply again). With text in the box they move the cursor as in section 13. |
| Ctrl-Home, Ctrl-End | Always jump to the start / the end of the conversation, also with text in the box. |
| Mouse wheel | Scrolls the conversation (3 rows a notch), or the panel that is open. A left click on a `▸ thinking` line opens or closes that block. |
| F1 | Help: the keys and the commands, in a panel. |
| Ctrl-P | The preset picker: Up / Down, Enter applies the preset like `/preset NAME`, Esc leaves it. `/preset` without a name opens it too. |
| Ctrl-T | Shows or hides the text of all thinking blocks. |
| Ctrl-R | Asks `y` / `n` and then resets the conversation like `/reset`. |
| Esc | Closes the open panel. |
| Enter, Alt-Enter, Ctrl-J, editing keys | As in section 13. |
| Ctrl-C | Before the first reply token: the turn is dropped. After it: the partial reply is kept. Both as in section 13. At an empty input box the hint, and a second one within 3 s exits. |

The conversation follows the reply as it streams, unless you scrolled up; then the view stays where it is and the rule starts with `-- scrolled, End follows `. Scrolling works while a reply streams. During a reply the pane keys (PgUp, PgDn, Ctrl-Home, Ctrl-End, the wheel, clicks, Ctrl-T, and Home / End while nothing was typed ahead) work at once; every other typed key waits and lands in the input box when the reply ends, as in `-i` (Enter included: a line typed ahead is sent then). Ctrl-C is read as the byte 0x03: the session keeps ISIG off from start to end. **Partial key sequences** (the rule is the same at the prompt of `-i` and `--tui` and during a reply): a control byte (below 0x20: Ctrl-C, Escape, ...) never belongs to a pending `ESC [`, `ESC O` or lone `ESC` sequence; the pending sequence is dropped and the byte acts at once, so Ctrl-C stops a reply or clears the box on its first press (`ESC` followed by Enter is still Alt-Enter, `ESC` plus a printable key is an Alt-key and ignored). A sequence that is still incomplete 50 ms after its last byte (each new byte restarts the clock) is dropped whole and silently, and its bytes never become text. This changes `-i` on a terminal: before, a half `ESC O`, a lone `ESC` and a half `ESC [` swallowed a following Ctrl-C and left `[5`-style text in the input; piped `-i` input is unchanged. A bracketed paste that starts during a reply is kept whole and handed to the input box when the reply ends, as one literal paste. A message you send is shown in bold after `> `; a long paste or a file in it is a cyan chip (`[pasted #1 · 4,096 chars · 12 lines]`, `[file name.txt · 1.2 KB]`), and `/paste 1` shows the paste in a panel. The keys are polled at the ticks of the engine (every token and prefill batch), so a key waits for the token being computed: in a measured 150-token reply the gap between two polls was 72 ms at the median and 136 ms at most, and a prefill batch of a short prompt took 300 ms (tests/pty_drive.py `tui_pollgap`); the 50 ms rule for half sequences therefore counts polls, not time, during a reply.

**Conversation.** A reply is drawn as light markdown while it streams (the text kept and sent to the model is untouched): fenced code blocks (framed with `┌─ lang` / `│ ` / `└─`, never reflowed, a long line is cut at the right edge; a fence that is not closed yet is drawn as code), headings `#`, `##`, `###` in bold, bullet and numbered lists with a hanging indent when they wrap, `**bold**`, `*italic*` and `` `code` `` (reverse video); a mark without its closing partner stays plain text. Wrapping is by cell width (CJK and emoji clusters as in the input box). `/reset`, `/system` and Ctrl-R y empty the conversation pane (old messages, chips, thinking blocks) and show `new conversation`. A closed thinking block is one dim line `▸ thinking · N tokens`; while it streams, its last line is shown under it. Ctrl-T or a click opens it (`▾`). With the box empty the rule under the conversation shows a one-line key help. **Panels** (F1, Ctrl-P, Ctrl-R, `/stats`, `/settings`, `/paste N`) open over the top of the conversation, take every key until Esc (a bracketed paste still goes to the box), and leave the conversation and the box as they were. `/settings` lists the settings in force and the layer each came from (the table that `-P` prints at start). Panels open when no reply is running.

**Where the screen is restored.** Mouse reporting is switched off, then the alternate screen is left (and the cursor shown) after raw mode and bracketed paste are off, on `/quit`, Ctrl-D, the second Ctrl-C, `exit`/`die`, SIGTERM, SIGHUP and the fatal signals (the handlers restore, then re-raise). The shell's screen comes back as it was. Everything written to stderr during the session (a `die()` message, an engine warning) is held in memory and written to the real stderr after the screen is left, so it shows on the normal screen (only the last 64 KiB are kept, and the replay starts with `[sluice: N bytes of earlier error output were cut]` when more was written); messages of the editor (a failed `/file`, the 4 MiB paste cut) appear as lines in the conversation.

**Tests.** `tui_refuse` (no model) and `tui` (model, pseudo-terminal) in section 8; the test-only switch `SLUICE_TEST_DUMP_HISTORY=FILE` works as for `-i` (a path in a missing directory forces the `die()` that `tui_restore:die` checks).

## 15. Tools (`--tui`)

The model can look at the project with four read-only tools: `list_dir(path)`, `read_file(path, start_line, max_lines)`, `find_files(pattern)` and `search(text, path)` (a string or an extended regular expression). Nothing writes a file, runs a command or reaches the network. The call format is the model's own (for Qwen3.6 the `<tool_call><function=NAME><parameter=P>` form of its chat template); it comes from the profile's `tool.*` keys (section 12), and the first message of a conversation carries the tool list in the system turn (about 600 tokens, `/reset` sends it again).

```sh
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tui -P coder -c 32768
build/sluice -m ... --tui --tools auto --tools-root ~/project
```

| Flag | Meaning |
|---|---|
| `--tools off` | No tools: nothing is added to the prompt and nothing changes (byte for byte). The default of the test-only `-i`. |
| `--tools auto` | Calls inside the root run without asking; a hidden or secret file asks first. The default of `--tui`. |
| `--tools ask` | Every call asks first. |
| `--tools-root DIR` | The only directory the tools read (default: the working directory). A path is resolved with `realpath` and checked after that, so `..` and symlinks cannot lead out of it. |
| `--tools-max-calls N` | Calls per user turn (default 8). A call beyond the limit gets the result `error: tool call limit reached (N calls this turn); answer with what you have`, and the model continues and answers (if it keeps calling after that, three passes later you get a note and the turn stops). All results of one turn together are cut at 64 KiB. |

**What is never readable:** anything outside the root, whatever is approved: an absolute path, `..`, a symlink that points out. A path is judged first as written (joined to the root, `..` resolved without looking at the disk) and then with `realpath`, so a path that does not exist outside the root is refused with the same message as one that does (nothing is told about the outside). A sibling directory whose name starts with the root's name is outside. **What asks, even in `auto`:** a target (the `path` of the call) that is hidden (any part of the path starts with `.`) or secret (a part matches `.env`, `.env.*`, `.envrc`, `*.pem`, `*.key`, `id_*`, `.netrc`, `.npmrc`, `.pypirc`, `*.p12`, `*.pfx`, `*.kdbx`, `*.keystore`, `*.jks`, `credentials`, `credentials.json`, `secrets.*`, `.htpasswd`, `.git-credentials`, or the path is `.git/config`, or a part is `.ssh`, `.gnupg`, `.aws`, `.kube` or `.docker`; the list is `secret_names` in src/tools.c; the names are matched upper and lower case alike, so `.ENV`, `ID_RSA` and `KEY.PEM` ask as secrets). `read_file` and `search` read regular files only: a FIFO, socket or device in the root is refused (and never blocks); `list_dir` shows it by name. **An approval opens that target and nothing below it that the rules close:** everything a listing or a search meets is judged again by its full path from the root, so dot-named entries are never listed or searched, and a secret path (`.git/config`, a nested `.env` or `.ssh/key`, `sub/id_rsa`) is shown only when the call's own target was approved as secret. A yes in `--tools ask` to a call that asks only because every call asks opens nothing that `auto` keeps closed; an "always" answer for such a class (for example `search:any`) is no stronger. Listings and searches say how many entries they left out. `find_files` and `search` do not walk into `build`, `build-*`, `node_modules`, `__pycache__`, `target`, `dist` and `venv` (asked for by name, they are searched); symlinks are not followed. Binary files (a NUL byte or invalid UTF-8) are refused. Limits: a result is cut at 32 KiB, 400 lines (200 by default for `read_file`), lines at 400 bytes (a file with one huge line is read in a bounded buffer), 300 directory entries, 200 found paths, 100 matches, 20,000 files walked; the cut is noted in the result so the model can ask for the next part. A result that does not fit the rest of the context is cut to what fits (with a note in it and a note to you); if even a short cut does not fit, the turn ends with a message.

**Approval.** In `--tui` the input box shows `allow this call? ... y yes, n no, a always for this kind`: `y` runs it, `n` or Enter denies it (the model is told the user did not allow it), `a` runs it and stops asking for the same tool and kind of path (for example `read_file` on secret files) for the session; Ctrl-C denies and stops the reply. In `-i` on a terminal the same question is asked on the line; with piped input there is nobody to ask and the call is denied.

**What you see.** `--tui`: a dim line `▸ tool 1 · read_file path=src/term.c` for each call and a chip `[result #1 · ran · 21 lines · 684 bytes]` under it; `/result N` shows the whole result in a panel. `-i`: `[tool 1] read_file path=...` and `[tool 1] ran: 21 lines, 684 bytes`. The model's own call text stays visible in its reply. You can run a tool yourself with `/tool NAME k=v ...` (for example `/tool read_file path=src/term.h start_line=1 max_lines=20`); it goes through the same checks and approval, shows the result, and sends nothing to the model.

**Ctrl-C** during a tool loop stops it: a reply being generated is stopped as usual (the partial reply stays in the context), the calls of an interrupted reply are not run, and the loop ends. Each pass of the loop is a turn of its own (the turn counts and the stats line include it); a pass dropped by Ctrl-C before its first token leaves the model's call without its results in the context. A call inside a markdown code block (a line starting with three backticks opens one) is text, not a call. A malformed call (an unknown tag, a missing parameter close, a name with odd characters, a reply that ends inside a call) is answered with an `error: malformed tool call: ...` result and the model can try again.

**Tests.** `tools` (the parser, the tool list, the scope rules; no model), `tools_model` (piped `-i`: the prompt with tools off, approval without a terminal, the call limit, one task) and the `tui_tools:*` and `ed_tools:*` scenarios of `tui` and `interactive` (section 8). The reliability of the model with the tools is measured in docs/results.md.

## 16. The config file (settings once)

sluice reads `$XDG_CONFIG_HOME/sluice/config`, or `~/.config/sluice/config` when `XDG_CONFIG_HOME` is unset or empty. `--config FILE` reads another file (a missing file is an error); `--no-config` ignores the default file. A missing default file is fine and silent. When a file is used, the first line on stderr names it (`sluice: config /home/you/.config/sluice/config`; never on stdout). The file has the profile syntax (section 12): `key = value` lines, whole-line `#` comments, no trailing comments. Every problem is an error `FILE:LINE: message` that stops sluice before the model file is opened: an unknown key (a typo is never ignored), an unknown section, a duplicate key, a bad value, and the options that belong on the command line.

A working example:

```
# ~/.config/sluice/config
model = ~/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
preset = coder
cache_mib = 6144
ctx = 32768
tools = ask
tui_mouse = off

[model Qwen3.6-35B-A3B]
temp = 0.5
```

Every line takes effect: the `coder` preset is the default for the settings the file does not give (top-p, top-k, min-p, presence penalty, `--draft-max`, thinking), `cache_mib = 6144` replaces the preset's 8192 and `temp = 0.5` replaces its 0.6 for this model. `sluice -P planner` or `/preset planner` then replaces all of these with the planner preset's values for the keys it sets, and the config's other keys stay.

Keys at the top level:

| Key | Same as | Values |
|---|---|---|
| `model` | `-m` (`~` is your home directory; only at the top level) | path |
| `preset` | `-P` | a preset of the model's profile |
| `temp`, `top_k`, `top_p`, `min_p`, `presence_penalty`, `draft_max`, `cache_mib`, `think` | `--temp`, `--top-k`, `--top-p`, `--min-p`, `--presence-penalty`, `--draft-max`, `--cache-mib`, `--think` | as the flags; `think` is `on` or `off`; `top_k` up to 2147483647, `draft_max` up to 62, `cache_mib` up to 1073741824 |
| `ctx`, `batch`, `threads` | `-c`, `-b`, `-t` | whole numbers, 1 to 2147483647 |
| `device` | `--gpu`, `--cpu` | `gpu` or `cpu` |
| `mem_target_gib` | `--mem-target-gib` | a number from 0 (off) to 1048576 |
| `idle_release` | `--idle-release` | seconds without input before the expert cache is given back in `--tui` and `-i`: a number from 0 (never) to 1048576; default 300 |
| `idle_floor_mib` | `--idle-floor-mib` | MiB the cache keeps while released; 0 (default): the smallest it can be |
| `preload_hot` | `--preload-hot on\|off` | `--tui` and `-i` on the GPU: fill the cache from the hot list while the prompt waits (default on when `profiles/<arch>.hotlist` exists) |
| `grow_background` | `--grow-background on\|off` | `--tui` and `-i` on the GPU: start with a small cache (the idle floor) and grow it in the background (default on) |
| `tools` | `--tools` with `--tui` | `off`, `ask` or `auto` |
| `tools_i` | `--tools` with the test-only `-i` (not for users; section 13) | `off`, `ask` or `auto` |
| `tools_max_calls` | `--tools-max-calls` | whole number, 1 to 2147483647 |
| `tui_mouse`, `status` | `--tui-mouse`, `--status` | `on` or `off` |

`tools` and `tools_i` are two keys because the defaults differ (auto with `--tui`, off with the test-only `-i`) and `auto` in a config that was written for the full-screen interface should not silently switch tools on in a plain `-i` session; `tools_i` stays accepted (the test path reads it; a user's `-i` is refused before any config key matters), and a config file that names it never breaks `--tui` or one-shot runs; a key that is not named keeps its mode's default. `tools`, `tools_i`, `tools_max_calls` and `status` are ignored by a one-shot run (`-p`, `-f`, `--tokens`), where the flags are an error.

Refused, each with a message naming why (`'tokens' is a per-run option; give it on the command line`): per-run options (`-p`, `-f`, `--tokens`, `--chat`, `-n`, `--seed`, `--system`, `--dump-*`, `--prompt-cache`, `--expert-counts`, `--preload-mib`, `--stats`, `--warm-tokens`), test and benchmark switches (`--bench-fill-context`, `--ignore-eos`) and `--tools-root` (it widens what the model may read, so it is a decision of one run). The names are the flag names with `_` for `-` and without the dashes (`dump_logits`).

**Per-model sections.** `[model NAME]` applies after the GGUF is opened, to the model whose name is NAME. The names are those of the per-model profile (section 12): `general.basename` and `general.finetune` as `basename-finetune`, `general.basename`, `general.size_label`; the file is not hashed. A model can match several sections (`Qwen3.6-35B-A3B` and `35B-A3B`); the more specific name, in that order, has the last word. A section's keys override the top level (any key but `model`). A section for another model is not an error.

**Precedence**, lowest to highest: built-in < architecture profile < GGUF `general.sampling.*` < per-model profile < the preset named by the config's `preset` < config file (top level, then the matching `[model NAME]` section) < preset chosen with `-P` or `/preset` < flags. Machine keys (`ctx`, `batch`, `threads`, `device`, `mem_target_gib`, tools, mouse, status, `model`) have no profile layer: a flag beats the config. `-P` (or `/preset`) becomes the preset shown and sits above the config, so it decides every key it sets; for the keys neither it nor the config's own values set, the preset the config names still applies; flags win over all. `--preset` (also printed at start when the config names a preset) and `/settings` print a config value as `<- config FILE:LINE`. `/preset NAME` in `-i` and `--tui` re-resolves all of it, so the config keeps its values for the keys the new preset does not set. A number outside its range (`ctx = 3e9`), an unknown `preset` and the other bad values are errors with the file and line.

`--help` lists `--config` and `--no-config`. The test harnesses set `XDG_CONFIG_HOME` to an empty directory (`tests/isolate_config.sh`), so no test reads your file. The measurement tools (`tools/bench.py` and with it `tools/regress.py`, `soak.py`, `bench_sustained.py`, `tools_reliability.py`, `bench_cache.sh`, and in `tools/sycl/` `sweep_cell.py` (the power sweep, which runs as `sudo -u USER -H` and so keeps your home), the `y5*_paired.py`, `y5e_cmp.py`, `y5e_ctx.py`, `y5a_ab.*` and `y5f_profile_runs.sh` launchers) start sluice with an empty or missing `XDG_CONFIG_HOME`. Launchers that also pass `--no-config`: `tools/bench.py` (with `regress.py`; not to a `SLUICE_BASE` binary), `sweep_cell.py` (not to an explicit `--bin`), `soak.py`, `bench_sustained.py`, `tools_reliability.py`, `bench_cache.sh`, and, for the `new` binary only, `y5d_paired.py`, `y5e_paired.py`, `y5f_paired.py` (the `base` binary may predate the flag). Launchers that only set the environment (a `/nonexistent-sluice-config` or an empty directory, which means no file): `y5e_cmp.py`, `y5e_ctx.py`, `y5a_ab.py`, `y5a_ab.sh`, `y5f_profile_runs.sh`, since they run whatever engine they are given. So your file never changes a measurement, a sweep table or the speed-regression verdict; `tests/test_regress.py` checks the command lines, the environment `run_one`, `sweep_cell.py` and the `y5*` python launchers pass (with a fake `subprocess`; `y5a_ab.py` and the shell launchers by their source).
