# Engine

A C inference engine for one model: Qwen3.6-35B-A3B (GGUF architecture `qwen35moe`), built for one machine, an Intel Core Ultra 7 258V laptop with 32 GiB RAM and a PCIe 4 NVMe drive. It runs the forward pass on the integrated GPU through Vulkan compute, and it streams the routed experts (8 of 256 per layer for each token) from NVMe into a RAM cache of a size you choose. `--cpu` runs everything on the CPU instead.

What it is not:

- It is a command-line tool. There is no server.
- It runs one model architecture (`qwen35moe`). Other models are refused.
- It has been tested on one machine (the one above, with Mesa 26.2.5 on the Arc 140V GPU). Other hardware may work, but nobody has checked.
- llama.cpp is the test reference (a pinned checkout under `reference/`) and the source of the tables in `src/tables.c`. It is never linked into the engine.

## Requirements

- Linux. The expert cache uses `O_DIRECT` and `mlock2`.
- An x86-64 CPU with AVX-VNNI-INT8, F16C and FMA. The build uses `-march=native`, so the binary runs only on CPUs like the one that built it.
- For the default GPU path: an integrated GPU with Vulkan 1.3, 16-wide subgroups and `VK_EXT_external_memory_host`. Without such a GPU, use `--cpu`.
- Build tools: CMake 3.20 or newer, a C11 compiler, Ninja (the commands below use it; CMake's default generator also works), and the Vulkan headers (`vulkan/vulkan.h`) and loader (`libvulkan.so.1`).
- The model file `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (the file the project is tested with, 18.2 GB), listed at <https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF>, and free disk space for it.
- RAM: 32 GiB on the test machine. The process peaked at 13.5 GiB resident at `--cache-mib 8192` in the prefill runs (results.md, Phase 10 Step 1) and can be held near a target with `--mem-target-gib`.

## Build and first run

```sh
cmake -S . -B build -G Ninja
cmake --build build
```

Build options: `ENGINE_VULKAN` (default ON, the GPU backend) and `ENGINE_SYCL` (default OFF; needs `-DENGINE_VULKAN=OFF`, icpx and Level Zero; see `tools/sycl/host_build.sh`, which builds and tests natively; `tools/sycl/engine_build.sh` does it in the oneAPI container).

```sh
build/engine -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --chat -p "Why is the sky blue?" --cache-mib 8192 --stats
```

SYCL build (optional, replaces the Vulkan backend; both cannot be built together): `tools/sycl/host_build.sh` configures `build-sycl/` with gcc for the C sources and the oneAPI `icpx` for `src/sycl/*.cpp`, builds it and runs ctest. In that build the default GPU path and `--gpu` run the forward pass with SYCL kernels (`src/sycl/gpu_sycl.cpp`), and `--cpu` runs the CPU. Run it with `tools/sycl/engine.sh` (the same options as `build/engine`), which puts the oneAPI runtime libraries on `LD_LIBRARY_PATH`; the binary does not find them otherwise. Single-token decodes (and 2-3 token batches) run the routed experts with a few-member kernel (`mv_experts`) that reads the weights near memory speed for IQ4_XS and Q6_K and gives the same bits as the batch kernels (`SK_EXP_NOMV=1` turns it off). The routed IQ3_S gate/up expert slots are stored in a planar layout (repacked once after each NVMe read, same bytes and slot size, same outputs; `ENGINE_SYCL_PLANAR=0` turns it off). Its device code is built ahead of time for this GPU (Lunar Lake; CMake variable `ENGINE_SYCL_TARGET`, empty for a JIT build, which compiles every kernel on the first run). With a fixed cache (no `--mem-target-gib`) it makes all expert cache pieces at load, so it holds the whole cache from the start (about 13.9 GiB resident at `--cache-mib 8192`) and loads about 1.7 s slower. It needs the oneAPI compiler and runtime under `/opt/intel/oneapi` and a Level Zero GPU; without one it prints a note and decodes on the CPU.

The shaders are compiled ahead of time and committed as `.spv` files, so building needs no shader compiler. Run `build/engine` with no arguments for the list of options. [docs/runbook.md](docs/runbook.md) goes through setup, the `--stats` output, memory settings and troubleshooting step by step.

## Recommended settings

```sh
build/engine -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf -f prompt.txt --chat \
    --mem-target-gib 16 --prompt-cache cache.bin --stats
```

- `--mem-target-gib N` holds the whole process near N GiB. The expert cache gives way as the context grows or the system runs short of memory. Use it on a desktop that you also use for other work.
- `--cache-mib N` fixes the expert cache size instead. Choose it when the machine is otherwise idle: it is faster for long prompts, because the engine then prefetches the next layer's experts from NVMe while the GPU runs the current layer. Prefetch is off whenever `--mem-target-gib` is given. The two options replace each other.
- With neither option, the expert cache is fixed at 6144 MiB (the `--cache-mib` default), and prefetch is on.
- `--prompt-cache FILE` reuses the common prefix of the previous run. Delete the file if the engine refuses it.
- `--draft-max` (drafting with the MTP head) is off by default. With the verify on the GPU (Y5e) it gained 13-15% on code at depth 1 and nothing on prose or after a long prompt at an 8 GiB cache; its output equals the no-draft output.
- Power cap and cache size for day-to-day use: 25/30 W package limit with `--cache-mib 8192` (alternatives for maximum speed and for quiet, the commands to set and check the cap, and how to re-run the sweep are in [docs/runbook.md](docs/runbook.md) section 11; the numbers are in docs/results.md 'Power and cache sweep (Y5s)').
- The default context is 32,768 tokens (`-c`), and the default prompt batch is 2,048 (`-b`).

## Performance

All figures are from [docs/results.md](docs/results.md), on the test machine, GPU path, with AC power connected. Prefill is the prompt speed. "Warm" means the same ids were decoded first with `--warm-tokens`; "cold" means a new process with an empty expert cache. "Cache 8192" is `--cache-mib 8192`; "governor 16" is `--mem-target-gib 16`. The prompts are the 1,314-token `long` prompt and `real8k`, 8,192 real token ids.

Prefill, tokens per second, at `-c 131072 -b 2048` (Phase 10 Step 6a, "Speed" paragraph; `tools/bench.py prefill 4`, medians of 4 alternated runs):

| Prompt | Cache 8192 warm | Cache 8192 cold | Governor 16 warm | Governor 16 cold |
|---|---|---|---|---|
| 1,314 tokens | 365.1 | 343.9 | 253.2 | 177.9 |
| 8,192 tokens | 296.6 | 291.8 | 250.3 | 222.6 |

Prefill before Phase 10, the same settings (Phase 10 Step 1 baseline, "Phase 10 Step 1: prefill baseline" in results.md; medians of 3 alternated runs):

| Prompt | Cache 8192 warm | Cache 8192 cold | Governor 16 warm | Governor 16 cold |
|---|---|---|---|---|
| 1,314 tokens | 120.93 | 86.86 | 110.77 | 85.44 |
| 8,192 tokens | 113.23 | 105.53 | 115.33 | 105.64 |

Generation, tokens per second (Phase 10 Step 6a, "Generation" paragraph; medians of 4 alternated runs). These runs use the `code` prompt, 60 greedy generated tokens (`--temp 0 --ignore-eos`, which guarantees the 60 tokens), `-c` equal to the filled cells plus 512, `-b 512`, `--mem-target-gib 16`, `--warm-tokens 200`, and `--bench-fill-context` to fill the KV cache to the stated number of cells (a timing setup; the output is meaningless):

| KV cells | 8,192 | 32,768 | 131,072 |
|---|---|---|---|
| Generation | 16.22 | 14.46 | 9.70 |

Phase 10 (the tiled and cooperative-matrix int8 matrix kernels, the DeltaNet kernel, expert prefetch and batched reads) produced the change between the two prefill tables. Speeds vary by a few percent from run to run, more when the desktop is busy. The older benchmark against llama.cpp (a CPU-only comparison made while the CPU was power-limited) is kept in results.md as history under "Final comparison".

## How it works

- **Expert cache.** A fixed pool of slots in RAM, filled with `O_DIRECT` reads, so page-cache eviction cannot slow it. Eviction is LRU, except that an expert first loaded during a multi-token batch is evicted first, so a long prompt cannot flush the hot set. Batch reads and prefetches use 32 reader threads per cache.
- **Prefetch.** During a GPU prompt batch of at least 1,024 tokens, and only without `--mem-target-gib`, background reader threads read experts from NVMe while the GPU runs the current layer. The decoding thread starts the reads and goes on; a layer's handoff waits only for the reads that are not finished (the SYCL build reads up to 3 layers ahead, fewer when the cache holds fewer than five layers' worth of slots, the Vulkan build one). During prompts the cache gives every layer the same share of its slots and drops the least used experts of a layer over its share first, so each layer re-reads about the same amount instead of the late layers re-reading everything.
- **GPU path.** The whole forward pass is Vulkan compute. Weights, KV cache, recurrent state and the expert cache are imported into the GPU without copies. After each layer's routing, the GPU waits while the CPU loads that layer's missing experts.
- **Kernels.** Batches of 64 tokens or more use a tiled matrix kernel (`src/shaders/mt.comp`). For Q8_0, IQ3_S and IQ4_XS weights, a cooperative-matrix int8 kernel (`mx.comp`) replaces it where the device supports it. The DeltaNet state update for batches of 4 or more tokens uses `gdn2.comp`. Each shader names the CPU code it follows.
- **Memory.** Fixed tensors and recurrent state take 1.9 GiB, the KV cache about 20 KiB per token of context, and the expert cache `--cache-mib`. With `--mem-target-gib`, a governor shrinks the cache under memory pressure and grows it back slowly.
- **Prompt cache.** `--prompt-cache` saves the KV cache and recurrent-state checkpoints. A resent prompt with a changed ending resumes from the last checkpoint before the change (6.70 s to first token against 39.66 s in the Phase 3 test).

## Tests

```sh
ctest --test-dir build                       # unit tests; model and GPU tests need -DENGINE_TEST_MODEL
tools/build_reference.sh                     # builds the pinned llama.cpp into reference/ and build/ref_dump
tests/verify_reference.sh model.gguf build   # tokenizer, routing, layers and logits against llama.cpp, on the GPU
```

Results cannot be bit-exact: float noise flips 8-bit quantization rounding and grows through the layers. llama.cpp shows the same spread between its own kernels, so the check measures that spread on every run and requires the engine to stay within it and to pick the same top tokens. The runbook lists every test and how to run it.

## Documentation

- [docs/runbook.md](docs/runbook.md): setup, running, tuning, tests and troubleshooting.
- [docs/results.md](docs/results.md): every measurement, including what did not work.
- [docs/plan.md](docs/plan.md): the plan and the decisions already made.
- [AGENTS.md](AGENTS.md): notes for contributors, with the source layout.

## License

MIT; see [LICENSE](LICENSE). `src/tables.c` contains tables copied from llama.cpp (also MIT, Copyright (c) 2023-2026 The ggml authors) by `tools/gen_tables.py`; the notice is in LICENSE.
