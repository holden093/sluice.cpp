# Engine

A C inference engine for Qwen3.6-35B-A3B (GGUF arch `qwen35moe`), built for one laptop: Core Ultra 7 258V, 32 GiB RAM, PCIe 4 NVMe. It keeps routed experts in a fixed-size RAM cache and streams the rest from NVMe with `O_DIRECT`, so its memory use is set by you and page-cache eviction cannot slow it down.

The CLI generates text, reuses a shared prompt prefix between runs with `--prompt-cache FILE`, holds a memory target with `--mem-target-gib`, and can draft with the MTP head using `--draft-max`. By default the whole forward pass runs on the integrated GPU through Vulkan, while experts still stream from NVMe on the CPU. `--cpu` runs everything on the CPU. A server is not implemented. See the [plan](docs/plan.md) and [results](docs/results.md).

## Build and run

```sh
cmake -S . -B build -G Ninja
cmake --build build
build/engine -m Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --chat -p "Why is the sky blue?" --cache-mib 8192 --stats
```

The binary uses `-march=native` and requires AVX-VNNI-INT8, so it runs only on similar CPUs. Run `build/engine` without arguments for all options.

## How it works

Each token uses 8 of 256 experts per layer. Non-expert tensors stay in RAM, except token embeddings, whose rows are read on demand. When a layer has routed its tokens, the cache pins that layer's experts and loads the misses in parallel on the compute threads.

Eviction is LRU, with one change: an expert first loaded during a multi-token batch is the next to be evicted, so a long prompt cannot flush the hot set.

Prompt batches decode each weight row once for four tokens at a time. The KV cache is stored by head, and by slice for values, so a scan reads contiguous memory, and all query heads of a KV head scan it together.

Memory is locked as it is touched, so the desktop cannot push it to swap.

| Part | Size |
|---|---|
| Fixed tensors and recurrent state | 1.9 GiB |
| KV cache | about 20 KiB per token of context |
| Expert cache | `--cache-mib`, at least one layer per expert size (about 0.9 GiB in total) |

With `--mem-target-gib N`, the governor keeps the whole process near N GiB. The cache gives way as the KV grows, shrinks when the system is short of memory, and recovers slowly afterwards. Context grows up to `-c`, and a full context ends generation with a message.

## GPU

`--gpu` imports the weights, KV, recurrent state and expert cache into the GPU without copies, so memory use stays almost the same (about 0.6 GiB more). After each layer's routing, the GPU waits while the CPU loads that layer's experts; during a prompt batch of at least 1024 tokens, without `--mem-target-gib` (the governor), the CPU prefetches the next layer's experts from NVMe while the GPU runs the current layer; unused prefetched slots keep their pages until the cache shrinks. Batch reads and prefetches use 32 reader threads per cache. It needs Vulkan 1.3, an integrated GPU with 16-wide subgroups, and `VK_EXT_external_memory_host`, and has been tested only on the Arc 140V with Mesa 26.2.5. CPU against `--gpu`, 3 alternated rounds, medians:

| Measure | CPU | `--gpu` |
|---|---|---|
| Generation, 8K / 32K / 128K cells | 10.90 / 6.81 / 2.94 tok/s | 14.55 / 12.00 / 9.31 tok/s |
| Prompt, 1,314 tokens | 41.96 tok/s | 106.74 tok/s |
| Short prompts, generation | 10.1-12.8 tok/s | 12.5-15.7 tok/s |

The GPU is the default, and `--cpu` selects the CPU. The prompt batch defaults to 2048 tokens (`-b`), which reads each expert once per larger batch. At `-c 131072` it costs 0.88 GiB of GPU working memory, against 0.40 GiB at `-b 512`. Shaders are compiled by `src/shaders/build.sh` in a container and committed as `.spv`, so building needs only the Vulkan headers and loader. Batches of 64 tokens or more use a tiled matrix kernel (`src/shaders/mt.comp`: 64 weight rows by 64 input rows per group, each weight sub-block decoded once into shared memory), smaller ones `mm.comp`. For Q8_0, IQ3_S and IQ4_XS weights the tiled kernel is `src/shaders/mx.comp` (same tile, the integer dot products on the device's int8 cooperative matrix) when the device has `VK_KHR_cooperative_matrix` with the 8x16x32 shape; the engine prints `coopmat int8 8x16x32 on` or `off` at start, and `ENGINE_GPU_NO_COOPMAT=1` forces `mt.comp`. The DeltaNet state update uses `src/shaders/gdn2.comp` (each 16-lane subgroup owns 8 state rows, no barriers) for batches of 4 or more tokens, and `gdn.comp` for decode. `ENGINE_GPU_PROFILE=1` prints GPU time per kernel at exit, and `ENGINE_GPU_TIMING=1` the GPU busy and idle time of each big batch.

## Benchmarks

Measured with the CPU power-limited at about 2.2 GHz, because of a battery fault that day, so absolute speeds are low. Prompt of 1,314 tokens, then 300 greedy tokens generated past end of turn. 8 threads, 3 alternated rounds, medians. Each process starts with an empty expert cache. llama.cpp is commit `669204e` with its best kernels and a warm page cache, and its RSS includes the mapped model file.

| Engine | Expert cache | Peak RSS GiB | Prompt tok/s | Generation tok/s | Generation hit rate |
|---|---|---|---|---|---|
| llama.cpp | n/a | 17.05 | 37.07 | 6.92 | n/a |
| this engine | all experts | 14.71 | 25.95 | 8.38 | 99.5% |
| this engine | 8.2 GiB | 10.16 | 26.92 | 7.17 | 95.1% |
| this engine | 4.5 GiB | 6.50 | 26.74 | 5.91 | 83.0% |
| this engine | 2.7 GiB | 4.69 | 26.40 | 5.27 | 70.0% |

The engine is ahead on generation with enough cache and on memory, and behind on a first read of a prompt. Resending a prompt with a changed ending took 6.70 s to first token with `--prompt-cache`, against 39.66 s without it. Full results, including what did not work, are in [docs/results.md](docs/results.md).

## Recommended settings

```sh
build/engine -m model.gguf -f prompt.txt --chat --mem-target-gib 16 --prompt-cache cache.bin --stats
```

- `--mem-target-gib 16` holds the whole process near 16 GiB and gives way to the rest of the system.
- `--prompt-cache FILE` is the largest gain for repeated prompts. Delete the file if it is refused.
- `--draft-max` is off by default. MTP gained 14-15% on code and lost on prose at 8.2 GiB, short of the 25% it needed. It can still help code-only work, especially at smaller caches.
- `--preload-mib` helps little below a whole-model preload.
- The GPU, the default, is faster on every measured setting on this machine, most at long context and on long prompts. Use `--cpu` where there is no integrated GPU.
- The default context is 32,768 until a run at full power settles it. Speed falls as context fills, because attention cost grows with it: 4.06 tok/s at 32K cells while power-limited.

To reproduce: `python3 -I tools/bench.py final 3`.

## Tests

```sh
ctest --test-dir build                        # unit tests, plus model and GPU tests with -DENGINE_TEST_MODEL
tools/build_reference.sh                      # builds llama.cpp into reference/ and build/ref_dump
tests/verify_reference.sh model.gguf build    # tokenizer, routing, layers and logits against llama.cpp, on the GPU
tests/verify_reference.sh model.gguf build --cpu   # the same on the CPU
```

Results cannot be bit-exact, because float noise flips 8-bit quantization rounding and that grows through the layers. llama.cpp shows the same spread between its own kernels, so the check measures that spread on each run and requires the engine to stay within it and pick the same top tokens.
