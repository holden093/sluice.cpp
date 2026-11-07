# Engine

A C inference engine for Qwen3.6-35B-A3B (GGUF arch `qwen35moe`), built for one laptop: Core Ultra 7 258V, 32 GiB RAM, PCIe 4 NVMe. It keeps routed experts in a fixed-size RAM cache and streams the rest from NVMe with `O_DIRECT`, so its memory use is set by you and page-cache eviction cannot slow it down.

The CLI generates text, reuses a shared prompt prefix between runs with `--prompt-cache FILE`, holds a memory target with `--mem-target-gib`, and can draft with the MTP head using `--draft-max`. A server and iGPU offload are not implemented: the iGPU trial in `tools/igpu_attn.c` found the attention scan 5.4x faster alone, but not reliably faster while the CPU runs inference beside it. A second trial, `tools/igpu_gpu.c`, ran a whole generated token on the GPU with experts still streamed from NVMe, and was estimated at 13.6 against the engine's 4.6 tok/s at 32K in the same rounds. That is not ported. See the [plan](docs/plan.md) and [results](docs/results.md).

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
- The default context is 32,768 until a run at full power settles it. Speed falls as context fills, because attention cost grows with it: 4.06 tok/s at 32K cells while power-limited.

To reproduce: `python3 -I tools/bench.py final 3`.

## Tests

```sh
ctest --test-dir build                        # unit tests, plus model tests with -DENGINE_TEST_MODEL
tools/build_reference.sh                      # builds llama.cpp into reference/ and build/ref_dump
tests/verify_reference.sh model.gguf build    # tokenizer, routing, layers and logits against llama.cpp
```

Results cannot be bit-exact, because float noise flips 8-bit quantization rounding and that grows through the layers. llama.cpp shows the same spread between its own kernels, so the check measures that spread on each run and requires the engine to stay within it and pick the same top tokens.
