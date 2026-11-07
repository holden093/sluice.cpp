# Engine

A C inference engine for Qwen3.6-35B-A3B (GGUF arch `qwen35moe`), built for one laptop: Core Ultra 7 258V, 32 GiB RAM, PCIe 4 NVMe. It keeps routed experts in a fixed-size RAM cache and streams the rest from NVMe with `O_DIRECT`, so its memory use is set by you and page-cache eviction cannot slow it down.

The CLI generates text and can reuse a shared prompt prefix between runs with `--prompt-cache FILE`. MTP, a server and iGPU offload are not implemented yet. See the [plan](docs/plan.md).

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

Prompt of 1,314 tokens, then 300 greedy tokens generated past end of turn. Context 4,096, 8 threads, one run each, with a normal desktop running. llama.cpp is commit `669204e` with its best kernels and a warm page cache, and its RSS was not measured.

| Engine | Expert cache | Peak RSS | Prompt tok/s | Generation tok/s | Generation hit rate |
|---|---|---|---|---|---|
| llama.cpp | n/a | not measured | 46.5 | 8.2 | n/a |
| this engine | 14.3 GiB | 14.8 GiB | 23.0 | 12.9 | 99.5% |
| this engine | 8.2 GiB | 10.3 GiB | 21.7 | 11.1 | 95.2% |
| this engine | 4.5 GiB | 6.6 GiB | 20.9 | 8.0 | 83.1% |
| this engine | 2.7 GiB | 4.8 GiB | 20.5 | 5.9 | 70.3% |

This table is the favourable case: the long prompt has already warmed the cache, and text generated past end of turn may repeat more than normal output. On a short prompt with natural output and a 14.3 GiB cache, starting cold, the engine got 8.06 and 8.66 tok/s against llama.cpp's 7.72 and 6.79, with a 95.8% hit rate.

To reproduce: `tools/bench_cache.sh model.gguf prompt.ids build/ref_dump`.

## Tests

```sh
ctest --test-dir build                        # unit tests, plus reference and CLI tests with -DENGINE_TEST_MODEL
tools/build_reference.sh                      # builds llama.cpp into reference/ and build/ref_dump
tests/verify_reference.sh model.gguf build    # tokenizer, routing, layers and logits against llama.cpp
```

Results cannot be bit-exact, because float noise flips 8-bit quantization rounding and that grows through the layers. llama.cpp shows the same spread between its own kernels, so the check measures that spread on each run and requires the engine to stay within it and pick the same top tokens.
