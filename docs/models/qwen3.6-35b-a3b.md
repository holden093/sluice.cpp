# Qwen3.6-35B-A3B

A mixture-of-experts model: 35 billion parameters in total, about 3 billion active for each token. Architecture name in the GGUF file: `qwen35moe`.

## The file

- File: `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`, 18.2 GB (18,209,036,576 bytes).
- Source: <https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF> at revision `5bc3e238` ([pinned download URL](supported-files.md#download-pinned-revisions)). Put the file in `models/`. The tests expect `models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`.
- Checksum: Hugging Face lists this SHA-256 for the file (the LFS object id): `df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf`. The repository `unsloth/Qwen3.6-35B-A3B-MTP-GGUF`, branch `main`, lists the file size as 18,209,036,576 bytes. The file that the project tests with has the same SHA-256 (computed on 1 December 2026). Compare it with the output of `sha256sum models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`. A different value means a different file. The program can still work, but the numbers in [results](../results.md) do not apply.

## Profile

The file `profiles/qwen35moe.profile` holds the chat template pieces, the stop tokens, the tool-call format, the sampling defaults and three presets (`coder`, `planner`, `chat`). `profiles/qwen35moe.hotlist` is the list of the experts that the preload loads first. See [settings](../runbook/settings.md) for how to change a value.

## Memory

- The expert cache is the part that you can size. Generation speed depends on it: 13 tok/s with 4 GiB, 20 tok/s with 8 GiB, 26 tok/s with 12 GiB. These are the interactive sessions of the memory-mode table in [results](../results.md) (commit 8f48e55 plus uncommitted changes, 1 December 2026, 2 repetitions for each cache size, load below 2 at the start).
- The default one-shot cache is 8192 MiB. The process then holds about 13.6 GiB of locked memory in one-shot runs with `-c 131072` (weights, cache, KV cache and activations). This is the figure of the llama.cpp comparison in [results](../results.md) (commit c7bce3c, 23 November 2026).
- The interactive modes (`--tui`, `-i`) start the cache at 8192 MiB and let the memory governor change it. See [memory](../runbook/memory.md).
- The tests ran on a machine with 32 GiB of RAM. A machine with less RAM needs a smaller cache and is slower. It was not tested.

## Recommended settings

- Interactive use: no flags. The governor, the background growth, the preload and the idle release are on by default.
- Code work: `-P coder` (thinking on, `--draft-max 1`).
- Fast chat: `-P chat` (thinking off).
- Power: set the package power limit to 25 W / 30 W on a computer that you use at the same time. See [memory](../runbook/memory.md#recommended-settings-power-cap-and-cache-and-the-power-sweep).

## Thinking and sampling

- The model can think before it answers. `--think on` or `--think off` switches this. The presets set it.
- Plain defaults (no preset): temperature 1.0, top-k 20, top-p 0.95, min-p 0, presence penalty 0, thinking on. The GGUF file can override the sampling values.
- `coder`: temperature 0.6, `--draft-max 1`. `planner`: temperature 1.0. `chat`: thinking off, temperature 0.7, top-p 0.8, presence penalty 1.5.

## Drafting (MTP)

The file has one MTP block (a small extra head that guesses the next tokens). `--draft-max N` uses it. At an 8 GiB cache, `--draft-max 1` makes code generation 13 to 15% faster (22.7 to 23.6 tok/s against 19.8 to 20.8) and prose 1 to 3% slower. These are cells of 3 runs on the SYCL path ([history](../history/2026-11-sycl/results.md), the section on MTP verify and rollback on the GPU). The `coder` preset turns it on.

## Numbers

All measured numbers are in [results](../results.md): speed, memory modes, first prompt, and the comparison with llama.cpp.

## Known limits

- sluice supports this architecture and `qwen4exp` ([models](README.md)). It refuses a file of any other architecture with an error that names the architecture.
- The GPU path needs an Intel GPU with Level Zero (tested on Lunar Lake). Without it the program runs on the CPU, about 15 times slower in prefill: 48 tok/s in the `--cpu` row of the memory-mode table against 748 tok/s on the GPU in the speed table of [results](../results.md) (different sessions and prompts, so read it as an order of magnitude).
- The default build uses `-march=native` (CMake setting `SLUICE_MARCH`) and needs AVX2, FMA, F16C and AVX-VNNI-INT8. On a CPU that has AVX but lacks one of them, a program prints one line and exits with status 7; without AVX, `sluice` and `sluice-server` end with an illegal instruction ([build](../dev/build.md#the-cpu-check-at-the-start)).
- The numbers are from one laptop. Other machines will differ.
