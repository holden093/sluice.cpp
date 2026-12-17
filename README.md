# sluice.cpp

sluice is a C inference program for two models on one machine, an Intel Core Ultra 7 258V laptop with 32 GiB of RAM and a PCIe 4 NVMe drive: Qwen3.6-35B-A3B (GGUF architecture `qwen35moe`) and Qwen4-35B-A3B (`qwen4exp`). It runs the forward pass on the integrated GPU through SYCL and Level Zero. It streams the routed experts (8 of 256 per layer for each token) from the NVMe drive into a RAM cache of a size that you choose. `--cpu` runs everything on the CPU. This is a first draft of the whole program.

- **Programs.** `sluice` is the command-line program. `sluice-server` keeps a model loaded and serves OpenAI-style and Anthropic-style HTTP APIs. `sluice-agent` (Gideon) is a coding agent that talks to the server.
- **Qwen3.6** runs `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` ([model page](docs/models/qwen3.6-35b-a3b.md)).
- **Qwen4** runs on the GPU with the antirez Q4_K, Unsloth UD-IQ4_XS and DASLab IQ3_S and IQ3_XXS files; the Q8_0 and Q8_K_XL files run on the CPU only ([model page](docs/models/qwen4.md), [supported files](docs/models/supported-files.md), pinned by checksum). DASLab's IQ3_XXS file has a known rare GPU fault (the program ends with a device loss).
- **Drafting** (the model's MTP head) is on by default at depth 1, and **long prompts** (past 2,051 tokens) run on the GPU, for the Qwen4 files that support them.

What it is not:

- It is new: `sluice-server` and `sluice-agent` have been run with the real models on the laptop's GPU in short runs, not yet in long use.
- It refuses models other than the two architectures.
- Nobody has tested it on other hardware than the laptop above (with the Arc 140V GPU). Other hardware can work.
- llama.cpp is the test reference (a pinned checkout under `reference/`) and the source of the tables in `src/tables.c`. sluice never links it.

## Quick start

From the repository root, on a Linux machine that meets the [requirements](#requirements):

```sh
mkdir -p models && curl -L -o models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/5bc3e238/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
sha256sum models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
cmake -S . -B build
cmake --build build -j4
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tui -P chat
```

A full GPU build takes about 20 minutes on the laptop (`-j4` runs four compile jobs at a time). The model file is 18.2 GB. Compare the output of `sha256sum` with the value on the [model page](docs/models/qwen3.6-35b-a3b.md). `--tui` opens the full-screen interface. The expert cache starts small and grows while you type. For a single answer, use `-p TEXT` or `-f FILE` and add `--chat`. Without oneAPI, add `-DSLUICE_SYCL=OFF` to the `cmake` configure command for a CPU-only build. Run `build/sluice` with no arguments for the list of options.

### Server and agent (Qwen4)

The same build makes `build/sluice-server` and `build/sluice-agent`; the agent also needs `bwrap` (bubblewrap). Get a Qwen4 file as in [the Qwen4 test](docs/runbook/test.md#the-model-files) (antirez's is one file of 65 GB), then start the server in one terminal:

```sh
build/sluice-server -m models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --unix "$XDG_RUNTIME_DIR/sluice/server.sock" --cache-mib 12288
```

and the agent in a second one, with a project folder of your own:

```sh
build/sluice-agent --project <folder> --settings src/agent/models/qwen4.profile
```

[The Qwen4 test](docs/runbook/test.md) has the other files, the checks, the expected speeds and what to do when something goes wrong.

## Performance

### Qwen4-35B-A3B

On the laptop above, on the GPU, AC power, `--cache-mib 12288`, drafting at its default (depth 1), warm expert cache, greedy ([results](docs/results.md), "Qwen4 long prompts on the GPU" and "Qwen4 generation speed to expect"). These are the figures of [the Qwen4 test](docs/runbook/test.md#expected-speeds). They come from runs of different days, and days differ by some 10%. A cold first prompt is slower.

| File | Prompt, 1,314 tokens | Prompt, 8,192 / 20,000 tokens | Generation |
|---|---|---|---|
| antirez Q4_K | about 520 to 590 tok/s | about 180 / 150 tok/s | about 14 tok/s |
| Unsloth UD-IQ4_XS | about 540 to 550 tok/s | not measured | about 21 to 22 tok/s |
| DASLab IQ3_S | about 520 to 570 tok/s | about 180 tok/s / not measured | about 20 to 24 tok/s |

### Qwen3.6-35B-A3B

Model `Qwen3.6-35B-A3B-UD-IQ4_XS` on the laptop above, on the GPU, on AC power. Each row has its own conditions, because the numbers come from different runs. The letters refer to the list below the table.

| Measure | sluice | llama.cpp | Conditions |
|---|---|---|---|
| Prefill, 1,314-token prompt, warm | 748 tok/s | 189 tok/s | A (sluice), C (llama.cpp) |
| Prefill, 8,192-token prompt, warm | 789 tok/s | 177 tok/s | A (sluice), C (llama.cpp) |
| Prefill, 1,314-token prompt, new process, expert cache preloaded | 308 tok/s | 141 tok/s (cold file) | E (sluice), C (llama.cpp) |
| Generation after 1,314 tokens | 24.4 tok/s | 7.0 tok/s | A (sluice), C (llama.cpp) |
| Generation at 8K of context | 23.5 tok/s | not measured | A |
| Generation at 32K of context | 17.8 tok/s | 7.4 tok/s | E (sluice), D (llama.cpp) |
| Generation at 131K of context | 12.9 tok/s | not measured | E |
| Time until the interface is ready | 0.6 to 1.3 s on the GPU (1.85 s with `--cpu`) | not measured | B |
| Memory | 7.5 to 16 GiB locked, depends on the cache size | 17 to 20 GiB of process size (CPU and SYCL builds), mostly the mapped file | B (sluice), C (llama.cpp) |

Conditions:

- A: the tree that became commit 5041050 (run on commit 8f48e55 plus uncommitted changes), 1 December 2026, `--cache-mib 8192`, AC power. The package power limit PL1 was 35 W on the MSR zone and 30 W on the MMIO zone (the lower zone applies). Median of 3 repetitions. The load average was 1.7 at the start of the first run and 7.4 to 15.5 at the start of the other runs.
- B: interactive sessions in the memory modes of `docs/results.md`, 1 December 2026. These ran on commit 8f48e55 plus uncommitted changes. Two repetitions for each mode (three for one mode, one for `--cpu`). Load average below 2 at the start of each run.
- C: commit c7bce3c, 23 and 24 November 2026, `--cache-mib 8192`, 3 repetitions, load average 2.2 to 7.7 at the start of the runs (the machine was shared). llama.cpp is commit 669204e, with its experts in host memory and computed on the CPU (`-ngl 99 --n-cpu-moe 99`). The llama.cpp number is the best backend of that row. In the same runs, sluice had 718 tok/s (prefill, 1,314 tokens), 688 tok/s (prefill, 8,192 tokens), 288 tok/s (cold prefill) and 21.5 tok/s (generation after 1,314 tokens). The sluice numbers in the rows with the letter A are newer.
- D: llama.cpp commit 669204e (run with the sluice commit c7bce3c on the same days), 23 November 2026, 3 repetitions. llama.cpp prefilled 32K tokens for real. The load average was 2.7 to 4.1.
- E: the tree on top of commit e198487 (Ubuntu 26.04 container: oneAPI 2026.2, GPU runtime 26.40, Level Zero loader 1.34; the tree also had the uncommitted governor change of the E5.8 step), 2 December 2026, `tools/bench.py`, `--cache-mib 8192`, AC power, PL1 35 W, 3 repetitions, load average 1.9 to 2.0 at the start of the first run of each row (the later repetitions started at 2.6 to 4.4, because the load average still counted the run before). The 32K and 131K contexts were filled with copies (`--bench-fill-context`), which is not the same work as a real prefill, and only 200 tokens were warmed, so the cache hit rate in generation is 96.6% and 97.0%. With a warmed cache (1,442 tokens) the same contexts gave 19.8 tok/s at 32K and 14.1 tok/s at 131K, one run each. The prefill row starts a new process: the expert cache is filled from the hot list before the prompt (hit rate 99.9%), so this is not a cold SSD read. The model file was not dropped from the page cache (that needs root). That is why the number is higher than the old cold row of condition C (288 tok/s, before the preload existed).

[results](docs/results.md) has the sources of every number, the other llama.cpp backends, and what was not measured.

## Requirements

- Linux. The expert cache uses `O_DIRECT` and `mlock2`.
- An x86-64 CPU with AVX-VNNI-INT8, F16C and FMA. The build uses `-march=native` by default (CMake setting `SLUICE_MARCH`), so the binary runs only on CPUs like the one that built it.
- For the default GPU path: a Level Zero GPU. The device code is built ahead of time for Lunar Lake / Xe2 (`SLUICE_SYCL_TARGET`). Without such a GPU, use `--cpu`.
- Optional: Intel oneMKL (a faster BF16 matrix product; it helps prompts on Qwen4 files whose dense matrices are BF16, such as antirez's; used by default when installed; Intel Simplified Software License, not MIT; a build meant to serve third parties uses `-DSLUICE_ONEMKL=OFF`; [build](docs/dev/build.md#onemkl-optional), [licence](docs/dev/build.md#onemkl-licence)).
- Build tools: CMake 3.20 or newer, gcc (C11), the Intel oneAPI DPC++ compiler `icpx` with its runtime and UMF (under `/opt/intel/oneapi`, or `-DSLUICE_ONEAPI_ROOT=<dir>`, or `icpx` on `PATH`), and the Level Zero loader and headers. Without oneAPI, configure with `-DSLUICE_SYCL=OFF` for a CPU-only build.
- A model file and free disk space for it: `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (18.2 GB, [model page](docs/models/qwen3.6-35b-a3b.md)), or a Qwen4 file ([supported files](docs/models/supported-files.md); a Unsloth or DASLab file also takes an n-gram table of 40,960,917,696 bytes for `--ngram-table` in the test setup).
- For `sluice-agent`: `bwrap` (bubblewrap).
- RAM: 32 GiB on the test machine. The process held 13.6 GiB at `--cache-mib 8192` in one-shot runs. `--mem-target-gib` keeps it near a target, and interactive sessions give the expert cache back after 5 minutes without input (`--idle-release`).

## Tests

```sh
ctest --test-dir build                       # unit tests; the model tests need -DSLUICE_TEST_MODEL
tools/build_reference.sh                     # builds the pinned llama.cpp into reference/ and build/ref_dump
tests/verify_reference.sh model.gguf build   # tokenizer, routing, layers and logits against llama.cpp, on the GPU (SYCL)
```

The [runbook](docs/runbook/tests.md) covers how to run them. [docs/dev/testing.md](docs/dev/testing.md) lists every test.

## Documentation

- [Runbook](docs/runbook/README.md): [setup](docs/runbook/setup.md), [running](docs/runbook/running.md), [the server](docs/runbook/server.md), [the agent](docs/runbook/agent.md), [memory and power](docs/runbook/memory.md), [settings](docs/runbook/settings.md), [tests](docs/runbook/tests.md) and [troubleshooting](docs/runbook/troubleshooting.md).
- [The Qwen4 test](docs/runbook/test.md): the three test files, the server and the agent, expected speeds, and what to do when something goes wrong.
- [Overview](docs/overview.md): how a prompt flows through the program.
- [Glossary](docs/glossary.md): the words that the documentation uses.
- [Models](docs/models/README.md): [Qwen3.6](docs/models/qwen3.6-35b-a3b.md), [Qwen4](docs/models/qwen4.md) and the [supported files](docs/models/supported-files.md).
- [Results](docs/results.md): the numbers that hold today, with their conditions.
- [Plan](docs/plan.md): the goal and the decisions in force.
- Developer notes: [build](docs/dev/build.md), [model core](docs/dev/model.md), [profiles](docs/dev/profiles.md), [expert cache](docs/dev/expert-cache.md), [GPU backend](docs/dev/gpu-backend.md), [SYCL kernels](docs/dev/sycl-kernels.md), [SYCL attention](docs/dev/sycl-attention.md), [SYCL misc kernels](docs/dev/sycl-misc.md), [interactive mode](docs/dev/interactive.md), [tool calling](docs/dev/tools-calling.md), [testing](docs/dev/testing.md) and [tools](docs/dev/tools.md).
- [Server API](docs/dev/server-api.md), [server](docs/dev/server.md), [agent](docs/dev/agent.md) and [fuzzing](docs/dev/fuzzing.md): the HTTP interface of `sluice-server` (what exists today and what is still planned), and the notes on `sluice-server`, `sluice-agent` and the fuzz targets and tests.
- [History](docs/history/): the plans and measurements of finished phases.
- [AGENTS.md](AGENTS.md): the router and rules for contributors.

## Acknowledgements

sluice was inspired by [ds4](https://github.com/antirez/ds4) (DwarfStar) by antirez, which streams experts of large MoE models from SSD. Its hot-list preload, loading the most-used experts into the cache at start-up, is the origin of sluice's `--preload-hot`. llama.cpp is the test reference and the source of the quantization tables.

## How it was made

sluice was written with AI coding agents (Anthropic's Claude models, and others for some reviews and scouting) under close direction from its author. The author set the goals, the design decisions and the constraints, chose between options, and approved each plan. Agents wrote the code and the tests; every change was checked by an independent AI reviewer against a written plan, with the reference test against llama.cpp, kernel checks and measurements on real hardware. Results in docs/results.md come from those runs on the author's machine.

## Acknowledgements

sluice was inspired by [ds4](https://github.com/antirez/ds4) (DwarfStar) by antirez, which streams experts of large MoE models from SSD. llama.cpp is the test reference and the source of the quantization tables.

## How it was made

sluice was written with AI coding agents (Anthropic's Claude models, and others for some reviews and scouting) under close direction from its author. The author set the goals, the design decisions and the constraints, chose between options, and approved each plan. Agents wrote the code and the tests; every change was checked by an independent AI reviewer against a written plan, with the reference test against llama.cpp, kernel checks and measurements on real hardware. Results in docs/results.md come from those runs on the author's machine.

## License

MIT; see [LICENSE](LICENSE). `src/tables.c` contains tables copied from llama.cpp (also MIT, Copyright (c) 2023-2026 The ggml authors) by `tools/gen_tables.py`; the notice is in LICENSE. The optional oneMKL libraries are not part of sluice and are not MIT: see the [oneMKL licence](docs/dev/build.md#onemkl-licence).
