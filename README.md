# sluice.cpp

> **A personal experiment.** I started sluice to learn C and how large language models work. The ideas come from my own study and from reading other projects. AI coding agents wrote the code under my direction, with an independent review pass, logit tests against llama.cpp, and hardware benchmarks on my laptop. It has been tested on the GPU on one laptop only. Use it at your own risk.

sluice runs two 35B Mixture-of-Experts models, Qwen3.6-35B-A3B (`qwen35moe`) and Qwen4-35B-A3B (`qwen4exp`), on a 32 GiB Intel Lunar Lake Linux laptop using its integrated Arc 140V GPU.

Both models split most of their weights into 256 small "experts" per layer and activate only 8 per token. Because the full model does not fit in GPU memory alongside a desktop, general-purpose runners typically fall back to running the experts on the CPU. sluice keeps dense weights, the KV cache, and recurrent state in RAM, and streams routed experts from the NVMe SSD via `O_DIRECT` into a locked RAM cache imported directly into Level Zero so the integrated GPU runs the experts too. A memory governor, hot-expert preload, background cache growth, and idle release (after 300 s) keep the laptop usable as a desktop.

It is not meant to be a general-purpose inference engine: it targets two model families and builds ahead of time for Lunar Lake. The repository also includes `sluice-server` (an OpenAI- and Anthropic-compatible single-conversation HTTP server) and `sluice-agent` (a terminal coding agent that talks to it), both newer than the core runner.

Tested on the GPU on one machine only: Intel Core Ultra 7 258V (Arc 140V iGPU, 4P+4E), 32 GiB LPDDR5X, PCIe 4 NVMe SSD, Linux (Ubuntu 26.04).

## Performance

Speeds are in tokens per second (tok/s). The prompt is 1,314 tokens; generation is the answer after it.

| Model file | Reading the prompt | Generation |
|---|---|---|
| Qwen4, antirez Q4_K | about 550 to 600 | about 15 to 17 |
| Qwen4, Unsloth UD-IQ4_XS | about 550 to 580 | about 22 to 23 |
| Qwen4, DASLab IQ3_S | about 580 to 610 | about 21 to 22 |
| Qwen3.6, UD-IQ4_XS | about 750 | about 24 |

Conditions: laptop GPU on AC power, warm cache; Qwen4 with a 12,288 MiB expert cache, depth-1 drafting on, and the n-gram table of [the test runbook](docs/runbook/test.md) (measured on 23 December 2026 across two sessions, ten runs and three runs per file, warm; each range covers the fast runs of both sessions); Qwen3.6 with an 8,192 MiB cache and drafting off. At longer context on Qwen3.6, warm generation is about 18 tok/s at 32K tokens and 13 tok/s at 131K tokens. Speeds vary between sessions by a few percent and in generation between days by roughly 10%, so individual runs can fall outside these ranges. Occasional prompts run much slower; see [The program is slow](docs/runbook/troubleshooting.md#the-program-is-slow). Full tables and conditions are in [Results](docs/results.md#qwen4-speeds-with-the-own-bf16-kernels-as-the-default-23-december-2026-measured).

### Comparison with llama.cpp on the same laptop

Measured on the same 32 GiB Lunar Lake laptop with the same `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` file and inputs (median of 3 repetitions, 23–24 November 2026, llama.cpp pinned commit `669204e`; details in [Results](docs/results.md#qwen36-35b-a3b-comparison-with-llamacpp)). llama.cpp runs the routed experts on the CPU (`-ngl 99 --n-cpu-moe 99`) because the full model does not fit in GPU memory; sluice streams them onto the GPU through an 8,192 MiB expert cache.

| Case | sluice | llama.cpp (best backend) |
|---|---|---|
| Prefill, 1,314-token prompt, warm | 718 tok/s | 189 tok/s (its graphics-API backend) |
| Generation after the 1,314-token prompt, warm | 21.5 tok/s | 7.0 tok/s (its graphics-API backend) |
| Prefill, real 8K prompt, warm | 688 tok/s | 177 tok/s (SYCL with F16) |
| Prefill, 1,314-token prompt, cold file | 288 tok/s | 141 tok/s (its graphics-API backend) |
| Memory held in RAM (`MemAvailable` drop) | 12.8 GiB | 3.1 to 16.9 GiB, depends on backend |

The memory row is not an apples-to-apples comparison: sluice holds locked (`mlock`) memory that other processes cannot reclaim until the governor shrinks it or idle release triggers, whereas llama.cpp maps the model file so the OS can evict pages under pressure.

## Requirements

- Linux. On Ubuntu 26.04, the [setup script](#build) installs every package listed here.
- An x86-64 CPU with AVX2, FMA, F16C, and AVX-VNNI-INT8. Programs compile for the build host (`-march=native`) by default, or for Lunar Lake in a [precompiled package](#precompiled-package). On a CPU that has AVX but lacks one of these extensions, the programs print what is missing and exit with status 7; without AVX, `sluice` and `sluice-server` in a default build stop with an illegal instruction.
- An Intel Lunar Lake GPU with Level Zero. Without it, pass `--cpu` (much slower).
- CMake 3.20 or newer, `make`, and `gcc`.
- For the GPU build: the Intel oneAPI DPC++ compiler (`icpx`) and the Level Zero loader and headers. Without oneAPI, pass `-DSLUICE_SYCL=OFF` to build CPU-only.
- Disk space for a model file (18.2 GB for Qwen3.6; 32 to 65 GB for Qwen4 files and n-gram tables).
- For `sluice-agent`: `bwrap` (bubblewrap).

## Build

On Ubuntu 26.04, run the setup script from the repository root:

```sh
tools/setup.sh
```

It checks what is installed, asks whether you want a full build or runtime-only packages (for a [tarball](#precompiled-package) built elsewhere), and prints every root command for confirmation before running it. On a fresh system it downloads about 1 GB (mostly Intel's compiler) pinned to the tested versions. Run `tools/setup.sh --help` for options, or follow the manual commands in [the setup runbook](docs/runbook/setup.md#check-the-prerequisites). Note: the setup script and `Containerfile` have not been tested on a fresh system yet.

On another Linux system, install the prerequisites yourself and build:

```sh
cmake -S . -B build
cmake --build build -j4
```

A clean GPU build with `-j4` takes about 90 s on the laptop (89 s measured on 24 December 2026; [build times](docs/dev/build.md#the-device-compile)).

## Precompiled package

No binary is published. You can package the three programs, data files, and licenses into a tarball yourself with `tools/package.sh` (for instance, to move onto a second Lunar Lake laptop). The target machine then needs no compiler—only the Intel runtime packages and Level Zero loader (`tools/setup.sh --route runtime` on Ubuntu 26.04). See [Install from the tarball](docs/runbook/setup.md#install-from-the-tarball) and [The package](docs/dev/build.md#the-package).

## First run

Download Qwen3.6 (18.2 GB), verify its SHA-256 against the [model page](docs/models/qwen3.6-35b-a3b.md), and start a full-screen chat (`--tui`):

```sh
mkdir -p models && curl -L -o models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/5bc3e238/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tui -P chat
```

## Server and agent (Qwen4)

Download a Qwen4 model file ([instructions](docs/runbook/test.md#the-model-files); the antirez file below is 65 GB). Start the server in one terminal:

```sh
build/sluice-server -m models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --unix "$XDG_RUNTIME_DIR/sluice/server.sock" --cache-mib 12288
```

Start the coding agent in a second terminal, replacing `<folder>` with your project directory:

```sh
build/sluice-agent --project <folder> --settings src/agent/models/qwen4.profile
```

See the [Qwen4 test runbook](docs/runbook/test.md) for verification checks, other model files, and fault recovery. Every supported file and its pinned checksum is listed in [supported files](docs/models/supported-files.md).

## On the roadmap

Work currently in progress or planned next:

- KV cache quantization, to reduce memory bandwidth at long context.
- Faster prefill for Qwen4 sparse attention (QSA).
- Tracking down a rare GPU fault on DASLab's `IQ3_XXS` file.
- Longer real-world sessions on `sluice-server` and `sluice-agent`.

## Documentation

- [Overview](docs/overview.md): how a prompt flows through sluice and where the memory features fit.
- [Runbook](docs/runbook/README.md): setup, running, memory tuning, settings, tests, and troubleshooting.
- [Qwen4 test](docs/runbook/test.md): step-by-step check of `sluice-server` and `sluice-agent`.
- [Models](docs/models/README.md): supported models, checksums, and n-gram tables.
- [Results](docs/results.md): measured speeds, memory use, and profiling breakdowns.
- [Glossary](docs/glossary.md): terms used across the docs.
- [Changelog](CHANGELOG.md): release contents, test results, and known limits (`build/sluice --version`).
- [Developer notes](docs/dev/): internals of the engine, SYCL kernels, server, agent, and tests.
- [AGENTS.md](AGENTS.md): engineering rules and repository layout for contributors and coding agents.

## Acknowledgements

sluice was inspired by [ds4](https://github.com/antirez/ds4) (DwarfStar) by antirez, which streams MoE experts from SSD; its startup loading of frequently used experts directly inspired `--preload-hot`. llama.cpp is the numerical reference that the test suite compares against, and the source of several lookup tables.

## How it was made

AI coding agents wrote the code and tests (primarily Anthropic's Claude models, with other models used for scouting and review). I set the goals, made the design decisions, and approved each plan. Every change went through an independent AI review pass with logit checks against llama.cpp and benchmarks on the real laptop. All numbers in [Results](docs/results.md) come from that machine.

## License

MIT; see [LICENSE](LICENSE). `src/tables.c` contains tables copied from llama.cpp (also MIT, Copyright (c) 2023-2026 The ggml authors); the notice is included in `LICENSE`.
