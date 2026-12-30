# sluice.cpp

> A personal experiment. I started sluice to learn C and how large language models work. AI coding agents wrote the code under my direction. An independent reviewer checked every change with logit tests against llama.cpp and benchmarks on my laptop. The GPU code has been tested on one laptop only. Use it at your own risk.

sluice runs Qwen4-35B-A3B on a 32 GiB Intel Lunar Lake Linux laptop with its built-in Arc 140V GPU. It also runs Qwen3.6-35B-A3B, which is where the project started.

Both models split most of their weights into 256 small experts per layer and use only 8 experts for each token (word piece). The full model does not fit in GPU memory alongside a desktop. sluice keeps the dense weights, the KV cache (memory of earlier tokens), and the recurrent state in RAM. It reads routed experts from the NVMe SSD into a locked RAM cache that Level Zero (Intel's GPU interface) maps directly to the GPU. A memory governor, a startup preload, background growth, and idle release after 300 s keep the laptop usable as a desktop.

sluice is not a general-purpose inference engine. It supports two production model architectures (`qwen4exp` and `qwen35moe`), plus experimental text-only support for `nemochonk` (NemoChonk Nano 95B-A7B Preview; [model notes](docs/models/nemochonk.md)), and compiles GPU code ahead of time for Lunar Lake. The repository also contains `sluice-server` (an HTTP server for OpenAI and Anthropic APIs) and `sluice-agent` (a terminal coding agent). Both are newer than the core runner.

Tested on the GPU on one machine: Intel Core Ultra 7 258V (Arc 140V GPU, 4P+4E), 32 GiB LPDDR5X, PCIe 4 NVMe SSD, Linux (Ubuntu 26.04).

## Quick start with Qwen4-35B-A3B

Follow these three steps from the repository root folder to build sluice, download a Qwen4 model, and start using it.

### Step 1: Install packages and build

On Ubuntu 26.04, run the setup script:

```sh
tools/setup.sh
```

The script checks your system, asks which packages to install, shows every `sudo` command for confirmation, and builds `build/sluice`, `build/sluice-server`, `build/sluice-agent`, and `build/sluice-download`. On a fresh system, it downloads about 1 GB, mostly Intel's compiler. Note that the setup script and `Containerfile` have not run on a fresh system yet.

On another Linux system, install the tools in [Requirements](#requirements) and run:

```sh
cmake -S . -B build
cmake --build build -j4
```

A clean GPU build takes about 90 s with `-j4` on the laptop.

### Step 2: Pick and download a Qwen4 model

Qwen4-35B-A3B uses an n-gram table (a large lookup table that sluice reads row by row from your SSD). Pick one of the three GPU options below based on your disk space and speed goal.

| Option | Total download | Generation speed | Why pick it |
|---|---|---|---|
| Unsloth UD-IQ4_XS | 32.0 GB (or 61.5 GB with BF16 table) | 22 to 23 tok/s | Fastest on the GPU and tested against llama.cpp |
| antirez Q4_K-Routed-BF16 | 65.4 GB | 15 to 17 tok/s | Simplest setup because it is one file with the table inside |
| DASLab GSQ-RCO IQ3_S | 57.6 GB (or 38.4 GB with Q8_0 table) | 21 to 22 tok/s | Smallest expert weights, paired with a separate table |

Download from the pinned Hugging Face links below, not from the `main` branch of those repositories. The `main` branch changed for antirez and Unsloth, so its bytes do not match the tested checksums.

#### Recommended: `build/sluice-download`

`build/sluice-download` downloads pinned files into `models/<model>/<filename>` (for example `models/qwen4-35b-a3b/...`), resumes `.part` files, and checks byte size and SHA-256 automatically ([download runbook](docs/runbook/download.md)). Direct HTTPS downloads require `libcurl` development files at build time (`libcurl4-openssl-dev` on Ubuntu/Debian). If `sluice-download` was built without `libcurl`, it supports `file:///` mirrors only—use the manual `curl` commands below instead (which put files directly in `models/`).

```sh
build/sluice-download qwen4-ud-iq4xs          # Option A: Unsloth UD-IQ4_XS + part 2 table
build/sluice-download qwen4-antirez-q4k-bf16  # Option B: antirez Q4_K-Routed-BF16
build/sluice-download qwen4-daslab-iq3s       # Option C: DASLab IQ3_S + BF16 table
```

Add `build/sluice-download qwen4-engram-bf16-unsloth` if you want Unsloth's separate BF16 table. Pass the matching `models/qwen4-35b-a3b/...` path to `-m` (and `--ngram-table` when using a separate table) in Step 3.

#### Manual download with `curl` (places files directly in `models/`)

##### Option A: Unsloth UD-IQ4_XS (recommended)

Create the `models/` folder and download both model parts (32.0 GB total). Part 2 holds the IQ4_NL n-gram table, so these two files run on their own:

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/d49b0dd6/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
curl -L -o models/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
```

If you want the higher-precision BF16 n-gram table (41.0 GB, optional, used in the benchmarks), download it too:

```sh
curl -L -o models/Qwen4-35B-A3B-engram-BF16-unsloth.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/engram/Qwen4-35B-A3B-engram-BF16.gguf_file
```

Make sure that the SHA-256 checksums match:

```sh
sha256sum models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf models/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
```

Expected values:
- `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`: `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c`
- `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`: `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`
- `Qwen4-35B-A3B-engram-BF16-unsloth.gguf` (if downloaded): `a58ad32bc6398722fb79ea3a67f3cce6ac43888cec3842aefd0e10d52016a68f`

##### Option B: antirez Q4_K-Routed-BF16 (single file)

This 65.4 GB file contains the model and its BF16 n-gram table in one file:

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf https://huggingface.co/antirez/qwen4-35b-a3b-gguf/resolve/8afcea34/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
sha256sum models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
```

Expected SHA-256: `53075caab1fd45822600dddcfe3ffcf9ba4de7b10ebcafacf9b69a1e47bb64b3`.

##### Option C: DASLab GSQ-RCO IQ3_S

This file has no built-in n-gram table, so download both the model (16.6 GB) and the BF16 table (41.0 GB):

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
curl -L -o models/Qwen4-35B-A3B-ngram-BF16.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/ngram/Qwen4-35B-A3B-ngram-BF16.gguf
sha256sum models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf models/Qwen4-35B-A3B-ngram-BF16.gguf
```

Expected values:
- `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`: `4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6`
- `Qwen4-35B-A3B-ngram-BF16.gguf`: `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`

All other supported files, including the CPU-only Q8_0 files and the smaller DASLab Q8_0 table, are in [supported files](docs/models/supported-files.md).

### Step 3: Run Qwen4

Before starting, run `free -h`. If you have at least 22 GiB available, keep `--cache-mib 12288`. If you have less RAM free, use `--cache-mib 8192`.

#### Terminal chat (`sluice`)

With Unsloth UD-IQ4_XS (uses part 2 automatically):

```sh
build/sluice -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tui -P chat --cache-mib 12288
```

If you downloaded Unsloth's separate BF16 table, add `--ngram-table`:

```sh
build/sluice -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ngram-table models/Qwen4-35B-A3B-engram-BF16-unsloth.gguf --tui -P chat --cache-mib 12288
```

With antirez Q4_K-Routed-BF16:

```sh
build/sluice -m models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --tui -P chat --cache-mib 12288
```

With DASLab IQ3_S:

```sh
build/sluice -m models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf --ngram-table models/Qwen4-35B-A3B-ngram-BF16.gguf --tui -P chat --cache-mib 12288
```

#### Server and coding agent (`sluice-server` and `sluice-agent`)

To use any OpenAI- or Anthropic-compatible coding agent or client on `http://127.0.0.1:8080` (the default TCP address; replace `-m` and optional `--ngram-table` for your model):

```sh
build/sluice-server -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --cache-mib 12288
```

Point OpenAI clients at `http://127.0.0.1:8080/v1` and Anthropic clients at `http://127.0.0.1:8080`, using model name `sluice`.

To use `sluice-agent` over a private Unix socket (preferred with `sluice-agent`), start the server in terminal 1:

```sh
mkdir -p -m 700 "$XDG_RUNTIME_DIR/sluice"
build/sluice-server -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --unix "$XDG_RUNTIME_DIR/sluice/server.sock" --cache-mib 12288
```

Start `sluice-agent` in terminal 2, replacing `<folder>` with your project folder:

```sh
build/sluice-agent --project <folder> --settings src/agent/models/qwen4.profile
```

Add `--port 8080` alongside `--unix` to listen on both at once, or pass `--url http://127.0.0.1:8080` to `sluice-agent` to connect over TCP. See the [Qwen4 server and agent guide](docs/runbook/test.md) and [All command-line options](docs/runbook/options.md) for details.

## Also supported: Qwen3.6-35B-A3B

If you want a smaller download (18.2 GB, one file, no n-gram table), sluice also runs Qwen3.6-35B-A3B. With `libcurl` enabled, `build/sluice-download qwen3.6-ud-iq4xs` downloads and verifies it into `models/qwen3.6-35b-a3b/` ([download runbook](docs/runbook/download.md)). Or download it manually into `models/`:

```sh
mkdir -p models
curl -L -o models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/5bc3e238/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
sha256sum models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tui -P chat
```

Expected SHA-256: `df27a780435b7b45c2597536112ea3cb091f8544c3d0c3318d9f4258b31f7adf`.

## Performance

Speeds are in tokens per second (tok/s). The prompt has 1,314 tokens. Generation is the answer after the prompt.

| Model file | Reading the prompt | Generation |
|---|---|---|
| Qwen4, Unsloth UD-IQ4_XS | about 550 to 580 | about 22 to 23 |
| Qwen4, DASLab IQ3_S | about 580 to 610 | about 21 to 22 |
| Qwen4, antirez Q4_K | about 550 to 600 | about 15 to 17 |
| Qwen3.6, UD-IQ4_XS | about 750 | about 24 |

Very long prompts take minutes. A Qwen4 prompt of 128,559 tokens, close to a full 131,072-token context (29 December 2026, medians of 3 runs, with a desktop app drawing on the screen, as in daily use):

| Model file | Reading the prompt | Time for the prompt | Generation |
|---|---|---|---|
| Qwen4, DASLab IQ3_S | about 425 | about 5 minutes | about 23 |
| Qwen4, antirez Q4_K | about 435 | about 5 minutes | about 15 |

Conditions of this second table: the default GPU build, AC power, warm expert cache of 10,240 MiB (IQ3_S) and 8,192 MiB (antirez), depth-1 drafting on, the BF16 n-gram table, `-c 131072`, and a memory cap of 20 GiB. Before three changes of 28 and 29 December 2026, IQ3_S read the prompt at about 275 tok/s, in about 7.8 minutes (3 runs in an earlier session, desktop app drawing). The text is easy to draft; other text generates more slowly. [More on long prompts](docs/results.md#qwen4-35b-a3b-long-prompts-on-the-gpu).

Conditions of the first table: laptop GPU on AC power, warm expert cache. Qwen4 ran with a 12,288 MiB expert cache, depth-1 drafting (guessing one token ahead) on, and the BF16 n-gram table (measured on 23 December 2026 across two sessions of ten runs and three runs per file; each range covers the fast runs of both sessions). Qwen3.6 ran with an 8,192 MiB cache and drafting off. On Qwen3.6 at longer context, warm generation is about 18 tok/s at 32K tokens and 13 tok/s at 131K tokens. Speeds vary by a few percent between sessions and about 10% in generation between days. Occasional prompts run slower. See [The program is slow](docs/runbook/troubleshooting.md#the-program-is-slow) and [Results](docs/results.md#qwen4-35b-a3b-gpu-speeds).

### Comparison with llama.cpp on the same laptop

Measured on the same 32 GiB Lunar Lake laptop with `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (median of 3 runs, 23 to 24 November 2026, llama.cpp commit `669204e`; details in [Results](docs/results.md#qwen36-35b-a3b-comparison-with-llamacpp)). llama.cpp runs routed experts on the CPU (`-ngl 99 --n-cpu-moe 99`) because the full model does not fit in GPU memory. sluice streams them onto the GPU through an 8,192 MiB expert cache.

| Case | sluice | llama.cpp (best backend) |
|---|---|---|
| Prefill, 1,314-token prompt, warm | 718 tok/s | 189 tok/s (its graphics-API backend) |
| Generation after the 1,314-token prompt, warm | 21.5 tok/s | 7.0 tok/s (its graphics-API backend) |
| Prefill, real 8K prompt, warm | 688 tok/s | 177 tok/s (SYCL with F16) |
| Prefill, 1,314-token prompt, cold file | 288 tok/s | 141 tok/s (its graphics-API backend) |
| Memory held in RAM (`MemAvailable` drop) | 12.8 GiB | 3.1 to 16.9 GiB, depends on backend |

The memory row compares two different mechanisms. sluice locks its cache in RAM (`mlock2`) so the system cannot swap it out until the governor shrinks it or idle release triggers. llama.cpp maps the model file so the system can reclaim pages under pressure.

## Requirements

- Linux. On Ubuntu 26.04, `tools/setup.sh` installs every required package.
- An x86-64 CPU with AVX2, FMA, F16C, and either AVX-VNNI-INT8 or AVX-VNNI. The build targets the build machine (`-march=native`) by default, or Lunar Lake in a [precompiled package](#precompiled-package). If a CPU has AVX but lacks another required feature, the programs print what is missing and exit with status 7. Without AVX, `sluice` and `sluice-server` in a GPU build stop with an illegal instruction.
- An Intel Lunar Lake GPU with Level Zero. Without it, add `--cpu` to run on the CPU (much slower).
- CMake 3.20 or newer, `make`, and `gcc`.
- For the GPU build: Intel oneAPI DPC++ compiler (`icpx`) and the Level Zero loader and headers. Without oneAPI, pass `-DSLUICE_SYCL=OFF` to build CPU-only.
- Optional, for HTTPS downloads with `sluice-download`: `libcurl` development files (`libcurl4-openssl-dev` on Ubuntu/Debian). Without `libcurl`, `sluice-download` supports `file:///` mirrors only.
- Disk space for a model file (32 to 65 GB for Qwen4 files and tables, or 18.2 GB for Qwen3.6).
- For `sluice-agent`: `bwrap` (bubblewrap, a Linux sandbox tool).

## Build

On Ubuntu 26.04, run `tools/setup.sh` from the repository root, or follow the manual commands in [Set up sluice](docs/runbook/setup.md#check-the-prerequisites).

On another Linux distribution, install the prerequisites in [Requirements](#requirements) and run:

```sh
cmake -S . -B build
cmake --build build -j4
```

For a CPU-only build without Intel oneAPI:

```sh
cmake -S . -B build -DSLUICE_SYCL=OFF
cmake --build build -j4
```

## Precompiled package

The project publishes no binary. You can build a tarball with the four programs, their profiles, the model catalog, and the licenses using `tools/package.sh` (for example, to copy to a second Lunar Lake laptop). The second laptop needs no compiler, only the Intel runtime packages and Level Zero loader (`tools/setup.sh --route runtime` on Ubuntu 26.04). See [Install from the tarball](docs/runbook/setup.md#install-from-the-tarball) and [The package](docs/dev/build.md#the-package).

## On the roadmap

Work in progress or planned next:

- KV cache quantization, to save memory at very long context and, on Qwen3.6, to cut memory traffic during generation.
- Still faster reading of long Qwen4 prompts (sparse attention): about 425 to 435 tok/s at 128,559 tokens today with a desktop app drawing on the screen, and about 480 on a quiet desktop (one run); the goal of 700 to 1,000 tok/s is not reached.
- Fixing a rare GPU fault on DASLab's `IQ3_XXS` file.
- Longer real-world runs on `sluice-server` and `sluice-agent`.

## Documentation

- [Set up sluice](docs/runbook/setup.md): prerequisites, manual Ubuntu 26.04 install, building, and first run.
- [Download models](docs/runbook/download.md): using `sluice-download` to fetch, resume, and verify pinned model files.
- [Supported model files](docs/models/supported-files.md): every model file, catalog name, pinned download URL, and SHA-256 checksum.
- [Qwen4 server and agent guide](docs/runbook/test.md): running `sluice-server` and `sluice-agent` with Qwen4, health checks, and fault recovery.
- [All command-line options](docs/runbook/options.md): every flag for `sluice`, `sluice-server`, and `sluice-agent`.
- [Runbook index](docs/runbook/README.md): memory settings, presets, server, agent, tests, and troubleshooting.
- [Overview](docs/overview.md): diagram of how a prompt flows through sluice.
- [Results](docs/results.md): full speed, memory, and profiling tables.
- [Glossary](docs/glossary.md): plain definitions of terms used in the docs.
- [Changelog](CHANGELOG.md): release contents, test results, and known limits (`build/sluice --version`).
- [Developer notes](docs/dev/): engine internals, SYCL kernels, server, agent, and tests.
- [AGENTS.md](AGENTS.md): engineering rules and repository map for contributors and coding agents.

## Acknowledgements

sluice was inspired by [ds4](https://github.com/antirez/ds4) (DwarfStar) by antirez, which also streams MoE experts from SSD. Its habit of loading the hottest experts at startup led to sluice's `--preload-hot` option.

[colibri](https://github.com/JustVugg/colibri) by JustVugg inspired the tiny-model oracle testing workflow (`q4_tiny`, verifying forward passes against a reference model without loading full-size weights) and the dynamic drafting cost gate (`--draft-cost`, `src/draft_ctl.c`, following colibri's `spec_draft.h`).

llama.cpp is the numerical reference that the test suite compares against and the source of several lookup tables.

## How it was made

AI coding agents wrote the code and tests, mostly Anthropic's Claude models, with other models used for review and scouting. I set the goals, made the design decisions, and approved each plan. An independent AI reviewer checked every change with logit tests against llama.cpp and benchmarks on the real laptop.

## License

MIT. See [LICENSE](LICENSE). `src/tables.c` contains tables copied from llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors). The notice is in `LICENSE`.
