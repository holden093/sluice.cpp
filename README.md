# sluice.cpp

> **A personal experiment.** I started sluice to learn C and how large language models work. The ideas come from my own study and from reading other projects. I did not write a single line of the code: AI coding agents wrote it under my direction ("vibe coded"). It has tests, and I reviewed the work myself. It is tested on one laptop. Use it at your own risk.

sluice runs two large language models, Qwen3.6-35B-A3B and Qwen4-35B-A3B, on one laptop. It uses the laptop's built-in GPU. These models split part of their weights into many small "experts" and use only a few for each token (word piece). sluice reads the experts it needs from the SSD and keeps a cache of them in RAM. It comes with `sluice-server`, which keeps a model loaded and answers requests from other programs, and `sluice-agent`, a coding agent that uses that server.

It is new, and I have tested it on the GPU only on my laptop: an Intel Core Ultra 7 258V (Arc 140V GPU), 32 GiB of RAM and a fast (PCIe 4) NVMe SSD.

## Requirements

- Linux. On Ubuntu 26.04, the [setup script](#build) installs every package of this list.
- An x86-64 CPU with the AVX2, FMA, F16C and AVX-VNNI-INT8 instructions. The programs are built for the CPU of the machine that builds them; those of the [precompiled package](#precompiled-package) are built for Lunar Lake. On a CPU that has AVX but lacks one of these, they say so and stop. Without AVX, `sluice` and `sluice-server` of the default build end with an illegal instruction.
- An Intel Lunar Lake GPU with Level Zero (Intel's low-level GPU interface). Without it, run on the CPU with `--cpu`, which is much slower.
- CMake 3.20 or newer, make and gcc.
- For the GPU: the Intel oneAPI compiler `icpx` and the Level Zero loader and headers. Without oneAPI, add `-DSLUICE_SYCL=OFF` to the first `cmake` command to build for the CPU only.
- Disk space for a model file (18.2 GB for Qwen3.6, more for Qwen4).
- For the agent: `bwrap` (bubblewrap, a sandbox tool).

## Build

On Ubuntu 26.04, run the setup script in the repository folder:

```sh
tools/setup.sh
```

It shows what it found and asks which route you want: install the packages and build sluice (the usual way), or install only the runtime packages for a [tarball](#precompiled-package) that you built yourself. It shows every command that needs root and asks before it runs them. On a fresh system it downloads about 1 GB, most of it Intel's compiler. It installs the versions that sluice was tested with. `tools/setup.sh --help` lists its options; [the runbook](docs/runbook/setup.md#check-the-prerequisites) has the same commands to run by hand. The installation itself has not been tried on a fresh system yet.

On another system, install the packages of the list above yourself. Then run these commands in the repository folder:

```sh
cmake -S . -B build
cmake --build build -j4
```

A first GPU build, from nothing, takes about a minute and a half with `-j4` on the laptop (89 s, measured on 24 December 2026; [build times](docs/dev/build.md#the-device-compile)). `-j4` compiles four files at a time.

## Precompiled package

The project publishes no binary. You can build a tarball of the three programs with their data files yourself, with `tools/package.sh`, for example for a second laptop with a Lunar Lake CPU and GPU. That laptop then needs no compiler: only the runtime packages of Intel and the Level Zero loader, which are not in the tarball. On Ubuntu 26.04, `tools/setup.sh --route runtime` installs them; the script also works when you copy it there alone. [Install from the tarball](docs/runbook/setup.md#install-from-the-tarball) says how to use it, and [The package](docs/dev/build.md#the-package) says how it is made and why none is published.

## First run

Download the Qwen3.6 model (18.2 GB), then start a chat:

```sh
mkdir -p models && curl -L -o models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/5bc3e238/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tui -P chat
```

Check the download with `sha256sum` against the value on the [model page](docs/models/qwen3.6-35b-a3b.md). `--tui` opens a full-screen chat.

## Server and agent (Qwen4)

Get a Qwen4 model file ([how](docs/runbook/test.md#the-model-files); this one is 65 GB). Start the server in one terminal:

```sh
build/sluice-server -m models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf --unix "$XDG_RUNTIME_DIR/sluice/server.sock" --cache-mib 12288
```

Start the agent in a second terminal. Replace `<folder>` with your project folder:

```sh
build/sluice-agent --project <folder> --settings src/agent/models/qwen4.profile
```

The [Qwen4 test](docs/runbook/test.md) explains the checks, the other model files and what to do when something goes wrong.

The model files that work are listed in [supported files](docs/models/supported-files.md).

## Performance

Speeds are in tokens per second (tok/s). The prompt is the text you send (1,314 tokens here). Generation is the answer.

| Model file | Reading the prompt | Generation |
|---|---|---|
| Qwen4, antirez Q4_K | about 550 to 600 | about 15 to 17 |
| Qwen4, Unsloth UD-IQ4_XS | about 550 to 580 | about 22 to 23 |
| Qwen4, DASLab IQ3_S | about 580 to 610 | about 21 to 22 |
| Qwen3.6, UD-IQ4_XS | about 750 | about 24 |

Conditions: the laptop's GPU on mains power, model already warmed up; Qwen4 with a 12,288 MiB expert cache, drafting (guessing the next token ahead) on and the n-gram table of [the test runbook](docs/runbook/test.md) (the Qwen4 rows: measured on 23 December 2026 in two sessions of the same day, ten runs a file and three runs a file, warm, on AC power; each range covers the fast runs of both sessions); Qwen3.6 with 8,192 MiB and drafting off. Speeds differ between sessions by a few percent and, in generation, between days by some 10%, so a run can fall outside these ranges. Now and then a prompt takes much longer: see [The program is slow](docs/runbook/troubleshooting.md#the-program-is-slow). [Results](docs/results.md#qwen4-speeds-with-the-own-bf16-kernels-as-the-default-23-december-2026-measured) has the details and more measurements.

## Documentation

- [Runbook](docs/runbook/README.md): how to set up, run and fix it.
- [Qwen4 test](docs/runbook/test.md): the server and the agent, step by step.
- [Models](docs/models/README.md): the supported models and files.
- [Results](docs/results.md): measured speeds and memory use.
- [Overview](docs/overview.md): how the program works.
- [Glossary](docs/glossary.md): the technical words.
- [Changelog](CHANGELOG.md): what each version contains, what was tested and the known limits. `build/sluice --version` prints the version that you have.
- [Developer notes](docs/dev/): for people who change the code.
- [AGENTS.md](AGENTS.md): the rules for contributors.

## Acknowledgements

sluice was inspired by [ds4](https://github.com/antirez/ds4) (DwarfStar) by antirez, which also streams experts from the SSD. Its habit of loading the most-used experts at start-up led to sluice's `--preload-hot` option. llama.cpp is the reference that the tests compare against, and the source of some of the program's number tables.

## How it was made

AI coding agents wrote the code and the tests: Anthropic's Claude models, and others for some reviews and scouting. I directed them closely: I set the goals and design decisions and approved each plan. An independent AI reviewer checked every change, with tests against llama.cpp and measurements on real hardware. The numbers in [results](docs/results.md) come from my machine.

## License

MIT; see [LICENSE](LICENSE). `src/tables.c` contains tables copied from llama.cpp (also MIT, Copyright (c) 2023-2026 The ggml authors); the notice is in LICENSE.
