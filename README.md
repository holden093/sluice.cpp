# sluice.cpp

> A personal experiment. I started sluice to learn C and how large language models work. AI coding agents wrote the code under my direction. An independent reviewer checked every change with logit tests against llama.cpp and benchmarks on my laptop. The GPU code has been tested on one laptop only. Use it at your own risk.

sluice runs Qwen4-35B-A3B on a 32 GiB Intel Lunar Lake Linux laptop with its built-in Arc 140V GPU. It also runs Qwen3.6-35B-A3B and has experimental text-only support for NemoChonk Nano 95B-A7B Preview ([model notes](docs/models/nemochonk.md)).

These models split most weights into 256 small experts per layer and activate 8 experts per token (word piece). sluice keeps dense weights, the KV cache (memory of earlier tokens), and recurrent state in RAM. It streams routed experts from the NVMe SSD into a locked RAM cache mapped directly to the GPU through Level Zero (Intel's GPU interface). A memory governor, hot-list preload, background growth, and idle release after 300 s keep the laptop usable as a desktop.

The repository includes four programs: `sluice` (terminal chat and CLI), `sluice-server` (HTTP server for OpenAI and Anthropic APIs), `sluice-agent` (terminal coding agent), and `sluice-download` (pinned model downloader).

Tested on the GPU on one machine: Intel Core Ultra 7 258V (Arc 140V GPU, 4P+4E), 32 GiB LPDDR5X, PCIe 4 NVMe SSD, Ubuntu 26.04.

## Quick start

Build sluice (about 90 s on Lunar Lake; on Ubuntu 26.04 you can run `tools/setup.sh` first to install packages):

```sh
cmake -S . -B build && cmake --build build -j4
```

Then download Qwen4, start the server on a local Unix socket, and open the coding agent:

```sh
build/sluice-download qwen4-ud-iq4xs
build/sluice-server qwen4-ud-iq4xs --unix
build/sluice-agent
```

If you prefer manual `curl` downloads (or built `sluice-download` without `libcurl`), use the pinned URLs and SHA-256 checksums in [Supported model files](docs/models/supported-files.md). Do not download from the `main` branch of those repositories because the bytes changed after testing.

### Pick a model

| Catalog name | Total download | Generation speed | Why pick it |
|---|---|---|---|
| `qwen4-ud-iq4xs` | 32.0 GB (61.5 GB with BF16 table) | 22 to 23 tok/s | Fastest on the GPU. Default choice. |
| `qwen4-antirez-q4k-bf16` | 65.4 GB | 15 to 17 tok/s | One file with the BF16 n-gram table inside. |
| `qwen4-daslab-iq3s` | 57.6 GB (38.4 GB with Q8_0 table) | 21 to 22 tok/s | Smallest expert weights, paired with a separate table. |
| `qwen3.6-ud-iq4xs` | 18.2 GB | about 24 tok/s | Smallest download. No n-gram table. |

### Other ways to run

- Terminal chat with `sluice`:

  ```sh
  build/sluice -m models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tui -P chat --cache-mib 12288
  ```

- HTTP server on TCP `http://127.0.0.1:8080` (for any OpenAI or Anthropic client, model name `sluice`):

  ```sh
  build/sluice-server qwen4-ud-iq4xs --cache-mib 12288
  ```

- Connect `sluice-agent` to a TCP server:

  ```sh
  build/sluice-agent -u :8080 -C /path/to/project
  ```

`sluice-server` resolves catalog names from `models/<model>/<filename>`, auto-selects a missing sibling n-gram table for Qwen4 split files, and accepts llama.cpp-style flags such as `--ctx-size`, `--batch-size`, `--threads`, `-a`, `-p`, and `-u`. See [All command-line options](docs/runbook/options.md) and [Qwen4 server and agent guide](docs/runbook/test.md).

## Performance

Speeds are in tokens per second (tok/s) after a 1,314-token prompt on the laptop GPU (AC power, warm cache). Qwen4 used a 12,288 MiB cache, depth-1 drafting, and the BF16 n-gram table (23 December 2026). Qwen3.6 used an 8,192 MiB cache without drafting.

| Model file | Reading the prompt | Generation |
|---|---|---|
| Qwen4, Unsloth UD-IQ4_XS | about 550 to 580 | about 22 to 23 |
| Qwen4, DASLab IQ3_S | about 580 to 610 | about 21 to 22 |
| Qwen4, antirez Q4_K | about 550 to 600 | about 15 to 17 |
| Qwen3.6, UD-IQ4_XS | about 750 | about 24 |

For a 128,559-token Qwen4 prompt (29 December 2026, medians of 3 runs, desktop app drawing, `-c 131072`, 20 GiB cap, depth-1 drafting):

| Model file | Reading the prompt | Prompt time | Generation |
|---|---|---|---|
| Qwen4, DASLab IQ3_S (10,240 MiB cache) | about 425 | about 5 minutes | about 23 |
| Qwen4, antirez Q4_K (8,192 MiB cache) | about 435 | about 5 minutes | about 15 |

On Qwen3.6, warm generation is about 18 tok/s at 32K context and 13 tok/s at 131K context. See [Results](docs/results.md) for full tables and [Troubleshooting](docs/runbook/troubleshooting.md#the-program-is-slow) if runs are slow.

### Comparison with llama.cpp on the same laptop

Measured with `Qwen4-35B-A3B-UD-IQ4_XS` (two-part file with the `IQ4_NL` n-gram table, 29.83 GiB total, identical bytes in both engines), 1,314-token prompt, 64 generated tokens, greedy sampling, `-c 4096 -b 2048`, AC power, a 20 GiB memory cap, median of 3 alternating runs on 30 December 2026 (desktop app drawing, 47.5 to 76.8 CPU seconds per minute from other programs; details in [Results](docs/results.md#qwen4-35b-a3b-comparison-with-llamacpp)). `llama.cpp` (`5595b906d`, CPU-only Release build) uses `-lzm auto` and memory-maps the file under the 20 GiB cap so the OS can evict pages under pressure. `sluice` locks a `--cache-mib 12288` expert cache in RAM (`mlock2`) and runs with a warm expert cache (cold n-gram rows still read 36.0 MiB in 0.59 s during the prompt), so peak RSS does not compare like with like.

| Engine and mode | Prefill (1,314 tok) | Generation (64 tok) | Peak RSS |
|---|---|---|---|
| sluice GPU (default, depth-1 drafting) | 413 tok/s | 20.7 tok/s | 16.33 GiB |
| sluice GPU (no drafting) | 427 tok/s | 16.9 tok/s | 15.54 GiB |
| sluice CPU (8 threads, no drafting) | 40.7 tok/s | 13.1 tok/s | 14.89 GiB |
| llama.cpp CPU (4 threads) | 38.6 tok/s | 10.9 tok/s | 20.01 GiB |
| llama.cpp CPU (8 threads) | 17.6 tok/s | 6.2 tok/s | 20.02 GiB |

The earlier Qwen3.6 comparison against `llama.cpp` (including GPU-assisted hybrid backends) is archived in [the November 2026 archive](docs/history/2026-11-epic/results.md).

## Requirements

- Linux. On Ubuntu 26.04, `tools/setup.sh` installs every package.
- An x86-64 CPU with AVX2, FMA, F16C, and either AVX-VNNI-INT8 or AVX-VNNI. Programs exit with status 7 if a required feature is missing (without AVX, default GPU builds hit an illegal instruction).
- An Intel Lunar Lake GPU with Level Zero. Without it, pass `--cpu` or build CPU-only with `-DSLUICE_SYCL=OFF`.
- CMake 3.20 or newer, `make`, and `gcc`.
- GPU build: Intel oneAPI `icpx`, Level Zero loader, and headers.
- HTTPS downloads in `sluice-download`: `libcurl` development files (`libcurl4-openssl-dev`). Without `libcurl`, `sluice-download` supports `file:///` mirrors only.
- Disk space: 32 to 65 GB for Qwen4 files, or 18.2 GB for Qwen3.6.
- `sluice-agent`: `bwrap` (bubblewrap).

## Build and package

- Default GPU build: `cmake -S . -B build && cmake --build build -j4`
- CPU-only build (no oneAPI): `cmake -S . -B build -DSLUICE_SYCL=OFF && cmake --build build -j4`
- Portable tarball for another Lunar Lake laptop: `tools/package.sh` (install runtime only with `tools/setup.sh --route runtime`). See [Set up sluice](docs/runbook/setup.md#install-from-the-tarball).

## Roadmap

- KV cache quantization to reduce memory and generation bandwidth at long context.
- Faster Qwen4 long-prompt prefill (target: 700 to 1,000 tok/s at 128K).
- Fix a rare GPU fault on DASLab `IQ3_XXS`.
- Longer daily-use runs on `sluice-server` and `sluice-agent`.

## Documentation

- [Set up sluice](docs/runbook/setup.md): prerequisites, manual Ubuntu 26.04 install, and tarball setup.
- [Download models](docs/runbook/download.md): using `sluice-download`.
- [Supported model files](docs/models/supported-files.md): catalog names, pinned URLs, and SHA-256 checksums.
- [Qwen4 server and agent guide](docs/runbook/test.md): step-by-step commands, health checks, and fault recovery.
- [All command-line options](docs/runbook/options.md): flags and aliases for all four programs.
- [Runbook index](docs/runbook/README.md): memory, settings, server, agent, tests, and troubleshooting.
- [Overview](docs/overview.md): how a prompt moves through sluice.
- [Results](docs/results.md): current speeds, memory, and comparisons.
- [Glossary](docs/glossary.md): plain definitions of terms.
- [Changelog](CHANGELOG.md): release notes and known limits (`build/sluice --version`).
- [Developer notes](docs/dev/): engine internals, SYCL kernels, server, agent, and tests.
- [AGENTS.md](AGENTS.md): engineering rules for contributors and coding agents.

## Acknowledgements

sluice was inspired by [ds4](https://github.com/antirez/ds4) (which inspired `--preload-hot`), [colibri](https://github.com/JustVugg/colibri) (which inspired the tiny-model oracle workflow and `--draft-cost`), and llama.cpp (numerical reference and lookup tables).

## How it was made

AI coding agents wrote the code and tests, mostly Anthropic's Claude models, with other models used for review and scouting. I set the goals, made the design decisions, and approved each plan. An independent AI reviewer checked every change with logit tests against llama.cpp and benchmarks on the laptop.

## License

MIT. See [LICENSE](LICENSE). `src/tables.c` contains tables copied from llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors).
