# sluice.cpp

> A personal experiment. I started sluice to learn C and how large language models work. AI coding agents wrote the code under my direction. An independent reviewer checked every change with parity tests and benchmarks on my laptop. The GPU code has been tested on one laptop only. Use it at your own risk.

sluice runs Qwen4-35B-A3B in the native `.sluice` v1 container format (with Xe2-native `XE2_Q8`, `XE2_Q4`, `XE2_Q3`, and `XE2_Q2` weights plus a standalone `BF16` n-gram table) on a 32 GiB Intel Lunar Lake Linux laptop with its built-in Arc 140V GPU. It also keeps experimental text-only architecture support for NemoChonk Nano 95B-A7B Preview, awaiting `.sluice` quantization ([model notes](docs/models/nemochonk.md)).

These models split most weights into 256 small experts per layer and activate 8 experts per token (word piece). sluice keeps dense weights, the KV cache (memory of earlier tokens), and recurrent state in RAM. It streams routed experts from the NVMe SSD into a locked RAM cache mapped directly to the GPU through Level Zero (Intel's GPU interface) with no repacking. A memory governor, hot-list preload, background growth, and idle release after 300 s keep the laptop usable as a desktop.

The shipped user programs are `sluice-server` (HTTP/Unix-socket server for OpenAI and Anthropic APIs), `sluice-agent` (terminal coding agent), `sluice-cli` (plain terminal chat client, symlinked to `sluice-agent`), and `sluice-download` (pinned model downloader). `sluice-agent` and `sluice-cli` share a single unified `config.json` and auto-start a private `sluice-server` when needed. The `sluice` binary stays in the build tree as an internal benchmark and test tool and is not installed.

Tested on the GPU on one machine: Intel Core Ultra 7 258V (Arc 140V GPU, 4P+4E), 32 GiB LPDDR5X, PCIe 4 NVMe SSD, Ubuntu 26.04.

## Quick start

Build sluice (about 90 s on Lunar Lake; on Ubuntu 26.04 you can run `tools/setup.sh` first to install packages):

```sh
cmake -S . -B build && cmake --build build -j4
```

Then download Qwen4 and the standalone `BF16` n-gram table, and launch either plain chat or the coding agent (both auto-start a private `sluice-server` from `config.json` and stop it when you exit):

```sh
build/sluice-download qwen4-xe2-q3l-d8
build/sluice-cli
build/sluice-agent
```

Published Qwen4-35B-A3B files live at [`holden093/Qwen4-35B-A3B-XE2`](https://huggingface.co/holden093/Qwen4-35B-A3B-XE2), and the quantization recipes live at [`holden093/sluice-quant`](https://github.com/holden093/sluice-quant). `sluice-download` verifies pinned byte sizes and SHA-256 checksums automatically ([Supported model files](docs/models/supported-files.md)).

### Pick a model

| Catalog name | File | Size | Description |
|---|---|---|---|
| `qwen4-xe2-q3l-d8` | `Qwen4-35B-A3B-XE2-Q3_L-D8.sluice` | 16.79 GiB | Recommended Lunar Lake default. `XE2_Q8` dense projections and `{XE2_Q3, XE2_Q4}` GSQ-RCO routed experts. Pairs with `qwen4-ple-bf16` and `qwen4-mmproj-bf16`. |
| `qwen4-xe2-q4-d8` | `Qwen4-35B-A3B-XE2-Q4-D8.sluice` | 20.27 GiB | Maximum quality. `XE2_Q8` dense projections and uniform `XE2_Q4` routed experts. Pairs with `qwen4-ple-bf16` and `qwen4-mmproj-bf16`. |
| `qwen4-ple-bf16` | `Qwen4-35B-A3B-PLE-BF16.gguf` | 38.15 GiB | Shared standalone `BF16` n-gram (PLE) table (4096-byte aligned). Downloaded automatically with the models above; pass with `--ngram-table` if stored elsewhere. |
| `qwen4-mmproj-bf16` | `Qwen4-35B-A3B-mmproj-BF16.gguf` | 861 MiB | Shared standalone `BF16` vision projector (`mmproj`). Downloaded automatically with the models above (pass `--no-mmproj` to skip). |

### Other ways to run

- One-shot prompt with `sluice-cli` (no tools, `non-thinking` preset, auto-starts `sluice-server` if needed):

  ```sh
  build/sluice-cli -p "Why is the sky blue?"
  ```

- Shared `sluice-server` with zero arguments (reads `default_model` and `server` defaults from `config.json`; listens on `$XDG_RUNTIME_DIR/sluice/server.sock` by default, or falls back to TCP `127.0.0.1:8080` if `XDG_RUNTIME_DIR` is unset):

  ```sh
  build/sluice-server
  ```

- Shared HTTP server on TCP `http://127.0.0.1:8080` (for any OpenAI or Anthropic client, model name `sluice`, plus the built-in offline web console with a live Active Experts visualizer and Prometheus `/metrics` endpoint):

  ```sh
  build/sluice-server --host 127.0.0.1 --port 8080 --cache-mib 12288
  ```

- Connect `sluice-agent` or `sluice-cli` to a running TCP server:

  ```sh
  build/sluice-agent -u :8080 -C /path/to/project
  ```

`sluice-server`, `sluice-agent`, and `sluice-cli` all read `config.json` (override with `--config FILE`, `$SLUICE_CONFIG_FILE`, or `~/.config/sluice/config.json`). They resolve model names from `models_dir`, pair each `.sluice` model with its standalone `BF16` n-gram table, and accept flags such as `--ctx-size`, `--batch-size`, `--threads`, `--temp`, `--think`, and `--effort`. See [All command-line options](docs/runbook/options.md) and [Qwen4 server and agent guide](docs/runbook/test.md).

## Performance

Speeds are in tokens per second (tok/s) measured on the laptop GPU with the published `.sluice` files (31 December 2026, AC power, batch size 2,048, standalone `BF16` n-gram table, greedy sampling, `--warm-tokens 64`, 64 generated tokens, 20 GiB memory cap, medians of 3 alternating runs, desktop app drawing).

| Prompt and drafting | `Q3_L-D8` (default) prefill / gen | `Q4-D8` (max quality) prefill / gen |
|---|---|---|
| 1,314 tok, depth-1 draft (`--cache-mib 12288`) | 437 / 31.1 tok/s | 378 / 26.2 tok/s |
| 1,314 tok, no draft (`--cache-mib 12288`) | 464 / 23.6 tok/s | 392 / 19.7 tok/s |
| 8,192 tok, depth-1 draft (`--cache-mib 12288`) | 515 / 31.5 tok/s | 485 / 27.0 tok/s |
| 20,000 tok, depth-1 draft (`--cache-mib 12288`) | 566 / 30.8 tok/s | 549 / 23.8 tok/s |
| 128,559 tok, depth-1 draft (`--cache-mib 10240`) | 505 / 25.7 tok/s | 490 / 21.3 tok/s |

Both builds also scored 10/10 on needle recall (20K, 64K, and 128K), 12/12 on `sluice-agent`, and 0 errors across 16-minute server soaks (+0.1 MiB RSS drift, 0 `xe` kernel lines). See [Results](docs/results.md) for ranges, tight-RAM runs, per-stage profiles, and conditions, and [Troubleshooting](docs/runbook/troubleshooting.md#the-program-is-slow) if runs are slow. Superseded legacy GGUF measurements (including the retired `llama.cpp` comparison) are archived in [the December 2026 GGUF-retirement archive](docs/history/2026-12-gguf-retire/results.md).

## Requirements

- Linux. On Ubuntu 26.04, `tools/setup.sh` installs every package.
- An x86-64 CPU with AVX2, FMA, F16C, and either AVX-VNNI-INT8 or AVX-VNNI. Programs exit with status 7 if a required feature is missing (without AVX, default GPU builds hit an illegal instruction).
- An Intel Lunar Lake GPU with Level Zero. Without it, pass `--cpu` or build CPU-only with `-DSLUICE_SYCL=OFF`.
- CMake 3.20 or newer, `make`, and `gcc`.
- GPU build: Intel oneAPI `icpx`, Level Zero loader, and headers.
- HTTPS downloads in `sluice-download`: `libcurl` development files (`libcurl4-openssl-dev`). Without `libcurl`, `sluice-download` supports `file:///` mirrors only.
- Model files: a `.sluice` v1 Qwen4 model file (16.79 GiB for `Q3_L-D8` or 20.27 GiB for `Q4-D8`) plus the standalone `BF16` n-gram table (38.15 GiB / 41.0 GB) and optional vision projector (861 MiB).
- `sluice-agent`: `bwrap` (bubblewrap).

## Build and package

- Default GPU build: `cmake -S . -B build && cmake --build build -j4`
- CPU-only build (no oneAPI): `cmake -S . -B build -DSLUICE_SYCL=OFF && cmake --build build -j4`
- Portable tarball for another Lunar Lake laptop: `tools/package.sh` (install runtime only with `tools/setup.sh --route runtime`). See [Set up sluice](docs/runbook/setup.md#install-from-the-tarball).

## Roadmap

- Faster Qwen4 long-prompt prefill (target: 700 to 1,000 tok/s at 128K).
- Quantize and benchmark NemoChonk Nano 95B-A7B Preview in `.sluice` format.
- Longer daily-use runs on `sluice-server` and `sluice-agent`.

## Documentation

- [Set up sluice](docs/runbook/setup.md): prerequisites, manual Ubuntu 26.04 install, and tarball setup.
- [Download models](docs/runbook/download.md): using `sluice-download`.
- [Supported model files](docs/models/supported-files.md): catalog names, file list, and pinned SHA-256 checksums.
- [Qwen4 server and agent guide](docs/runbook/test.md): step-by-step commands, health checks, and fault recovery.
- [All command-line options](docs/runbook/options.md): flags and aliases for all four programs.
- [Runbook index](docs/runbook/README.md): memory, settings, server, agent, tests, and troubleshooting.
- [Overview](docs/overview.md): how a prompt moves through sluice.
- [Results](docs/results.md): current `.sluice` speeds, memory, and conditions.
- [Glossary](docs/glossary.md): plain definitions of terms.
- [Changelog](CHANGELOG.md): release notes and known limits (`build/sluice-server --version`).
- [Developer notes](docs/dev/): engine internals, SYCL kernels, server, agent, and tests.
- [AGENTS.md](AGENTS.md): engineering rules for contributors and coding agents.

## Acknowledgements

sluice was inspired by [ds4](https://github.com/antirez/ds4) (which inspired `--preload-hot`), [colibri](https://github.com/JustVugg/colibri) (which inspired the tiny-model oracle workflow and `--draft-cost`), [basalt](https://github.com/jesdga95/basalt) (which inspired the embedded web console design and active-experts visualization), and llama.cpp (numerical reference and lookup tables).

## How it was made

AI coding agents wrote the code and tests, mostly Anthropic's Claude models, with other models used for review and scouting. I set the goals, made the design decisions, and approved each plan. An independent AI reviewer checked every change with parity tests and benchmarks on the laptop.

## License

MIT. See [LICENSE](LICENSE). `src/tables.c` contains tables copied from llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors).
