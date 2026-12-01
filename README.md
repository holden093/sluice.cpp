# sluice.cpp

sluice is a C inference program for one model: Qwen3.6-35B-A3B (GGUF architecture `qwen35moe`), built for one machine, an Intel Core Ultra 7 258V laptop with 32 GiB RAM and a PCIe 4 NVMe drive. It runs the forward pass on the integrated GPU through SYCL and Level Zero, and it streams the routed experts (8 of 256 per layer for each token) from NVMe into a RAM cache of a size you choose. `--cpu` runs everything on the CPU instead.

What it is not:

- It is a command-line tool. There is no server.
- It runs one model architecture (`qwen35moe`). Other models are refused.
- It has been tested on one machine (the one above, with the Arc 140V GPU). Other hardware may work, but nobody has checked.
- llama.cpp is the test reference (a pinned checkout under `reference/`) and the source of the tables in `src/tables.c`. It is never linked into sluice.

## Requirements

- Linux. The expert cache uses `O_DIRECT` and `mlock2`.
- An x86-64 CPU with AVX-VNNI-INT8, F16C and FMA. The build uses `-march=native`, so the binary runs only on CPUs like the one that built it.
- For the default GPU path: a Level Zero GPU (the device code is built ahead of time for Lunar Lake / Xe2, `SLUICE_SYCL_TARGET`). Without such a GPU, use `--cpu`.
- Build tools: CMake 3.20 or newer, gcc (C11), the Intel oneAPI DPC++ compiler `icpx` with its runtime and UMF (under `/opt/intel/oneapi`, or `-DSLUICE_ONEAPI_ROOT=<dir>`, or `icpx` on `PATH`), and the Level Zero loader and headers. Without oneAPI configure with `-DSLUICE_SYCL=OFF` for a CPU-only build.
- The model file `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (the file the project is tested with, 18.2 GB), listed at <https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF>, and free disk space for it.
- RAM: 32 GiB on the test machine. The process peaked at 13.5 GiB resident at `--cache-mib 8192` in the prefill runs (results.md, Phase 10 Step 1) and can be held near a target with `--mem-target-gib`.

## Build and first run

```sh
cmake -S . -B build
cmake --build build
```

Without oneAPI, add `-DSLUICE_SYCL=OFF` to the configure command for a CPU-only build.

```sh
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --chat -p "Why is the sky blue?" --cache-mib 8192 --stats
```

Run `build/sluice` with no arguments for the list of options. [docs/runbook.md](docs/runbook.md) goes through setup, the `--stats` output, memory settings and troubleshooting step by step.

## Quick start

```sh
build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf -i -P chat -c 65536
```

`-i` opens interactive mode: a multi-turn conversation on one loaded model whose last terminal line is a status bar; `-P chat` picks the chat preset; `-c 65536` fixes the context size at start.

For the full-screen version (conversation with light markdown and folding thinking, input box, status bar, panels and mouse, on the alternate screen) use `--tui` in place of `-i`: [docs/runbook.md](docs/runbook.md) section 14. With `--tools auto` (or `ask`, or `off`) the model can read the project (list, read, find, search; read-only, inside one directory, with approval for hidden files): section 15. The default is `auto` with `--tui` and `off` with `-i`. `-i` and `--tui` are two interfaces; give one of them.

### Interactive use

Details, the status bar fields and what stays in the context: [docs/runbook.md](docs/runbook.md) section 13. Values, layers and how to override them per model: [docs/runbook.md](docs/runbook.md) section 12.

## Tests

```sh
ctest --test-dir build                       # unit tests; the model tests need -DSLUICE_TEST_MODEL
tools/build_reference.sh                     # builds the pinned llama.cpp into reference/ and build/ref_dump
tests/verify_reference.sh model.gguf build   # tokenizer, routing, layers and logits against llama.cpp, on the GPU (SYCL)
```

The runbook covers running them; [docs/dev/testing.md](docs/dev/testing.md) lists every test.

## Documentation

- [docs/runbook.md](docs/runbook.md): setup, running, tuning, tests and troubleshooting.
- [docs/results.md](docs/results.md): every measurement, including what did not work.
- [docs/plan.md](docs/plan.md): the plan and the decisions already made.
- [AGENTS.md](AGENTS.md): the router and rules for contributors, pointing to [docs/dev/](docs/dev/) for the per-subsystem notes.

## Acknowledgements

sluice was inspired by [ds4](https://github.com/antirez/ds4) (DwarfStar) by antirez, which streams experts of large MoE models from SSD. llama.cpp is the test reference and the source of the quantization tables.

## How it was made

sluice was written with AI coding agents (Anthropic's Claude models, and others for some reviews and scouting) under close direction from its author. The author set the goals, the design decisions and the constraints, chose between options, and approved each plan. Agents wrote the code and the tests; every change was checked by an independent AI reviewer against a written plan, with the reference test against llama.cpp, kernel checks and measurements on real hardware. Results in docs/results.md come from those runs on the author's machine.

## License

MIT; see [LICENSE](LICENSE). `src/tables.c` contains tables copied from llama.cpp (also MIT, Copyright (c) 2023-2026 The ggml authors) by `tools/gen_tables.py`; the notice is in LICENSE.
