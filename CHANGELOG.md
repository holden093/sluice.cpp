# Changelog

## Unreleased — `.sluice` v1 and `XE2_*` only

sluice now runs only the native `.sluice` v1 container format with Xe2-native quantized weights (`XE2_Q8`, `XE2_Q4`, `XE2_Q3`, `XE2_Q2`), `Q8_0` activations, unquantized floats (`F32`, `F16`, `BF16`), and a standalone `BF16` n-gram table (`--ngram-table`).

### Changed

- **GSQ v2 2's-complement grids for `XE2_*`:** Aligned all four Xe2 quantization formats to full 2's-complement signed integer ranges with one FP16 scale per 32 weights and `Q8_0` activations: `XE2_Q8` (`[-128..+127]`), `XE2_Q4` (`[-8..+7]`), `XE2_Q3` (`[-4..+3]`), and `XE2_Q2` (`[-2, -1, 0, +1]`). Updated CPU dot products, GPU unpackers, and boundary-value parity tests for `-128` and `u == 0`.
- **Unified `config.json`:** Replaced `catalog/models.catalog` and `~/.config/sluice/config` with one version-1 JSON configuration (`catalog/config.json`, installed to `share/sluice/config.json`, user override at `~/.config/sluice/config.json` or `$SLUICE_CONFIG_FILE`). It groups model variants under `families.<family>` (shared `profile`, `table`, `mmproj`, `settings`, `presets`, and `files`, with optional flat `models`), supports `kind: "mmproj"` (paired download with `--no-mmproj`), and uses `thinking` and `non-thinking` presets matching Unsloth/Qwen4 recommendations.
- **Zero-arg `sluice-server` and generation defaults:** `sluice-server` starts with no arguments from `config.json`, defaults to a local Unix socket when `XDG_RUNTIME_DIR` is set (TCP fallback otherwise), and adds `--temp`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--think`, and `--effort`.
- **Transparent auto-start and Ctrl-C shutdown in `sluice-agent`:** Without `--url`/`--port` or a healthy default Unix socket, `sluice-agent` spawns a private `sluice-server` with forwarded engine/config flags, waits for `/health`, and stops it cleanly on exit, Ctrl-D, empty-prompt Ctrl-C (double Ctrl-C when input is non-empty), or fatal signal. Mid-stream Ctrl-C cancels the active reply.
- **`sluice-cli` chat mode:** Added `--chat` on `sluice-agent` and installed the relative symlink `bin/sluice-cli -> sluice-agent`. `sluice-cli` runs plain chat (interactive or `-p` one-shot) with no coding tools, no persona, no default system prompt, and the `non-thinking` preset by default.
- **Removed legacy `--tui` and `repl.c`:** Deleted `src/tui.{c,h}`, `src/repl.{c,h}`, and obsolete TUI/REPL/PTY test scripts, and stopped installing `bin/sluice` (it stays in the build tree as an internal benchmark and test binary).
- **Native `.sluice` v1 and standalone `BF16` n-gram table:** `catalog/config.json`, `docs/models/supported-files.md`, and CLI messages now target `qwen4-xe2-q4-d8`, `qwen4-xe2-q3l-d8`, `qwen4-xe2-q3m-d4`, and `qwen4-ple-bf16` (with `TODO` download placeholders until artifacts are uploaded to Hugging Face).
- **NemoChonk wired to `XE2_*`:** The experimental `nemochonk` architecture descriptor, CPU loader, and GPU kernels stay in the tree ready for `.sluice` quantization (`F32`, `F16`, `BF16`, and `XE2_Q8`/`Q4`/`Q3`/`Q2`).
- **Retired legacy GGUF quantized formats:** Removed legacy GGUF weight and table quantization formats from the CPU quant library, GGUF reader, PLE reader, tables, and SYCL kernels. Legacy quantized GGUF weight tensors are now refused at load time. Superseded GGUF benchmarks are archived in [the December 2026 GGUF-retirement archive](docs/history/2026-12-gguf-retire/results.md).
- **Retired `qwen35moe` test fixture:** Removed `src/arch_qwen35moe.c`, `profiles/qwen35moe.profile`, and the unused `qwen35moe` forward paths in `model.c` and `gpu_sycl.cpp`, and migrated synthetic, CLI, server, config, preset, and fuzz tests to `qwen4exp`. Kept `src/pretok_qwen35.c`, which Qwen4's pre-tokenizer calls.

### Added

- **Built-in offline web console:** `sluice-server` now embeds a zero-dependency web console (`GET /` and `/web/*`) with live throughput and memory charts, an interactive Active Experts visualizer, a streaming Chat drawer, strict Content Security Policy headers, and an API-key prompt when `--api-key-file` is set. Disable with `--no-web` or `"web": false` under `server` in `config.json`.
- **On-demand Active Experts telemetry and SSE stream:** Added opt-in, zero-overhead-when-off expert residency and lookup counters in the expert cache, plus `GET /v1/sluice/experts` and SSE `GET /v1/sluice/experts/stream` (shared <=4 Hz snapshot, max 8 streams, auto-disabled after 10 s idle).
- **Enriched Prometheus `/metrics` and high-water marks:** Added 20 cache, throughput, drafting, context, memory, governor, GPU, and monotonic peak gauges/counters while keeping all 7 existing `sluice_*` metrics unchanged and omitting unavailable metrics.
- **Intel `xe` DRM GPU telemetry:** On GPU runs, `sluice-server` reads integrated GPU clock frequency and throttle state/reasons from sysfs (rate-limited to at most 2 Hz, omitted on CPU-only runs or when unreadable).

### Pending

- Publish the final `.sluice` v1 and `BF16` n-gram table artifacts to Hugging Face, fill in catalog URLs, sizes, and SHA-256 checksums, and replace the v1 calibration numbers in [Results](docs/results.md) with final v2 benchmarks.

## 0.0.1

The first version. This is a personal experiment: I started sluice to learn C and how large language models work, and AI coding agents wrote the code under my direction, checked by an independent reviewer, logit tests against llama.cpp, and hardware benchmarks on one laptop.

sluice runs two large language models, Qwen3.6-35B-A3B and Qwen4-35B-A3B, on one laptop with its built-in GPU. It reads the parts of the model that it needs (the "experts") from the SSD and keeps a cache of them in RAM.

### What is in it

- `sluice`: the command line program (in 0.0.1 it answered one prompt or opened a full-screen chat with `--tui`; the unreleased changes above move user chat to `sluice-cli` and keep `sluice` internal-only).
- `sluice-server`: keeps one model loaded and answers requests over HTTP, in the form of OpenAI's and Anthropic's APIs.
- `sluice-agent`: a coding agent on the terminal. It uses a running `sluice-server`. Changes to files, and commands that are not on your list, wait for your yes.

The model files that work, with their checksums, are listed in [supported files](docs/models/supported-files.md):

- On the GPU and on the CPU: Qwen3.6 UD-IQ4_XS (Unsloth), Qwen4 UD-IQ4_XS (Unsloth), Qwen4 Q4_K-Routed-BF16 (antirez), Qwen4 GSQ-RCO IQ3_XXS and IQ3_S (DASLab).
- On the CPU only: Qwen4 Q8_0 (ggml-org) and Qwen4 UD-Q8_K_XL (Unsloth).

### Changes since commit `ff52d021`

- **`--version`.** The three programs print their name and version and exit.
- **The speeds of each request.** `sluice-server` writes one line to its error output when a request that it began to process ends, for example `request done: prompt 23 tokens in 0.82 s, 28.17 tok/s (1100 reused); generated 64 tokens in 4.25 s, 15.04 tok/s`. [What the numbers mean](docs/runbook/server.md#the-speed-of-each-request).
- **A package of precompiled programs.** `tools/package.sh` makes a tarball with the three programs, their data files and the licences, for a laptop with a Lunar Lake CPU and GPU. Intel's libraries are not files in it: the runtime packages must be installed. The project publishes no binary: you build the tarball yourself. [How it is made](docs/dev/build.md#the-package). `cmake --install` now also installs `sluice-server`, this changelog and the licences.
- **A setup script for Ubuntu 26.04.** `tools/setup.sh` installs the packages that sluice was tested with and builds it, or installs only the runtime packages for a tarball that you built yourself. It shows every command that needs root and asks first. Its installation has not been tried on a fresh system yet. [What it does](docs/runbook/setup.md#check-the-prerequisites).
- **A `Containerfile`** for an image with sluice, built by that script. Nobody has built or run the image yet. [Details](docs/dev/build.md#the-containerfile).
- **A check of the CPU at the start.** The programs need a CPU with AVX2, FMA, F16C and AVX-VNNI-INT8. On a CPU that has AVX but lacks one of these, the three programs print one line that names what is missing and exit with status 7. The check has a limit. On a CPU without AVX, or where the system does not switch AVX on, `sluice` and `sluice-server` of the default (GPU) build end with an illegal instruction and no message; `sluice-agent` still prints the line. This was seen under QEMU (an emulator), not on a real CPU without the features. [Details](docs/dev/build.md#the-cpu-check-at-the-start).
- **The memory governor and long cgroup paths.** The governor sets the size of the expert cache while the program runs. For a cgroup path of 512 bytes or more, it now also obeys the memory limit of the process's own cgroup. Before, it missed that one and read only the limits of the cgroups above it.
- **Very long Qwen4 prompts are read faster on the GPU.** With DASLab's IQ3_S file, a prompt of 128,559 tokens now takes about 5 minutes instead of 7.8: 424 tok/s instead of 276 (medians of 3 runs each in two sessions, with a desktop app drawing on the screen, as in daily use). antirez's file reads it at 433 tok/s, also with a desktop app drawing. Three changes do this. [The conditions and every step](docs/results.md#qwen4-35b-a3b-long-prompts-on-the-gpu). The goal of 700 to 1,000 tok/s is not reached.
  - The scores that choose which parts of the context a token reads now run on the GPU's matrix engine. The two ways of computing a score can differ in the last bits, so a long answer can differ in places; `SLUICE_LP_SCORE_MX=0` brings the old way back.
  - While the prompt is read, the draft head on the GPU computes only what later drafts need. At 128,559 tokens its part of the time fell from about 23 s to 4 s. The drafts and the answers are the same; `SLUICE_Q4_MTP_FULL_CATCHUP=1` brings the full computation back.
  - The attention reads the keys of the picked parts of the context where they are; before, it copied them first. Alone, this reads prompts of 8,192 and 128,559 tokens 14 to 16% faster. The answers are the same; `SLUICE_LP_FLASH_GATHER=1` brings the copy back.
- **A cut message.** When `--gpu` is refused because of the sparse path, the reason now prints in full. Before, it was cut at 159 characters.

### What was tested

- **The CPU tests with the full models** ran on 25 December 2026 at commit `ff52d021`, before the changes above. Of 165 tests, 159 passed, 2 failed and 4 were skipped.
  - Failed: `layering`, a check of the source tree, fixed since. `agent_command`: one of its checks needs a socket that belongs to root, and the container on the test machine has none.
  - Skipped: `agent_mux_screen` (the program `screen` is not installed), `kernel_compare` and `device_compiler` (they need a GPU build), `reference_gpu` (it needs the GPU).
- **sluice against llama.cpp.** These tests of that run compare the results of sluice on the CPU with those of llama.cpp: `reference`, `q4_forward_*`, `q4_antirez_forward_*`, `q4_daslab_*` and `q4_tiny`. `q4_tiny` judges 11 of its 12 cases. The other one, the low-bit file with 280 tokens, is a recorded study. The tests `reference_qwen4*` compare llama.cpp with its own recorded output and do not run sluice.
- **Fixed prompts.** On the same day and at the same commit, nine stored outputs of fixed prompts (three models, on the CPU, with drafting off) were equal to those of 12 December 2026.
- **The tests of the GPU build with the full models** ran on 25 December 2026 at commit `ba81b255`. Since then only documents changed. Of 213 tests, 211 passed, 1 failed and 1 was skipped. The number includes tests that run on the CPU or need no model.
  - Failed: `agent_command`, for the reason above.
  - Skipped: `agent_mux_screen`, for the reason above.
- **DASLab's two files** have 16 more tests in a second build of the same source, 10 on the GPU and 6 on the CPU. They ran on the same day: all 16 passed.
- **sluice on the GPU against llama.cpp.** These tests of the two runs compare the results of sluice on the GPU with those of llama.cpp: `reference_gpu`, `q4_gpu_forward_*`, `q4_gpu_gen`, `q4_gpu_antirez_forward_*`, `q4_gpu_antirez_gen`, `q4_gpu_daslab_forward_*` and `q4_gpu_daslab_ref_*`. All of them passed. Some checks have a wider limit than the standard one or leave out a recorded case ([which and why](docs/dev/testing.md#qwen4-reference-noise-floor-and-thresholds)).
- **Two switches.** Seven of the GPU tests were repeated: three with sluice's own BF16 kernels turned off (`SLUICE_BF16_OWN=0`) and four with the read-ahead of the n-gram table turned off (`SLUICE_PLE_AHEAD=0`). All seven passed.
- **What these GPU tests do not cover.** The longest prompts that are compared with llama.cpp have 20,000 tokens for Unsloth's Qwen4 UD-IQ4_XS and antirez's file and 1,314 tokens for DASLab's. Qwen3.6 is compared on one prompt of 37 tokens. The UD-IQ4_XS file is compared with the n-gram table that comes with it, not with Unsloth's separate BF16 table. The tests do not measure speed.

### Known limits

- On the GPU, sluice has been tested on one laptop only: an Intel Core Ultra 7 258V (Arc 140V GPU) with 32 GiB of RAM and a PCIe 4 NVMe SSD.
- DASLab's IQ3_XXS file has a known rare GPU fault, under investigation. [What to do after a GPU fault](docs/runbook/troubleshooting.md#a-gpu-fault-or-a-launch-guard-stop).
- The Qwen4 Q8_0 and Q8_K_XL files run on the CPU only.
- The first prompt after the start (a cold one) is slower, because it reads the experts from the SSD. Now and then a prompt takes much longer. [The program is slow](docs/runbook/troubleshooting.md#the-program-is-slow).
- `sluice-server` holds one conversation at a time: another conversation starts over. It is new and not yet in long use.
- `sluice-agent` is new too: it has had only short runs with a real model on the GPU.
