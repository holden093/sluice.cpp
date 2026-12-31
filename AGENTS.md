# sluice: project notes

## Project

sluice (`sluice.cpp`) is a custom C and SYCL inference program for one target laptop: Intel Core Ultra 7 258V (4P+4E, no SMT, Arc 140V iGPU), 32 GiB LPDDR5X, PCIe 4 NVMe. It runs on the integrated GPU by default (`--cpu` falls back to CPU) and streams routed MoE experts from NVMe through a locked RAM cache.

Supported architectures (files pinned by checksum in [docs/models/supported-files.md](docs/models/supported-files.md)):
- **`qwen4exp` (Qwen4-35B-A3B, current focus):** GPU by default for native `.sluice` v1 containers (`XE2_Q8`/`XE2_Q4`/`XE2_Q3`/`XE2_Q2` via `src/sluice_fmt.c`, `src/quant_xe2.c`, `src/sycl/kernels_xe2.cpp`, paired with the standalone `BF16` `--ngram-table` `Qwen4-35B-A3B-PLE-BF16.gguf`; depth-1 drafting, sparse attention past 2,051 tokens, and `sluice-server`); `--cpu` runs every supported `.sluice` v1 file (and `F32`/`BF16`/`F16` debug/oracle GGUFs). Legacy quantized GGUF model files are refused with a plain-English error directing users to `.sluice` v1. Minimal `src/gguf.{c,h}` stays strictly for the standalone `BF16` n-gram table, `F32`/`BF16`/`F16` debug/oracle GGUF models, and GGUF LoRA/control vectors.
- **`nemochonk` (NemoChonk Nano 95B-A7B Preview, experimental, text-only):** Loader, Tekken pre-tokenizer, `[TOOL_CALLS]` parser, CPU/SYCL forward, token-level DSA, and companion `--draft-model` MTP drafting are wired to `.sluice` (`XE2_*` + `BF16`/`F32`), awaiting `.sluice` quantization (see [docs/models/nemochonk.md](docs/models/nemochonk.md)).
- **`qwen3.6` (retired):** completely removed (`src/arch_qwen35moe.c` and `profiles/qwen35moe.profile` deleted; synthetic, kernel, and fuzz tests migrated to `qwen4exp`). Only `src/pretok_qwen35.c` stays because `src/pretok_qwen4.c` calls `pretok_qwen35.split`.

## Workflow

- **Plans and records.** Active work follows `docs/plan.md` and, where present, the untracked roadmap in `docs/roadmap/` (consolidated entry point `backlog.md`, plus evidence under `docs/roadmap/epic-evidence/`). Current measurements live in `docs/results.md`. Operator procedures live in `docs/runbook/` (`docs/runbook/README.md`). Finished phases live in `docs/history/`: never rewrite them.
- **Small steps.** Keep every step to one reviewable change. Split a step before it grows.
- **Roles.** A lead plans and writes briefs. Executors implement one brief each and do not commit. A fresh reviewer checks each step and, on PASS, commits it on a side branch or worktree. **The user runs all merges, fast-forwards, and pushes. Agents never use `sudo` and never push.**
- **Remote CPU host (`carl`, when configured).** Has no Level Zero GPU and lacks AVX-VNNI-INT8. Used for CPU-only work and drafting ahead of the laptop: CPU tests run under Intel SDE, and SYCL kernels are compiled/checked on the OpenCL CPU device. Anything built there stays unverified on the GPU until the laptop runs it.
- **HARD RULE: no stale text.** Any change that alters behaviour, flags, messages, settings, headline numbers, supported files, structure, or names must update every affected document and text in the **same step**: `README.md` (including its Performance table for headline changes), `docs/runbook/`, `docs/dev/`, `docs/models/`, `docs/results.md`, `docs/glossary.md`, `docs/overview.md`, `AGENTS.md`, `--help` text, and program messages. A step that leaves stale docs is incomplete; a reviewer reports stale text as a blocking (medium) finding.
- **HARD RULE: human-readable user docs.** Keep user-facing documentation (`README.md`, `docs/results.md`, `docs/overview.md`, `docs/glossary.md`, `docs/models/`, and `docs/runbook/`) cleanly separated from internal developer notes (`docs/dev/`) and historical logs (`docs/history/`):
  - Write user-facing pages in plain English, Qwen4-first, with complete copy-paste commands and pinned download URLs (`docs/models/supported-files.md`). Never put internal epic or phase codes (`Q4.10k-a`, `E5.8`, `M1+2`, `LP-B3`, `KO-BF16-SWITCH`), personal usernames, hostnames, or local paths (`/home/...`, `~/m3-test`) in user-facing pages.
  - Keep `docs/results.md` concise (around 150 lines, current numbers only). When a new phase supersedes earlier benchmark series, archive the superseded detailed logs into `docs/history/<YYYY-MM>-<topic>/results.md` and update links (and `tests/check_names.sh` if needed) rather than appending forever.
  - Update `docs/runbook/options.md` (alongside the relevant topic page and `docs/runbook/settings.md`) whenever a CLI option of `sluice-server`, `sluice-agent`, `sluice-cli`, or `sluice-download` is added, changed, or removed.
  - Reviewers report violations of these documentation rules as blocking (medium) findings, just like stale text.

## Verification rules

### Core checks
- **Test suite:** Run `ctest` in the build directory. With `-DSLUICE_TEST_MODEL=<gguf>`, it also runs `tests/verify_reference.sh`.
- **Docs and flags (model-free):** `doc_links` checks that every tracked Markdown link and anchor resolves. `doc_flags_server`, `doc_flags_download`, `agent_runbook_flags`, and `cli_runbook_flags` check that `docs/runbook/` documents every `--help` option of `sluice-server`, `sluice-download`, `sluice-agent`, and `sluice-cli` and that `docs/runbook/settings.md` covers every `config.json` key (`src/download/catalog.c`); `agent_doc_flags` checks `sluice-agent`'s options and `SLUICE_AGENT_*` settings against `docs/dev/agent.md`. Every new flag needs its runbook entry.
- **Layering:** `ctest -R layering` enforces module boundaries: the engine knows no server or agent, the server knows no agent or engine, and nothing under `src/` includes `bridge/` (which bridges engine and server core; [docs/dev/testing.md](docs/dev/testing.md)).
- **Parsers and fuzzing:** Changes to the GGUF reader, `.sluice` reader, profile parser, or tokenizer must pass `fuzz_replay_*`, `gguf_refusals`, `sluice_refusals`, and `bpe_merge_diff`. Any new GGUF regression input needs an entry in `tests/test_gguf_refusals.c` (and malformed `.sluice` inputs in `tests/test_sluice_refusals.c`). These require no model and no AVX-VNNI-INT8 ([docs/dev/fuzzing.md](docs/dev/fuzzing.md)).

### Numerical accuracy and kernel checks
- **Noise floor:** Do not expect bit-exact output or tighten thresholds in `tests/compare_logits.py` without new evidence. Float noise near 1e-7 flips 8-bit quantization rounding and compounds across layers; llama.cpp disagrees with itself by the same amount between tiled and non-tiled kernels. The test measures that noise floor on every run.
- **Kernel rewrites:** Any kernel rewrite must pass the reference test (at the full gate, and whenever a step changes a limit). A GPU kernel change must also pass `sycl_kernels` and `sycl_gpu` (comparing every SYCL kernel, input quantization, and full forward pass against CPU on real weights) plus Tier 1 quick GPU checks for Qwen4. Quantized inputs must match the CPU bit-for-bit: device division and sqrt are not correctly rounded by default, so the SYCL build requires `-foffload-fp32-prec-div/-sqrt` and `-fp-model=precise`.
- **Qwen4 reference checks:** Follow [Qwen4 reference](docs/dev/testing.md#qwen4-reference-noise-floor-and-thresholds): compare layer by layer up to layer 15, supply the full noise set, and obey rule 5. Before changing any limit, compare the tensors of the first failing layer and record the evidence.

### Verification tiers
User decision 2026-12-11 (exact `ctest` target names in [docs/dev/testing.md](docs/dev/testing.md#verification-tiers)). The reference rules, rule 5, and thresholds above apply unchanged whenever a reference test runs.

1. **Every step and every review round (executor and reviewer):** the tiny model (`q4_tiny`: oracle and llama.cpp layer check), the step's own tests and mutants, model-free CPU `ctest` of the full build, `ctest` of the server core-only build (natively on the laptop; under SDE on `carl`), and for GPU steps the quick real-model GPU checks (forward-pass, R-checks, and layer checks).
2. **No full-size CPU model runs per step:** skip per-step golden prompts, CPU reference tests, and full CPU-only `ctest` with model tests. Check shared C changes with the tiny model on CPU plus the model-free suites.
3. **One full gate** right before user testing (after long-prompt work, before M3) and at the end of each epic: real-file reference tests against llama.cpp (GPU and CPU, short and long), golden prompts, 8K and 20K long prompts, full CPU-only `ctest` with models, and full SYCL `ctest`. Keep every step as its own commit so gate failures can be bisected.
4. **Speed steps** keep their real-model timing runs following the timing rules in [docs/dev/testing.md](docs/dev/testing.md).

## Constraints

### Architecture and data separation
- **No model-specific constants in generic code:** Chat template pieces, thinking switch, stop-token names, and sampling defaults belong in `profiles/qwen4exp.profile` and `profiles/nemochonk.profile`—never hardcode model values in `main.c` or `tokenizer.c`.
- **Architecture descriptors:** Container keys and tensor names live in `src/arch_qwen4exp.c` and `src/arch_nemochonk.c`, not `model.c`. `.sluice` v1 parsing and `XE2_*` quantization live in `src/sluice_fmt.c`, `src/quant_xe2.c`, and `src/sycl/kernels_xe2.cpp` (supported formats: `XE2_Q8`, `XE2_Q4`, `XE2_Q3`, `XE2_Q2`, plus `BF16`, `F16`, `F32`, and `Q8_0` *activations* only). Splitting rules live in `src/pretok_qwen35.c` (shared by Qwen4), `src/pretok_qwen4.c`, and `src/pretok_tekken.c`, not `tokenizer.c`. Qwen4-specific execution lives in `src/model_qwen4.c`, `src/model_ple.c` (n-gram layer), `src/model_idx.c`, and `src/model_topk.c` (sparse attention). Drafting (MTP head) is wired through optional `draft` ops on the descriptor; `--draft-max > 0` is refused when absent ([docs/dev/model.md](docs/dev/model.md)).
- **Generated tables:** `src/tables.c` is generated by `tools/gen_tables.py`. Never edit it by hand.
- **Exact `expf` where required:** `vec_sigmoid` and attention softmax intentionally use libm `expf` (polynomial approximations failed the reference test). On GPU, `exp_acc` stands in for `expf` and `exp_poly` for the polynomial.

### Build, CPU target, packaging, and GPU toolchain
- **CPU target and startup check:** Builds use `-march=${SLUICE_MARCH}` (default `native`; `lunarlake` for [the package](docs/dev/build.md#the-package) and emulator runs; [docs/dev/build.md](docs/dev/build.md#the-cpu-target-sluice_march)). AVX2, FMA, F16C, and either AVX-VNNI-INT8 or AVX-VNNI (exact signed dot-product fallback in `src/quant.c`) are required. `cpu_check` (`src/cpu_check.c`, first call in every `main`) exits with one line and status 7 when a required feature is missing ([the check](docs/dev/build.md#the-cpu-check-at-the-start)); without AVX, default-build `sluice` and `sluice-server` hit an illegal instruction before reaching it. `src/cpu_check.c` is built with `-march=x86-64` (`cmake/cpu_check.cmake`) and must call no other tree function.
- **SYCL GPU toolchain:** The default build requires Intel oneAPI `icpx` (with runtime and UMF), the Level Zero loader, and a Level Zero GPU (AOT target `SLUICE_SYCL_TARGET=intel_gpu_lnl_m`). After an in-place update of `ocloc`, `libigc`, or `icpx`, rebuild so GPU kernels recompile; after installing oneAPI into a new directory, use a fresh build directory. In both cases, compare old vs new kernels with `tools/sycl/kernel_compare.py OLD NEW` ([the device compile](docs/dev/build.md#the-device-compile)), since tests can still pass after unintended kernel changes. Without oneAPI, build CPU-only with `-DSLUICE_SYCL=OFF`.
- **Installed files and package manifest:** Shipped binaries are `sluice-server`, `sluice-agent`, `sluice-cli` (relative symlink to `sluice-agent`), and `sluice-download`; `sluice` stays build-tree internal-only. Every new `install(...)` target in CMake must be added to `tools/package_files.txt` ([the package](docs/dev/build.md#the-package)); the `package` test enforces this.
- **Pinned setup versions:** The package versions at the top of `tools/setup.sh` must stay synchronized with `tests/data/setup_build.txt`, `tests/data/setup_runtime.txt`, manual commands in `docs/runbook/setup.md`, versions in `docs/dev/build.md`, `tools/package.sh`, and `Containerfile` ([the setup script](docs/dev/build.md#the-setup-script)); the `setup` test checks all except `docs/dev/build.md`.
- **Naming and build guard tests:**
  - Settings use `SLUICE_*` only (no legacy fallback).
  - `names` (`tests/check_names.sh`) fails if any tracked file outside its allow-list (`docs/history/**`, `LICENSE`, the script itself, and untracked `docs/roadmap/`) contains the old binary path, old setting prefix, removed GPU API (`tests/test_sycl_kernels.cpp` may reference the removed GPU API for its shader-math oracle, but not the old binary/prefix), or removed oneMKL identifiers (outside the exact dated record lines listed in the script).
  - `gpu_present` fails (never skips) if a SYCL build finds no Level Zero GPU unless `SLUICE_TEST_ALLOW_NO_GPU=1`, guarding the RPATH/`NEEDED` `libumf`+`libhwloc` setup.
  - `cmake_config` checks that default configure picks SYCL, missing oneAPI fails configure, and no `mkl` remains in configure output, cache, `CMakeLists.txt`, or `cmake/`.
  - `link_classes` checks that every program linking `sluicecore` matches its device-link or host-link classification in `cmake/device_link.cmake` ([docs/dev/build.md](docs/dev/build.md)) and that `sluice` and `sluice-server` carry device images.

### Memory, safety, and test isolation
- **Capped scopes and locking:** Run sluice tests and mutations started from inside another app (editor, OpenCode) in a capped systemd scope with one model active at a time under `build/model-run.lock` (taken by the runner; never nest it around a helper that takes it):
  ```sh
  systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 timeout 3600 <cmd>
  ```
  Use `MemoryMax=20G` for Qwen4 and reference runs, `16G` for others, always with `timeout 3600` inside the scope and `ctest -j1`/`-j2` so mutated builds cannot OOM-kill the host application. `model_load` and `main.c` both enforce `MODEL_MAX_DRAFT` (62, `model.h`).
- **Config isolation:** `~/.config/sluice/config.json` (and `catalog/config.json`; [docs/runbook/settings.md](docs/runbook/settings.md)) must never leak into tests. Every shell test that runs sluice sources `tests/isolate_config.sh` (empty `XDG_CONFIG_HOME` and unset `SLUICE_CONFIG_FILE`). Config precedence sits above profile layers and below a chosen preset and CLI flags ([docs/dev/profiles.md](docs/dev/profiles.md)).
- **Power sweeps:** Agents never run `tools/sycl/sweep_power.sh` or `sweep_restore.sh` with `sudo` and never write `/sys`. Agents may run `--dry-run`, `sweep_selftest.sh` (fake trees under `build/`), and non-root `sweep_cell.py` / `sweep_summary.py`.
- **KV cache and model files:** Keep the KV cache in RAM—never stream it to SSD (that would turn reads into constant writes). Model files are large and stay outside version control.

## How it works

Everything an agent must obey without following a link is above. Deep dives for each subsystem live in the documents indexed below.

## Layout

Operator runbook index: [docs/runbook/README.md](docs/runbook/README.md) (setup, running, memory, settings, tests, troubleshooting).

| Area | Document | What it covers |
|---|---|---|
| Build | [docs/dev/build.md](docs/dev/build.md) | SYCL and CPU-only builds, oneAPI discovery, RPATH, the flags the results depend on, AOT target and JIT fallback. |
| Expert cache | [docs/dev/expert-cache.md](docs/dev/expert-cache.md) | the O_DIRECT expert cache: slots, readers, prefetch and read-ahead, room rule, quota, ordering key, pages and pieces, the repack hook, the cache split. |
| SYCL kernels | [docs/dev/sycl-kernels.md](docs/dev/sycl-kernels.md) | the SYCL matrix kernels (`XE2_*` kernels in `kernels_xe2.cpp`, `F32`/`BF16` `sk_mv`/`sk_mm`, routed experts, `mv_experts`, packed inputs), device math rules, spills, clocks, the kernel check harness. |
| SYCL attention | [docs/dev/sycl-attention.md](docs/dev/sycl-attention.md) | sk_attn, the one flash-style dense attention kernel, split-K, its numerical rules, the check_y3b harness; the flash list-attention kernel of the long prompts. |
| SYCL misc kernels | [docs/dev/sycl-misc.md](docs/dev/sycl-misc.md) | kernels_misc.cpp: rmsnorm and fused quant, elementwise ops, conv, the DeltaNet update, rope, routing, combine; the GPU stub. |
| GPU backend | [docs/dev/gpu-backend.md](docs/dev/gpu-backend.md) | gpu_sycl.cpp: the SYCL forward pass, its per-layer flow and waits, imported memory, rollback and snapshots, the MTP draft head, timing switches. |
| Model core | [docs/dev/model.md](docs/dev/model.md) | model.c and the CPU core (and the memory governor, `governor.c` and `mem_gov.c`): parser and tokenizer, CPU quantization kernels, thread pool, forward pass and MTP head (optional draft ops), vision encoder (`src/mmproj.h`, `src/vision/`, `third_party/stb/`), IMRoPE and zero-copy embedding injection, adding an architecture, governor, prompt cache, sampler, CLI and stats. |
| Steering | [docs/dev/steering.md](docs/dev/steering.md) | `steer.c`, `kernels_steer.cpp`, `extract_steer.py`: GGUF and raw `SLVS` control vectors, `add` and `project` modes, CPU/GPU hooks, MTP rule, cache/state-key fingerprinting, and per-request server `steer_scale`. |
| LoRA adapters | [docs/dev/lora.md](docs/dev/lora.md) | `src/lora.{c,h}` and `src/sycl/kernels_lora.{h,cpp}`: runtime GGUF LoRA loader, validation, tensor orientation, CPU/GPU application, fingerprinting, and CLI/config wiring. |
| Profiles | [docs/dev/profiles.md](docs/dev/profiles.md) | model profiles as data: format, the setting layers and presets, search order and install; operator tables stay in `docs/runbook/settings.md`. |
| Interactive mode | [docs/dev/interactive.md](docs/dev/interactive.md) | `chat.c` (message-list render and turn helpers shared with `bridge/engine_real.c`; `tui.c` and `repl.c` were removed), `term.c` (terminal restore and fatal-signal hook, signals, stderr capture, raw mode, key decoding, geometry/formatting, and UTF-8/cell-width helpers reused by `sluice-agent` and `sluice-cli`; unused line-editor, paste/file history, and idle-callback APIs were removed). |
| Tool calling | [docs/dev/tools-calling.md](docs/dev/tools-calling.md) | tools.c: the profile-driven call parser, the four read-only tools and their scope rules, the turn loop in chat.c, approval in the UIs. |
| Server API | [docs/dev/server-api.md](docs/dev/server-api.md) | HTTP contract of `sluice-server` and `sluice-agent`, status extensions, errors, and proposed endpoints. |
| Real engine | [docs/dev/server.md](docs/dev/server.md#the-real-engine) | `bridge/engine_real.c`: `engine.h` on the model (the file that knows both the server and the engine, outside `src/` for the layering rules), `src/engine_open.c` (the entry shared with main.c), the message-list render in chat.c, its tests (`m2_*`). |
| Server core | [docs/dev/server.md](docs/dev/server.md) | src/server/: the engine-independent HTTP server (OpenAI and Anthropic endpoints, tool calls, prefix reuse, `/v1/sluice/experts*`, embedded web console under `src/server/web/`), its stand-in engine, its tests, the soak script and its fuzz targets; the real engine (`bridge/engine_real.c`, `bridge/gpu_sysfs.c`) joins behind `src/server/engine.h` in the program `sluice-server` (`bridge/server_main.c`). |
| Agent | [docs/dev/agent.md](docs/dev/agent.md) | src/agent/: `sluice-agent`, the coding agent that talks to `sluice-server`: client, screen, tools and approvals, sessions, prompts, the task set, and what it reuses from the engine (`tools.c`, `term.c`, `profile.c`). |
| Fuzzing | [docs/dev/fuzzing.md](docs/dev/fuzzing.md) | the fuzz targets (the engine parsers, the server, the agent's input handling), the replay tests with their reach check, corpora and `set_shares.py`, the findings and the tests that guard their fixes (`bpe_merge_diff`, `gguf_refusals`). |
| Testing | [docs/dev/testing.md](docs/dev/testing.md) | tests: what the kernel and model tests guard, test hooks and switches, reference tools, mutation tooling, capped scopes. |
| Tools | [docs/dev/tools.md](docs/dev/tools.md) | measurement tools: bench.py, sim_cache.py, memhog.py, bench_sustained.py, the power-sweep scripts. |
| NPU Phase 0 | [docs/dev/npu-phase0.md](docs/dev/npu-phase0.md) | Lunar Lake Intel NPU 4 Go/No-Go evaluation (direct `ZE_extension_graph`, zero-copy, prefill contention **NO-GO**, `mmproj` vision **GO** + architecture plan). |
| Runbook | [docs/runbook/README.md](docs/runbook/README.md) | operator procedures, one page per topic (including [options.md](docs/runbook/options.md) for all CLI flags and [download.md](docs/runbook/download.md) for `sluice-download`). |
| Qwen4 test | [docs/runbook/test.md](docs/runbook/test.md) | the user's test of the server and the agent on the laptop GPU: files, start commands, expected speeds, what to do after a fault. |
| Models | [docs/models/README.md](docs/models/README.md) | the supported and planned models, one page per supported model. |
| Overview | [docs/overview.md](docs/overview.md) | how a prompt flows through the program, with a diagram. |
| Glossary | [docs/glossary.md](docs/glossary.md) | the words that the documentation uses. |
| Results | [docs/results.md](docs/results.md) | the numbers that hold today, with their conditions. |
| History | [docs/history/](docs/history/) | the plans and measurements of finished phases, by month and phase. |
| README | [README.md](README.md) | what sluice is, performance and llama.cpp comparison, requirements, build, first run, roadmap, and documentation index. |
| Changelog | [CHANGELOG.md](CHANGELOG.md) | what each version contains, what was tested and the known limits; a new version needs its heading there ([The version](docs/dev/build.md#the-version)). |
