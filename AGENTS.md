# sluice: project notes

## Project

sluice (sluice.cpp) is a custom C inference program for Qwen3.6-35B-A3B GGUF (arch `qwen35moe`) on one machine: Core Ultra 7 258V (4P+4E, no SMT), 32 GiB LPDDR5X, PCIe 4 NVMe. It runs on the integrated GPU by default, or on the CPU with `--cpu`, and streams routed experts from NVMe. It also runs Qwen4-35B-A3B (arch `qwen4exp`): on the GPU by default (the Unsloth UD-IQ4_XS, antirez and DASLab IQ3 files), with drafting at depth 1, long prompts on the sparse path past 2,051 tokens and `sluice-server`; `--cpu` runs every supported file (the Q8_0 and Q8_K_XL files are CPU only). The [supported files](docs/models/supported-files.md) are pinned by checksum.

## Workflow

Work follows `docs/plan.md` and, where it exists in the checkout, the untracked roadmap `docs/roadmap/` (the lead's plans `merge-plan.md`, `qwen4-plan.md` and `backlog-plan.md`, the handover note `HANDOVER.md`, which a new lead session reads first, and the evidence under `docs/roadmap/epic-evidence/`). Current results go in `docs/results.md`. The operator runbook is `docs/runbook/` (its index is `docs/runbook/README.md`, its row is in the Layout table below). Update it with any change to flags, messages or settings. When a step changes a headline number, update the README Performance table and `docs/results.md`. The plans and measurements of finished phases are in `docs/history/`: do not rewrite them.

Keep steps short: one reviewable change each. Split a step before it grows.

**Roles.** A lead plans and writes the briefs. Executors implement one brief each and do not commit. A fresh reviewer checks each step and, on PASS, commits it on a side branch or worktree. The user runs the merges, the fast-forwards and the pushes. Agents use no `sudo` and never push.

**The remote CPU machine `carl`** (`ssh kevin@carl`, the checkout is `/home/kevin/GIT/sluice`) has no Level Zero GPU. It is for CPU-only work and for drafting code ahead of the laptop: tests run under Intel SDE (it lacks AVX-VNNI-INT8), and SYCL kernel code is compiled and checked on the OpenCL CPU device. What carl builds is unverified on the GPU until the laptop runs it.

**HARD RULE: no stale text.** A change can alter behaviour, flags, messages, settings, numbers, supported files, structure or names. The same step then updates every affected document, reference and text: README, `docs/runbook/`, `docs/dev/`, `docs/models/`, `docs/results.md`, `docs/glossary.md`, `docs/overview.md`, this file, the help text and the messages. A step that leaves any of them stale is not done. A reviewer reports a stale document as a medium (blocking) finding.

## Verification rules

Run `ctest` in the build directory. With `-DSLUICE_TEST_MODEL=<gguf>`, it also runs `tests/verify_reference.sh`.

`doc_links` and `doc_flags` (no model) check that every link and anchor of the tracked Markdown files resolves and that `docs/runbook/` names every `--help` option of `sluice`, `sluice-server` and `sluice-agent` (the last by `agent_runbook_flags`; `agent_doc_flags` checks the same options and the settings against `docs/dev/agent.md`; and `docs/runbook/settings.md` every config key): a new flag needs its runbook line.

Do not expect bit-exact results or tighten the thresholds in `tests/compare_logits.py` without new evidence. Float noise near 1e-7 flips 8-bit quantization rounding, and that grows through the layers. llama.cpp disagrees with itself by the same amount between its tiled and non-tiled kernels. The test measures that noise floor on every run.

`ctest -R layering` keeps the layers apart (the engine knows no server or agent, the server no agent or engine, nothing under `src/` the adapter in `bridge/`, which may include the engine and the server core; docs/dev/testing.md). A change to the GGUF reader, the profile parser or the tokenizer must also pass the fuzz replays (`fuzz_replay_*`), `gguf_refusals` and `bpe_merge_diff`; a new regress input of the GGUF needs its line in `tests/test_gguf_refusals.c`. They need no model and no AVX-VNNI-INT8 ([fuzzing](docs/dev/fuzzing.md)).

Any kernel rewrite must pass the reference test (at the full gate, see the tiers below, and whenever the step changes a limit), and a GPU kernel change must also pass `sycl_kernels` and `sycl_gpu` (they compare every SYCL kernel, the quantization of the inputs and the whole forward pass with the CPU's on real weights) and, for Qwen4, the quick GPU checks of tier 1. Quantized inputs must equal the CPU's exactly: device division and sqrt are not correctly rounded by default, so the SYCL build uses `-foffload-fp32-prec-div/-sqrt` and `-fp-model=precise`.

For Qwen4, follow [Qwen4 reference](docs/dev/testing.md#qwen4-reference-noise-floor-and-thresholds): compare layer by layer up to layer 15, give the whole noise set, and obey rule 5. Before any limit change, compare the tensors of the first failing layer and write the evidence down.

**Verification tiers** (user decision 2026-12-11; the exact ctest names of each tier are in [docs/dev/testing.md](docs/dev/testing.md#verification-tiers)):

1. **Every step and every review round (executor and reviewer):** the tiny model (`q4_tiny`: the oracle and the llama.cpp layer check), the step's own tests and mutants, the model-free CPU `ctest` of the full build and the `ctest` of the core-only build, where the server's tests live (on the laptop natively, on carl under SDE), and for a GPU step the quick real-model GPU checks (the forward-pass and R-checks and the layer checks, which take minutes).
2. **No full-size CPU model runs per step:** no per-step golden prompts, no CPU reference tests, no full CPU-only `ctest` with model tests. A change of shared C code is checked on the tiny model on the CPU plus the model-free suites.
3. **One full gate** just before the user's test (after the long-prompt step, before M3), and one at the end of each epic: the reference tests against llama.cpp on the real files (GPU and CPU, short and long), the golden prompts, the 8K and 20K long prompts, the full CPU-only `ctest` with models and the full SYCL `ctest`. Every step stays a separate commit, so a failure of the gate is bisected to its step.
4. **Speed steps keep their real-model timing runs** (with the timing rules of docs/dev/testing.md).

The reference test rules, rule 5 and the thresholds above are unchanged by the tiers: they apply wherever a reference test is run.

## Constraints

- Chat template pieces, the thinking switch, stop-token names and sampling defaults live in `profiles/qwen35moe.profile`, not in code: **no Qwen values in main.c or tokenizer.c**; the `qwen35moe` GGUF keys and tensor names live in the architecture descriptor `src/arch_qwen35moe.c`, not in model.c, and the qwen35 splitting rules live in `src/pretok_qwen35.c`, not in tokenizer.c; Qwen4 follows the same rule with `profiles/qwen4exp.profile`, the descriptor `src/arch_qwen4exp.c`, `src/pretok_qwen4.c` and the modules `src/model_qwen4.c` (forward pass), `src/model_ple.c` (n-gram layer), `src/model_idx.c` and `src/model_topk.c` (sparse attention); drafting (the MTP head) is the optional `draft` ops of the descriptor, and `--draft-max > 0` is refused for a model without them ([model core](docs/dev/model.md), Adding an architecture).
- **Power sweep** (`tools/sycl/sweep_power.sh`, `sweep_restore.sh`; the operator starts them, root only through the user's `sudo`): Agents never run these with sudo and never write `/sys`; they may run `--dry-run`, `sweep_selftest.sh` (fake trees under `build/`) and the non-root `sweep_cell.py` / `sweep_summary.py`.
- The build uses `-march=${SLUICE_MARCH}`, default `native` ([build](docs/dev/build.md#the-cpu-target-sluice_march); another target is for tests under an emulator, and `lunarlake` is that of [the package](docs/dev/build.md#the-package)). AVX2, FMA, F16C and AVX-VNNI-INT8 are required. `cpu_check` (`src/cpu_check.c`, the first statement of each `main`) ends a program with one line and status 7 on a CPU that lacks what the program was compiled for ([the check](docs/dev/build.md#the-cpu-check-at-the-start)); without AVX, `sluice` and `sluice-server` of the default build end with an illegal instruction before it. `src/cpu_check.c` is compiled with `-march=x86-64` (`cmake/cpu_check.cmake`) and must stay free of the high `-march`: it calls no other function of the tree.
- A new installed file (`install(...)` in CMake) needs its line in `tools/package_files.txt`, the one list of what the tarball of `tools/package.sh` holds ([the package](docs/dev/build.md#the-package)); the test `package` fails without it.
- The versions that `tools/setup.sh` installs stand in one block at its top. They change together with the lists `tests/data/setup_build.txt` and `tests/data/setup_runtime.txt` (by hand), the manual commands in `docs/runbook/setup.md`, the versions in `docs/dev/build.md`, `tools/package.sh` and `Containerfile` ([the setup script](docs/dev/build.md#the-setup-script)); the test `setup` compares all but `docs/dev/build.md`.
- `src/tables.c` is generated by `tools/gen_tables.py`. Do not edit.
- `vec_sigmoid` and the attention softmax use libm `expf` on purpose. The polynomial failed the reference test in both. On the GPU, `exp_acc` stands in for `expf` and `exp_poly` for the polynomial.
- The GPU path (the default build) needs the Intel oneAPI DPC++ compiler (`icpx`, with its runtime and UMF), the Level Zero loader and a Level Zero GPU (Lunar Lake; the device code is built ahead of time for `SLUICE_SYCL_TARGET`, `intel_gpu_lnl_m`); after an update of `ocloc`, `libigc` or the compiler in place, build again: a plain rebuild compiles the GPU kernels again; after a oneAPI installed into a new directory, use a new build directory: the old one can keep the old compiler; in both cases then compare the kernels with those of the build before with `tools/sycl/kernel_compare.py OLD NEW` ([the device compile](docs/dev/build.md#the-device-compile)), because the tests can pass with changed kernels. Without oneAPI, build CPU-only with `-DSLUICE_SYCL=OFF`.
- Settings are read as `SLUICE_*` (the old prefix is gone, no fallback). Tests: `names` fails if a tracked file (outside the allow-list of `tests/check_names.sh`: `docs/history/**`, LICENSE, the script itself and the untracked roadmap working-notes tree (the author's evidence directory, not published)) names the old binary path, the old setting prefix or the removed GPU API (`tests/test_sycl_kernels.cpp`, which keeps the shader-math oracle, may name the removed GPU API anywhere in the file, but not the old binary path or prefix), or an identifier of the removed oneMKL parts (in `tests/test_sycl_kernels.cpp` too) outside the seven dated record lines that the script lists; `gpu_present` fails (not skips) when a SYCL build finds no Level Zero GPU unless `SLUICE_TEST_ALLOW_NO_GPU=1`, which guards the RPATH/NEEDED libumf+libhwloc mechanism; `cmake_config` checks the default selects SYCL, a missing oneAPI stops cmake, and no mkl is left in the configure output, the cache, `CMakeLists.txt` or `cmake/`; `link_classes` fails when a program's device image does not match its class in `cmake/device_link.cmake` (where every new program that links `sluicecore` is classified: device link or host link, docs/dev/build.md "The device link") or when `sluice` or `sluice-server` lacks its image.
- Run sluice tests and mutations that start from inside another application (an editor, OpenCode) in their own capped scope: `systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 timeout 3600 <cmd>`. Qwen4 runs and reference runs use `MemoryMax=20G`; the others keep 16G. Run one model at a time under `build/model-run.lock`: the runner takes the lock, and it is never nested around a helper that takes it. Each model test has its `timeout` (3600 s) inside its scope, and no wait is unbounded. Use `ctest -j1`/`-j2`; a mutated build without a memory limit can lock tens of GiB and the OOM kill must stay inside the scope. `model_load` refuses `draft_max` above `MODEL_MAX_DRAFT` (62, model.h) itself; `main.c` uses the same constant.
- The user's config file (`~/.config/sluice/config`, `docs/runbook/settings.md`) must never reach a test: every shell test sources `tests/isolate_config.sh` (an empty `XDG_CONFIG_HOME`); a new test script that runs sluice does the same. The config sits above the plain profile layers and below a chosen preset and the flags (docs/dev/profiles.md).
- Keep the KV cache in RAM. Do not stream it: that would turn reads into constant SSD writes.
- Model files are large and live outside version control.

## How it works

Everything an agent must follow without following a link is above; each area's notes live in one document, and the Layout table maps each area to its document.

## Layout

`docs/runbook/README.md`: operator runbook index (setup, running, memory, settings, tests, troubleshooting).

| Area | Document | What it covers |
|---|---|---|
| Build | [docs/dev/build.md](docs/dev/build.md) | SYCL and CPU-only builds, oneAPI discovery, RPATH, the flags the results depend on, AOT target and JIT fallback. |
| Expert cache | [docs/dev/expert-cache.md](docs/dev/expert-cache.md) | the O_DIRECT expert cache: slots, readers, prefetch and read-ahead, room rule, quota, ordering key, pages and pieces, the repack hook, the cache split. |
| SYCL kernels | [docs/dev/sycl-kernels.md](docs/dev/sycl-kernels.md) | the SYCL matrix kernels (sk_mv, sk_mm, routed experts, mv_experts, planar IQ3_S), device math rules, spills, clocks, the kernel check harness. |
| SYCL attention | [docs/dev/sycl-attention.md](docs/dev/sycl-attention.md) | sk_attn, the one flash-style dense attention kernel, split-K, its numerical rules, the check_y3b harness; the flash list-attention kernel of the long prompts. |
| SYCL misc kernels | [docs/dev/sycl-misc.md](docs/dev/sycl-misc.md) | kernels_misc.cpp: rmsnorm and fused quant, elementwise ops, conv, the DeltaNet update, rope, routing, combine; the GPU stub. |
| GPU backend | [docs/dev/gpu-backend.md](docs/dev/gpu-backend.md) | gpu_sycl.cpp: the SYCL forward pass, its per-layer flow and waits, imported memory, rollback and snapshots, the MTP draft head, timing switches. |
| Model core | [docs/dev/model.md](docs/dev/model.md) | model.c and the CPU core (and the memory governor, `governor.c` and `mem_gov.c`): parser and tokenizer, CPU quantization kernels, thread pool, forward pass and MTP head (optional draft ops), adding an architecture, governor, prompt cache, sampler, CLI and stats. |
| Profiles | [docs/dev/profiles.md](docs/dev/profiles.md) | model profiles as data: format, the setting layers and presets, search order and install; operator tables stay in `docs/runbook/settings.md`. |
| Interactive mode | [docs/dev/interactive.md](docs/dev/interactive.md) | repl.c (the retired `-i` UI and status bar, kept as a test path behind `SLUICE_TEST_REPL=1` until the server plan's E7.7), tui.c (the `--tui` full-screen UI: layout, scrolling, frames), chat.c (the turn logic, UI-neutral, with callbacks), term.c (terminal restore and its registry, signals, raw mode, keys, the line editor, pastes and files). |
| Tool calling | [docs/dev/tools-calling.md](docs/dev/tools-calling.md) | tools.c: the profile-driven call parser, the four read-only tools and their scope rules, the turn loop in chat.c, approval in the UIs. |
| Server API | [docs/dev/server-api.md](docs/dev/server-api.md) | draft until E7: the HTTP contract of `sluice-server` and `sluice-agent`, the status extensions, errors, and what to fake on `llama-server` today. |
| Real engine | [docs/dev/server.md](docs/dev/server.md#the-real-engine) | `bridge/engine_real.c`: `engine.h` on the model (the file that knows both the server and the engine, outside `src/` for the layering rules), `src/engine_open.c` (the entry shared with main.c), the message-list render in chat.c, its tests (`m2_*`). |
| Server core | [docs/dev/server.md](docs/dev/server.md) | src/server/: the engine-independent HTTP server (OpenAI and Anthropic endpoints, tool calls, prefix reuse), its stand-in engine, its tests, the soak script and its fuzz targets; the real engine (`bridge/engine_real.c`) joins behind `src/server/engine.h` in the program `sluice-server` (`bridge/server_main.c`). |
| Agent | [docs/dev/agent.md](docs/dev/agent.md) | src/agent/: `sluice-agent`, the coding agent that talks to `sluice-server`: client, screen, tools and approvals, sessions, prompts, the task set, and what it reuses from the engine (`tools.c`, `term.c`, `profile.c`). |
| Fuzzing | [docs/dev/fuzzing.md](docs/dev/fuzzing.md) | the fuzz targets (the engine parsers, the server, the agent's input handling), the replay tests with their reach check, corpora and `set_shares.py`, the findings and the tests that guard their fixes (`bpe_merge_diff`, `gguf_refusals`). |
| Testing | [docs/dev/testing.md](docs/dev/testing.md) | tests: what the kernel and model tests guard, test hooks and switches, reference tools, mutation tooling, capped scopes. |
| Tools | [docs/dev/tools.md](docs/dev/tools.md) | measurement tools: bench.py, sim_cache.py, memhog.py, bench_sustained.py, the power-sweep scripts. |
| Runbook | [docs/runbook/README.md](docs/runbook/README.md) | operator procedures, one page per topic, with the old section numbers mapped. |
| Qwen4 test | [docs/runbook/test.md](docs/runbook/test.md) | the user's test of the server and the agent on the laptop GPU: files, start commands, expected speeds, what to do after a fault. |
| Models | [docs/models/README.md](docs/models/README.md) | the supported and planned models, one page per supported model. |
| Overview | [docs/overview.md](docs/overview.md) | how a prompt flows through the program, with a diagram. |
| Glossary | [docs/glossary.md](docs/glossary.md) | the words that the documentation uses. |
| Results | [docs/results.md](docs/results.md) | the numbers that hold today, with their conditions. |
| History | [docs/history/](docs/history/) | the plans and measurements of finished phases, by month and phase. |
| README | [README.md](README.md) | what sluice is, the requirements, the build and first run, the quick start and the Documentation list. |
| Changelog | [CHANGELOG.md](CHANGELOG.md) | what each version contains, what was tested and the known limits; a new version needs its heading there ([The version](docs/dev/build.md#the-version)). |
