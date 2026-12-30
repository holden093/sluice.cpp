# Plan

This page states what sluice is for, the engineering decisions in force, and what is currently on the roadmap. Plans of finished phases are archived in [history](history/).

## Goal

sluice runs `Qwen4-35B-A3B` and experimental `NemoChonk Nano 95B-A7B Preview` ([models](models/README.md)) on one 32 GiB Intel Lunar Lake Linux laptop. The integrated Arc 140V GPU runs the math through SYCL and Level Zero. Routed experts stay on the NVMe SSD and stream through a locked RAM cache. The goals are high prompt and generation speed, predictable memory use, and stability while sharing the laptop with a desktop.

`sluice-server` (an OpenAI- and Anthropic-compatible single-conversation HTTP server) bridges the server core to the model core (`model.h`). `sluice-agent` (a sandboxed terminal coding agent) talks to `sluice-server` over HTTP.

## Decisions in force

Do not change these without asking the project owner:

- sluice is written in C with SYCL C++ kernels for the GPU. llama.cpp is a numerical test reference and a source for lookup tables, never linked into sluice.
- The integrated GPU is the default; `--cpu` is the fallback.
- The KV cache and recurrent state always stay in RAM. Never stream them to SSD.
- The MTP draft head stays resident in RAM (about 0.4 to 0.5 GiB locked, depending on the model file).
- Model-specific template pieces, stop tokens, and sampling defaults live in `.profile` files, never hardcoded in `main.c` or `tokenizer.c` ([profiles](dev/profiles.md)).
- Results are not bit-exact against llama.cpp. Reference tests measure the float rounding noise floor on every run. Never loosen `tests/compare_logits.py` thresholds just to pass ([testing](dev/testing.md)).

## Working rules

- Finish one small, reviewable step at a time.
- Add a test for every new function and a regression test that fails before every bug fix.
- Run `ctest` after each step. GPU kernel changes must pass `sycl_kernels`, `sycl_gpu`, and the Tier 1 GPU checks.
- Keep generated files inside the repository or build directory.
- Update [README.md](../README.md), [results.md](results.md), and the [runbook](runbook/README.md) in the same step whenever behavior, flags, messages, or headline numbers change.

## Measurement rules

- Run each setting at least 3 times in alternating order and report median and range.
- Run timing benchmarks on AC power with 1-minute load average below 2.5 at start, recording load, power limits, and commit hash.
- Always state whether the expert cache and OS page cache were cold or warm.
- Run model tests inside capped systemd scopes (`MemoryMax=20G` for Qwen4 and reference runs, `16G` for others) under `build/model-run.lock` ([tests and benchmarks](runbook/tests.md)).

## Current roadmap

- KV cache quantization, to save memory at very long context and, on Qwen3.6, to cut memory traffic during generation.
- Faster prefill for Qwen4 sparse attention (QSA).
- Investigating the rare GPU fault on DASLab's `IQ3_XXS` file.
- Longer real-world runs on `sluice-server` and `sluice-agent`.

## Out of scope for now

Vision encoders, the NPU, multi-GPU setups, and serving multiple concurrent conversations at once.

## Next models

Other models and their status are listed in [models](models/README.md).
