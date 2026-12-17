# Plan

This page states what sluice is for and the decisions that are still in force. The plans of the finished phases are in [history](history/).

## Goal

sluice runs `Qwen3.6-35B-A3B` (a GGUF file), and since 2026-12 also `Qwen4-35B-A3B` ([models](models/README.md)), on one laptop with 32 GiB of RAM. The integrated GPU does the arithmetic. The routed experts stay on the NVMe drive and move through a cache in RAM. The goals are speed in prompt processing and in generation, a small and steady memory footprint, and stability on a computer that you also use as a desktop.

## Decisions in force

Do not change these without asking the owner of the project.

- The program is written in C, with SYCL kernels for the GPU. llama.cpp is a test reference and a source for the math. The program never links it.
- The GPU is the default. `--cpu` is the fallback.
- The KV cache and the recurrent state stay in RAM. They are never streamed from the drive, because that would turn reads into constant writes.
- The MTP head (drafting) is resident in memory (about 0.4 GiB, locked).
- The model-specific values (chat template pieces, stop tokens, sampling defaults) are in a profile file, not in the code. See [profiles](dev/profiles.md).
- Results are not bit-exact against llama.cpp. The reference test measures the noise floor in every run. Do not change the thresholds of `tests/compare_logits.py` to get a pass. See [testing](dev/testing.md).

## Working rules

- Finish one step at a time. A step is done when its checks pass and you have seen their output.
- A new function gets a test. A bug fix gets a test that fails before the fix.
- Run `ctest` in the build directory after each step. A change to a kernel must also pass `sycl_kernels` and `sycl_gpu`.
- Write every file that a step produces inside the repository.
- Do not install system packages. The operating system is image-based.
- When a step changes a headline number, update the Performance table in the [README](../README.md) and [results](results.md).
- When a step changes a flag, a message or a setting, update the [runbook](runbook/README.md).

## Measurement rules

- Run each setting at least 3 times. Report the median and the range. Alternate the settings instead of running one block after the other.
- Before a timing run, make sure that the machine is on AC power and that the load average is below 2. Record the load, the power limits and the commit.
- Say whether a run was cold or warm. A new process always starts with an empty expert cache. The page cache can be warm or cold.
- Run each model test in its own capped scope, with the memory watchdog `tools/memwatch.py` next to it, and under the lock `build/model-run.lock`. See [tests and benchmarks](runbook/tests.md).

## Out of scope for now

Vision, the NPU, and several sequences at once.

A server with an OpenAI-style API was on this list. That entry is superseded (2026-12): `sluice-server` ([server](dev/server.md)) and the coding agent `sluice-agent` ([agent](dev/agent.md)) exist. The server holds one conversation and runs one generation at a time, and uses the code of the model (`model.h`), which does not depend on the command line.

## Next models

Other models are listed in [models](models/README.md) with their status.
