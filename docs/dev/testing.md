# Testing

What the tests guard, the test hooks and switches in the code, the reference tools, the ctest list, and how to run suites and mutations safely. The operator's step-by-step for running them is [../runbook.md](../runbook.md) section 8; measurement tooling itself is in [tools.md](tools.md); the harness switches of the kernel tests are also named in [sycl-kernels.md](sycl-kernels.md), [sycl-attention.md](sycl-attention.md) and [sycl-misc.md](sycl-misc.md).

## Test hooks and guards in the kernel and model tests

Multi-input kernels (`dot4_*`, `*_x8`) must match the single-input ones exactly: `tests/test_kernels.c` checks this.

`gpu_sycl_layer0_prefetch_first` (gpu_sycl_test.h) tells a test that layer 0's reads were queued before the CPU's first wait: they are queued after layer 0's part A is enqueued (record_a, gpu_sycl.cpp:578, then the pump :593; the pump `gpu_prefetch_pump` is defined at :384), not before it; moving the pump was not done (160 MB of reads against a 17-22 ms part A, the pump costs ~2.5 ms of GPU start), and T12 passes at HEAD and guards only against the pump moving after the first wait.

sycl_gpu T11 pins the exact slots of the three caches at 600-16384 MiB.

`tests/test_sycl_mem.cpp` (ctest `sycl_mem`, skips with 77 without a GPU).

The cumulative import counter `sy_total_imports` and test T15 guard the no-import rule of gpu-backend.md; the context-edge cases of the draft loop are in tests/test_cli.sh.

ctest `sycl_gpu` (tests/test_sycl_gpu.cpp) and `reference_gpu` (tests/verify_reference.sh detects a SYCL build) test gpu_sycl.cpp.

Tests: `profile` (parser and layers, no model), `sampler_penalty`, `presets` (CLI, model).

Hook `SLUICE_TEST_INTERRUPT_PREFILL=K[:last]`.

Test-only switches `SLUICE_TEST_INTERRUPT_AFTER` and `SLUICE_TEST_DUMP_HISTORY`; tests `tests/test_interactive.sh` and `tests/pty_drive.py` (it has a small terminal emulator, `Screen`, to read what the editor drew).

## Reference tools

`tools/ref_dump.cpp` and `tools/ref_mtp.cpp`: run llama.cpp and dump results in the same format as `sluice --dump-*` and `--dump-mtp`.

`reference/`: llama.cpp checkout for tests and for reading the math. It is never linked into sluice.

To debug a divergence, use `tools/layer_diff.py` to find the first layer that differs, then compare that layer's tensors by the names in llama.cpp's `cb()` calls.

## The ctest list

The list, copied from [../runbook.md](../runbook.md) section 8 step 6; the
operator steps, the fast no-model run and the peak-RSS numbers stay there.
The counts assume `-DSLUICE_TEST_MODEL` is set (section 8 step 3): without
it a build registers only the no-model tests plus, in a SYCL build,
`cmake_config`, `gpu_present` and `sycl_mem`. The copied text carries fact
fixes checked against the CMakeLists.txt registration lines.

The model tests are `io_probe`, `reference` (CPU), `reference_gpu`, `rollback` (rollback, per-row output and state save/load), `prompt_cache`, `cli`, `interactive` (`-i`, piped and under a pseudo-terminal; needs `python3`; `HEAD_SLUICE=<older binary>` with `HEAD_PROFILE_DIR=<its profiles dir>` adds the byte comparison of the one-shot runs with that binary, which must be the same kind of build (SYCL or CPU-only) as the one under test, because the CPU and GPU paths do not give identical bits; the test-only switches `SLUICE_TEST_INTERRUPT_AFTER=N`, which acts as Ctrl-C after N generated tokens of the first reply, `SLUICE_TEST_INTERRUPT_PREFILL=K[:last]`, which acts as Ctrl-C after the first batch (or with `:last` after the last batch) of the K-th turn tried, so the turn is dropped, and `SLUICE_TEST_DUMP_HISTORY=FILE`, which writes the token ids of the context when `-i` ends, are described in runbook section 13), `draft62`, `draft_limit`, `presets`, `install_profiles`, `sycl_kernels` and `sycl_gpu`. The suite has 23 tests in a SYCL build (`profile`, `sampler_penalty`, `presets` and `install_profiles` also run; the list that follows names the main ones): `names`, `cmake_config`, `gpu_present`, `expert_cache`, `sampler`, `governor`, `kernels`, `io_probe`, `reference`, `reference_gpu`, `rollback`, `prompt_cache`, `cli`, `interactive`, `draft_limit` (`model_load` itself refuses `draft_max` above 62), `draft62` (`--draft-max` 63 is refused, `--draft-max` 62 reaches a 63-row verify and equals the no-draft output), `sycl_mem`, `sycl_kernels` and `sycl_gpu` (the last three need the SYCL build; `sycl_kernels` and `sycl_gpu` need the model). A CPU-only build (`-DSLUICE_SYCL=OFF`) has 18: the same without `cmake_config`, `gpu_present` (not registered), `sycl_mem`, `sycl_kernels` and `sycl_gpu`; its `reference_gpu` skips (exit 77).

## Mutation tooling and capped scopes

The mutation scripts (each named in its area's document: `tools/sycl/y3a_mutate.py`, `y3b_mutate.py`, `y5b_mutate.py`, `y5d_mutate.py`) run deliberate wrong-kernel builds and check the tests catch them. Run tests and mutations that start from inside another application in their own capped scope, one model test at a time — the rule with the exact `systemd-run` scope command stays in [../../AGENTS.md](../../AGENTS.md); the procedure is [../runbook.md](../runbook.md) section 8. A mutated build that removes a memory limit can otherwise lock tens of GiB (round 8: `--draft-max 1000` without its cap locked 30 GB and the kernel killed the application's scope).
