Run Phase 10, GPU prefill and expert streaming, from `docs/plan.md` in this repository.

Read `AGENTS.md`, `README.md`, the "Measurement rules", "Working rules" and "Phase 10" sections of `docs/plan.md`, and the "GPU backend", "User decision: GPU by default" and "Prompt batch 2048 by default" sections of `docs/results.md` first. Everything up to them is committed on `main`.

## Decisions the user already made

- The GPU backend is the default. `--cpu` is the fallback. `-b 2048` is the default prompt batch. The target context is 131,072.
- Speed is the priority. Overlapping NVMe reads with GPU work is the approach to take for expert streaming (plan Step 2, the user's choice). The user also agreed to Steps 3-6.
- No repacked model file. Ask before a nodatacow copy of the model, before any system setting change (`max_sectors_kb`, mount options, `chattr`), and before installing anything. Use podman for tools, as for the shader compiler.
- No full re-measurement of earlier phases. Measure each step of Phase 10.

## How the GPU backend works, briefly

- `src/gpu.c` records each decode as two submissions per layer. Part A runs norm, attention or DeltaNet, the post norm, routing and the shared expert, and ends by signalling a timeline semaphore. The CPU then polls it, reads the routed ids, calls `ec_acquire` (which reads misses from NVMe), and writes slot addresses, member lists and indirect dispatch sizes. It signals back, and part B runs the routed experts and the residual. The previous layer's pins are released at the next handoff.
- Weights (one page-aligned region, `m->res`), KV, recurrent state and expert cache memory are imported with `VK_EXT_external_memory_host`, so both paths share all state. Expert cache memory is imported in 64 MiB pieces on first use (`cache_addr`).
- Shaders are in `src/shaders/`, each naming the CPU code it follows. Rebuild with `src/shaders/build.sh` (podman, Alpine 3.22 glslang), commit the `.spv` files, and CMake embeds them.

## Things that will bite you

- **Exactness.** GPU input quantization must equal the CPU's bit for bit. `tests/test_gpu.c` (ctest `gpu_kernels`) checks every matrix kernel. Vulkan's division, and even its float64 division, is not correctly rounded, so quantization scales use `div_exact`. A build with a one-ulp scale error once passed the reference test by luck. Never change `tests/compare_logits.py`.
- **GPU clock.** Short kernel timings are wrong until the clock rises. `GPU_CHECK_TIME=1` times only the last of 6 submissions. `ENGINE_GPU_PROFILE=1` puts a timestamp after every dispatch, which serializes them, so its totals run a little high.
- **Subgroups.** Matrix kernels require subgroups of exactly 16 (`MM_TPR`, `TPR`). 32 was 8-25% slower.
- **Memory.** Other programs use up to 11 GiB on this desktop, and the governor then shrinks the cache to its 1.25 GiB minimum. Record the governor's lowest cache with every prefill number, and also measure with a fixed `--cache-mib`.
- **Power.** Before long runs, check `/sys/class/power_supply/ADP1/online` and `BAT0/{capacity,status}`. The battery stops charging at 80-90%, which is normal. Stop and tell the user if it is draining.
- **Other load.** Record load and temperature, alternate settings, and do not touch other processes. `pkill -f` can match your own shell, so use exact PIDs.
- **Prompts.** If a command waits on a permission prompt, stop and tell the user.

## Tests

`ctest --test-dir build` must pass: 12 tests, including `reference` (CPU), `reference_gpu` and `gpu_kernels`. Configure with `-DENGINE_TEST_MODEL=$PWD/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`. Run `tools/build_reference.sh` first if `build/ref_dump` or `build/ref_mtp` is missing. Every step that changes data movement must also show identical output, byte for byte, against the commit before it, for a long prompt. Report actual output, and never describe a test as passing unless you saw it pass.

Append commands, numbers and failures to `docs/results.md`, keep `README.md` and `AGENTS.md` in step with structural changes, and commit each step with a short message. Do not push. Finish by stating which steps were kept, with numbers, and what was left undone.
