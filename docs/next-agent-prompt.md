Run Phase 9, the iGPU trial, from `docs/plan.md` in this repository. It is the only remaining phase.

Read `AGENTS.md`, `README.md`, the "Phase 9" and "Measurement rules" sections of `docs/plan.md`, and the "Phase 5", "Phase 7", "Phase 9" and "Final comparison" sections of `docs/results.md` first. Phases 0-8 are committed on `main`.

## Decisions the user already made

- **The trial goes ahead.** Use podman if a tool is missing. This answers the plan's question about a shader compiler: `glslc`, `glslangValidator` and `spirv-as` are not on the host, so build shaders in a container. Do not install anything on the host, and do not take files out of container image layers by hand.
- **No full re-measurement.** Do not rerun the final comparison, context sweep, MTP table or 2-hour sustained run from Phases 7 and 8. Phase 9's own measurements are still required.
- **No repacked model file for now.** Do not create it.
- Do not reopen anything else under "Decisions already made" in the plan without asking.

## State of the work

- The candidate is the attention KV scan. It is the largest cost past about 8K cells: 118 ms per token at 32K and 427 ms at 128K, power-limited. Confirm this choice in `docs/results.md`, and say why if you change it.
- No recommended context was settled. Use 32,768, the engine's default, as "the recommended context", and also report 8K and 128K if they cost little to add.
- The CPU scan to compare with is `attn_token_task` and `attn_scan_parallel` in `src/model.c`, with `dot_f16_f32_x8`, `softmax_cells_x8` and `mad_f16_x8` in `src/quant.c`. The KV is stored as F16: keys `[head][cell][head_dim]`, values `[head][slice][cell][32]`. Eight query heads share each of the 2 KV heads. See `kv_key` and `kv_value`.
- The softmax uses libm `expf` on the CPU because the polynomial failed the reference test. A GPU `exp` will differ, so a GPU result must be judged by the reference test if it ever reaches the engine, not assumed equal. Never change the thresholds in `tests/compare_logits.py`.
- The host has the Vulkan loader, headers, `vulkaninfo` and the Mesa driver for "Intel(R) Graphics (LNL)", Vulkan 1.4. llvmpipe is also listed, so select the integrated GPU explicitly and record which device ran.
- podman 5.8.9 works. No image with a shader compiler is known to be present, so you may need to pull or build one. Mount only the shader source directory, write the `.spv` into the repository, and record the image and the exact command in `docs/results.md`. Keep the `.spv` in `tools/` with its source, so the trial runs without podman.

## What to deliver

Follow Phase 9 steps 1-4 and its go/no-go. In short:

1. A standalone test in `tools/`, not in the engine, using real KV tensors and queries. Export them from a real decode, and keep large files under `build/`.
2. Results compared with the CPU version within float rounding. Record the largest difference.
3. Whether zero-copy shared memory works with this driver.
4. The operation measured alone, then with the CPU running real inference at the same time, under the Measurement rules: at least 3 alternated rounds, median and range, with load and temperature recorded. Include a sustained run of at least 15 minutes.
5. An estimate of whole-system generation and prefill speed from the concurrent measurement, stated as an estimate.

Integrate only if generation or prefill gets at least 25% faster at the recommended context, with no loss in the other, and sustained speed holds. Then follow the plan's "If it passes" list. Otherwise leave the test in `tools/`, record the numbers, and stop. This is a time-limited trial, not a port.

Append commands, numbers and failures to `docs/results.md`, update the Phase 9 row of open items and `README.md` if the result changes them, and commit with a short message. Do not push.

## Things that will bite you

- **Power.** The laptop ran out of charge during the last long run, after charging at only 1.7 W with the battery at 0%. Before any long run, read `/sys/class/power_supply/BAT0/{capacity,status,power_now}` and core frequencies. Earlier absolute numbers were measured with cores near 2.2 GHz, so compare only with runs you make yourself, alternated. If the battery is critical or charging only weakly, stop and tell the user rather than running for long. Commit before long runs.
- **Other load.** The machine is a live desktop, and the user runs other agents and test suites. Record load, and do not touch other processes.
- **`pkill -f`** can match your own shell if the pattern appears in your command line. Use exact PIDs.
- **Prompts.** If a command waits on a permission prompt, stop and tell the user.
- **Rootless podman and the GPU.** Run the GPU test on the host. Use the container only to compile shaders.

## Tests

`ctest --test-dir build` must pass, and it includes the reference test when configured with `-DENGINE_TEST_MODEL=$PWD/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`. Run `tools/build_reference.sh` first if `build/ref_dump` or `build/ref_mtp` is missing. A standalone tool needs its own check of GPU against CPU results. Report the actual output, and never describe a test as passing unless you saw it pass.

Finish by stating plainly whether the go/no-go passed, with the numbers, and what was left undone.
