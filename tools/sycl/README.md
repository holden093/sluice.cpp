# tools/sycl: Phase 10 SY1, SYCL trial

Standalone trials of Intel's SYCL (`joint_matrix`) against the engine's Vulkan cooperative-matrix path. Nothing here
is linked into the engine and no engine file changes. The compiler lives only in a container
(`docker.io/intel/oneapi-basekit:latest`), run rootless with `--device /dev/dri --group-add keep-groups`.
Results: `docs/results.md`, "Phase 10 SY1: SYCL trial". Raw logs: `docs/roadmap/phase10-evidence/SY1/round-1/`.

- `build.sh <src.cpp> <out> [flags]` and `run.sh <binary> [args]`: compile and run inside the container; the
  repository is mounted at its own path, outputs go to `build/sycl/`.
- `bench.cpp`: memory bandwidth (1 GiB read-sum, copy) and the int8 GEMM with `joint_matrix`, with the supported
  matrix combinations printed first. `bench` runs `all`, `bw` or `gemm`.
- `dnnl_int8.cpp`: the same int8 GEMM through oneDNN (build with `-ldnnl`). Prints the event median of 5 single calls, then
  three back-to-back measurements (20 executes on one in-order stream, one wait, wall clock per call), each with the conditions line.
- `vk_gemm.comp`, `vk_gemm.c`, `vk_gemm_build.sh`: the same raw int8 GEMM in Vulkan (cooperative matrix s8
  8x16x32, subgroup 16). `vk_gemm_build.sh` compiles the shaders in a container; build the host program with
  `gcc -O2 -o build/sycl/vk_gemm tools/sycl/vk_gemm.c -l:libvulkan.so.1`, run `build/sycl/vk_gemm <size> <config>...`
  (configs such as `4x2_2x4`) from the repository root; each configuration's median is followed by the load average and
  package temperature. `bench sel <size> <config>...` runs only the named `joint_matrix` configurations.
- `q8.cpp`: the Q8_0 batch matrix product as `mx.comp` does it (34-byte blocks, per-sub-block exact scaling), on
  the weights of `blk.0.attn_qkv.weight`. `gguf_tensor.py` prints the tensor's file offset (977442592, Q8_0, 2048 x 8192); the 8192 x 2176 bytes at that
  offset were copied to `build/sycl/qkv_q8_0.bin` (`tail -c +$((977442592+1)) models/<gguf> | head -c 17825792`).
  `q8 <weights.bin> <n>`.
- `gemm_rounds.sh <evidence dir>`: round 2, three rounds alternating oneDNN, `joint_matrix` and Vulkan GEMMs at 4096 and 2048.
- `compare.sh <evidence dir>`: alternates the engine's `test_gpu` timing with the SYCL kernel, three rounds.

Timings are the median of 5 runs after 3 warm-ups, from SYCL event profiling or Vulkan timestamp queries.
