# Intel NPU 4 Phase 0 Benchmark (`tools/npu/`)

Standalone, opt-in benchmark tool for evaluating Lunar Lake Intel NPU 4 (AI Boost) alongside the Arc 140V iGPU via Level Zero `ZE_extension_graph` (`ZE_GRAPH_FORMAT_NGRAPH_LITE`) and `ZE_extension_external_memmap_sysmem` — zero OpenVINO runtime dependency.

## Files

- `ze_graph_ext_min.h`: minimal vendored definitions from `intel/level-zero-npu-extensions` (MIT license; ABI v1.0..v1.20 verified against `intel-level-zero-npu 1.39.1`).
- `ov_ir_builder.hpp`: zero-dependency OpenVINO IR v11 XML + weights BIN + `NGRAPH_LITE` builder for `scale_add`, `MatMul` (`FP16`, `W8`, `W4`, `W8A8`), SwiGLU MLP, and static ViT/SigLIP stacks, plus CPU FP32 reference helpers.
- `npu_ctx.hpp` / `npu_ctx.cpp`: device discovery by `ze_device_type_t` (`ZE_DEVICE_TYPE_VPU`), turbo command queue (`ZE_extension_command_queue_npu`), shared anonymous `mmap` zero-copy wrapper (cleanup order: `zeMemFree(npu)` -> `zeMemFree(gpu)` -> `munmap`), native blob serialization/cache, and non-root sysfs + `/proc/stat` telemetry polling.
- `npu_bench.cpp`: CLI driver comparing NPU 4 against `sluice`'s Arc 140V SYCL kernels (`sk_mm`, `sk_xe2_mm`, `sk_ew`).

## Build

Gated behind `-DSLUICE_NPU=OFF` (default `OFF`, leaving normal `sluice` builds unchanged; requires `-DSLUICE_SYCL=ON`):

```sh
cmake -S . -B build-npu -DSLUICE_NPU=ON
cmake --build build-npu --target npu_bench -j4
```

## Run

Run GPU/NPU suites inside a capped systemd scope:

```sh
systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 timeout 3600 \
    build-npu/npu_bench --info
systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 timeout 3600 \
    build-npu/npu_bench --all --cache-dir build-npu/cache
```

Key flags: `--info`, `--zero-copy`, `--prefill`, `--contention`, `--vision`, `--all`, `--turbo`, `--hint latency|throughput|none`, `--shexp-prec fp16|w8|w4|w8a8`, `--rounds N`, `--duration S`, `--vision-chunk K`, `--cache-dir DIR`.

Note: `zeInit(0)` must run before SYCL initializes Level Zero; otherwise `ZE_DEVICE_TYPE_VPU` is hidden from `zeDriverGet()`. `npu_bench` handles this automatically at the start of `main()`.
