# Lunar Lake Intel NPU 4 Phase 0 Evaluation

**Date:** 2026-12-30  
**Hardware:** Intel Core Ultra 7 258V (Lunar Lake), Arc 140V iGPU (`0x8086:0x64a0`, `rp0_freq=1950 MHz`), Intel AI Boost NPU 4 (`0x8086:0x643e`, 6 tiles, `max=1900 MHz`, `hw_efficient_freq=950 MHz`), 32 GiB LPDDR5X, RAPL PL1 `35.0 W`.  
**Stack:** `intel-level-zero-npu 1.39.1` (driver `0x6afee0fc`, Level Zero API `1.18`), `ZE_extension_graph v1.20` (compiler `8.5`, `maxOpset=11`, ELF `1.4.0`, runtime `11.15.0`), `intel-driver-compiler-npu 1.39.1`, `intel-fw-npu 1.39.1`.  
**Tool:** `tools/npu/npu_bench` (optional build behind `-DSLUICE_NPU=ON`, default `OFF`; see [tools.md](tools.md#npu_bench-toolsnpu) and [build.md](build.md)).

## Executive Summary & Verdicts

| Candidate | Go/No-Go Criterion | Measured Result | Verdict |
|---|---|---|---|
| **Qwen4-35B-A3B prompt prefill offload** (shared expert MLP on NPU alongside GPU) | >10% sustained net wall-clock speedup at `n_ubatch=2048` | `fp16` default: **+2.89% overall / +3.19% steady**<br>`w8a8` default: **+5.79% overall / +8.63% steady** (PL1-throttled baseline; ~0% vs clean GPU `38.3 lps`)<br>`w8a8` turbo: **-2.84% overall / -3.15% steady** | **NO-GO** |
| **`mmproj` Vision Encoder on NPU 4** (static ViT/SigLIP, 24L & 27L, `D=1152`, `MLP=4304`) | Practical latency, small RSS, fast cached load, keeps GPU free | `S=576` 24L: **49.94–66.68 ms/img** (27L: **56.81–75.22 ms/img**)<br>`S=1024` 24L: **117.93–142.53 ms/img** (27L: **134.10–161.53 ms/img**)<br>Reload `0.04–0.05 ms` (+ `14–69 ms` init), RSS `425–434 MB` (`S=576`) / `977–983 MB` (`S=1024`), GPU left idle & VRAM-free | **GO** |

Do **not** invest engineering effort in NPU-assisted LLM prompt prefill on Lunar Lake: shared 35 W PL1 and LPDDR5X bandwidth erase the theoretical overlap benefit, and `NPU_TURBO` actively degrades sustained prefill throughput. Proceed with **Option 1** direct Level Zero graph execution for the standalone **`mmproj` vision encoder** only.

---

## Direct NPU Compilation Path & Runtime Gotchas

### Option 1 vs Option 2

| Option | Runtime Dependencies | Verdict |
|---|---|---|
| **Option 1 (Chosen):** Direct `ZE_extension_graph v1.20` + embedded compiler via `ZE_GRAPH_FORMAT_NGRAPH_LITE` + `ZE_GRAPH_FORMAT_NATIVE` blob caching | **Zero** OpenVINO runtime dependency; uses installed `libze_intel_npu.so.1` via `dlopen` (minimal vendored `ze_graph_ext_min.h` matching `intel/level-zero-npu-extensions`) | **Recommended.** All 8/8 scout ops passed on first try (identity/scale, FP16/W8/W4/W8A8 MatMul, SwiGLU, explicit ViT block, SDPA opset-13 ViT block). Sub-millisecond native blob reload via `pfnCreate3(NATIVE)` + `zeGraphGetNativeBinary2`. |
| **Option 2:** `libopenvino_intel_npu_compiler_loader.so` (VCL v7.10, profiling v2.0) or `libopenvino_c.so` | VCL has zero OV runtime deps (`vclCompilerCreate`, `vclExecutableCreate`, `vclExecutableGetSerializableBlob`); `libopenvino_c.so` is **not installed** | **Only if offline compilation without an NPU driver context is ever needed.** Note VCL reports compiler version `7.10` vs `8.5` via Level Zero. |

`NGRAPH_LITE` wire format verified against OpenVINO `VCLSerializerWithWeightsCopy`: `[cver.major(u16), cver.minor(u16), numInputData=2(u32), xmlSize(u64), xml, binSize(u64), bin]`, with IR v11 `<rt_info>` (`is_new_api=true`, `use_indices_for_io_metadata=true`, `version=11`) and index build flags (`0:FP16`).

### Driver Discovery, Extensions & Init-Order Gotcha

- Discover drivers by `ze_device_type_t` (`ZE_DEVICE_TYPE_GPU` vs `ZE_DEVICE_TYPE_VPU`); never hardcode driver index. On this system Driver 0 is Arc 140V (API `1.18`, 64 extensions) and Driver 1 is AI Boost (API `1.18`, 17 extensions).
- **Critical init ordering:** Calling `sycl::device::get_devices(gpu)` **before** `zeInit(0)` hides `ZE_DEVICE_TYPE_VPU` from subsequent `zeDriverGet`. Always call `zeInit(0)` before SYCL initializes Level Zero (or use `zeInitDrivers` with GPU+NPU flags).
- Key NPU extensions present: `ZE_extension_graph v1.20` (`_1_2`..`_1_8`), `ZE_extension_profiling_data v1.0`, `ZE_extension_command_queue_npu v1.1` (turbo queue ready), `ZE_extension_context_npu v1.0`, `ZE_extension_driver_npu v1.0`, `ZE_extension_external_memmap_sysmem v1.0`, `ZE_extension_device_npu_properties v1.0`, `ZE_extension_pci_properties v1.0`, `ZE_experimental_mutable_command_list v1.1`.
- Supported compiler options: `NPU_COMPILER_DYNAMIC_QUANTIZATION`, `NPU_QDQ_OPTIMIZATION`, `NPU_QDQ_OPTIMIZATION_AGGRESSIVE`, `NPU_TILES`, `NPU_MAX_TILES`, `NPU_TURBO`, `INFERENCE_PRECISION_HINT`, `EXECUTION_MODE_HINT`, `PERFORMANCE_HINT`, `PERFORMANCE_HINT_NUM_REQUESTS`, `CACHE_MODE`, `COMPATIBILITY_CHECK`, `NPU_PLATFORM`, `NPU_COMPILATION_MODE_PARAMS`, `NPU_ENABLE_STRIDES_FOR`, `COMPILATION_NUM_THREADS`, `PERF_COUNT`, `LOG_LEVEL`, `DEVICE_ID`. Driver options: `OPTIMIZED_DYNAMIC_STRIDES`, `COUNTER_BASED_EVENTS`.

### Non-Root Telemetry Limits

| Source | Status (Non-Root) | Notes |
|---|---|---|
| `ZES_ENABLE_SYSMAN=1` power/temp | **Unavailable** | 0 power/temp domains on both GPU and NPU. GPU exposes freq + mem (`31699 MB` total / `16471 MB` free in scout); NPU exposes 0 Sysman domains. |
| `/sys/class/powercap/intel-rapl:0/energy_uj` | **Permission denied** | `0400` root-only. `constraint_0_power_limit_uw` is readable (`35000000 uW` = `35.0 W`; `rapl1_pl1=0 uW`). |
| `BAT0` (`hwmon3/power1_input`) | **0 uW on AC** | Reports `Not charging (0 uW)` when plugged in; usable only on battery. |
| NPU sysfs (`0000:00:0b.0`) | **Working** | `npu_current_frequency_mhz`, `npu_max_frequency_mhz` (`1900`), `npu_busy_time_us`, `freq/current_freq`. |
| GPU sysfs (`0000:00:02.0/tile0/gt0/freq0`) | **Working** | `act_freq`, `cur_freq`, `rp0_freq` (`1950`), `max_freq`, idle time. |
| `coretemp` (`hwmon8/temp1_input`) | **Working** | `65.0 C` idle at probe time; `64–85 C` under sustained contention. |

---

## Zero-Copy Buffer Sharing (Arc 140V SYCL <-> AI Boost NPU)

A single page-aligned anonymous `mmap` buffer is imported into **both** the GPU Level Zero context (via `sycl::get_native`) and the NPU Level Zero context via `ZE_extension_external_memmap_sysmem` (`zeMemAllocHost` chained descriptor). `out_gpu == p && out_npu == p` verified for all sizes. Round-trip executes GPU write -> wait -> NPU `y = 2*x + 1` -> wait -> GPU verify.

**Required teardown order:** `pfnDestroy(graph)` -> `zeMemFree(npu_ctx)` -> `zeMemFree(gpu_ctx)` -> `munmap` (or `sy_release_region` before `munmap` when integrated with `sycl_mem.cpp`).

| Tensor (FP16) | `same_va` | `bit_exact` (110 iters) | Compile / Reload / Init | Blob | GPU write+wait p50 (min/p95/max) | NPU exec+wait p50 (min/p95/max) | GPU verify+wait p50 (min/p95/max) | Total RT p50 (min/p95/max) |
|---|---|---|---|---|---|---|---|---|
| **64 KiB** `[128,256]` | PASS | PASS (0 mismatches) | `78.5 ms` / `0.05 ms` / `1.33 ms` | `37.5 KiB` | `21.4 us` (`12.8/26.1/36.3`) | `135.9 us` (`124.4/147.3/163.4`) | `12.5 us` (`10.9/37.6/358.9`) | **`169.5 us`** (`151.1/200.8/524.5`) |
| **8 MiB** `[2048,2048]` | PASS | PASS (0 mismatches) | `78.9 ms` / `0.05 ms` / `0.45 ms` | `62.2 KiB` | `251.7 us` (`235.4/290.0/607.0`) | `592.7 us` (`544.2/620.7/633.5`) | `183.8 us` (`166.4/387.7/689.7`) | **`1035.2 us`** (`972.6/1354.9/1559.2`) |
| **16 MiB** `[2048,4096]` | PASS | PASS (0 mismatches) | `97.8 ms` / `0.05 ms` / `0.59 ms` | `86.0 KiB` | `454.2 us` (`436.5/763.8/1136.1`) | `931.5 us` (`780.8/1063.8/1159.5`) | `377.6 us` (`325.6/911.5/1139.6`) | **`1847.0 us`** (`1565.0/2352.4/2805.4`) |

At 16 MiB R+W, the NPU achieves ~36 GB/s effective memory bandwidth; at 8 MiB R+W, ~28 GB/s.

---

## Qwen4-35B-A3B Prefill Single-Shape Micro-Bench

### Numerical Self-Check vs CPU FP32 Reference (`[64,512]x[512,512]^T` and SwiGLU `[64,512->1024->512]`)

| Op & Precision | `max_abs` | `rmse` | `rel_l2` |
|---|---|---|---|
| MatMul FP16 | `0.00012` | `0.00003` | `0.00021` |
| MatMul W8 (weight-compressed) | `0.00023` | `0.00003` | `0.00021` |
| MatMul W4 (weight-compressed) | `0.00021` | `0.00003` | `0.00021` |
| MatMul W8A8 (`FakeQuantize`) | `0.06535` | `0.01502` | `0.01976` |
| SwiGLU FP16 | `0.00005` | `0.00001` | `0.00096` |
| SwiGLU W8 | `0.00005` | `0.00001` | `0.00098` |
| SwiGLU W4 | `0.00005` | `0.00001` | `0.00096` |

### Selected Shapes at `M = 2048` (Full `M = 512, 1024, 2048` in raw logs)

| Shape (`M=2048`) | Arc 140V GPU (`sk_mm` / `sk_xe2_mm`) | NPU Default (`turbo=NO`) | NPU Turbo (`turbo=YES`) | NPU Compile / Reload / Init (Turbo) | Blob (Turbo) |
|---|---|---|---|---|---|
| **`shexp_gate`** | BF16 `0.594 ms` (7.23 TF)<br>XE2_Q8 `0.387 ms` (11.09)<br>XE2_Q4 `0.396 ms` (10.85) | FP16 `0.709 ms` (1330 MHz, 6.06 TF)<br>W8 `0.522 ms` (1612 MHz, 8.23)<br>W4 `0.467 ms` (1788 MHz, 9.20)<br>W8A8 `0.434 ms` (1875 MHz, 9.89) | FP16 `0.460 ms` (1738 MHz, 9.34 TF)<br>W8 `0.410 ms` (1756 MHz, 10.49)<br>W4 `0.420 ms` (1775 MHz, 10.23)<br>W8A8 `0.408 ms` (1788 MHz, 10.54) | `77.1–123.2 ms` / `0.02–0.03 ms` / `0.84–2.00 ms` | `0.57–2.15 MB` |
| **`shexp_up`** | BF16 `0.637 ms` (6.74 TF)<br>XE2_Q8 `0.409 ms` (10.50)<br>XE2_Q4 `0.418 ms` (10.27) | FP16 `0.542 ms` (1712 MHz, 7.92 TF)<br>W8 `0.454 ms` (1875 MHz, 9.46)<br>W4 `0.436 ms` (1900 MHz, 9.85)<br>W8A8 `0.428 ms` (1900 MHz, 10.04) | FP16 `0.465 ms` (1781 MHz, 9.23 TF)<br>W8 `0.417 ms` (1806 MHz, 10.30)<br>W4 `0.419 ms` (1831 MHz, 10.25)<br>W8A8 `0.412 ms` (1844 MHz, 10.43) | `69.0–138.9 ms` / `0.03–0.04 ms` / `0.89–2.87 ms` | `0.57–2.15 MB` |
| **`shexp_down`** | BF16 `0.529 ms` (8.11 TF)<br>XE2_Q8 `0.652 ms` (6.59)<br>XE2_Q4 `0.652 ms` (6.59) | FP16 `0.514 ms` (1750 MHz, 8.35 TF)<br>W8 `0.454 ms` (1875 MHz, 9.46)<br>W4 `0.447 ms` (1900 MHz, 9.61)<br>W8A8 `0.333 ms` (1900 MHz, 12.91) | FP16 `0.453 ms` (1806 MHz, 9.48 TF)<br>W8 `0.436 ms` (1819 MHz, 9.84)<br>W4 `0.423 ms` (1844 MHz, 10.16)<br>W8A8 `0.308 ms` (1833 MHz, 13.93) | `83.0–158.0 ms` / `0.03–0.06 ms` / `0.94–4.91 ms` | `0.68–2.13 MB` |
| **`shexp_mlp`** (full SwiGLU) | BF16 `1.831 ms` (7.04 TF) | FP16 `1.433 ms` (1900 MHz, 8.99 TF)<br>W8 `1.183 ms` (1900 MHz, 10.89)<br>W4 `1.288 ms` (1900 MHz, 10.00)<br>W8A8 `0.956 ms` (1900 MHz, 13.48) | FP16 `1.314 ms` (1900 MHz, 9.81 TF)<br>W8 `1.222 ms` (1900 MHz, 10.55)<br>W4 `1.333 ms` (1900 MHz, 9.67)<br>W8A8 `0.933 ms` (1900 MHz, 13.82) | `194.7–367.0 ms` / `0.03–0.09 ms` / `3.43–5.70 ms` | `1.81–6.67 MB` |
| **`dn_wqkv`** | BF16 `6.866 ms` (10.01 TF)<br>XE2_Q8 `5.718 ms` (12.02)<br>XE2_Q4 `6.204 ms` (11.08) | FP16 `10.015 ms` (1500 MHz, 6.86 TF)<br>W8 `6.733 ms` (1900 MHz, 10.21)<br>W4 `5.554 ms` (1900 MHz, 12.37)<br>W8A8 `4.983 ms` (1412 MHz, 13.79) | FP16 `8.536 ms` (1781 MHz, 8.05 TF)<br>W8 `6.665 ms` (1791 MHz, 10.31)<br>W4 `5.398 ms` (1800 MHz, 12.73)<br>W8A8 `3.728 ms` (1791 MHz, 18.43) | `337.1–2882.5 ms` / `0.04 ms` / `5.07–19.33 ms` | `8.45–34.53 MB` |
| **`ssm_out`** | BF16 `4.486 ms` (7.66 TF)<br>XE2_Q8 `2.848 ms` (12.07)<br>XE2_Q4 `3.151 ms` (10.90) | FP16 `4.357 ms` (1900 MHz, 7.89 TF)<br>W8 `3.127 ms` (1900 MHz, 10.99)<br>W4 `2.987 ms` (1900 MHz, 11.50)<br>W8A8 `2.129 ms` (1900 MHz, 16.14) | FP16 `4.304 ms` (1875 MHz, 7.98 TF)<br>W8 `3.085 ms` (1881 MHz, 11.14)<br>W4 `2.965 ms` (1891 MHz, 11.59)<br>W8A8 `2.080 ms` (1897 MHz, 16.52) | `216.9–755.3 ms` / `0.03–0.04 ms` / `3.70–9.74 ms` | `4.58–17.01 MB` |

Peak observed NPU throughput in single-shape W8A8 turbo: `22.44 TOPS` on `dn_wqkv M=1024` (`1.531 ms`) and `18.43 TOPS` at `M=2048` (`3.728 ms`). Native blob reload `pfnCreate3(NATIVE)` is `0.02–0.09 ms` (plus `0.84–27.17 ms` `pfnGraphInitialize`) versus `53.5–4394.6 ms` cold compile.

---

## Sustained Concurrent GPU+NPU Contention (PL1 / LPDDR5X)

Simulated Qwen4-35B-A3B layer prefill at `n_ubatch=2048`, 3 alternating rounds per arm, reporting early burst (0–5 s), steady-state, and overall medians. All runs recorded `desktop drawing` foreign CPU load (`44.9–86.0 s/min`).

- **Arm A:** GPU-full solo (includes shared expert).
- **Arm B:** NPU-alone (`shexp_mlp`).
- **Arm C:** GPU-remaining + NPU concurrent with real per-layer zero-copy sync fences (Go/No-Go: **>10% net speedup vs Arm A**).
- **Arm D:** GPU-full + NPU concurrent saturation (isolates pure PL1 + LPDDR5X contention).

| Config | Dur / Load (s/m) | Arm A (GPU solo) `all` / `steady` | Arm B (NPU solo) | Arm C (Concurrent+sync) `all` / `steady` | **Net vs A** | Arm D Saturation Ratio | Clocks & Temps (Arm C / Arm D) |
|---|---|---|---|---|---|---|---|
| **`fp16` default** (`turbo=NO`) | `15.0 s`<br>`46.9–57.7` (`desktop drawing`) | `37.96 lps` (`1943 sim tok/s`) / `38.03 lps`<br>GPU `1948–1950 MHz`, `70–78 C` | `677.39 sps`<br>NPU `1900 MHz` (`97.3–97.4%` busy) | `39.05 lps` (`1999 sim tok/s`) / `39.25 lps` | **+2.89% overall**<br>**+3.19% steady** | GPU **`0.770x`** (`29.23 lps`)<br>NPU **`0.846x`** (`573.10 sps`) | C: GPU `1940–1949`, NPU `950 MHz` (`12.0–12.4%` busy), `76–81 C`<br>D: GPU `1468–1474`, NPU `1759–1774 MHz` (`96.7–97.1%` busy), `84–85 C` |
| **`w8a8` default** (`turbo=NO`) | `12.0 s`<br>`46.0–59.5` (`desktop drawing`) | `36.02 lps` (`1844 sim tok/s`) / `34.75 lps`*<br>GPU `1568–1950 MHz`, `64–79 C` | `912.84 sps`<br>NPU `1900 MHz` (`96.5–96.6%` busy) | `38.10 lps` (`1951 sim tok/s`) / `37.75 lps` | **+5.79% overall**<br>**+8.63% steady*** | GPU **`0.846x`** (`30.47 lps`)<br>NPU **`0.738x`** (`673.73 sps`) | C: GPU `1635–1950`, NPU `950 MHz` (`8.1–9.1%` busy), `67–75 C`<br>D: GPU `1448–1561`, NPU `950–1775 MHz` (`96.4–97.7%` busy), `70–73 C` |
| **`w8a8` turbo** (`turbo=YES`) | `15.0 s`<br>`44.9–86.0` (`desktop drawing`) | `38.32 lps` (`1962 sim tok/s`) / `38.46 lps`<br>GPU `1946–1950 MHz`, `74–77 C` | `932.57 sps`<br>NPU `1896–1900 MHz` (`98.4–98.8%` busy) | `37.24 lps` (`1906 sim tok/s`) / `37.25 lps` | **-2.84% overall**<br>**-3.15% steady** | GPU **`0.730x`** (`27.98 lps`)<br>NPU **`0.860x`** (`802.06 sps`) | C: GPU `1500–1719`, NPU `1315–1365 MHz` (`5.1–5.6%` busy), `71–74 C`<br>D: GPU `520–1400`, NPU `1729–1898 MHz` (`96.8–98.7%` busy), `68–76 C` |

*\*In `w8a8` default, Arm A rounds R2 and R3 hit heavy PL1 throttling (`thr(pl1)=122` and `211`, GPU dropped to `1609` and `1568 MHz`), inflating the apparent `+5.79% / +8.63%` delta. Comparing Arm C (`38.10 lps`) against unthrottled R1 Arm A (`37.96 lps`) or `w8a8` turbo Arm A (`38.32 lps`) yields ~`0%` gain.*

### Why `NPU_TURBO` Regressed Prefill (`-2.84%`)

In `w8a8` turbo Arm C, the NPU was only **`5.1–5.6%` busy** executing `shexp_mlp`, yet `NPU_TURBO` pinned NPU idle/active clocks up from `950 MHz` to `1315–1365 MHz`. That idle-ish power draw stole 35 W PL1 headroom from the GPU, dropping Arc 140V `act_freq` from `1950 MHz` down to `1500–1719 MHz` (`1719 MHz` in unthrottled R2) and making the combined pipeline slower than running everything on the GPU.

---

## Vision Encoder (`mmproj`) Synthetic ViT/SigLIP Benchmark

Static ViT/SigLIP stack (`D=1152`, `MLP=4304`, `H=16`, `HD=72`), chunked into `6x4L` (24 layers) and `9x3L` (27 layers). *Note: `S=576` runs hit pre-existing cached blobs (`comp_ms = 0.0`); `S=1024` runs reflect cold compilation.*

| Patches | Config | Prec | NPU `turbo=NO` ms/img (TFL/OPS) | NPU `turbo=YES` ms/img (TFL/OPS) | Compile (S=1024) | Reload / Init | Blob / Chunk | RSS (cached / cold) | NPU MHz (`busy%`) | GPU Idle% / Blit p50 (`NO` -> `YES`) |
|---|---|---|---|---|---|---|---|---|---|---|
| **`S=576`** | 24L (`6x4L`) | FP16 | `66.68` (`6.86`) | `57.40` (`7.97`) | *(cached)* | `0.04 ms` / `62.4–68.6 ms` | `122.7–134.2 MB` | `425–434 MB` | `1725–1803` (`88.5–97.0%`) | `50.5%` / `73.4 us` -> `34.9%` / `102.0 us` |
| **`S=576`** | 27L (`9x3L`) | FP16 | `75.22` (`6.84`) | `64.86` (`7.94`) | *(cached)* | `0.05 ms` / `48.5–50.0 ms` | `92.0–100.7 MB` | `425–434 MB` | `1828–1900` (`88.9–91.9%`) | `33.2%` / `89.3 us` -> `31.3%` / `141.8 us` |
| **`S=576`** | 24L (`6x4L`) | W8 | `54.91` (`8.33`) | `53.01` (`8.63`) | *(cached)* | `0.05 ms` / `34.3–35.4 ms` | `63.6–65.8 MB` | `425–434 MB` | `1825–1900` (`93.4–96.4%`) | `14.5%` / `73.9 us` -> `20.8%` / `130.4 us` |
| **`S=576`** | 27L (`9x3L`) | W8 | `62.31` (`8.26`) | `60.11` (`8.57`) | *(cached)* | `0.05 ms` / `25.2–26.6 ms` | `47.7–49.7 MB` | `425–434 MB` | `1850–1900` (`92.8–95.6%`) | `18.5%` / `82.2 us` -> `26.0%` / `103.9 us` |
| **`S=576`** | 24L (`6x4L`) | W4 | `50.10` (`9.13`) | `49.94` (`9.16`) | *(cached)* | `0.05 ms` / `18.6–18.7 ms` | `33.2 MB` | `425–434 MB` | `1869–1900` (`87.8–87.9%`) | `23.6%` / `89.9 us` -> `20.8%` / `146.4 us` |
| **`S=576`** | 27L (`9x3L`) | W4 | `56.81` (`9.06`) | `56.72` (`9.08`) | *(cached)* | `0.05 ms` / `14.1–14.2 ms` | `24.9 MB` | `425–434 MB` | `1894–1900` (`87.3–98.9%`) | `39.6%` / `50.5 us` -> `45.4%` / `106.0 us` |
| **`S=1024`** | 24L (`6x4L`) | FP16 | `142.53` (`6.06`) | `134.39` (`6.43`) | `3967.8–4189.7 ms` | `0.04 ms` / `69.1–69.4 ms` | `135.6–136.0 MB` | `977–983 MB` | `1847–1879` (`97.1–97.6%`) | `54.3%` / `87.7 us` -> `56.9%` / `146.4 us` |
| **`S=1024`** | 27L (`9x3L`) | FP16 | `161.53` (`6.02`) | `149.83` (`6.49`) | `2858.2–3105.8 ms` | `0.05 ms` / `51.9–54.3 ms` | `101.7–102.1 MB` | `977–983 MB` | `1852–1890` (`96.0–99.3%`) | `48.7%` / `101.9 us` -> `74.8%` / `137.2 us` |
| **`S=1024`** | 24L (`6x4L`) | W8 | `126.16` (`6.85`) | `123.66` (`6.99`) | `2841.8–3169.2 ms` | `0.04–0.05 ms` / `34.4–36.5 ms` | `64.3 MB` | `977–983 MB` | `1846–1871` (`94.4–97.4%`) | `44.4%` / `116.6 us` -> `74.5%` / `144.1 us` |
| **`S=1024`** | 27L (`9x3L`) | W8 | `139.75` (`6.96`) | `144.88` (`6.71`) | `2127.7–2131.8 ms` | `0.04–0.05 ms` / `26.0–27.9 ms` | `48.2 MB` | `977–983 MB` | `1879–1900` (`95.7–98.0%`) | `76.2%` / `68.6 us` -> `75.9%` / `60.2 us` |
| **`S=1024`** | 24L (`6x4L`) | W4 | `119.19` (`7.25`) | `117.93` (`7.33`) | `2090.1–2240.8 ms` | `0.04–0.05 ms` / `19.3–19.7 ms` | `34.1 MB` | `977–983 MB` | `1841–1862` (`96.0–98.2%`) | `57.8%` / `97.4 us` -> `53.2%` / `150.1 us` |
| **`S=1024`** | 27L (`9x3L`) | W4 | `134.10` (`7.25`) | `134.34` (`7.24`) | `1537.6–1611.9 ms` | `0.04–0.05 ms` / `14.4–15.9 ms` | `25.6 MB` | `977–983 MB` | `1847–1878` (`97.1–97.3%`) | `47.7%` / `66.6 us` -> `72.5%` / `134.9 us` |

**Honest GPU baseline caveat:** The measured Arc 140V BF16 baseline in `npu_bench` uses a naive non-XMX attention kernel (`MLP=4352` padded for `sk_mm` 64-alignment): `1099.74–1113.16 ms/img` (`S=576` 24L, `0.41–0.42 TFLOPS`) and `3407.17–3442.01 ms/img` (`S=1024` 24L, `0.25–0.26 TFLOPS`), saturating GPU at `1950 MHz` (`gIdle=0.0–0.2%`). An optimized XMX FlashAttention ViT on Arc 140V at 10–15 TFLOPS would achieve roughly ~30–46 ms (`S=576`) / ~57–86 ms (`S=1024`). Thus **NPU 4 is latency-competitive with an optimized iGPU ViT while keeping the Arc 140V idle/responsive and avoiding extra GPU memory/context pressure** (note `NPU_TURBO` slightly increases `blit_us` p50 from `50–117 us` to `60–150 us`, so default `turbo=NO` is a clean baseline for W8/W4).

---

## Architecture Plan: `mmproj` Vision on NPU 4

1. **C API Boundary & Layering (`tests/check_layering.py`, `cmake/device_link.cmake`)**
   - Add `src/mmproj.h` and `src/vision/` (`mmproj.c` loader/preprocess/dispatch, `vision_npu_dl.c` runtime `dlopen` wrapper for `libze_intel_npu.so.1`, vendored minimal `ze_graph_ext_min.h`). All paths under `src/` outside `src/server/` and `src/agent/` belong to the `engine` layer, so `src/server/` and `src/agent/` need no new engine includes.
   - Keep NPU strictly behind runtime `dlopen` (zero build-time dependency on NPU/OpenVINO libraries) with fallback to an Arc 140V SYCL/CPU encoder behind the same `mmproj_encode(...)` interface.
   - Compile `src/vision/*.c` in both SYCL and CPU-only builds so `check_layering.py` verifies them in `compile_commands.json` without exemptions. Place any SYCL fallback kernels in `src/sycl/kernels_vision.cpp` (matches `cmake/device_link.cmake`'s `^src/sycl/[^/]+\\.cpp$` `-fno-sycl-rdc -Xclang -fgpu-rdc` rule) and add that file to `EXEMPT` (`"cpu"`, `SYCL_UNIT`) in `tests/check_layering.py`.
   - Call `zeInit(0)` before SYCL initializes Level Zero when NPU vision is enabled (per the init-order gotcha above).

2. **Static Patch-Bucketing Strategy**
   - NPU graphs require static shapes. Pad/bucket resized image patches to fixed buckets (e.g., `256`, `576`, `1024`, `1296` patches matching common SigLIP/Qwen vision grids and dynamic tiling), cropping/masking unused tokens before projector output.
   - Use chunked multi-layer graphs (e.g., 3L–4L chunks, matching the verified `6x4L`/`9x3L` pattern) to keep compile time (`1.5–4.2 s`/chunk), blob size (`25–136 MB`/chunk), and peak RSS bounded.

3. **On-Disk Compiled Blob Cache**
   - Store compiled `ZE_GRAPH_FORMAT_NATIVE` blobs under `$XDG_CACHE_HOME/sluice/npu/` (fallback `~/.cache/sluice/npu/`), keyed by: `mmproj` SHA-256, patch bucket, chunk index, precision/build flags, NPU driver version, and compiler version (`DeviceGraphProperties2`).
   - Cold compile runs once per bucket/driver update; subsequent startups reload in `~0.04–0.05 ms` + `14–69 ms` `pfnGraphInitialize` per chunk.

4. **Zero-Copy GPU Handoff**
   - Allocate one page-aligned anonymous `mmap` buffer for `[n_img_tokens, n_embd]` output embeddings and import the same VA into both GPU (`sy_import_region` in `src/sycl/sycl_mem.cpp`, 64 MiB chunks) and NPU (`ZE_extension_external_memmap_sysmem`).
   - Add `model_decode_rows_emb` / `gpu_decode_rows_emb` (extending `decode_rows` in `src/model.c` and `q4_run`/`q4_decode` in `src/sycl/gpu_sycl.cpp`, where `model_q4_forward` in `src/model_qwen4.c` already accepts `const float *emb`) to inject `ext_emb` at image placeholder spans while keeping text embedding lookup and `m->ple.ple_image` handling intact.
   - Respect teardown order: `pfnDestroy(graph)` -> `zeMemFree(npu_ctx)` -> `sy_release_region(gpu_ctx)` -> `munmap`.

5. **Catalog & Multimodal Plumbing**
   - **Already present (commit `0861b282`):** `families.<fam>.mmproj`, entry `kind: "mmproj"`, cross-reference validation in `src/download/catalog.c`, and paired download (`--no-mmproj`) in `src/download/main.c`. Example entry `qwen4-mmproj-bf16` in `catalog/config.json` still has placeholder `repo`/`revision`/`remote_path`/`size`/`sha256`.
   - **Still needed:**
     - `src/engine_open.c`: add `--mmproj`, `resolve_auto_mmproj()` mirroring `resolve_auto_table()`, and optional `catalog.c` `CJSON_SETTINGS_KEYS` (`mmproj`, `vision_device`, `vision_cache_dir`, patch-bucket defaults) with matching backticked entries in `docs/runbook/settings.md` (`doc_flags`).
     - `src/server/server.c`: raise or split `max_body_bytes` (currently `8 * 1024 * 1024`) for base64 image payloads alongside `api_set_limits`.
     - `src/server/request.c`: extend OpenAI `content_of` for `image_url` and Anthropic `one_message`/`blocks_ok` (`of_user`) for `image` (`base64` source), and update [server-api.md](server-api.md).
     - `src/server/engine.h`: add image attachments to `engine_message` and include image content hashes in `engine_tokenize` / `state_key` so prefix reuse never collides across distinct images.
     - `bridge/engine_real.c` & `src/chat.h`: extend `chat_message` / `chat_render_messages` for image placeholders, include vision device/mmproj fingerprint in `state_key`, and invoke `mmproj_encode` in `run_turn` before/during prefill batching (keeping restore points outside image spans).
     - `sluice-agent` / `sluice-cli` (`src/agent/request.c`, `main.c`, `ui.c`): emit OpenAI `content` array when attachments are present; keep image encoding server-side so `AGENT_ENGINE` stays unchanged.

---

## Implementation Status (`feat/mmproj-vision-npu`)

All four implementation steps for `mmproj` Vision on Intel NPU 4 are complete and committed on `feat/mmproj-vision-npu`:

- `5f385fda` — `vision: add stb_image, mmproj C API, and pure C11 CPU FP32 oracle`
- `1ce3f33e` — `vision: add pure C11 Intel NPU 4 dlopen backend and blob cache`
- `e47b6b16` — `engine: add Qwen4 IMRoPE, zero-copy vision injection, and CLI --mmproj/--image`
- `b2cc1601` — `multimodal: add vision image support to sluice-server, sluice-agent, and sluice-cli`

Verified real-model results on Lunar Lake (`mmproj-Qwen4-35B-A3B-BF16.gguf` + `qwen4_balanced.sluice` + `test-1.jpeg`, NYT July 21 1969 Apollo 11 front page):
- **NPU 4 vs CPU FP32 parity** (`--max-pixels 262144`, `234` tokens, `bucket=1024`, `9 x 3L`): cosine **`0.998586`**, `nonfinite=0`, `rel_l2=0.053186`, `max_abs=0.342636`.
- **Vision encode speed** (default `768x768`, `300` tokens, `bucket=1600`, `9 x 3L`): **`400.1–402.3 ms`** NPU encode vs **`24,497.8 ms`** CPU encode (**60.9× faster**; total vision pipeline `1,159.9–1,162.9 ms` vs `25,285.6 ms`, **21.7× faster**).
- **Warm blob cache reload** (`bucket=1024`, 9 chunks, `857.30 MB`): **`0.97 ms`** reload + **`477.90 ms`** init (`rss=228.8 MB`).
- **End-to-end multimodal checks:** zero-copy GPU import active (`2.34 MiB`, released cleanly before `munmap`), byte-identical greedy output between `--vision-device npu` and `--vision-device cpu` on `sluice`, HTTP 200 accurate descriptions via `sluice-server` OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and `sluice-cli --image`, plus distinct-image `state_key` isolation verified (red vs blue `64x64` BMPs).
