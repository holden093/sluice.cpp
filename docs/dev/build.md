# Build

sluice builds two ways: the default SYCL build (`SLUICE_SYCL=ON`) and a CPU-only build (`-DSLUICE_SYCL=OFF`). This file covers SYCL and CPU-only builds, oneAPI discovery, the RPATH the binary carries so it runs with no extra environment, the flags the measured results depend on, and the AOT target with its JIT fallback. Operator setup and run procedures are in [runbook](../runbook/README.md); the measurements quoted here are in [../results.md](../results.md).

## Default SYCL build and oneAPI discovery

`src/sycl/`: The default build (`SLUICE_SYCL=ON`; a plain `cmake -S . -B build` finds the oneAPI `icpx` (`SLUICE_ONEAPI_ROOT`, `$ONEAPI_ROOT`, `/opt/intel/oneapi`, then `PATH`), the compiler's lib directory, `libumf`, `libhwloc` and the Level Zero loader, and stops with a message naming what is missing; `-DSLUICE_SYCL=OFF` builds a CPU-only sluice with `gpu_stub.c`; the binary carries the oneAPI lib directories as RPATH (`--disable-new-dtags`) and links `libumf`/`libhwloc` itself, so it runs without `LD_LIBRARY_PATH`; `tools/sycl/container_build.sh` reproduces the container build; C by gcc and the icpx link with `-no-intel-lib=libimf`, or glibc `expf` is replaced and results change).

That build leaves the executable in the build directory. Run it as `build/sluice` (the RPATH finds the oneAPI libraries).

## Flags that change results

**The SYCL link needs `-foffload-fp32-prec-div -foffload-fp32-prec-sqrt`, with AOT and with JIT** (CMakeLists.txt; without them device division and sqrt are up to 2 ulp off the CPU's and quantization scales change; measured in Y6 round 2 on fresh builds, AOT and JIT: flags at compile and link pass, at the link only pass, at the compile only FAIL, at neither FAIL; dropping them from the link of an existing build and rebuilding fails too; the fp self-test at the start of `sycl_kernels` catches it, the full test exits 1).

The same flags at the compile of `kernels*.cpp` change no result and are kept for consistency; `-fp-model=precise` is required at the compile (Y1 mutation F_prec, not re-measured in Y6); the `sycl_kernels` self-test fails without them.

The `sycl_kernels` self-test named here is part of the kernel check harness, described in [sycl-kernels.md](sycl-kernels.md).

## AOT target and JIT fallback

Device code is compiled ahead of time for Lunar Lake (`SLUICE_SYCL_TARGET`, default `intel_gpu_lnl_m`, empty = JIT; the first run of a JIT binary compiles every kernel, 16 s instead of 6 s for a cold 1,314-token prompt); the offload flags are needed at the link in both modes (see above).
