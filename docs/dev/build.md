# Build

sluice builds two ways: the default SYCL build (`SLUICE_SYCL=ON`) and a CPU-only build (`-DSLUICE_SYCL=OFF`). This file covers SYCL and CPU-only builds, oneAPI discovery, the RPATH the binary carries so it runs with no extra environment, the flags the measured results depend on, and the AOT target with its JIT fallback. Operator setup and run procedures are in [runbook](../runbook/README.md); the measurements quoted here are in [../results.md](../results.md).

## Default SYCL build and oneAPI discovery

`src/sycl/`: The default build (`SLUICE_SYCL=ON`; a plain `cmake -S . -B build` finds the oneAPI `icpx` (`SLUICE_ONEAPI_ROOT`, `$ONEAPI_ROOT`, `/opt/intel/oneapi`, then `PATH`), the compiler's lib directory, `libumf`, `libhwloc` and the Level Zero loader, and stops with a message naming what is missing; `-DSLUICE_SYCL=OFF` builds a CPU-only sluice with `gpu_stub.c`; the binary carries the oneAPI lib directories as RPATH (`--disable-new-dtags`) and links `libumf`/`libhwloc` itself, so it runs without `LD_LIBRARY_PATH`; `tools/sycl/container_build.sh` reproduces the container build; C by gcc and the icpx link with `-no-intel-lib=libimf`, or glibc `expf` is replaced and results change).

That build leaves the executable in the build directory. Run it as `build/sluice` (the RPATH finds the oneAPI libraries).

## The server core, the agent and the fuzz tests

Three parts of the tree need neither oneAPI nor the AVX-VNNI-INT8 CPU:

- `-DSLUICE_SERVER_CORE_ONLY=ON` builds only `src/server/` (the HTTP server core with its stand-in engine) and its tests, the fuzz replays of the engine parsers (`cmake/fuzz_parsers.cmake`) and, with `-DSLUICE_AGENT=ON`, the agent and its tests (`cmake/agent.cmake`, `cmake/fuzz_agent.cmake`). No engine source is compiled, so any x86-64 machine with a C compiler and Python 3 can build and test it: `cmake -S . -B build-core -DSLUICE_SERVER_CORE_ONLY=ON -DSLUICE_AGENT=ON && cmake --build build-core -j4 && ctest --test-dir build-core`. `-DSLUICE_SANITIZE=address,undefined` makes a checking build (core-only builds only).
- `-DSLUICE_AGENT` (ON by default; OFF leaves the agent out) builds `sluice-agent`, its tests and the fuzz replays of its input handling next to the full program. The agent runs commands in a sandbox of `bubblewrap` (`bwrap`), so the tests that run commands (`agent_command`, `agent_cmd`) need it installed.
- The fuzz replay tests of the engine parsers, `bpe_merge_diff`, `bpe_merge_speed` and `gguf_refusals` are in every build (`cmake/fuzz_parsers.cmake`; `-DSLUICE_SERVER_FUZZ=ON` with clang also builds the libFuzzer executables; [fuzzing.md](fuzzing.md)).

The server core's own tests are registered by `-DSLUICE_SERVER_CORE_ONLY=ON` builds only; run that build beside the full one.

## The CPU target (`SLUICE_MARCH`)

Every source is compiled with `-march=${SLUICE_MARCH}`; the default is `native`, so the build and the results on the laptop are what they were. The CPU kernels need AVX-VNNI-INT8, F16C and FMA. A machine that does not have them (a Raptor Lake, for example) can still compile everything with `-DSLUICE_MARCH=lunarlake` (the name that gcc accepts for the laptop's CPU; check `gcc -march=lunarlake -dM -E - </dev/null | grep AVXVNNIINT8`), but the program then faults on its first VNNI-INT8 instruction unless it runs under an emulator such as Intel SDE (`sde64 -lnl -- ./test`; the test scripts that take `SLUICE_TEST_EMULATOR='sde64 -lnl --'`, such as `q4_tiny`, put it in front of `sluice`). A build for another target is for tests only: the numbers of speed measurements are not the laptop's.

## The real engine (`bridge/`, `cmake/m2_engine.cmake`)

The full tree (not the `-DSLUICE_SERVER_CORE_ONLY=ON` build) also builds `sluice_engine_real` (`bridge/engine_real.c`: `engine.h` on the model, docs/dev/server.md "The real engine") and its tests `m2_*`; `src/engine_open.c`, which both `main.c` and the adapter use, is part of `sluicecore`. The CPU-only configuration under Intel SDE builds and runs them: `cmake -S . -B build-cpu -DSLUICE_SYCL=OFF -DSLUICE_MARCH=lunarlake "-DCMAKE_CROSSCOMPILING_EMULATOR=<sde64>;-lnl;--"`, then `SLUICE_TEST_LAUNCHER="<sde64> -lnl --" ctest --test-dir build-cpu` (the C test programs run under the emulator through CMake, the shell tests through the variable; docs/dev/testing.md).

## Flags that change results

**The SYCL link needs `-foffload-fp32-prec-div -foffload-fp32-prec-sqrt`, with AOT and with JIT** (CMakeLists.txt; without them device division and sqrt are up to 2 ulp off the CPU's and quantization scales change; measured in Y6 round 2 on fresh builds, AOT and JIT: flags at compile and link pass, at the link only pass, at the compile only FAIL, at neither FAIL; dropping them from the link of an existing build and rebuilding fails too; the fp self-test at the start of `sycl_kernels` catches it, the full test exits 1).

The same flags at the compile of `kernels*.cpp` change no result and are kept for consistency; `-fp-model=precise` is required at the compile (Y1 mutation F_prec, not re-measured in Y6); the `sycl_kernels` self-test fails without them.

The `sycl_kernels` self-test named here is part of the kernel check harness, described in [sycl-kernels.md](sycl-kernels.md).

## oneMKL (optional)

The large BF16 batch products take sluice's own BF16 kernels (`src/sycl/kernels_bf16.cpp`) by default since KO-BF16-SWITCH W1 (23 December 2026); they are in every SYCL build, with or without oneMKL ([kernels](sycl-kernels.md)). With `SLUICE_BF16_OWN=0` a SYCL build uses oneMKL's BF16 matrix product for these products when CMake found oneMKL ([kernels](sycl-kernels.md#q4_k-q5_k-and-bf16-q48-the-unsloth-qwen4-file) says which calls). oneMKL is never required: without it, or with `-DSLUICE_ONEMKL=OFF`, sluice builds without that path, and with `SLUICE_BF16_OWN=0` these products take the in-house kernel (`mm_bf16_xmx<2>`, the XMX kernel of the GPU's matrix engines). oneMKL is Intel's, under Intel's licence, not under sluice's MIT licence ([oneMKL licence](#onemkl-licence)).

- **Option:** `SLUICE_ONEMKL` (default ON). CMake prints `sluice oneMKL: BF16 GEMM on (<dir>)`, `sluice oneMKL: not found, ... (searched ...)` or `sluice oneMKL: off (-DSLUICE_ONEMKL=OFF)`.
- **Discovery:** `-DSLUICE_MKL_ROOT=<dir>` if given; else `$MKLROOT`, then `<oneAPI root>/mkl/latest`, then the newest `<oneAPI root>/mkl/<version>`. A root needs `include/oneapi/mkl/blas.hpp` and `lib/` with `libmkl_sycl_blas`, `libmkl_intel_ilp64`, `libmkl_sequential` and `libmkl_core` (`libmkl_sycl_blas` alone does not link: it needs the three host libraries).
- **Linking:** `find_library` takes the file names with the version number first (`libmkl_sycl_blas.so.6`, the others `.so.3`), so no unversioned link is needed; the libraries are linked by full path and their directory is added to the RPATH. The `gpu_present` test checks with `ldd` and no `LD_LIBRARY_PATH` that every library resolves (and that a build without oneMKL lists no mkl library).

### oneMKL licence

sluice is MIT. oneMKL is not: it is Intel's software under the **Intel Simplified Software License (Version October 2022)**. The full text is in `<oneMKL root>/share/doc/mkl/licensing/license.txt`. The host also carries the oneAPI agreement (Intel End User License Agreement for Developer Tools, Version August 2024); which of the two governs the libraries of a shipped build is not settled.

- oneMKL is an optional component. A local build links it by default when it is installed (since KO-BF16-SWITCH W1 its matrix product runs only with `SLUICE_BF16_OWN=0`).
- Clause 3.1(xi) of the oneAPI agreement: "You may NOT: [...] (xi) use the Materials directly or indirectly for SaaS services or service bureau purposes (i.e., a service that allows use of or access to the Materials by a third party as part of that service, such as the salesforce.com service business model)."
- Build a sluice that is meant to serve third parties with `-DSLUICE_ONEMKL=OFF`.
- `SLUICE_NO_ONEMKL=1`, and the default own BF16 kernels, are **not** the way to avoid oneMKL. They only keep the code path from running: the libraries stay linked and are still loaded (`ldd` of such a build lists `libmkl_sycl_blas`, `libmkl_intel_ilp64`, `libmkl_sequential` and `libmkl_core`).
- Any future package or image of sluice ships without oneMKL until the licence is clarified.
- Anyone who ships the libraries has to meet the licence's redistribution conditions. Its words: use and redistribution "without modification"; "Redistributions must reproduce the above copyright notice and these terms of use in the Software and in the documentation and/or other materials provided with the distribution."; "No reverse engineering, decompilation, or disassembly of the Software is permitted, nor any modification or alteration of the Software or its operation at any time, including during execution."

## AOT target and JIT fallback

Device code is compiled ahead of time for Lunar Lake (`SLUICE_SYCL_TARGET`, default `intel_gpu_lnl_m`, empty = JIT; the first run of a JIT binary compiles every kernel, 16 s instead of 6 s for a cold 1,314-token prompt); the offload flags are needed at the link in both modes (see above). A JIT build is also the one that runs on a machine without the Level Zero GPU, for the functional checks of LP-B12 (`cmake/lp_b12.cmake`: `test_sycl_lp` and `sluice_lp` link `tests/lp_cpu_dev.cpp` in place of `src/sycl/sycl_mem.cpp`, so the kernels run on the OpenCL CPU device and the model code sees no GPU; carl: `SYCL_CACHE_PERSISTENT=1 SYCL_CACHE_DIR=<dir>` makes the JIT compile of a kernel once: about 8 minutes under Intel SDE the first time, a minute a run after). The AOT image has no code the OpenCL CPU device can run; those tests then exit 77.

## Functional checks on an OpenCL CPU device (carl, Q4.10k-d-draft)

A machine without a Level Zero GPU can still run the kernels that need no matrix engine: `cpuh/build.sh OUT TEST.cpp` builds the kernel sources (`kernels*.cpp`, `sycl_guard.cpp`, `util.c`, `tables.c`) JIT with one module a kernel and a `sy_queue()` on the OpenCL CPU device (`cpuh/shim.cpp`); run with `ONEAPI_DEVICE_SELECTOR=opencl:cpu` after `source /opt/intel/oneapi/setvars.sh`. `joint_matrix` kernels cannot run there ("no matrix hardware"). It is a test harness, not a sluice build.

## Ubuntu container with oneAPI 2026.2 (checked 2 December 2026)

- Run `source /opt/intel/oneapi/setvars.sh` in the shell before `cmake` and `cmake --build`. The compiler is `icpx` 2026.2.1 and the runtime is `libsycl.so.9`. A binary that an older oneAPI built links `libsycl.so.8` and does not start, so build again.
- The ahead-of-time device code needs the program `ocloc`. It is in the package `intel-ocloc`. Without it, the build stops with `ocloc tool could not be found`. Build again after you change the GPU runtime, so that the device code comes from the new `ocloc`.
- The GPU runtime of Ubuntu 26.04 itself (compute-runtime 26.05.37020, driver 1.14.37020) gives wrong results here. With it, `sycl_kernels` fails the q8_0 quantization check (64 values differ), `reference_gpu` is below the noise floor, `sycl_gpu` stops with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, and some tests crash at exit.
- The PPA `ppa:kobuk-team/intel-graphics` provides both the GPU runtime (26.40.40196.15, driver 1.18.40196) and a newer Level Zero loader (`libze1` and `libze-dev` 1.34.0). Install all of them:

  ```sh
  sudo add-apt-repository ppa:kobuk-team/intel-graphics
  sudo apt update
  sudo apt install libze-intel-gpu1 intel-opencl-icd intel-ocloc libze1 libze-dev
  ```

  Then build sluice again. With these versions, all tests of the SYCL build pass (`ctest -N` in the build directory lists them; 62 with `-DSLUICE_TEST_MODEL` and `-DSLUICE_TEST_MODEL_QWEN4` set, December 2026), and the golden outputs of the GPU path are identical to the earlier ones.
- Make sure of the versions: `sycl-ls` must list the `level_zero:gpu` device with a driver version of 1.18.40196 or newer, and `dpkg -l libze1` must show 1.34 or newer.
- The loader matters. With the PPA GPU runtime but the loader 1.28.2 of Ubuntu, the test `sycl_mem` crashes with a segmentation fault after the line `A allocator: ok`. The crash is a call of a null function pointer in the v2 adapter of oneAPI 2026.2 (`libur_adapter_level_zero_v2.so.0`, `ur_command_list_manager::queryGraphCaptureActive`). The adapter calls `zeCommandListIsGraphCaptureEnabledExp`, a function of the graph extension that the old loader does not know. `SYCL_UR_USE_LEVEL_ZERO_V2=0` (the older adapter) avoided the crash. The legacy driver (24.35) was not the cause.
- `tools/sycl/min_v2.cpp` is kept as a reproducer of that crash. It is not part of the build. Build it with `icpx -fsycl tools/sycl/min_v2.cpp -lze_loader -o build/min_v2` and run `build/min_v2 import`. It prints `step 2 (imported region): ok` with a good loader.
- The test `mem_report` needs numbers with a decimal point. `tests/test_mem_report.sh` sets `LC_ALL=C` and forces numeric comparisons, because the default `awk` of Ubuntu (`mawk`) otherwise reads `10.97` as 10 in an Italian locale and compares fields as text.
- In a container, the cgroup path of the process can start with `/..`. The governor of sluice then finds the host's cgroup tree through `/proc/self/mountinfo` (see [model core](model.md)) and reads the limits of the scope as on the host. If it cannot, it prints one warning and uses the limit of the namespace root and the available memory. The test `governor_cgroup` runs its full limit check in the container (it prints `SKIPPED` and ends with code 77, which ctest shows as skipped, if it cannot find the cgroup directory). `cgroup_escape` tests the lookup with fake trees.
