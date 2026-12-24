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

**The step that finishes the device code needs `-foffload-fp32-prec-div -foffload-fp32-prec-sqrt`.** For the kernels of `src/sycl` in an ahead-of-time build that step is the compile of each `kernels*.cpp` unit (since BLT B2, [the device compile](#the-device-compile)); in a JIT build, and for a test's or tool's own kernels, it is the link. So both places keep the flags (CMakeLists.txt, `cmake/device_link.cmake`). Without them device division and sqrt are up to 2 ulp off the CPU's and quantization scales change. Measured on 24 December 2026 (BLT B2, mutant N3b, AOT): the flags on the link only, not on the compile of the kernel units: the fp self-test at the start of `sycl_kernels` FAILS and quantized values differ (`sycl_gpu` still passes). Measured in Y6 round 2, when the link still finished all device code, on fresh builds, AOT and JIT: flags at compile and link pass, at the link only pass, at the compile only FAIL, at neither FAIL; dropping them from the link of an existing build and rebuilding fails too; the full test exits 1. That result still describes the JIT build.

`-fp-model=precise` is required at the compile in both modes (Y1 mutation F_prec; measured again in BLT B2, mutant N3c: without it on `kernels.cpp` the `sycl_kernels` self-test fails). The test `link_classes` checks all three flags on the compile of every kernel unit.

The `sycl_kernels` self-test named here is part of the kernel check harness, described in [sycl-kernels.md](sycl-kernels.md).

**An existing build directory.** sluice does not use oneMKL since KO-BF16-SWITCH W2 (23 December 2026). A build directory configured before that keeps the two removed oneMKL options in its `CMakeCache.txt` when it is configured again: they are unused entries, they do nothing, and nothing links oneMKL. `cmake -U 'SLUICE_*MKL*' -S . -B build` (or a fresh build directory) removes them.

## AOT target and JIT fallback

Device code is compiled ahead of time for Lunar Lake (`SLUICE_SYCL_TARGET`, default `intel_gpu_lnl_m`, empty = JIT; the first run of a JIT binary compiles every kernel, 16 s instead of 6 s for a cold 1,314-token prompt); the offload flags are needed at the link in a JIT build and at the compile of the kernel units in an ahead-of-time build (see above). A JIT build is also the one that runs on a machine without the Level Zero GPU, for the functional checks of LP-B12 (`cmake/lp_b12.cmake`: `test_sycl_lp` and `sluice_lp` link `tests/lp_cpu_dev.cpp` in place of `src/sycl/sycl_mem.cpp`, so the kernels run on the OpenCL CPU device and the model code sees no GPU; carl: `SYCL_CACHE_PERSISTENT=1 SYCL_CACHE_DIR=<dir>` makes the JIT compile of a kernel once: about 8 minutes under Intel SDE the first time, a minute a run after). The AOT image has no code the OpenCL CPU device can run; those tests then exit 77.

## The device link

The device link is the SYCL link of icpx: `-fsycl`, the AOT target (`-fsycl-targets=${SLUICE_SYCL_TARGET}`) and `-foffload-fp32-prec-div -foffload-fp32-prec-sqrt`. It compiles the program's own device code and adds the device code of `libsluicecore.a`. In an ahead-of-time build it puts the finished device images of ALL `src/sycl` units of `libsluicecore.a` into the program, also of units whose host code the program does not pull: the images are finished at the compile of each unit ([the device compile](#the-device-compile)) and the link copies them all. So the link takes under a second for a program without kernels of its own. (Before BLT B2 every link took only the units that the program pulls, and compiled their device code again with `ocloc`: about 50 to 65 s a program. A JIT link still takes only the units that the program pulls.) Since BLT B1 (23 December 2026) only the programs that run SYCL kernels get it. `sluicecore` carries only `-no-intel-lib=libimf`, `-Wl,--disable-new-dtags` and `libsycl` to every program that links it; the device link options are those of the interface target `sluice_device`, which `cmake/device_link.cmake` attaches to the programs of its list `SLUICE_DEVICE_PROGRAMS` (`sluice`, `sluice-server`, every program with SYCL sources of its own, and the C tests that ask for the GPU). Every other program that links `sluicecore` (directly or through `sluice_engine_real`) is in `SLUICE_HOST_PROGRAMS` and is linked as a plain host program without a device image.

What the copied images cost is file size, in tests and tools only. Of the 29 device programs that `all` builds, 19 (`sluice` and `sluice-server` among them) carry the same kernels as before. The other 10 gained kernels: 9 of them 26 to 43 kernels and 1.1 to 2.4 MB; `test_lowiq_cpu_dev`, which uses no kernel of the library, went from none to all 459 (two copies of each) and from 0.3 to 37.6 MB. A tool that compiles a library kernel itself (`lp_flash_bench`, 9 kernels) carries a second copy of it. No program was seen to start slower: `sluice` carries the same kernels, and its time to the first token was not longer; three of the grown tests, 12 runs each against the build before, differed by -2, +4 and +28 ms in the median whole run of 0.6 to 0.8 s, inside the spread of the runs (`docs/roadmap/epic-evidence/BLT/B2/round-2/tests-note.md`).

A new program that links `sluicecore` is one more name in one of the two lists: in `SLUICE_DEVICE_PROGRAMS` if it launches a kernel (it then gets the device link), otherwise in `SLUICE_HOST_PROGRAMS`. Configure stops, naming the program, for a program in neither list or in both, for a program of `SLUICE_HOST_PROGRAMS` that compiles SYCL code of its own (`-fsycl` in the program's or one of its sources' `COMPILE_OPTIONS`, also inside a generator expression; `add_compile_options` fills them), and, in a SYCL build, for a program of `SLUICE_HOST_PROGRAMS` built from `src/main.c` or `bridge/server_main.c` (`sluice`, `sluice-server` and their test twins). A host program that launches a kernel has no device image and crashes at its first launch; the test `link_classes` ([testing](testing.md#the-device-link-guard-link_classes-blt-b1)) checks the built programs against the lists, and requires `sluice` and `sluice-server` to carry their device image whatever the lists say. A C program that asks for the GPU (`.gpu = 1`) but is put in `SLUICE_HOST_PROGRAMS` is seen by neither check: only its own GPU test catches it (it crashes). Nor is a host program that gets `-fsycl` through an INTERFACE library it links (that library's `INTERFACE_COMPILE_OPTIONS`): configure reads only the program's and its sources' `COMPILE_OPTIONS`, and the option reaches the compile but not the link, so the program is linked without the device link, `ld` drops the compiled device code and the program carries no device image, like a correct host program; only its own GPU test catches it, if it has kernels of its own. `-fsycl` in `CMAKE_CXX_FLAGS` reaches the link as well: every host program then gets a JIT device image, and `link_classes` fails. The check is deferred to the end of the top-level directory, so it also sees targets that a deferred call defines (`cmake/q4_3.cmake`).

## The device compile

In an ahead-of-time build (`SLUICE_SYCL_TARGET` set, the default) the 11 `src/sycl` units of `sluicecore` are compiled with `-fno-sycl-rdc -Xclang -fgpu-rdc`, added in one place, `cmake/device_link.cmake` (BLT B2, 24 December 2026).

- `-fno-sycl-rdc` turns off relocatable device code. The compiler then links the device code of each source file on its own, at the compile, runs `ocloc` there and stores the finished images in the object. A device link copies them. In the default mode every link takes the device code of all units together and compiles it again. The option forbids `SYCL_EXTERNAL` functions (a kernel that calls a device function of another source file); the tree has none.
- `-Xclang -fgpu-rdc` keeps the compiled code the same. `-fno-sycl-rdc` alone also gives the device compiler `-fno-gpu-rdc`, which changes the integer and address code of the device bitcode (its floating-point instructions stay the same, in the same order), and from there the compiled code of 28 of the 459 kernels of `sluice` (the dense attention, the routed-expert prompt kernels, the long-prompt attention, `attn_reduce<2>` and `pack_bf16`; three attention kernels spill more). With `-fgpu-rdc` given back, all 459 kernels have the same instructions, sizes and spills as before. The files are not byte-identical: four constants after the end of each kernel, which are never executed, the embedded SPIR-V and some names differ. The compiler's documentation describes `-fno-sycl-rdc`, but not this pair: `-Xclang` hands `-fgpu-rdc` to the compiler's internal front end, behind the driver's own choice. What the pair does was observed with icpx 2026.2.1 (`docs/roadmap/epic-evidence/BLT/B2/round-1/option.md`, `kernels.md`, `variants.md`).
- A JIT build has neither option: its images are not finished at the compile, so there is nothing to gain. Its compile commands are what they were.

**After ANY update of the compiler or of `ocloc`, compare the kernels with those of the build before.** The test `link_classes` ([testing](testing.md#the-device-link-guard-link_classes-blt-b1)) sees the options, NOT the compiled code. Do not rely on the result tests to notice a change of the kernels: without `-Xclang -fgpu-rdc` 28 kernels have other code, yet `sycl_kernels` passes and the dumps of antirez's 1,314-token prompt stay equal (the two that were run). So compare, for every kernel of `sluice`, the instructions, the code size, the spill size and the arguments.

**Build from nothing after the update**: in a new build directory, or with `cmake --build build -j4 --clean-first` when only `ocloc` changed. A plain `cmake --build build` keeps the old kernels: the device code of a `src/sycl` unit is finished when the unit is compiled, and a unit is compiled again only when its flags, its source or a header it reads changes. The build system does not watch the programs `ocloc` and `icpx`. (A compiler update can bring newer headers and so compile units again; do not count on it.) Tested with `ocloc` replaced by a program that counts its runs (24 December 2026, target `sluice`): a plain rebuild ran it once, for the link, and compiled no `src/sycl` unit, also after a new `cmake`; `--clean-first` and a new directory ran it 34 times and compiled all 11 units.

The procedure compares two programs, both from ahead-of-time builds:

- `OLD`: the `sluice` of the build before the update. Copy it before you build again (`cp build/sluice build/sluice.old`; `--clean-first` keeps the copy).
- `NEW`: the `sluice` built from nothing after the update. With the `sluice` of a plain rebuild the comparison shows no difference, whatever changed: it compares the old kernels with themselves.

Run this in the repository directory; the directory `W` must not exist yet:

```sh
OLD=build/sluice.old
NEW=build/sluice
T=docs/roadmap/epic-evidence/BLT/B2/round-1/tools
W=build/kernel-compare
mkdir "$W"
objcopy -O binary --only-section=__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen "$OLD" "$W/old.bin"
objcopy -O binary --only-section=__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen "$NEW" "$W/new.bin"
python3 -I "$T/split_zebin.py" "$W/old.bin" "$W/old"
python3 -I "$T/split_zebin.py" "$W/new.bin" "$W/new"
python3 -I "$T/asmcmp.py" "$W/old.bin" "$W/new.bin" "$W/asm" > "$W/code.txt"
python3 -I "$T/zeinfo_kernels.py" "$W/old" "$W/new" > "$W/info.txt"
tail -n 1 "$W/code.txt"
head -n 1 "$W/info.txt"
grep -c '^DIFF kernels ' "$W/info.txt"
```

- `objcopy` takes the device images out of each program, `split_zebin.py` writes each image to a file, `asmcmp.py` compares the instructions and sizes, `zeinfo_kernels.py` the compiler's record of each kernel (spill size, registers, arguments).
- **First check that something was compared.** The tools do not fail on an empty comparison: given the programs themselves instead of the extracted files, they find 0 kernels, report no difference and exit with 0. The line of `asmcmp.py` must say `# kernels: 459` (all kernels of `sluice` today) and the line of `zeinfo_kernels.py` `ze_info blocks: 919 / 919`. With 0, nothing was compared and the result means nothing (a wrong file, or a JIT build). Any other number means that kernels were added or removed since this was written: find out which.
- **The kernels are the same** when `code differs` and `unpaired` are 0 and the last line, the number of kernels whose record differs, is 0. `equal once identifier moves masked` counts as the same: only the constants after the end of the kernel differ. `equal bytes: 459` can mean that the new compiler makes the same code, but a plain rebuild shows it too: make sure that `NEW` was built from nothing. The word `differ` in the line of `zeinfo_kernels.py` also counts differences in the names of argument types (lines `DIFF kernels_misc_info`), which do not matter. Go by these numbers, not by an exit status: the last `grep` exits with 1 when it counts 0.
- **Kernels that differ** are named in `$W/code.txt` (lines `CODE`: number, old and new size, name), with both listings in `$W/asm`, and in `$W/info.txt` (lines `DIFF kernels`). The update has then changed the GPU kernels.

The three Python tools are not in the tree today: `T` is an untracked evidence directory, which a clone of the repository does not have. A follow-up step is planned that puts a comparison tool into the tree; it replaces these commands. `asmcmp.py` needs the library `libiga64.so.2`, which `ocloc` uses too.

The results of this step are the same bit for bit: the dumps of the GPU forward and reference tests of antirez's and Unsloth's files (up to 20,000 tokens), DASLab IQ3_S and Qwen3.6 (`docs/roadmap/epic-evidence/BLT/B2/round-1/bits.md`).

The build times on the laptop (`-j4`, Unix Makefiles, fresh build directories, the model options set). "Before B1" and "after B1" are one session of 23 December 2026; "B2, before" (the tree after B1) and "B2, after" are one session of 24 December 2026, one run each (`docs/roadmap/epic-evidence/BLT/B1/round-1/build-times.md`, `.../BLT/B2/round-1/build-times.md`):

| | before B1 | after B1 | B2, before | B2, after |
|---|---|---|---|---|
| full build from nothing | 965 s | 490 s | 481 s | 89 s |
| touch `src/sampler.c`, build `sluice` | 52 s | 53 s | 52 s | 0.7 s |
| touch `src/sycl/kernels_misc.cpp`, build `sluice` | 56 s | 57 s | 56 s | 8.3 s |
| touch `tests/test_sampler.c`, build `test_sampler` | 45 s | 0.4 s | 0.3 s | 0.3 s |
| touch `src/model.h`, build `test_sampler` | 49 s | 4.0 s | 3.7 s | 4.4 s |
| touch `tests/test_sycl_kernels.cpp`, build `test_sycl_kernels` | | | 57 s | 5.1 s |

The slowest single change left is `src/sycl/kernels.cpp`: its device modules are compiled one after the other in its own compile (54.5 s in the experiment before this step, with `-fno-sycl-rdc` alone). A new run of `cmake` still links the device programs again (icpx's link dependency file names temporary files that are gone), which now takes about 4 s in all.

## Functional checks on an OpenCL CPU device (carl, Q4.10k-d-draft)

A machine without a Level Zero GPU can still run the kernels that need no matrix engine: `cpuh/build.sh OUT TEST.cpp` builds the kernel sources (`kernels*.cpp`, `sycl_guard.cpp`, `util.c`, `tables.c`) JIT with one module a kernel and a `sy_queue()` on the OpenCL CPU device (`cpuh/shim.cpp`); run with `ONEAPI_DEVICE_SELECTOR=opencl:cpu` after `source /opt/intel/oneapi/setvars.sh`. `joint_matrix` kernels cannot run there ("no matrix hardware"). It is a test harness, not a sluice build.

## Ubuntu container with oneAPI 2026.2 (checked 2 December 2026)

- Run `source /opt/intel/oneapi/setvars.sh` in the shell before `cmake` and `cmake --build`. The compiler is `icpx` 2026.2.1 and the runtime is `libsycl.so.9`. A binary that an older oneAPI built links `libsycl.so.8` and does not start, so build again from nothing, in a new build directory.
- The ahead-of-time device code needs the program `ocloc`. It is in the package `intel-ocloc`. Without it, the build stops with `ocloc tool could not be found`. After you change the GPU runtime, build again from nothing (a new build directory, or `cmake --build build -j4 --clean-first`), so that the device code comes from the new `ocloc`: a plain rebuild keeps the old kernels. Keep the old `sluice`: after any update of the compiler or of `ocloc`, compare the kernels with it ([the device compile](#the-device-compile)).
- The GPU runtime of Ubuntu 26.04 itself (compute-runtime 26.05.37020, driver 1.14.37020) gives wrong results here. With it, `sycl_kernels` fails the q8_0 quantization check (64 values differ), `reference_gpu` is below the noise floor, `sycl_gpu` stops with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, and some tests crash at exit.
- The PPA `ppa:kobuk-team/intel-graphics` provides both the GPU runtime (26.40.40196.15, driver 1.18.40196) and a newer Level Zero loader (`libze1` and `libze-dev` 1.34.0). Install all of them:

  ```sh
  sudo add-apt-repository ppa:kobuk-team/intel-graphics
  sudo apt update
  sudo apt install libze-intel-gpu1 intel-opencl-icd intel-ocloc libze1 libze-dev
  ```

  Then build sluice again from nothing, as above. With these versions, all tests of the SYCL build pass (`ctest -N` in the build directory lists them; 62 with `-DSLUICE_TEST_MODEL` and `-DSLUICE_TEST_MODEL_QWEN4` set, December 2026), and the golden outputs of the GPU path are identical to the earlier ones.
- Make sure of the versions: `sycl-ls` must list the `level_zero:gpu` device with a driver version of 1.18.40196 or newer, and `dpkg -l libze1` must show 1.34 or newer.
- The loader matters. With the PPA GPU runtime but the loader 1.28.2 of Ubuntu, the test `sycl_mem` crashes with a segmentation fault after the line `A allocator: ok`. The crash is a call of a null function pointer in the v2 adapter of oneAPI 2026.2 (`libur_adapter_level_zero_v2.so.0`, `ur_command_list_manager::queryGraphCaptureActive`). The adapter calls `zeCommandListIsGraphCaptureEnabledExp`, a function of the graph extension that the old loader does not know. `SYCL_UR_USE_LEVEL_ZERO_V2=0` (the older adapter) avoided the crash. The legacy driver (24.35) was not the cause.
- `tools/sycl/min_v2.cpp` is kept as a reproducer of that crash. It is not part of the build. Build it with `icpx -fsycl tools/sycl/min_v2.cpp -lze_loader -o build/min_v2` and run `build/min_v2 import`. It prints `step 2 (imported region): ok` with a good loader.
- The test `mem_report` needs numbers with a decimal point. `tests/test_mem_report.sh` sets `LC_ALL=C` and forces numeric comparisons, because the default `awk` of Ubuntu (`mawk`) otherwise reads `10.97` as 10 in an Italian locale and compares fields as text.
- In a container, the cgroup path of the process can start with `/..`. The governor of sluice then finds the host's cgroup tree through `/proc/self/mountinfo` (see [model core](model.md)) and reads the limits of the scope as on the host. If it cannot, it prints one warning and uses the limit of the namespace root and the available memory. The test `governor_cgroup` runs its full limit check in the container (it prints `SKIPPED` and ends with code 77, which ctest shows as skipped, if it cannot find the cgroup directory). `cgroup_escape` tests the lookup with fake trees.
