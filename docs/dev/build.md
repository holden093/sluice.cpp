# Build

sluice builds two ways: the default SYCL build (`SLUICE_SYCL=ON`) and a CPU-only build (`-DSLUICE_SYCL=OFF`). This file covers SYCL and CPU-only builds, oneAPI discovery, the RPATH the binary carries so it runs with no extra environment, the flags the measured results depend on, and the AOT target with its JIT fallback. Operator setup and run procedures are in [runbook](../runbook/README.md); the measurements quoted here are in [../results.md](../results.md).

## Default SYCL build and oneAPI discovery

`src/sycl/`: The default build (`SLUICE_SYCL=ON`; a plain `cmake -S . -B build` finds the oneAPI `icpx` (`SLUICE_ONEAPI_ROOT`, `$ONEAPI_ROOT`, `/opt/intel/oneapi`, then `PATH`), the compiler's lib directory, `libumf`, `libhwloc` and the Level Zero loader, and stops with a message naming what is missing; `-DSLUICE_SYCL=OFF` builds a CPU-only sluice with `gpu_stub.c`; the binary carries the oneAPI lib directories as RPATH (`--disable-new-dtags`) and links `libumf`/`libhwloc` itself, so it runs without `LD_LIBRARY_PATH`; `tools/sycl/container_build.sh` reproduces the container build; C by gcc and the icpx link with `-no-intel-lib=libimf`, or glibc `expf` is replaced and results change).

That build leaves the executable in the build directory. Run it as `build/sluice` (the RPATH finds the oneAPI libraries).

## The server core, the agent and the fuzz tests

Three parts of the tree need neither oneAPI nor AVX-VNNI-INT8 / AVX-VNNI:

- `-DSLUICE_SERVER_CORE_ONLY=ON` builds only `src/server/` (the HTTP server core with its stand-in engine) and its tests, the fuzz replays of the engine parsers (`cmake/fuzz_parsers.cmake`) and, with `-DSLUICE_AGENT=ON`, the agent and its tests (`cmake/agent.cmake`, `cmake/fuzz_agent.cmake`). No engine source is compiled, so any x86-64 machine with a C compiler and Python 3 can build and test it (the agent of such a build needs nothing special of the CPU, and its [CPU check](#the-cpu-check-at-the-start) asks for nothing): `cmake -S . -B build-core -DSLUICE_SERVER_CORE_ONLY=ON -DSLUICE_AGENT=ON && cmake --build build-core -j4 && ctest --test-dir build-core`. `-DSLUICE_SANITIZE=address,undefined` makes a checking build (core-only builds only).
- `-DSLUICE_AGENT` (ON by default; OFF leaves the agent out) builds `sluice-agent`, its tests and the fuzz replays of its input handling next to the full program. The agent runs commands in a sandbox of `bubblewrap` (`bwrap`), so the tests that run commands (`agent_command`, `agent_cmd`) need it installed.
- The fuzz replay tests of the engine parsers, `bpe_merge_diff`, `bpe_merge_speed`, `gguf_refusals`, and `sluice_refusals` are in every build (`cmake/fuzz_parsers.cmake`; `-DSLUICE_SERVER_FUZZ=ON` with clang also builds the libFuzzer executables; [fuzzing.md](fuzzing.md)).
- `sluice-download` (`cmake/download.cmake`) is a standalone C program built in both full and core-only builds with no dependency on the engine, server, or agent. `-DSLUICE_DOWNLOAD_CURL` (ON by default) enables `http://` and `https://` transport when `libcurl` is found (`SLUICE_HAVE_CURL`); when `libcurl` is absent or the option is `OFF`, configure emits a status notice and builds `sluice-download` with `file:///` transport only.
- `-DSLUICE_NPU` (`OFF` by default; `cmake/npu.cmake`) builds the standalone Intel NPU 4 Phase 0 benchmark tool `npu_bench` (`tools/npu/`), which requires `-DSLUICE_SYCL=ON` and uses Level Zero `ZE_extension_graph` (`NGRAPH_LITE`) with zero OpenVINO runtime dependency. Normal builds leave it off.

The server core's own tests are registered by `-DSLUICE_SERVER_CORE_ONLY=ON` builds only; run that build beside the full one.

## The CPU target (`SLUICE_MARCH`)

Every source of a full build is compiled with `-march=${SLUICE_MARCH}`, with one exception: `src/cpu_check.c` ([the CPU check](#the-cpu-check-at-the-start)). The default is `native`, so the build and the results on the laptop are what they were. The CPU kernels need AVX2, FMA, F16C, and either AVX-VNNI-INT8 or AVX-VNNI. On CPUs with AVX-VNNI only (such as Raptor Lake / Alder Lake), `dp_i8_i8` in `src/quant.c` computes exact signed `int8 × int8` dot products via `_mm256_dpbusd_epi32` with an `0x80` bias shift and subtraction. A machine that lacks AVX-VNNI-INT8 can still compile for Lunar Lake with `-DSLUICE_MARCH=lunarlake` (the name that gcc accepts for the laptop's CPU; check `gcc -march=lunarlake -dM -E - </dev/null | grep AVXVNNIINT8`), and run those binaries under an emulator such as Intel SDE (`sde64 -lnl -- ./test`; the test scripts that take `SLUICE_TEST_EMULATOR='sde64 -lnl --'`, such as `q4_tiny`, put it in front of `sluice`). A build for another target than the machine's own is for tests, with one exception: [the package](#the-package) is built with `-DSLUICE_MARCH=lunarlake`, for laptops with that CPU. Speeds measured under an emulator or on another CPU are not the laptop's.

## The CPU check at the start

The first statement of `main` in `sluice`, `sluice-server` and `sluice-agent` is `cpu_check(NAME, CPU_NEEDED)` (`src/cpu_check.c`, `src/cpu_check.h`). It reads the CPU with `cpuid` and `xgetbv`. When something is missing, it prints one line to the error output and ends the program with status 7 (`CPU_CHECK_STATUS`):

    error: sluice needs a CPU with AVX2, FMA, F16C and AVX-VNNI-INT8; missing here: AVX-VNNI-INT8

- **What it asks for** is what the program was compiled for. The header computes `CPU_NEEDED` from the compiler's own macros (`__AVX__`, `__AVX2__`, `__FMA__`, `__F16C__`, and `__AVXVNNIINT8__` when defined, else `__AVXVNNI__`) in the file that includes it. In a full build all five are set (`CPU_AVXVNNIINT8` on Lunar Lake targets, `CPU_AVXVNNI` on AVX-VNNI-only targets via CPUID leaf 7 subleaf 1 EAX bit 4). `__AVX__` stands for the AVX registers, which the operating system must save. A core-only build sets no `-march`, so its agent asks for nothing and runs on any x86-64 CPU.
- **Its own flag.** `src/cpu_check.c` is compiled with `-march=x86-64`, set in `cmake/cpu_check.cmake`. The option comes after `-march=${SLUICE_MARCH}`, and gcc takes the last one. The file stops the compile with `#error` when it is compiled for more. It calls no other function of the tree, because those are compiled for the high target.
- **No way around it.** No option and no environment variable skips the check. A full build for another target (`-DSLUICE_MARCH=lunarlake` on a machine without AVX-VNNI-INT8) needs the emulator for every start of a program, also for `--help`. Tests that start a program without the emulator fail there. Among them are `tui_refuse`, the `agent_*` tests that start the agent, and `package`, whose agent part always starts without it. `version`, `doc_flags`, `doc_flags_server`, and the other tests that take [`SLUICE_TEST_LAUNCHER`](testing.md#the-real-engines-tests-m2p-a-no-model-file) fail when it is not set. The tests of the agent run without the emulator in a core-only build.
- **The limit.** The check covers a CPU that has AVX and lacks another of the features. It does not cover `sluice` and `sluice-server` of the SYCL (default) build when the CPU has no AVX, or when the operating system does not switch AVX on: they then end with an illegal instruction (SIGILL) and print nothing. The likely cause is that C++ constructors with AVX instructions run before `main`. This was measured with `--help` under QEMU, which emulates the CPU in software; no real CPU without the features was tried:

  | Programs | AVX on, another feature missing | No AVX, or AVX not switched on by the system |
  |---|---|---|
  | SYCL build: `sluice`, `sluice-server` | the line, status 7 | SIGILL, no output |
  | SYCL build: `sluice-agent` | the line, status 7 | the line, status 7 |
  | CPU-only build: all three | the line, status 7 | the line, status 7 |
  | Core-only build: `sluice-agent` | runs | runs |

  The check also knows only these five features: a `-march` for a CPU with more (AVX-512, for example) can use instructions that it does not ask for.

The tests are `cpu_check` and `cpu_check_start` ([testing](testing.md#the-cpu-check-cpu_check-cpu_check_start)).

## The version

The version stands in one place in the code: the line `set(SLUICE_VERSION ...)` near the top of `CMakeLists.txt`. Every `project()` call takes it. It reaches C as the compile definition `SLUICE_VERSION` of the four `main` files: `src/main.c` and `bridge/server_main.c` (set in `CMakeLists.txt`), `src/agent/main.c` (set in `cmake/agent.cmake`), and `src/download/main.c` (set in `cmake/download.cmake`). `--version` of `sluice`, `sluice-server`, `sluice-agent` and `sluice-download` prints the name and this version on one line and exits with status 0. The CPU check comes before it for `sluice`, `sluice-server` and `sluice-agent`.

A new version needs two edits: this line, and a heading `## N.N.N` with that version in [CHANGELOG.md](../../CHANGELOG.md). The tests `version` (`sluice` and `sluice-server`, full builds) and `agent_version` (every build with the agent) compare what the programs print with the version that CMake passes, and fail when the heading is missing (`tests/test_version.sh`, no model).

## The package

One command makes the tarball of the precompiled programs:

```sh
tools/package.sh            # or: tools/package.sh BUILD_DIR
```

It builds `sluice`, `sluice-server`, `sluice-agent` and `sluice-download` from nothing in `build/package` (the directory must be empty or absent), installs them, checks the result and writes `build/package/sluice-<version>-linux-x86_64-lunarlake.tar.gz`. It prints the size and the sha256, and a warning when the source tree has changes that are not committed. Commit first: the tarball is then the state of a commit. How to install it: [Install from the tarball](../runbook/setup.md#install-from-the-tarball).

**The project publishes no binary**, because `sluice` and `sluice-server` contain code of Intel's compiler library `libirc`. It publishes the source; build the tarball yourself. `icpx` links 13 members of its static library `libirc.a` into both (Intel's `memcpy` and `memset` and their CPU detection, 67,745 bytes in memory). The C++ files that `icpx` compiles call them (`_intel_fast_memcpy`, `_intel_fast_memset`, `__cpu_core_type`, `__detect_cpu_core_type`). Intel's list of redistributable files (`credist.txt`) names `libirc.so` and no static library. `libsvml.a`, `libirng.a`, `libirc_s.a` and `libsycl-devicelib-host.a` are opened by the linker and give nothing. A link of `sluice` with `-no-intel-lib` in place of `-no-intel-lib=libimf` fails, because the compiled files need those four functions. Besides `libirc.a`, the programs contain functions from the SYCL headers, and the compile of the GPU code links Intel's device libraries; whether code of these stays in the finished kernels is not known. `sluice-agent` and `sluice-download` are built by gcc and contain nothing of Intel. Read from the link maps of the GPU build, 25 December 2026, icpx 2026.2.1.

**What the tarball holds** is listed in one place, `tools/package_files.txt`: the four programs, the profiles and the hot list, the agent's files, the model catalog, `CHANGELOG.md`, the licence and the notices of the code in `third_party/`, and a `README` made from `tools/package_README.txt`. The script stops when the installed files are not exactly these. It holds no library: Intel's runtime, the Level Zero loader and the GPU driver are packages that the user installs.

**The install rules** are those of `cmake --install`: the programs go to `bin/`, the data to `share/sluice/`, the texts to `share/doc/sluice/`. `cmake --install` does not build; the four programs must exist.

**The option `SLUICE_PACKAGE`** (OFF by default) leaves out the three paths of the source tree that the programs otherwise hold: `SLUICE_PROFILE_SRC_DIR` (`src/profile.c`), `SLUICE_AGENT_MODELS_DIR` (`src/agent/prompt.c`), and `SLUICE_CATALOG_SRC_DIR` (`src/download/catalog.c`). With it, a program finds its data only relative to its own place, or where the environment says. Its `sluice` and `sluice-server` find no profile in the build tree without `SLUICE_PROFILE_DIR`. The option also leaves out the test `package`.

**What is fixed, and why:**

- `-DSLUICE_MARCH=lunarlake`, and GPU code for `intel_gpu_lnl_m` only. With `native`, gcc compiled the C code for another CPU name on the laptop (`arrowlake-s`). (Pre-`.sluice` v1 record, 25 December 2026: the packaged `sluice` passed `q4_tiny`, and its 459 kernels and those of `sluice-server` matched the normal build.)
- The compiler is `/opt/intel/oneapi/compiler/2026.2/bin/icpx`, named in the script, because the RPATH follows the path of the compiler. A configure that searches for `icpx` can find `compiler/latest`, and the tarball would then depend on the shell that made it. The oneAPI version stands once, at the top of the script.
- The RPATH is the absolute list `/opt/intel/oneapi/compiler/2026.2/lib`, `/opt/intel/oneapi/umf/latest/lib`, `/opt/intel/oneapi/tcm/latest/lib`, because Intel's packages install themselves there. `sluice-agent` and `sluice-download` have none.
- cmake and the compilers run with a clean environment (`env -i`), so `setvars.sh` is not needed and changes nothing.
- The programs are not stripped: `kernel_compare.py` and a crash report need them as they were built.

**What is reproducible.** Two runs on the same machine, from the same source tree into two build directories, gave the same tarball, byte for byte (25 December 2026). The names in it are sorted, the owner is 0/0, the modes are fixed, and all times are that of the last commit (or `SOURCE_DATE_EPOCH`). Not tried: a source tree at another path, another machine, other versions of the compilers, `ocloc`, tar or gzip.

**`--cpu-only`** builds without the GPU part and without oneAPI and adds `-cpu` to the name. It is for the test `package` ([testing](testing.md#the-package-package)), which runs the whole script this way. Do not use that tarball for anything else: its programs do not use the GPU.

## The setup script

`tools/setup.sh` is the published way to get sluice: on Ubuntu 26.04 it installs the packages and builds sluice from the source tree (route `build`), or installs only the runtime packages for a tarball that the user built on another machine (route `runtime`). How to use it, its options and its exit statuses: [Check the prerequisites](../runbook/setup.md#check-the-prerequisites). Its messages: [Troubleshoot](../runbook/troubleshooting.md#the-setup-script-stops).

**Not verified** (25 December 2026): no installation on a fresh system, no run as root, and the installation part of neither route. What was run for real on the laptop, where every package was installed already: the report, the version check, and the configure and build of the route `build`. The test `setup` ([testing](testing.md#the-setup-script-setup)) runs the installation of both routes, with stand-in programs only. On 25 December 2026, apt simulated both install lines (`apt-get -s`, a simulation and not an installation) with the package lists that the laptop had, on an empty package database: all pinned versions were chosen, with no removal and no downgrade; 209 packages and about 1.25 GB to download for the route `build`, 27 packages for the route `runtime`.

**The pinned block.** Every version number of the script stands in one block at its top: the system, the oneAPI release, each package with its version, Intel's key and repository, the PPA. The versions are those of the laptop on which sluice was tested. Three facts explain its form:

- Intel's packages depend on "this version or a later one" of each other. A pin on `intel-oneapi-compiler-dpcpp-cpp-2026.2`, which holds no compiler itself, would not hold `icpx` at that version. So the block names each package of the compiler that the build or the programs use a file of; `icpx` itself is in `intel-oneapi-dpcpp-cpp-2026.2`.
- The names contain `2026.2`, because a name without it moves to the next release.
- `intel-opencl-icd` (Intel's OpenCL driver) is not in it: sluice, its build and its tests use the Level Zero driver, and the tests on an OpenCL CPU device use the one of oneAPI.

**The version rule.** The script installs exactly `package=version`. It stops with status 4 when a newer version is installed, or when the package sources do not offer the pinned one. Intel's repository keeps older versions; the PPA offered only one version of each package when this was written, so its next update makes the script stop. `--allow-newer` then takes the newer version and says that the combination was not tested. It never takes an older one, and it does not apply to the packages with `2026.2` in their names, because the RPATH and the script need that release. When a run would change the compiler, `intel-ocloc` or `libigc2`, the script does not build in a directory that holds a build (status 6): the old program is needed for the comparison of [the device compile](#the-device-compile).

**An update of the compiler or the driver** follows the rule of [the device compile](#the-device-compile) first. Then change together: the block of `tools/setup.sh`; the lists `tests/data/setup_build.txt` and `tests/data/setup_runtime.txt`, by hand; the manual commands in [setup.md](../runbook/setup.md#check-the-prerequisites); the versions in this file; `oneapi` in `tools/package.sh`; and `FROM` in `Containerfile` when the system changes. The test `setup` fails when the script, the lists, the manual commands, `tools/package.sh` and `Containerfile` do not agree. It does not read the versions in this file. When Intel changes the keys in its key file, the script stops with status 5: check the new fingerprints with Intel before you change the block.

**One source for the commands.** `--dry-run` prints the same strings that a run executes. The test `setup` compares the commands that a run of each route executes with the lists, from the first to the last. The configure command uses the clean environment and the compiler path of [the package](#the-package), but `SLUICE_MARCH` stays `native`: this build is for the machine that makes it.

## The Containerfile

**Nobody has built or run this image yet. The author's run is its first test.** `Containerfile` takes Ubuntu 26.04, copies the source tree (`.containerignore` leaves out the git data, the builds, the models and the reference checkouts), runs `tools/setup.sh --route build --yes` as root and then changes to a user without root rights. The models are a volume, not a part of the image.

```sh
podman build -t sluice .
podman run --rm -it --device /dev/dri --group-add keep-groups --security-opt label=disable --ulimit memlock=-1 \
    -v "$PWD/models:/sluice/models:ro" sluice build/sluice-cli
```

- The build is for the CPU of the machine that builds the image (`-march=native`). Build it on the laptop that will run it.
- `--device`, `--group-add` and `--security-opt` are those of `tools/sycl/container_build.sh`: they give the container the GPU and the volume.
- `--ulimit memlock=-1` is there because sluice locks its memory. Rootless podman cannot go above the hard limit of your own user (`ulimit -Hl`).
- The sandbox of `sluice-agent` was not tried in a container: `bubblewrap` needs user namespaces there.
- The base image has no digest: a digest would freeze the system without its security updates. The script pins the versions that the results depend on.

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

What the copied images cost is file size, in tests and tools only. (BLT B2 measurement, 24 December 2026, pre-`.sluice` v1: of the 29 device programs that `all` built, 19 including `sluice` and `sluice-server` carried the same kernels as before; the other 10 gained kernels, 9 of them 26 to 43 kernels and 1.1 to 2.4 MB.) A tool that compiles a library kernel itself (`lp_flash_bench`, 9 kernels) carries a second copy of it. No program was seen to start slower: `sluice` carries the same kernels, and its time to the first token was not longer; three of the grown tests, 12 runs each against the build before, differed by -2, +4 and +28 ms in the median whole run of 0.6 to 0.8 s, inside the spread of the runs (`docs/roadmap/epic-evidence/BLT/B2/round-2/tests-note.md`).

A new program that links `sluicecore` is one more name in one of the two lists: in `SLUICE_DEVICE_PROGRAMS` if it launches a kernel (it then gets the device link), otherwise in `SLUICE_HOST_PROGRAMS`. Configure stops, naming the program, for a program in neither list or in both, for a program of `SLUICE_HOST_PROGRAMS` that compiles SYCL code of its own (`-fsycl` in the program's or one of its sources' `COMPILE_OPTIONS`, also inside a generator expression; `add_compile_options` fills them), and, in a SYCL build, for a program of `SLUICE_HOST_PROGRAMS` built from `src/main.c` or `bridge/server_main.c` (`sluice`, `sluice-server` and their test twins). A host program that launches a kernel has no device image and crashes at its first launch; the test `link_classes` ([testing](testing.md#the-device-link-guard-link_classes-blt-b1)) checks the built programs against the lists, and requires `sluice` and `sluice-server` to carry their device image whatever the lists say. A C program that asks for the GPU (`.gpu = 1`) but is put in `SLUICE_HOST_PROGRAMS` is seen by neither check: only its own GPU test catches it (it crashes). Nor is a host program that gets `-fsycl` through an INTERFACE library it links (that library's `INTERFACE_COMPILE_OPTIONS`): configure reads only the program's and its sources' `COMPILE_OPTIONS`, and the option reaches the compile but not the link, so the program is linked without the device link, `ld` drops the compiled device code and the program carries no device image, like a correct host program; only its own GPU test catches it, if it has kernels of its own. `-fsycl` in `CMAKE_CXX_FLAGS` reaches the link as well: every host program then gets a JIT device image, and `link_classes` fails. The check is deferred to the end of the top-level directory, so it also sees targets that a deferred call defines (`cmake/q4_3.cmake`).

## The device compile

In an ahead-of-time build (`SLUICE_SYCL_TARGET` set, the default) the `src/sycl` units of `sluicecore` (currently 15 units: `sycl_mem.cpp`, `kernels.cpp`, `kernels_xe2.cpp`, `kernels_misc.cpp`, `kernels_attn.cpp`, `kernels_pack.cpp`, `kernels_bf16.cpp`, `kernels_lp.cpp`, `kernels_lora.cpp`, `lp_sparse.cpp`, `kernels_steer.cpp`, `kernels_nemochonk.cpp`, `kernels_dsa.cpp`, `sycl_guard.cpp`, `gpu_sycl.cpp`; 11 units at the time of the 24 December 2026 BLT B2 measurement) are compiled with `-fno-sycl-rdc -Xclang -fgpu-rdc`, added in one place, `cmake/device_link.cmake` (BLT B2, 24 December 2026).

- `-fno-sycl-rdc` turns off relocatable device code. The compiler then links the device code of each source file on its own, at the compile, runs `ocloc` there and stores the finished images in the object. A device link copies them. In the default mode every link takes the device code of all units together and compiles it again. The option forbids cross-TU `SYCL_EXTERNAL` definitions (a kernel that calls a device function of another source file); the tree has none (only the `__spirv_SDotKHR` intrinsic declaration in `src/sycl/kernels.cpp` and `src/sycl/kernels_xe2.cpp`).
- `-Xclang -fgpu-rdc` keeps the compiled code the same. `-fno-sycl-rdc` alone also gives the device compiler `-fno-gpu-rdc`, which changes the integer and address code of the device bitcode (its floating-point instructions stay the same, in the same order), and from there the compiled code of 28 of the 459 kernels of `sluice` (the dense attention, the routed-expert prompt kernels, the long-prompt attention, `attn_reduce<2>` and `pack_bf16`; three attention kernels spill more). With `-fgpu-rdc` given back, all 459 kernels have the same instructions, sizes and spills as before. The files are not byte-identical: four constants after the end of each kernel, which are never executed, the embedded SPIR-V and some names differ. The compiler's documentation describes `-fno-sycl-rdc`, but not this pair: `-Xclang` hands `-fgpu-rdc` to the compiler's internal front end, behind the driver's own choice. What the pair does was observed with icpx 2026.2.1 (`docs/roadmap/epic-evidence/BLT/B2/round-1/option.md`, `kernels.md`, `variants.md`).
- A JIT build has neither option: its images are not finished at the compile, so there is nothing to gain. Its compile commands are what they were.

**After ANY update of the compiler, of `ocloc` or of `libigc`, compare the kernels with those of the build before**, with one command: `tools/sycl/kernel_compare.py`. The test `link_classes` ([testing](testing.md#the-device-link-guard-link_classes-blt-b1)) sees the options, NOT the compiled code. Do not rely on the result tests to notice a change of the kernels: without `-Xclang -fgpu-rdc` 28 kernels have other code, yet `sycl_kernels` passed and the dumps of the 1,314-token Qwen4 prompt stayed equal (the two pre-`.sluice` v1 checks that were run).

**The rule:** after an update of `ocloc`, `libigc` or the compiler in place, build again: a plain rebuild compiles the GPU kernels again; after a oneAPI installed into a new directory, use a new build directory: the old one can keep the old compiler. When in doubt, use a new build directory. In both cases then compare the kernels.

In place (for example a package update of `ocloc` and `libigc`): copy the old `sluice` first, then build in the same directory:

```sh
[ -e build/sluice.old ] || cp build/sluice build/sluice.old      # before you build with the new version
cmake --build build -j4
OLD=build/sluice.old
NEW=build/sluice
python3 tools/sycl/kernel_compare.py "$OLD" "$NEW"
```

The first line keeps a copy that is already there, so you can run the block again. Delete `build/sluice.old` after `PASS` (with the byte-equal `WARNING`, only after you compared again as it says), or after `FAIL` when the GPU tests passed: a file that stays would be taken as the old program at the next update.

A oneAPI in a new directory (a new version of oneAPI usually is): a build directory that was configured after `setvars.sh` names the versioned compiler (`compiler/2026.2/bin/icpx`, `SLUICE_ICPX` in `CMakeCache.txt`) and stays with it: a plain rebuild then compiled no unit, also after a new `cmake`. (Configured without `setvars.sh` it can name `compiler/latest` and follow the moved link.) Use a new build directory, with the configure options of the old one:

```sh
cmake -S . -B build-new
cmake --build build-new -j4
OLD=build/sluice
NEW=build-new/sluice
python3 tools/sycl/kernel_compare.py "$OLD" "$NEW"
```

- **PASS** (exit status 0): every kernel of both programs was compared and has the same code, size, spills, arguments and constant data (kernel count varies by build configuration; 579 in the pre-`.sluice` v1 build). Four words after the end of each kernel, which are never executed, may differ.
- **FAIL** (exit status 1): a kernel differs (the tool names it and says what differs), a kernel is in one program only, or there was nothing to compare: the same file twice, a host program, a JIT build. When kernels differ, the new compiler made other code: that is not an error by itself, but these kernels are not the ones that were tested. Run the GPU tests before you trust the build: configure `DIR` with `-DSLUICE_TEST_MODEL_QWEN4=$PWD/models/qwen4-35b-a3b/Qwen4-35B-A3B-XE2-Q3_L-D8.sluice` and `-DSLUICE_TEST_NGRAM_TABLE=$PWD/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-BF16.gguf`, rebuild (`cmake --build DIR -j4`), and run the parity suite (`sycl_xe2`, `sycl_sluice_e2e`, `q4_gpu_forward_*`, `q4_gpu_gen`, `sycl_kernels_hc`, `sycl_kernels`, `sycl_gpu`). This does not change `sluice`. More: [Run the tests](../runbook/tests.md#run-the-tests). When the tool compared nothing, or cannot read a part of a program, the comparison went wrong: check the two paths.
- **WARNING: every kernel is byte-equal**, also the four words. A rebuild with the same compiler gives this. After an update it can mean that the build kept the old kernels: compare `device_compiler.txt` (below) of the build directory of the NEW program with the installed versions, build NEW from nothing (in a new build directory; after an update in place also with `cmake --build build -j4 --clean-first`) and compare again.

**The build notices** device-compiler updates automatically: every ahead-of-time build first runs `cmake/device_compiler.cmake` (a rule of `sluicecore`, about 50 ms). It records in `device_compiler.txt` in the build directory the version of `icpx`, of the `ocloc` that `icpx` calls (the first one in `PATH`) and of the library `libigc`, which generates the code and has a package of its own. The file is written only when a version changes, and the `src/sycl` objects depend on it: a plain `cmake --build build` then compiles all `src/sycl` units again (11 units at the time of the 24 December 2026 measurement; 15 units today). Measured with stand-in programs that report another version, with make and with Ninja (24 December 2026, target `sluice`): 11 units compiled and 34 runs of `ocloc` after a new version of any of the three, none compiled after no change.

**What it does not notice**, so that you must build from nothing: another program with the same version text; a oneAPI in a new directory (the rule above). Only the `src/sycl` units are compiled again: a test's or tool's own C++ files are not. A new GPU driver or Level Zero loader starts no compile either: it does not change the kernels in the built program. A JIT build has no such check: its kernels are compiled at run time.

The results of BLT B2 were bit-for-bit identical in the 24 December 2026 pre-`.sluice` v1 verification runs across the Qwen4 reference prompts up to 20,000 tokens (`docs/roadmap/epic-evidence/BLT/B2/round-1/bits.md`).

The build times on the laptop (`-j4`, Unix Makefiles, fresh build directories, the model options set). "Before B1" and "after B1" are one session of 23 December 2026; "B2, before" (the tree after B1) and "B2, after" are one session of 24 December 2026, one run each (`docs/roadmap/epic-evidence/BLT/B1/round-1/build-times.md`, `.../BLT/B2/round-1/build-times.md`):

| | before B1 | after B1 | B2, before | B2, after |
|---|---|---|---|---|
| full build from nothing | 965 s | 490 s | 481 s | 89 s |
| touch `src/sampler.c`, build `sluice` | 52 s | 53 s | 52 s | 0.7 s |
| touch `src/sycl/kernels_misc.cpp`, build `sluice` | 56 s | 57 s | 56 s | 8.3 s |
| touch `tests/test_sampler.c`, build `test_sampler` | 45 s | 0.4 s | 0.3 s | 0.3 s |
| touch `src/model.h`, build `test_sampler` | 49 s | 4.0 s | 3.7 s | 4.4 s |
| touch `tests/test_sycl_kernels.cpp`, build `test_sycl_kernels` | | | 57 s | 5.1 s |

The slowest single change left in the pre-`.sluice` v1 build was `src/sycl/kernels.cpp` (54.5 s in the BLT B2 experiment before stripping legacy GGUF quant kernels). Both `src/sycl/kernels.cpp` and `src/sycl/kernels_xe2.cpp` pass `-Xspirv-translator -spirv-ext=+SPV_KHR_integer_dot_product` so `dot4` emits packed 4x8-bit `__spirv_SDotKHR`. Every `cmake --build` links the device programs again, also when nothing changed (icpx's link dependency file names temporary files that are gone); this takes about 4 s in all in an ahead-of-time build, and about a minute in a JIT build. (Legacy CMake fragments `cmake/q4_12k.cmake`, `cmake/q4_7b.cmake`, `cmake/q4_8.cmake`, `cmake/q4_8d.cmake`, `cmake/q4_8e.cmake`, and `cmake/q4_daslab.cmake` were removed in `.sluice` v1.)

### Known build warnings (oneAPI 2026.2 / 2026.3 and `ocloc`)

Ahead-of-time builds with `icpx` 2026.2 (pinned on the laptop) or 2026.3 and `ocloc` emit the following warnings without changing compiled kernel code (none are suppressed with compiler flags or pragmas):

- **`-Wdeprecated-declarations` on `parallel_for` with `properties{grf_size<GRF>}`** (`src/sycl/kernels.cpp`, `kernels_attn.cpp`, `kernels_bf16.hpp`, `kernels_dsa.hpp`, `kernels_lp.cpp`, `kernels_lp_flash.hpp` — 6 files; `kernels_moe_gen.hpp` was removed in `.sluice` v1): oneAPI 2026.2 / 2026.3 deprecates passing kernel properties directly to `parallel_for`, while `launch_config` rejects `grf_size` because it is a compile-time property. Migrating to named kernel functors with `get(properties_tag)` would change the mangled kernel names compared by `kernel_compare.py` and needs checking on the pinned `icpx` 2026.2 toolchain.
- **`-Wignored-attributes` on `[[sycl::reqd_sub_group_size(16)]]`** (same six files): emitted whenever a kernel lambda carries both `sycl::reqd_sub_group_size` and kernel properties (`grf_size`), warning that any `sub_group_size` property in the list would be ignored (none is passed).
- **`-Wdeprecated-declarations` on `nd_item::barrier(sycl::access::fence_space::local_space)`** (`src/sycl/kernels_misc.cpp`, `kernels_nemochonk.cpp` — 2 files): kept as `it.barrier(local_space)` because replacing it with `sycl::group_barrier(it.get_group(), sycl::memory_scope::work_group)` adds a wider memory fence and changes 20 compiled kernels in `kernel_compare.py`.
- **`ocloc` / IGC `[lnl_m] warning:` messages (no source position)**:
  - `[RetryManager] Start recompilation of the kernel` (several matrix and attention kernels such as `skbf::gemm_direct`, `gdn_sg`, `mm_bf16_xmx`, `lp::score::idx_score_mx<lp::flash::Emu>`, and `nc_dsa::attn_mqa16<nc_dsa::Emu>`).
  - `compiled SIMD16 allocated ... regs and spilled around ...` (register-allocation notices from IGC on `attn_flash`; `src/sycl/kernels_xe2.cpp` compiles 50 of 50 kernels at `numGRF=128 spill=0`).
  - `Adding ... occurrences of additional control flow due to presence of generic address space operations` (emitted for `lp::flash::attn_tokens<lp::flash::Emu>`, `lp::score::idx_score_mx<lp::flash::Emu>`, and `nc_dsa::attn_mqa16<nc_dsa::Emu>`).

## Functional checks on an OpenCL CPU device (carl, Q4.10k-d-draft)

A machine without a Level Zero GPU can still run the kernels that need no matrix engine: `cpuh/build.sh OUT TEST.cpp` builds the kernel sources (`kernels*.cpp`, `sycl_guard.cpp`, `util.c`, `tables.c`) JIT with one module a kernel and a `sy_queue()` on the OpenCL CPU device (`cpuh/shim.cpp`); run with `ONEAPI_DEVICE_SELECTOR=opencl:cpu` after `source /opt/intel/oneapi/setvars.sh`. `joint_matrix` kernels cannot run there ("no matrix hardware"). It is a test harness, not a sluice build.

## Ubuntu container with oneAPI 2026.2 (checked 2 December 2026)

- [The setup script](#the-setup-script) installs these packages and builds, without `setvars.sh`. For a build by hand, run `source /opt/intel/oneapi/setvars.sh` in the shell before `cmake` and `cmake --build`, or use the commands of [setup.md](../runbook/setup.md#check-the-prerequisites). The compiler is `icpx` 2026.2.1 and the runtime is `libsycl.so.9`. A binary that an older oneAPI built links `libsycl.so.8` and does not start, so build again from nothing, in a new build directory.
- The ahead-of-time device code needs the program `ocloc`. It is in the package `intel-ocloc`. Without it, the build stops with `ocloc tool could not be found`. The rule for updates: after an update of `ocloc`, `libigc` or the compiler in place, build again: a plain rebuild compiles the GPU kernels again; after a oneAPI installed into a new directory, use a new build directory: the old one can keep the old compiler. Copy the old `sluice` first, and in both cases then compare the kernels with the old ones (`tools/sycl/kernel_compare.py`, [the device compile](#the-device-compile)).
- The GPU runtime of Ubuntu 26.04 itself (compute-runtime 26.05.37020, driver 1.14.37020) gives wrong results here. With it, `sycl_kernels` fails the q8_0 quantization check (64 values differ), `reference_gpu` is below the noise floor, `sycl_gpu` stops with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, and some tests crash at exit.
- The PPA `ppa:kobuk-team/intel-graphics` provides both the GPU runtime (26.40.40196.15, driver 1.18.40196) and a newer Level Zero loader (`libze1` and `libze-dev` 1.34.0). [The setup script](#the-setup-script) installs them from there; [setup.md](../runbook/setup.md#check-the-prerequisites) has the commands.

  Then build sluice again, as above. With these versions (and `intel-opencl-icd` of the same PPA, which was installed too), all tests of the SYCL build pass (`ctest -N` in the build directory lists them; 62 with `-DSLUICE_TEST_MODEL` and `-DSLUICE_TEST_MODEL_QWEN4` set, December 2026), and the golden outputs of the GPU path are identical to the earlier ones.
- Make sure of the versions: `sycl-ls` must list the `level_zero:gpu` device with a driver version of 1.18.40196 or newer, and `dpkg -l libze1` must show 1.34 or newer.
- The loader matters. With the PPA GPU runtime but the loader 1.28.2 of Ubuntu, the test `sycl_mem` crashes with a segmentation fault after the line `A allocator: ok`. The crash is a call of a null function pointer in the v2 adapter of oneAPI 2026.2 (`libur_adapter_level_zero_v2.so.0`, `ur_command_list_manager::queryGraphCaptureActive`). The adapter calls `zeCommandListIsGraphCaptureEnabledExp`, a function of the graph extension that the old loader does not know. `SYCL_UR_USE_LEVEL_ZERO_V2=0` (the older adapter) avoided the crash. The legacy driver (24.35) was not the cause.
- `tools/sycl/min_v2.cpp` is kept as a reproducer of that crash. It is not part of the build. Build it with `icpx -fsycl tools/sycl/min_v2.cpp -lze_loader -o build/min_v2` and run `build/min_v2 import`. It prints `step 2 (imported region): ok` with a good loader.
- The test `mem_report` needs numbers with a decimal point. `tests/test_mem_report.sh` sets `LC_ALL=C` and forces numeric comparisons, because the default `awk` of Ubuntu (`mawk`) otherwise reads `10.97` as 10 in an Italian locale and compares fields as text.
- In a container, the cgroup path of the process can start with `/..`. The governor of sluice then finds the host's cgroup tree through `/proc/self/mountinfo` (see [model core](model.md)) and reads the limits of the scope as on the host. If it cannot, it prints one warning and uses the limit of the namespace root and the available memory. The test `governor_cgroup` runs its full limit check in the container (it prints `SKIPPED` and ends with code 77, which ctest shows as skipped, if it cannot find the cgroup directory). `cgroup_escape` tests the lookup with fake trees.
