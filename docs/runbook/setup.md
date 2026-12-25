# Runbook: Set up sluice

## Check the prerequisites

1. Make sure that the machine runs Linux on an x86-64 CPU.
2. Make sure that the CPU has the flags that the build needs.

   ```sh
   gcc -march=native -Q --help=target | grep avxvnniint8
   grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx2|f16c|fma)$'
   ```

   The build needs AVX-VNNI-INT8 (the code uses `_mm256_dpbssd_epi32`), AVX2, F16C and FMA. The `gcc` command must print a line with `[enabled]`. On the test machine, the line is `-mavxvnniint8 [enabled]`. The second command must print `avx2`, `f16c` and `fma`.

   Do not test AVX-VNNI-INT8 through `/proc/cpuinfo`. On the test machine, the kernel lists `avx_vnni` and not `avx_vnni_int8`, but the feature is enabled.

   If the CPU lacks a feature, the build stops with a compiler error (the target option is not enabled for the intrinsic). The rest of this step is for programs that were built on another machine: those of a [tarball](setup.md#install-from-the-tarball) that you built, which are for Lunar Lake, or others that someone copied here.

   If the CPU has AVX but lacks another needed feature, the programs print `error: sluice needs a CPU with ...; missing here: ...` and end with exit code 7 ([Troubleshoot](troubleshooting.md#troubleshoot)).

   If a program ends with `Illegal instruction` and prints no message of its own, there are three possible causes:

   1. The CPU has no AVX. Use another machine.
   2. The system or the virtual machine does not switch AVX on. Switch it on there, or use another machine.
   3. The program was built for a newer CPU, with instructions that its check does not ask for. Build the programs on this machine.
3. Make sure that the build tools are present.

   ```sh
   cmake --version; gcc --version
   ls /opt/intel/oneapi/compiler/latest/bin/icpx; ls /usr/lib64/libze_loader.so.1 /usr/include/level_zero/ze_api.h
   ```

   The build needs these tools:

   - CMake 3.20 or newer.
   - A C11 compiler (gcc).
   - The Intel oneAPI DPC++ compiler `icpx` with its runtime and UMF. It can be in `/opt/intel/oneapi`, in the directory of `-DSLUICE_ONEAPI_ROOT=` or `$ONEAPI_ROOT`, or on `PATH`.
   - The Level Zero loader and headers (package `level-zero-devel` on Fedora).

   The paths above are the Fedora paths. If a tool is missing, `cmake -S . -B build` stops and names what it did not find. Without oneAPI, build a CPU-only sluice with `-DSLUICE_SYCL=OFF` ([Build](setup.md#build)). Every run is then on the CPU.
4. If you want the GPU path (the default), make sure that Level Zero sees the GPU.

   ```sh
   ls /dev/dri/renderD*; /opt/intel/oneapi/compiler/latest/bin/sycl-ls
   ```

   `sycl-ls` must list a `level_zero:gpu` device (on the test machine, the Arc 140V). sluice uses the first Level Zero GPU. The device code is compiled ahead of time for Lunar Lake / Xe2 (`SLUICE_SYCL_TARGET`, [Build](setup.md#build)).
5. On Ubuntu 26.04, make sure that the Intel GPU runtime and the Level Zero loader are the ones from the PPA. The packages of Ubuntu itself give wrong GPU results or a crash. Install the newer ones:

   ```sh
   sudo add-apt-repository ppa:kobuk-team/intel-graphics
   sudo apt update
   sudo apt install libze-intel-gpu1 intel-opencl-icd intel-ocloc libze1 libze-dev
   ```

   Then `sycl-ls` must show a driver version of 1.18.40196 or newer for the `level_zero:gpu` device, and `dpkg -l libze1` must show 1.34 or newer. If you built sluice before the change, copy the program first (`[ -e build/sluice.old ] || cp build/sluice build/sluice.old`: a copy that is already there stays). Delete `build/sluice.old` after `PASS` (with the byte-equal `WARNING`, only after you compared again as it says), or after `FAIL` when the GPU tests passed: a file that stays would be taken as the old program at the next update. The rule: after an update of `ocloc`, `libigc` or the compiler in place, build again: a plain rebuild compiles the GPU kernels again; after a oneAPI installed into a new directory, use a new build directory: the old one can keep the old compiler ([Build](setup.md#build)). When in doubt, use a new build directory. In both cases then compare the kernels with the old ones: `python3 tools/sycl/kernel_compare.py OLD NEW`. After an update in place the two programs are `build/sluice.old` and `build/sluice`; with a new build directory `build-new` they are `build/sluice` and `build-new/sluice`. `PASS`: the kernels are the same as in the old program: what was tested with it still holds. `FAIL` with named kernels: the new compiler made other code; that is not an error by itself, and after this change of `ocloc` it can happen. Run the GPU tests before you trust the build: `ctest --test-dir DIR -R '^(sycl_kernels|sycl_gpu|reference_gpu)$'`, where `DIR` is the build directory of the NEW program: `build` after an update in place, `build-new` when you used a new build directory (`build` then still tests the old program). Configure `DIR` with `-DSLUICE_TEST_MODEL=<gguf>` and build it again (`cmake --build DIR -j4`) first, if it was not built with that option: else ctest finds no tests, or not their programs. `<gguf>` is the Qwen3.6 file `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` ([supported files](../models/supported-files.md)) with its full path: `cmake -S . -B DIR -DSLUICE_TEST_MODEL=$PWD/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`. This does not change `sluice`. More: [Run the tests](tests.md#run-the-tests); `sycl_kernels` guards the numbers of the kernels. `FAIL` for another reason (nothing compared, the same file, a part that cannot be read): the comparison itself went wrong, check the two paths ([details](../dev/build.md#the-device-compile)). The package `intel-ocloc` is also needed for the ahead-of-time device code.
6. If the GPU is missing, sluice prints `note: no SYCL GPU (...), decoding on the CPU` and runs on the CPU. Add `--cpu` ([First run](setup.md#first-run)) to run on the CPU on purpose.
7. The slots of the routed experts and the activations are locked memory that Level Zero imports. If the imports fail, make sure that the locked-memory limit is high enough (`ulimit -l`).
8. Make sure that the disk has room for the model file (18.2 GB for the tested file).

   ```sh
   df -h models
   ```

9. Make sure that enough RAM is free.

   ```sh
   free -h
   ```

   The test machine has 32 GiB. sluice locks the memory that it uses (`mlock2`). If the lock fails, sluice prints `warning: mlock2 failed (...), memory can be swapped`. In that case, raise the locked-memory limit (`ulimit -l`) or accept that the system can swap the memory.

## Get the model file

The facts about the model (file name, size, checksum, profile, recommended settings) are on its page in [models](../models/README.md). This section shows the steps.

1. Use the file `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`. It is the only file that the project tests, and the tests expect it at `models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`.
2. Download the file `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (18.2 GB) from <https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/5bc3e238/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf> (the pinned revision; other files and their revisions: [supported files](../models/supported-files.md#download-pinned-revisions)). Put it in `models/`.
3. After the [Build](setup.md#build), make sure that the file is a readable GGUF file. Dump the token ids of a prompt.

   ```sh
   build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf -p "hello" --dump-tokens /dev/stdout
   ```

   The command reads the header and the tokenizer, prints the token ids (one per line), and exits without a load of the weights. If the file is not GGUF, the command stops with `error: <path> is not a GGUF file`. The check of the architecture (`only the qwen35moe architecture is supported`) happens when the model loads in a normal run.

## Build

1. Configure the build.

   ```sh
   cmake -S . -B build
   ```

   A plain configure builds the SYCL backend. It picks gcc for the C sources and `icpx` for `src/sycl/*.cpp`. It finds the oneAPI runtime and UMF. It sets the flags that the results depend on:

   - `-no-intel-lib=libimf`
   - `-foffload-fp32-prec-div` and `-foffload-fp32-prec-sqrt`
   - `-fp-model=precise`
   - ahead-of-time device code for `SLUICE_SYCL_TARGET` (default `intel_gpu_lnl_m`). The empty value `-DSLUICE_SYCL_TARGET=` gives a JIT build.

   Add `-DSLUICE_TEST_MODEL=<gguf>` for the model tests ([Run the tests](tests.md#run-the-tests)). Add `-DSLUICE_ONEAPI_ROOT=<dir>` to search another oneAPI install. If cmake does not find oneAPI, it stops with a message that names what is missing.

   For a CPU-only sluice without oneAPI, run `cmake -S . -B build -DSLUICE_SYCL=OFF`. This builds `src/sycl/gpu_stub.c` instead of the SYCL backend. The program then prints `note: this build has no GPU backend, decoding on the CPU`.

2. Build.

   ```sh
   cmake --build build
   ```

3. Make sure that `build/sluice` exists and that it prints the usage text when you run it without arguments.

   ```sh
   build/sluice
   ```

   `build/sluice --version` prints one line, the name and the version of the program, and exits. It needs no model.

4. The binary records the oneAPI library directories as an RPATH. It also links `libumf` and `libhwloc`, which the Level Zero adapter needs and cannot find otherwise. The binary therefore runs without `LD_LIBRARY_PATH`. Make sure of the RPATH with `readelf -d build/sluice | grep RPATH`.

   If you move the oneAPI install, configure again. If an older checkout made the build directory (its cache has the old option names), configure from scratch with `rm build/CMakeCache.txt`.

## Install from the tarball

This section is for a tarball that you built yourself with `tools/package.sh` ([how](../dev/build.md#the-package)), for example on another laptop. The project publishes no binary.

The tarball `sluice-<version>-linux-x86_64-lunarlake.tar.gz` holds the three programs with their data files. It is for a laptop with a Lunar Lake CPU and its GPU: the GPU code runs on no other GPU. The laptop on which you install it needs no compiler and no source tree.

1. Check the prerequisites: steps 1, 2 and 4 to 9 of [Check the prerequisites](setup.md#check-the-prerequisites). In step 2, the test with `gcc` needs gcc. Without gcc, start a program (step 4 below): it says what the CPU lacks. In step 4, `sycl-ls` belongs to Intel's compiler packages. If it is not installed, the first run shows whether sluice finds the GPU.
2. Install the runtime packages. They are not in the tarball. On Ubuntu 26.04:

   | Package | From | What the programs need from it |
   |---|---|---|
   | `intel-oneapi-compiler-dpcpp-cpp-runtime-2026.2` | Intel's oneAPI package repository | `libsycl.so.9`. Its dependencies bring the rest: `intel-oneapi-openmp-2026.2` (the loader and the adapters that find the GPU), `intel-oneapi-umf-1.2` (`libumf.so.1`) and `intel-oneapi-tcm-1.6` (`libhwloc.so.15`). |
   | `libze1`, 1.34 or newer | the PPA of step 5 of the prerequisites | `libze_loader.so.1`, the Level Zero loader. |
   | `libze-intel-gpu1`, 26.40 or newer | the same PPA | The GPU driver. |
   | `bubblewrap` | Ubuntu | `bwrap`, the sandbox of `sluice-agent`. |

   The package names and what depends on what were read on a machine that has the whole compiler installed. An installation of only these packages has not been tried.

   Intel's packages must be in `/opt/intel/oneapi`, where they install themselves. The programs look for the libraries in `/opt/intel/oneapi/compiler/2026.2/lib`, `/opt/intel/oneapi/umf/latest/lib` and `/opt/intel/oneapi/tcm/latest/lib`.
3. Copy the tarball to the laptop and unpack it.

   ```sh
   tar -xzf sluice-<version>-linux-x86_64-lunarlake.tar.gz
   cd sluice-<version>-linux-x86_64-lunarlake
   ```

   Keep the folders `bin/` and `share/` together: the programs find their profiles and the agent's files relative to `bin/`.
4. See whether a library is missing, and start the programs.

   ```sh
   ldd bin/sluice | grep 'not found'
   bin/sluice --version; bin/sluice-server --version; bin/sluice-agent --version
   ```

   The first command must print nothing. If it names a library, see `error while loading shared libraries` in [Troubleshoot](troubleshooting.md#troubleshoot).

   These commands do not show whether the Level Zero adapter (from `intel-oneapi-openmp-2026.2`) or the GPU driver is missing: the programs load these two only when they first use the GPU. The first run with a model (step 5) shows it. With the GPU, `sluice` prints a line `gpu         <device name> (SYCL), ...`. If it prints `note: no SYCL GPU (...), decoding on the CPU`, it runs on the CPU: see [The GPU is not found](troubleshooting.md#the-gpu-is-not-found).
5. [Get a model file](setup.md#get-the-model-file) and start a chat.

   ```sh
   bin/sluice -m <model file> --tui -P chat
   ```

   Everywhere in this guide, read `bin/sluice` for `build/sluice`, and the same for the other two programs. The settings file of the agent is `share/sluice/agent/qwen4.profile` in place of `src/agent/models/qwen4.profile`.

## First run

1. Run a short prompt with statistics.

   ```sh
   build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --chat -p "Why is the sky blue?" -n 128 --cache-mib 8192 --stats
   ```

2. If you have no usable GPU, add `--cpu`.
3. Read the start-up lines on stderr. A GPU run prints one line `gpu         <device name> (SYCL), <n> GiB activations, ...`.
4. Wait for the text. The first run reads experts from NVMe, so it is slower than later runs. The file system keeps no cache for these reads, because sluice reads with `O_DIRECT`.
5. Read the `--stats` block that follows the text. The table lists each line.

| Line | Meaning |
|---|---|
| `load` | Seconds to open the model and set up. |
| `first token` | Seconds from process start to the first generated token. |
| `prompt` | Prompt tokens, seconds and tokens per second. |
| `generation` | Generated tokens, seconds and tokens per second. |
| `resident` | GiB of fixed tensors and recurrent state held in RAM. |
| `cache` | GiB of the expert cache in use, and its size. |
| `experts` | Expert cache hit rate, with hits, misses and evictions. |
| `nvme reads` | GiB read from the drive, I/O seconds, and GB/s. |
| `prefetch` | Experts prefetched, GiB, seconds that the readers were busy, how many were used, and seconds that the decoding thread waited for unfinished reads (`waited`). The prefetch does not block the decoding thread. If `waited` is below the seconds, the reads overlapped GPU work. The value is 0 on the CPU path, for prompts under 1,024 tokens, and with `--mem-target-gib`. |
| `prompt`, `generation` (second pair) | Hit rate, GiB read and I/O seconds for each phase. |
| stage table | Seconds and share of the prompt and of generation per stage (`embed`, `routing`, `experts`, `shared`, `deltanet`, `attention`, `lm_head`, `io`, `gpu`, `sampling`, `other`, `mtp head`), then seven sub-timers in parentheses, which overlap the stages above: `(indexer)` (Qwen4's indexer), `(n-gram reads)` (the seconds of hashing and reading Qwen4's n-gram table rows: on the GPU this is work of the E-core worker, overlapped with the forward), `(n-gram wait)` (the wall time the forward was blocked waiting for n-gram rows), `(gdn update)`, `(attn scan)`, `(pool wake)` and `(pool wait)`. |
| `n-gram` (two lines, Qwen4 only) | The first: for the prompt and for generation, the n-gram table rows asked, how many were distinct and how many came from the row cache, the reads from the drive and their MiB, and for generation the reads and KiB per token. The second, `n-gram      prompt read-ahead: N batches from the read-ahead, M dropped`: how many prompt batches took their rows from the read-ahead (read during the batch before; GPU only) and how many read-aheads were dropped (the batch that came was not the one hinted, or a reset, a rollback or a loaded state came before it). |
| `pool` | Thread-pool runs and the percentage of time that the workers were busy, for prompt and generation. |
| `peak rss` | Highest resident memory of the process, in GiB. |
| `draft` | With `--draft-max`: drafted and accepted tokens and the acceptance rate. |
| `governor` | With `--mem-target-gib`, in one-shot runs only (`-p`, `-f`, `--tokens`). `-i` and `--tui` print no such line at exit. The line shows the target, the cache size now and at its lowest, the shrinks, the grows, and the highest process memory seen (RSS, plus the SYCL cache pieces, which are outside RSS). A second line gives the calls of the governor, its ticks (time spent to read the system) and how many times it resized the cache. |
| `pools` | The pools of the expert cache (layers with the same expert size share one pool): the slot limit of each pool out of its most. `(all)` means that the pool holds every expert of its layers. |
| `preload` | With expert counts in use: GiB preloaded and seconds. |
| `prompt cache reused` | With `--prompt-cache`: tokens reused, GiB written, seconds, checkpoints. |
| `memory by kind` | Where the memory is (printed after the stage table and in `/stats`). See the list below the table. |

The line `memory by kind` shows, for each kind, the GiB that are resident now and the GiB that are allocated. The kinds are:

- resident weights
- recurrent state
- the unused tail of the resident region (it is locked too)
- MTP head experts (with `--draft-max`)
- KV cache (the resident part grows with the context, because sluice locks only the pages that it touched)
- rollback snapshots (drafting). With the GPU backend, they are locked memory. They are listed as `snapshots (drafting, heap)`, and sluice does not count them as locked on `--cpu` and in a CPU-only build.
- expert cache
- activations (GPU)
- the scratch arena (a virtual reserve of 64 GiB)
- `other host buffers`. This counts the heap arrays of the model (attention scores, token list, layer, slot and schedule arrays, the cache maps) and of the GPU backend (heat, keys, handoff arrays).
- with `--prompt-cache`, the prompt-cache checkpoints

Two sum lines follow the kinds:

- The allocated bytes of the locked kinds against `VmLck`. A locked range counts whole in `VmLck`, so the two agree to the page (measured: +0.00 GiB).
- The resident bytes of all kinds against `VmRSS`, each with the difference. The `VmRSS` difference (about 0.2 to 0.3 GiB) is the memory that the report does not count: the tokenizer tables, the profile and the settings, the heap overhead of the C library, the binary and its libraries, the GPU runtime, and the page cache of file reads.

The last line counts the GPU imports (live regions, GiB, imported minus released). They are views of the locked memory above, not extra memory, and they equal `VmLck`.
