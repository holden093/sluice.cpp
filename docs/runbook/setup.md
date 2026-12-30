# Runbook: Set up sluice

This page walks you through installing prerequisites, building sluice, downloading Qwen4-35B-A3B (or Qwen3.6-35B-A3B), and running your first prompt. Run every command from the repository root folder.

## Check the prerequisites

### Fast path on Ubuntu 26.04

Run the setup script from the repository root:

```sh
tools/setup.sh
```

The script handles the system checks, installs the tested packages, and builds sluice for you. In order, it:

1. Displays your OS, CPU features, GPU device, locked-memory limit, and installed packages.
2. Asks which route you want: `build` installs compiler and runtime packages and builds from source; `runtime` installs only runtime packages for a [tarball](setup.md#install-from-the-tarball) built on another machine.
3. Prints every `sudo` command and asks once before running them (default is no).
4. Checks that the installed package versions match the tested ones.
5. For `build`, configures, compiles, and prints `--version` for `sluice`, `sluice-server`, and `sluice-agent`. It downloads no model.

The script never deletes files in an existing build directory. On a fresh system, the `build` route downloads about 1 GB (mostly Intel's compiler). Note that the full installation has not run on a fresh system yet.

| Option | Meaning |
|---|---|
| `--route build`, `--route runtime` | Pick the route without prompting. |
| `--build-dir DIR` | Build in `DIR` instead of `build` (with `--route build`). |
| `--yes` | Answer yes to every prompt. Requires `--route`. |
| `--allow-newer` | Accept a newer package when the pinned version is unavailable. That combination is untested. Never accepts an older version or another `2026.2` oneAPI release. |
| `--dry-run` | Print the fresh Ubuntu 26.04 commands and run nothing. Requires `--route`. |
| `-h`, `--help` | Print options, pinned versions, and exit codes. |

| Exit status | Meaning |
|---|---|
| 0 | Done, or nothing to do. |
| 1 | Unsupported machine, missing CPU feature, no `sudo`/root, or no source tree. |
| 2 | Wrong options. |
| 3 | Not confirmed, or missing `--route` / `--yes` without a terminal. |
| 4 | Offered package version does not match the pinned version. |
| 5 | A command failed (download, GPG fingerprint, `apt`, or `cmake`). |
| 6 | Build directory cannot be used. |

For script error messages, see [The setup script stops](troubleshooting.md#the-setup-script-stops).

### Manual installation on Ubuntu 26.04

These commands match `tools/setup.sh --dry-run --route build` (without `cd`). Run them from the repository root, stopping if any command fails:

```sh
sudo apt-get update
sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y ca-certificates curl gnupg software-properties-common
work=$(mktemp -d)
curl -fsSL -o "$work/intel.asc" https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB
[ "$(gpg --homedir "$work" --show-keys --with-colons "$work/intel.asc" | awk -F: '$1 == "fpr" { print $10 }' | xargs)" = 'BF4385F91CA5FC005AB39E1C1A8497B11911E097 52ABD6E87E421793971873FFACFA9FC57E6C5DBE E1BA4ECEFB0656C61BF9794936B9569B3F1A1BC7 6113D31362A0D280FC025AAB640736427872A220 E9BF0AFC46D6E8B7DA5882F1BAC6F0C353D04109' ] || { echo 'error: this is not the key file of Intel that sluice knows' >&2; rm -f "$work/intel.asc"; false; }
gpg --homedir "$work" --dearmor -o "$work/intel.gpg" "$work/intel.asc"
sudo install -m 644 "$work/intel.gpg" /usr/share/keyrings/oneapi-archive-keyring.gpg
echo 'deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main' | sudo tee /etc/apt/sources.list.d/oneAPI.list
rm -rf "$work"
sudo add-apt-repository -y ppa:kobuk-team/intel-graphics
sudo apt-get update
sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y intel-oneapi-compiler-dpcpp-cpp-runtime-2026.2=2026.2.1-990 intel-oneapi-compiler-shared-runtime-2026.2=2026.2.1-990 intel-oneapi-openmp-2026.2=2026.2.1-990 intel-oneapi-umf-1.2=1.2.0-116 intel-oneapi-tcm-1.6=1.6.0-178 libze1=1.34.0-1~26.04~ppa1 libze-intel-gpu1=26.40.40196.15-1~26.04~ppa1 libigc2=2.42.14-1~26.04 intel-oneapi-dpcpp-cpp-2026.2=2026.2.1-990 intel-oneapi-compiler-dpcpp-cpp-common-2026.2=2026.2.1-990 intel-oneapi-compiler-shared-2026.2=2026.2.1-990 intel-oneapi-compiler-shared-common-2026.2=2026.2.1-990 intel-ocloc=26.40.40196.15-1~26.04~ppa1 libze-dev=1.34.0-1~26.04~ppa1 bubblewrap cmake make gcc g++ git python3
env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$HOME" LC_ALL=C cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSLUICE_SYCL_TARGET=intel_gpu_lnl_m -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icpx
cmake --build build -j4
build/sluice --version
build/sluice-server --version
build/sluice-agent --version
```

The `gpg` check verifies Intel's signing key fingerprints before installing the keyring.

### Checking another Linux system

If you are not on Ubuntu 26.04, or want to check an existing setup, verify these items:

1. **OS and architecture:** Linux on x86-64.
2. **CPU instruction sets:** AVX2, FMA, F16C, and either AVX-VNNI-INT8 (`_mm256_dpbssd_epi32`) or AVX-VNNI (`_mm256_dpbusd_epi32`).

   ```sh
   LC_ALL=C gcc -march=native -Q --help=target | grep -E 'avxvnni(int8)?\b'
   grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx2|f16c|fma|avx_vnni)$'
   ```

   At least one of `-mavxvnniint8` or `-mavxvnni` must show `[enabled]` (do not rely on `/proc/cpuinfo` for AVX-VNNI-INT8, as the kernel often reports only `avx_vnni`). The second command must print `avx2`, `f16c`, and `fma`. On CPUs with AVX-VNNI only, sluice uses an exact fallback for signed 8-bit dot products.

   If you run binaries built on another machine (such as a [tarball](setup.md#install-from-the-tarball)):
   - On a CPU with AVX that lacks another needed feature, the programs print `error: sluice needs a CPU with ...; missing here: ...` and exit with status 7 ([Troubleshoot](troubleshooting.md#troubleshoot)).
   - If a program exits with `Illegal instruction` and no message, either the CPU lacks AVX, the OS/VM does not enable AVX, or the binary was built for a newer CPU. Build on the target machine.

3. **Build tools:** CMake 3.20+, `gcc` (C11), `make`, Intel oneAPI `icpx` with runtime and UMF (in `/opt/intel/oneapi`, `$ONEAPI_ROOT`, `-DSLUICE_ONEAPI_ROOT=`, or `PATH`), `ocloc` (`intel-ocloc`), and Level Zero loader/headers (`libze1` and `libze-dev` on Ubuntu; `level-zero-devel` on Fedora). Without oneAPI, build CPU-only with `-DSLUICE_SYCL=OFF`.

   ```sh
   cmake --version; gcc --version
   ls /opt/intel/oneapi/compiler/latest/bin/icpx /usr/include/level_zero/ze_api.h
   ```

4. **Level Zero GPU visibility:**

   ```sh
   ls /dev/dri/renderD*; /opt/intel/oneapi/compiler/latest/bin/sycl-ls
   ```

   `sycl-ls` must list a `level_zero:gpu` device (Arc 140V on Lunar Lake). If no GPU is found, sluice prints `note: no SYCL GPU (...), decoding on the CPU` and runs on the CPU. Pass `--cpu` to pick CPU explicitly.

5. **Ubuntu 26.04 GPU driver versions:** Install `libze1` (1.34+), `libze-intel-gpu1` (driver 1.18.40196+ in `sycl-ls`), and `intel-ocloc` from `ppa:kobuk-team/intel-graphics`. Stock Ubuntu packages give wrong GPU results or crash.

   If you upgrade `ocloc`, `libigc2`, or `icpx` after an earlier build:
   - Save the old binary first: `[ -e build/sluice.old ] || cp build/sluice build/sluice.old`.
   - Rebuild in place (or use a new build directory like `build-new` if oneAPI moved to a new path).
   - Compare GPU kernels with `python3 tools/sycl/kernel_compare.py OLD NEW`.
   - If it prints `PASS`, remove `build/sluice.old`. If it prints `FAIL` with named kernels, configure the new build directory with `-DSLUICE_TEST_MODEL=$PWD/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`, rebuild, and run `ctest --test-dir DIR -R '^(sycl_kernels|sycl_gpu|reference_gpu)$'` before trusting the build ([details](../dev/build.md#the-device-compile)).

6. **Disk space and locked RAM:** Make sure `models/` has space (32 to 65 GB for Qwen4, 18.2 GB for Qwen3.6) and check free RAM and `ulimit -l`:

   ```sh
   df -h models
   free -h
   ulimit -l
   ```

   sluice locks its cache and activations with `mlock2`. If `mlock2` fails, sluice prints `warning: mlock2 failed (...), memory can be swapped`. Raise `ulimit -l` if you want to prevent swapping.

## Get the model file

Pick one model below and run the commands from the repository root folder. All download URLs are pinned to tested Hugging Face revisions. For every option and CPU-only files, see [supported files](../models/supported-files.md).

### Recommended: `build/sluice-download`

After building, `build/sluice-download` downloads pinned files into `models/<model>/<filename>`, resumes `.part` files, and verifies byte size and SHA-256 automatically ([Download models](download.md)):

```sh
build/sluice-download qwen4-ud-iq4xs          # Unsloth UD-IQ4_XS + part 2 table
build/sluice-download qwen4-antirez-q4k-bf16  # antirez Q4_K-Routed-BF16
build/sluice-download qwen4-daslab-iq3s       # DASLab IQ3_S + BF16 table
build/sluice-download qwen3.6-ud-iq4xs        # Qwen3.6-35B-A3B (smaller alternative)
```

Direct HTTPS downloads require `libcurl` development files at build time (`libcurl4-openssl-dev` on Ubuntu/Debian). If `sluice-download` was built without `libcurl`, it supports `file:///` mirrors only—use the manual `curl` commands below instead (which place files directly in `models/`).

When you run `sluice` or `sluice-server` with files fetched by `sluice-download`, pass the `models/qwen4-35b-a3b/...` or `models/qwen3.6-35b-a3b/...` path to `-m` (and `--ngram-table` when using a separate table).

### Manual download: Qwen4-35B-A3B (recommended)

**Option A: Unsloth UD-IQ4_XS (32.0 GB, fastest at 22 to 23 tok/s)**

Download part 1 (model) and part 2 (IQ4_NL n-gram table):

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/d49b0dd6/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
curl -L -o models/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
```

Optional: also download Unsloth's separate BF16 n-gram table (41.0 GB; pass it with `--ngram-table`):

```sh
curl -L -o models/Qwen4-35B-A3B-engram-BF16-unsloth.gguf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d/engram/Qwen4-35B-A3B-engram-BF16.gguf_file
```

**Option B: antirez Q4_K-Routed-BF16 (65.4 GB, single file, 15 to 17 tok/s)**

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf https://huggingface.co/antirez/qwen4-35b-a3b-gguf/resolve/8afcea34/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
```

**Option C: DASLab GSQ-RCO IQ3_S (16.6 GB model + 41.0 GB BF16 table, 21 to 22 tok/s)**

```sh
mkdir -p models
curl -L -o models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
curl -L -o models/Qwen4-35B-A3B-ngram-BF16.gguf https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d06/ngram/Qwen4-35B-A3B-ngram-BF16.gguf
```

### Manual download: Qwen3.6-35B-A3B (smaller alternative, 18.2 GB)

```sh
mkdir -p models
curl -L -o models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/resolve/5bc3e238/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
```

### Verify the download

1. Compare `sha256sum models/<file>` against [supported files](../models/supported-files.md#checksums-sha-256).
2. After [Build](setup.md#build), test that sluice reads the GGUF header and tokenizer without loading weights:

   ```sh
   build/sluice -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf -p "hello" --dump-tokens /dev/stdout
   ```

   This prints one token ID per line and exits. If the file is invalid, sluice stops with `error: <path> is not a GGUF file`.

## Build

1. Configure:

   ```sh
   cmake -S . -B build
   ```

   This enables the SYCL GPU backend using `gcc` for C sources and `icpx` for `src/sycl/*.cpp`. It sets `-no-intel-lib=libimf`, `-foffload-fp32-prec-div`, `-foffload-fp32-prec-sqrt`, `-fp-model=precise`, and ahead-of-time compilation for `SLUICE_SYCL_TARGET` (default `intel_gpu_lnl_m`; pass `-DSLUICE_SYCL_TARGET=` for JIT).

   Useful options:
   - `-DSLUICE_SYCL=OFF`: build CPU-only without oneAPI (prints `note: this build has no GPU backend, decoding on the CPU`).
   - `-DSLUICE_ONEAPI_ROOT=<dir>`: point CMake at a custom oneAPI installation.
   - `-DSLUICE_TEST_MODEL=<gguf>`: register model tests ([Run the tests](tests.md#run-the-tests)).

2. Compile:

   ```sh
   cmake --build build -j4
   ```

3. Verify the binaries start and print their version:

   ```sh
   build/sluice --version
   build/sluice-server --version
   build/sluice-agent --version
   build/sluice-download --version
   ```

4. The binaries embed the oneAPI library directories in `RPATH` and link `libumf` and `libhwloc`, so no `LD_LIBRARY_PATH` is needed (`readelf -d build/sluice | grep RPATH`). If you move oneAPI or switch compiler versions, delete `build/CMakeCache.txt` and configure again.

## Install from the tarball

This section is for a tarball you built yourself with `tools/package.sh` ([details](../dev/build.md#the-package)). The project publishes no binary. The tarball (`sluice-<version>-linux-x86_64-lunarlake.tar.gz`) targets a Lunar Lake laptop and needs no compiler on the target machine.

1. Make sure the target laptop meets steps 1, 2, 4, 5, and 6 of [Check the prerequisites](setup.md#check-the-prerequisites).
2. Install the runtime packages on the target laptop. On Ubuntu 26.04, copy `tools/setup.sh` alongside the tarball and run:

   ```sh
   ./setup.sh --route runtime
   ```

   To inspect the manual commands, run `./setup.sh --dry-run --route runtime`. The runtime packages are:

   | Package | Source | Provides |
   |---|---|---|
   | `intel-oneapi-compiler-dpcpp-cpp-runtime-2026.2` | Intel oneAPI repo | `libsycl.so.9`, plus `intel-oneapi-openmp-2026.2`, `intel-oneapi-umf-1.2` (`libumf.so.1`), and `intel-oneapi-tcm-1.6` (`libhwloc.so.15`) |
   | `libze1` (1.34+) | `ppa:kobuk-team/intel-graphics` | `libze_loader.so.1` |
   | `libze-intel-gpu1` (26.40+) | `ppa:kobuk-team/intel-graphics` | Intel GPU driver |
   | `bubblewrap` | Ubuntu | `bwrap` sandbox for `sluice-agent` |

   Intel's packages must stay in `/opt/intel/oneapi`. Note that installing runtime-only packages without the compiler has not been tested on a fresh machine yet.

3. Unpack the tarball and keep `bin/` and `share/` together:

   ```sh
   tar -xzf sluice-<version>-linux-x86_64-lunarlake.tar.gz
   cd sluice-<version>-linux-x86_64-lunarlake
   ```

4. Verify shared libraries and versions:

   ```sh
   ldd bin/sluice | grep 'not found'
   bin/sluice --version; bin/sluice-server --version; bin/sluice-agent --version; bin/sluice-download --version
   ```

   The `ldd` command must print nothing. If a library is missing, see [Troubleshoot](troubleshooting.md#troubleshoot).

5. [Get a model file](setup.md#get-the-model-file) and run one short prompt to verify the GPU is active before launching `--tui`:

   ```sh
   bin/sluice -m <model file> --chat -p "Why is the sky blue?" -n 64
   ```

   Look for `gpu         <device name> (SYCL), ...` above the answer. If it prints `note: no SYCL GPU (...), decoding on the CPU`, see [The GPU is not found](troubleshooting.md#the-gpu-is-not-found).

6. Start a full-screen chat:

   ```sh
   bin/sluice -m <model file> --tui -P chat
   ```

   In other runbook pages, replace `build/sluice` with `bin/sluice`, and `src/agent/models/qwen4.profile` with `share/sluice/agent/qwen4.profile`.

## First run

1. Run a short Qwen4 prompt with statistics:

   ```sh
   build/sluice -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --chat -p "Why is the sky blue?" -n 128 --cache-mib 12288 --stats
   ```

   If you have less than 22 GiB of available RAM, change `--cache-mib 12288` to `--cache-mib 8192`. If you downloaded Qwen3.6 instead, pass `-m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --cache-mib 8192`. If you have no supported GPU, add `--cpu`.

2. Check the startup lines on stderr. A GPU run prints `gpu         <device name> (SYCL), <n> GiB activations, ...`.
3. Wait for the answer. The first prompt is slower because sluice reads experts from NVMe via `O_DIRECT` (bypassing the OS page cache).
4. Read the `--stats` summary that follows the answer:

| Line | Meaning |
|---|---|
| `load` | Seconds to open the model and allocate buffers. |
| `first token` | Seconds from startup to the first generated token. |
| `prompt` | Prompt tokens, seconds, and tok/s. |
| `generation` | Generated tokens, seconds, and tok/s. |
| `resident` | GiB of fixed tensors and recurrent state held in RAM. |
| `cache` | GiB of expert cache in use and total cache size. |
| `experts` | Expert cache hit rate, hits, misses, and evictions. |
| `nvme reads` | GiB read from SSD, I/O seconds, and GB/s. |
| `prefetch` | Prefetched experts, GiB, reader busy seconds, experts used, and seconds the decoding thread waited (`waited`). Zero on CPU, for prompts under 1,024 tokens, and with `--mem-target-gib`. |
| `prompt`, `generation` (second pair) | Hit rate, GiB read, and I/O seconds per phase. |
| stage table | Seconds and share per stage (`embed`, `routing`, `experts`, `shared`, `deltanet`, `attention`, `lm_head`, `io`, `gpu`, `sampling`, `other`, `mtp head`) plus overlapping sub-timers: `(indexer)`, `(n-gram reads)`, `(n-gram wait)`, `(gdn update)`, `(attn scan)`, `(pool wake)`, `(pool wait)`. |
| `n-gram` (Qwen4 only) | Row lookups, row-cache hits, SSD reads, and prompt read-ahead batches used or dropped. |
| `pool` | Thread-pool runs and worker busy percentage. |
| `peak rss` | Highest process RSS in GiB. |
| `draft` | Drafted tokens, accepted tokens, drafting rounds, acceptance rate, and how many different experts the draft head used (with `--draft-max`). For Qwen4 on the GPU, only the drafting steps count towards the draft head's experts, not the prompt. |
| `governor` | Memory governor target, cache size, shrinks, grows, and ticks (one-shot runs with `--mem-target-gib` only). |
| `pools` | Slot limits of each expert-cache pool (`(all)` means every expert of those layers fits in RAM). |
| `preload` | GiB and seconds preloaded from an expert-counts file. |
| `prompt cache reused` | Tokens reused, GiB written, seconds, and checkpoints (with `--prompt-cache`). |
| `memory by kind` | Resident and allocated GiB per buffer kind (weights, recurrent state, unused tail, MTP experts, KV cache, drafting snapshots, expert cache, GPU activations, 64 GiB virtual scratch reserve, host buffers, prompt-cache checkpoints), followed by totals against `VmLck`, `VmRSS`, and GPU imports. In a GPU build, the whole KV cache for the chosen `-c` is locked in RAM when the model loads, even for a short prompt. A smaller `-c` takes less. |
