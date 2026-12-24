# Runbook: Troubleshooting

Find your symptom first. If you have an exact error message, go to [Troubleshoot](#troubleshoot) at the end of this page.

## Symptoms

### The program is slow

1. Find out whether the run is warm or cold. The first prompt after the start reads experts from the SSD, so it is slower. Send the same prompt again. If the second one is much faster, the cold cache was the cause. See [Slow first answer](#the-first-answer-is-slow).
2. Make sure that the load of the computer is low. Run `uptime`. A 1-minute load average of 2.5 or more (above 2 when rounded) before the run means that other programs take CPU time and memory bandwidth. Close them or wait. Since 17 December 2026 the timing runs of [results](../results.md) start at a 1-minute load below 2.5 (2 when rounded); its sections give the loads where they are known.
3. Read the power limit. Run `cat /sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw /sys/class/powercap/intel-rapl-mmio:0/constraint_0_power_limit_uw`. The lower value wins. At 20 W, an 8K prompt is about 25% slower than at 30 W. See [Recommended settings](memory.md#recommended-settings-power-cap-and-cache-and-the-power-sweep) to set the cap.
4. Read the size of the expert cache. Run with `--stats` and look at the hit rate of the cache. A small cache gives slow generation: 13 tok/s with 4 GiB, 20 tok/s with 8 GiB, 26 tok/s with 12 GiB. If the memory allows it, raise `--cache-mib` (one-shot runs) or `--mem-target-gib` (interactive runs). See [Choose the memory settings](memory.md#choose-the-memory-settings).
5. Make sure that the GPU is in use. The start-up lines name the device. If they say `decoding on the CPU`, see [The GPU is not found](#the-gpu-is-not-found).
6. Look for development switches in the environment: run `env | grep SLUICE_`. Unset them for normal runs. A rare slow long prompt is a property of the default since KO-BF16-SWITCH W1 (23 December 2026: sluice's own BF16 kernels take the large BF16 products): in one session on 22 December 2026, 1 run of 24 at the default batch took more than twice as long as the others (4.91 s) ([results](../results.md#qwen4-the-own-bf16-prompt-kernels-after-ko-bf16-tune-k1-and-k2-22-december-2026-measured)); before their scratch was reserved once (20 December 2026), some long prompts at the default batch took almost twice as long (13 of 24 in a session on 21 December 2026) ([results](../results.md#qwen4-the-own-bf16-prompt-kernels-against-onemkl-ko-bf16-19-december-2026-measured-not-tuned)). `SLUICE_BF16_OWN=0` takes the in-house kernel instead; with it, some long prompts at the default batch took about one and a half times to twice as long (3 of 20 in the series of Q4.10k-a) ([results](../results.md#qwen4-bf16-products-through-onemkl-q410k-a)). See [settings](settings.md).

### The program is killed for memory

Symptoms: the program ends with `Killed`, the terminal closes, or `journalctl --user` says `The kernel OOM killer killed some processes`.

1. Read the memory limit of the place where the program runs. In a systemd scope or a container, run `cat /sys/fs/cgroup$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup)/memory.max`. If the path starts with `/..` (a container), that directory does not exist there: read the same path under the host's tree instead, `cat /run/host/sys/fs/cgroup/<the path of the scope in the host tree>/memory.max` (distrobox and toolbox mount the host's tree at `/run/host/sys/fs/cgroup`), or run `systemctl --user show <scope> -p MemoryMax` on the host. A number is the memory that the program has, whatever the computer has free. sluice prints one warning at the start if it cannot see this limit.
2. Read the target. With `--mem-target-gib`, the program keeps its own size near that number. A target above 75% of the cgroup limit is lowered with a warning. The cgroup also counts memory that the program does not count (the GPU runtime and the kernel), about 2 GiB more.
3. Lower the cache. Use `--mem-target-gib 12` or a fixed `--cache-mib 4096`. A fixed `--cache-mib` is never lowered by the governor, so choose a value that fits.
4. Lower the context (`-c`) and the batch (`-b`). The KV cache takes about 20 KiB per token of context.
5. Close other large programs. The desktop with a browser can use 9 to 12 GiB.
6. Look at `memory by kind` in `--stats` (or `/stats`). It shows where the memory is.

### The GPU is not found

The program prints `note: no SYCL GPU (...), decoding on the CPU` and runs on the CPU.

1. Make sure that the GPU device exists. Run `ls /dev/dri/renderD*`.
2. Make sure that Level Zero lists the GPU. Run `/opt/intel/oneapi/compiler/latest/bin/sycl-ls`. It must list a `level_zero:gpu` device. If it does not, install the Level Zero loader and the Intel compute runtime for your system.
3. Make sure that the build has the GPU backend. A binary built with `-DSLUICE_SYCL=OFF` has none and prints `this build has no GPU backend`. Build again without that option and with oneAPI installed. See [Build](setup.md#build).
4. Read the device code target. It is built for Lunar Lake (`SLUICE_SYCL_TARGET`, `intel_gpu_lnl_m`). On another GPU, configure with an empty `-DSLUICE_SYCL_TARGET=` (the device code is then built at run time).
5. The variable `SLUICE_TEST_ALLOW_NO_GPU=1` is for the tests only. It lets the test `gpu_present` pass on a machine without a GPU. Do not set it to run the program.

### GPU tests fail or sluice crashes at exit after a fresh install

Symptoms: `sycl_kernels` or `reference_gpu` fail, `sycl_gpu` stops with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, or the program ends with a segmentation fault (the crash is a null function pointer in `libur_adapter_level_zero_v2.so.0`, in `ur_command_list_manager::queryGraphCaptureActive`, which calls `zeCommandListIsGraphCaptureEnabledExp`; the test `sycl_mem` shows it after the line `A allocator: ok`). This happened on Ubuntu 26.04 with its own Intel GPU runtime and its Level Zero loader 1.28.2.

1. Read the driver version. Run `sycl-ls` and look at the version in brackets on the `level_zero:gpu` line. It must be 1.18.40196 or newer.
2. Read the loader version. Run `dpkg -l libze1 libze-dev libze-intel-gpu1`. `libze1` must be 1.34 or newer.
3. If a version is older, install the packages from the PPA: `sudo add-apt-repository ppa:kobuk-team/intel-graphics`, `sudo apt update`, `sudo apt install libze-intel-gpu1 intel-opencl-icd intel-ocloc libze1 libze-dev`.
4. Copy the old program (`[ -e build/sluice.old ] || cp build/sluice build/sluice.old`: a copy that is already there stays), then build sluice again ([Build](setup.md#build)): after an update of `ocloc`, `libigc` or the compiler in place, build again: a plain rebuild compiles the GPU kernels again; after a oneAPI installed into a new directory, use a new build directory: the old one can keep the old compiler. When in doubt, use a new build directory. Delete `build/sluice.old` after `PASS` (with the byte-equal `WARNING`, only after you compared again as it says), or after `FAIL` when the GPU tests passed: a file that stays would be taken as the old program at the next update.
5. In both cases then compare the kernels with the old ones: `python3 tools/sycl/kernel_compare.py OLD NEW`. After an update in place the two programs are `build/sluice.old` and `build/sluice`; with a new build directory `build-new` they are `build/sluice` and `build-new/sluice`. `PASS`: the kernels are the same as in the old program: what was tested with it still holds. `FAIL` with named kernels: the new compiler made other code; that is not an error by itself, and after this change of `ocloc` it can happen. Run the GPU tests before you trust the build: `ctest --test-dir DIR -R '^(sycl_kernels|sycl_gpu|reference_gpu)$'`, where `DIR` is the build directory of the NEW program: `build` after an update in place, `build-new` when you used a new build directory (`build` then still tests the old program). Configure `DIR` with `-DSLUICE_TEST_MODEL=<gguf>` and build it again (`cmake --build DIR -j4`) first, if it was not built with that option: else ctest finds no tests, or not their programs. `<gguf>` is the Qwen3.6 file `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` ([supported files](../models/supported-files.md)) with its full path: `cmake -S . -B DIR -DSLUICE_TEST_MODEL=$PWD/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`. This does not change `sluice`. More: [Run the tests](tests.md#run-the-tests); `sycl_kernels` guards the numbers of the kernels. `FAIL` for another reason (nothing compared, the same file, a part that cannot be read): the comparison itself went wrong, check the two paths ([details](../dev/build.md#the-device-compile)).

### The first answer is slow

1. In `--tui` and `-i`, the first prompt after the start is cold. The preload fills the cache with the most used experts in the first seconds. With it, a prompt of 1,314 tokens takes about 2.5 s after the interface is ready for 12 s. Without it, the same prompt takes 4.3 s. A prompt sent at the moment that the interface is ready takes 4.3 s too.
2. Make sure that the preload is on. `--preload-hot on` turns it on. The line `preload: X GiB of the hot list in Y s` shows with `SLUICE_TEST_IDLE_LOG=1`. If the hot list file is missing, the program prints a warning.
3. After the idle time (300 s by default), the program gives the cache back. The first message after that waits about 1.3 s for the regrow, and the preload does not run again. Set `--idle-release 0` to never release the cache, or a larger number of seconds.
4. If the model file is not in the page cache of the system, the first run reads it from the SSD. This is slower (288 tok/s of prefill against 750). Reading the file once (`cat` to `/dev/null`) fills the page cache, if the free RAM allows it.

### A GPU fault or a launch-guard stop

A **GPU fault** looks like this: the process ends with `error: GPU failure in <kernel> (layer N): ... UR_RESULT_ERROR_DEVICE_LOST`, often in the middle of a reply. The screen may flicker while the GPU is reset. There is a known rare GPU fault on DASLab IQ3_XXS, under investigation. The line about host memory pressure in the message does not apply to it.

A **launch-guard stop** looks like this: the process ends with `error: GPU launch guard: kernel <name> (layer N): argument '<a>' ...; the kernel was not launched. ...`. The GPU was not reset. Send back that line, the command and the stderr.

After a GPU fault, do these steps in this order. The devcoredump does not stay: copy it within minutes.

1. Find the dump: `ls /sys/class/devcoredump/`. It is the `devcdN` directory.
2. Copy it: `sudo cp /sys/class/devcoredump/devcdN/data sluice-gpu.devcoredump`
3. Make it readable: `sudo chmod 644 sluice-gpu.devcoredump`
4. Save the kernel log of the window of the fault, for example `journalctl -k --since "10 minutes ago" > sluice-kern.log`.
5. Free the old dump: `echo 1 | sudo tee /sys/class/devcoredump/devcdN/data`. While an old dump is there, expect none for a later fault.

Send back the stderr of the run, `sluice-kern.log`, the dump (or its path) and the command. To name the kernel, run the same command again with the trace and keep stderr in a file: `SLUICE_GPU_TRACE=1 build/sluice ... 2>sluice.err`. The last `gputrace:` line before the error names the kernel, if the fault is in layer 0 ([settings](settings.md)). The fault can be absent in the second run. Send `sluice.err` in all cases.

## Troubleshoot

| Message | Cause | Action |
|---|---|---|
| usage text, exit 2 | Unknown option, missing value, no `-m`, or no prompt (`-p`, `-f` or `--tokens`). | Compare the option with the usage text (`build/sluice`). |
| `error: open <path>: No such file or directory` | The model, prompt or output path does not exist. | Make sure that the path is right ([Get the model file](setup.md#get-the-model-file)). |
| `error: <path> is not a GGUF file` | The file is not GGUF (for example a partial download). | Replace the model file. |
| `error: unsupported GGUF version N` | The file is not GGUF version 3. | Use a GGUF v3 file. |
| `error: unsupported model architecture 'X' (supported: qwen35moe)` | The model is another architecture. | Use the Qwen3.6-35B-A3B file. |
| `error: unsupported pre-tokenizer 'X' (tokenizer.ggml.pre; supported: qwen35)` | The GGUF names a pre-tokenizer sluice does not have. | Use the Qwen3.6-35B-A3B file. |
| `error: the GPU backend cannot run this model: <reason> (use --cpu)` | The model has a size the GPU kernels are not built for. The reason names it: `it routes N experts per token, the GPU backend is built for 8`, `it has N experts per layer, the GPU backend handles at most 256` / `needs at least 8`, `it has N query heads per KV head, ... built for 8`, `its head size is N, ... built for 256`, `its hidden size is N, the GPU backend handles at most 2048`, `its hidden size N is not a multiple of 512` / `its expert width N is not a multiple of 64`, `its DeltaNet state size is N, ... built for 128`, `its DeltaNet inner size N is not H heads of 128`, `its DeltaNet conv width is N, the GPU backend handles 2 to 8`, `its shared expert width in layer L is N, not a multiple of 64`, or `its layer schedule is not each layer once, in order`. A CPU-only build does not check this (it decodes on the CPU). | Run it with `--cpu`. |
| `error: <file>: the rotary dimension count is N, it must be even and at most the head size M` | The GGUF's `rope.dimension_count` is odd or above the head size (checked at load, CPU and GPU). | The file is damaged or not a supported model. |
| `error: GPU failure in <kernel> (layer N): <driver text>` followed by `memory: MemAvailable ... GiB, VmRSS ... GiB, VmLck ... GiB, imports L live of T total` | The GPU driver failed a submit or a wait (`OUT_OF_RESOURCES`, `DEVICE_LOST`), usually because the host ran out of memory while sluice held imported memory. `GPU failure (asynchronous)` is an error the driver reported after the submit, found at the next wait (the kernel named is the last one submitted when it was recorded). A device loss can also be a GPU fault with free memory: see [A GPU fault or a launch-guard stop](#a-gpu-fault-or-a-launch-guard-stop). Sluice exits with status 1 (no core dump) and restores the terminal first. | Free memory (close other programs), lower `--cache-mib` or use `--mem-target-gib`, or run with `--cpu`. If it repeats with memory free, report the line. |
| `error: GPU launch guard: kernel <name> (layer N): argument '<a>' (<pointer>, B bytes) <why>; the kernel was not launched. This is a bug in sluice: please report this line.` | sluice was about to give a GPU kernel a pointer that is null, in no device allocation, or in one that is too short. Nothing was launched, so the GPU is not reset. The layer number is that of the last layer that started: a kernel outside the layers (the output head, Qwen4's kernels before the first layer) shows an earlier layer's number, or -1 when none has started. | Report the whole line and the command. `--cpu` avoids the GPU path meanwhile. |
| `error: sycl bf16: N inputs of K values need B bytes of packed inputs, above the R bytes reserved at the start (a caller that the reservation does not cover)` | With the own BF16 kernels on (the default since KO-BF16-SWITCH W1; not with `SLUICE_BF16_OWN=0`). Their packed-input block is reserved once when the GPU backend is created, for the largest batch the settings allow ([SYCL kernels](../dev/sycl-kernels.md)); a product asked for more. No setting should reach this: it is a bug in sluice (a caller that the reservation misses). | Send back the line, the command and the stderr. To keep working, set `SLUICE_BF16_OWN=0` (the in-house kernel). |
| `error: sycl bf16: N inputs x R rows in S slices need B bytes of split-K partials, above the Q bytes reserved at the start (a caller that the reservation does not cover)` | The same for the block of the split-K partial sums. | The same: report it, and set `SLUICE_BF16_OWN=0`. |
| `error: tensor <name> extends past end of file` | The file is truncated. | Download it again. |
| `error: <file>: N metadata keys cannot fit in the header of the file` | The count of keys that the header declares is larger than the header can hold: the file is damaged or not a GGUF. | Download the file again. |
| `error: <file>: N tensors cannot fit in the header of the file` | The count of tensors is larger than the header can hold: the file is damaged. | Download the file again. |
| `error: <file>: the array <key> holds N values, more than the header can hold` | An array in the header declares more values than the file has bytes for. | Download the file again. |
| `error: <file>: tensor <name> has N dimensions (1 to 4 are supported)` | A tensor has no dimension or more than four: the file is damaged or not a model of sluice. | Use the tested model file, or download it again. |
| `error: <file>: tensor <name> has a dimension of N (1 to 2^40 are supported)` | A tensor dimension is zero or absurdly large: the file is damaged. | Download the file again. |
| `error: <file>: general.alignment is not a 32-bit unsigned number` | The key `general.alignment` has another type than a 32-bit unsigned number. | Use the tested model file, or download it again. |
| `error: <file>: general.alignment is N, not a power of two` | The alignment is zero or not a power of two. | Use the tested model file, or download it again. |
| `error: tokenizer.ggml.tokens is not an array of strings` | The vocabulary of the file has the wrong type. | Use the tested model file, or download it again. |
| `error: tokenizer.ggml.merges is not an array of strings` | The merge list of the file has the wrong type. | Use the tested model file, or download it again. |
| `error: tokenizer.ggml.token_type is not an array of int32 values` | The token types of the file have the wrong type. | Use the tested model file, or download it again. |
| `error: tokenizer.ggml.token_type holds N values for M tokens` | The file has fewer token types than tokens. | Use the tested model file, or download it again. |
| `error: expert cache of N MiB is too small: one layer needs M MiB` | `--cache-mib` is under one layer's experts. | Raise `--cache-mib` to the M value or more, or use `--mem-target-gib`. |
| `note: no SYCL GPU (<reason>), decoding on the CPU` | Level Zero found no GPU with shared and host USM, or the device code does not match the GPU (the AOT target is Lunar Lake). | Follow steps 4 and 5 of [Check the prerequisites](setup.md#check-the-prerequisites), or reconfigure with another `-DSLUICE_SYCL_TARGET=` (empty = JIT). |
| `error: --gpu: no GPU kernel for the weight type of ...` | The model file uses a weight type the GPU path does not support. | Use the tested model file, or `--cpu`. |
| `error: prompt of N tokens exceeds context M` | The prompt is longer than `-c`. | Raise `-c` or shorten the prompt. |
| `error: empty prompt` | The prompt has no tokens. | Give a prompt. |
| `context full at N tokens: generation stopped` | Generation reached `-c`. This is a message, not an error (exit code 0). | Raise `-c` for longer output. |
| `error: context full: A + B > C` | A decode step does not fit in the context. | Raise `-c`. |
| `error: prompt cache <file> refused: <reason>. Delete it to start over` | The cache file does not match the model or this sluice, or is damaged. | Delete the file ([Use the prompt cache](running.md#use-the-prompt-cache)). |
| `error: prompt cache file changed while in use` | Another process wrote the file during the run. | Run one sluice per cache file. |
| `error: --prompt-cache cannot be used with --warm-tokens or --bench-fill-context` | Incompatible options. | Drop one. |
| `error: --preload-mib needs --expert-counts or --prompt-cache` | `--preload-mib` has no counts file. | Add one of them. |
| `error: --bench-fill-context makes results meaningless, so it cannot be used with --dump-*` | Incompatible options. | Drop one. |
| `error: a context of N tokens is more than the 2051 the GPU attends densely: the sparse selection is off (SLUICE_GPU_SPARSE=0; unset it, or use --cpu)` | `SLUICE_GPU_SPARSE=0` is set: Qwen4 on the GPU then reads every cell of a context up to 2,051 tokens and nothing longer. By default (a context past 2,051 given with `-c`) the sparse selection runs on the device. The check runs on the prompt before the prefill. | Unset `SLUICE_GPU_SPARSE` (and give `-c` above 2,051), or use `--cpu`. |
| `generation stopped at 2051 tokens of context: ...`, `the reply stopped: the GPU attends at most 2051 tokens ...`, `this turn (N tokens) does not fit: ... the GPU attends at most 2051 tokens ...`; in `sluice-server`, an answer with finish reason `length` (`max_tokens`) and `sluice_finish_detail` | Qwen4 on the GPU with `SLUICE_GPU_SPARSE=0` (or with `-c` at most 2,051): the answer or the conversation reached the 2,051 tokens of context that the GPU attends densely. These are messages, not errors; the program keeps running ([at the GPU's limit](running.md#at-the-gpus-limit)). | `/reset`, a shorter conversation, or unset `SLUICE_GPU_SPARSE` and give a larger `-c`. |
| `error: --draft-max N is above the limit of 62: ...` | Verify batches are at most 63 rows (the current token plus up to 62 drafts). Drafting more is not supported. | Use `--draft-max` 62 or less (1 is the useful value on code). |
| `error: ... the n-gram table FILE does not match the model MODEL: ...` | The file named by `--ngram-table` or `ngram_table` is not a table for this model. | Name the table of the model's publisher ([the n-gram table](running.md#the-n-gram-table)), or drop the setting. |
| `error: the model is split in N files and part K is missing: cannot open FILE. If that part is the n-gram table, give the file of a table with --ngram-table FILE ...` | The model's second file is not there (the GSQ-RCO files of DASLab, for example, come without it). | Name a table file with `--ngram-table` or the config key `ngram_table`: Unsloth's BF16 table, or DASLab's `ngram/` BF16 or Q8_0 table ([the n-gram table](running.md#the-n-gram-table)). If a part that is not the table is missing, download it. |
| `error: the model is split in N files and part K is missing: cannot open FILE (the n-gram table file TABLE takes the place of one part only)` | A table was given and two parts (or more) of the model are missing: the table file replaces the first missing part, not the others. | Download the other missing parts; a table does not stand in for a part that has weights. |
| `error: the model is split in N files; its parts that are there and the n-gram table file FILE hold M tensors, split.tensors.count says T: a part other than the n-gram table is missing, ...` | A table was given, but the model lacks another part as well (or the file is not this model's table). | Download the missing part; the table file stands in for one part only. |
| `error: ... the n-gram table FILE does not match the model MODEL: its rows are type T, not IQ4_NL, Q8_0 or BF16` | The table file has another number type (for example F16 or Q4_K). | Use a published table: BF16, Q8_0 or IQ4_NL rows. |
| `sluice: warning: the n-gram table FILE is none of the supported tables ...` | The size or the sample hashes of the file are not those of a supported table. If it is another model's table, the output is wrong. | Check the file with `sha256sum` against [supported files](../models/supported-files.md). |
| `error: ... tensor NAME has weight type T (n), which this model does not use there: the file is not supported ...` | The Qwen4 file is not a supported one (for example IQ4_NL or Q3_K experts, or an IQ2_S dense matrix). | Use a file of [supported files](../models/supported-files.md). |
| `error: --ngram-table: the model X has no n-gram table` | The model reads no n-gram table. | Drop the flag. |
| `error: --draft-max needs a model with one MTP block, found N` | The model has no single MTP block. | Use the tested model, or drop `--draft-max`. |
| `error: --draft-max needs draft operations, which architecture X does not have (use --draft-max 0)` | The model's architecture has no draft operations (no drafting). | Drop `--draft-max`. The model decodes without drafting. |
| `warning: mlock2 of an expert slot failed (<reason>), the cache can be swapped` | The locked-memory limit is too low to lock a slot again after the cache was made smaller (governor, idle release). | Raise the limit with `ulimit -l`, or accept swapping. |
| `warning: mlock2 failed (<reason>), memory can be swapped` | The locked-memory limit is too low. | Raise the limit with `ulimit -l`, or accept swapping. |
| `error: out of memory allocating N bytes` | The system cannot give the memory. | Lower `--cache-mib`, `-c` or `-b`, or free memory. |

If a message is not in this table, search `src/` for its text (`grep -rn 'die(' src/`) and read the code around it.
