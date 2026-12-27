# Runbook: Tests and benchmarks

## Run the tests

1. Run the tests that need no model. They take about one second together.

   ```sh
   ctest --test-dir build -R '^(expert_cache|sampler|governor|kernels)$' --output-on-failure
   ```

2. To run every test that needs no model, run `ctest --test-dir build`. It also runs `names` (no old names are left in the tracked files, and no identifier of the removed oneMKL parts outside the dated record lines). In a SYCL build, it also runs `cmake_config`. That test makes sure that a plain configure selects SYCL and that a missing oneAPI stops cmake with the `-DSLUICE_SYCL=OFF` message, and that neither the default configure's output, its cache, `CMakeLists.txt` nor `cmake/` holds mkl. It configures the repository three times under `build/check_cmake` and builds nothing.
   To run the tests of the server core, the agent and the fuzz targets on any x86-64 machine, without a model, a GPU or oneAPI, build the core-only tree beside the normal one:

   ```sh
   cmake -S . -B build-core -DSLUICE_SERVER_CORE_ONLY=ON -DSLUICE_AGENT=ON
   cmake --build build-core -j4
   ctest --test-dir build-core -j2 --output-on-failure
   ```

   The fuzz replay tests (`fuzz_replay_*`) fail when a harness stops early on too many inputs (`reach check: the stage '...' was reached ...`). If you changed a corpus on purpose, run `python3 tests/fuzz/set_shares.py build-core`. `gguf_refusals` fails for a file of `tests/fuzz/regress/gguf/` that has no line in `tests/test_gguf_refusals.c`. [Fuzzing](../dev/fuzzing.md) explains each.
3. A test that writes large files (model outputs, per-layer dumps, prompt caches) cleans up after itself:

   - When it passes, it deletes the files over 1 MiB in its own work directory. The logs and the small files stay.
   - When it fails, it deletes nothing at the end, so you can look at the files. The test's output has the line `dumps kept in <path>` (run `ctest` with `--output-on-failure` to see it).
   - The next run of the same test replaces them. Copy what you want to keep before you run it again.
   - A test deletes only inside a directory that is strictly inside the build directory. It never deletes the build directory itself, `/`, an empty path or anything outside the build directory, also not through a link or `..`.

   To keep the files of a passing run too, set `SLUICE_TEST_KEEP_DUMPS=1`:

   ```sh
   SLUICE_TEST_KEEP_DUMPS=1 ctest --test-dir build -R '^q4_forward_short$' --output-on-failure
   ```

   The work directories are:

   | Test | Work directory in the build directory |
   |---|---|
   | `q4_forward_*` | `q4_forward_<prompt><tag>` (`<prompt>`: `short`, `long`, `8k`, `20k`) |
   | `q4_mtp_*` | `q4_mtp_<prompt><tag>` |
   | `reference_qwen4*` | `verify-qwen4-<prompt><tag>` |
   | `q4_tiny` | `q4_tiny` |
   | `lp_hybrid_tiny` | `lp_hybrid` |
   | `q4_layers`, `q4_gen` | `q4_layers_work<tag>`, `q4_gen_work<tag>` |
   | `q4_q8`, `q4_q8_xl` | `q4_q8_<kind>` (the first argument of the test script) |
   | `q4_pcache`, `ngram_table` | `q4_pcache_work`, `ngram_table_work` |
   | `reference`, `reference_gpu` | `verify-cpu`, `verify-gpu` |
   | `q4_loader`, `mtp_exempt` | `q4_loader_work`, `mtp_exempt_work/<row number>` |
   | `clean_dumps` | `clean_dumps_work` |

   `<tag>` is the name of the oracle directory without its leading `oracle`: empty for `oracle`, `-antirez` for `oracle-antirez`.

   While they run, the long tests still need the space: about 25 GB for the 20,000-token prompt and 10 GB for the 8,192-token one.
4. To enable the model tests, configure with the model path and build again: some test programs are built only with this option.

   ```sh
   cmake -S . -B build -DSLUICE_TEST_MODEL=$PWD/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
   cmake --build build -j4
   ```

5. The tests `reference` and `reference_gpu` need the reference. The reference is llama.cpp at a pinned commit, under `reference/`. You do not have to build it by hand. When `ref_dump` or `ref_mtp` is missing from the build directory, `tests/verify_reference.sh` runs `tools/build_reference.sh <build dir>`. That script:

   - builds llama.cpp in `reference/llama.cpp/build`, then the two helper programs into the build directory.
   - uses a lock, so parallel ctest runs do not build twice.
   - builds only the llama and ggml libraries by default. This needs no network. `REF_SERVER=1 tools/build_reference.sh` also builds `llama-server` for `tools/bench_mtp_reference.py`, and that build downloads UI assets from huggingface.co.

   `reference` and `reference_gpu` write to `<build>/verify-cpu` and `<build>/verify-gpu`, so `ctest -j` is safe for them. If `reference/llama.cpp` does not exist, the tests FAIL (they do not skip) and print the command to get it: `cd <repo> && tools/build_reference.sh build`. The command needs `git`, network access to github.com, a C++ compiler and Ninja. With the checkout present, this works in a fresh build directory: `cmake -S . -B x -DSLUICE_TEST_MODEL=<gguf> && cmake --build x && ctest --test-dir x`.

   **The Qwen4 reference (Q4.1).** Qwen4-35B-A3B needs a newer llama.cpp than the pinned one, so it has its own checkout, `reference/llama.cpp-qwen4`, at commit `74e7f44650e264c311e777cd894e24f9847dc050` (the pull request that merged `qwen4exp`). The Qwen3.6 checkout and its tools are not touched. Build it with `REF_FLAVOR=qwen4 tools/build_reference.sh build` (about 2 minutes on 8 cores; no new package; `REF_TOKENIZE=1` also builds `llama-tokenize` in `reference/llama.cpp-qwen4/build/bin`). It writes `build/ref_dump_q4`, `build/ref_mtp_q4` and `build/ref_compare`. The model is `models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`; the second file (the n-gram table) must be beside it.

   The tests `reference_qwen4` (a prompt of 37 tokens: logits, the output of every layer, the routed experts, the hyper-connection and n-gram tensors, the MTP draft logits) and `reference_qwen4_long` (1,314 tokens, about 35 seconds warm, writes 1.8 GB to `<build>/verify-qwen4-long`, removed afterwards) are added when you pass `-DSLUICE_TEST_MODEL_QWEN4=<the first file>`. They run the reference again and compare every dump byte for byte with the recorded oracle in `docs/roadmap/epic-evidence/Q4/oracle` (or `-DSLUICE_TEST_QWEN4_ORACLE=<dir>`). Both hold the model lock (`RESOURCE_LOCK model`, so `ctest -j` runs them one at a time with the other model tests). The oracle is not in git: the two prompts' dumps are 2.24 GB (2.08 GiB), and the noise dumps beside them (`p37u`, `p37t8`, `p1314u`) are 1.9 GB more. A missing oracle or a missing `reference/llama.cpp-qwen4` makes the tests skip (ctest shows "Skipped", exit status 77), not fail. Run each in a capped scope with the model lock like every model test (`systemd-run --user --scope -p MemoryMax=20G ...`), one at a time. A separate test, `ref_compare` (no model), checks the comparison tool on synthetic dumps.

   **Recording the oracle again** (after a change of the pinned llama.cpp or of the dump format; run from the repository root with the model next to its second file, each command in a scope as above; `build/ref_dump_q4` and `build/ref_mtp_q4` come from `REF_FLAVOR=qwen4 tools/build_reference.sh build`). `O` is the oracle directory, `M` the first model file; the prompts are `p37.ids` = `tests/data/tok/verify_prompt.ids` and `p1314.ids` = `build/bench/long.ids` (the same ids are valid for Qwen4: the vocabulary is the same):

   ```
   REF_DUMP_NAMES=hc_norm,hc_inject,hc_gate,hc_mixed,hc_combine,ple_embd,ple_gate,ple_gated_value,ple_conv_out,result_norm,h_nextn build/ref_dump_q4 $M $O/p37.ids 16 512 $O/p37
   REF_DUMP_NAMES=ple_embd,ple_gate,ple_conv_out,result_norm,h_nextn build/ref_dump_q4 $M $O/p1314.ids 8 512 $O/p1314
   build/ref_mtp_q4 $M $O/p37.ids 4 $O/p37.mtp
   GGML_CPU_TILED_MM=0 build/ref_dump_q4 $M $O/p37.ids 16 512 $O/p37u      # noise: the untiled kernels (also p1314u with 8 and p1314.ids)
   build/ref_dump_q4 $M $O/p37.ids 16 8 $O/p37t8                           # noise: ubatch 8
   (cd $O && sha256sum p37.* p37u.* p37t8.* p1314.* p1314u.* > SHA256SUMS)
   ```

   The layout of the files is in `$O/README.md` and in [testing.md](../dev/testing.md) (Reference tools, and the section on the noise floor and thresholds). Delete the empty `.tensors` files of the noise dumps before the checksums.

   **The low-bit IQ types (Q4.7b).** The test `iq_low` (no model) compares the kernels of the low-bit IQ types with llama.cpp's own dequantization; it is added when `reference/llama.cpp-qwen4` is built. With `-DSLUICE_TEST_MODEL_INKLING=<Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf>` you also get `iq_low_inkling`, the same on real blocks of that file. The test `memwatch` (no model) checks that `tools/memwatch.py` ends after SIGTERM.

   **Block decoders (Q4.12k-a).** The test `qdecode` (no model, no GPU) decodes a committed set of 326 blocks of the 8 expert types, among them cover blocks that use every row of every grid table (`tests/data/qdecode_blocks.bin`) with `src/sycl/qdecode.h` and compares them with llama.cpp's dequantization hashes; `qdecode_random` (added when `reference/llama.cpp-qwen4` is built) compares 3,000 random blocks of each type with ggml itself.

   **A separate n-gram table (Q4.8c).** The test `ngram_table` runs sluice on the CPU with Unsloth's Qwen4 model and a second table file. It is added when you pass `-DSLUICE_TEST_MODEL_QWEN4=<the first file>` and `-DSLUICE_TEST_NGRAM_TABLE=<the second table>`, and skips without the files. With `-DSLUICE_TEST_MODEL` set it also checks a model that has no table.

   **The Qwen4 Q8_0 files (Q4.8d).** `-DSLUICE_TEST_MODEL_QWEN4_Q8=<first file of ggml-org's Q8_0>` adds `q4_q8`; `-DSLUICE_TEST_MODEL_QWEN4_XL=<first file of Unsloth's UD-Q8_K_XL>` with `-DSLUICE_TEST_NGRAM_TABLE=<Unsloth's BF16 table>` adds `q4_q8_xl`. Both run on the CPU and skip without the files.

   **antirez's Qwen4 file (Q4.8e).** `-DSLUICE_TEST_MODEL_ANTIREZ=<the file>` adds `reference_qwen4_antirez`, `reference_qwen4_antirez_long` and `q4_antirez_*`; the oracle is `docs/roadmap/epic-evidence/Q4/oracle-antirez` (or `-DSLUICE_TEST_ANTIREZ_ORACLE=<dir>`), 164.8 GB, not in git; without it they skip. To record it, run the commands of the Unsloth oracle below on this file, then the two noise samples: build `reference/llama.cpp-qwen4` twice more, with `-DGGML_LLAMAFILE=OFF` (`r`) and with `-DGGML_CPU_REPACK=OFF` (`n`), link `tools/ref_dump.cpp` and `tools/ref_mtp.cpp` against each, and run them with `REF_FORCE_TOKENS=<the oracle's greedy ids>` into `<prompt>r.*` (all prompts, `p37.mtp`, `p1314.mtp`) and `<prompt>n.*` (`p8k` and the two `.mtp`); `p37g64r.ids` is the argmax of a free 64-token `r` run. The test `mtp_exempt` (no model) checks the one exemption of `q4_antirez_mtp_long`.

   **The draft loop (Q4.9f-b).** `draft_ctl` (no model, always built) checks the depth the cost model picks for synthetic times. With `-DSLUICE_TEST_TINY_QWEN4=<dir>` (the set of the next paragraph) `q4_draft_tiny` (4 to 6 minutes under Intel SDE) checks that greedy output and logits are the same with drafting off, at fixed depths 1 to 4 and with the cost model (`--draft-cost on`), on four prompts that cross the indexer's sparse limit and with a test switch that makes the random head's drafts right at a seeded rate; `q4_rollback_tiny` runs the rollback test of Q4.7 on the tiny model. Work directory `q4_draft_tiny`. See [testing](../dev/testing.md#the-draft-loop-on-qwen4-tiny-q49f-b).

   **DASLab's Qwen4 files (Q4.12k).** `-DSLUICE_TEST_DASLAB_IQ3XXS="part1;table;dumps"` and `-DSLUICE_TEST_DASLAB_IQ3S="part1;table;dumps"` add, per file, `q4_daslab_<tag>` (the CPU against llama.cpp's recorded dumps), and in a SYCL build `q4_gpu_daslab_<tag>` (the file starts on the GPU with no setting and two runs give the same text) and `sycl_q4layer_daslab_<tag>` (every tested layer on the GPU against the CPU). It also adds the four `q4_daslab_forward_*` and `q4_gpu_daslab_forward_*` runs per file against llama.cpp and, in a SYCL build, `q4_gpu_daslab_ref_<tag>` (the GPU on the 19-token prompt; `SLUICE_TEST_DASLAB_STUDY=1` also prints the one recorded study of the IQ3_XXS file); `-DSLUICE_TEST_MODEL` adds `sycl_lowiq` (the low-bit kernels on random blocks). The floors, factors, the one exemption and the study are in [testing](../dev/testing.md).

   **The tiny Qwen4 (Q4T).** `-DSLUICE_TEST_TINY_QWEN4=<dir>` adds `q4_tiny`: sluice on the CPU on a miniature of the real architecture (8 layers, hidden size 512, 16 experts, sparse selection from the 36th token, the n-gram layer and the MTP head) against an independent PyTorch oracle (Qwen's own transformers code in float32) and llama.cpp, on four token sequences (24 to 700 tokens) and three files (routed experts Q4_K, Q8_0, and the low-bit mix of DASLab's builds; the 280-token sequence of the last one is a recorded study, skipped unless `SLUICE_TEST_IQ_STUDY=1`, see [testing](../dev/testing.md)). On a machine without AVX-VNNI-INT8 `q4_loader` takes `SLUICE_TEST_EMULATOR` as `q4_tiny` does. The `q4_tiny` test needs no model file and runs in about two minutes (104 to 145 s under Intel SDE on carl, a machine without AVX-VNNI-INT8, with its three files; 26 to 58 s with the first two: `SLUICE_TEST_EMULATOR='sde64 -lnl --' ctest ...`); the set (`<dir>`, about 2.1 GB, outside git) is made by `tools/tiny/make_tiny.sh` ([Qwen4 tiny](../dev/testing.md#qwen4-tiny-q4t)); the test skips (77) without it and fails if a file of the set does not match its `SHA256SUMS`. Needs `g++` (it builds `tools/ref_compare.cpp` into its work directory) and Python 3. `-DSLUICE_TEST_DASLAB_IQ3XXS="part1;table;dumps"` and `-DSLUICE_TEST_DASLAB_IQ3S=...` add `q4_daslab_iq3_xxs` and `q4_daslab_iq3_s`: a real DASLab file on the CPU against recorded llama.cpp dumps; three per-layer limits of the IQ3_XXS file print as `SUPPORTED floor` lines, the floors recorded with the BF16 table ([testing](../dev/testing.md)). The two DASLab tests need the real file, an n-gram table and the recorded dumps, and skip (77) when one is missing. Three more tests need no model and no GPU and cover the batch kernels of the low-bit IQ types (Q4.12k-b1 round 3; [sycl-kernels](../dev/sycl-kernels.md#low-bit-iq-experts-q412k-b1-checked-on-the-gpu-in-q412k-b2)): `qdecode` (its host model of the two-step accumulation), `lowiq_two_scale` (a source check of `kernels.cpp`) and, in a SYCL build, `lowiq_cpu_dev` (the decode and the accumulation as a plain SYCL kernel on the OpenCL CPU device; it is skipped (77) without a SYCL CPU device, and on a machine without AVX-VNNI-INT8 you run it under `sde64 -lnl --`).

   **The sparse path of the GPU forward (LP-B12).** In a JIT SYCL build (`-DSLUICE_SYCL_TARGET=`) on a machine without the Level Zero GPU, `lp_sparse` (no model) checks the selection and the list attention of `src/sycl/lp_sparse.cpp` on the OpenCL CPU device against a host reference, and with `-DSLUICE_TEST_TINY_QWEN4=<dir>` `lp_hybrid_tiny` (about 8 to 20 minutes under Intel SDE) runs the tiny model's CPU forward with those kernels in its loop at several lengths past the sparse limit; the first run of a fresh JIT cache is slower (`SYCL_CACHE_DIR`). Both skip (77) without a device. [testing](../dev/testing.md#the-sparse-path-on-the-opencl-cpu-device-lp-b12).

   **The Qwen4 hyper-connection kernels (Q4.9a).** The tests `sycl_kernels_hc` (with `-DSLUICE_TEST_MODEL_QWEN4`) and `sycl_kernels_hc_antirez` (with `-DSLUICE_TEST_MODEL_ANTIREZ`) compare the GPU kernels of Qwen4's mixers with the CPU, on tensors of the file. They need a SYCL build and a GPU.

   **The Qwen4 GPU against the reference oracle (Q4.9e).** A SYCL build with `-DSLUICE_TEST_MODEL_QWEN4` adds `q4_gpu_forward_short`, `q4_gpu_forward_long`, `q4_gpu_gen` and `q4_gpu_refusals`; with `-DSLUICE_TEST_MODEL_ANTIREZ`, the `q4_gpu_antirez_*` ones. They run `sluice` on the GPU against the recorded oracles with the limits of the CPU tests (the scripts of `q4_forward_*` and `q4_gen` with `Q4_GPU=1`), and check the edge of the dense reach (since LP-B3 a prompt over 2,051 tokens is refused and a generation stops cleanly at 2,051 tokens only with `SLUICE_GPU_SPARSE=0`; by default they run on the sparse path; the refusal of `--draft-max` was lifted in Q4.9f). Each of them also checks, from the run's `--stats` table, that the GPU forward did the decoding (the `gpu` stage has time, the CPU forward's stages have none), so a run that fell back to the CPU fails. Each takes 7 to 31 seconds (measured: `docs/roadmap/epic-evidence/Q4/9e/numbers.md`; the refusal tests with their added GPU run a few seconds more), up to 20 GB. `q4_gpu_antirez_gen` passes with no margin: the GPU follows the reference for 5 steps and the floor is 5 (the step-5 token is the one the reference's own noise run takes, [testing.md](../dev/testing.md)); a change that moves that flip earlier fails it. `q4_gpu_antirez_own_scratch` (about 40 seconds) checks that with nothing set (the own BF16 kernels are the default since KO-BF16-SWITCH W1) their device scratch is reserved at the load for batches of the smaller of `-b` and `-c` and allocated once, at the first own product, that nothing is reserved with `SLUICE_BF16_OWN=0`, and that `SLUICE_BF16_OWN=1`, `2`, `off` and the empty value reserve the same as nothing set (only exactly `0` turns the kernels off); `sycl_bf16_over` and `sycl_bf16_over_part` (no model) check that a request above that reservation stops the process with its message ([testing.md](../dev/testing.md)). `q4_gpu_antirez_ngram_ahead` (about 30 seconds) runs the 1,314-token prompt at `-b 512` twice, with the n-gram read-ahead on (nothing set) and off (`SLUICE_PLE_AHEAD=0`): `--stats` must say 2 batches from the read-ahead and 0 dropped with it on, 0 and 0 with it off, and the generated text must be the same.

   **The long prompts on the GPU (LP-B3).** A SYCL build adds (each with its model option and oracle; a test skips without its file): `q4_gpu_tiny` (the tiny Qwen4 on the GPU, 5 s, needs `-DSLUICE_TEST_TINY_QWEN4`), `q4_gpu_forward_8k` (about 2 minutes) and `q4_gpu_forward_20k` (about 4.5 to 6 minutes) with `-DSLUICE_TEST_MODEL_QWEN4`, `q4_gpu_antirez_forward_8k` (about 2.5 to 3 minutes) and `q4_gpu_antirez_forward_20k` (about 4.5 to 6 minutes) with `-DSLUICE_TEST_MODEL_ANTIREZ`, and `q4_gpu_draft_long` and `q4_gpu_antirez_draft_long` (the drafted text equals the undrafted one across 2,051 tokens and at 8K, and the draft head's short pass over the prompt leaves the same state as its full pass; 7 to 8 minutes each). These durations are of two single runs of each test at commit bd419e06: `q4_gpu_forward_8k` 103.8 to 111.7 s, `q4_gpu_forward_20k` 309.5 to 329.6 s, `q4_gpu_antirez_forward_8k` 143.7 to 163.1 s, `q4_gpu_antirez_forward_20k` 303.2 to 316.6 s, `q4_gpu_draft_long` 172.6 to 182.6 s and `q4_gpu_antirez_draft_long` 205.1 to 213.5 s. The last two have had more runs since the check of the draft head's two passes was added: one run each on 28 December 2026 took 401 s and 459 s. Task 4b's final review (commit 8f3a5931) measured `q4_gpu_forward_20k` at 270.2 s and `q4_gpu_antirez_forward_20k` at 290.9 and 361.9 s. The 8K and 20K ones are the CPU tests' scripts with `Q4_GPU=1`, with the same oracles, limits and noise samples (including the tie-order sample `i`), but for one check: the KL median of `q4_gpu_antirez_forward_8k` has factor 3 (its entry in `tests/q4_daslab_records.txt`, [testing](../dev/testing.md#qwen4-reference-noise-floor-and-thresholds)); up to 20 GB. Run them under the model lock; keep each run's stderr and the kernel log (`journalctl -k`, lines of the `xe` driver) when a run is lost to a GPU error.

   **Drafting on the GPU (Q4.9f).** With the tiny set (`-DSLUICE_TEST_TINY_QWEN4`): `q4_gpu_draft_tiny` (the draft loop on the GPU, head on the GPU and on the CPU, across the 35-token reach), `q4_gpu_rollback_tiny` (the rollback of every state), `q4_gpu_draft_default` and `q4_draft_default` (drafting at depth 1 by default, off with `--draft-max 0`; with `-DSLUICE_TEST_MODEL_QWEN4_Q8` a file without a head runs undrafted with a notice). With `-DSLUICE_TEST_MODEL_QWEN4` and `-DSLUICE_TEST_MODEL_ANTIREZ`: `q4_gpu_rollback` and `q4_gpu_antirez_rollback` (1,800 tokens, then batches of 63); with `-DSLUICE_Q4MTP_REAL_GPU=ON` also `sycl_q4mtp_antirez` (the GPU head against the CPU head on antirez's head). All skip without a Level Zero GPU.

   **The whole Qwen4 forward on the GPU (Q4.9d).** The tests `sycl_q4fwd_q4` and `sycl_q4fwd_antirez` (with `-DSLUICE_TEST_MODEL_QWEN4` and `-DSLUICE_TEST_MODEL_ANTIREZ`) run the whole model on the GPU and on the CPU on a 37-token prompt, 16 greedy steps and a 120-token batch and compare layer by layer and at the output. They need a SYCL build and a GPU, use up to 20 GB and take about 1.5 minutes each (measured: 84.8 s and 90.5 s, `docs/roadmap/epic-evidence/Q4/9d/round-2/ct_b-sycl_q4fwd_q4.log` and `ct_b-sycl_q4fwd_antirez.log`; the CPU runs the clean chain and three noisy chains of the model first).

   **One Qwen4 layer on the GPU (Q4.9c).** The tests `sycl_q4layer_q4` and `sycl_q4layer_antirez` (with `-DSLUICE_TEST_MODEL_QWEN4` and `-DSLUICE_TEST_MODEL_ANTIREZ`) run layers of the model on the GPU and on the CPU and compare them tensor by tensor. They need a SYCL build and a GPU, the CPU runs the 40 layers on 120 tokens first (a few minutes) and they use up to 20 GB.

   **The GPU backend's weight types (Q4.9b).** The tests `sycl_dense_q4`, `sycl_dense_antirez` and `sycl_dense_q35` (with `-DSLUICE_TEST_MODEL_QWEN4`, `-DSLUICE_TEST_MODEL_ANTIREZ` and `-DSLUICE_TEST_MODEL`) run the GPU backend's own matrix path and its embedding decode against the CPU on real weights. They need a SYCL build and a GPU.

   **The Qwen4 GPU kernels (Q4.8).** The test `sycl_kernels_q4` compares the GPU matrix kernels of the Q4_K, Q5_K and BF16 types with the CPU kernels, on tensors of the Unsloth Qwen4 file and on random blocks. It is added to a SYCL build when you pass `-DSLUICE_TEST_MODEL_QWEN4=<the first file>`, and it skips (exit status 77) without the file or a GPU. It takes about 1 second with the model file in the page cache and 0.3 GiB of resident memory. It holds the model lock.

6. Build sluice and the tests again.

   ```sh
   cmake --build build
   ```

   The SYCL build is the default ([Build](setup.md#build)). The next subsection lists the facts about the SYCL build and its tests.

7. Run the full set. This is the full gate of the [verification tiers](../dev/testing.md#verification-tiers) (before the user's test and at the end of each epic); a step is verified by the tiers' Tier 1 tests, not by this run (the server's tests are registered only in a core-only build, [build](../dev/build.md)). It reads the model many times and takes a long time. On the test machine, the 213 tests of a SYCL build took about 2 h 50 min, one after the other (25 December 2026; with the model options for Qwen3.6, for Unsloth's UD-IQ4_XS, UD-Q8_K_XL and BF16 n-gram table, ggml-org's Q8_0 and antirez's file of Qwen4, and for `Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf`; without those for DASLab's files and the tiny Qwen4). With fewer model options there are fewer tests. Run it when the machine is on AC power and idle.

   ```sh
   ctest --test-dir build --output-on-failure
   ```

   [testing](../dev/testing.md#verification-tiers) has the names of the tests by tier, and it says what the tests guard. `ctest --test-dir build -N` lists the tests of your build, with their number. Four facts about the full set:

   - `gpu_present` also runs `ldd` on `sluice` with `LD_LIBRARY_PATH` unset: every library must be found, and none may be a `libmkl_` library (sluice does not use oneMKL since KO-BF16-SWITCH W2).
   - `gpu_present` runs the `sycl_mem` test with `LD_LIBRARY_PATH` unset. It FAILS (it does not skip) when the build finds no Level Zero GPU. A binary that cannot load the oneAPI libraries therefore cannot turn all GPU tests into silent skips.
   - On a machine that has no GPU, set `SLUICE_TEST_ALLOW_NO_GPU=1`. Then `gpu_present` reports a skip (exit 77), and the GPU tests skip with their reason (`no Level Zero GPU (<reason>): skipped`).
   - Tests that write large dump files remove them automatically when they pass and keep them when they fail; set `SLUICE_TEST_KEEP_DUMPS=1` to keep dumps after a pass.
   - `lp_flash_hash` checks the bit hashes of flash list attention against `tests/test_lp_flash_hashes.txt` (skipping entries marked `PENDING_LAPTOP_GPU` until recorded on the GPU; changing expected hashes requires explicit approval with `SLUICE_LP_HASH_APPROVE=1`).
   - The number of registered tests depends on which model and build options are enabled; run `ctest --test-dir build -N` to see the exact list for your build.

   `ctest -j` is safe. The tests that load the model or hold many GiB share the ctest resource lock `model`, and they run one at a time. The light tests (`names`, `cmake_config`, `gpu_present`, `expert_cache`, `sampler`, `governor`, `kernels`, `io_probe`) run in parallel with them.

   The peak RSS of each model test (process tree, measured serially) is:

   - `reference` 17.4 GiB, `reference_gpu` 17.4 GiB
   - `sycl_gpu` 11.0 GiB, `draft62` 11.6 GiB
   - `cli` 8.2 GiB, `prompt_cache` 6.6 GiB
   - `sycl_mem` 4.3 GiB, `rollback` 4.0 GiB, `sycl_kernels` 3.0 GiB
   - light tests: `gpu_present` 1.2 GiB, `io_probe` 0.6 GiB

   Without the lock, four of these tests together exceed 32 GiB, and the kernel kills the run. These peaks include reclaimable model pages (the page cache of the mapped model file). A full `ctest -j4` uses about 12 to 13.5 GiB, because `sycl_gpu` holds locked memory that the system cannot reclaim. In the measured runs, MemAvailable fell from about 22 GiB to 9.0 to 11.4 GiB. In a run under an 18 GiB cap it fell to 10.5 GiB, and that run passed. Start with at least 14 GiB of available memory.

   If you run sluice tests or mutations from inside another application (an editor, OpenCode), run each one in its own capped scope. An out-of-memory kill then stays inside the scope and does not take the application down. The rule is in [AGENTS.md](../../AGENTS.md#constraints). Run one model run at a time under `build/model-run.lock` (`ctest -j1` or `-j2`). The runner takes the lock; never put it around a helper that takes it itself. Qwen4 runs and reference runs use `MemoryMax=20G`, the others 16G, and each model test has `timeout 3600` inside its scope:

   ```sh
   flock build/model-run.lock systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 timeout 3600 <command>
   ```

8. To run only the reference comparison by hand, run these commands:

   ```sh
   tests/verify_reference.sh models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf build
   tests/verify_reference.sh models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf build --cpu
   ```

   Without `--cpu`, in a SYCL build (the `CMakeCache.txt` of the build directory has `SLUICE_SYCL:BOOL=ON`), the script starts sluice once on the verify prompt. It prints `no Level Zero GPU (<reason>): skipped` and exits 77 only when sluice reports the note "no SYCL GPU". It exits 1 when sluice dies or runs without a report of `(SYCL)`. In a CPU-only build (`SLUICE_SYCL=OFF`), it prints a skip note and exits 77. ctest names the GPU run `reference_gpu`.
9. Do not tighten the thresholds in `tests/compare_logits.py`. The results cannot be bit-exact. The rule and its reason are in [AGENTS.md](../../AGENTS.md#verification-rules).
10. After a change to a GPU kernel, `sycl_kernels` and `sycl_gpu` must pass; a change that touches the Q4_K, Q5_K or BF16 kernels must pass `sycl_kernels_q4` too; a change to the packed inputs (`SLUICE_PACK_ONCE`) must pass `sycl_pack` (on the GPU also with `SYCL_PACK_PRODUCTS=1`) and `sycl_pack_stale` (a packed input used after the next stage's pack must end the run with the lifetime message); both skip, with the reason printed, when there is no GPU. The rule is in [AGENTS.md](../../AGENTS.md#verification-rules).

## Facts about the SYCL build and its tests

### Build

- C is built with gcc, not icx, because icx uses fast-math.
- The icpx link needs `-no-intel-lib=libimf` (CMake sets it). Without it, the binary carries the `expf`, `exp`, `logf` and `powf` of Intel, and the CPU results change.
- Device code is built ahead of time for this GPU (Lunar Lake / Xe2). The CMake cache variable `SLUICE_SYCL_TARGET` (default `intel_gpu_lnl_m`) goes to every SYCL unit and to the link. An empty `-DSLUICE_SYCL_TARGET=` gives the JIT build, which compiles every kernel on the first run of a new binary. An AOT binary runs only on that GPU.
- A build of sluice and the SYCL tests from scratch takes about 80 s (22 s for the JIT build).
- `tools/sycl/container_build.sh` makes the same build in the oneAPI container (`build-container/`). It does this:
  - It runs with `--security-opt seccomp=unconfined`, because the default profile of podman blocks `io_uring_setup`, which `io_probe` needs.
  - It builds `ref_dump` and `ref_mtp` with the gcc of the container in `reference/llama.cpp/build-container`. The `ref_dump` of the host needs a newer glibc.
  - It sets `SLUICE_SYCL_UNMAP_DELAY_MS=2000`. The driver 1.14.37020 of the container crashes at exit if imported memory is unmapped within about a second of its free. The host driver does not crash. A value of 0 (or unset) unmaps at once.

### Run

- Run the program as `build/sluice <options>`. The default GPU path and `--gpu` run the SYCL forward pass (`src/sycl/gpu_sycl.cpp`). `--cpu` runs the CPU path. There is no separate flag.
- The CPU waits for part A up to the routing. Then it does the handoff and enqueues the shared expert, the routed experts and part A of the next layer.
- `SLUICE_SYCL_HANDOFF=drain` enqueues the shared expert with part A instead. The wait then covers it. The handoff test `sycl_gpu` T5 compares the two.
- `SLUICE_BF16_OWN=0` turns off sluice's own BF16 kernels (the default since KO-BF16-SWITCH W1): the large BF16 products then take the in-house kernel, to compare the two.
- `SLUICE_SYCL_NO_PREFETCH=1` turns the prefetch off, to time what it does for the CPU side. Qwen4 on the GPU reads experts ahead too since Q4.10e (batches of 1,024 tokens or more; `SLUICE_Q4_PREFETCH_MIN=N` changes that); the switch turns it off there as well, and `q4_gpu_prefetch` / `q4_gpu_antirez_prefetch` check that the results are byte-identical with it on and off.
- `SLUICE_GPU_TIMING=1` prints, for each batch of 1,024 tokens or more (Qwen4: 256 tokens or more), the decode time split into CPU enqueue, waiting for the GPU, handoffs and prefetch calls (Qwen4: the handoffs, the prefetch waits and calls, the misses and hits; `=2` adds the per-layer table).
- `SLUICE_GPU_PROFILE=1` makes every marked step wait for the GPU. Qwen3.6 prints the wall time per kind of step at exit; Qwen4 prints one table per batch of 256 tokens or more, after the batch (`gpu profile q4 batch N: pos0=... n=... outputs=..., wall ... s (steps run one at a time):`, stage rows and `(not timed)`). Batches under 256 tokens, such as generated tokens, are not profiled unless the test switch `SLUICE_TEST_Q4_PROF_DECODE=1` is also set: Qwen4 then prints one more table at exit, which adds them up ([GPU backend](../dev/gpu-backend.md#timing-and-debug-switches)). The steps run one at a time, so the totals are above the unprofiled GPU time. `SLUICE_GPU_PROFILE=2` prints the same Qwen4 tables with six of the stages split into their calls (rows such as `moe_experts.down`); it waits more often and is slower still.
- `SLUICE_PIECE_LOG=1` traces the frees of pieces.
- `SLUICE_GOV_LOG=1` prints one governor line per tick: process memory, budget, pressure steps, memory returning, MemAvailable and PSI.

### Tests and tools

- `sycl_kernels` has a real-layer case. It reads `tests/data/experts-l18-1314.i32`, the routed-expert ids of layer 18 for a prompt of 1,314 tokens (1,314 x 8 int32). The test fails if the file is missing. Regenerate the file with these two commands:

  ```sh
  build/sluice -m <model> --tokens build/bench/long.ids --warm-tokens 1314 -n 1 --temp 0 -c 131072 -b 2048 --cache-mib 8192 --dump-experts dump.i32
  python3 tools/sycl/cut_layer.py dump.i32 1314 18 tests/data/experts-l18-1314.i32
  ```

- The attention check (`check_y3b`) is part of `sycl_kernels`. It builds a random F16 KV of 131,072 cells (about 270 MiB of shared memory) and takes about 35 s. These variables control it:
  - `SYCL_CHECK_Y3B_ONLY=1` runs only this check.
  - `SYCL_CHECK_ATTN_DEFAULT_ONLY=1` runs only the default kernel selection.
  - `SYCL_CHECK_CTXMAX=n` limits the context.
  - `SYCL_CHECK_ONE=pos0,n,nsplit,all_variants` runs one case.
  - `SYCL_CHECK_ATTN_BENCH=ctx,n[,variant|-1 all|-2 default[,nsplit]]` times a shape without a reference.
- The same test checks the small kernels (rmsnorm, elementwise, conv, DeltaNet, rope, routing, combine). These variables control that check:
  - `SYCL_CHECK_Y3A_ONLY=1` runs only the small kernels.
  - `SYCL_CHECK_PICK_ONLY=1` runs only the check of which batch kernel a dense product takes (`check_mm_pick`).
  - `SYCL_CHECK_CASE=rmsnorm|ew|conv|gdn|rope|route|combine` runs one kernel.
  - `SYCL_CHECK_TIME=1` times every layout.
- The GPU throttles under sustained load (PL1). Take kernel timings per clock state:
  - `python3 -I tools/sycl/y3b_clock_timing.py run OUT TAG sycl:CTX,N ...` and `analyze OUT TAG` time attention.
  - `tools/sycl/y3a_clock_timing.py` times the small kernels per clock state. `tools/sycl/y3a_mutate.py` runs their mutation checks.
  - `tools/sycl/y2_clock_timing.py` times the matrix kernels.
  - `python3 -I tools/sycl/y4_clock.py run OUT <bench command>` samples the GPU clock (`act_freq`, `throttle/reasons`, `ADP1/online`) around a benchmark. `analyze OUT OUT/prefill.jsonl prompt_tps ...` then reports each run by clock state.
- `tools/bench.py` runs `build/sluice`. `SLUICE=path` picks another binary, `SLUICE_BASE=path` alternates with an older one, and `BENCH_OUT=dir` moves its raw output.
- The ctest `sycl_gpu` (`tests/test_sycl_gpu.cpp`) checks the SYCL forward pass against the CPU path, the rollback fallback, and the deferred frees of pieces inside a GPU decode.
- `tools/sycl/y4_compare_logits.py A.logits B.logits` compares two `--dump-logits` files.
- `tools/sycl/y4_rss_after_load.py SLUICE ARGS...` prints the process memory right after the load.

### Memory of the SYCL build

- With a fixed cache (`--cache-mib N`, or the default without `--mem-target-gib`), a SYCL build makes every expert cache piece (64 MiB each) at load, with 4 helper threads in parallel. No import then stalls the GPU during a prompt. With the imports inside the prompt, a cold prompt of 1,314 tokens was 1.0 to 2.4 s slower.
- The load takes about 1.7 s longer for this (2.2 to 2.5 s against 0.65 s). The process holds the whole cache from the start: about 13.9 GiB resident at `--cache-mib 8192 -c 131072`. Without the cache pieces it is 5.4 GiB: weights 2.0, KV 2.5 (imported whole), activations 0.65.
- With `--mem-target-gib`, the cache grows lazily as the prompt needs pieces (in parallel, with 4 helper threads). The process holds about 5.4 GiB after the load.
- The pieces of the cache are in RSS, as in the host cache, so `--mem-target-gib` bounds the process as in the host build. They are locked anonymous memory that is imported into Level Zero. They count in RSS and the system cannot swap them.
- The import of the KV commits the whole `-c` context at the start (about 2.5 GiB at 128K). The target must leave room for it.
- Memory that a shrink frees leaves the process at the end of the decode and is back in MemAvailable at once. An earlier design used `sycl::malloc_shared` pieces. They returned about 11 s late and the system swapped them under pressure. The `returning` mechanism of the governor for late returns is still in the code, but nothing uses it now.
- Prompts of 2 to 63 tokens give each token exactly the result of its decode alone, because the small-batch kernels keep the summation order of `sk_mv`.

## Benchmark

1. Connect the charger. `tools/bench.py` stops with `power: AC online=0, battery N% Discharging, stopped at <context>` when the charger is out or the battery drains.
2. Close other heavy programs. Each record keeps the load average and the package temperature. A busy desktop changes the results by tens of percent.
3. Run the prefill benchmark with 4 repetitions.

   ```sh
   python3 -I tools/bench.py prefill 4
   ```

   It measures the `long` prompt of 1,314 tokens (`tests/data/bench/long.txt`) and the 8,192-token `build/igpu/real8k.ids`, warm and cold, with `--cache-mib 8192` and with `--mem-target-gib 16`, at `-c 131072 -b 2048`. The file of 8,192 token ids is not in the repository (it came from an early GPU trial). To run only the prompt of 1,314 tokens, add the filter `long`: `python3 -I tools/bench.py prefill 4 long`.
4. To compare against an earlier build, copy the old binary and set `SLUICE_BASE`.

   ```sh
   SLUICE_BASE=/path/to/old/sluice python3 -I tools/bench.py prefill 4
   ```

   Each setting then runs next to a `(base)` copy. The order inside each pair alternates from round to round, which removes the bias of the first run.
5. Read the median and the range that the script prints. The raw records are in `build/bench/prefill.jsonl`. Treat differences that are smaller than the range as noise.
6. `tools/bench.py` has other experiments: `gpu` (generation at 8K, 32K and 131K cells, GPU against CPU), `reuse`, `mtp` and others. Run `python3 -I tools/bench.py <name> 3`.
7. For a quick check (about 5 minutes) that a change did not slow sluice down, use `tools/regress.py`:

   ```sh
   flock build/model-run.lock systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 timeout 3600 python3 -I tools/regress.py
   ```

   The script runs the four sweep metrics (warm prefill of 1,314 tokens and of real 8K, and the generation after each) in at least 3 alternated repetitions. It prints PASS, WARN or FAIL for each metric against `tools/regress_ref.json`. FAIL means a drop beyond the noise band. The band is the larger of two values: 15% for prefill or 6% for generation, and the relative range of the repetitions.

   - `SLUICE_BASE=/path/to/old/sluice` compares against a base binary in the same session instead.
   - The script refuses to start above load 2. It needs `build/igpu/real8k.ids` (not in git). The script says how to restore it.
   - The output names a power limit that differs from the reference. Two cases count: PL1 or PL2 (the lower of the MSR and MMIO zones) differs from the reference by more than 1 W, or it changes between the readings before and after the runs. In both cases, the script prints every verdict that would be a FAIL as `WARN (power limit ...; not a regression verdict)`, and the exit code stays 0. A lower cap, not the code, can have caused the drop. Set the same cap before you compare. Or rewrite the reference with `--write-ref` on a quiet machine, after a change that you accept as the new speed, and record it in [results](../results.md).
   - A verdict marked `loaded` (the run or the reference was taken above load 2) must be repeated on a quiet machine before you trust a FAIL. On a loaded machine, one slow patch can hit three repetitions of one binary in a row ([history](../history/2026-11-epic/results.md)).
   - `tools/regress.py` and `tools/bench.py` watch MemAvailable while a run is live (`tools/memwatch.py`). They kill the run below 3 GiB and log the lowest value. `--no-memwatch` or `BENCH_MEMWATCH=0` turns this off, and `BENCH_MEMWATCH_GIB` sets the limit.
   - For other model runs, start the watchdog beside a named scope: `python3 -I tools/memwatch.py NAME.scope watch.jsonl --min-gib 3 &` and `systemd-run --user --scope --unit=NAME -p MemoryMax=16G -p MemorySwapMax=0 ...` (20G for Qwen4 and reference runs), under `build/model-run.lock`.

   Warning, if you repeat the comparison with llama.cpp: do not run the graphics-API GPU backend of llama.cpp (built with `-DGGML_VULKAN=ON`) without a watchdog. With `-ngl 99 --n-cpu-moe 99 -c 131072`, it holds 16 to 23 GiB of GPU-visible memory outside the RSS of the process and outside the cgroup cap. On this 32 GiB laptop, it left MemAvailable at 0.7 to 2.4 GiB in 11 of 12 runs. The session crashed after those runs on 2026-11-24 (gnome-shell aborted). The cause was not diagnosed, and this is the probable one. Run any llama.cpp GPU backend only under `tools/memwatch.py` (stop below 3 GiB), in a 14G scope, with a lower context or fewer GPU layers. Never run two model runs at once (`flock build/model-run.lock`). The harness of that comparison is not a committed tool.
8. For a long run that shows speed and temperature over time, use `tools/bench_sustained.py <hours> <log>`. To test the governor under memory pressure, run `tools/memhog.py` beside sluice.
