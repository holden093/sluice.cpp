# Qwen4-35B-A3B

Status: supported. On the GPU (the default): antirez's Q4_K file, Unsloth's UD-IQ4_XS and DASLab's IQ3_S and IQ3_XXS files, with drafting by the MTP head and with contexts over 2,051 tokens on the sparse path. The CPU (`--cpu`) runs every supported file; the Q8_0 and Q8_K_XL files run there only. The Unsloth file matches the llama.cpp reference on prompts of 37, 1,314, 8,192 and 20,000 tokens. `sluice-server` and `sluice-agent` have run it on the laptop's GPU in short runs, not yet in long use ([the Qwen4 test](../runbook/test.md)).

Known fault and work for after the user's first test: DASLab's IQ3_XXS file has a rare GPU fault (the program ends with a device loss; to be investigated); support for Unsloth's UD-Q4_K_XL file and more GPU speed are planned. Since 23 December 2026 (KO-BF16-SWITCH W1 and W2) sluice's own BF16 kernels take the large BF16 prompt products by default (`SLUICE_BF16_OWN=0` takes the in-house kernel), and sluice no longer uses Intel's oneMKL, which took them before; in the last measurement against it (22 December 2026) the own kernels were slower on the large products ([results](../history/2026-12-results/results.md#qwen4-the-own-bf16-prompt-kernels-after-ko-bf16-tune-k1-and-k2-22-december-2026-measured)).

Architecture name in the GGUF file: `qwen4exp`. Unsloth's files are two parts: part 1 holds the model and the tokenizer, part 2 the n-gram table (a separate table file can stand in for it, `--ngram-table`; DASLab's GSQ-RCO files have no part 2 at all and need one). ggml-org's Q8_0 is three parts: part 1 the tokenizer, parts 2 and 3 the weights, with the table in part 2. antirez's file is one file with the table inside. The checksums are in [supported files](supported-files.md).

## The supported files

Download each file from its pinned revision, not from `main` (antirez's and Unsloth's `main` hold other bytes): [pinned download URLs](supported-files.md#download-pinned-revisions).

- **Unsloth UD-IQ4_XS** (`Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf`): the file that the reference tests use. It runs on the GPU (the default) and on the CPU (`--cpu`) since Q4.9e; on the GPU, drafting works since Q4.9f (the head runs on the device) and a context over 2,051 tokens runs on the GPU's sparse path by default since the long-prompt step (LP-B3; `SLUICE_GPU_SPARSE=0` restores the old stop at 2,051).
- **Unsloth UD-Q8_K_XL** (part 1, 40.5 GB, with Unsloth's BF16 table): an 8-bit option; CPU only. Dense matrices are BF16, experts Q8_0, the MTP block's experts BF16.
- **ggml-org Q8_0** (three parts, 49 GB): an option, CPU only; it is the base of the quality comparisons. It has no MTP head: a plain run goes without drafting and prints `note: this model file has no MTP head: running without drafting`; only an explicit `--draft-max N` is refused.
- **antirez Q4_K-Routed-BF16** (one file, 65 GB): Q4_K routed experts, every other tensor BF16, the BF16 table inside. It runs on the GPU (the default) and on the CPU (`--cpu`) since Q4.9e, with the same limits as the Unsloth file on the GPU. It has reference tests with its own oracle, on both.

In the config file the files answer to different `[model NAME]` names: antirez's to `Qwen4` and `35B-A3B`, the Unsloth and ggml-org files to `256x23B` only ([per-model sections](../runbook/settings.md#per-model-sections)).

The two Q8_0 files are larger than the 32 GiB of memory: sluice streams their routed experts from the SSD, as for the other files. On the CPU they generate about 6 tok/s against 9 to 10 for UD-IQ4_XS (results, "Qwen4 Q8_0 files on the CPU").

- **DASLab GSQ-RCO IQ3_XXS and IQ3_S** (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, 15.5 and 16.6 GB, revision 5ad37d06): the routed experts are a mix of IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS and IQ1_M by layer, the dense matrices Q8_0, Q4_K, IQ4_XS and BF16, the MTP block Q4_K. **CPU supported (Q4.12k-b1) and GPU supported (Q4.12k-b2)**, with no switch: the prompt's low-bit experts take the format-generic kernel, a decode step the few-member kernel ([which kernel](../dev/sycl-kernels.md#which-kernel-runs-a-routed-expert)). They have no part 2: use a DASLab table with `--ngram-table` ([supported files](supported-files.md)). Every GPU stage of layers 0 to 15, 38 and 39 agrees with the CPU within the kernel rule, and two GPU runs generate the same text. Against llama.cpp the CPU passes the Qwen4 rule (IQ3_XXS with three small floors on the 19-token prompt); the GPU passes with recorded factors, one exemption and one supported floor, with one routing share kept as a study ([testing](../dev/testing.md)). Against antirez's file on the GPU, generation is about 1.6 times as fast and the warm prompt is about level: a little ahead with `-b 512`, not settled at the default batch ([results](../results.md)).

## What works

- The tokenizer. It gives the same ids as llama.cpp for the test texts. The tests check this with the vocabulary only.
- The profile `profiles/qwen4exp.profile`: the chat text, the stop tokens and the sampling values of Qwen's model card.
- Reasoning effort: four levels, `xhigh`, `high` (default), `low` and `off`. `off` is the same as `think = off`. In `-i` and `--tui`, `/effort LEVEL` sets the level.
- Tool calls: the parser reads the call syntax of Qwen4. The tool results go back as turns of the `tool` role.

## GPU status

- **Unsloth UD-IQ4_XS**: the first file chosen for the GPU (user decision, 2026-12-07). It runs on the GPU since Q4.9e (the n-gram layer's rows are fetched on the E-cores since Q4.10n); the MTP head and, since the long-prompt step, contexts over 2,051 tokens run on the GPU too (the sparse path).
- antirez's file and DASLab's IQ3 files run on the GPU too ([the supported files](#the-supported-files)).

## Quality of the file and its tables

Measured with llama.cpp against its Q8_0 file (conditions and the meaning of each number: [results](../results.md), "Qwen4 files against Q8_0"). PPL ratio is perplexity divided by Q8_0's (1 is the same); KL is the distance of the next-token probabilities from Q8_0's (0 is identical). The base is itself an 8-bit file: a small KL, as UD-Q8_K_XL's 0.028 and 0.017, is the distance between two 8-bit files, not the distance from the full-precision model (not measured). Read the numbers as a comparison with UD-IQ4_XS against the same base.

| File | prose: PPL ratio / mean KL / same top token | code: PPL ratio / mean KL / same top token |
|---|---|---|
| Unsloth UD-IQ4_XS with its IQ4_NL table | 1.007 ± 0.006 / 0.070 ± 0.002 / 89.6 ± 0.4% | 0.997 ± 0.005 / 0.035 ± 0.002 / 95.1 ± 0.3% |
| Unsloth UD-IQ4_XS with Unsloth's BF16 table | 1.007 ± 0.006 / 0.071 ± 0.003 / 89.6 ± 0.4% | 0.997 ± 0.005 / 0.038 ± 0.002 / 94.9 ± 0.3% |
| Unsloth UD-Q8_K_XL with Unsloth's BF16 table | 1.000 ± 0.004 / 0.028 ± 0.001 / 93.7 ± 0.3% | 1.000 ± 0.004 / 0.017 ± 0.001 / 97.1 ± 0.3% |
| antirez Q4_K-Routed-BF16 | 1.016 ± 0.006 / 0.062 ± 0.003 / 90.4 ± 0.4% | 1.007 ± 0.005 / 0.029 ± 0.002 / 95.7 ± 0.3% |

Unsloth's BF16 table is the recommended pairing for the Unsloth file (decision of 2026-12-08). It is 38 GiB instead of 10.7 GiB, and its measured quality is equal to the IQ4_NL table's within uncertainty: mean KL against Q8_0 0.071 ± 0.003 against 0.070 ± 0.002 on prose and 0.038 ± 0.002 against 0.035 ± 0.002 on code (BF16 against IQ4_NL) (results, "IQ4_NL against BF16").

## Sampling

| Mode | temp | top_p | top_k | min_p | presence_penalty |
|---|---|---|---|---|---|
| Thinking (default, preset `planner`) | 1.0 | 0.95 | 20 | 0 | 0 |
| Not thinking (preset `chat`) | 0.7 | 0.8 | 20 | 0 | 1.5 |

These are the values of Qwen's model card and of the GGUF file.

## The model on the CPU

- Loader, types, forward pass, the n-gram layer and the indexer follow the reference: the 37-, 1,314-, 8,192- and 20,000-token prompts match it within its own noise (`docs/dev/testing.md`, "The qwen4exp tests"), and the blocks the indexer picks overlap the reference's as much as the reference's own noisy runs overlap each other. One rule differs on purpose: at exactly equal scores sluice takes the lower block id (CPU and GPU alike), llama.cpp whatever its `std::partial_sort` keeps. A greedy 64-token generation follows the reference's tokens for 37 steps; the reference's own untiled run leaves its tiled run at step 22.
- `--ngram-table FILE` (config `ngram_table`) reads another table: BF16, Q8_0 (DASLab's `ngram/` Q8_0 table, 20.3 GiB) or IQ4_NL rows, from any publisher of this model, judged by the tensor's name, shape and type; Unsloth's BF16 table is recommended for the Unsloth file ([supported files](supported-files.md), [runbook](../runbook/running.md#the-n-gram-table)).
- The n-gram table is read row by row with `O_DIRECT` (16 reads of 4 KiB per token, about 1% of a token): it is not loaded and not in the page cache. Unsloth's IQ4_NL table is 10.7 GiB, part 2 of its split files; Unsloth's BF16 table is 38 GiB, a separate file chosen with `--ngram-table` or the config key `ngram_table`.
- Measured on the CPU (results.md, "Qwen4-35B-A3B on the CPU"): prefill 33 to 36 tok/s (best measured 37.6 tok/s at 1,314 tokens, warm cache, `-b 512`), generation 9 to 12 tok/s with the experts cached, from a context of 1.3K to 20K.

## The GPU forward, drafting and the limits

- The GPU forward is built (Q4.9e) and judged against the same reference oracles as the CPU (tests `q4_gpu_*`, docs/dev/testing.md). Drafting on the GPU is built (Q4.9f): the MTP head runs on the device (`SLUICE_Q4_MTP_GPU=0` keeps it on the CPU), the output is identical with and without it on antirez's and Unsloth's files, and on DASLab's IQ3 files at `--draft-max` 1 and 2 (at 3 or more their text can differ: [batch size and bits](../dev/sycl-kernels.md#batch-size-and-bits-measured-at-m12)). One-off numbers at depth 1 are in results.md, "Qwen4 MTP drafting on the GPU"; drafting is on by default at depth 1 (`draft_max = 1` in the profile and both presets; `--draft-max 0` turns it off, 2 and more is a flag). The ggml-org Q8_0 file has no MTP head: it runs without drafting and says so in one line. Contexts over 2,051 tokens run on the GPU by default (LP-B3: the indexer's selection and the list attention are device kernels, on when `-c` is above 2,051; `SLUICE_GPU_SPARSE=0` turns them off; judged on the GPU against the oracles in docs/dev/testing.md; the rule-5 questions of the 20K prompts are settled there: the tie-order noise sample and one lead-approved entry, and, for antirez's 8,192-token GPU run, one user-approved entry (factor 3 for its KL median, "Factors set by measurement (rule 5(b))"), [Qwen4 reference](../dev/testing.md#qwen4-reference-noise-floor-and-thresholds)). The indexer's keys are GPU kernels since Q4.10i; since Q4.10n the n-gram layer's table rows are fetched on the E-cores and the rest of it runs as GPU kernels ([gpu-backend](../dev/gpu-backend.md)). What is left on the GPU is speed (the first measurement, results.md, "Qwen4-35B-A3B on the GPU: first measurement (Q4.9e)"; the first measurement had unoptimised kernels; they are partly optimised since (Q4.10b-b, Q4.10b-d, Q4.10n)). The Q8_0 files stay CPU only: the GPU refuses their routed experts.
- The MTP head works on the CPU (`--cpu --draft-max N`, Q4.7): output is identical with and without it, the draft logits match the reference within its own noise. Generation at `--draft-max` 1 is 12.0 tok/s (code) and 12.2 (prose) against 11.6 and 10.2 without, 9.4 and 10.6 at 2, 7.5 and 7.7 at 4: the profile's `draft_max` is 1 since Q4.9f (on the GPU and on the CPU: +13 to 15% on the CPU at 1, losses at 2 and more). See results.md, "Qwen4 MTP head on the CPU".
- The one-shot `--chat` prompt of `src/main.c` is rendered as a turn of `--tui` is: it has the Qwen4 system turn of the profile, with the effort line.
