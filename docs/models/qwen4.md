# Qwen4-35B-A3B

Status: in progress. The model runs on the CPU (`--cpu`), with the sparse-attention indexer and the MTP head. The Unsloth file matches the llama.cpp reference on prompts of 37, 1,314, 8,192 and 20,000 tokens (Q4.6). It does not run on the GPU yet.

Architecture name in the GGUF file: `qwen4exp`. Each model is two files: part 1 holds the model and the tokenizer, part 2 the n-gram table (a separate table file can stand in for it, `--ngram-table`). The checksums are in [supported files](supported-files.md).

## The supported file

- **Unsloth UD-IQ4_XS** (`Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf`): the file that the reference tests use, and the GPU target. CPU only until Q4.9.

The GSQ-RCO IQ3_S file is no longer supported (2026-12-07): the loader refuses it ([supported files](supported-files.md#no-longer-supported)).

## What works

- The tokenizer. It gives the same ids as llama.cpp for the test texts. The tests check this with the vocabulary only.
- The profile `profiles/qwen4exp.profile`: the chat text, the stop tokens and the sampling values of Qwen's model card.
- Reasoning effort: four levels, `xhigh`, `high` (default), `low` and `off`. `off` is the same as `think = off`. In `-i` and `--tui`, `/effort LEVEL` sets the level.
- Tool calls: the parser reads the call syntax of Qwen4. The tool results go back as turns of the `tool` role.

## GPU status

- **Unsloth UD-IQ4_XS**: the file the GPU is to run (user decision, 2026-12-07). Its matrix kernels exist (Q4.8); the forward pass does not yet, so `--gpu` is refused and `--cpu` is needed.

## Quality of the file and its tables

Measured with llama.cpp against its Q8_0 file (conditions and the meaning of each number: [results](../results.md), "Qwen4 files against Q8_0"). PPL ratio is perplexity divided by Q8_0's (1 is the same); KL is the distance of the next-token probabilities from Q8_0's (0 is identical).

| File | prose: PPL ratio / mean KL / same top token | code: PPL ratio / mean KL / same top token |
|---|---|---|
| Unsloth UD-IQ4_XS with its IQ4_NL table | 1.007 ± 0.006 / 0.070 ± 0.002 / 89.6 ± 0.4% | 0.997 ± 0.005 / 0.035 ± 0.002 / 95.1 ± 0.3% |
| Unsloth UD-IQ4_XS with Unsloth's BF16 table | 1.007 ± 0.006 / 0.071 ± 0.003 / 89.6 ± 0.4% | 0.997 ± 0.005 / 0.038 ± 0.002 / 94.9 ± 0.3% |

Unsloth's BF16 table is the recommended pairing for the Unsloth file (decision of 2026-12-08). It is 38 GiB instead of 10.7 GiB, and its measured quality is equal to the IQ4_NL table's within uncertainty: mean KL against Q8_0 0.071 ± 0.003 against 0.070 ± 0.002 on prose and 0.038 ± 0.002 against 0.035 ± 0.002 on code (BF16 against IQ4_NL) (results, "IQ4_NL against BF16").

## Sampling

| Mode | temp | top_p | top_k | min_p | presence_penalty |
|---|---|---|---|---|---|
| Thinking (default, preset `planner`) | 1.0 | 0.95 | 20 | 0 | 0 |
| Not thinking (preset `chat`) | 0.7 | 0.8 | 20 | 0 | 1.5 |

These are the values of Qwen's model card and of the GGUF file.

## The model on the CPU

- Loader, types, forward pass, the n-gram layer and the indexer follow the reference: the 37-, 1,314-, 8,192- and 20,000-token prompts match it within its own noise (`docs/dev/testing.md`, "The qwen4exp tests"), and the blocks the indexer picks overlap the reference's as much as the reference's own noisy runs overlap each other. A greedy 64-token generation follows the reference's tokens for 37 steps; the reference's own untiled run leaves its tiled run at step 22.
- `--ngram-table FILE` (config `ngram_table`) reads another table; Unsloth's BF16 table is recommended for the Unsloth file ([supported files](supported-files.md), [runbook](../runbook/running.md#the-n-gram-table)).
- The n-gram table is read row by row with `O_DIRECT` (16 reads of 4 KiB per token, about 1% of a token): it is not loaded and not in the page cache. Unsloth's IQ4_NL table is 10.7 GiB, part 2 of its split files; Unsloth's BF16 table is 38 GiB, a separate file chosen with `--ngram-table` or the config key `ngram_table`.
- Measured on the CPU (results.md, "Qwen4-35B-A3B on the CPU"): prefill 33 to 36 tok/s (best measured 37.6 tok/s at 1,314 tokens, warm cache, `-b 512`), generation 9 to 12 tok/s with the experts cached, from a context of 1.3K to 20K.

## Not done

- The GPU forward (Q4.9). The GPU has the matrix kernels for every weight type of the Unsloth file (Q4.8).
- The MTP head works on the CPU (`--cpu --draft-max N`, Q4.7): output is identical with and without it, the draft logits match the reference within its own noise. Generation at `--draft-max` 1 is 12.0 tok/s (code) and 12.2 (prose) against 11.6 and 10.2 without, 9.4 and 10.6 at 2, 7.5 and 7.7 at 4: the profile keeps 0. See results.md, "Qwen4 MTP head on the CPU".
- The one-shot `--chat` prompt of `src/main.c` does not have the Qwen4 system turn yet.
