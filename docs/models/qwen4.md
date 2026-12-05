# Qwen4-35B-A3B

Status: in progress. The model runs on the CPU (`--cpu`) for contexts up to 2,051 tokens and matches the llama.cpp reference there (Q4.5). It does not run on the GPU yet, the sparse-attention indexer (longer contexts) and the MTP head are not built.

Architecture name in the GGUF file: `qwen4exp`. The files are `models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (the model and the tokenizer) and `-00002-of-00002.gguf` (the n-gram table).

## What works

- The tokenizer. It gives the same ids as llama.cpp for the test texts. The tests check this with the vocabulary only.
- The profile `profiles/qwen4exp.profile`: the chat text, the stop tokens and the sampling values of Qwen's model card.
- Reasoning effort: four levels, `xhigh`, `high` (default), `low` and `off`. `off` is the same as `think = off`. In `-i` and `--tui`, `/effort LEVEL` sets the level.
- Tool calls: the parser reads the call syntax of Qwen4. The tool results go back as turns of the `tool` role.

## Sampling

| Mode | temp | top_p | top_k | min_p | presence_penalty |
|---|---|---|---|---|---|
| Thinking (default, preset `planner`) | 1.0 | 0.95 | 20 | 0 | 0 |
| Not thinking (preset `chat`) | 0.7 | 0.8 | 20 | 0 | 1.5 |

These are the values of Qwen's model card and of the GGUF file.

## The model on the CPU

- Loader, types, forward pass and the n-gram layer follow the reference for prompts up to 2,051 tokens: the 37- and 1,314-token prompts match it within its own noise (`docs/dev/testing.md`, "The qwen4exp tests"). A greedy 64-token generation follows the reference's tokens for 37 steps; the reference's own untiled run leaves its tiled run at step 22.
- The n-gram table (10.7 GiB, part 2) is read row by row with `O_DIRECT` (16 reads of 4 KiB per token, about 1% of a token): it is not loaded and not in the page cache.
- Measured on the CPU (results.md, "Qwen4-35B-A3B on the CPU"): prefill 41.9 tok/s, generation 12.1 tok/s with the experts cached.

## Not done

- The GPU forward (Q4.8), the indexer for contexts above 2,051 tokens (Q4.6: a decode that would pass the limit stops with a message), the MTP head (Q4.7).
- The one-shot `--chat` prompt of `src/main.c` does not have the Qwen4 system turn yet.
