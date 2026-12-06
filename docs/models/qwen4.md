# Qwen4-35B-A3B

Status: in progress. The model runs on the CPU (`--cpu`), with the sparse-attention indexer, and matches the llama.cpp reference on prompts of 37, 1,314, 8,192 and 20,000 tokens (Q4.6). It does not run on the GPU yet and the MTP head is not built.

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

- Loader, types, forward pass, the n-gram layer and the indexer follow the reference: the 37-, 1,314-, 8,192- and 20,000-token prompts match it within its own noise (`docs/dev/testing.md`, "The qwen4exp tests"), and the blocks the indexer picks overlap the reference's as much as the reference's own noisy runs overlap each other. A greedy 64-token generation follows the reference's tokens for 37 steps; the reference's own untiled run leaves its tiled run at step 22.
- The n-gram table (10.7 GiB, part 2) is read row by row with `O_DIRECT` (16 reads of 4 KiB per token, about 1% of a token): it is not loaded and not in the page cache.
- Measured on the CPU (results.md, "Qwen4-35B-A3B on the CPU"): prefill 33 to 36 tok/s (best measured 37.6 tok/s at 1,314 tokens, warm cache, `-b 512`), generation 9 to 12 tok/s with the experts cached, from a context of 1.3K to 20K.

## Not done

- The GPU forward (Q4.8).
- The MTP head works on the CPU (`--cpu --draft-max N`, Q4.7): output is identical with and without it, the draft logits match the reference within its own noise. Generation at `--draft-max` 1 is 12.0 tok/s (code) and 12.2 (prose) against 11.6 and 10.2 without, 9.4 and 10.6 at 2, 7.5 and 7.7 at 4: the profile keeps 0. See results.md, "Qwen4 MTP head on the CPU".
- The one-shot `--chat` prompt of `src/main.c` does not have the Qwen4 system turn yet.
