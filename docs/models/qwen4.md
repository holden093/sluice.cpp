# Qwen4-35B-A3B

Status: in progress. Only the tokenizer, the profile and the chat text work. The model does not run yet.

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

## Not done

- The forward pass, the loader for two files and the new quantization types.
- The one-shot `--chat` prompt of `src/main.c` does not have the Qwen4 system turn yet.
