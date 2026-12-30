# Glossary

Short plain-English definitions of terms used across the sluice documentation, in alphabetical order.

## Assistant prefix

The text at the end of a prompt that starts the model's reply: the template's assistant header and, when thinking is configured, either `<think>\n` or a closed empty think block. In the server API, a trailing assistant message acts as an assistant prefix that the model continues (Anthropic calls this prefill; [server-api.md](dev/server-api.md#assistant-prefix-anthropic-calls-it-prefill)).

## Bridge

The `bridge/` directory, which implements the server core's `engine.h` interface on top of the model (`bridge/engine_real.c`). It is the only layer allowed to include both engine and server headers (enforced by the `layering` test).

## Context

All tokens currently visible to the model: system prompt, earlier turns, current prompt, and generated reply. `-c` sets the maximum context length in tokens. Longer context uses more KV cache RAM and slows attention.

## Drafting (MTP)

Speculative decoding using a small Multi-Token Prediction (MTP) head inside the model. The head guesses the next token(s), and the main model verifies them in one forward pass. Qwen4 drafts at depth 1 by default. `--draft-max 0` disables drafting.

## Engine entry

`engine_open` (`src/engine_open.c`), shared by `sluice` and `sluice-server` to resolve config files, profiles, presets, n-gram tables, flags, and model loading in one consistent order.

## Expert

One of many small feed-forward networks inside each Mixture-of-Experts layer. Qwen4-35B-A3B has 256 routed experts per layer and activates 8 of them per token.

## Expert cache

A fixed or governor-managed pool of locked RAM slots holding recently used routed experts. Because all experts do not fit in RAM alongside a Linux desktop, sluice keeps hot experts in this cache and reads missing ones from the NVMe SSD with `O_DIRECT`.

## Generation

Writing the model's answer one token at a time, measured in tokens per second (tok/s).

## GGUF

The binary file format used by sluice only for the standalone `BF16` n-gram table (`--ngram-table`) and unquantized float (`F32`, `F16`, `BF16`) test fixtures. Model weights use the native `.sluice` v1 container instead; legacy quantized GGUF weight tensors are refused at load time.

## Governor

The memory controller that resizes the expert cache during runs to keep total process memory near a target (and within cgroup limits). It shrinks the cache under memory pressure and grows it slowly when memory is free. In `sluice-server`, it can also drop restore points when needed. See [Memory and power](runbook/memory.md).

## Idle release

Returning the expert cache (and its GPU memory imports) to the OS after a period without input or requests (300 s by default). The next keypress or request regrows the cache in about 1.2 to 1.5 s. See [Memory and power](runbook/memory.md).

## KV cache

The keys and values saved for earlier tokens so the model does not recompute them on every generated token. It grows with context length and always stays in RAM.

## N-gram table (PLE)

A large standalone `BF16` per-layer embedding lookup table used by Qwen4-35B-A3B (41.0 GB) and passed with `--ngram-table`. sluice does not load it into RAM; it reads the rows needed for each token directly from the SSD with `O_DIRECT` on the efficiency cores and reads the next prompt batch ahead during long prompts.

## Piece

A 64 MiB locked memory block imported into Level Zero that holds multiple expert-cache slots. sluice allocates and frees the GPU expert cache in whole pieces.

## Prefill

Reading and processing the input prompt in batches of tokens before generating the first output token, measured in tokens per second (tok/s).

## Preload

Filling free expert-cache slots at startup with frequently used experts listed in `profiles/<arch>.hotlist` (or an embedded hotlist inside a `.sluice` file), cutting cold first-prompt time by about 38% to 50%. See [Memory and power](runbook/memory.md).

## Profile

A text file under `profiles/` holding model-specific data: chat template pieces, stop tokens, tool-call syntax, sampling defaults, and named presets. See [Settings](runbook/settings.md).

## Quantization

Storing model weights with fewer bits per number to shrink file size and memory bandwidth at a small accuracy cost. sluice uses four Intel Xe2-native split-plane formats inside `.sluice` v1 files, each with full 2's-complement signed integer ranges, one FP16 scale per 32 weights, zero-point 0, and `Q8_0` activations (32-element `int8` blocks):

- `XE2_Q8`: `[-128..+127]` (8.50 bits per weight).
- `XE2_Q4`: `[-8..+7]` (4.50 bits per weight).
- `XE2_Q3`: `[-4..+3]` (3.50 bits per weight).
- `XE2_Q2`: `[-2, -1, 0, +1]` (2.50 bits per weight).

## Restore point

A saved snapshot of the model's recurrent, convolution, and draft state at a conversation turn boundary. `sluice-server` uses restore points so follow-up or branched requests do not re-read the entire conversation history ([the real engine](dev/server.md#the-real-engine)).

## Routed expert and shared expert

A routed expert is one of the 8 experts selected by the router for a specific token (streamed from SSD through the expert cache). A shared expert runs on every token and stays resident in RAM.

## Slot

One expert-sized entry inside the expert cache. Layers with the same expert byte size share one pool of slots.

## `.sluice` v1 container

sluice's native binary model file format (`SLCE` header, canonical JSON metadata, 128-byte table of contents entries, optional embedded hotlist, and 64-byte-aligned split-plane weight tensors). Routed experts are aligned for direct `O_DIRECT` streaming into Level Zero memory with no repacking.

## Sparse attention

Qwen4's long-context attention mechanism past 2,051 tokens. An indexer scores 4-token blocks of the context and picks at most 2,051 KV cells for each token, keeping attention cost bounded at long context.

## State key

A string generated by the server engine that identifies everything outside the token list that affects model state (model file, n-gram table, template pieces, KV cell format, device, and adapters, never sampling). Two requests can reuse cached state only when their state keys match (`src/server/engine.h`).

## Token

A word or sub-word unit read or generated by the model (roughly 4 characters of English text).

## Unix socket

A local socket file (such as `$XDG_RUNTIME_DIR/sluice/server.sock`) that lets programs on the same machine talk over HTTP without opening a TCP network port. File permissions (`0700` folder) restrict access to your user.

## Warm and cold

A warm run starts with the expert cache already populated. A cold run starts with an empty expert cache (every new sluice process starts cold) and must read experts from the SSD.
