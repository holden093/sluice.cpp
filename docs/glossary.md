# Glossary

Short definitions of the words that this documentation uses. The order is alphabetical.

## Assistant prefix

The text that the prompt ends with so that the model's answer starts right: the template's assistant turn opening and, for thinking, the thinking-on or thinking-off opening (`<think>\n`, or an empty think block). In the server API a last message from the assistant is also an assistant prefix: the model continues it (Anthropic calls it prefill; [server-api.md](dev/server-api.md#assistant-prefix-anthropic-calls-it-prefill)).

## Bridge

The directory `bridge/`: the adapter that implements the server core's `engine.h` on the model (`bridge/engine_real.c`). It is the one file that includes both the server's and the engine's headers, which the layering test forbids inside `src/`.

## Context

The text that the model can see now: your prompts, its answers, and the system text. `-c` sets its largest size in tokens. A longer context uses more memory and makes generation slower.

## Drafting (MTP)

A method to go faster. A small extra part of the model guesses the next few tokens. The full model then checks all of them at once. Qwen4 drafts by default at depth 1 (Qwen3.6 only when a preset or `--draft-max N` asks); `--draft-max N` sets the depth and 0 turns it off. MTP means multi-token prediction.

## Engine entry

`engine_open` (`src/engine_open.c`): opens a model for serving with the layers of the command line (config file, n-gram table, profile and preset, flags, tokenizer, model). `main.c` shares its helpers.

## Expert

One of many small neural networks in each layer of a mixture-of-experts model. For each token, the model picks a few experts and skips the rest. This model has 256 experts in each of its 40 layers, and it uses 8 of them (the routed experts) for each token.

## Expert cache

A part of RAM that holds the experts that were used lately. The experts are most of the 17 GiB file. They do not all fit in RAM next to the rest of the program. sluice keeps the most used ones in the cache and reads the others from the SSD when they are needed.

## Generation

The step in which the model writes its answer, one token after another. Its speed is in tokens per second (tok/s).

## GGUF

The file format of the model. The file holds the weights, the tokenizer and some settings.

## Governor

The part of sluice that sets the size of the expert cache while the program runs. It keeps the total memory near a target (in `sluice-server` it can also take restore points back). It makes the cache smaller when the computer runs short of memory, and it makes the cache larger again, slowly, when the memory is free. See [memory](runbook/memory.md).

## Idle release

After some time without input (300 s by default), sluice gives the expert cache back to the system. It restores the cache when you type the next message; `sluice-server` does the same between requests. See [memory](runbook/memory.md).

## KV cache

The memory in which the model keeps the keys and values of the earlier tokens, so it does not compute them again. It grows with the context. In sluice it always stays in RAM.

## oneMKL

Intel's math library. A build of sluice can use its matrix product for the large BF16 matrices (optional; see [Build](dev/build.md#onemkl-optional)); since KO-BF16-SWITCH W1 (23 December 2026) only with `SLUICE_BF16_OWN=0`, because sluice's own BF16 kernels take those products by default ([settings](runbook/settings.md)). It is Intel's software under the Intel Simplified Software License, not MIT ([licence](dev/build.md#onemkl-licence)).

## Piece

A block of memory (large, with a fixed size) that holds several slots of the expert cache. The program makes and releases the cache piece by piece.

## Preload

At the start of an interactive session, sluice reads the most used experts into the expert cache before you send the first prompt. The list of those experts is the hot list in the profile folder. The preload makes the first prompt faster. See [memory](runbook/memory.md).

## Prefill

The step in which the model reads your prompt, many tokens at once. Its speed is in tokens per second too, and it is much higher than the speed of generation.

## Profile

A text file with the settings of one model architecture: chat template, stop tokens, sampling defaults, and presets. See [settings](runbook/settings.md).

## Quantization

A way to store the weights of the model with fewer bits. The file `IQ4_XS` uses about 4 bits for most weights. The file becomes small, and the answers change a little.

## Restore point

A copy of the recurrent, conv and draft state of the model after some tokens of the slot, taken at a turn end of the prompt and at its end. The resume mode `RESTORE` goes back to one: a DeltaNet state cannot be cut to any length, it can only be restored from a copy ([the real engine](dev/server.md#the-real-engine)).

## Routed expert and shared expert

A routed expert is one of the experts that the model picks for each token. A shared expert is an expert that the model uses for every token. The shared experts are always in RAM.

## Slot

The place in the expert cache for one expert. A pool of slots holds the experts of some layers.

## State key

A string that the engine puts with the tokens of a request: two requests with the same key and the same tokens give the same model state. It holds what is outside the tokens and changes the state (the model file, the template, the KV number format, the device, the adapter set), never sampling. Defined in `src/server/engine.h`.

## Token

A piece of text that the model reads or writes. A token is a word or a part of a word. One token is about 4 characters of English text.

## Warm and cold

A run is warm when the caches are full (the expert cache, and the model file in the page cache of the system). A run is cold when they are empty. A new sluice process always starts with an empty expert cache, so its first prompt is cold in that sense.
