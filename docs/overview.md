# Overview

This page shows how a prompt flows through sluice and where each memory feature fits. The details are in the [developer notes](dev/model.md). The words are in the [glossary](glossary.md).

## The flow of a prompt

The model has 40 layers. Each layer has 256 experts, and the model uses 8 of them for each token. The experts are most of the file. The rest of the weights (attention, shared experts, embeddings) stay in RAM.

```mermaid
flowchart LR
    SSD["SSD: the GGUF file<br/>all experts"] -->|"reads on a cache miss<br/>(read-ahead in prefill)"| CACHE["RAM: expert cache<br/>slots in locked pieces"]
    CACHE -->|"experts of the layer"| GPU["GPU: matrix kernels<br/>attention, routing, experts"]
    RAM["RAM: weights, KV cache,<br/>recurrent state"] --> GPU
    GPU --> TOK["next token"]
    GOV["governor"] -.->|"sets the size"| CACHE
    IDLE["idle release"] -.->|"gives the cache back,<br/>regrows on the next key"| CACHE
    PRE["preload"] -.->|"fills free slots at start"| CACHE
    GROW["background growth"] -.->|"grows the cache after the start"| CACHE
```

## The steps for one layer

1. The router picks the experts for the tokens of the batch.
2. The expert cache gives the slots of those experts. A hit costs nothing. A miss reads the expert from the SSD into a free or an evicted slot.
3. The GPU computes the layer. For a prompt (prefill), many tokens use one read of an expert. For generation, one token uses 8 experts.
4. In prefill, the program reads the experts of the next layers ahead of time, so the SSD works while the GPU computes.

## Where the memory features fit

- Background growth. The interface starts with a small cache (about 1 GiB) and is ready in about one second. The cache grows to its size while you type. See [memory](runbook/memory.md).
- Preload. After the cache has grown, the program fills its free slots with the experts that most prompts use. The first prompt then reads less from the SSD.
- Governor. It sets the size of the cache. It makes it smaller when the computer runs short of memory and larger when memory is free.
- Idle release. After 300 s without input, the cache goes back to the system. The next message regrows it in about 1.3 s.

## Where to read more

- [Model core and the CPU path](dev/model.md)
- [GPU backend](dev/gpu-backend.md)
- [Expert cache](dev/expert-cache.md)
- [Profiles](dev/profiles.md)
- [Testing](dev/testing.md)
