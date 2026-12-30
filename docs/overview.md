# Overview

This page explains how a prompt moves through sluice and where the memory features fit. For code details, see [Model core](dev/model.md) and [GPU backend](dev/gpu-backend.md). For definitions, see the [Glossary](glossary.md).

## How a prompt runs

sluice runs Qwen4-35B-A3B from the native `.sluice` v1 container format (and keeps experimental text-only architecture support for NemoChonk Nano 95B-A7B Preview, awaiting `.sluice` quantization). Weights inside `.sluice` use Intel Xe2-native 2's-complement formats (`XE2_Q8`, `XE2_Q4`, `XE2_Q3`, and `XE2_Q2`) with one FP16 scale per 32 weights and `Q8_0` activations, alongside unquantized floats (`F32`, `F16`, `BF16`).

Qwen4 splits most weights into 256 small experts per layer and activates 8 experts for each token. Because all experts do not fit in RAM alongside a Linux desktop, sluice keeps dense weights, the KV cache, and recurrent state in RAM, and streams routed experts from the NVMe SSD into a locked RAM cache mapped directly into the integrated GPU through Level Zero with no repacking.

Qwen4 adds two extra pieces: a standalone `BF16` n-gram table passed with `--ngram-table` (read row by row from the SSD on the efficiency cores, with prompt read-ahead between batches) and GPU sparse attention past 2,051 tokens (an indexer picks at most 2,051 KV cells per token). Qwen4 also uses an in-file Multi-Token Prediction (MTP) head for speculative drafting (on by default at depth 1 on the GPU).

```mermaid
flowchart LR
    CLI["sluice (--tui / CLI)<br/>or sluice-server + sluice-agent"] --> GPU
    SSD["NVMe SSD: .sluice v1 model<br/>(routed experts, XE2_Q8/Q4/Q3/Q2)<br/>+ standalone BF16 n-gram table"] -->|"O_DIRECT on cache miss<br/>(read-ahead in prefill)"| CACHE["RAM: locked expert cache<br/>64 MiB Level Zero pieces"]
    CACHE -->|"layer experts"| GPU["Integrated GPU (SYCL / Level Zero)<br/>dense matmuls, attention, sparse attention,<br/>routing, experts, MTP draft head"]
    RAM["RAM: dense weights,<br/>KV cache, recurrent state"] --> GPU
    GPU --> TOK["next token"]
    GOV["memory governor"] -.->|"resizes"| CACHE
    IDLE["idle release (300 s)"] -.->|"returns memory,<br/>regrows on input"| CACHE
    PRE["hot-list preload"] -.->|"fills free slots at start"| CACHE
    GROW["background growth"] -.->|"grows after startup"| CACHE
```

## Steps for one layer

1. The router selects 8 experts for each token in the batch.
2. The expert cache returns the slot for each selected expert. A cache hit costs no I/O. A miss reads the expert from the SSD with `O_DIRECT` directly into a free or evicted slot (aligned for direct GPU execution without repacking).
3. The GPU computes the layer. During prompt reading (prefill), many tokens share one read of an expert. During generation, one token uses 8 experts.
4. During long prompts, sluice reads upcoming experts and (for Qwen4) the next batch's `BF16` n-gram rows ahead of time while the GPU computes.

## Where the memory features fit

- Background growth: the interface starts with a small cache (about 1 GiB) and becomes ready in about one second, then grows the cache in the background.
- Hot-list preload: after the cache grows, sluice fills free slots with the most-used experts while waiting for input, cutting cold first-prompt time by about 38% to 50%.
- Memory governor: adjusts the cache size to keep total process memory near its target (respecting cgroup limits) and shrinks the cache under desktop memory pressure.
- Idle release: after 300 s without input or requests, sluice unmaps the expert cache and returns the RAM to the OS, then regrows it in about 1.2 to 1.5 s on the next keypress or request.

See [Memory and power](runbook/memory.md) for settings and tuning.

## Where to read more

- [Set up sluice](runbook/setup.md)
- [Qwen4 server and coding agent](runbook/test.md)
- [Model core and CPU path](dev/model.md)
- [GPU backend](dev/gpu-backend.md)
- [Expert cache](dev/expert-cache.md)
- [Testing](dev/testing.md)
