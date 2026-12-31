# Models

sluice runs Qwen4-35B-A3B (`qwen4exp`) from native `.sluice` v1 files paired with a standalone `BF16` n-gram table. It also keeps experimental text-only support for NemoChonk Nano 95B-A7B Preview (`nemochonk`), wired to `XE2_*` and awaiting `.sluice` quantization. Adding another architecture requires an architecture descriptor and a profile file ([model core](../dev/model.md), [profiles](../dev/profiles.md)).

| Model | Architecture | Model files | Status | Page |
|---|---|---|---|---|
| Qwen4-35B-A3B | `qwen4exp` | `Qwen4-35B-A3B-XE2-Q3_L-D8.sluice` (default), `Qwen4-35B-A3B-XE2-Q4-D8.sluice` + `Qwen4-35B-A3B-PLE-BF16.gguf` + `Qwen4-35B-A3B-mmproj-BF16.gguf` | Supported on GPU and CPU. Download catalog points to [`holden093/Qwen4-35B-A3B-XE2`](https://huggingface.co/holden093/Qwen4-35B-A3B-XE2). | [Qwen4-35B-A3B](qwen4.md) |
| NemoChonk Nano 95B-A7B Preview | `nemochonk` | Awaiting `.sluice` quantization | Experimental (text only; architecture, CPU loader, and Arc 140V GPU kernels ready for `XE2_*`). | [NemoChonk Nano 95B-A7B Preview](nemochonk.md) |
| Qwen3.8 | not yet tested | not yet chosen | Planned (known files exceed 32 GiB). | none |

Catalog names, filenames, and pinned SHA-256 checksums are in [supported files](supported-files.md). `build/sluice-download` downloads, resumes, and verifies pinned files into `models/<model>/<filename>` ([download runbook](../runbook/download.md)).

Status meanings:

- Supported: tests pass on this model and [results](../results.md) lists measured numbers for it.
- Experimental: architecture and kernels exist, awaiting `.sluice` release files or full test coverage.
- In progress: only part of the model works.
- Planned: nothing runs yet.
