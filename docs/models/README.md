# Models

sluice runs three model architectures today: `qwen4exp`, `qwen35moe`, and experimental `nemochonk`. Adding another architecture requires an architecture descriptor and a profile file ([model core](../dev/model.md), [profiles](../dev/profiles.md)).

| Model | Architecture | Recommended file | Status | Page |
|---|---|---|---|---|
| Qwen4-35B-A3B | `qwen4exp` | Unsloth `UD-IQ4_XS` (32 GB), antirez `Q4_K-Routed-BF16` (65.4 GB), or DASLab `IQ3_S` + table | Supported on GPU and CPU. Q8_0 and Q8_K_XL are CPU only. DASLab IQ3_XXS has a known rare GPU fault. | [Qwen4-35B-A3B](qwen4.md) |
| Qwen3.6-35B-A3B | `qwen35moe` | Unsloth `UD-IQ4_XS` (18.2 GB) | Supported on GPU and CPU. | [Qwen3.6-35B-A3B](qwen3.6-35b-a3b.md) |
| NemoChonk Nano 95B-A7B Preview | `nemochonk` | GSQ-RCO (`IQ3_S`–`IQ2_XXS`) + optional `MXFP4` MTP `--draft-model` | Experimental (text only; `IQ3_S` and `MXFP4` MTP verified on CPU and Arc 140V GPU). | [NemoChonk Nano 95B-A7B Preview](nemochonk.md) |
| Qwen3.8 | not yet tested | not yet chosen | Planned (known files exceed 32 GiB). | none |

All pinned download URLs, catalog names, and SHA-256 checksums are in [supported files](supported-files.md). Use `build/sluice-download` to download, resume, and verify pinned files into `models/<model>/<filename>` ([download runbook](../runbook/download.md)).

Status meanings:

- Supported: tests pass on this model and [results](../results.md) lists measured numbers for it.
- Experimental: loads and runs, without test coverage.
- In progress: only part of the model works.
- Planned: nothing runs yet.
