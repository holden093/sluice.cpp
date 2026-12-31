# Runbook: Settings, `config.json`, profiles, and switches

This page covers the unified `config.json` file, model profiles and presets, setting precedence, and environment variables. For every CLI flag, see [All command-line options](options.md).

## Unified `config.json`

`sluice-server`, `sluice-agent`, `sluice-cli`, and `sluice-download` all read a single JSON configuration file (`version`: `1`). The older INI file `~/.config/sluice/config` and `catalog/models.catalog` have been replaced by `config.json`.

### Where `config.json` is found

From highest to lowest priority:

1. `--config FILE` on the command line (an unreadable or invalid file is an error).
2. `$SLUICE_CONFIG_FILE` if set and non-empty (an unreadable or invalid file is an error).
3. `$XDG_CONFIG_HOME/sluice/config.json`, or `~/.config/sluice/config.json` when `XDG_CONFIG_HOME` is unset or empty.
4. `<exe-dir>/../share/sluice/config.json` (the installed default shipped with the package).
5. In a source-tree build only: `catalog/config.json`.

Pass `--no-config` to ignore `config.json` completely. When a file is loaded, `sluice-server` logs `sluice: config <path>` to stderr.

### Example `config.json`

```json
{
  "version": 1,
  "default_model": "qwen4-xe2-q3l-d8",
  "models_dir": "~/models",
  "server": {
    "unix": true,
    "host": "127.0.0.1",
    "port": 8080,
    "idle_release": 300,
    "grow_background": true,
    "preload_hot": true,
    "queue": 4
  },
  "families": {
    "qwen4-35b-a3b": {
      "profile": "qwen4exp",
      "runs_on": "gpu-cpu",
      "table": "qwen4-ple-bf16",
      "mmproj": "qwen4-mmproj-bf16",
      "settings": {
        "ctx_size": 32768,
        "batch_size": 2048,
        "cache_mib": 8192,
        "draft_max": 1,
        "think": true,
        "effort": "high",
        "temp": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0,
        "presence_penalty": 0
      },
      "presets": {
        "thinking": { "think": true, "effort": "high", "temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0, "presence_penalty": 0, "draft_max": 1, "cache_mib": 8192 },
        "non-thinking": { "think": false, "temp": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0, "presence_penalty": 1.5, "draft_max": 1, "cache_mib": 8192 }
      },
      "files": {
        "qwen4-xe2-q3l-d8": { "filename": "Qwen4-35B-A3B-XE2-Q3_L-D8.sluice" },
        "qwen4-ple-bf16": { "kind": "table", "filename": "Qwen4-35B-A3B-PLE-BF16.gguf" },
        "qwen4-mmproj-bf16": { "kind": "mmproj", "filename": "Qwen4-35B-A3B-mmproj-BF16.gguf" }
      }
    }
  }
}
```

Unknown or duplicate keys at any level are rejected with an error. `~` at the start of paths in `models_dir`, `path`, `ngram_table`, and `draft_model` expands to your home directory.

### Top-level keys

| Key | Type | Meaning |
|---|---|---|
| `version` | integer | Must be `1`. |
| `default_model` | string | Default catalog name or path used when no model is passed on the command line. |
| `models_dir` | string | Base folder for downloaded models (default `models`; `~` expanded). |
| `server` | object | Default server and machine settings (see below). |
| `families` | object | Map of model family folder names to shared defaults (`profile`, `runs_on`, `table`, `mmproj`, `license`, `notes`, `settings`, `presets`) and `files`. |
| `models` | object | Optional flat map of standalone entry names to model, table, or projector definitions (see below). |

### `families.<family>` keys

Entries under `families.<family>.files` default their folder (`model`) to `<family>` and inherit `profile`, `runs_on`, `license`, and `notes`. Entries with `kind` `"model"` also inherit `table`, `mmproj`, and field-by-field merged `settings` and `presets` (so a single file can override just one key without repeating the whole block). Entry names stay globally unique across all `families.*.files` and `models`.

| Key | Type | Meaning |
|---|---|---|
| `profile` | string | Default architecture profile name for files in this family. |
| `runs_on` | string | Default supported backends label (for example `"gpu-cpu"` or `"cpu"`). |
| `table` | string | Default paired n-gram table entry name for `"model"` files. |
| `mmproj` | string | Default paired vision projector (`mmproj`) entry name for `"model"` files. |
| `license` | string | Optional default license label. |
| `notes` | string | Optional default notes. |
| `settings` | object | Shared default settings for `"model"` files in this family. |
| `presets` | object | Shared named presets for `"model"` files in this family. |
| `files` | object | Map of globally unique entry names to file entry objects (same keys as `models.<name>`). |

### `server` keys

| Key | CLI flag | Meaning |
|---|---|---|
| `unix` | `--unix` | `true`/`false`, or an explicit socket path string. Default `true` (binds `$XDG_RUNTIME_DIR/sluice/server.sock` when set). |
| `host` | `--host` | Numeric IP address for TCP listener (default `127.0.0.1`). |
| `port` | `--port` | TCP port (default `8080`; `0` picks a free port). |
| `idle_release` | `--idle-release` | Seconds without a request before releasing the expert cache (default `300`; `0` never). |
| `idle_floor_mib` | `--idle-floor-mib` | Cache MiB kept while released (`0` means minimum). |
| `grow_background` | `--grow-background` | GPU: start with a small cache and grow in the background (default `true`). |
| `preload_hot` | `--preload-hot` | GPU: preload hot experts while waiting (default `true` when hot list exists). |
| `queue` | `--queue` | Maximum queued requests behind the active one (`0` to `64`, default `4`). |
| `mem_target_gib` | `--mem-target-gib` | Memory governor target in GiB (`0` fixes the cache). |
| `restore_points_mib` | `--restore-points-mib` | MiB budget for saved conversation restore points (default `512`). |
| `device` | `--gpu` / `--cpu` | `"gpu"` or `"cpu"`. |
| `threads` | `--threads` | CPU worker thread count. |
| `cpus` | `--cpus` | CPU list (for example `"0-3,6,8-9"`) or `"all"`. |
| `no_pin` | `--no-pin` | Do not pin worker threads to specific CPUs. |
| `max_prompt_bytes` | `--max-prompt-bytes` | Maximum request prompt size in bytes (default `4194304`). |
| `max_prompt_tokens` | `--max-prompt-tokens` | Maximum request prompt size in tokens. |
| `web` | `--no-web` | Enable the built-in web console at `/` and `/web/*` (default `true`). |

### `models.<name>` entry keys

| Key | Type | Meaning |
|---|---|---|
| `model` | string | Subfolder name under `models_dir` (required unless `path` is set). |
| `filename` | string | File name under `<models_dir>/<model>/` (required unless `path` is set). |
| `path` | string | Explicit local file path (overrides `models_dir`/`model`/`filename`; `~` expanded). |
| `url` | string | Direct download URL (`http://`, `https://`, or `file:///`). Alternative to `repo`/`revision`/`remote_path`. |
| `repo` | string | Hugging Face repository ID (for example `owner/name`). |
| `revision` | string | Pinned commit hash or branch/tag for `repo`. |
| `remote_path` | string | Path inside `repo` to download. |
| `size` | integer | Expected byte size (required for downloadable entries; optional for local-only `path` entries). |
| `sha256` | string | Expected 64-hex-digit SHA-256 digest (required for downloadable entries; optional for local-only entries). |
| `profile` | string | Architecture profile name (for example `"qwen4exp"`). |
| `runs_on` | string | Supported backends label (for example `"gpu-cpu"` or `"cpu"`). |
| `kind` | string | `"model"`, `"table"`, `"mmproj"`, or `"part"`. |
| `table` | string | Name of another entry providing the paired n-gram table. |
| `mmproj` | string | Name of another entry providing the paired vision projector (`mmproj`). |
| `parts` | string array | Optional list of split-file entry names. |
| `license` | string | Optional license label shown by `sluice-download --info`. |
| `notes` | string | Optional human-readable notes. |
| `settings` | object | Per-model default settings (keys below). |
| `presets` | object | Map of preset name to an object of `settings` keys. |

### `settings` and `presets.<name>` keys

| Key | CLI flag | Values / notes |
|---|---|---|
| `ctx_size` | `-c`, `--ctx-size` | Context size in tokens. |
| `batch_size` | `-b`, `--batch-size` | Prompt batch size in tokens. |
| `threads` | `-t`, `--threads` | CPU worker thread count. |
| `cpus` | `--cpus` | CPU list or `"all"`. |
| `no_pin` | `--no-pin` | Boolean. |
| `device` | `--gpu` / `--cpu` | `"gpu"` or `"cpu"`. |
| `cache_mib` | `--cache-mib` | Fixed expert cache size in MiB. |
| `draft_max` | `--draft-max` | Speculative drafting depth (`0` to `62`). |
| `draft_model` | `--draft-model` | Companion GGUF file holding the MTP draft head. |
| `draft_cost` | `--draft-cost` | Boolean (internal benchmark binary only; server drafts at `draft_max`). |
| `restore_points_mib` | `--restore-points-mib` | MiB budget for conversation restore points. |
| `mem_target_gib` | `--mem-target-gib` | Memory governor target in GiB (`0` disables). |
| `idle_release` | `--idle-release` | Idle cache release delay in seconds (`0` disables). |
| `idle_floor_mib` | `--idle-floor-mib` | Cache MiB kept while released. |
| `grow_background` | `--grow-background` | Boolean (GPU background cache growth). |
| `preload_hot` | `--preload-hot` | Boolean (GPU hot-list preload). |
| `think` | `--think` | Boolean (`true` / `false`). |
| `effort` | `--effort` | Reasoning effort level (`"xhigh"`, `"high"`, `"low"`, or `"off"`). |
| `temp` | `--temp` | Sampling temperature (`0` for greedy). |
| `top_p` | `--top-p` | Nucleus sampling threshold (`0` to `1`). |
| `top_k` | `--top-k` | Top-k limit (`0` disables). |
| `min_p` | `--min-p` | Min-p threshold (`0` disables). |
| `presence_penalty` | `--presence-penalty` | Presence penalty subtracted from recent generated tokens. |
| `ngram_table` | `--ngram-table` | Path to standalone `BF16` n-gram table (`~` expanded). |
| `mmproj` | `--mmproj` | Path to paired vision projector (`mmproj`) GGUF file (`~` expanded). |
| `vision_device` | `--vision-device` | Vision encoder device: `"auto"`, `"npu"`, or `"cpu"`. |
| `vision_cache_dir` | `--vision-cache-dir` | Optional directory for cached compiled vision graphs (`~` expanded). |
| `lora` | `--lora` | String `PATH[:SCALE]` or array of strings. |
| `steer` | `--steer` | Path to activation steering vector (`GGUF` or raw `SLVS`). |
| `steer_scale` | `--steer-scale` | Default steering strength. |
| `steer_mode` | `--steer-mode` | `"add"` or `"project"`. |
| `steer_layers` | `--steer-layers` | Inclusive zero-indexed layer range `"A-B"` or single layer `"A"`. |
| `preset` | `-P`, `--preset` | Default preset name for this model (only in `settings`). |

### Precedence

From lowest to highest:

1. Built-in fallbacks
2. Architecture profile (`profiles/<arch>.profile`), model file `general.sampling.*` metadata, and per-model profile (`profiles/<arch>/<name>.profile`)
3. `config.json` top-level `server` defaults (machine and memory keys)
4. Family `settings` overlaid by file `settings` (`models.<name>.settings` for flat entries)
5. Selected preset (`-P` / `--preset`, or `settings.preset`; defaults to `non-thinking` in `sluice-cli` / `--chat`): profile `[preset NAME]` overlaid by family `presets.<NAME>` and file `presets.<NAME>` (config-only presets are allowed)
6. Explicit CLI flags

## Presets and model profiles

Profiles store model-specific facts as data: chat template, thinking switch, stop tokens, tool-call syntax, and sampling defaults. The file is named after the model's `general.architecture` metadata (for example `profiles/qwen4exp.profile`).

### Shipped presets of `profiles/qwen4exp.profile`

| Preset | Thinking | `temp` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `draft_max` | `cache_mib` |
|---|---|---|---|---|---|---|---|---|
| `thinking` | on | `1.0` | `0.95` | `20` | `0` | `0` | `1` | `8192` |
| `non-thinking` | off | `0.7` | `0.8` | `20` | `0` | `1.5` | `1` | `8192` |

### Where profiles are found

1. If `SLUICE_PROFILE_DIR` is set, only in that directory.
2. Otherwise `<exe-dir>/../share/sluice/profiles` if it exists (installed layout: `bin/sluice-server` and `share/sluice/profiles`).
3. Otherwise the source tree's `profiles/` directory (build-tree runs only).

Per-model overrides live at `<profiles-dir>/<architecture>/<name>.profile`, where `<name>` tries `<basename>-<finetune>`, `<basename>`, then `<size_label>` from the model metadata.

## Environment switches

| Switch | Effect |
|---|---|
| `SLUICE_PLE_CPU=1` | Qwen4 on GPU: run the n-gram layer on CPU with a GPU drain (slower, for comparison/debugging). |
| `SLUICE_PLE_AHEAD=0` | Qwen4 on GPU: disable batch read-ahead for the `BF16` n-gram table. |
| `SLUICE_IDX_CPU=1` | Qwen4 on GPU: build indexer keys on CPU with GPU drains (slower, bit-identical). |
| `SLUICE_Q4_MTP_GPU=0` | Qwen4 on GPU: run the MTP draft head on CPU instead of GPU. |
| `SLUICE_Q4_MTP_FULL_CATCHUP=1` | Qwen4 with drafting on GPU: compute the full MTP layer during prompt catch-up (slower, same drafts). |
| `SLUICE_Q4_MTP_VOCAB=K` | Score only the top `K` most-seen tokens in the draft head (trunk still verifies every token). |
| `SLUICE_HC_UNFUSED=1` | Qwen4 on GPU: run hyper-connection norms and combines unfused. |
| `SLUICE_PACK_ONCE=1` | Qwen4 on GPU: pack each BF16 block input once for prompt batches >= 64 tokens (experimental). |
| `SLUICE_XE2_NO_FUSE=1` | Disable default `XE2_*` GPU fusions (for benchmarking/debugging). |
| `SLUICE_GPU_SPARSE=0` or `1` | Qwen4 on GPU: sparse attention past 2,051 tokens is on by default when `-c > 2051`; `0` caps context at 2,051, `1` forces sparse on short contexts. |
| `SLUICE_LP_SCORE_MB=N` | Block-score buffer budget in MiB on the sparse path (default `32`). |
| `SLUICE_LP_SCORE_MX=0` | Use plain block-score kernel instead of matrix-engine kernel (slower). |
| `SLUICE_LP_FLASH_GATHER=1` | Use older gather-before-attention kernel on the sparse path (slower, bit-identical). |
| `SLUICE_LP_CHUNK=N` | Maximum tokens per sparse-selection chunk (default `1024`). |
| `SLUICE_GPU_PROFILE=1` or `2` | Print per-stage GPU timing tables for batches >= 256 tokens (adds GPU waits). |
| `SLUICE_BF16_OWN=0` | Disable custom BF16 prompt matrix kernels (use `mm_bf16_xmx<2>` fallback). |
| `SLUICE_GPU_TRACE=1` | Trace each layer-0 GPU kernel entry with a wait (for diagnosing device faults). |
| `SLUICE_GPU_TIMING=1` or `2` | Print GPU busy/idle and handoff timing lines (and per-layer table at `2`). |
| `SLUICE_SLOW_DIAG=1` or `2` | Print enqueue vs finish timestamps for batches >= 256 tokens. |
| `SLUICE_SYCL_NO_PREFETCH=1` | Disable GPU expert read-ahead (byte-identical output). |
| `SLUICE_Q4_PREFETCH_MIN=N` | Minimum batch size for Qwen4 GPU expert read-ahead (default `1024`). |
| `SLUICE_PREFETCH_AHEAD=N` | Layers read ahead by the expert cache (default `3`). |
| `SLUICE_FULL_SMALL_CACHE=0` | Disable keeping small odd-sized layer pools completely resident. |
| `SLUICE_SYCL_QUOTA=0` or `1` | Force per-layer prefetch quota off or on. |
| `SLUICE_SYCL_CLASSIC_BELOW=W` | Fall back to classic one-layer prefetch when cache holds fewer than `W` layers. |
| `SK_EXP_NOMV=1` | Disable few-token routed-expert matrix-vector kernel. |
| `SLUICE_PREFETCH_BLOCKING=1` | Make every prefetch wait for its own reads. |
| `SLUICE_GOV_LOG=1` | Print memory governor ticks to stderr. |
| `SLUICE_PIECE_LOG=1` | Trace expert-cache piece frees. |

## `sluice-agent` environment variables

`sluice-agent` and `sluice-cli` read these variables; command-line flags override them.

| Variable | Default | What it sets |
|---|---|---|
| `SLUICE_AGENT_THEME` | `dark` | Screen colors: `dark`, `light`, or `auto` (`--theme`). |
| `SLUICE_AGENT_TOOL_ROUNDS` | `20` | Maximum rounds of tool calls per turn (`--tool-rounds`). |
| `SLUICE_AGENT_COMPACT_KEEP` | `2` | Turns kept verbatim by `/compact` (`--compact-keep`). |
| `SLUICE_AGENT_COMPACT_AT` | `75` | Context percent that offers manual `/compact` (`--compact-at`, when auto-compact is `0`). |
| `SLUICE_AGENT_AUTO_COMPACT_AT` | `80` | Context percent that triggers automatic compaction (`--auto-compact-at`, `0` disables). |
| `SLUICE_AGENT_CONTEXT_TOKENS` | server value | Override context length in tokens (`--context-tokens`). |
| `SLUICE_AGENT_COMMAND_TIMEOUT` | `120` | Sandboxed command timeout in seconds (`--command-timeout`). |
| `SLUICE_AGENT_APPROVAL_DELAY` | `600` | Delay in ms before a new approval card accepts keypresses (`--approval-delay`). |
| `SLUICE_AGENT_HOME_READ` | none | Colon-separated paths in home allowed read-only for commands (`--home-read`). |
| `SLUICE_AGENT_PERSONA` | `gideon` | `gideon` or `none` (`--persona`; ignored by `sluice-cli` / `--chat`). |
| `SLUICE_AGENT_PROMPT_DIR` | none | Only folder searched for agent prompt files. |
| `SLUICE_AGENT_NO_SYS_CLIPBOARD` | unset | Set to `1` to skip native clipboard helpers (`wl-copy`, `xclip`, `xsel`, `distrobox-host-exec`) and emit OSC 52 only. |

## `sluice-download` and config environment variables

| Variable | Default | What it sets |
|---|---|---|
| `SLUICE_DOWNLOAD_SOURCES` | `https://huggingface.co` | Space- or comma-separated fallback mirror URIs (`--source`). |
| `SLUICE_CONFIG_FILE` | unset | Path to `config.json` (overrides XDG default, overridden by `--config`). |
