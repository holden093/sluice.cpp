# Model profiles

Model profiles are data: the format and values, the setting layers and the presets and their order, the search order and install behaviour, and the items still open. The operator-facing tables stay in [../runbook.md](../runbook.md) section 12; the command line that resolves on top of everything (`resolve_settings`, see [model.md](model.md)) is described there.

## Profile format and values

A missing architecture profile is an error.

## Layer order and presets

`src/profile.c`, `profiles/`: model profiles as data (`key = value`, `[preset NAME]`, line-numbered parse errors) and the setting layers: neutral fallback < `profiles/<general.architecture>.profile` < GGUF `general.sampling.*` < per-model `profiles/<arch>/<basename|size_label>.profile` < preset (arch section, then per-model section; a chosen preset beats all plain values) < command line; every value keeps its source (profile file path + `[default]`/`[preset X]`, `--preset` prints them).

## Search order and install

`cmake --install` installs the binary and `profiles/`.

`SLUICE_PROFILE_DIR` replaces the search dirs.

## Open items

Left for P2 (the per-architecture interface): the `qwen35moe` check and key prefix in model.c, `N_ROUTED`, the tensor names, the pre-tokenizer.

Layer 4 of the SYCL plan (the C1 config file) is not implemented; it slots in before the flags in `resolve_settings` (main.c).
