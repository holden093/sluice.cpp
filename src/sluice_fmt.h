// .sluice v1 container reader (Spec: sluice-xe2-quant-spec.md Section 4).
// Parses the 128-byte fixed header, canonical JSON metadata, 128-byte TOC entries, and optional
// embedded hotlist into a `gguf` struct so the rest of the engine handles `.sluice` and GGUF uniformly.
#pragma once
#include "gguf.h"

#define SLCE_MAGIC "SLCE"
#define SLCE_VERSION 1u
#define SLCE_HEADER_BYTES 128u
#define SLCE_TOC_ENTRY_BYTES 128u
#define SLCE_FLAG_EXPERT_4K_ALIGN 1u

// Opens a `.sluice` v1 file. Calls die() with a descriptive message on any malformed input.
gguf *sluice_open_one(const char *path);
