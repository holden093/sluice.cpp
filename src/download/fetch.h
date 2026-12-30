// Atomic download, resume, verification, and source fallback for sluice-download.
#ifndef SLUICE_DOWNLOAD_FETCH_H
#define SLUICE_DOWNLOAD_FETCH_H

#include "catalog.h"

#include <stddef.h>

typedef struct {
    const char  *base_dir;
    const char **sources;
    size_t       nsources;
    int          verify_only;
} dl_fetch_opts;

// Builds `<base_dir>/<model>/<filename>` into `out` after validating entry path segments.
int dl_target_path(const char *base_dir, const dl_entry *entry, char *out, size_t out_size);

// Verifies an existing file at `path` against `entry->size` and `entry->sha256` (when pinned or downloadable).
// Returns 0 if verified, 1 if missing, -1 if size or SHA-256 mismatch or read error.
int dl_verify_file(const char *path, const dl_entry *entry, char *err, size_t err_size);

// Downloads (or verifies when opts->verify_only is set) one config.json model entry.
// Supports direct entry->url, repo/revision/remote_path via opts->sources, and local-only entry->path.
// Returns 0 on success, -1 on error (with message in `err`).
int dl_fetch_entry(const dl_entry *entry, const dl_fetch_opts *opts, char *err, size_t err_size);

// Returns 1 if libcurl http/https support is compiled in, else 0.
int dl_has_curl(void);

#endif
