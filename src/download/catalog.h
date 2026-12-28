// Pinned model catalog parser and path safety checks for sluice-download.
#ifndef SLUICE_DOWNLOAD_CATALOG_H
#define SLUICE_DOWNLOAD_CATALOG_H

#include <stddef.h>
#include <stdint.h>

#define DL_MAX_PARTS 8

typedef struct {
    char     *name;
    char     *model;
    char     *filename;
    char     *repo;
    char     *revision;
    char     *remote_path;
    uint64_t  size;
    char      sha256[65];
    char     *profile;
    char     *runs_on;
    char     *kind;     // "model", "table", or "part"
    char     *table;    // optional paired n-gram table entry name
    char     *parts[DL_MAX_PARTS];
    size_t    nparts;
    char     *license;
    char     *notes;
} dl_entry;

typedef struct {
    dl_entry *items;
    size_t    count;
    size_t    cap;
} dl_catalog;

void dl_catalog_free(dl_catalog *cat);

// Parses a catalog file into `cat`. Returns 0 on success, -1 on error (writes message to `err`).
int dl_catalog_load(const char *path, dl_catalog *cat, char *err, size_t err_size);

// Finds an entry by exact name, or NULL if absent.
const dl_entry *dl_catalog_find(const dl_catalog *cat, const char *name);

// Resolves the default catalog file path into `out`.
// Order: $SLUICE_CATALOG_FILE, <exe_dir>/../share/sluice/catalog/models.catalog, SLUICE_CATALOG_SRC_DIR/models.catalog (if compiled in).
// Returns 0 on success, -1 if no readable catalog file is found.
int dl_catalog_default_path(char *out, size_t out_size);

// Validates a single path segment (no empty, '.', '..', '/', '\', control chars, or leading '-').
int dl_valid_segment(const char *s);

// Validates a relative slash-separated remote path (no empty segments, '.', '..', '\', control chars).
int dl_valid_relpath(const char *s);

#endif
