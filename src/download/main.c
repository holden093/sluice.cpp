// Standalone model downloader for sluice (config.json lookup, atomic resume, SHA-256 verification).
#define _POSIX_C_SOURCE 200809L

#include "catalog.h"
#include "fetch.h"

#include <ctype.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef SLUICE_VERSION
#define SLUICE_VERSION "0.0.1"
#endif

static void print_usage(FILE *out) {
    fprintf(out,
        "usage: sluice-download [OPTIONS] [NAME]\n"
        "\n"
        "Download and verify pinned model files into <dir>/<model>/<filename>.\n"
        "\n"
        "Options:\n"
        "  --list           List configured model entries and exit.\n"
        "  --info NAME      Show details for model entry NAME and exit.\n"
        "  --dir DIR        Target base directory (default: models_dir from config.json, else models).\n"
        "  --source URI     Source base URI (repeatable, tried in order).\n"
        "                   Overrides SLUICE_DOWNLOAD_SOURCES.\n"
        "  --config FILE    Use config.json FILE instead of the default config.\n"
        "  --verify-only    Verify already-downloaded files without downloading.\n"
        "  --no-table       Skip downloading the paired n-gram table.\n"
        "  --no-mmproj      Skip downloading the paired vision projector (mmproj).\n"
        "  -h, --help       Print this help text and exit.\n"
        "  --version        Print version and exit.\n"
        "\n"
        "Environment:\n"
        "  SLUICE_DOWNLOAD_SOURCES  Space- or comma-separated fallback source URIs.\n"
        "  SLUICE_CONFIG_FILE       Default config.json file path.\n"
        "\n"
        "Transports: file:///%s\n",
        dl_has_curl() ? ", http://, https:// (libcurl)" : " (built without libcurl; http/https unavailable)");
}

static void print_size_human(uint64_t bytes) {
    if (bytes >= 1000000000ULL) {
        printf("%.2f GB (%" PRIu64 " bytes)", (double)bytes / 1e9, bytes);
    } else if (bytes >= 1000000ULL) {
        printf("%.2f MB (%" PRIu64 " bytes)", (double)bytes / 1e6, bytes);
    } else {
        printf("%" PRIu64 " bytes", bytes);
    }
}

static void cmd_list(const dl_catalog *cat) {
    for (size_t i = 0; i < cat->count; i++) {
        const dl_entry *e = &cat->items[i];
        const int is_def = (cat->default_model && strcmp(cat->default_model, e->name) == 0);
        char size_buf[32];
        if (e->has_size) {
            snprintf(size_buf, sizeof(size_buf), "%10.2f GB", (double)e->size / 1e9);
        } else {
            snprintf(size_buf, sizeof(size_buf), "%13s", "local");
        }
        if (e->path) {
            printf("%-28s  %-6s  %-8s  %s  %s%s\n",
                   e->name,
                   e->kind ? e->kind : "model",
                   e->runs_on ? e->runs_on : "unknown",
                   size_buf,
                   e->path,
                   is_def ? " (default)" : "");
        } else {
            printf("%-28s  %-6s  %-8s  %s  %s/%s%s\n",
                   e->name,
                   e->kind ? e->kind : "model",
                   e->runs_on ? e->runs_on : "unknown",
                   size_buf,
                   e->model,
                   e->filename,
                   is_def ? " (default)" : "");
        }
    }
}

static int cmd_info(const dl_catalog *cat, const char *name, const char *dir_override) {
    const dl_entry *e = dl_catalog_find(cat, name);
    if (!e) {
        fprintf(stderr, "error: unknown model entry '%s' (run --list)\n", name);
        return 1;
    }
    char target[4096];
    if (dl_resolve_entry_path(cat, e, dir_override, target, sizeof(target)) != 0) {
        fprintf(stderr, "error: invalid target path for '%s'\n", name);
        return 1;
    }
    const int is_def = (cat->default_model && strcmp(cat->default_model, e->name) == 0);
    printf("name:        %s\n", e->name);
    if (is_def) {
        printf("default:     yes\n");
    }
    printf("kind:        %s\n", e->kind ? e->kind : "model");
    if (e->model) {
        printf("model:       %s\n", e->model);
    }
    if (e->filename) {
        printf("filename:    %s\n", e->filename);
    }
    if (e->path) {
        printf("path:        %s\n", e->path);
    }
    printf("target:      %s\n", target);
    if (e->url) {
        printf("url:         %s\n", e->url);
    }
    if (e->repo) {
        printf("repo:        %s\n", e->repo);
        printf("revision:    %s\n", e->revision);
        printf("remote_path: %s\n", e->remote_path);
    }
    printf("size:        ");
    if (e->has_size) {
        print_size_human(e->size);
    } else {
        printf("unspecified (local-only)");
    }
    printf("\n");
    printf("sha256:      %s\n", e->has_sha256 ? e->sha256 : "unspecified (local-only)");
    printf("profile:     %s\n", e->profile ? e->profile : "none");
    printf("runs_on:     %s\n", e->runs_on ? e->runs_on : "unknown");
    printf("license:     %s\n", e->license ? e->license : "see upstream repository");
    if (e->table) {
        printf("table:       %s\n", e->table);
    }
    if (e->mmproj) {
        printf("mmproj:      %s\n", e->mmproj);
    }
    for (size_t i = 0; i < e->nparts; i++) {
        printf("part:        %s\n", e->parts[i]);
    }
    if (e->npresets > 0) {
        printf("presets:     ");
        for (size_t i = 0; i < e->npresets; i++) {
            printf("%s%s", i ? ", " : "", e->presets[i].name);
        }
        printf("\n");
    }
    if (e->notes) {
        printf("notes:       %s\n", e->notes);
    }
    return 0;
}

static char **split_env_sources(const char *env, size_t *count_out) {
    *count_out = 0;
    if (!env || env[0] == '\0') {
        return NULL;
    }
    size_t len = strlen(env);
    char *copy = (char *)malloc(len + 1u);
    if (!copy) {
        return NULL;
    }
    memcpy(copy, env, len + 1u);

    size_t cap = 8u;
    char **list = (char **)malloc(cap * sizeof(*list));
    if (!list) {
        free(copy);
        return NULL;
    }

    size_t n = 0;
    char *p = copy;
    while (*p != '\0') {
        while (*p != '\0' && (isspace((unsigned char)*p) || *p == ',')) {
            p++;
        }
        if (*p == '\0') {
            break;
        }
        char *start = p;
        while (*p != '\0' && !isspace((unsigned char)*p) && *p != ',') {
            p++;
        }
        if (*p != '\0') {
            *p++ = '\0';
        }
        if (n == cap) {
            cap *= 2u;
            char **grown = (char **)realloc(list, cap * sizeof(*grown));
            if (!grown) {
                for (size_t i = 0; i < n; i++) {
                    free(list[i]);
                }
                free(list);
                free(copy);
                return NULL;
            }
            list = grown;
        }
        size_t slen = strlen(start);
        list[n] = (char *)malloc(slen + 1u);
        if (!list[n]) {
            for (size_t i = 0; i < n; i++) {
                free(list[i]);
            }
            free(list);
            free(copy);
            return NULL;
        }
        memcpy(list[n], start, slen + 1u);
        n++;
    }
    free(copy);
    *count_out = n;
    return list;
}

static int add_source(const char ***arr, size_t *count, size_t *cap, const char *val) {
    if (*count == *cap) {
        size_t next = *cap ? (*cap * 2u) : 4u;
        const char **grown = (const char **)realloc((void *)*arr, next * sizeof(*grown));
        if (!grown) {
            return -1;
        }
        *arr = grown;
        *cap = next;
    }
    (*arr)[(*count)++] = val;
    return 0;
}

static int fetch_with_deps(const dl_catalog *cat, const dl_entry *entry, const dl_fetch_opts *opts, int no_table, int no_mmproj) {
    char err[640];
    if (dl_fetch_entry(entry, opts, err, sizeof(err)) != 0) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    for (size_t i = 0; i < entry->nparts; i++) {
        const dl_entry *part = dl_catalog_find(cat, entry->parts[i]);
        if (!part) {
            fprintf(stderr, "error: missing part entry '%s'\n", entry->parts[i]);
            return 1;
        }
        if (dl_fetch_entry(part, opts, err, sizeof(err)) != 0) {
            fprintf(stderr, "error: %s\n", err);
            return 1;
        }
    }
    if (!no_table && entry->table) {
        const dl_entry *tbl = dl_catalog_find(cat, entry->table);
        if (!tbl) {
            fprintf(stderr, "error: missing table entry '%s'\n", entry->table);
            return 1;
        }
        if (dl_fetch_entry(tbl, opts, err, sizeof(err)) != 0) {
            fprintf(stderr, "error: %s\n", err);
            return 1;
        }
    }
    if (!no_mmproj && entry->mmproj) {
        const dl_entry *mm = dl_catalog_find(cat, entry->mmproj);
        if (!mm) {
            fprintf(stderr, "error: missing mmproj entry '%s'\n", entry->mmproj);
            return 1;
        }
        if (dl_fetch_entry(mm, opts, err, sizeof(err)) != 0) {
            fprintf(stderr, "error: %s\n", err);
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    int do_list = 0;
    const char *info_name = NULL;
    const char *dir_override = NULL;
    const char *config_path = NULL;
    const char *target_name = NULL;
    int verify_only = 0;
    int no_table = 0;
    int no_mmproj = 0;

    const char **cli_sources = NULL;
    size_t n_cli_sources = 0;
    size_t cap_cli_sources = 0;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_usage(stdout);
            free((void *)cli_sources);
            return 0;
        } else if (strcmp(arg, "--version") == 0) {
            printf("sluice-download %s\n", SLUICE_VERSION);
            free((void *)cli_sources);
            return 0;
        } else if (strcmp(arg, "--list") == 0) {
            do_list = 1;
        } else if (strcmp(arg, "--verify-only") == 0) {
            verify_only = 1;
        } else if (strcmp(arg, "--no-table") == 0) {
            no_table = 1;
        } else if (strcmp(arg, "--no-mmproj") == 0) {
            no_mmproj = 1;
        } else if (strcmp(arg, "--info") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --info requires a NAME argument\n");
                free((void *)cli_sources);
                return 2;
            }
            info_name = argv[++i];
        } else if (strcmp(arg, "--dir") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --dir requires a DIR argument\n");
                free((void *)cli_sources);
                return 2;
            }
            dir_override = argv[++i];
        } else if (strcmp(arg, "--config") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --config requires a FILE argument\n");
                free((void *)cli_sources);
                return 2;
            }
            config_path = argv[++i];
        } else if (strcmp(arg, "--source") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --source requires a URI argument\n");
                free((void *)cli_sources);
                return 2;
            }
            if (add_source(&cli_sources, &n_cli_sources, &cap_cli_sources, argv[++i]) != 0) {
                fprintf(stderr, "error: out of memory\n");
                free((void *)cli_sources);
                return 1;
            }
        } else if (arg[0] == '-') {
            fprintf(stderr, "error: unknown option '%s'\n", arg);
            print_usage(stderr);
            free((void *)cli_sources);
            return 2;
        } else {
            if (target_name) {
                fprintf(stderr, "error: unexpected extra argument '%s'\n", arg);
                print_usage(stderr);
                free((void *)cli_sources);
                return 2;
            }
            target_name = arg;
        }
    }

    char resolved_config[4096];
    int is_explicit = 0;
    char err[640];
    if (dl_config_resolve_path(config_path, resolved_config, sizeof(resolved_config),
                               &is_explicit, err, sizeof(err)) != 0) {
        fprintf(stderr, "error: %s (pass --config FILE or set SLUICE_CONFIG_FILE)\n", err);
        free((void *)cli_sources);
        return 1;
    }

    dl_catalog cat;
    if (dl_catalog_load(resolved_config, &cat, err, sizeof(err)) != 0) {
        fprintf(stderr, "error: %s\n", err);
        free((void *)cli_sources);
        return 1;
    }

    int rc = 0;
    if (do_list) {
        cmd_list(&cat);
        dl_catalog_free(&cat);
        free((void *)cli_sources);
        return 0;
    }
    if (info_name) {
        rc = cmd_info(&cat, info_name, dir_override);
        dl_catalog_free(&cat);
        free((void *)cli_sources);
        return rc;
    }
    if (!target_name) {
        fprintf(stderr, "error: specify a model entry NAME (or --list / --info NAME)\n");
        print_usage(stderr);
        dl_catalog_free(&cat);
        free((void *)cli_sources);
        return 2;
    }

    const dl_entry *entry = dl_catalog_find(&cat, target_name);
    if (!entry) {
        fprintf(stderr, "error: unknown model entry '%s' (run --list)\n", target_name);
        dl_catalog_free(&cat);
        free((void *)cli_sources);
        return 1;
    }

    const char *raw_base = (dir_override && dir_override[0] != '\0') ? dir_override
                         : (cat.models_dir && cat.models_dir[0] != '\0') ? cat.models_dir
                         : "models";
    char base_dir[4096];
    if (dl_expand_tilde(raw_base, base_dir, sizeof(base_dir)) != 0) {
        fprintf(stderr, "error: cannot expand models directory '%s'\n", raw_base);
        dl_catalog_free(&cat);
        free((void *)cli_sources);
        return 1;
    }

    char **env_sources = NULL;
    size_t n_env_sources = 0;
    const char *default_sources[1] = { "https://huggingface.co" };
    const char **active_sources = NULL;
    size_t n_active_sources = 0;

    if (n_cli_sources > 0) {
        active_sources = cli_sources;
        n_active_sources = n_cli_sources;
    } else {
        const char *env = getenv("SLUICE_DOWNLOAD_SOURCES");
        env_sources = split_env_sources(env, &n_env_sources);
        if (n_env_sources > 0) {
            active_sources = (const char **)env_sources;
            n_active_sources = n_env_sources;
        } else {
            active_sources = default_sources;
            n_active_sources = 1u;
        }
    }

    dl_fetch_opts opts;
    opts.base_dir = base_dir;
    opts.sources = active_sources;
    opts.nsources = n_active_sources;
    opts.verify_only = verify_only;

    rc = fetch_with_deps(&cat, entry, &opts, no_table, no_mmproj);

    for (size_t i = 0; i < n_env_sources; i++) {
        free(env_sources[i]);
    }
    free(env_sources);
    free((void *)cli_sources);
    dl_catalog_free(&cat);
    return rc;
}
