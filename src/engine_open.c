// The engine entry: see engine_open.h.
#define _GNU_SOURCE
#include "engine_open.h"
#include "arch.h"
#include "gpu.h"
#include "mem_gov.h"
#include "steer.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void engine_apply_machine_keys(engine_machine *m, const cfgvals *cv) {
#define FREE(k) (cv->v[k].set && !(m->mgiven & (1ULL << (k))))
    if (FREE(CK_CTX)) m->n_ctx = (int)cv->v[CK_CTX].num;
    if (FREE(CK_BATCH)) m->n_ubatch = (int)cv->v[CK_BATCH].num;
    if (FREE(CK_THREADS)) m->n_threads = (int)cv->v[CK_THREADS].num;
    if (FREE(CK_DEVICE)) m->gpu = !strcmp(cv->v[CK_DEVICE].str, "gpu");
    if (FREE(CK_NGRAM_TABLE)) m->ngram_table = cv->v[CK_NGRAM_TABLE].str;
    if (FREE(CK_DRAFT_MODEL)) m->draft_model = cv->v[CK_DRAFT_MODEL].str;
    if (FREE(CK_RESTORE_POINTS_MIB)) m->restore_points_mib = (int)cv->v[CK_RESTORE_POINTS_MIB].num;
    if (FREE(CK_CPUS)) m->cpus = cv->v[CK_CPUS].str;
#undef FREE
}

int engine_resolve_cpus(const char *cpus_spec, int is_gpu, int req_threads, int *out_cpus, int max_out, int *out_n_threads, char *err, size_t errsz) {
    if (err && errsz) err[0] = 0;
    pool_topo topo;
    pool_discover_cpus(NULL, &topo);
    if (cpus_spec) {
        int parsed[POOL_MAX_CPUS];
        int n_parsed = pool_parse_cpulist_or_all(cpus_spec, &topo, parsed, POOL_MAX_CPUS, err, errsz);
        if (n_parsed <= 0) return -1;
        int n = req_threads > 0 ? req_threads : n_parsed;
        if (n > max_out) n = max_out;
        for (int i = 0; i < n; i++) out_cpus[i] = parsed[i % n_parsed];
        *out_n_threads = n;
        return 0;
    }
    const int cap = is_gpu ? GPU_DEFAULT_THREADS : CPU_DEFAULT_THREADS;
    int n = pool_default_cpus(&topo, is_gpu, req_threads, cap, out_cpus, max_out);
    *out_n_threads = n;
    return 0;
}

gguf *engine_open_gguf(gguf *first, const char *path, const char **ngram_table, int table_given) {
    const arch_desc *arch = NULL;
    if (*ngram_table) {
        char why[256];
        arch = arch_from_gguf(first, why, sizeof why);
        if (arch && !arch->ngram_table) { // a config line meant for another model must not stop this one
            if (table_given) die("--ngram-table: the model %s has no n-gram table", path);
            fprintf(stderr, "sluice: ngram_table %s ignored: the model has no n-gram table\n", *ngram_table);
            *ngram_table = NULL;
        }
    }
    gguf_close(first);
    gguf *g = gguf_open_with(path, *ngram_table);
    if (g->table) {
        fprintf(stderr, "sluice: n-gram table %s\n", g->table);
        if (arch && arch->n_tables && !ple_table_known(g->table, arch->tables, arch->n_tables))
            fprintf(stderr, "sluice: warning: the n-gram table %s is none of the supported tables (docs/models/supported-files.md): if it belongs to another model, the output is wrong\n", g->table);
    }
    return g;
}

tokenizer *engine_tokenizer_new(const gguf *g, const settings *st) {
    tokenizer *tk = tokenizer_create(g);
    tokenizer_add_render_list(tk, st->v[PK_RENDER_TOKENS].str); // control tokens the profile wants printed (Qwen4's <think> and <tool_call> tags)
    if (st->v[PK_STOP_TOKENS].str) {
        char *names = xstrdup(st->v[PK_STOP_TOKENS].str);
        for (char *save, *tok = strtok_r(names, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
            while (*tok == ' ') tok++;
            for (char *e = tok + strlen(tok); e > tok && e[-1] == ' ';) *--e = 0;
            if (*tok) tokenizer_add_stop(tk, tok);
        }
        free(names);
    }
    return tk;
}

// Copy directory prefix of path (including trailing '/'), or "./" when path has no '/'.
static void dir_of(const char *path, char *out, size_t cap) {
    const char *slash = strrchr(path, '/');
    if (!slash) {
        snprintf(out, cap, "./");
        return;
    }
    const size_t len = (size_t)(slash - path + 1);
    if (len >= cap) {
        out[0] = '\0';
        return;
    }
    memcpy(out, path, len);
    out[len] = '\0';
}

// Compute expected part-2 path for a "-00001-of-00002.gguf" split file; returns 1 if path matches that pattern.
static int split_part2_path(const char *path, char *out, size_t cap) {
    static const char p1[] = "-00001-of-00002.gguf";
    static const char p2[] = "-00002-of-00002.gguf";
    const size_t n = strlen(path);
    const size_t ln = sizeof p1 - 1;
    if (n <= ln || strcmp(path + n - ln, p1) != 0) return 0;
    if (n >= cap) return 0;
    memcpy(out, path, n - ln);
    memcpy(out + n - ln, p2, ln + 1);
    return 1;
}

static int apply_effort(settings *st, const char *eff, const char *src, int set_think, char *err, size_t errsz) {
    if (!eff || !*eff) return 0;
    const char *off = st->v[PK_EFFORT_OFF].str;
    if (!strcmp(eff, "off") || (off && !strcmp(eff, off))) {
        if (set_think) settings_set_num(st, PK_THINK, 0, src);
        return 0;
    }
    if (st->v[PK_EFFORT_LINE].str) {
        if (!settings_effort_valid(st, eff)) {
            snprintf(err, errsz, "%s: unknown effort '%s' (levels: %s)", src, eff, st->v[PK_EFFORTS].str ? st->v[PK_EFFORTS].str : "");
            return -1;
        }
        settings_set_str(st, PK_EFFORT, eff, src);
        if (set_think) settings_set_num(st, PK_THINK, 1, src);
    } else {
        settings_set_str(st, PK_EFFORT, eff, src);
    }
    return 0;
}

static int apply_dl_settings(settings *st, const dl_settings *ds, const char *src, char *err, size_t errsz) {
    if (ds->has_temp) settings_set_num(st, PK_TEMP, ds->temp, src);
    if (ds->has_top_k) settings_set_num(st, PK_TOP_K, (double)ds->top_k, src);
    if (ds->has_top_p) settings_set_num(st, PK_TOP_P, ds->top_p, src);
    if (ds->has_min_p) settings_set_num(st, PK_MIN_P, ds->min_p, src);
    if (ds->has_presence_penalty) settings_set_num(st, PK_PRESENCE, ds->presence_penalty, src);
    if (ds->has_draft_max) settings_set_num(st, PK_DRAFT_MAX, (double)ds->draft_max, src);
    if (ds->has_cache_mib) settings_set_num(st, PK_CACHE_MIB, (double)ds->cache_mib, src);
    if (ds->has_think) settings_set_num(st, PK_THINK, ds->think ? 1.0 : 0.0, src);
    if (ds->has_effort && ds->effort) {
        if (apply_effort(st, ds->effort, src, !ds->has_think, err, errsz) != 0) return -1;
    }
    return 0;
}

static int profile_has_preset(const char *name) {
    const int n = profile_resolved_n_presets();
    for (int i = 0; i < n; i++) {
        const char *pn = profile_resolved_preset_name(i);
        if (pn && !strcmp(pn, name)) return 1;
    }
    return 0;
}

static void list_available_presets(const dl_entry *entry, char *out, size_t outsz) {
    size_t pos = 0;
    out[0] = '\0';
    const int np = profile_resolved_n_presets();
    for (int i = 0; i < np; i++) {
        const char *pn = profile_resolved_preset_name(i);
        if (!pn) continue;
        pos += (size_t)snprintf(out + pos, pos < outsz ? outsz - pos : 0, "%s%s", pos ? ", " : "", pn);
    }
    if (entry) {
        for (size_t i = 0; i < entry->npresets; i++) {
            const char *pn = entry->presets[i].name;
            if (!pn || profile_has_preset(pn)) continue;
            pos += (size_t)snprintf(out + pos, pos < outsz ? outsz - pos : 0, "%s%s", pos ? ", " : "", pn);
        }
    }
    if (!out[0]) snprintf(out, outsz, "(none)");
}

int engine_collect_preset_names(const engine_open_result *r, char ***out_names, int *out_count) {
    const int np = profile_resolved_n_presets();
    const size_t cap = (size_t)np + (r->cat_entry ? r->cat_entry->npresets : 0);
    char **names = cap ? xcalloc(cap, sizeof *names) : NULL;
    int count = 0;
    for (int i = 0; i < np; i++) {
        const char *pn = profile_resolved_preset_name(i);
        if (pn) names[count++] = xstrdup(pn);
    }
    if (r->cat_entry) {
        for (size_t i = 0; i < r->cat_entry->npresets; i++) {
            const char *pn = r->cat_entry->presets[i].name;
            if (!pn) continue;
            int dup = 0;
            for (int j = 0; j < count; j++) {
                if (!strcmp(names[j], pn)) { dup = 1; break; }
            }
            if (!dup) names[count++] = xstrdup(pn);
        }
    }
    *out_names = names;
    *out_count = count;
    return 0;
}

int engine_resolve_settings(const gguf *g, const dl_entry *entry, const engine_open_opts *o, const char *preset_name,
                            settings *out, const char **out_preset, char *err, size_t errsz) {
    // 1. Neutral defaults + arch profile + GGUF general.sampling.* + per-model profile
    if (profile_resolve_default(g, NULL, NULL, out, err, errsz)) return -1;

    // 2. config.json models.<name>.settings
    char src[512];
    if (entry) {
        snprintf(src, sizeof src, "config.json (%s)", entry->name ? entry->name : "model");
        if (apply_dl_settings(out, &entry->settings, src, err, errsz) != 0) {
            settings_free(out);
            return -1;
        }
    }

    // 3. Selected preset: explicit preset_name, else entry->settings.preset
    const char *pname = NULL;
    if (preset_name && *preset_name) pname = preset_name;
    else if (entry && entry->settings.has_preset && entry->settings.preset && *entry->settings.preset) pname = entry->settings.preset;

    if (pname) {
        const int in_prof = profile_has_preset(pname);
        const dl_preset *dl_pr = entry ? dl_preset_find(entry, pname) : NULL;
        if (!in_prof && !dl_pr) {
            char avail[1024];
            list_available_presets(entry, avail, sizeof avail);
            snprintf(err, errsz, "unknown preset '%s'; available: %s", pname, avail);
            settings_free(out);
            return -1;
        }
        if (in_prof) {
            settings pst;
            if (profile_resolve_default(g, pname, NULL, &pst, err, errsz)) {
                settings_free(out);
                return -1;
            }
            for (int k = 0; k < PK_N; k++) {
                if (pst.v[k].set && strstr(pst.v[k].src, "[preset ")) {
                    if (pst.v[k].str) settings_set_str(out, k, pst.v[k].str, pst.v[k].src);
                    else settings_set_num(out, k, pst.v[k].num, pst.v[k].src);
                }
            }
            settings_free(&pst);
        }
        if (dl_pr) {
            snprintf(src, sizeof src, "config.json (%s) [preset %s]", entry->name ? entry->name : "model", pname);
            if (apply_dl_settings(out, &dl_pr->settings, src, err, errsz) != 0) {
                settings_free(out);
                return -1;
            }
        }
    }

    // 4. Explicit CLI flags
    settings_apply_flags(out, o->given, o->flag);
    if (o->effort_given && o->effort && *o->effort) {
        if (apply_effort(out, o->effort, "flag --effort", !(o->given & (1u << PK_THINK)), err, errsz) != 0) {
            settings_free(out);
            return -1;
        }
    }
    if (out_preset) *out_preset = pname;
    return 0;
}

static char *resolve_auto_table(const dl_catalog *cat, int has_cat, const dl_entry *entry, const char *model_path) {
    char part2[4096];
    const int is_split = split_part2_path(model_path, part2, sizeof part2);
    const int has_part2 = is_split && access(part2, F_OK) == 0;
    if (has_part2) return NULL;

    char mdir[4096];
    dir_of(model_path, mdir, sizeof mdir);

    if (has_cat && entry && entry->table) {
        const dl_entry *te = dl_catalog_find(cat, entry->table);
        if (te) {
            char cand[4096];
            if (dl_resolve_entry_path(cat, te, NULL, cand, sizeof cand) == 0 && access(cand, F_OK) == 0)
                return xstrdup(cand);
            if (te->filename) {
                if (mdir[0] && snprintf(cand, sizeof cand, "%s%s", mdir, te->filename) < (int)sizeof cand && access(cand, F_OK) == 0)
                    return xstrdup(cand);
                if (te->model && snprintf(cand, sizeof cand, "models/%s/%s", te->model, te->filename) < (int)sizeof cand && access(cand, F_OK) == 0)
                    return xstrdup(cand);
                if (snprintf(cand, sizeof cand, "models/%s", te->filename) < (int)sizeof cand && access(cand, F_OK) == 0)
                    return xstrdup(cand);
            }
        }
    }
    if (is_split && mdir[0]) {
        static const char *const tables[] = {
            "Qwen4-35B-A3B-PLE-BF16.gguf",
            "Qwen4-35B-A3B-ngram-BF16.gguf",
        };
        for (size_t j = 0; j < sizeof tables / sizeof tables[0]; j++) {
            char cand[4096];
            if (snprintf(cand, sizeof cand, "%s%s", mdir, tables[j]) < (int)sizeof cand && access(cand, F_OK) == 0)
                return xstrdup(cand);
        }
    }
    return NULL;
}

static char *resolve_auto_mmproj(const dl_catalog *cat, int has_cat, const dl_entry *entry, const char *model_path) {
    char mdir[4096];
    dir_of(model_path, mdir, sizeof mdir);
    if (has_cat && entry && entry->mmproj) {
        const dl_entry *me = dl_catalog_find(cat, entry->mmproj);
        if (me) {
            char cand[4096];
            if (dl_resolve_entry_path(cat, me, NULL, cand, sizeof cand) == 0 && access(cand, F_OK) == 0)
                return xstrdup(cand);
            if (me->filename) {
                if (mdir[0] && snprintf(cand, sizeof cand, "%s%s", mdir, me->filename) < (int)sizeof cand && access(cand, F_OK) == 0)
                    return xstrdup(cand);
                if (me->model && snprintf(cand, sizeof cand, "models/%s/%s", me->model, me->filename) < (int)sizeof cand && access(cand, F_OK) == 0)
                    return xstrdup(cand);
                if (snprintf(cand, sizeof cand, "models/%s", me->filename) < (int)sizeof cand && access(cand, F_OK) == 0)
                    return xstrdup(cand);
            }
        }
    }
    return NULL;
}

int engine_open(const engine_open_opts *o, engine_open_result *r, char *err, size_t errsz) {
    memset(r, 0, sizeof *r);
    dl_catalog cat = {0};
    int has_cat = 0;
    char cfg_used[4096];
    if (o->config_path && o->no_config) {
        snprintf(err, errsz, "--config and --no-config exclude each other");
        return -1;
    }
    if (!o->no_config) {
        int is_explicit = 0;
        if (dl_config_resolve_path(o->config_path, cfg_used, sizeof cfg_used, &is_explicit, err, errsz) == 0) {
            if (dl_catalog_load(cfg_used, &cat, err, errsz) != 0) return -1;
            has_cat = 1;
            fprintf(stderr, "sluice: config %s\n", cfg_used);
        } else if (is_explicit) {
            return -1;
        }
    }

    const char *req_model = o->model;
    int from_default = 0;
    if (!req_model && has_cat && cat.default_model && *cat.default_model) {
        req_model = cat.default_model;
        from_default = 1;
    }
    if (!req_model) {
        snprintf(err, errsz, "no model file: give one, or set default_model in config.json");
        if (has_cat) dl_catalog_free(&cat);
        return -1;
    }

    const dl_entry *entry = NULL;
    char *model_copy = NULL;
    const char *path = req_model;
    if (has_cat) {
        const dl_entry *by_name = dl_catalog_find(&cat, req_model);
        if (by_name && by_name->kind && !strcmp(by_name->kind, "model")) {
            char c0[4096], c1[4096], c2[4096];
            const char *hit = NULL;
            if (dl_resolve_entry_path(&cat, by_name, NULL, c0, sizeof c0) == 0 && access(c0, F_OK) == 0) {
                hit = c0;
            } else if (!by_name->path && by_name->model && by_name->filename) {
                snprintf(c1, sizeof c1, "models/%s/%s", by_name->model, by_name->filename);
                snprintf(c2, sizeof c2, "models/%s", by_name->filename);
                hit = access(c1, F_OK) == 0 ? c1 : (access(c2, F_OK) == 0 ? c2 : NULL);
            }
            if (!hit) {
                snprintf(err, errsz, "catalog model '%s' was not found (download with: sluice-download %s)", req_model, req_model);
                dl_catalog_free(&cat);
                return -1;
            }
            model_copy = xstrdup(hit);
            path = model_copy;
            entry = by_name;
            fprintf(stderr, "note: resolved catalog model '%s' -> %s\n", req_model, model_copy);
        } else if (from_default && access(req_model, F_OK) != 0) {
            snprintf(err, errsz, "default_model '%s' in config.json was not found", req_model);
            dl_catalog_free(&cat);
            return -1;
        } else if (access(req_model, F_OK) == 0) {
            entry = dl_catalog_find_by_path(&cat, req_model);
        }
    }

    gguf *first = gguf_open_first(path);
    const dl_server_cfg *srv = has_cat ? &cat.server : NULL;
    const dl_settings *es = entry ? &entry->settings : NULL;

    // Machine settings precedence: CLI flag > models.<name>.settings > server defaults > built-in defaults.
    int n_ctx = o->n_ctx ? o->n_ctx : (es && es->has_ctx_size ? es->ctx_size : 32768);
    int n_ubatch = o->n_ubatch ? o->n_ubatch : (es && es->has_batch_size ? es->batch_size : 2048);
    int n_threads = o->n_threads ? o->n_threads
                  : (es && es->has_threads ? es->threads
                  : (srv && srv->has_threads ? srv->threads : -1));
    int use_gpu = 1;
    if (!o->device_from_config) use_gpu = o->gpu;
    else if (es && es->has_device && es->device) use_gpu = !strcmp(es->device, "gpu");
    else if (srv && srv->device) use_gpu = !strcmp(srv->device, "gpu");
    const char *cpus = o->cpus ? o->cpus
                     : (es && es->has_cpus && es->cpus ? es->cpus
                     : (srv && srv->cpus ? srv->cpus : NULL));
    int no_pin = o->no_pin_given ? o->no_pin
               : (es && es->has_no_pin ? es->no_pin
               : (srv && srv->has_no_pin ? srv->no_pin : o->no_pin));
    int restore_points_mib = o->restore_points_mib > 0 ? o->restore_points_mib
                           : o->restore_points_mib < 0 ? 0
                           : (es && es->has_restore_points_mib ? es->restore_points_mib
                           : (srv && srv->has_restore_points_mib ? srv->restore_points_mib : RESTORE_POINTS_MIB_DEFAULT));
    const char *draft_model = o->draft_model ? o->draft_model : (es && es->has_draft_model ? es->draft_model : NULL);

    int table_given = o->ngram_table != NULL;
    char *table_copy = NULL;
    const char *table = o->ngram_table;
    if (!table && es && es->has_ngram_table && es->ngram_table) {
        char exp_tbl[4096];
        if (dl_expand_tilde(es->ngram_table, exp_tbl, sizeof exp_tbl) == 0) {
            table_copy = xstrdup(exp_tbl);
            table = table_copy;
        }
    }
    if (!table) {
        table_copy = resolve_auto_table(&cat, has_cat, entry, path);
        if (table_copy) {
            table = table_copy;
            fprintf(stderr, "note: auto-selected n-gram table %s\n", table_copy);
        }
    }

    gguf *g = engine_open_gguf(first, path, &table, table_given);

    int mmproj_explicit = o->mmproj_path != NULL;
    char *mmproj_copy = NULL;
    const char *mmproj_path = o->mmproj_path;
    if (!mmproj_path && es && es->has_mmproj && es->mmproj) {
        char exp_mm[4096];
        if (dl_expand_tilde(es->mmproj, exp_mm, sizeof exp_mm) == 0) {
            mmproj_copy = xstrdup(exp_mm);
            mmproj_path = mmproj_copy;
        }
    }
    if (!mmproj_path) {
        mmproj_copy = resolve_auto_mmproj(&cat, has_cat, entry, path);
        mmproj_path = mmproj_copy;
    }
    mmproj *mp_vis = NULL;
    if (mmproj_path && *mmproj_path) {
        const char *vdev_s = o->vision_device ? o->vision_device
                           : (es && es->has_vision_device && es->vision_device ? es->vision_device : "auto");
        const char *vcache_s = o->vision_cache_dir ? o->vision_cache_dir
                             : (es && es->has_vision_cache_dir && es->vision_cache_dir ? es->vision_cache_dir : NULL);
        char vcache_exp[4096];
        if (vcache_s && dl_expand_tilde(vcache_s, vcache_exp, sizeof vcache_exp) == 0) vcache_s = vcache_exp;
        mmproj_opts mopts = mmproj_opts_default();
        if (!strcmp(vdev_s, "auto")) mopts.device = MMPROJ_DEV_AUTO;
        else if (!strcmp(vdev_s, "npu")) mopts.device = MMPROJ_DEV_NPU;
        else if (!strcmp(vdev_s, "cpu")) mopts.device = MMPROJ_DEV_CPU;
        else {
            snprintf(err, errsz, "--vision-device takes auto, npu, or cpu, not '%s'", vdev_s);
            gguf_close(g);
            if (has_cat) dl_catalog_free(&cat);
            free(mmproj_copy); free(table_copy); free(model_copy);
            return -1;
        }
        mopts.cache_dir = vcache_s;
        if (mopts.device != MMPROJ_DEV_CPU) mmproj_npu_preinit(); // MUST run BEFORE SYCL init
        if (access(mmproj_path, F_OK) == 0 || mmproj_explicit) {
            char merr[512];
            mp_vis = mmproj_load(mmproj_path, &mopts, merr, sizeof merr);
            if (!mp_vis) {
                snprintf(err, errsz, "mmproj %s: %s", mmproj_path, merr);
                gguf_close(g);
                if (has_cat) dl_catalog_free(&cat);
                free(mmproj_copy); free(table_copy); free(model_copy);
                return -1;
            }
            fprintf(stderr, "sluice: mmproj %s (device %s)\n", mmproj_path, mmproj_device_name(mp_vis));
        }
    }

    int cpu_list[POOL_MAX_CPUS], n_cpus = 0;
    if (engine_resolve_cpus(cpus, use_gpu && gpu_backend_present(), n_threads, cpu_list, POOL_MAX_CPUS, &n_cpus, err, errsz)) {
        mmproj_free(mp_vis);
        gguf_close(g);
        if (has_cat) dl_catalog_free(&cat);
        free(mmproj_copy);
        free(table_copy);
        free(model_copy);
        return -1;
    }
    n_threads = n_cpus;

    settings st;
    const char *resolved_preset = NULL;
    if (engine_resolve_settings(g, entry, o, o->preset, &st, &resolved_preset, err, errsz)) {
        gguf_close(g);
        if (has_cat) dl_catalog_free(&cat);
        free(table_copy);
        free(model_copy);
        return -1;
    }
    int draft_max = (int)st.v[PK_DRAFT_MAX].num;
    if (draft_max > 0 && !(o->given & (1u << PK_DRAFT_MAX)) && !draft_model && !model_file_can_draft(g)) {
        fprintf(stderr, "note: this model file has no MTP head: running without drafting\n");
        draft_max = 0;
    }
    if (draft_max > MODEL_MAX_DRAFT) {
        snprintf(err, errsz, "--draft-max %d is above the limit of %d: verify batches are at most 63 rows (the current token plus up to 62 drafts)", draft_max, MODEL_MAX_DRAFT);
        settings_free(&st);
        gguf_close(g);
        if (has_cat) dl_catalog_free(&cat);
        free(table_copy);
        free(model_copy);
        return -1;
    }

    tokenizer *tk = engine_tokenizer_new(g, &st);
    const size_t points = (size_t)restore_points_mib << 20;
    size_t cache_cfg = (size_t)st.v[PK_CACHE_MIB].num << 20;

    // Memory / governor precedence: CLI flag > models.<name>.settings > server defaults > built-in defaults.
    double mem_target = (o->gov_given & (1u << CK_MEM_TARGET_GIB)) ? o->mem_target_gib
                      : (es && es->has_mem_target_gib ? es->mem_target_gib
                      : (srv && srv->has_mem_target_gib ? srv->mem_target_gib : -1.0));
    double idle_release = 0.0;
    if (o->interactive) {
        idle_release = (o->gov_given & (1u << CK_IDLE_RELEASE)) ? o->idle_release
                     : (es && es->has_idle_release ? es->idle_release
                     : (srv && srv->has_idle_release ? srv->idle_release : IDLE_RELEASE_DEFAULT_S));
    }
    const size_t idle_floor = (size_t)((o->gov_given & (1u << CK_IDLE_FLOOR_MIB)) ? o->idle_floor_mib
                            : (es && es->has_idle_floor_mib ? es->idle_floor_mib
                            : (srv && srv->has_idle_floor_mib ? srv->idle_floor_mib : 0))) << 20;
    const int grow_bg = (o->gov_given & (1u << CK_GROW_BACKGROUND)) ? o->grow_bg
                      : (es && es->has_grow_background ? es->grow_background
                      : (srv && srv->has_grow_background ? srv->grow_background : 1));
    const int preload_hot = (o->gov_given & (1u << CK_PRELOAD_HOT)) ? o->preload_hot
                          : (es && es->has_preload_hot ? es->preload_hot
                          : (srv && srv->has_preload_hot ? srv->preload_hot : -1));

    const int cache_explicit = (o->given & (1u << PK_CACHE_MIB)) != 0 || (es && es->has_cache_mib);
    const int auto_gov = mem_target < 0;
    if (auto_gov) mem_target = o->interactive ? mem_gov_auto_target(use_gpu, cache_explicit) : 0;
    else if (mem_target > 0) mem_target = mem_gov_cap_target(mem_target);

    size_t gov_start = 0;
    if (mem_target > 0) {
        if (auto_gov) gov_start = cache_cfg;
        cache_cfg = (size_t)(mem_target * 1024) << 20;
    }

    char draft_exp[4096];
    const char *draft_path = draft_model;
    if (draft_path && dl_expand_tilde(draft_path, draft_exp, sizeof draft_exp) == 0) draft_path = draft_exp;

    model_params mp = {.n_ctx = n_ctx, .n_ubatch = n_ubatch, .expert_cache_bytes = mem_target > 0 ? cache_cfg : cache_cfg > points ? cache_cfg - points : 0, .n_threads = n_threads, .mtp = draft_max > 0,
                       .draft_max = draft_max, .draft_model = draft_path, .gpu = use_gpu, .fixed_cache = mem_target <= 0,
                       .start_cache_bytes = o->interactive && use_gpu && grow_bg != 0 ? (idle_floor ? idle_floor : 1) : 0,
                       .cpus = cpu_list, .n_cpus = n_cpus, .no_pin = no_pin};
    {
        char cbuf[512];
        pool_format_cpulist(cpu_list, n_cpus, cbuf, sizeof cbuf);
        fprintf(stderr, "sluice: cpus %s (%s)\n", cbuf, no_pin ? "unpinned" : "pinned");
    }
    model *m = model_load(path, g, &mp);

    const char *steer_path = (o->steer_given & STEER_GIVEN_PATH) ? o->steer_path : (es && es->has_steer ? es->steer : NULL);
    const float steer_scale = (o->steer_given & STEER_GIVEN_SCALE) ? o->steer_scale : (es && es->has_steer_scale ? (float)es->steer_scale : 0.0f);
    const char *steer_mode_s = (o->steer_given & STEER_GIVEN_MODE) ? o->steer_mode : (es && es->has_steer_mode ? es->steer_mode : "add");
    const char *steer_layers_s = (o->steer_given & STEER_GIVEN_LAYERS) ? o->steer_layers : (es && es->has_steer_layers ? es->steer_layers : NULL);
    int steer_mode = STEER_ADD, steer_l0 = -1, steer_l1 = -1;
    if (steer_path && *steer_path) {
        if (steer_parse_mode(steer_mode_s, &steer_mode) < 0) {
            snprintf(err, errsz, "--steer-mode takes add or project, not '%s'", steer_mode_s ? steer_mode_s : "");
            goto steer_fail;
        }
        if (steer_layers_s && *steer_layers_s && steer_parse_layers(steer_layers_s, &steer_l0, &steer_l1) < 0) {
            snprintf(err, errsz, "--steer-layers takes A-B or A (0-indexed inclusive), not '%s'", steer_layers_s);
            goto steer_fail;
        }
        if (model_set_steer(m, steer_path, steer_scale, steer_mode, steer_l0, steer_l1, err, errsz) < 0) {
        steer_fail:
            model_free(m);
            tokenizer_free(tk);
            settings_free(&st);
            gguf_close(g);
            if (has_cat) dl_catalog_free(&cat);
            free(table_copy);
            free(model_copy);
            return -1;
        }
        fprintf(stderr, "sluice: steering %s (mode %s, scale %.4g%s%s)\n", steer_path, steer_mode == STEER_PROJECT ? "project" : "add", (double)steer_scale,
                steer_layers_s && *steer_layers_s ? ", layers " : "", steer_layers_s && *steer_layers_s ? steer_layers_s : "");
    }
    r->steer_scale = steer_scale;

    lora_spec *lspecs = NULL;
    int n_lspecs = 0;
    if (o->n_lora_args > 0) {
        lspecs = xcalloc((size_t)o->n_lora_args, sizeof *lspecs);
        n_lspecs = o->n_lora_args;
        for (int i = 0; i < o->n_lora_args; i++) {
            if (lora_parse_spec(o->lora_args[i], &lspecs[i], err, errsz) != 0) {
                lora_free_specs(lspecs, n_lspecs);
                model_free(m); tokenizer_free(tk); settings_free(&st); gguf_close(g);
                if (has_cat) dl_catalog_free(&cat);
                free(table_copy); free(model_copy);
                return -1;
            }
        }
    } else if (es && es->has_lora && es->nlora > 0) {
        lspecs = xcalloc(es->nlora, sizeof *lspecs);
        n_lspecs = (int)es->nlora;
        for (size_t i = 0; i < es->nlora; i++) {
            if (lora_parse_spec(es->lora[i], &lspecs[i], err, errsz) != 0) {
                lora_free_specs(lspecs, n_lspecs);
                model_free(m); tokenizer_free(tk); settings_free(&st); gguf_close(g);
                if (has_cat) dl_catalog_free(&cat);
                free(table_copy); free(model_copy);
                return -1;
            }
        }
    }
    if (n_lspecs > 0) {
        lora_set *ls = lora_load(g, lspecs, n_lspecs, err, errsz);
        lora_free_specs(lspecs, n_lspecs);
        if (!ls) {
            model_free(m); tokenizer_free(tk); settings_free(&st); gguf_close(g);
            if (has_cat) dl_catalog_free(&cat);
            free(table_copy); free(model_copy);
            return -1;
        }
        char lsum[256];
        lora_summary(ls, lsum, sizeof lsum);
        fprintf(stderr, "sluice: lora %s\n", lsum);
        model_set_lora(m, ls);
    }

    r->g = g;
    r->st = st;
    r->tk = tk;
    r->m = m;
    r->mmproj = mp_vis;
    r->cat = cat;
    r->has_cat = has_cat;
    r->cat_entry = entry;
    r->model_copy = model_copy;
    r->table_copy = table_copy;
    r->mmproj_copy = mmproj_copy;
    r->n_ctx = n_ctx;
    r->n_ubatch = n_ubatch;
    r->n_threads = n_threads;
    memcpy(r->cpu_list, cpu_list, (size_t)n_cpus * sizeof *cpu_list);
    r->n_cpus = n_cpus;
    r->no_pin = no_pin;
    r->gpu = use_gpu;
    r->draft_max = draft_max;
    r->restore_points_mib = restore_points_mib;
    r->cache_request_bytes = mp.expert_cache_bytes;
    r->cache_bytes = model_expert_stats(m).pool_bytes;
    const size_t room = cache_cfg > r->cache_bytes ? cache_cfg - r->cache_bytes : 0;
    r->restore_points_bytes = mem_target > 0 || points < room ? points : room;
    r->mem_target_gib = mem_target;
    r->gov_start_bytes = gov_start;
    r->idle_release = idle_release;
    r->idle_floor_bytes = idle_floor;
    r->preload_hot = preload_hot;
    r->preset = resolved_preset;
    return 0;
}

void engine_open_close(engine_open_result *r) {
    if (!r->m) return;
    mmproj_free(r->mmproj);
    model_free(r->m);
    tokenizer_free(r->tk);
    settings_free(&r->st);
    gguf_close(r->g);
    if (r->has_cat) dl_catalog_free(&r->cat);
    free(r->mmproj_copy);
    free(r->table_copy);
    free(r->model_copy);
    memset(r, 0, sizeof *r);
}
