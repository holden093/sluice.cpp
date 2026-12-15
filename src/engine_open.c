// The engine entry: see engine_open.h.
#define _GNU_SOURCE
#include "engine_open.h"
#include "arch.h"
#include "gpu.h"
#include "mem_gov.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void engine_apply_machine_keys(engine_machine *m, const cfgvals *cv) {
#define FREE(k) (cv->v[k].set && !(m->mgiven & (1u << (k))))
    if (FREE(CK_CTX)) m->n_ctx = (int)cv->v[CK_CTX].num;
    if (FREE(CK_BATCH)) m->n_ubatch = (int)cv->v[CK_BATCH].num;
    if (FREE(CK_THREADS)) m->n_threads = (int)cv->v[CK_THREADS].num;
    if (FREE(CK_DEVICE)) m->gpu = !strcmp(cv->v[CK_DEVICE].str, "gpu");
    if (FREE(CK_NGRAM_TABLE)) m->ngram_table = cv->v[CK_NGRAM_TABLE].str;
    if (FREE(CK_RESTORE_POINTS_MIB)) m->restore_points_mib = (int)cv->v[CK_RESTORE_POINTS_MIB].num;
#undef FREE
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

int engine_open(const engine_open_opts *o, engine_open_result *r, char *err, size_t errsz) {
    memset(r, 0, sizeof *r);
    profile *cfg_file = NULL;
    char cfg_used[4096];
    if (!o->no_config) {
        const int rc = config_load(o->config_path, cfg_used, sizeof cfg_used, &cfg_file, err, errsz);
        if (rc < 0) return -1;
        if (rc == 0) fprintf(stderr, "sluice: config %s\n", cfg_used);
    }
    cfgvals cv;
    memset(&cv, 0, sizeof cv);
    const char *path = o->model;
    char *model_copy = NULL;
    if (cfg_file) {
        config_effective(cfg_file, NULL, 0, &cv);
        if (!path && cv.v[CK_MODEL].set) path = model_copy = xstrdup(cv.v[CK_MODEL].str);
    }
    if (!path) {
        snprintf(err, errsz, "no model file: give one, or set `model` in the config file");
        profile_free(cfg_file);
        cfgvals_free(&cv);
        return -1;
    }
    gguf *first = gguf_open_first(path);
    engine_machine mc = {.n_ctx = o->n_ctx ? o->n_ctx : 32768, .n_ubatch = o->n_ubatch ? o->n_ubatch : 2048, .n_threads = o->n_threads ? o->n_threads : -1, .gpu = o->device_from_config ? 1 : o->gpu,
                         .ngram_table = o->ngram_table, .restore_points_mib = o->restore_points_mib > 0 ? o->restore_points_mib : o->restore_points_mib < 0 ? 0 : RESTORE_POINTS_MIB_DEFAULT};
    mc.mgiven = (o->restore_points_mib ? 1u << CK_RESTORE_POINTS_MIB : 0) | (o->n_ctx ? 1u << CK_CTX : 0) | (o->n_ubatch ? 1u << CK_BATCH : 0) | (o->n_threads ? 1u << CK_THREADS : 0) | (o->device_from_config ? 0 : 1u << CK_DEVICE) | (o->ngram_table ? 1u << CK_NGRAM_TABLE : 0);
    if (cfg_file) { // the [model NAME] sections apply once the GGUF says which model this is
        char names[3][512];
        const int n_names = profile_model_names(first, names);
        cfgvals_free(&cv);
        config_effective(cfg_file, (const char(*)[512])names, n_names, &cv);
        engine_apply_machine_keys(&mc, &cv);
    }
    const char *table = mc.ngram_table;
    gguf *g = engine_open_gguf(first, path, &table, (mc.mgiven & (1u << CK_NGRAM_TABLE)) != 0);
    if (mc.n_threads < 0) mc.n_threads = mc.gpu && gpu_backend_present() ? GPU_DEFAULT_THREADS : CPU_DEFAULT_THREADS;
    settings st;
    if (profile_resolve_default(g, o->preset, cfg_file ? &cv : NULL, &st, err, errsz)) {
        gguf_close(g);
        profile_free(cfg_file);
        cfgvals_free(&cv);
        free(model_copy);
        return -1;
    }
    settings_apply_flags(&st, o->given, o->flag);
    int draft_max = (int)st.v[PK_DRAFT_MAX].num;
    if (draft_max > 0 && !(o->given & (1u << PK_DRAFT_MAX)) && !model_file_can_draft(g)) { // a default or the config asks for drafting, this file has no head: run without
        fprintf(stderr, "note: this model file has no MTP head: running without drafting\n");
        draft_max = 0;
    }
    if (draft_max > MODEL_MAX_DRAFT) {
        snprintf(err, errsz, "--draft-max %d is above the limit of %d: verify batches are at most 63 rows (the current token plus up to 62 drafts)", draft_max, MODEL_MAX_DRAFT);
        settings_free(&st);
        gguf_close(g);
        profile_free(cfg_file);
        cfgvals_free(&cv);
        free(model_copy);
        return -1;
    }
    tokenizer *tk = engine_tokenizer_new(g, &st);
    // The expert cache and the restore points (docs/runbook/memory.md): their budget in bytes and the cache's configured size; which pays for which depends on the governor, below.
    const size_t points = (size_t)mc.restore_points_mib << 20;
    size_t cache_cfg = (size_t)st.v[PK_CACHE_MIB].num << 20;
    // the governor and the rest: a flag, else the config key, else the command line's default for a program that waits for its input
#define SETTING(key, flag, dflt) ((o->gov_given & (1u << (key))) ? (flag) : cv.v[key].set ? cv.v[key].num : (dflt))
    double mem_target = SETTING(CK_MEM_TARGET_GIB, o->mem_target_gib, -1);
    const double idle_release = o->interactive ? SETTING(CK_IDLE_RELEASE, o->idle_release, IDLE_RELEASE_DEFAULT_S) : 0;
    const size_t idle_floor = (size_t)SETTING(CK_IDLE_FLOOR_MIB, o->idle_floor_mib, 0) << 20;
    const int grow_bg = (int)SETTING(CK_GROW_BACKGROUND, o->grow_bg, 1), preload_hot = (int)SETTING(CK_PRELOAD_HOT, o->preload_hot, -1);
#undef SETTING
    const int auto_gov = mem_target < 0;
    if (auto_gov) mem_target = o->interactive ? mem_gov_auto_target(mc.gpu, (o->given & (1u << PK_CACHE_MIB)) != 0 || cv.v[PK_CACHE_MIB].set) : 0;
    else if (mem_target > 0) mem_target = mem_gov_cap_target(mem_target);
    // With the governor the cache's most is the target (as on the command line; the default governor starts at the profile's size) and it counts the restore points in the process's
    // memory. Without it the points must not sit on top of the expert cache: they come out of its configured size (docs/runbook/memory.md).
    size_t gov_start = 0;
    if (mem_target > 0) {
        if (auto_gov) gov_start = cache_cfg;
        cache_cfg = (size_t)(mem_target * 1024) << 20;
    }
    model_params mp = {.n_ctx = mc.n_ctx, .n_ubatch = mc.n_ubatch, .expert_cache_bytes = mem_target > 0 ? cache_cfg : cache_cfg > points ? cache_cfg - points : 0, .n_threads = mc.n_threads, .mtp = draft_max > 0,
                       .draft_max = draft_max, .gpu = mc.gpu, .fixed_cache = mem_target <= 0,
                       .start_cache_bytes = o->interactive && mc.gpu && grow_bg != 0 ? (idle_floor ? idle_floor : 1) : 0};
    model *m = model_load(path, g, &mp);
    r->g = g;
    r->st = st;
    r->tk = tk;
    r->m = m;
    r->cfg_file = cfg_file;
    r->cv = cv;
    r->model_copy = model_copy;
    r->n_ctx = mc.n_ctx;
    r->n_ubatch = mc.n_ubatch;
    r->n_threads = mc.n_threads;
    r->gpu = mc.gpu;
    r->draft_max = draft_max;
    r->restore_points_mib = mc.restore_points_mib;
    r->cache_request_bytes = mp.expert_cache_bytes;
    r->cache_bytes = model_expert_stats(m).pool_bytes;
    const size_t room = cache_cfg > r->cache_bytes ? cache_cfg - r->cache_bytes : 0;
    r->restore_points_bytes = mem_target > 0 || points < room ? points : room;
    r->mem_target_gib = mem_target;
    r->gov_start_bytes = gov_start;
    r->idle_release = idle_release;
    r->idle_floor_bytes = idle_floor;
    r->preload_hot = preload_hot;
    r->preset = o->preset;
    return 0;
}

void engine_open_close(engine_open_result *r) {
    if (!r->m) return;
    model_free(r->m);
    tokenizer_free(r->tk);
    settings_free(&r->st);
    gguf_close(r->g);
    profile_free(r->cfg_file);
    cfgvals_free(&r->cv);
    free(r->model_copy);
    memset(r, 0, sizeof *r);
}
