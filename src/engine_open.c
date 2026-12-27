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
                         .ngram_table = o->ngram_table, .draft_model = o->draft_model, .restore_points_mib = o->restore_points_mib > 0 ? o->restore_points_mib : o->restore_points_mib < 0 ? 0 : RESTORE_POINTS_MIB_DEFAULT, .cpus = o->cpus};
    mc.mgiven = (o->restore_points_mib ? 1ULL << CK_RESTORE_POINTS_MIB : 0) | (o->n_ctx ? 1ULL << CK_CTX : 0) | (o->n_ubatch ? 1ULL << CK_BATCH : 0) | (o->n_threads ? 1ULL << CK_THREADS : 0) | (o->device_from_config ? 0 : 1ULL << CK_DEVICE) | (o->ngram_table ? 1ULL << CK_NGRAM_TABLE : 0) | (o->draft_model ? 1ULL << CK_DRAFT_MODEL : 0) | (o->cpus ? 1ULL << CK_CPUS : 0);
    if (cfg_file) { // the [model NAME] sections apply once the GGUF says which model this is
        char names[3][512];
        const int n_names = profile_model_names(first, names);
        cfgvals_free(&cv);
        config_effective(cfg_file, (const char(*)[512])names, n_names, &cv);
        engine_apply_machine_keys(&mc, &cv);
    }
    const char *table = mc.ngram_table;
    gguf *g = engine_open_gguf(first, path, &table, (mc.mgiven & (1u << CK_NGRAM_TABLE)) != 0);
    int cpu_list[POOL_MAX_CPUS], n_cpus = 0;
    if (engine_resolve_cpus(mc.cpus, mc.gpu && gpu_backend_present(), mc.n_threads, cpu_list, POOL_MAX_CPUS, &n_cpus, err, errsz)) {
        gguf_close(g);
        profile_free(cfg_file);
        cfgvals_free(&cv);
        free(model_copy);
        return -1;
    }
    mc.n_threads = n_cpus;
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
    if (draft_max > 0 && !(o->given & (1u << PK_DRAFT_MAX)) && !mc.draft_model && !model_file_can_draft(g)) { // a default or the config asks for drafting, this file has no head: run without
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
                       .draft_max = draft_max, .draft_model = mc.draft_model, .gpu = mc.gpu, .fixed_cache = mem_target <= 0,
                       .start_cache_bytes = o->interactive && mc.gpu && grow_bg != 0 ? (idle_floor ? idle_floor : 1) : 0,
                       .cpus = cpu_list, .n_cpus = n_cpus, .no_pin = o->no_pin};
    {
        char cbuf[512];
        pool_format_cpulist(cpu_list, n_cpus, cbuf, sizeof cbuf);
        fprintf(stderr, "sluice: cpus %s (%s)\n", cbuf, o->no_pin ? "unpinned" : "pinned");
    }
    model *m = model_load(path, g, &mp);
    const char *steer_path = (o->steer_given & STEER_GIVEN_PATH) ? o->steer_path : (cv.v[CK_STEER].set ? cv.v[CK_STEER].str : NULL);
    const float steer_scale = (o->steer_given & STEER_GIVEN_SCALE) ? o->steer_scale : (cv.v[CK_STEER_SCALE].set ? (float)cv.v[CK_STEER_SCALE].num : 0.0f);
    const char *steer_mode_s = (o->steer_given & STEER_GIVEN_MODE) ? o->steer_mode : (cv.v[CK_STEER_MODE].set ? cv.v[CK_STEER_MODE].str : "add");
    const char *steer_layers_s = (o->steer_given & STEER_GIVEN_LAYERS) ? o->steer_layers : (cv.v[CK_STEER_LAYERS].set ? cv.v[CK_STEER_LAYERS].str : NULL);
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
            profile_free(cfg_file);
            cfgvals_free(&cv);
            free(model_copy);
            return -1;
        }
        fprintf(stderr, "sluice: steering %s (mode %s, scale %.4g%s%s)\n", steer_path, steer_mode == STEER_PROJECT ? "project" : "add", (double)steer_scale,
                steer_layers_s && *steer_layers_s ? ", layers " : "", steer_layers_s && *steer_layers_s ? steer_layers_s : "");
    }
    r->steer_scale = steer_scale;
    // Runtime LoRA adapters: CLI --lora overrides config key `lora`.
    lora_spec *lspecs = NULL;
    int n_lspecs = 0;
    if (o->n_lora_args > 0) {
        lspecs = xcalloc((size_t)o->n_lora_args, sizeof *lspecs);
        n_lspecs = o->n_lora_args;
        for (int i = 0; i < o->n_lora_args; i++) {
            if (lora_parse_spec(o->lora_args[i], &lspecs[i], err, errsz) != 0) {
                lora_free_specs(lspecs, n_lspecs);
                model_free(m); tokenizer_free(tk); settings_free(&st); gguf_close(g);
                profile_free(cfg_file); cfgvals_free(&cv); free(model_copy);
                return -1;
            }
        }
    } else if (cv.v[CK_LORA].set && cv.v[CK_LORA].str && *cv.v[CK_LORA].str) {
        if (lora_parse_config_list(cv.v[CK_LORA].str, &lspecs, &n_lspecs, err, errsz) != 0) {
            lora_free_specs(lspecs, n_lspecs);
            model_free(m); tokenizer_free(tk); settings_free(&st); gguf_close(g);
            profile_free(cfg_file); cfgvals_free(&cv); free(model_copy);
            return -1;
        }
    }
    if (n_lspecs > 0) {
        lora_set *ls = lora_load(g, lspecs, n_lspecs, err, errsz);
        lora_free_specs(lspecs, n_lspecs);
        if (!ls) {
            model_free(m); tokenizer_free(tk); settings_free(&st); gguf_close(g);
            profile_free(cfg_file); cfgvals_free(&cv); free(model_copy);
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
    r->cfg_file = cfg_file;
    r->cv = cv;
    r->model_copy = model_copy;
    r->n_ctx = mc.n_ctx;
    r->n_ubatch = mc.n_ubatch;
    r->n_threads = mc.n_threads;
    memcpy(r->cpu_list, cpu_list, (size_t)n_cpus * sizeof *cpu_list);
    r->n_cpus = n_cpus;
    r->no_pin = o->no_pin;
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
