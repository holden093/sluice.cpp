// The real engine behind engine.h: see engine_real.h and docs/dev/server.md ("The real engine").
//
// Threads. The caller (the server's loop thread) calls the functions of engine.h and reads events through engine_fd/engine_next. Two kinds of thread work for it:
//   - the WORKER runs one turn at a time (the model is not shared: one slot) and nothing else;
//   - the POOL (at least two threads) renders and tokenizes (engine_tokenize, engine_count). A tokenization reads only what is fixed at load: the profile's settings, the tokenizer, the
//     identity of the model. It never takes a lock that the worker holds and never touches the model, so it neither waits for a turn nor changes one.
// Events go through one queue (a mutex) and a pipe (one byte per event) that engine_fd() reads.
#define _GNU_SOURCE
#include "engine_real.h"

#include "chat.h"
#include "gpu.h"
#include "gpu_sysfs.h"
#include "lora.h"
#include "mem_gov.h"
#include "mmproj.h"
#include "model.h"
#include "profile.h"
#include "sampler.h"
#include "sha256.h"
#include "tokenizer.h"
#include "tools.h"
#include "util.h"
#include "yyjson.h"

#include <errno.h>
#include <stdarg.h>
#include <fcntl.h>
#include <limits.h>
#include <malloc.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MAX_POOL 16
#define MIN_REPLY 16 // a prompt is refused when it plus this many tokens do not fit the context (chat.c's rule)
#define VIS_CACHE_SLOTS 8

typedef struct {
    int used;
    int refs;
    uint64_t lru_tick;
    char sha256_hex[65];
    mmproj_img_emb emb;
} vis_slot;

typedef struct qev qev;
struct qev {
    engine_event ev;
    qev *next;
    char *text, *key, *err_msg;
    char *tool_id, *tool_name;
    engine_token *tokens, *slot;
    size_t *points;
};

typedef struct { size_t pos; model_state *st; } rpoint;

typedef struct job job;
struct job {
    const engine_request *r;
    uint64_t id;
    int count; // 1: engine_count, 0: engine_tokenize
    pthread_t caller;
    job *next;
};

struct engine {
    engine_open_result o;
    engine_real_options opt;
    uint64_t model_id, profile_id;
    int cpu_only;
    int think_close, n_eog;
    int eog_tok;               // a stop token (the end of a scripted reply)
    uint64_t n_turns;          // worker only: it numbers the tool call ids
    int *script; int n_script; // worker only: the test reply of the turn
    // the settings of every preset (and the base), resolved at load: a request picks one without resolving anything
    int n_presets;
    char **preset_names;       // NULL-ended copy for engine_presets
    settings *preset_st;       // [n_presets]
    char **levels;             // thinking levels
    int n_levels;
    // events
    pthread_mutex_t qmu;
    qev *qhead, *qtail, *cur;
    int pipefd[2];
    // the pool
    pthread_t pool[MAX_POOL];
    int n_pool;
    pthread_mutex_t jmu;
    pthread_cond_t jcv;
    job *jhead, *jtail;
    int stopping;
    pthread_t pool_seen[MAX_POOL];
    int n_pool_seen;
    engine_real_info info;
    // the worker
    pthread_t worker, creator;
    pthread_mutex_t wmu;
    pthread_cond_t wcv;
    int has_turn, running, quit;
    // --- idle release, regrow, preload and the governor (all on the worker; wmu guards the first three)
    double last_activity;    // the last request or turn (CLOCK_MONOTONIC seconds)
    int idle_done;           // the cache has been given back since then
    int regrow_wanted;       // a request has arrived: a cache that was given back starts to come back
    int preload_on;          // worker only: the hot list is being loaded between turns
    int has_gov;
    mem_gov gov;             // worker only (engine_real_create starts it before the worker does)
    pthread_mutex_t model_mu; // held while the worker runs a turn or touches the model while idle; engine_real_mem_report takes it
    pthread_mutex_t smu;     // the published status
    struct {
        int64_t cache_size, cache_target, mem_available, shrinks, grows, dropped;
        int64_t cache_hits, cache_misses, cache_bytes_read;
        double hit_rate;
        const char *phase;
        double gen_last, prompt_last, gen_t0;
        int64_t gen_live_n;
        int gen_live_active;
        engine_cache_event ev[8];
        size_t n_ev;
    } pub;
    engine_cache_event ev_out[8]; // the loop thread's copy (engine_get_status)
    int64_t n_dropped;       // worker only: restore points taken back by the governor
    atomic_llong drafted, accepted;
    engine_request treq;
    atomic_int cancel;
    atomic_int ctx_used;
    atomic_llong prompt_processed;
    atomic_ullong draft_hash;
    // the slot (worker only): its tokens, the state key of the request that made it, the restore points (ascending, at most max_points)
    engine_token *slot;
    size_t n_slot, cap_slot;
    char slot_key[640];
    char reach_why[300];         // worker only: why the GPU's attention reach limits the answer, "" when the context does (model_context_reach); events point into it
    rpoint *pts;
    int n_pts, max_points;  // max_points: the budget in whole points
    int points_peak;        // the most point states that have been alive at once
    size_t point_bytes, budget_bytes;
    atomic_int pts_count;   // for the status: read from the loop thread
    gpu_sysfs_reader gpu_sysfs;
    char gpu_reasons_out[128];
    uint8_t *exp_tier;
    uint32_t *exp_routed, *exp_misses;
    size_t exp_cap;
    engine_token *bsuf[3];  // the token sequences that end a turn of the template (the profile's user, assistant and system suffix)
    int nbsuf[3], n_bsuf;
    int hw;                 // model_h_width, for drafting
    float *dlogits, *dh, *rows;
    int *dbatch;
    float *logits, *masked;
    sampler_scored *sbuf;
    unsigned char *allowed;
    // bounded thread-safe vision embedding cache (shared across tokenizer pool and worker)
    pthread_mutex_t vis_mu;
    uint64_t vis_tick;
    vis_slot vis_cache[VIS_CACHE_SLOTS];
};

static void logf_(const engine *e, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void activity(engine *e);
static void logf_(const engine *e, const char *fmt, ...) {
    if (!e->opt.log) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(e->opt.log, fmt, ap);
    va_end(ap);
    fputc('\n', e->opt.log);
    fflush(e->opt.log);
}

// ---- events

static void push(engine *e, qev *n) {
    pthread_mutex_lock(&e->qmu);
    if (e->qtail) e->qtail->next = n; else e->qhead = n;
    e->qtail = n;
    pthread_mutex_unlock(&e->qmu);
    const char b = 1;
    if (write(e->pipefd[1], &b, 1) < 0) logf_(e, "event pipe: %s", strerror(errno));
}

static void qev_free(qev *n) {
    if (!n) return;
    free(n->text);
    free(n->key);
    free(n->err_msg);
    free(n->tool_id);
    free(n->tool_name);
    free(n->tokens);
    free(n->slot);
    free(n->points);
    free(n);
}

static qev *mk(engine_event_type type) {
    qev *n = xcalloc(1, sizeof *n);
    n->ev.type = type;
    return n;
}

int engine_fd(const engine *e) { return e->pipefd[0]; }

int engine_next(engine *e, engine_event *ev) {
    qev_free(e->cur);
    e->cur = NULL;
    pthread_mutex_lock(&e->qmu);
    qev *n = e->qhead;
    if (n) {
        e->qhead = n->next;
        if (!e->qhead) e->qtail = NULL;
    }
    pthread_mutex_unlock(&e->qmu);
    if (!n) return 0;
    char b;
    if (read(e->pipefd[0], &b, 1) < 0) {}
    e->cur = n;
    *ev = n->ev;
    ev->text = n->text;
    ev->state_key = n->key;
    ev->error_message = n->err_msg;
    ev->tokens = n->tokens;
    ev->slot_tokens = n->slot;
    ev->points = n->points;
    return 1;
}

// ---- the settings of a request

static uint64_t fnv(uint64_t h, const char *s) {
    if (!s) return h * 0x100000001b3ull + 7;
    for (; *s; s++) h = (h ^ (uint8_t)*s) * 0x100000001b3ull;
    return (h ^ 0xff) * 0x100000001b3ull;
}

// the profile's pieces that rendering uses: everything but the sampling numbers (a flip of those never changes the state) and the thinking switch (it is in the tokens)
static uint64_t profile_identity(const settings *st) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (int k = PK_N_NUM; k < PK_N; k++) h = fnv(h, st->v[k].str);
    return h;
}

// The settings that this request is rendered with: the preset's, the thinking switch and the effort. The strings stay the engine's.
static int request_settings(const engine *e, const engine_request *r, settings *out, char *err, size_t errsz) {
    const settings *base = &e->preset_st[0];
    if (r->preset && *r->preset) {
        int found = 0;
        for (int i = 1; i < e->n_presets; i++)
            if (!strcmp(e->preset_names[i - 1], r->preset)) { base = &e->preset_st[i]; found = 1; }
        if (!found) { snprintf(err, errsz, "unknown preset '%s'", r->preset); return -1; }
    }
    *out = *base;
    if ((r->set & ENG_SET_STEER_SCALE) && r->steer_scale != 0.0 && !model_steer_loaded(e->o.m)) {
        snprintf(err, errsz, "steer_scale requires the server to be started with --steer");
        return -1;
    }
    if (r->enable_thinking >= 0) out->v[PK_THINK].num = r->enable_thinking ? 1 : 0;
    if (r->reasoning_effort && *r->reasoning_effort) {
        const char *eff = r->reasoning_effort;
        if (!strcmp(eff, "off")) out->v[PK_THINK].num = 0;
        else if (out->v[PK_EFFORT_LINE].str && settings_effort_valid(out, eff) && (!out->v[PK_EFFORT_OFF].str || strcmp(eff, out->v[PK_EFFORT_OFF].str))) {
            out->v[PK_EFFORT].str = (char *)eff; // valid for this call: the request lives until its event
            if (r->enable_thinking < 0) out->v[PK_THINK].num = 1;
        } // an unknown level is the engine's to ignore
    }
    return 0;
}

// ---- rendering a request into tokens (runs on the pool)

typedef struct {
    chat_message *msgs;
    chat_call **calls;       // per message
    char ***ks, ***vs;       // per message, per call: the argument names and values
    size_t *nk;              // per call counter is inside chat_call
    char **tools;
    size_t n_tools;
    char **owned;
    size_t n_owned, cap_owned;
} rbuild;

static char *own(rbuild *b, char *s) {
    if (b->n_owned == b->cap_owned) {
        b->cap_owned = b->cap_owned ? b->cap_owned * 2 : 32;
        b->owned = realloc(b->owned, b->cap_owned * sizeof *b->owned);
        if (!b->owned) die("out of memory");
    }
    b->owned[b->n_owned++] = s;
    return s;
}

static void rbuild_free(rbuild *b, size_t n_msgs) {
    for (size_t i = 0; i < n_msgs; i++) free((void *)b->msgs[i].calls);
    free(b->msgs);
    for (size_t i = 0; i < b->n_owned; i++) free(b->owned[i]);
    free(b->owned);
    free(b->tools);
}

// one tool call's arguments (a JSON object as text) as the strings the template writes
static int build_call(rbuild *b, const engine_tool_call *tc, chat_call *out, char *err, size_t errsz) {
    out->name = tc->name;
    out->n = 0;
    out->k = out->v = NULL;
    if (!tc->arguments || !*tc->arguments) return 0;
    yyjson_doc *doc = yyjson_read(tc->arguments, strlen(tc->arguments), 0);
    if (!doc || !yyjson_is_obj(yyjson_doc_get_root(doc))) {
        yyjson_doc_free(doc);
        snprintf(err, errsz, "the arguments of the tool call '%s' are not a JSON object", tc->name ? tc->name : "");
        return -1;
    }
    yyjson_val *root = yyjson_doc_get_root(doc);
    const size_t n = yyjson_obj_size(root);
    const char **k = xcalloc(n ? n : 1, sizeof *k), **v = xcalloc(n ? n : 1, sizeof *v);
    own(b, (char *)k);
    own(b, (char *)v);
    size_t idx, max, j = 0;
    yyjson_val *key, *val;
    yyjson_obj_foreach(root, idx, max, key, val) {
        k[j] = own(b, xstrdup(yyjson_get_str(key)));
        if (yyjson_is_str(val)) v[j] = own(b, xstrdup(yyjson_get_str(val)));
        else {
            char *t = yyjson_val_write(val, 0, NULL); // numbers, booleans, objects and arrays as JSON text
            v[j] = own(b, t ? t : xstrdup(""));
        }
        j++;
    }
    out->n = n;
    out->k = k;
    out->v = v;
    yyjson_doc_free(doc);
    return 0;
}

// The state key (engine.h): what is outside the tokens and changes the state. A turn recomputes it to check a resume against the slot's.
static float request_steer_scale(const engine *e, const engine_request *r) {
    return (r->set & ENG_SET_STEER_SCALE) ? (float)r->steer_scale : e->o.steer_scale;
}

static size_t request_n_images(const engine_request *r) {
    size_t n = 0;
    for (size_t i = 0; i < r->n_messages; i++) n += r->messages[i].n_images;
    return n;
}

static void request_images_digest(const engine_request *r, char out_hex[65]) {
    dl_sha256_ctx ctx;
    dl_sha256_init(&ctx);
    for (size_t i = 0; i < r->n_messages; i++) {
        const engine_message *m = &r->messages[i];
        for (size_t k = 0; k < m->n_images; k++) {
            uint64_t hdr[3] = {(uint64_t)i, (uint64_t)k, (uint64_t)m->images[k].offset};
            dl_sha256_update(&ctx, hdr, sizeof hdr);
            dl_sha256_update(&ctx, m->images[k].sha256_hex, strlen(m->images[k].sha256_hex));
        }
    }
    uint8_t digest[DL_SHA256_DIGEST_SIZE];
    dl_sha256_final(&ctx, digest);
    dl_sha256_to_hex(digest, out_hex);
}

static int vis_cache_find_locked(const engine *e, const char *sha256_hex) {
    for (int i = 0; i < VIS_CACHE_SLOTS; i++) {
        if (e->vis_cache[i].used && !strcmp(e->vis_cache[i].sha256_hex, sha256_hex))
            return i;
    }
    return -1;
}

static int vis_cache_evict_slot_locked(engine *e) {
    for (int i = 0; i < VIS_CACHE_SLOTS; i++) {
        if (!e->vis_cache[i].used) return i;
    }
    int best = -1;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < VIS_CACHE_SLOTS; i++) {
        if (e->vis_cache[i].refs == 0 && e->vis_cache[i].lru_tick < oldest) {
            oldest = e->vis_cache[i].lru_tick;
            best = i;
        }
    }
    if (best >= 0) {
        mmproj_img_emb_free(&e->vis_cache[best].emb);
        memset(&e->vis_cache[best], 0, sizeof e->vis_cache[best]);
    }
    return best;
}

static int vis_cache_meta(engine *e, const engine_image *img, int *n_tokens, int *grid_h, int *grid_w, int *n_embd,
                          char *err, size_t errsz) {
    if (!e->o.mmproj) {
        snprintf(err, errsz, "This server was started without a vision projector (--mmproj).");
        return -1;
    }
    pthread_mutex_lock(&e->vis_mu);
    int idx = vis_cache_find_locked(e, img->sha256_hex);
    if (idx >= 0) {
        e->vis_cache[idx].lru_tick = ++e->vis_tick;
        *n_tokens = e->vis_cache[idx].emb.n_tokens;
        *grid_h = e->vis_cache[idx].emb.grid_h;
        *grid_w = e->vis_cache[idx].emb.grid_w;
        *n_embd = e->vis_cache[idx].emb.n_embd;
        pthread_mutex_unlock(&e->vis_mu);
        return 0;
    }
    mmproj_img_emb emb;
    memset(&emb, 0, sizeof emb);
    if (mmproj_encode_bytes(e->o.mmproj, img->bytes, img->n_bytes, &emb, err, errsz) != 0) {
        pthread_mutex_unlock(&e->vis_mu);
        return -1;
    }
    *n_tokens = emb.n_tokens;
    *grid_h = emb.grid_h;
    *grid_w = emb.grid_w;
    *n_embd = emb.n_embd;
    int slot = vis_cache_evict_slot_locked(e);
    if (slot >= 0) {
        e->vis_cache[slot].used = 1;
        e->vis_cache[slot].refs = 0;
        e->vis_cache[slot].lru_tick = ++e->vis_tick;
        memcpy(e->vis_cache[slot].sha256_hex, img->sha256_hex, 65);
        e->vis_cache[slot].emb = emb;
    } else {
        mmproj_img_emb_free(&emb);
    }
    pthread_mutex_unlock(&e->vis_mu);
    return 0;
}

static int vis_cache_acquire(engine *e, const engine_image *img, mmproj_img_emb **out_emb, int *slot_idx,
                             char *err, size_t errsz) {
    if (!e->o.mmproj) {
        snprintf(err, errsz, "This server was started without a vision projector (--mmproj).");
        return -1;
    }
    pthread_mutex_lock(&e->vis_mu);
    int idx = vis_cache_find_locked(e, img->sha256_hex);
    if (idx >= 0) {
        e->vis_cache[idx].refs++;
        e->vis_cache[idx].lru_tick = ++e->vis_tick;
        *out_emb = &e->vis_cache[idx].emb;
        *slot_idx = idx;
        pthread_mutex_unlock(&e->vis_mu);
        return 0;
    }
    mmproj_img_emb emb;
    memset(&emb, 0, sizeof emb);
    if (mmproj_encode_bytes(e->o.mmproj, img->bytes, img->n_bytes, &emb, err, errsz) != 0) {
        pthread_mutex_unlock(&e->vis_mu);
        return -1;
    }
    int slot = vis_cache_evict_slot_locked(e);
    if (slot >= 0) {
        e->vis_cache[slot].used = 1;
        e->vis_cache[slot].refs = 1;
        e->vis_cache[slot].lru_tick = ++e->vis_tick;
        memcpy(e->vis_cache[slot].sha256_hex, img->sha256_hex, 65);
        e->vis_cache[slot].emb = emb;
        *out_emb = &e->vis_cache[slot].emb;
        *slot_idx = slot;
    } else {
        mmproj_img_emb *heap = xmalloc(sizeof *heap);
        *heap = emb;
        *out_emb = heap;
        *slot_idx = -1;
    }
    pthread_mutex_unlock(&e->vis_mu);
    return 0;
}

static void vis_cache_release(engine *e, int slot_idx, mmproj_img_emb *emb) {
    if (!emb) return;
    if (slot_idx >= 0) {
        pthread_mutex_lock(&e->vis_mu);
        if (e->vis_cache[slot_idx].refs > 0) e->vis_cache[slot_idx].refs--;
        pthread_mutex_unlock(&e->vis_mu);
    } else {
        mmproj_img_emb_free(emb);
        free(emb);
    }
}

static void state_key(const engine *e, const engine_request *r, char *key, size_t keysz) {
    const char *server_fp = lora_fingerprint(model_lora(e->o.m));
    const char *req_ad = r->adapters ? r->adapters : "";
    char ad_buf[256];
    if (server_fp[0] && req_ad[0]) snprintf(ad_buf, sizeof ad_buf, "%s+%s", server_fp, req_ad);
    else if (server_fp[0]) snprintf(ad_buf, sizeof ad_buf, "%s", server_fp);
    else snprintf(ad_buf, sizeof ad_buf, "%s", req_ad);
    const float sc = request_steer_scale(e, r);
    char steer_hex[65] = "";
    if (model_steer_loaded(e->o.m) && sc != 0.0f)
        model_steer_fingerprint_at(e->o.m, sc, steer_hex);
    char vis_part[160] = "";
    if (request_n_images(r) > 0) {
        char mm16[17] = "none";
        if (e->o.mmproj) {
            const char *full = mmproj_sha256_hex(e->o.mmproj);
            snprintf(mm16, sizeof mm16, "%.16s", full && *full ? full : "none");
        }
        const char *vdev = e->o.mmproj ? mmproj_device_name(e->o.mmproj) : "none";
        char ih[65];
        request_images_digest(r, ih);
        snprintf(vis_part, sizeof vis_part, ";mmproj=%s;vdev=%s;img_hashes=%s", mm16, vdev ? vdev : "none", ih);
    }
    snprintf(key, keysz, "sluice-real;model=%016llx;profile=%016llx;kv=cell%zu;dev=%s;adapters=%s%s%s%s", (unsigned long long)e->model_id, (unsigned long long)e->profile_id,
             model_kv_cell_bytes(e->o.m), e->cpu_only ? "cpu" : "gpu", ad_buf, steer_hex[0] ? ";steer=" : "", steer_hex, vis_part);
}

// the tokens of the request and its state key. 0, or -1 with err.
static int render_request(engine *e, const engine_request *r, engine_token **toks, int64_t *n_toks, char *key, size_t keysz, char *err, size_t errsz) {
    settings st;
    if (request_settings(e, r, &st, err, errsz)) return -1;
    const size_t n_imgs_total = request_n_images(r);
    int img_pad_tok = -1;
    int *img_ntok = NULL;
    if (n_imgs_total > 0) {
        if (!e->o.mmproj) {
            snprintf(err, errsz, "This server was started without a vision projector (--mmproj).");
            return -1;
        }
        const char *vs = st.v[PK_VISION_START].str, *ip = st.v[PK_IMAGE_PAD].str, *ve = st.v[PK_VISION_END].str;
        if (!vs || !ip || !ve) {
            snprintf(err, errsz, "This model profile does not define vision placeholder tokens.");
            return -1;
        }
        const int tv = tokenizer_lookup(e->o.tk, vs), te = tokenizer_lookup(e->o.tk, ve);
        img_pad_tok = tokenizer_lookup(e->o.tk, ip);
        if (tv < 0 || te < 0 || img_pad_tok < 0) {
            snprintf(err, errsz, "The model tokenizer is missing vision placeholder tokens.");
            return -1;
        }
        img_ntok = xcalloc(n_imgs_total, sizeof *img_ntok);
        size_t im = 0;
        for (size_t i = 0; i < r->n_messages; i++) {
            for (size_t k = 0; k < r->messages[i].n_images; k++) {
                int nt = 0, gh = 0, gw = 0, ne = 0;
                if (vis_cache_meta(e, &r->messages[i].images[k], &nt, &gh, &gw, &ne, err, errsz) != 0) {
                    free(img_ntok);
                    return -1;
                }
                if (ne != model_n_embd(e->o.m)) {
                    snprintf(err, errsz, "vision embedding dim %d does not match model n_embd %d", ne, model_n_embd(e->o.m));
                    free(img_ntok);
                    return -1;
                }
                img_ntok[im++] = nt;
            }
        }
    }
    rbuild b = {0};
    chat_conversation cv = {.n = r->n_messages, .prefill = r->prefill};
    b.msgs = xcalloc(r->n_messages ? r->n_messages : 1, sizeof *b.msgs);
    int rc = 0;
    for (size_t i = 0; i < r->n_messages && !rc; i++) {
        const engine_message *m = &r->messages[i];
        size_t *offs = NULL;
        if (m->n_images) {
            offs = xmalloc(m->n_images * sizeof *offs);
            for (size_t k = 0; k < m->n_images; k++) offs[k] = m->images[k].offset;
            own(&b, (char *)offs);
        }
        b.msgs[i] = (chat_message){.role = m->role, .content = m->content ? m->content : "", .reasoning = m->reasoning,
                                   .image_offsets = offs, .n_images = m->n_images};
        if (m->n_tool_calls) {
            chat_call *calls = xcalloc(m->n_tool_calls, sizeof *calls);
            b.msgs[i].calls = calls;
            b.msgs[i].n_calls = m->n_tool_calls;
            for (size_t k = 0; k < m->n_tool_calls && !rc; k++) rc = build_call(&b, &m->tool_calls[k], &calls[k], err, errsz);
        }
    }
    if (!rc && r->tools_json && *r->tools_json) {
        yyjson_doc *doc = yyjson_read(r->tools_json, strlen(r->tools_json), 0);
        yyjson_val *root = doc ? yyjson_doc_get_root(doc) : NULL;
        if (!root || !yyjson_is_arr(root)) {
            snprintf(err, errsz, "tools is not a JSON array");
            rc = -1;
        } else {
            b.tools = xcalloc(yyjson_arr_size(root) ? yyjson_arr_size(root) : 1, sizeof *b.tools);
            size_t idx, max;
            yyjson_val *it;
            yyjson_arr_foreach(root, idx, max, it) {
                char *t = yyjson_val_write(it, 0, NULL);
                b.tools[b.n_tools++] = own(&b, t ? t : xstrdup("{}"));
            }
        }
        yyjson_doc_free(doc);
    }
    if (!rc && r->tools_json && (r->tool_choice == ENG_TOOL_REQUIRED || r->tool_choice == ENG_TOOL_NAMED)) {
        cv.force_call = 1;
        cv.force_name = r->tool_choice == ENG_TOOL_NAMED ? r->tool_name : NULL;
    }
    char *text = NULL;
    if (!rc) {
        cv.msgs = b.msgs;
        cv.tools = (const char *const *)b.tools;
        cv.n_tools = b.n_tools;
        text = chat_render_messages(&st, &cv, err, errsz);
        if (!text) rc = -1;
    }
    rbuild_free(&b, r->n_messages);
    if (rc) { free(img_ntok); return -1; }
    int n = 0;
    int *ids = tokenizer_encode(e->o.tk, text, strlen(text), &n);
    free(text);
    if (n_imgs_total > 0) {
        size_t total_n = 0, seen = 0;
        for (int i = 0; i < n; i++) {
            if (ids[i] == img_pad_tok) {
                if (seen >= n_imgs_total) {
                    snprintf(err, errsz, "prompt contains unexpected image placeholder token");
                    free(ids); free(img_ntok);
                    return -1;
                }
                total_n += (size_t)img_ntok[seen++];
            } else total_n++;
        }
        if (seen != n_imgs_total) {
            snprintf(err, errsz, "expected %zu image placeholder token(s), found %zu", n_imgs_total, seen);
            free(ids); free(img_ntok);
            return -1;
        }
        int *exp_ids = xmalloc(total_n * sizeof *exp_ids);
        size_t w = 0, cur = 0;
        for (int i = 0; i < n; i++) {
            if (ids[i] == img_pad_tok) {
                for (int t = 0; t < img_ntok[cur]; t++) exp_ids[w++] = img_pad_tok;
                cur++;
            } else exp_ids[w++] = ids[i];
        }
        free(ids);
        free(img_ntok);
        ids = exp_ids;
        n = (int)total_n;
    }
    *toks = (engine_token *)ids; // int and int32_t are the same type here
    *n_toks = n;
    state_key(e, r, key, keysz);
    return 0;
}

static void answer_job(engine *e, const job *j, int worker_thread) {
    engine_token *toks = NULL;
    int64_t n = 0;
    char key[640], err[300];
    const int rc = render_request(e, j->r, &toks, &n, key, sizeof key, err, sizeof err);
    qev *q = mk(j->count ? ENG_COUNT : ENG_TOKENS);
    q->ev.count_id = j->id;
    if (rc) {
        q->ev.n_tokens = -1;
        q->ev.prompt_tokens = -1;
        q->ev.error_status = 400;
        q->ev.error_type = "invalid_request_error";
        q->err_msg = xstrdup(err);
    } else if (j->count) {
        q->ev.prompt_tokens = n;
        free(toks);
    } else {
        q->ev.n_tokens = n;
        q->tokens = toks;
        q->key = xstrdup(key);
    }
    const pthread_t me = pthread_self();
    pthread_mutex_lock(&e->qmu);
    e->info.jobs++;
    if (worker_thread || pthread_equal(me, e->worker)) e->info.on_worker++;
    if (pthread_equal(me, j->caller)) e->info.on_caller++;
    int seen = 0;
    for (int i = 0; i < e->n_pool_seen; i++) seen |= pthread_equal(e->pool_seen[i], me) != 0;
    if (!seen && e->n_pool_seen < MAX_POOL) e->pool_seen[e->n_pool_seen++] = me;
    e->info.pool_threads_seen = e->n_pool_seen;
    pthread_mutex_unlock(&e->qmu);
    push(e, q);
}

static void *pool_main(void *arg) {
    engine *e = arg;
    for (;;) {
        pthread_mutex_lock(&e->jmu);
        while (!e->jhead && !e->stopping) pthread_cond_wait(&e->jcv, &e->jmu);
        job *j = e->jhead;
        if (!j) { pthread_mutex_unlock(&e->jmu); return NULL; }
        e->jhead = j->next;
        if (!e->jhead) e->jtail = NULL;
        pthread_mutex_unlock(&e->jmu);
        answer_job(e, j, 0);
        free(j);
    }
}

static int submit(engine *e, const engine_request *r, uint64_t id, int count) {
    if (!r || !r->messages || !r->n_messages) return -1;
    job *j = xcalloc(1, sizeof *j);
    j->r = r;
    j->id = id;
    j->count = count;
    j->caller = pthread_self();
    pthread_mutex_lock(&e->jmu);
    if (e->jtail) e->jtail->next = j; else e->jhead = j;
    e->jtail = j;
    pthread_cond_signal(&e->jcv);
    pthread_mutex_unlock(&e->jmu);
    return 0;
}

int engine_count(engine *e, const engine_request *r, uint64_t id) { return submit(e, r, id, 1); }
int engine_tokenize(engine *e, const engine_request *r, uint64_t id) {
    activity(e); // a chat request is here: a cache that was given back starts to come back while the request is tokenized and queued
    return submit(e, r, id, 0);
}
engine_trim engine_trim_kind(const engine *e) { (void)e; return ENG_TRIM_POINTS; } // model_state_save/load restore every per-sequence state of both architectures, on the CPU and on the GPU path, which keeps that state in the same host memory (docs/dev/model.md)

size_t engine_real_point_bytes(engine *e) { return e->point_bytes; }

void engine_real_mem_report(engine *e, char *buf, size_t cap) {
    pthread_mutex_lock(&e->model_mu);
    const size_t used = (size_t)atomic_load(&e->pts_count) * e->point_bytes;
    model_mem_report(e->o.m, "restore points", used, buf, cap);
    const size_t o = strlen(buf);
    snprintf(buf + o, cap - o, "restore points %zu of at most %d (%.1f MiB of a budget of %.1f MiB, %zu bytes each)\n", (size_t)atomic_load(&e->pts_count), e->max_points, (double)used / (1 << 20), (double)e->budget_bytes / (1 << 20), e->point_bytes);
    const size_t o2 = strlen(buf);
    pthread_mutex_lock(&e->smu);
    const char *last = e->pub.n_ev ? e->pub.ev[e->pub.n_ev - 1].kind : "none";
    if (e->has_gov)
        snprintf(buf + o2, cap - o2, "governor on: target %.1f MiB, expert cache %.1f MiB of a budget of %.1f MiB (at least %.1f), %lld shrinks, %lld grows, %lld restore points dropped, last action: %s\n",
                 (double)e->gov.g.target / (1 << 20), (double)e->pub.cache_size / (1 << 20), (double)e->pub.cache_target / (1 << 20), (double)e->gov.min_cache / (1 << 20), (long long)e->pub.shrinks, (long long)e->pub.grows,
                 (long long)e->pub.dropped, last);
    else
        snprintf(buf + o2, cap - o2, "governor off: expert cache %.1f MiB of a fixed %.1f MiB, last action: %s\n", (double)e->pub.cache_size / (1 << 20), (double)e->pub.cache_target / (1 << 20), last);
    pthread_mutex_unlock(&e->smu);
    pthread_mutex_unlock(&e->model_mu);
}

void engine_real_info_get(engine *e, engine_real_info *i) {
    pthread_mutex_lock(&e->qmu);
    *i = e->info;
    pthread_mutex_unlock(&e->qmu);
    i->prompt_processed = atomic_load(&e->prompt_processed);
    i->draft_hash = atomic_load(&e->draft_hash);
    i->points_peak = e->points_peak; // read between turns (test only)
    i->on_gpu = model_on_gpu(e->o.m); // fixed at load
}

// ---- a turn (the worker)

static void sleep_ms(int ms) {
    if (ms > 0) usleep((useconds_t)ms * 1000);
}

static void slot_set(engine *e, const engine_token *t, size_t n) {
    if (n > e->cap_slot) { e->cap_slot = n * 2; e->slot = realloc(e->slot, e->cap_slot * sizeof *e->slot); if (!e->slot) die("out of memory"); }
    if (n) memcpy(e->slot, t, n * sizeof *t);
    e->n_slot = n;
}
static void slot_add(engine *e, engine_token t) {
    if (e->n_slot == e->cap_slot) { e->cap_slot = e->cap_slot ? e->cap_slot * 2 : 256; e->slot = realloc(e->slot, e->cap_slot * sizeof *e->slot); if (!e->slot) die("out of memory"); }
    e->slot[e->n_slot++] = t;
}

// ---- the restore points (worker only). A point is the recurrent, conv and draft state after `pos` tokens of the slot (model_state_save); the KV cells are not copied: the point stays
// valid while the cells below `pos` hold its tokens, which model_state_load checks. At most max_points: the FIRST point (the end of the system turn, which a new session of the same
// client reuses) stays and the oldest of the others goes. Points lie at every turn end of a processed prompt and at its end, the start of the answer.

static void points_clear(engine *e) {
    for (int i = 0; i < e->n_pts; i++) model_state_free(e->pts[i].st);
    e->n_pts = 0;
    atomic_store(&e->pts_count, 0);
}

static void points_drop_above(engine *e, size_t pos) {
    while (e->n_pts && e->pts[e->n_pts - 1].pos > pos) model_state_free(e->pts[--e->n_pts].st);
    atomic_store(&e->pts_count, e->n_pts);
}

static void point_add(engine *e, size_t pos) {
    if (e->max_points < 1) return; // a budget that holds no point: no points
    for (int i = 0; i < e->n_pts; i++) if (e->pts[i].pos == pos) return;
    if (e->n_pts >= e->max_points) { // full: the oldest of the points after the first goes BEFORE the new one is allocated, so the budget is never exceeded
        if (e->n_pts < 2) return;    // room for one point only, and the first stays
        model_state_free(e->pts[1].st);
        memmove(&e->pts[1], &e->pts[2], (size_t)(e->n_pts - 2) * sizeof e->pts[0]);
        e->n_pts--;
    }
    rpoint p = {.pos = pos, .st = model_state_new(e->o.m)};
    if (e->n_pts + 1 > e->points_peak) e->points_peak = e->n_pts + 1; // the states alive at this moment
    model_state_save(e->o.m, p.st);
    e->pts[e->n_pts++] = p; // positions only grow within a slot: the points above a restored one are dropped before processing goes on
    atomic_store(&e->pts_count, e->n_pts);
}

// where the turns of the template end in the tokens: after each token sequence of the profile's user, assistant and system suffix. Ascending, without repeats. Returns the count.
static size_t find_boundaries(const engine *e, const engine_token *t, size_t n, size_t *out) {
    size_t k = 0;
    for (size_t i = 0; i < n; i++)
        for (int s = 0; s < e->n_bsuf; s++) {
            const size_t L = (size_t)e->nbsuf[s];
            if (L && i + L <= n && !memcmp(t + i, e->bsuf[s], L * sizeof *t)) {
                const size_t b = i + L;
                if (!k || out[k - 1] < b) out[k++] = b;
                else if (out[k - 1] > b) { size_t j = k; while (j && out[j - 1] > b) j--; if (!j || out[j - 1] != b) { memmove(&out[j + 1], &out[j], (k - j) * sizeof *out); out[j] = b; k++; } }
            }
        }
    return k;
}

// N1, the hint of the n-gram read-ahead: the length of the batch that the prefill loop of run_turn decodes after the one that ends at `at` (it starts at `at`), 0 when the prompt ends there.
// The loop's own rule: a batch ends at the segment's end (the next turn boundary bs[bi], or n) or after n_ubatch tokens; at a segment's end the loop saves a point and moves bi past it.
static size_t prefill_next(const size_t *bs, size_t nb, size_t bi, size_t seg_end, size_t at, size_t n, size_t n_ubatch) {
    size_t s = seg_end;
    while (at >= s) {
        if (at >= n) return 0;
        if (bi < nb && bs[bi] == s) bi++;
        s = bi < nb && bs[bi] < n ? bs[bi] : n;
    }
    return s - at < n_ubatch ? s - at : n_ubatch;
}

static void report(engine *e, qev *q) {
    q->ev.n_slot_tokens = (int64_t)e->n_slot;
    if (e->n_slot) { q->slot = xmalloc(e->n_slot * sizeof *q->slot); memcpy(q->slot, e->slot, e->n_slot * sizeof *q->slot); }
    if (e->n_pts) {
        q->points = xmalloc((size_t)e->n_pts * sizeof *q->points);
        for (int i = 0; i < e->n_pts; i++) q->points[i] = e->pts[i].pos;
    }
    q->ev.n_points = (size_t)e->n_pts;
}

// The turn is over once its last event is pushed: a caller that takes that event and starts the next turn at once (the server core does) must not be refused, so `running` is
// cleared first, under the lock that engine_start takes. The worker does nothing with the model after the last event.
static void turn_over(engine *e) {
    pthread_mutex_lock(&e->wmu);
    e->running = 0;
    pthread_mutex_unlock(&e->wmu);
}

static void publish(engine *e, const char *kind);
static void last_event(engine *e, engine_event_type type, engine_finish finish, int64_t prompt, int64_t cached, int64_t completion, const char *stop_seq, const char *detail) {
    if (e->has_gov) mem_gov_tick_now(&e->gov); // what the turn saved is counted, and the report has the points that are left
    publish(e, NULL); // before the event: whoever reads the status after the answer sees this turn's
    qev *q = mk(type);
    q->ev.finish = finish;
    q->ev.finish_detail = detail; // points into the engine, which outlives the event
    q->ev.prompt_tokens = prompt;
    q->ev.cached_tokens = cached;
    q->ev.completion_tokens = completion;
    if (stop_seq) { q->text = xstrdup(stop_seq); q->ev.stop_sequence = q->text; }
    report(e, q);
    turn_over(e);
    push(e, q);
}

static void error_event(engine *e, int status, const char *type, const char *msg, int64_t prompt) {
    qev *q = mk(ENG_ERROR);
    q->ev.error_status = status;
    q->ev.error_type = type;
    q->err_msg = xstrdup(msg);
    q->ev.prompt_tokens = prompt;
    report(e, q); // an error leaves the slot as it was: the last consistent state
    turn_over(e);
    push(e, q);
}

static void piece_event(engine *e, engine_event_type type, const char *s, size_t n) {
    if (!n) return;
    qev *q = mk(type);
    q->text = xmalloc(n + 1);
    memcpy(q->text, s, n);
    q->text[n] = 0;
    push(e, q);
}

// ---- the answer
//
// The bytes of the tokens are cleaned to UTF-8 (an invalid sequence becomes U+FFFD, a NUL too), then split: the thinking, up to the profile's thinking close, and the content. The content
// passes the stop strings (what may begin one is held back) and, with tools, the profile's call parser: the text of a call never goes out as content, the call goes out when it closes.

typedef struct {
    engine *e;
    const engine_request *r;
    int in_think;
    unsigned char carry[4]; // the start of a character that the next token finishes
    size_t ncarry;
    char *all;              // lead (the forced opener and the prefill, which the client does not get back) and then the content
    size_t n, cap, lead, fed, sent; // fed: what the parser has; sent: what has gone out (or is a call's)
    tool_parser *tp;        // NULL: no tools
    yyjson_doc *tools;      // the request's tools, for the types of the arguments
    int ci, n_calls;        // the next call of the parser to look at; the calls sent
    int done;               // one_tool_call: the first call closed, the answer ends here
    const char *stop_hit;
} gen;

static void gen_bytes(gen *g, const char *s, size_t n) {
    if (g->n + n + 1 > g->cap) {
        g->cap = (g->n + n + 1) * 2;
        g->all = realloc(g->all, g->cap);
        if (!g->all) die("out of memory");
    }
    memcpy(g->all + g->n, s, n);
    g->n += n;
    g->all[g->n] = 0;
}

// the schema type of a parameter of a function of the request's tools, or NULL
static const char *param_type(yyjson_doc *tools, const char *fn, const char *param) {
    yyjson_val *root = tools ? yyjson_doc_get_root(tools) : NULL, *it;
    size_t idx, max;
    yyjson_arr_foreach(root, idx, max, it) {
        yyjson_val *f = yyjson_obj_get(it, "function");
        const char *name = yyjson_get_str(yyjson_obj_get(f, "name"));
        if (name && !strcmp(name, fn)) return yyjson_get_str(yyjson_obj_get(yyjson_obj_get(yyjson_obj_get(yyjson_obj_get(f, "parameters"), "properties"), param), "type"));
    }
    return NULL;
}

// the arguments of a parsed call as a JSON object: a parameter whose schema type is not "string" is the JSON that its text spells, when the text spells a value of that type; else a string
static char *call_arguments(const gen *g, const tool_call *c) {
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    yyjson_mut_val *obj = yyjson_mut_obj(d);
    yyjson_mut_doc_set_root(d, obj);
    for (int i = 0; i < c->n; i++) {
        const char *type = param_type(g->tools, c->name, c->k[i]);
        yyjson_mut_val *v = NULL;
        if (type && strcmp(type, "string")) {
            yyjson_doc *x = yyjson_read(c->v[i], strlen(c->v[i]), 0);
            yyjson_val *r = x ? yyjson_doc_get_root(x) : NULL;
            const int fits = r && (!strcmp(type, "integer") ? yyjson_is_int(r) : !strcmp(type, "number") ? yyjson_is_num(r) : !strcmp(type, "boolean") ? yyjson_is_bool(r)
                                   : !strcmp(type, "object") ? yyjson_is_obj(r) : !strcmp(type, "array") ? yyjson_is_arr(r) : !strcmp(type, "null") ? yyjson_is_null(r) : 0);
            if (fits) v = yyjson_val_mut_copy(d, r);
            yyjson_doc_free(x);
        }
        yyjson_mut_obj_add(obj, yyjson_mut_strcpy(d, c->k[i]), v ? v : yyjson_mut_strcpy(d, c->v[i]));
    }
    char *s = yyjson_mut_write(d, 0, NULL);
    yyjson_mut_doc_free(d);
    return s ? s : xstrdup("{}");
}

static void call_event(gen *g, const tool_call *c) {
    char id[64];
    snprintf(id, sizeof id, "call_%llu_%d", (unsigned long long)g->e->n_turns, g->n_calls);
    qev *q = mk(ENG_TOOL_CALL);
    q->text = call_arguments(g, c);
    q->tool_id = xstrdup(id);
    q->tool_name = xstrdup(c->name);
    q->ev.tool_id = q->tool_id;
    q->ev.tool_name = q->tool_name;
    q->ev.tool_index = g->n_calls++;
    q->ev.text = q->text;
    push(g->e, q);
}

static int is_space(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }

// content up to `to`, without the white space at its end if `trim` (the white space before a call belongs to the template's rendering of the call)
static void send_content(gen *g, size_t to, int trim) {
    while (trim && to > g->sent && is_space(g->all[to - 1])) to--;
    if (to <= g->sent) return;
    piece_event(g->e, ENG_CONTENT, g->all + g->sent, to - g->sent);
    g->sent = to;
}

// Sends what of the content can go out. final: the answer has ended.
static void gen_advance(gen *g, int final) {
    size_t limit = g->n;
    for (size_t s = 0; s < g->r->n_stop && g->n > g->lead; s++) {
        const char *f = *g->r->stop[s] ? strstr(g->all + g->lead, g->r->stop[s]) : NULL;
        if (f && (size_t)(f - g->all) <= limit) { limit = (size_t)(f - g->all); g->stop_hit = g->r->stop[s]; }
    }
    if (g->stop_hit) final = 1;
    else if (!final) { // what may be the start of a stop string waits
        size_t hold = 0;
        for (size_t s = 0; s < g->r->n_stop; s++) {
            size_t k = strlen(g->r->stop[s]);
            if (k) k--;
            if (k > g->n - g->lead) k = g->n - g->lead;
            while (k > hold && memcmp(g->all + g->n - k, g->r->stop[s], k)) k--;
            if (k > hold) hold = k;
        }
        limit = g->n - hold;
    }
    if (!g->tp) { send_content(g, limit, 0); return; }
    if (limit > g->fed) { tool_parser_feed(g->tp, g->all + g->fed, limit - g->fed); g->fed = limit; }
    if (final) tool_parser_finish(g->tp);
    for (; g->ci < tool_parser_count(g->tp) && !g->done; g->ci++) {
        const tool_call *c = tool_parser_call(g->tp, g->ci);
        if (c->error) continue; // a malformed or unfinished call is text: it goes out as content below
        send_content(g, c->start, 1);
        call_event(g, c);
        g->sent = c->end;
        if (g->r->one_tool_call) g->done = 1;
    }
    if (g->done) { g->sent = g->n; return; }
    size_t to = final ? limit : tool_parser_safe(g->tp);
    if (to > limit) to = limit;
    send_content(g, to, !final || g->n_calls > 0);
}

// cleaned UTF-8 of one more byte of the model's output into out; returns the bytes written (at most 10: a broken character and what follows it)
static size_t utf8_push(gen *g, unsigned char c, char *out) {
    size_t w = 0;
    if (g->ncarry) {
        const unsigned char lead = g->carry[0];
        unsigned char lo = 0x80, hi = 0xBF;
        if (g->ncarry == 1) { lo = lead == 0xE0 ? 0xA0 : lead == 0xF0 ? 0x90 : 0x80; hi = lead == 0xED ? 0x9F : lead == 0xF4 ? 0x8F : 0xBF; }
        if (c >= lo && c <= hi) {
            g->carry[g->ncarry++] = c;
            const size_t need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : 2;
            if (g->ncarry < need) return 0;
            memcpy(out, g->carry, need);
            g->ncarry = 0;
            return need;
        }
        memcpy(out, "\xEF\xBF\xBD", 3); // the broken character; the byte that broke it starts anew
        w = 3;
        g->ncarry = 0;
    }
    if (c && c < 0x80) out[w++] = (char)c;
    else if (c >= 0xC2 && c <= 0xF4) g->carry[g->ncarry++] = c;
    else { memcpy(out + w, "\xEF\xBF\xBD", 3); w += 3; }
    return w;
}

static void gen_text(gen *g, const char *s, size_t n) {
    if (!n) return;
    if (g->in_think) piece_event(g->e, ENG_REASONING, s, n);
    else { gen_bytes(g, s, n); gen_advance(g, 0); }
}

// a character cut off at the end of a part (the thinking, the answer) is one U+FFFD
static void gen_flush(gen *g) {
    if (!g->ncarry) return;
    g->ncarry = 0;
    gen_text(g, "\xEF\xBF\xBD", 3);
}

// Sends the text of one generated token as reasoning, content or a call. Returns 1 when a stop string ends the answer here: the token must then not stay in the state.
static int gen_piece(gen *g, int tok) {
    engine *e = g->e;
    if (g->in_think && tok == e->think_close) { gen_flush(g); g->in_think = 0; return 0; } // the tag closes the thinking: it is in neither part
    char piece[512], clean[2048];
    const size_t w = tokenizer_decode(e->o.tk, tok, piece, sizeof piece);
    size_t n = 0;
    for (size_t i = 0; i < w && n + 10 < sizeof clean; i++) n += utf8_push(g, (unsigned char)piece[i], clean + n);
    gen_text(g, clean, n);
    return g->stop_hit != NULL;
}

// the answer has ended: what was held back goes out
static void gen_end(gen *g) {
    if (!g->stop_hit) gen_flush(g);
    if (!g->in_think) gen_advance(g, 1);
}

// valid UTF-8 (no overlong form, no surrogate, nothing above U+10FFFF)
static int utf8_valid(const char *s, size_t n) {
    for (size_t i = 0; i < n;) {
        const unsigned char c = (unsigned char)s[i];
        const size_t l = c < 0x80 ? 1 : c >= 0xC2 && c <= 0xDF ? 2 : (c & 0xF0) == 0xE0 ? 3 : c >= 0xF0 && c <= 0xF4 ? 4 : 0;
        if (!l || i + l > n) return 0;
        for (size_t k = 1; k < l; k++) if (((unsigned char)s[i + k] & 0xC0) != 0x80) return 0;
        const unsigned char d = l > 1 ? (unsigned char)s[i + 1] : 0;
        if ((c == 0xE0 && d < 0xA0) || (c == 0xED && d > 0x9F) || (c == 0xF0 && d < 0x90) || (c == 0xF4 && d > 0x8F)) return 0;
        i += l;
    }
    return 1;
}

// The test reply as tokens. Text that is UTF-8 is tokenized as the tokenizer does it (the tokens a model that wrote it would have written); other bytes, which the tokenizer would
// replace, become one token per byte (the thinking close and the tool call tags stay their special token), so the engine sees the very bytes of the file.
static int *script_tokens(const engine *e, const settings *st, const char *t, size_t n, int *n_out) {
    if (n && utf8_valid(t, n)) return tokenizer_encode(e->o.tk, t, n, n_out);
    const int nv = model_n_vocab(e->o.m);
    int byte_tok[256];
    for (int b = 0; b < 256; b++) byte_tok[b] = -1;
    for (int i = 0; i < nv; i++) {
        char p[16];
        if (tokenizer_decode(e->o.tk, i, p, sizeof p) == 1 && byte_tok[(unsigned char)p[0]] < 0) byte_tok[(unsigned char)p[0]] = i;
    }
    const char *tag[4] = {st->v[PK_THINK_CLOSE].str, st->v[PK_TOOL_CALL_OPEN].str, st->v[PK_TOOL_CALL_CLOSE].str, st->v[PK_TOOL_ARGS_OPEN].str};
    int *out = xmalloc((n + 1) * sizeof *out), m = 0;
    for (size_t i = 0; i < n;) {
        int id = -1;
        size_t len = 1;
        for (int k = 0; k < 4 && id < 0; k++) {
            const size_t l = tag[k] ? strlen(tag[k]) : 0;
            if (l && l <= n - i && !memcmp(t + i, tag[k], l) && (id = tokenizer_lookup(e->o.tk, tag[k])) >= 0) len = l;
        }
        if (id < 0) id = byte_tok[(unsigned char)t[i]];
        if (id < 0) die("test reply: the vocabulary has no token for the byte 0x%02x", (unsigned char)t[i]);
        out[m++] = id;
        i += len;
    }
    *n_out = m;
    return out;
}

// the token of the logits (or of the test reply); the test option keeps random weights to printable ASCII (and, while thinking, the tag that closes it)
static int sample_tok(engine *e, sampler *smp, const float *logits, int in_think, int64_t at) {
    if (e->script) return at < e->n_script ? e->script[at] : e->eog_tok;
    const int nv = model_n_vocab(e->o.m);
    if (!e->opt.test_ascii_only) return sampler_sample(smp, logits, nv, e->sbuf);
    for (int i = 0; i < nv; i++) e->masked[i] = e->allowed[i] || (in_think && i == e->think_close) ? logits[i] : -1e30f;
    return sampler_sample(smp, e->masked, nv, e->sbuf);
}

static void publish_prompt_speed(engine *e, size_t computed, double prompt_s) {
    if (computed == 0 || prompt_s <= 0) return;
    pthread_mutex_lock(&e->smu);
    e->pub.prompt_last = (double)computed / prompt_s;
    pthread_mutex_unlock(&e->smu);
}

static void publish_gen_start(engine *e, double t_gen) {
    pthread_mutex_lock(&e->smu);
    e->pub.gen_live_active = 1;
    e->pub.gen_t0 = t_gen;
    e->pub.gen_live_n = 0;
    pthread_mutex_unlock(&e->smu);
}

static void publish_gen_progress(engine *e, int64_t n_gen) {
    pthread_mutex_lock(&e->smu);
    e->pub.gen_live_n = n_gen;
    pthread_mutex_unlock(&e->smu);
}

static void publish_gen_end(engine *e, int64_t n_gen, double gen_s) {
    pthread_mutex_lock(&e->smu);
    e->pub.gen_live_active = 0;
    e->pub.gen_live_n = 0;
    if (n_gen > 0 && gen_s > 0) e->pub.gen_last = (double)n_gen / gen_s;
    pthread_mutex_unlock(&e->smu);
}

static engine_finish generate(engine *e, gen *g, sampler *smp, int64_t limit, int n_suf, int allow_draft, int64_t *n_gen) {
    model *m = e->o.m;
    char unused[300];
    const int n_ctx = model_context_reach(m, unused, sizeof unused), nv = model_n_vocab(m); // the GPU's reach where that is smaller than the context
    engine_finish fin = ENG_FINISH_LENGTH;
    if (!allow_draft || e->o.draft_max <= 0) {
        for (;;) {
            if (atomic_load(&e->cancel)) { fin = ENG_FINISH_CANCELLED; break; }
            if (*n_gen >= limit) { fin = ENG_FINISH_LENGTH; break; }
            if (model_n_past(m) + n_suf >= n_ctx) { fin = ENG_FINISH_LENGTH; break; }
            if (g->done) { fin = ENG_FINISH_STOP; break; }
            const int tok = sample_tok(e, smp, e->logits, g->in_think, *n_gen);
            if (tokenizer_is_eog(e->o.tk, tok)) { fin = ENG_FINISH_STOP; break; }
            sampler_accept(smp, tok);
            if (gen_piece(g, tok)) { fin = ENG_FINISH_STOP; break; }
            (*n_gen)++;
            publish_gen_progress(e, *n_gen);
            slot_add(e, tok);
            model_decode(m, &tok, 1, e->logits);
            atomic_store(&e->ctx_used, model_n_past(m));
            sleep_ms(e->opt.test_delay_ms);
        }
        return fin;
    }
    // drafting (chat.c's loop): the head proposes up to draft_max tokens, one verify batch decodes them, the first token that the sampler does not agree with ends the batch and the rest is
    // rolled back; the head catches up on what was accepted. The state after every round is the tokens that were kept.
    const int D = e->hw, nmax = e->o.draft_max;
    int tok = sample_tok(e, smp, e->logits, g->in_think, 0);
    for (;;) {
        if (atomic_load(&e->cancel)) { fin = ENG_FINISH_CANCELLED; break; }
        if (*n_gen >= limit) { fin = ENG_FINISH_LENGTH; break; }
        if (model_n_past(m) + n_suf >= n_ctx) { fin = ENG_FINISH_LENGTH; break; }
        if (tokenizer_is_eog(e->o.tk, tok)) { fin = ENG_FINISH_STOP; break; }
        sampler_accept(smp, tok);
        if (gen_piece(g, tok)) { fin = ENG_FINISH_STOP; break; }
        (*n_gen)++;
        publish_gen_progress(e, *n_gen);
        if (*n_gen >= limit || g->done) { // the emitted token still goes into the state
            slot_add(e, tok);
            model_decode(m, &tok, 1, e->logits);
            atomic_store(&e->ctx_used, model_n_past(m));
            fin = g->done ? ENG_FINISH_STOP : ENG_FINISH_LENGTH;
            break;
        }
        int room = n_ctx - n_suf - model_n_past(m) - 1, lim = nmax < room ? nmax : room;
        const int64_t want = limit - *n_gen - 1; // 64 bits: without max_tokens the limit is INT64_MAX
        if (want < lim) lim = (int)want;
        if (lim < 0) lim = 0;
        int n_draft = 0;
        e->dbatch[0] = tok;
        memcpy(e->dh, model_mtp_pending_h(m), (size_t)D * 4);
        while (n_draft < lim) {
            model_mtp_step(m, e->dbatch[n_draft], e->dh, e->dlogits, e->dh);
            float pv;
            e->dbatch[++n_draft] = sampler_draft(e->dlogits, nv, &pv);
            // test only: with a scripted reply the head "guesses" the script, except every third guess (a random head would never be right, and the accepting side of the loop would never run)
            if (e->script && n_draft % 3) e->dbatch[n_draft] = sample_tok(e, smp, e->logits, 0, *n_gen - 1 + n_draft);
            atomic_store(&e->draft_hash, (atomic_load(&e->draft_hash) ^ (unsigned long long)(e->dbatch[n_draft] + 1)) * 0x100000001b3ull);
        }
        model_mtp_rewind(m);
        model_decode_rows(m, e->dbatch, n_draft + 1, n_draft + 1, n_draft);
        memcpy(e->rows, model_mtp_pending_h(m), (size_t)D * 4);
        int rr = 0, next = 0, ended = 0, closed = 0;
        for (;; rr++) {
            model_row_logits(m, rr, e->logits);
            memcpy(e->rows + (size_t)(rr + 1) * (size_t)D, model_row_h(m, rr), (size_t)D * 4);
            next = sample_tok(e, smp, e->logits, g->in_think, *n_gen);
            if (rr == n_draft || next != e->dbatch[rr + 1]) break;
            if (tokenizer_is_eog(e->o.tk, next)) { ended = 1; fin = ENG_FINISH_STOP; break; }
            sampler_accept(smp, next);
            if (gen_piece(g, next)) { ended = 1; fin = ENG_FINISH_STOP; break; }
            (*n_gen)++;
            publish_gen_progress(e, *n_gen);
            if (g->done) { ended = closed = 1; fin = ENG_FINISH_STOP; break; }
        }
        atomic_fetch_add(&e->drafted, n_draft);
        atomic_fetch_add(&e->accepted, rr < n_draft ? rr : n_draft);
        if (rr < n_draft) model_rollback(m, n_draft - rr);
        model_mtp_catchup(m, e->dbatch, e->rows, rr + 1, e->rows + (size_t)(rr + 1) * (size_t)D);
        for (int i = 0; i <= rr; i++) slot_add(e, e->dbatch[i]);
        if (closed) { slot_add(e, next); model_decode(m, &next, 1, e->logits); } // the token that closed the call stays
        atomic_store(&e->ctx_used, model_n_past(m));
        sleep_ms(e->opt.test_delay_ms);
        if (ended) break;
        tok = next;
    }
    return fin;
}

// The line about a turn: the prompt tokens that were computed (not the reused ones), the generated tokens and the speed of each phase; a phase without tokens or measured time has no speed.
// One write for the whole line, so that no other thread's message lands inside it.
static void log_speeds(const engine *e, engine_finish fin, size_t computed, double prompt_s, size_t cached, int64_t n_gen, double gen_s) {
    if (!e->opt.log) return;
    char prompt_speed[64] = "", gen_speed[64] = "", line[512];
    if (computed > 0 && prompt_s > 0) snprintf(prompt_speed, sizeof prompt_speed, ", %.2f tok/s", (double)computed / prompt_s);
    if (n_gen > 0 && gen_s > 0) snprintf(gen_speed, sizeof gen_speed, ", %.2f tok/s", (double)n_gen / gen_s);
    snprintf(line, sizeof line, "request %s: prompt %zu tokens in %.2f s%s (%zu reused); generated %lld tokens in %.2f s%s\n", fin == ENG_FINISH_CANCELLED ? "cancelled" : "done",
             computed, prompt_s, prompt_speed, cached, (long long)n_gen, gen_s, gen_speed);
    fputs(line, e->opt.log);
    fflush(e->opt.log);
}

static void run_turn(engine *e, const engine_request *r) {
    model *m = e->o.m;
    tokenizer *tk = e->o.tk;
    char err[300], why[300];
    settings st;
    if (request_settings(e, r, &st, err, sizeof err)) { error_event(e, 400, "invalid_request_error", err, 0); return; }
    const int n_ctx = e->o.n_ctx, n_ubatch = e->o.n_ubatch;
    const size_t n = r->n_tokens;
    int *suf = NULL, n_suf = 0;
    const char *as = st.v[PK_ASSISTANT_SUFFIX].str;
    if (as) suf = tokenizer_encode(tk, as, strlen(as), &n_suf);
    // what cannot be processed is refused before the slot is touched: an error leaves it as it was
    if ((int64_t)n + n_suf + MIN_REPLY > n_ctx) {
        char msg[200];
        snprintf(msg, sizeof msg, "this prompt has %zu tokens and the context holds %d: it does not fit with room for a reply", n, n_ctx);
        free(suf);
        error_event(e, 400, "context_full", msg, (int64_t)n);
        return;
    }
    const int reach = model_context_reach(m, e->reach_why, sizeof e->reach_why); // the answer stops here (n_ctx, or the GPU's attention reach)
    if (model_gpu_prompt_refusal(m, (int)n, why, sizeof why)) {
        const size_t len = strlen(why);
        snprintf(why + len, sizeof why - len, "; this request has %zu tokens", n);
        free(suf);
        error_event(e, 400, "context_full", why, (int64_t)n);
        return;
    }
    // the mode: reuse what the slot allows and the request asks, else start over (engine.h always allows that), with one log line and the true cached_tokens
    const size_t n_req_imgs = request_n_images(r);
    int img_pad_tok = -1;
    typedef struct {
        const engine_image *img;
        size_t start_tok, end_tok;
        int n_tokens, grid_h, grid_w;
    } req_img_span;
    req_img_span *img_spans = NULL;
    int *mrope_pos3 = NULL;
    int *img_owner = NULL;
    if (n_req_imgs > 0) {
        if (!e->o.mmproj) {
            free(suf);
            error_event(e, 400, "invalid_request_error", "This server was started without a vision projector (--mmproj).", (int64_t)n);
            return;
        }
        const char *ip = st.v[PK_IMAGE_PAD].str;
        img_pad_tok = ip ? tokenizer_lookup(tk, ip) : -1;
        if (img_pad_tok < 0) {
            free(suf);
            error_event(e, 400, "invalid_request_error", "The model tokenizer is missing the image placeholder token.", (int64_t)n);
            return;
        }
        img_spans = xcalloc(n_req_imgs, sizeof *img_spans);
        size_t im = 0;
        for (size_t i = 0; i < r->n_messages; i++) {
            for (size_t k = 0; k < r->messages[i].n_images; k++) {
                int nt = 0, gh = 0, gw = 0, ne = 0;
                if (vis_cache_meta(e, &r->messages[i].images[k], &nt, &gh, &gw, &ne, err, sizeof err) != 0) {
                    free(img_spans); free(suf);
                    error_event(e, 400, "invalid_request_error", err, (int64_t)n);
                    return;
                }
                img_spans[im++] = (req_img_span){
                    .img = &r->messages[i].images[k],
                    .n_tokens = nt, .grid_h = gh, .grid_w = gw,
                };
            }
        }
        mrope_pos3 = xmalloc(n * 3 * sizeof *mrope_pos3);
        img_owner = xmalloc(n * sizeof *img_owner);
        size_t cur_img = 0;
        int rp = 0;
        for (size_t w = 0; w < n; ) {
            if (cur_img < n_req_imgs && r->tokens[w] == img_pad_tok) {
                req_img_span *sp = &img_spans[cur_img];
                if (w + (size_t)sp->n_tokens > n) {
                    free(img_owner); free(mrope_pos3); free(img_spans); free(suf);
                    error_event(e, 400, "invalid_request_error", "prompt image placeholder span is truncated", (int64_t)n);
                    return;
                }
                sp->start_tok = w;
                sp->end_tok = w + (size_t)sp->n_tokens;
                for (int gr = 0; gr < sp->grid_h; gr++) {
                    for (int gc = 0; gc < sp->grid_w; gc++) {
                        if (r->tokens[w] != img_pad_tok) {
                            free(img_owner); free(mrope_pos3); free(img_spans); free(suf);
                            error_event(e, 400, "invalid_request_error", "prompt image placeholder tokens do not match encoded grid", (int64_t)n);
                            return;
                        }
                        mrope_pos3[w * 3 + 0] = rp;
                        mrope_pos3[w * 3 + 1] = rp + gr;
                        mrope_pos3[w * 3 + 2] = rp + gc;
                        img_owner[w] = (int)cur_img;
                        w++;
                    }
                }
                rp += sp->grid_h > sp->grid_w ? sp->grid_h : sp->grid_w;
                cur_img++;
            } else {
                mrope_pos3[w * 3 + 0] = rp;
                mrope_pos3[w * 3 + 1] = rp;
                mrope_pos3[w * 3 + 2] = rp;
                img_owner[w] = -1;
                w++;
                rp++;
            }
        }
        if (cur_img != n_req_imgs) {
            free(img_owner); free(mrope_pos3); free(img_spans); free(suf);
            error_event(e, 400, "invalid_request_error", "prompt does not contain expected image placeholder spans", (int64_t)n);
            return;
        }
    }
    char key[640];
    state_key(e, r, key, sizeof key);
    size_t cached = 0;
    const char *refused = NULL;
    if (r->resume != ENG_RESUME_FRESH && e->opt.test_refuse_reuse) refused = "test: reuse is refused";
    else if (r->resume == ENG_RESUME_EXTEND) {
        if (strcmp(key, e->slot_key)) refused = "the state key differs from the slot's";
        else if (r->keep != e->n_slot) refused = "keep is not the length of the slot";
        else if (memcmp(r->tokens, e->slot, r->keep * sizeof *e->slot)) refused = "the tokens do not start with the slot's";
        else if ((size_t)model_n_past(m) != r->keep) refused = "the model's position is not the slot's length";
        else cached = r->keep;
    } else if (r->resume == ENG_RESUME_RESTORE) {
        int at = -1;
        for (int i = 0; i < e->n_pts; i++) if (e->pts[i].pos == r->keep) at = i;
        if (at < 0) refused = "no restore point at keep";
        else if (strcmp(key, e->slot_key)) refused = "the state key differs from the slot's";
        else if (r->keep > e->n_slot || memcmp(r->tokens, e->slot, r->keep * sizeof *e->slot)) refused = "the tokens do not start with the slot's";
        else if (!model_state_load(m, e->pts[at].st)) refused = "the snapshot cannot be loaded";
        else if ((size_t)model_n_past(m) != r->keep) { refused = "the snapshot is not at keep"; model_reset(m); }
        else {
            points_drop_above(e, r->keep); // the point itself stays
            e->n_slot = r->keep;
            cached = r->keep;
        }
    } else if (r->resume == ENG_RESUME_TRUNCATE) refused = "TRUNCATE is only for engines that cut their state at any length; this one restores points";
    if (cached > 0 && img_spans) {
        for (size_t k = 0; k < n_req_imgs; k++) {
            if (img_spans[k].start_tok < cached && cached < img_spans[k].end_tok) {
                refused = "resume position falls inside an image span";
                cached = 0;
                break;
            }
        }
    }
    if (refused) logf_(e, "start over: %s (cached 0)", refused);
    if (!cached) {
        model_reset(m);
        points_clear(e);
        slot_set(e, NULL, 0);
    }
    snprintf(e->slot_key, sizeof e->slot_key, "%s", key);
    model_set_steer_scale(m, request_steer_scale(e, r));
    atomic_store(&e->ctx_used, model_n_past(m));
    qev *pq = mk(ENG_PROMPT);
    pq->ev.prompt_tokens = (int64_t)n;
    pq->ev.cached_tokens = (int64_t)cached;
    push(e, pq);
    // the prompt in batches, cut at the turn ends: a point is saved at each, and at the end (the start of the answer); a cancel acts between batches, and the slot is what was processed
    size_t *bs = xmalloc((n + 1) * sizeof *bs);
    size_t nb = find_boundaries(e, (const engine_token *)r->tokens, n, bs);
    if (img_spans && nb) { // never save a restore point inside an image span
        size_t w = 0;
        for (size_t i = 0; i < nb; i++) {
            int inside = 0;
            for (size_t k = 0; k < n_req_imgs; k++)
                if (img_spans[k].start_tok < bs[i] && bs[i] < img_spans[k].end_tok) { inside = 1; break; }
            if (!inside) bs[w++] = bs[i];
        }
        nb = w;
    }
    size_t done = cached, bi = 0;
    while (bi < nb && bs[bi] <= done) bi++;
    int cancelled = 0;
    int active_img = -1, active_slot = -1, active_imported = 0;
    mmproj_img_emb *active_emb = NULL;
    int active_row_pos = 0;
    int img_failed = 0;
    char img_err[300] = "";
    const double t_prompt = now_sec();
    while (done < n && !cancelled && !img_failed) {
        const size_t seg_end = bi < nb && bs[bi] < n ? bs[bi] : n;
        while (done < seg_end) {
            if (atomic_load(&e->cancel)) { cancelled = 1; break; }
            size_t max_k = seg_end - done < (size_t)n_ubatch ? seg_end - done : (size_t)n_ubatch;
            size_t k = max_k;
            int batch_img = -1;
            if (img_owner) {
                k = 0;
                for (; k < max_k; k++) {
                    int own_i = img_owner[done + k];
                    if (own_i >= 0) {
                        if (batch_img < 0) batch_img = own_i;
                        else if (own_i != batch_img) break;
                    }
                }
            }
            if (batch_img >= 0) {
                if (batch_img != active_img) {
                    if (active_emb) {
                        if (active_imported) { model_gpu_release_region(m, active_emb->data); active_imported = 0; }
                        vis_cache_release(e, active_slot, active_emb);
                        active_emb = NULL; active_slot = -1; active_img = -1;
                    }
                    if (vis_cache_acquire(e, img_spans[batch_img].img, &active_emb, &active_slot, img_err, sizeof img_err) != 0) {
                        img_failed = 1;
                        break;
                    }
                    active_img = batch_img;
                    active_row_pos = 0;
                    if (model_on_gpu(m) && active_emb->is_mmap && active_emb->mmap_bytes > 0)
                        active_imported = model_gpu_import_region(m, active_emb->data, active_emb->mmap_bytes);
                }
                model_ext_emb ext = {
                    .data = active_emb->data,
                    .mmap_bytes = active_emb->mmap_bytes,
                    .is_mmap = active_emb->is_mmap,
                    .n_rows = active_emb->n_tokens,
                    .row_offset = active_row_pos,
                    .img_tok = img_pad_tok,
                };
                int count_in_batch = 0;
                for (size_t t = 0; t < k; t++) if (img_owner[done + t] == batch_img) count_in_batch++;
                model_decode_rows_emb(m, (const int *)r->tokens + done, &ext, mrope_pos3 + done * 3, (int)k, 1, 0);
                if (done + k == n) model_row_logits(m, 0, e->logits);
                active_row_pos += count_in_batch;
                if (active_row_pos == active_emb->n_tokens) {
                    // Release GPU import strictly BEFORE releasing cache ref / freeing mmap.
                    if (active_imported) { model_gpu_release_region(m, active_emb->data); active_imported = 0; }
                    vis_cache_release(e, active_slot, active_emb);
                    active_emb = NULL; active_slot = -1; active_img = -1;
                }
            } else if (mrope_pos3) {
                model_decode_rows_emb(m, (const int *)r->tokens + done, NULL, mrope_pos3 + done * 3, (int)k, 1, 0);
                if (done + k == n) model_row_logits(m, 0, e->logits);
            } else {
                const size_t nk = prefill_next(bs, nb, bi, seg_end, done + k, n, (size_t)n_ubatch); // N1: the next batch, for the n-gram read-ahead
                if (nk) model_decode_hint(m, (const int *)r->tokens + done + k, (int)nk);
                model_decode(m, (const int *)r->tokens + done, (int)k, e->logits);
            }
            for (size_t i = 0; i < k; i++) slot_add(e, r->tokens[done + i]);
            done += k;
            atomic_fetch_add(&e->prompt_processed, (long long)k);
            atomic_store(&e->ctx_used, model_n_past(m));
            sleep_ms(e->opt.test_delay_ms);
        }
        if (cancelled || img_failed) break;
        point_add(e, seg_end);
        if (bi < nb && bs[bi] == seg_end) bi++;
    }
    if (active_emb) {
        if (active_imported) { model_gpu_release_region(m, active_emb->data); active_imported = 0; }
        vis_cache_release(e, active_slot, active_emb);
    }
    free(img_owner);
    free(mrope_pos3);
    free(img_spans);
    const double prompt_s = now_sec() - t_prompt;
    publish_prompt_speed(e, done - cached, prompt_s);
    free(bs);
    if (img_failed) {
        free(suf);
        error_event(e, 400, "invalid_request_error", img_err, (int64_t)n);
        return;
    }
    if (cancelled) {
        free(suf);
        logf_(e, "cancelled in the prompt after %zu of %zu tokens", done, n);
        log_speeds(e, ENG_FINISH_CANCELLED, done - cached, prompt_s, cached, 0, 0); // before the last event: it is in the log when the client has its answer
        last_event(e, ENG_DONE, ENG_FINISH_CANCELLED, (int64_t)n, (int64_t)cached, 0, NULL, NULL);
        return;
    }
    // sampling: the settings of the preset, then what the request gave
    double temp = st.v[PK_TEMP].num, top_p = st.v[PK_TOP_P].num, min_p = st.v[PK_MIN_P].num, pres = st.v[PK_PRESENCE].num;
    int64_t top_k = (int64_t)st.v[PK_TOP_K].num, seed = 1;
    if (r->set & ENG_SET_TEMPERATURE) temp = r->temperature;
    if (r->set & ENG_SET_TOP_P) top_p = r->top_p;
    if (r->set & ENG_SET_TOP_K) top_k = r->top_k;
    if (r->set & ENG_SET_MIN_P) min_p = r->min_p;
    if (r->set & ENG_SET_PRESENCE_PENALTY) pres = r->presence_penalty;
    if (r->set & ENG_SET_SEED) seed = r->seed;
    sampler smp;
    sampler_init(&smp, (float)temp, top_k > INT_MAX ? INT_MAX : (int)top_k, (float)top_p, (uint64_t)seed);
    sampler_set_min_p(&smp, (float)min_p);
    sampler_set_presence(&smp, (float)pres);
    const int forced = r->tools_json && (r->tool_choice == ENG_TOOL_REQUIRED || r->tool_choice == ENG_TOOL_NAMED);
    e->n_turns++;
    gen g = {.e = e, .r = r, .in_think = st.v[PK_THINK].num != 0 && e->think_close >= 0 && !forced};
    if (r->tools_json && *r->tools_json && r->tool_choice != ENG_TOOL_NONE && (g.tp = tool_parser_new(&st))) g.tools = yyjson_read(r->tools_json, strlen(r->tools_json), 0);
    { // the text that the answer already begins with: a forced call's opener (as chat_render_messages writes it) and the prefill. The client does not get it back.
        if (forced && g.tp) {
            const int json_tools = st.v[PK_TOOL_FORMAT].str && !strcmp(st.v[PK_TOOL_FORMAT].str, "json");
            gen_bytes(&g, st.v[PK_TOOL_CALL_OPEN].str, strlen(st.v[PK_TOOL_CALL_OPEN].str));
            if (json_tools) {
                if (r->tool_choice == ENG_TOOL_NAMED) {
                    gen_bytes(&g, r->tool_name, strlen(r->tool_name));
                    gen_bytes(&g, st.v[PK_TOOL_ARGS_OPEN].str, strlen(st.v[PK_TOOL_ARGS_OPEN].str));
                }
            } else {
                gen_bytes(&g, "\n", 1);
                gen_bytes(&g, st.v[PK_TOOL_FUNCTION_OPEN].str, strlen(st.v[PK_TOOL_FUNCTION_OPEN].str));
                if (r->tool_choice == ENG_TOOL_NAMED) {
                    gen_bytes(&g, r->tool_name, strlen(r->tool_name));
                    gen_bytes(&g, st.v[PK_TOOL_NAME_END].str, strlen(st.v[PK_TOOL_NAME_END].str));
                    gen_bytes(&g, "\n", 1);
                }
            }
        }
        if (r->prefill && !g.in_think) gen_bytes(&g, r->prefill, strlen(r->prefill));
        g.lead = g.sent = g.n;
    }
    free(e->script);
    e->script = NULL;
    if (e->opt.test_reply_file) {
        FILE *f = fopen(e->opt.test_reply_file, "rb");
        if (f) {
            char *t = NULL;
            size_t tn = 0, tcap = 0, got;
            char chunk[4096];
            while ((got = fread(chunk, 1, sizeof chunk, f)) > 0) {
                if (tn + got + 1 > tcap) { tcap = (tn + got) * 2 + 1; t = realloc(t, tcap); if (!t) die("out of memory"); }
                memcpy(t + tn, chunk, got);
                tn += got;
            }
            fclose(f);
            e->script = script_tokens(e, &st, t, tn, &e->n_script);
            free(t);
        }
    }
    const int64_t limit = r->max_tokens > 0 ? r->max_tokens : INT64_MAX;
    int64_t n_gen = 0;
    atomic_store(&e->draft_hash, 0xcbf29ce484222325ull);
    const double t_gen = now_sec();
    publish_gen_start(e, t_gen);
    engine_finish fin = generate(e, &g, &smp, limit, n_suf, n_req_imgs == 0, &n_gen);
    const double gen_s = now_sec() - t_gen;
    publish_gen_end(e, n_gen, gen_s);
    gen_end(&g);
    if (g.n_calls && fin == ENG_FINISH_STOP) fin = ENG_FINISH_TOOL_CALLS;
    if (fin == ENG_FINISH_CANCELLED) logf_(e, "cancelled in the answer after %lld tokens", (long long)n_gen);
    free(g.all);
    tool_parser_free(g.tp);
    yyjson_doc_free(g.tools);
    sampler_free(&smp);
    // the end of the assistant's turn, as the template wants it (chat.c does the same): the next prompt re-renders the answer with it
    const char *detail = NULL;
    if (fin == ENG_FINISH_LENGTH && e->reach_why[0] && n_gen < limit && model_n_past(m) + n_suf >= reach) {
        detail = e->reach_why;
        logf_(e, "stopped in the answer after %lld tokens: %s", (long long)n_gen, detail);
    }
    if (suf && model_n_past(m) + n_suf <= reach) {
        for (int i = 0; i < n_suf; i += n_ubatch) {
            const int k = n_suf - i < n_ubatch ? n_suf - i : n_ubatch;
            const int left = n_suf - i - k; // N1: the next batch, for the n-gram read-ahead
            if (left > 0) model_decode_hint(m, suf + i + k, left < n_ubatch ? left : n_ubatch);
            model_decode(m, suf + i, k, e->logits);
            for (int j = 0; j < k; j++) slot_add(e, suf[i + j]);
        }
        atomic_store(&e->ctx_used, model_n_past(m));
    }
    free(suf);
    if (g.stop_hit) logf_(e, "stopped at the stop string");
    log_speeds(e, fin, done - cached, prompt_s, cached, n_gen, gen_s);
    last_event(e, ENG_DONE, fin, (int64_t)n, (int64_t)cached, n_gen, g.stop_hit, detail);
}

// ---- the memory: status, the governor's hooks, idle time

static double mono_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void event_add(engine *e, const char *kind, int64_t size) { // smu is held
    if (e->pub.n_ev == sizeof e->pub.ev / sizeof *e->pub.ev) {
        memmove(e->pub.ev, e->pub.ev + 1, (e->pub.n_ev - 1) * sizeof *e->pub.ev);
        e->pub.n_ev--;
    }
    e->pub.ev[e->pub.n_ev++] = (engine_cache_event){.time = (int64_t)time(NULL), .kind = kind, .size_bytes = size};
}

// What the status shows of the model, read on the worker (the model's counters are its own). kind: an action to record, or NULL.
static void publish(engine *e, const char *kind) {
    model *m = e->o.m;
    const expert_stats s = model_expert_stats(m);
    const char *phase = model_cache_given_back(m) ? "released" : model_cache_released(m) ? "growing" : "steady";
    const int64_t size = (int64_t)model_cache_resident(m), target = e->has_gov ? (int64_t)e->gov.applied : (int64_t)s.pool_bytes;
    pthread_mutex_lock(&e->smu);
    if (e->pub.phase && strcmp(e->pub.phase, "steady") && !strcmp(phase, "steady")) event_add(e, "grow", size); // a cache that was given back (or started small) is back
    if (kind) event_add(e, kind, !strcmp(kind, "drop-points") ? (int64_t)((size_t)e->n_pts * e->point_bytes) : !strcmp(kind, "release") ? size : target);
    e->pub.phase = phase;
    e->pub.cache_size = size;
    e->pub.cache_target = target;
    e->pub.hit_rate = s.hits + s.misses ? 100.0 * (double)s.hits / (double)(s.hits + s.misses) : -1;
    e->pub.cache_hits = (int64_t)s.hits;
    e->pub.cache_misses = (int64_t)s.misses;
    e->pub.cache_bytes_read = (int64_t)(s.bytes_read + s.prefetch_bytes);
    e->pub.mem_available = e->has_gov && e->gov.reading.mem_available != SIZE_MAX ? (int64_t)e->gov.reading.mem_available : -1;
    e->pub.shrinks = e->has_gov ? e->gov.g.shrinks : -1;
    e->pub.grows = e->has_gov ? e->gov.g.grows : -1;
    e->pub.dropped = e->has_gov ? e->n_dropped : -1;
    pthread_mutex_unlock(&e->smu);
}

static size_t held_bytes(void *ctx) {
    const engine *e = ctx;
    return (size_t)e->n_pts * e->point_bytes;
}

// The governor takes restore points back: the oldest after the first go first, the first last, until `need` bytes are free or none is left. A turn that asks for a dropped point starts over.
static void free_held(void *ctx, size_t need) {
    engine *e = ctx;
    size_t freed = 0;
    int n = 0;
    while (freed < need && e->n_pts) {
        const int at = e->n_pts > 1 ? 1 : 0;
        model_state_free(e->pts[at].st);
        memmove(&e->pts[at], &e->pts[at + 1], (size_t)(e->n_pts - at - 1) * sizeof e->pts[0]);
        e->n_pts--;
        freed += e->point_bytes;
        n++;
    }
    if (!n) return;
    atomic_store(&e->pts_count, e->n_pts);
    e->n_dropped += n;
    malloc_trim(0); // what the points held goes back to the system, so the next reading sees it
    logf_(e, "memory governor: dropped %d restore point%s (%.1f MiB), %d left", n, n == 1 ? "" : "s", (double)freed / (1 << 20), e->n_pts);
    publish(e, "drop-points");
}

static void after_tick(void *ctx, size_t before) {
    engine *e = ctx;
    publish(e, before && e->gov.applied < before ? "shrink" : before && e->gov.applied > before ? "grow" : NULL);
}

static size_t regrow_cap(void *ctx) { return mem_gov_regrow_cap(&((engine *)ctx)->gov); }
static void regrow_done(void *ctx) { mem_gov_regrow_done(&((engine *)ctx)->gov); }

// The worker waits for a turn. Meanwhile, as --tui does while it waits for a key: a cache that was given back comes back when a request arrives, the hot list is loaded a chunk at a time,
// and after idle_release seconds without a request the expert cache is given back. 0: stop the worker.
static int wait_for_turn(engine *e) {
    model *m = e->o.m;
    pthread_mutex_lock(&e->wmu);
    while (!e->has_turn && !e->quit) {
        if (e->regrow_wanted) {
            e->regrow_wanted = 0;
            pthread_mutex_unlock(&e->wmu);
            pthread_mutex_lock(&e->model_mu);
            if (model_cache_given_back(m)) {
                model_regrow_start(m); // the allocator threads make the pieces; the turn's first decode waits for the rest
                publish(e, NULL);
            }
            pthread_mutex_unlock(&e->model_mu);
            pthread_mutex_lock(&e->wmu);
            continue;
        }
        if (e->preload_on) {
            pthread_mutex_unlock(&e->wmu);
            pthread_mutex_lock(&e->model_mu);
            const int step = model_preload_step(m, 24);
            if (!step) publish(e, NULL);
            pthread_mutex_unlock(&e->model_mu);
            pthread_mutex_lock(&e->wmu);
            if (!step) e->preload_on = 0;
            if (step != 2) continue; // 2: the cache is still growing: wait a little
        }
        double wait = e->preload_on ? 0.05 : 0;
        if (e->o.idle_release > 0 && !e->idle_done) {
            const double left = e->last_activity + e->o.idle_release - mono_sec();
            if (left <= 0) {
                e->idle_done = 1;
                pthread_mutex_unlock(&e->wmu);
                pthread_mutex_lock(&e->model_mu);
                const size_t back = model_release_cache(m, e->o.idle_floor_bytes);
                if (back != (size_t)-1) {
                    if (mem_gov_log() || mem_gov_idle_log()) fprintf(stderr, "idle: released %.0f MiB of the expert cache\n", (double)back / (1 << 20));
                    publish(e, "release");
                }
                pthread_mutex_unlock(&e->model_mu);
                pthread_mutex_lock(&e->wmu);
                continue;
            }
            if (!wait || left < wait) wait = left;
        }
        if (wait > 0) {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            const double at = (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec + wait;
            ts.tv_sec = (time_t)at;
            ts.tv_nsec = (long)((at - (double)ts.tv_sec) * 1e9);
            pthread_cond_timedwait(&e->wcv, &e->wmu, &ts);
        } else pthread_cond_wait(&e->wcv, &e->wmu);
    }
    const int go = !e->quit;
    pthread_mutex_unlock(&e->wmu);
    return go;
}

// a request arrives (the loop thread): the idle clock starts again, and a cache that was given back starts to come back
static void activity(engine *e) {
    pthread_mutex_lock(&e->wmu);
    e->last_activity = mono_sec();
    e->idle_done = 0;
    e->regrow_wanted = 1;
    pthread_cond_signal(&e->wcv);
    pthread_mutex_unlock(&e->wmu);
}

static void *worker_main(void *arg) {
    engine *e = arg;
    model *m = e->o.m;
    // a cache that started small grows to its size in the background (SLUICE_TEST_GROW_HOLD: the tests leave it small until the first request)
    if (model_cache_released(m) && !getenv("SLUICE_TEST_GROW_HOLD")) model_regrow_start(m);
    publish(e, NULL);
    while (wait_for_turn(e)) {
        pthread_mutex_lock(&e->wmu);
        engine_request r = e->treq;
        e->has_turn = 0;
        pthread_mutex_unlock(&e->wmu);
        pthread_mutex_lock(&e->model_mu);
        run_turn(e, &r); // clears `running` before its last event (turn_over)
        publish(e, NULL); // a turn that ended in an error
        pthread_mutex_unlock(&e->model_mu);
        pthread_mutex_lock(&e->wmu);
        e->last_activity = mono_sec();
        e->idle_done = 0;
        pthread_mutex_unlock(&e->wmu);
    }
    if (model_cache_released(m) && !model_cache_given_back(m)) model_regrow_wait(m); // the allocator threads end before the model is freed
    return NULL;
}

int engine_start(engine *e, const engine_request *r) {
    if (!r || !r->tokens || !r->n_tokens || r->keep >= r->n_tokens || (r->resume == ENG_RESUME_FRESH && r->keep > 0)) return -1;
    activity(e);
    pthread_mutex_lock(&e->wmu);
    if (e->running) { pthread_mutex_unlock(&e->wmu); return -1; }
    e->running = 1;
    e->has_turn = 1;
    e->treq = *r;
    atomic_store(&e->cancel, 0);
    pthread_cond_signal(&e->wcv);
    pthread_mutex_unlock(&e->wmu);
    return 0;
}

void engine_cancel(engine *e) { atomic_store(&e->cancel, 1); }

// ---- the rest of the interface

void engine_get_status(engine *e, engine_status *s) {
    memset(s, 0, sizeof *s);
    s->state = ENG_READY;
    s->model_file = e->o.g ? gguf_part_path(e->o.g, 0) : NULL;
    s->context_used = atomic_load(&e->ctx_used);
    char why[300];
    s->context_limit = model_context_reach(e->o.m, why, sizeof why); // reads only what is fixed at load
    s->context_configured = e->o.n_ctx;
    s->memory_cgroup_limit_bytes = -1;
    pthread_mutex_lock(&e->smu);
    if (e->pub.gen_live_active && e->pub.gen_live_n > 0) {
        const double dt = now_sec() - e->pub.gen_t0;
        s->generation_live = dt > 0 ? (double)e->pub.gen_live_n / dt : -1;
    } else s->generation_live = -1;
    s->generation_last = e->pub.gen_last;
    s->prompt_last = e->pub.prompt_last;
    s->cache_size_bytes = e->pub.cache_size;
    s->cache_target_bytes = e->pub.cache_target;
    s->cache_hit_rate = e->pub.hit_rate;
    s->cache_hits = e->pub.cache_hits;
    s->cache_misses = e->pub.cache_misses;
    s->cache_bytes_read = e->pub.cache_bytes_read;
    s->cache_phase = e->pub.phase;
    memcpy(e->ev_out, e->pub.ev, sizeof e->ev_out);
    s->cache_events = e->ev_out;
    s->n_cache_events = e->pub.n_ev;
    s->memory_available_bytes = e->pub.mem_available;
    s->governor_shrinks = e->pub.shrinks;
    s->governor_grows = e->pub.grows;
    s->restore_points_dropped = e->pub.dropped;
    pthread_mutex_unlock(&e->smu);
    s->governor_target_bytes = e->has_gov ? (int64_t)e->gov.g.target : -1; // fixed at the start
    s->governor_min_bytes = e->has_gov ? (int64_t)e->gov.min_cache : -1;
    s->gpu_clock_mhz = -1;
    s->gpu_throttled = -1;
    s->gpu_throttle_reasons = NULL;
    if (!e->cpu_only) {
        gpu_sysfs_sample gs;
        if (gpu_sysfs_read(&e->gpu_sysfs, &gs)) {
            s->gpu_clock_mhz = gs.clock_mhz;
            s->gpu_throttled = gs.throttled;
            if (gs.reasons[0]) {
                memcpy(e->gpu_reasons_out, gs.reasons, sizeof e->gpu_reasons_out);
                e->gpu_reasons_out[sizeof e->gpu_reasons_out - 1] = '\0';
                s->gpu_throttle_reasons = e->gpu_reasons_out;
            }
        }
    }
    s->thinking_default = e->preset_st[0].v[PK_THINK].num != 0 ? "on" : "off";
    s->thinking_levels = (const char *const *)e->levels;
    s->n_thinking_levels = (size_t)e->n_levels;
    s->draft_max = e->o.draft_max;
    s->drafted = atomic_load(&e->drafted);
    s->accepted = atomic_load(&e->accepted);
    s->restore_points = atomic_load(&e->pts_count);
    s->restore_points_bytes = (int64_t)atomic_load(&e->pts_count) * (int64_t)e->point_bytes;
    s->restore_points_budget_bytes = (int64_t)e->budget_bytes;
    s->restore_point_bytes = (int64_t)e->point_bytes;
}

void engine_set_experts_telemetry(engine *e, int on) {
    if (!e || !e->o.m) return;
    model_set_expert_telemetry(e->o.m, on ? 1 : 0);
}

int engine_get_experts(engine *e, engine_experts *out, int reset) {
    if (!e || !e->o.m || !out) return -1;
    int nl = 0, ne = 0;
    model_expert_dims(e->o.m, &nl, &ne);
    if (nl <= 0 || ne <= 0 || (size_t)nl > SIZE_MAX / (size_t)ne) return -1;
    const size_t total = (size_t)nl * (size_t)ne;
    if (total > e->exp_cap) {
        free(e->exp_tier);
        free(e->exp_routed);
        free(e->exp_misses);
        e->exp_tier = xmalloc(total);
        e->exp_routed = xmalloc(total * sizeof *e->exp_routed);
        e->exp_misses = xmalloc(total * sizeof *e->exp_misses);
        e->exp_cap = total;
    }
    ec_expert_snapshot snap = {
        .tier = e->exp_tier,
        .routed = e->exp_routed,
        .misses = e->exp_misses,
    };
    if (model_expert_map_snapshot(e->o.m, &snap, total, reset ? 1 : 0) != 0) return -1;
    *out = (engine_experts){
        .n_layers = snap.n_layers,
        .n_experts = snap.n_experts,
        .slots_used = snap.slots_used,
        .slots_total = snap.slots_total,
        .tier = e->exp_tier,
        .routed = e->exp_routed,
        .misses = e->exp_misses,
    };
    return 0;
}

const char *const *engine_presets(const engine *e) { return (const char *const *)e->preset_names; }

static void *strdup_n(const char *s, size_t n) { char *r = xmalloc(n + 1); memcpy(r, s, n); r[n] = 0; return r; }

engine *engine_real_create(const engine_real_options *opt, char *err, size_t errsz) {
    engine *e = xcalloc(1, sizeof *e);
    e->opt = *opt;
    if (engine_open(&opt->open, &e->o, err, errsz)) { free(e); return NULL; }
    if (e->o.mmproj) mmproj_set_log(e->o.mmproj, stdout);
    e->cpu_only = !model_on_gpu(e->o.m); // the loaded model, not the request: a GPU that is not there leaves the run on the CPU
    e->model_id = lora_identity_mix(gguf_identity(e->o.g), model_lora(e->o.m));
    // presets: the base, then each of the profile's and config.json entry's, resolved once with the same flags
    const settings *base = &e->o.st;
    e->profile_id = profile_identity(base);
    int n_named = 0;
    char **named = NULL;
    engine_collect_preset_names(&e->o, &named, &n_named);
    e->n_presets = 1 + n_named;
    e->preset_names = xcalloc((size_t)e->n_presets, sizeof *e->preset_names);
    e->preset_st = xcalloc((size_t)e->n_presets, sizeof *e->preset_st);
    e->preset_st[0] = e->o.st; // shallow: the strings belong to e->o.st
    for (int i = 0; i < n_named; i++) e->preset_names[i] = named[i];
    free(named);
    for (int i = 1; i < e->n_presets; i++) {
        settings s;
        if (engine_resolve_settings(e->o.g, e->o.cat_entry, &opt->open, e->preset_names[i - 1], &s, NULL, err, errsz)) {
            for (int j = 1; j < i; j++) settings_free(&e->preset_st[j]);
            for (int j = 0; j < n_named; j++) free(e->preset_names[j]);
            free(e->preset_names);
            free(e->preset_st);
            engine_open_close(&e->o);
            free(e);
            return NULL;
        }
        e->preset_st[i] = s;
    }
    e->think_close = e->o.st.v[PK_THINK_CLOSE].str ? tokenizer_lookup(e->o.tk, e->o.st.v[PK_THINK_CLOSE].str) : -1;
    e->eog_tok = 0;
    for (int t = 0; t < model_n_vocab(e->o.m); t++) if (tokenizer_is_eog(e->o.tk, t)) { e->eog_tok = t; break; }
    const char *ef = e->o.st.v[PK_EFFORTS].str;
    if (ef) {
        const char *c = ef;
        e->levels = xcalloc(16, sizeof *e->levels);
        while (*c && e->n_levels < 15) {
            while (*c == ' ' || *c == ',') c++;
            const char *end = c;
            while (*end && *end != ',') end++;
            const char *t = end;
            while (t > c && t[-1] == ' ') t--;
            if (t > c) e->levels[e->n_levels++] = strdup_n(c, (size_t)(t - c));
            c = end;
        }
    }
    const int nv = model_n_vocab(e->o.m);
    e->logits = xaligned((size_t)nv * 4);
    e->masked = xaligned((size_t)nv * 4);
    e->sbuf = xmalloc((size_t)nv * sizeof *e->sbuf);
    e->allowed = xcalloc((size_t)nv, 1);
    if (opt->test_ascii_only) { // printable ASCII and the space, but not the letters that the vocabulary merges (t h e i n r a o g) and not the newline: no sequence of these tokens is another token's spelling
        for (int t = 0; t < nv; t++) {
            char p[16];
            const size_t w = tokenizer_decode(e->o.tk, t, p, sizeof p);
            e->allowed[t] = tokenizer_is_eog(e->o.tk, t) || (w == 1 && p[0] >= 0x20 && p[0] <= 0x7e && !strchr("thenirao g", p[0] == ' ' ? 'x' : p[0]) && tokenizer_is_normal(e->o.tk, t));
        }
    }
    { // the budget in bytes, as whole points: model_state's own sizes (the formula of docs/dev/server.md)
        model_state *ps = model_state_new(e->o.m);
        size_t data = 0;
        model_state_data(ps, &data);
        model_state_free(ps);
        e->point_bytes = data + (size_t)e->o.n_ctx * sizeof(int) + 3 * sizeof(void *) + sizeof(size_t);
        e->budget_bytes = opt->test_restore_points_bytes ? opt->test_restore_points_bytes : e->o.restore_points_bytes;
        const size_t cap = e->budget_bytes / e->point_bytes;
        e->max_points = cap > 65536 ? 65536 : (int)cap;
        if (!opt->test_restore_points_bytes && e->o.restore_points_bytes < (size_t)e->o.restore_points_mib << 20)
            logf_(e, "restore points: %.1f MiB instead of %d MiB: the expert cache cannot be made smaller than %.1f MiB (raise cache_mib)\n", (double)e->o.restore_points_bytes / (1 << 20), e->o.restore_points_mib, (double)e->o.cache_bytes / (1 << 20));
    }
    e->pts = xcalloc((size_t)e->max_points + 1, sizeof *e->pts);
    const char *sufs[3] = {e->o.st.v[PK_USER_SUFFIX].str, e->o.st.v[PK_ASSISTANT_SUFFIX].str, e->o.st.v[PK_SYSTEM_SUFFIX].str};
    for (int i = 0; i < 3; i++) { // the turn ends of the template, as token sequences (equal ones once)
        if (!sufs[i] || !*sufs[i]) continue;
        int nn = 0;
        int *ids = tokenizer_encode(e->o.tk, sufs[i], strlen(sufs[i]), &nn);
        int dup = 0;
        for (int k = 0; k < e->n_bsuf; k++) dup |= e->nbsuf[k] == nn && !memcmp(e->bsuf[k], ids, (size_t)nn * sizeof *ids);
        if (dup || !nn) { free(ids); continue; }
        e->bsuf[e->n_bsuf] = (engine_token *)ids;
        e->nbsuf[e->n_bsuf++] = nn;
    }
    e->hw = model_h_width(e->o.m);
    if (e->o.draft_max > 0) {
        e->dlogits = xaligned((size_t)nv * 4);
        e->dh = xaligned((size_t)e->hw * 4);
        e->rows = xaligned((size_t)(e->o.draft_max + 2) * (size_t)e->hw * 4);
        e->dbatch = xmalloc((size_t)(e->o.draft_max + 1) * sizeof *e->dbatch);
    }
    pthread_mutex_init(&e->qmu, NULL);
    pthread_mutex_init(&e->jmu, NULL);
    pthread_cond_init(&e->jcv, NULL);
    pthread_mutex_init(&e->wmu, NULL);
    {
        pthread_condattr_t ca;
        pthread_condattr_init(&ca);
        pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
        pthread_cond_init(&e->wcv, &ca);
        pthread_condattr_destroy(&ca);
    }
    pthread_mutex_init(&e->model_mu, NULL);
    pthread_mutex_init(&e->smu, NULL);
    if (!e->cpu_only) gpu_sysfs_init(&e->gpu_sysfs, getenv("SLUICE_TEST_DRM_ROOT"));
    pthread_mutex_init(&e->vis_mu, NULL);
    e->pub.cache_size = e->pub.cache_target = e->pub.mem_available = e->pub.shrinks = e->pub.grows = e->pub.dropped = -1;
    e->pub.cache_hits = e->pub.cache_misses = e->pub.cache_bytes_read = -1;
    e->pub.hit_rate = -1;
    e->pub.gen_last = e->pub.prompt_last = -1;
    e->last_activity = mono_sec();
    if (e->o.mem_target_gib > 0) { // as the command line starts it (src/mem_gov.c), with the restore points as what the process holds that it may take back
        e->has_gov = 1;
        e->gov = (mem_gov){.held_bytes = held_bytes, .free_held = free_held, .after_tick = after_tick, .ctx = e};
        model_set_regrow_hooks(e->o.m, regrow_cap, regrow_done, e);
        mem_gov_start(&e->gov, e->o.m, e->o.mem_target_gib, e->o.idle_floor_bytes, e->o.gov_start_bytes);
        logf_(e, "memory governor on: target %.1f GiB", e->o.mem_target_gib);
    }
    e->preload_on = opt->open.interactive && mem_preload_start(e->o.m, e->o.gpu, e->o.preload_hot);
    if (pipe2(e->pipefd, O_NONBLOCK | O_CLOEXEC)) die_errno("pipe");
    e->creator = pthread_self();
    e->n_pool = opt->tokenize_threads >= 2 ? opt->tokenize_threads : 2;
    if (e->n_pool > MAX_POOL) e->n_pool = MAX_POOL;
    for (int i = 0; i < e->n_pool; i++) pthread_create(&e->pool[i], NULL, pool_main, e);
    pthread_create(&e->worker, NULL, worker_main, e);
    return e;
}

void engine_destroy(engine *e) {
    if (!e) return;
    atomic_store(&e->cancel, 1);
    pthread_mutex_lock(&e->wmu);
    e->quit = 1;
    pthread_cond_signal(&e->wcv);
    pthread_mutex_unlock(&e->wmu);
    pthread_join(e->worker, NULL);
    pthread_mutex_lock(&e->jmu);
    e->stopping = 1;
    pthread_cond_broadcast(&e->jcv);
    pthread_mutex_unlock(&e->jmu);
    for (int i = 0; i < e->n_pool; i++) pthread_join(e->pool[i], NULL);
    for (job *j = e->jhead; j;) { job *n = j->next; free(j); j = n; }
    qev_free(e->cur);
    for (qev *q = e->qhead; q;) { qev *n = q->next; qev_free(q); q = n; }
    close(e->pipefd[0]);
    close(e->pipefd[1]);
    for (int i = 1; i < e->n_presets; i++) settings_free(&e->preset_st[i]);
    for (int i = 0; i < e->n_presets - 1; i++) free(e->preset_names[i]);
    for (int i = 0; i < e->n_levels; i++) free(e->levels[i]);
    free(e->levels);
    free(e->preset_names);
    free(e->preset_st);
    points_clear(e);
    free(e->pts);
    for (int i = 0; i < VIS_CACHE_SLOTS; i++) {
        if (e->vis_cache[i].used) mmproj_img_emb_free(&e->vis_cache[i].emb);
    }
    pthread_mutex_destroy(&e->vis_mu);
    pthread_mutex_destroy(&e->model_mu);
    pthread_mutex_destroy(&e->smu);
    if (!e->cpu_only) gpu_sysfs_destroy(&e->gpu_sysfs);
    free(e->exp_tier);
    free(e->exp_routed);
    free(e->exp_misses);
    free(e->script);
    for (int i = 0; i < e->n_bsuf; i++) free(e->bsuf[i]);
    free(e->dlogits);
    free(e->dh);
    free(e->rows);
    free(e->dbatch);
    free(e->slot);
    free(e->logits);
    free(e->masked);
    free(e->sbuf);
    free(e->allowed);
    engine_open_close(&e->o);
    free(e);
}
