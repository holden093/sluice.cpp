// Q4.9f-a: the rollback points of qwen4exp's GPU kernels, checked functionally on the device tests/sycl_cpu_dev.cpp chooses (the Level Zero GPU when present; the OpenCL CPU device in a JIT build or on request, as on carl; else the test skips) against the CPU path on the tiny Qwen4
// (Q4T). Two modes, because the CPU path needs AVX-VNNI-INT8 (carl runs it under Intel SDE) and the SYCL runtime is run natively:
//   test_sycl_q4snap dump MODEL.gguf FILE [TRIALS [SEED]]   the CPU side: on the tiny model's first Gated DeltaNet layer (model_attn_linear, with its taps) and its n-gram layer (model_q4_ple_op, with the
//                                                           probe), TRIALS random batches (1..24 tokens, 0..8 rollback points, a random rejection of 1..keep tokens in half of them, the CPU's own
//                                                           restore), writing for each the state before, the inputs of the kernels (the CPU's own intermediate tensors) and everything the CPU
//                                                           produced: the rollback points, the state after, the outputs.
//   test_sycl_q4snap check FILE                             the GPU kernels (sk_conv_snap + sk_conv + sk_gdn_snap, sk_ple_conv_snap), two checks on each record:
//     (i)  from the CPU's state before and the CPU's own inputs, the kernels give the CPU's rollback points and state: the conv state, the n-gram history and their rollback points to the bit (they
//          only move values); the DeltaNet state, its rollback points and the outputs within 1e-5 of the largest value (the dot products sum in another order: sluice's kernel rule).
//     (ii) a carried GPU state (never reset to the CPU's), rolled back as the dump says: after the rollback of j tokens the state equals, bit for bit, the state of a run of the batch's first n - j tokens
//          from the state before (the rule the verify decode relies on), and the next batches start from it.
// Exit 0 when every check passes (77: skipped). What this cannot see: the wiring in gpu_sycl.cpp (q4_deltanet, q4_ple_gpu, q4_decode), the XMX/ESIMD matrix kernels, the KV cut and everything on the GPU's
// own memory (imported shared snapshots): those are the laptop's checks (test plan in the step's README).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" {
#include "gguf.h"
#include "model_impl.h"
#include "util.h"
}
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

static unsigned long long rng_state = 88172645463325252ull;
static uint32_t rnd() { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (uint32_t)(rng_state >> 16); }
static int rnd_in(int lo, int hi) { return lo + (int)(rnd() % (uint32_t)(hi - lo + 1)); }
static float rnd_f() { float a = 0; for (int k = 0; k < 4; k++) a += (float)(rnd() & 0xffff) / 65535.0f - 0.5f; return a * 1.7f; } // bell-shaped, unit scale

// ---- the dump file ---------------------------------------------------------------------------------------------------------------------------------------------
struct Hdr {
    char magic[8];
    int32_t K, G, S, V, inner, ch, ple_hc, ple_D, ple_K, ple_dil, ple_H, ple_bf16, max_keep;
    float rms_eps;
    uint64_t conv_bytes, dn_bytes;
};
static void put(FILE *f, const void *p, size_t n) { if (n && fwrite(p, 1, n, f) != n) die_errno("write dump"); }
static void get(FILE *f, void *p, size_t n) { if (n && fread(p, 1, n, f) != n) die("short dump"); }
template <class T> static void put_v(FILE *f, const std::vector<T> &v) { put(f, v.data(), v.size() * sizeof(T)); }
template <class T> static void get_v(FILE *f, std::vector<T> &v, size_t n) { v.resize(n); get(f, v.data(), n * sizeof(T)); }

struct Cap { std::vector<float> qkv, beta, gamma, conv, out; };
static void cap_tap(void *ctx, const char *name, int, const float *data, int n, int width) {
    Cap *c = (Cap *)ctx;
    const std::vector<float> v(data, data + (size_t)n * (size_t)width);
    if (!strcmp(name, "dn_qkv")) c->qkv = v;
    else if (!strcmp(name, "dn_beta")) c->beta = v;
    else if (!strcmp(name, "dn_gamma")) c->gamma = v;
    else if (!strcmp(name, "dn_conv")) c->conv = v;
    else if (!strcmp(name, "dn_out")) c->out = v;
}

static int dump_mode(const char *gguf_path, const char *out_path, int trials, unsigned seed) {
    rng_state ^= (unsigned long long)seed * 0x9e3779b97f4a7c15ull;
    gguf *g = gguf_open(gguf_path);
    model_params mp = {.n_ctx = 512, .n_ubatch = 64, .expert_cache_bytes = (size_t)256 << 20, .n_threads = 4, .mtp = 1, .draft_max = 8, .draft_model = nullptr, .gpu = 0, .dump_attn = 0, .arch_override = nullptr, .start_cache_bytes = 0, .fixed_cache = 0, .cpus = nullptr, .n_cpus = 0, .no_pin = 0};
    model *m = model_load(gguf_path, g, &mp);
    if (m->ple_layer < 0 || !m->hc) die("the model is not a qwen4exp with an n-gram layer");
    const int MAXK = 8;
    { // one decode with rollback points allocates every slot's snapshots (the CPU path, heap memory)
        std::vector<int> t(MAXK);
        for (auto &x : t) x = rnd_in(0, model_n_vocab(m) - 1);
        model_decode_rows(m, t.data(), MAXK, 1, MAXK);
    }
    model_reset(m);
    int il_dn = -1, si_dn = -1;
    for (int si = 0; si < m->n_sched && il_dn < 0; si++)
        if (m->layers[m->sched[si].physical].recurrent) { il_dn = m->sched[si].physical; si_dn = si; }
    if (il_dn < 0) die("no Gated DeltaNet layer");
    layer *ld = &m->layers[il_dn];
    slot_state *st = &m->slots[m->sched[si_dn].slot];
    const int G = m->ssm_groups, S = m->ssm_state, V = m->ssm_vheads, ch = m->ssm_inner + 2 * G * S, K = m->ssm_kernel, hc = m->hc, D = m->n_embd, H = m->ple_hist_len;
    const size_t conv_floats = m->conv_bytes / 4, dn_floats = m->dn_bytes / 4, hist_floats = (size_t)hc * (size_t)D * (size_t)H, pch = (size_t)hc * (size_t)D;
    Hdr h = {};
    memcpy(h.magic, "Q4SNAP01", 8);
    h.K = K; h.G = G; h.S = S; h.V = V; h.inner = m->ssm_inner; h.ch = ch; h.ple_hc = hc; h.ple_D = D; h.ple_K = m->ple_conv_kernel; h.ple_dil = m->ple.ngram; h.ple_H = H;
    h.ple_bf16 = m->ple_conv_type == T_BF16; h.max_keep = MAXK; h.rms_eps = m->rms_eps; h.conv_bytes = m->conv_bytes; h.dn_bytes = m->dn_bytes;
    FILE *f = fopen(out_path, "wb");
    if (!f) die_errno("open %s", out_path);
    put(f, &h, sizeof h);
    put(f, ld->ssm_conv1d, (size_t)ch * (size_t)K * 4);
    put(f, m->layers[m->ple_layer].ple_conv, pch * (size_t)m->ple_conv_kernel * 4);
    for (int i = 0; i < m->n_ctx; i++) m->kv_tokens[i] = rnd_in(0, model_n_vocab(m) - 1);
    fprintf(stderr, "dump: layer %d (Gated DeltaNet: K %d, %d groups, %d heads of %d, %d channels), n-gram layer %d (history %d, K %d, dilation %d, %s conv weights), %d trials\n", il_dn, K, G, V, S, ch,
            m->ple_layer, H, m->ple_conv_kernel, m->ple.ngram, h.ple_bf16 ? "BF16" : "F16", trials);
    int pos = 0, n_rej = 0, n_keep0 = 0;
    for (int trial = 0; trial < trials; trial++) {
        const int kind = trial & 1; // 0: the DeltaNet layer, 1: the n-gram layer
        const int n = rnd_in(1, 24);
        const int keep = rnd_in(0, 7) == 0 ? 0 : rnd_in(1, std::min(n, MAXK));
        if (keep == 0) n_keep0++;
        const int j = keep > 0 && (rnd() & 1) ? rnd_in(1, keep) : 0;
        n_rej += j > 0;
        const int32_t tag[5] = {kind, n, keep, j, pos};
        put(f, tag, sizeof tag);
        m->arena_used = 0;
        if (kind == 0) {
            std::vector<float> x((size_t)n * (size_t)D), out((size_t)n * (size_t)D), cb((const float *)st->conv_state, (const float *)st->conv_state + conv_floats), db((const float *)st->dn_state, (const float *)st->dn_state + dn_floats);
            for (auto &v : x) v = rnd_f();
            Cap cap;
            m->q4_tap = cap_tap;
            m->q4_tap_ctx = &cap;
            model_attn_linear(m, ld, st, x.data(), n, keep, out.data());
            m->q4_tap = nullptr;
            put_v(f, cb); put_v(f, db);
            put_v(f, cap.qkv); put_v(f, cap.beta); put_v(f, cap.gamma); put_v(f, cap.conv); put_v(f, cap.out);
            put(f, st->conv_snap, (size_t)keep * m->conv_bytes);
            put(f, st->dn_snap, (size_t)keep * m->dn_bytes);
            put(f, st->conv_state, m->conv_bytes);
            put(f, st->dn_state, m->dn_bytes);
            if (j) { // the engine's own restore of the slot (the state ops of its kind: gdn_restore, src/state.c), then the state it leaves is written
                state_ops_for(st->kind)->restore(m, st, j);
                put(f, st->conv_state, m->conv_bytes);
                put(f, st->dn_state, m->dn_bytes);
            }
        } else {
            std::vector<float> res((size_t)n * pch), key((size_t)n * pch), value((size_t)n * (size_t)D), gate((size_t)n * (size_t)hc), norm((size_t)n * pch);
            for (auto &v : res) v = rnd_f();
            const std::vector<float> res_in = res, hb(m->ple_hist, m->ple_hist + hist_floats);
            ple_probe probe = {key.data(), value.data(), gate.data(), norm.data()};
            m->ple_probe = &probe;
            model_q4_ple_op(m, m->ple_layer, res.data(), n, pos, keep);
            m->ple_probe = nullptr;
            put_v(f, hb); put_v(f, res_in); put_v(f, value); put_v(f, gate); put_v(f, norm); put_v(f, res);
            put(f, m->ple_snap, (size_t)keep * hist_floats * 4);
            put(f, m->ple_hist, hist_floats * 4);
            if (j) { // the engine's own restore (m->arch->extra->restore: ple_restore, src/model_qwen4.c), then the history it leaves is written
                m->arch->extra->restore(m, j);
                put(f, m->ple_hist, hist_floats * 4);
            }
        }
        pos += n - j;
        if (pos + 24 > m->n_ctx) pos = 0;
    }
    fclose(f);
    fprintf(stderr, "dump: %d trials written to %s (%d rejections, %d without rollback points)\n", trials, out_path, n_rej, n_keep0);
    return 0;
}

// ---- the check -------------------------------------------------------------------------------------------------------------------------------------------------
static int failures, checks;
static int bad_by_name[32];
static double worst[32];
static const char *names[32];
static int n_names;
static int name_id(const char *s) {
    for (int i = 0; i < n_names; i++) if (!strcmp(names[i], s)) return i;
    names[n_names] = s;
    return n_names++;
}
static void ok_exact(const char *what, const void *want, const void *got, size_t bytes, int trial) {
    const int id = name_id(what);
    checks++;
    if (memcmp(want, got, bytes)) {
        failures++;
        if (bad_by_name[id]++ < 3) fprintf(stderr, "FAIL trial %d: %s differs (bit for bit)\n", trial, what);
    }
}
static void ok_close(const char *what, const float *want, const float *got, size_t n, int trial, double limit = 1e-5) {
    const int id = name_id(what);
    checks++;
    double d = 0, mx = 0;
    bool finite = true;
    for (size_t i = 0; i < n; i++) {
        if (!std::isfinite(got[i])) finite = false;
        d = std::max(d, std::fabs((double)got[i] - (double)want[i]));
        mx = std::max(mx, std::fabs((double)want[i]));
    }
    const double rel = mx > 0 ? d / mx : d;
    worst[id] = std::max(worst[id], finite ? rel : INFINITY);
    if (!finite || rel > limit) {
        failures++;
        if (bad_by_name[id]++ < 3) fprintf(stderr, "FAIL trial %d: %s max diff / max value %.2e (limit %.0e)\n", trial, what, rel, limit);
    }
}
template <class T> static T *shared(size_t n) {
    T *p = (T *)sy_alloc_shared((n ? n : 1) * sizeof(T));
    if (!p) die("sy_alloc_shared of %zu values", n);
    memset(p, 0, (n ? n : 1) * sizeof(T));
    return p;
}
template <class T> static T *shared_from(const std::vector<T> &v) {
    T *p = shared<T>(v.size());
    memcpy(p, v.data(), v.size() * sizeof(T));
    return p;
}

struct DnState {
    float *conv, *dn;
};

static int check_mode(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die_errno("open %s", path);
    Hdr h;
    get(f, &h, sizeof h);
    if (memcmp(h.magic, "Q4SNAP01", 8)) die("%s is not a dump", path);
    const int K = h.K, G = h.G, S = h.S, V = h.V, ch = h.ch, hc = h.ple_hc, D = h.ple_D, H = h.ple_H, pK = h.ple_K, dil = h.ple_dil;
    const size_t convf = h.conv_bytes / 4, dnf = h.dn_bytes / 4, histf = (size_t)hc * (size_t)D * (size_t)H, pch = (size_t)hc * (size_t)D;
    std::vector<float> wv, wp;
    get_v(f, wv, (size_t)ch * (size_t)K);
    get_v(f, wp, pch * (size_t)pK);
    float *w_conv = shared_from(wv), *w_ple = shared_from(wp);
    const float l2_eps = h.rms_eps / (float)S, l2_post = 1.0f / sqrtf((float)S);
    const int MAXK = h.max_keep;
    // the carried GPU states (checks ii): never reset to the CPU's
    float *c_conv = shared<float>(convf), *c_dn = shared<float>(dnf), *c_hist = shared<float>(histf);
    float *snap_conv = shared<float>(convf * MAXK), *snap_dn = shared<float>(dnf * MAXK), *snap_hist = shared<float>(histf * MAXK);
    int trial = 0, n_dn = 0, n_ple = 0, n_rb = 0;
    int32_t tag[5];
    while (fread(tag, sizeof tag, 1, f) == 1) {
        const int kind = tag[0], n = tag[1], keep = tag[2], j = tag[3];
        if (kind == 0) {
            n_dn++;
            std::vector<float> cb, db, qkv, beta, gamma, conv, out, csn, dsn, ca, da;
            get_v(f, cb, convf); get_v(f, db, dnf); get_v(f, qkv, (size_t)n * (size_t)ch); get_v(f, beta, (size_t)n * (size_t)V); get_v(f, gamma, (size_t)n * (size_t)V);
            get_v(f, conv, (size_t)n * (size_t)ch); get_v(f, out, (size_t)n * (size_t)h.inner);
            get_v(f, csn, convf * (size_t)keep); get_v(f, dsn, dnf * (size_t)keep); get_v(f, ca, convf); get_v(f, da, dnf);
            std::vector<float> rc, rd; // the state the engine's restore left (j > 0)
            if (j > 0) { get_v(f, rc, convf); get_v(f, rd, dnf); }
            float *dqkv = shared_from(qkv), *dbeta = shared_from(beta), *dgamma = shared_from(gamma), *dconv = shared_from(conv), *dconv_out = shared<float>((size_t)n * (size_t)ch), *dout = shared<float>((size_t)n * (size_t)h.inner);
            // (i) from the CPU's state, on the CPU's inputs
            {
                float *sc = shared_from(cb), *sd = shared_from(db);
                if (keep > 0) sk_conv_snap(dqkv, sc, snap_conv, n, ch, K, keep);
                sk_conv(dqkv, sc, w_conv, dconv_out, n, ch, K, 2 * G, S, l2_eps, l2_post);
                sk_gdn_snap(sd, dconv, dgamma, dbeta, dout, n, G, V, ch, snap_dn, keep);
                sk_wait();
                ok_close("deltanet: the conv output (kernel rule)", conv.data(), dconv_out, conv.size(), trial);
                if (keep > 0) ok_exact("deltanet: the conv rollback points == CPU's", csn.data(), snap_conv, convf * (size_t)keep * 4, trial);
                ok_exact("deltanet: the conv state after == CPU's", ca.data(), sc, convf * 4, trial);
                ok_close("deltanet: the output (kernel rule)", out.data(), dout, out.size(), trial);
                if (keep > 0) ok_close("deltanet: the state rollback points ~ CPU's (kernel rule)", dsn.data(), snap_dn, dnf * (size_t)keep, trial);
                ok_close("deltanet: the state after ~ CPU's (kernel rule)", da.data(), sd, dnf, trial);
                sy_free(sc); sy_free(sd);
                if (j > 0) { // the engine's restore (read from the dump) == the first n - j tokens run from the CPU's state before
                    float *pc = shared_from(cb), *pd = shared_from(db);
                    const int r = n - j;
                    float *ro = shared<float>((size_t)std::max(r, 1) * (size_t)ch), *go = shared<float>((size_t)std::max(r, 1) * (size_t)h.inner);
                    sk_conv(dqkv, pc, w_conv, ro, r, ch, K, 2 * G, S, l2_eps, l2_post);
                    sk_gdn(pd, ro, dgamma, dbeta, go, r, G, V, ch);
                    sk_wait();
                    ok_exact("deltanet: the engine's restore == the first n - j tokens (conv state)", rc.data(), pc, convf * 4, trial);
                    ok_close("deltanet: the engine's restore ~ the first n - j tokens (state, kernel rule)", rd.data(), pd, dnf, trial);
                    sy_free(pc); sy_free(pd); sy_free(ro); sy_free(go);
                }
            }
            // (ii) the carried state: the batch with rollback points, then the rollback, against the first n - j tokens from the state before
            {
                float *pre_c = shared<float>(convf), *pre_d = shared<float>(dnf);
                memcpy(pre_c, c_conv, convf * 4);
                memcpy(pre_d, c_dn, dnf * 4);
                if (keep > 0) sk_conv_snap(dqkv, c_conv, snap_conv, n, ch, K, keep);
                sk_conv(dqkv, c_conv, w_conv, dconv_out, n, ch, K, 2 * G, S, l2_eps, l2_post);
                sk_gdn_snap(c_dn, dconv_out, dgamma, dbeta, dout, n, G, V, ch, snap_dn, keep);
                sk_wait();
                if (j > 0) {
                    n_rb++;
                    memcpy(c_conv, snap_conv + (size_t)(j - 1) * convf, convf * 4); // the restore (gdn_restore)
                    memcpy(c_dn, snap_dn + (size_t)(j - 1) * dnf, dnf * 4);
                    const int r = n - j; // the reference: the first r tokens from the state before (no rollback points)
                    float *rc_out = shared<float>((size_t)std::max(r, 1) * (size_t)ch), *rg_out = shared<float>((size_t)std::max(r, 1) * (size_t)h.inner);
                    // the first r rows of the batch are the first r rows of the arrays (row-major [n][..])
                    sk_conv(dqkv, pre_c, w_conv, rc_out, r, ch, K, 2 * G, S, l2_eps, l2_post);
                    sk_gdn(pre_d, rc_out, dgamma, dbeta, rg_out, r, G, V, ch);
                    sk_wait();
                    ok_exact("deltanet: after a rollback the conv state == the first n - j tokens, bit for bit", pre_c, c_conv, convf * 4, trial);
                    ok_exact("deltanet: after a rollback the state == the first n - j tokens, bit for bit", pre_d, c_dn, dnf * 4, trial);
                    sy_free(rc_out); sy_free(rg_out);
                }
                sy_free(pre_c); sy_free(pre_d);
            }
            sy_free(dqkv); sy_free(dbeta); sy_free(dgamma); sy_free(dconv); sy_free(dconv_out); sy_free(dout);
        } else {
            n_ple++;
            std::vector<float> hb, res_in, value, gate, norm, res_out, snaps, ha;
            get_v(f, hb, histf); get_v(f, res_in, (size_t)n * pch); get_v(f, value, (size_t)n * (size_t)D); get_v(f, gate, (size_t)n * (size_t)hc); get_v(f, norm, (size_t)n * pch);
            get_v(f, res_out, (size_t)n * pch); get_v(f, snaps, histf * (size_t)keep); get_v(f, ha, histf);
            std::vector<float> hr; // the history the engine's restore left (j > 0)
            if (j > 0) get_v(f, hr, histf);
            float *dvalue = shared_from(value), *dgate = shared_from(gate), *dnorm = shared_from(norm);
            { // (i)
                float *dres = shared_from(res_in), *dh = shared_from(hb);
                sk_ple_conv_snap(dres, dnorm, dvalue, dgate, dh, w_ple, n, hc, D, pK, dil, H, h.ple_bf16, snap_hist, keep);
                sk_wait();
                ok_close("n-gram: the residual (kernel rule)", res_out.data(), dres, res_out.size(), trial);
                if (keep > 0) ok_exact("n-gram: the history rollback points == CPU's", snaps.data(), snap_hist, histf * (size_t)keep * 4, trial);
                ok_exact("n-gram: the history after == CPU's", ha.data(), dh, histf * 4, trial);
                sy_free(dres); sy_free(dh);
                if (j > 0 && n - j > 0) { // the engine's restore == the first n - j tokens from the CPU's history before
                    float *dh2 = shared_from(hb), *dr2 = shared_from(res_in);
                    sk_ple_conv(dr2, dnorm, dvalue, dgate, dh2, w_ple, n - j, hc, D, pK, dil, H, h.ple_bf16);
                    sk_wait();
                    ok_exact("n-gram: the engine's restore == the first n - j tokens (history)", hr.data(), dh2, histf * 4, trial);
                    sy_free(dh2); sy_free(dr2);
                } else if (j > 0) {
                    ok_exact("n-gram: the engine's restore of a whole batch == the history before", hr.data(), hb.data(), histf * 4, trial);
                }
            }
            { // (ii)
                float *pre = shared<float>(histf), *dres = shared_from(res_in), *dres2 = shared_from(res_in);
                memcpy(pre, c_hist, histf * 4);
                sk_ple_conv_snap(dres, dnorm, dvalue, dgate, c_hist, w_ple, n, hc, D, pK, dil, H, h.ple_bf16, snap_hist, keep);
                sk_wait();
                if (j > 0) {
                    n_rb++;
                    memcpy(c_hist, snap_hist + (size_t)(j - 1) * histf, histf * 4); // ple_restore
                    const int r = n - j;
                    if (r > 0) sk_ple_conv(dres2, dnorm, dvalue, dgate, pre, w_ple, r, hc, D, pK, dil, H, h.ple_bf16); // the rows are [n][..]: the first r rows are the first r tokens (z is [n][hc])
                    sk_wait();
                    ok_exact("n-gram: after a rollback the history == the first n - j tokens, bit for bit", pre, c_hist, histf * 4, trial);
                }
                sy_free(pre); sy_free(dres); sy_free(dres2);
            }
            sy_free(dvalue); sy_free(dgate); sy_free(dnorm);
        }
        trial++;
    }
    fclose(f);
    fprintf(stderr, "\n%d trials (%d DeltaNet, %d n-gram, %d with a rollback), %d checks\n", trial, n_dn, n_ple, n_rb, checks);
    for (int i = 0; i < n_names; i++) fprintf(stderr, "  %-92s %s\n", names[i], bad_by_name[i] ? "FAIL" : "ok");

    for (int i = 0; i < n_names; i++)
        if (worst[i] > 0) fprintf(stderr, "  worst max diff / max value: %-70s %.2e\n", names[i], worst[i]);
    fprintf(stderr, failures ? "sycl_q4snap: %d of %d checks FAILED\n" : "sycl_q4snap: %d checks, PASS\n", failures ? failures : checks, checks);
    return failures ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc >= 4 && !strcmp(argv[1], "dump")) {
        if (access(argv[2], R_OK)) { fprintf(stderr, "no %s: skipped\n", argv[2]); return 77; }
        return dump_mode(argv[2], argv[3], argc > 4 ? atoi(argv[4]) : 400, argc > 5 ? (unsigned)atoi(argv[5]) : 1);
    }
    if (argc == 3 && !strcmp(argv[1], "check")) return check_mode(argv[2]);
    fprintf(stderr, "usage: test_sycl_q4snap dump MODEL.gguf FILE [TRIALS [SEED]] | check FILE\n");
    return 2;
}
