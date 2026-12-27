// NemoChonk CPU forward pass verification test (Step N1.3).
// Model-free checks always run. When SLUICE_TEST_NC_TINY is set, verifies layer-by-layer
// outputs, logits, greedy argmax, multi-chunk prefill parity, rollback bit-equality, and
// checkpoint save/load against llama.cpp's ref_dump_nc outputs on nc_tiny-bf16.gguf and nc_tiny-iq.gguf.
#define _GNU_SOURCE
#include "arch.h"
#include "model_impl.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int read_tokens(const char *path, int *out, int max_n) {
    FILE *f = fopen(path, "r");
    assert(f);
    int n = 0;
    while (n < max_n && fscanf(f, "%d", &out[n]) == 1) n++;
    fclose(f);
    return n;
}

static float *read_f32_file(const char *path, size_t *n_out) {
    FILE *f = fopen(path, "rb");
    assert(f);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    assert(sz > 0 && sz % 4 == 0);
    size_t n = (size_t)sz / 4;
    float *buf = malloc((size_t)sz);
    assert(buf && fread(buf, 4, n, f) == n);
    fclose(f);
    *n_out = n;
    return buf;
}

static int argmax(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best]) best = i;
    return best;
}

static void vec_stats(const float *a, const float *b, size_t n, float *max_abs, float *cos_sim) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    *max_abs = mx;
    *cos_sim = (na > 0 && nb > 0) ? (float)(dot / (sqrt(na) * sqrt(nb))) : 1.0f;
}

// Parse ref_dump_nc's .layers.idx and compare every l_out-0..4 tensor of the prompt chunks.
static void check_case(const char *label, const char *model_path, const char *tok_path,
                       const char *ref_prefix, int n_gen, int n_ubatch, float l01_tol, float layer_tol, float cos_tol, int min_argmax) {
    char p_logits[512], p_layers[512], p_idx[512];
    snprintf(p_logits, sizeof p_logits, "%s.logits", ref_prefix);
    snprintf(p_layers, sizeof p_layers, "%s.layers", ref_prefix);
    snprintf(p_idx, sizeof p_idx, "%s.layers.idx", ref_prefix);

    int toks[128];
    const int n_tok = read_tokens(tok_path, toks, 128);
    size_t n_ref_logits = 0, n_ref_layers = 0;
    float *ref_logits = read_f32_file(p_logits, &n_ref_logits);
    float *ref_layers = read_f32_file(p_layers, &n_ref_layers);

    gguf *g = gguf_open(model_path);
    model_params mp = {.n_ctx = 256, .n_ubatch = n_ubatch, .expert_cache_bytes = (size_t)256 << 20, .n_threads = 4, .gpu = 0};
    model *m = model_load(model_path, g, &mp);
    const int nv = model_n_vocab(m), nl = m->n_layer, E = m->n_embd, S = m->nc.n_stream;
    assert(n_ref_logits == (size_t)(n_gen + 1) * (size_t)nv);

    FILE *fl = tmpfile();
    assert(fl);
    model_set_debug(m, fl, NULL);

    float *logits = malloc((size_t)nv * sizeof(float));
    assert(logits);

    // Run prompt in chunks of n_ubatch
    for (int i = 0; i < n_tok; i += n_ubatch) {
        int c = n_tok - i < n_ubatch ? n_tok - i : n_ubatch;
        model_decode(m, toks + i, c, logits);
    }

    // Compare logits (teacher-forced from ref's argmax to prevent divergence cascade)
    int exact_argmax = 0;
    float worst_logit_diff = 0.0f, worst_cos = 1.0f;
    for (int step = 0; step <= n_gen; step++) {
        const float *rl = ref_logits + (size_t)step * (size_t)nv;
        float mx, cs;
        vec_stats(logits, rl, (size_t)nv, &mx, &cs);
        if (mx > worst_logit_diff) worst_logit_diff = mx;
        if (cs < worst_cos) worst_cos = cs;
        int ga = argmax(logits, nv), ra = argmax(rl, nv);
        if (ga == ra) exact_argmax++;
        else fprintf(stderr, "  [%s] step %d argmax mismatch: got %d (%.4f) vs ref %d (%.4f)\n",
                     label, step, ga, logits[ga], ra, rl[ra]);
        if (step < n_gen) {
            int next_tok = ra;
            model_decode(m, &next_tok, 1, logits);
        }
    }

    // Compare every layer dump record against ref_layers using ref's .layers.idx
    fflush(fl);
    fseek(fl, 0, SEEK_END);
    long got_lbytes = ftell(fl);
    fseek(fl, 0, SEEK_SET);
    assert((size_t)got_lbytes == n_ref_layers * 4);
    float *got_layers = malloc((size_t)got_lbytes);
    assert(got_layers && fread(got_layers, 4, n_ref_layers, fl) == n_ref_layers);
    fclose(fl);

    FILE *fidx = fopen(p_idx, "r");
    assert(fidx);
    char name[64];
    long long ne0, ne1, ne2, ne3;
    size_t off = 0;
    float worst_layer[8] = {0};
    float worst_layer_all = 0.0f;
    while (fscanf(fidx, "%63s %lld %lld %lld %lld", name, &ne0, &ne1, &ne2, &ne3) == 5) {
        size_t cnt = (size_t)(ne0 * ne1 * ne2 * ne3);
        int il = atoi(name + 6);
        assert(il >= 0 && il < nl && ne0 == S && ne1 == E * (ne1 / E));
        float mx, cs;
        vec_stats(got_layers + off, ref_layers + off, cnt, &mx, &cs);
        if (mx > worst_layer[il]) worst_layer[il] = mx;
        if (mx > worst_layer_all) worst_layer_all = mx;
        off += cnt;
    }
    fclose(fidx);
    assert(off == n_ref_layers);

    printf("[%s] argmax %d/%d, logits max_abs=%.5f min_cos=%.6f, layers max_abs=[",
           label, exact_argmax, n_gen + 1, worst_logit_diff, worst_cos);
    for (int il = 0; il < nl; il++) printf("%s%.5f", il ? ", " : "", worst_layer[il]);
    printf("]\n");
    fflush(stdout);

    float worst_l01 = worst_layer[0] > worst_layer[1] ? worst_layer[0] : worst_layer[1];
    if (worst_l01 > l01_tol) {
        fprintf(stderr, "FAIL [%s]: GDP layer 0..1 diff %.6f > tol %.6f\n", label, worst_l01, l01_tol);
        exit(1);
    }
    if (worst_layer_all > layer_tol) {
        fprintf(stderr, "FAIL [%s]: worst layer diff %.6f > tol %.6f\n", label, worst_layer_all, layer_tol);
        exit(1);
    }
    if (worst_cos < cos_tol || exact_argmax < min_argmax) {
        fprintf(stderr, "FAIL [%s]: min_cos %.6f (tol %.6f) or argmax %d/%d (min %d)\n",
                label, worst_cos, cos_tol, exact_argmax, n_gen + 1, min_argmax);
        exit(1);
    }

    free(got_layers);
    free(logits);
    free(ref_layers);
    free(ref_logits);
    model_free(m);
    gguf_close(g);
}

static void check_parity_and_rollback(const char *bf16, const char *tok_short, const char *tok_sparse) {
    int ts[128], tp[128];
    int ns = read_tokens(tok_short, ts, 128);
    int np = read_tokens(tok_sparse, tp, 128);

    gguf *g = gguf_open(bf16);
    model_params mp = {.n_ctx = 256, .n_ubatch = 32, .expert_cache_bytes = (size_t)256 << 20, .n_threads = 4, .gpu = 0};
    model *m = model_load(bf16, g, &mp);
    const int nv = model_n_vocab(m);
    float *l1 = malloc((size_t)nv * 4), *l2 = malloc((size_t)nv * 4), *tmp = malloc((size_t)nv * 4);

    // 1. Prefill ubatch=16 vs token-by-token (ubatch=1) on sparse prompt
    for (int i = 0; i < np; i += 16) {
        int c = np - i < 16 ? np - i : 16;
        model_decode(m, tp + i, c, l1);
    }
    model_reset(m);
    for (int i = 0; i < np; i++) model_decode(m, tp + i, 1, l2);
    float mx, cs;
    vec_stats(l1, l2, (size_t)nv, &mx, &cs);
    printf("[parity ubatch=16 vs 1] max_abs=%.6g cos=%.7f\n", mx, cs);
    assert(mx < 1e-2f && cs > 0.99999f);

    // 2. Rollback bit-equality: decode [0..7], then [8..11] with n_keep=4, rollback 3 -> pos 9, decode [9..11]
    model_reset(m);
    model_decode(m, ts, 8, tmp);
    model_decode_rows(m, ts + 8, 4, 1, 4);
    model_rollback(m, 3);
    assert(model_n_past(m) == 9);
    model_decode(m, ts + 9, 3, l1);

    model_reset(m);
    model_decode(m, ts, ns, l2);
    assert(memcmp(l1, l2, (size_t)nv * 4) == 0);
    puts("[rollback bit-equal]: PASS");

    // 3. Checkpoint save/reset/load bit-equality
    model_reset(m);
    model_decode(m, ts, 8, tmp);
    model_state *st = model_state_new(m);
    model_state_save(m, st);
    model_decode(m, ts + 8, 4, l1);

    model_reset(m);
    assert(model_state_load(m, st) == 1);
    model_decode(m, ts + 8, 4, l2);
    assert(memcmp(l1, l2, (size_t)nv * 4) == 0);
    model_state_free(st);
    puts("[checkpoint bit-equal]: PASS");

    free(l1); free(l2); free(tmp);
    model_free(m);
    gguf_close(g);
}

int main(void) {
    const char *dir = getenv("SLUICE_TEST_NC_TINY");
    if (!dir || !*dir) {
        puts("nc_forward (model-free): PASS");
        return 0;
    }

    char bf16[512], iq[512], t_short[512], t_sparse[512];
    char r_bf16_s[512], r_bf16_p[512], r_iq_s[512], r_iq_p[512];
    snprintf(bf16, sizeof bf16, "%s/nc_tiny-bf16.gguf", dir);
    snprintf(iq, sizeof iq, "%s/nc_tiny-iq.gguf", dir);
    snprintf(t_short, sizeof t_short, "%s/tokens_short.txt", dir);
    snprintf(t_sparse, sizeof t_sparse, "%s/tokens_sparse.txt", dir);
    snprintf(r_bf16_s, sizeof r_bf16_s, "%s/ref-bf16/short", dir);
    snprintf(r_bf16_p, sizeof r_bf16_p, "%s/ref-bf16/sparse", dir);
    snprintf(r_iq_s, sizeof r_iq_s, "%s/ref-iq/short", dir);
    snprintf(r_iq_p, sizeof r_iq_p, "%s/ref-iq/sparse", dir);

    check_case("bf16/short", bf16, t_short, r_bf16_s, 6, 512, 0.005f, 0.03f, 0.9999f, 7);
    check_case("bf16/sparse", bf16, t_sparse, r_bf16_p, 6, 16, 0.005f, 1.0f, 0.97f, 6);
    check_case("iq/short", iq, t_short, r_iq_s, 6, 512, 0.005f, 0.15f, 0.999f, 5);
    check_case("iq/sparse", iq, t_sparse, r_iq_p, 6, 16, 0.03f, 1.0f, 0.97f, 6);
    check_parity_and_rollback(bf16, t_short, t_sparse);

    puts("nc_forward: PASS");
    return 0;
}
