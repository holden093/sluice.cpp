// Q4.4, rule 5 of docs/dev/testing.md ("Qwen4 reference: noise floor and thresholds"): every layer of qwen4exp, run on its own from the oracle's residual at its
// input, and the named tensors of that layer compared with the oracle's. A layer fed from the oracle does not accumulate drift, so each layer has to agree
// with the reference by itself, and the first tensor that deviates names the operator that is wrong.
//
// usage: test_q4_layers MODEL_PART1 ORACLE_DIR OUT_PREFIX
// The prompt is the oracle's p37: the 37 prompt tokens followed by the 16 greedy tokens (the argmax of the first 16 logit vectors), 53 tokens in one batch, so a layer
// sees the same tokens as the oracle's 17 decode calls together. Layer 1 holds the n-gram (PLE) operator, which is not built yet: its input is not the residual of the
// layer before, so the layer is skipped and the oracle's own record stands in for it in the dumps. The last layer computes its MoE for the last row only, as the
// reference's graph does.
// Writes OUT_PREFIX.layers (+ .layers.idx) and .experts: the dumps of sluice's layers, in the format ref_compare reads (tests/test_q4_layers.sh judges them with it).
// The named tensors (hc_norm, hc_gate, hc_mixed, hc_inject, hc_combine of both mixers) are compared on the 37 prompt tokens, as per-token cosines, and the layer
// outputs on all 53 tokens. A tensor must deviate by no more than the layer 0 noise of rule 5(b) (a median deviation of 1e-5, a p1 deviation of 3e-4); a layer's
// output must have a median deviation within it, but its p1 is the noise of the routing (one token whose 8th and 9th expert swap: 8e-4 to 1e-3 at three layers) and is judged by
// ref_compare against the noise dumps, like the reference's own noise (tests/test_q4_layers.sh).
// Optional 4th argument FIRST:LAST runs only those layers (the mutation runs).
#define _GNU_SOURCE
#include "../src/model_impl.h"
#include "../src/util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NL 40
#define D 2048
#define HC 4
#define N_PROMPT 37
#define N_GEN 16
#define N_ALL (N_PROMPT + N_GEN)
#define N_CALLS (1 + N_GEN)
#define LIMIT_MEDIAN 1e-5
#define LIMIT_P1 3e-4

static int checks, failures;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); failures++; } } while (0)

static void *slurp(const char *dir, const char *name, size_t *bytes) {
    char path[600];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) die("open %s", path);
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *p = xmalloc((size_t)n + 1);
    if (fread(p, 1, (size_t)n, f) != (size_t)n) die("read %s", path);
    p[n] = 0;
    fclose(f);
    if (bytes) *bytes = (size_t)n;
    return p;
}

// ---- the oracle -------------------------------------------------------------------------------------------------------------------------------------------

typedef struct { char name[48]; long ne[4]; size_t bytes, offset; } orec;

// Parses an idx file: "name ne0 ne1 ne2 ne3" (layers: the offsets follow from the sizes) or "name ne0 ne1 ne2 ne3 bytes offset" (tensors).
static orec *read_idx(const char *dir, const char *file, int with_offsets, int *n_out) {
    char *text = slurp(dir, file, NULL);
    orec *r = xmalloc(sizeof(orec) * 20000);
    int n = 0;
    size_t cum = 0;
    for (char *line = strtok(text, "\n"); line; line = strtok(NULL, "\n")) {
        orec *o = &r[n];
        long b = 0, off = 0;
        const int got = sscanf(line, "%47s %ld %ld %ld %ld %ld %ld", o->name, &o->ne[0], &o->ne[1], &o->ne[2], &o->ne[3], &b, &off);
        if (got < 5) continue;
        if (with_offsets) { o->bytes = (size_t)b; o->offset = (size_t)off; }
        else { o->bytes = (size_t)(o->ne[0] * o->ne[1] * o->ne[2] * o->ne[3]) * 4; o->offset = cum; cum += o->bytes; }
        n++;
    }
    *n_out = n;
    return r;
}

static double cosine(const float *a, const float *b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; i++) { dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
    if (na == 0 && nb == 0) return 1.0;
    return na > 0 && nb > 0 ? dot / sqrt(na * nb) : 0.0;
}

static int cmp_d(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

// The deviations 1 - cosine of the per-token cosines c[0..n): at the median and at the 1st percentile of the cosine (the sorted value at floor(0.01 * (n - 1)),
// the minimum for fewer than 101 tokens), as ref_compare takes them.
static void dev_of(double *c, int n, double *med, double *p1) {
    qsort(c, (size_t)n, sizeof *c, cmp_d);
    *med = 1.0 - c[n / 2];
    *p1 = 1.0 - c[(int)(0.01 * (double)(n - 1))];
}

// ---- the taps ----------------------------------------------------------------------------------------------------------------------------------------------

typedef struct { char name[16]; float *data; int n, width; } tap_rec;
typedef struct { tap_rec r[16]; int n; } taps;

static void tap_fn(void *ctx, const char *name, int il, const float *data, int n_tokens, int width) {
    (void)il;
    taps *t = ctx;
    if (t->n >= 16) die("too many taps");
    tap_rec *r = &t->r[t->n++];
    snprintf(r->name, sizeof r->name, "%s", name);
    r->n = n_tokens;
    r->width = width;
    r->data = xmalloc(sizeof(float) * (size_t)n_tokens * (size_t)width);
    memcpy(r->data, data, sizeof(float) * (size_t)n_tokens * (size_t)width);
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) { fprintf(stderr, "usage: test_q4_layers MODEL ORACLE_DIR OUT_PREFIX [FIRST:LAST]\n"); return 2; }
    int first_layer = 0, last_layer = NL - 1;
    if (argc == 5 && sscanf(argv[4], "%d:%d", &first_layer, &last_layer) != 2) die("the layer range is FIRST:LAST");
    const char *model_path = argv[1], *oracle = argv[2], *out_prefix = argv[3];

    // The tokens: the prompt, then the oracle's greedy continuation.
    int ids[N_ALL];
    {
        char *text = slurp(oracle, "p37.ids", NULL), *save;
        int n = 0;
        for (char *tok = strtok_r(text, " \n", &save); tok && n < N_PROMPT; tok = strtok_r(NULL, " \n", &save)) ids[n++] = atoi(tok);
        if (n != N_PROMPT) die("p37.ids has %d ids, expected %d", n, N_PROMPT);
        free(text);
        size_t bytes;
        const float *lg = slurp(oracle, "p37.logits", &bytes);
        const size_t V = 248320;
        if (bytes < (size_t)(N_GEN + 1) * V * 4) die("p37.logits is too short");
        for (int k = 0; k < N_GEN; k++) {
            size_t best = 0;
            for (size_t i = 1; i < V; i++) if (lg[(size_t)k * V + i] > lg[(size_t)k * V + best]) best = i;
            ids[N_PROMPT + k] = (int)best;
        }
        free((void *)lg);
    }

    int n_lrec, n_trec;
    orec *lrec = read_idx(oracle, "p37.layers.idx", 0, &n_lrec);
    orec *trec = read_idx(oracle, "p37.tensors.idx", 1, &n_trec);
    if (n_lrec != N_CALLS * NL) die("the oracle has %d layer records, expected %d", n_lrec, N_CALLS * NL);
    size_t ebytes;
    const float *ldata = slurp(oracle, "p37.layers", NULL);
    const char *tdata = slurp(oracle, "p37.tensors", NULL);
    const int32_t *edata = slurp(oracle, "p37.experts", &ebytes);
    // The first call's tensor records come before the second ple_embd.
    int first_call_end = n_trec;
    for (int j = 1, ple = 0; j < n_trec; j++) if (!strcmp(trec[j].name, "ple_embd") && ++ple == 1) { first_call_end = j; break; }
    // Where each layer record's routing is in the oracle's experts file (8 ids per token).
    size_t exp_off[N_CALLS * NL];
    {
        size_t o = 0;
        for (int r = 0; r < N_CALLS * NL; r++) { exp_off[r] = o; o += (size_t)(lrec[r].ne[2] * 8); }
        CHECK(o * 4 == ebytes, "the oracle's experts file has %zu bytes, the layer records need %zu", ebytes, o * 4);
    }
#define LREC(call, il) (&lrec[(call) * NL + (il)])
#define LFLOATS(rec) (ldata + (rec)->offset / 4)

    setenv("SLUICE_TEST_QWEN4_STUB", "1", 1); // the forward is not finished (the n-gram layer): model_load runs the model for this test only
    gguf *g = gguf_open(model_path);
    model_params mp = {.n_ctx = 256, .n_ubatch = 64, .expert_cache_bytes = (size_t)6 << 30, .n_threads = 8};
    model *m = model_load(model_path, g, &mp);
    const int ple_layer = m->ple_layer;

    char path[700];
    snprintf(path, sizeof path, "%s.layers", out_prefix);
    FILE *f_layers = fopen(path, "wb");
    snprintf(path, sizeof path, "%s.layers.idx", out_prefix);
    FILE *f_idx = fopen(path, "w");
    snprintf(path, sizeof path, "%s.experts", out_prefix);
    FILE *f_exp = fopen(path, "wb");
    if (!f_layers || !f_idx || !f_exp) die("cannot write the dumps under %s", out_prefix);
    model_set_debug(m, NULL, f_exp);

    float *res_in = xmalloc(sizeof(float) * N_ALL * HC * D), *res = xmalloc(sizeof(float) * N_ALL * HC * D);
    printf("layer tensor             median deviation   p1 deviation   (1 - per-token cosine against the oracle)\n");
    for (int il = first_layer; il <= last_layer; il++) {
        const int last = il == NL - 1;
        if (il == ple_layer) {
            // The n-gram layer is not built: the oracle's record stands in (its rows of all calls, and its routing), the layer is not tested.
            for (int c = 0; c < N_CALLS; c++) {
                const orec *r = LREC(c, il);
                fwrite(LFLOATS(r), 4, (size_t)(r->ne[0] * r->ne[1] * r->ne[2]), f_layers);
                fwrite(edata + exp_off[c * NL + il], 4, (size_t)(r->ne[2] * 8), f_exp);
            }
            fprintf(f_idx, "l_last-%d %d %d %d 1\n", il, D, HC, N_ALL);
            printf("%-5d (the n-gram layer: not tested, the oracle's record stands in)\n", il);
            continue;
        }
        // The input: the oracle's residual after layer il - 1 (the embedding on the streams for layer 0), the prompt call's rows then one row of each decode call.
        if (il == 0) {
            model_q4_embed_rows(m, ids, N_ALL, res_in);
        } else {
            size_t row = 0;
            for (int c = 0; c < N_CALLS; c++) {
                const orec *r = LREC(c, il - 1);
                const size_t toks = (size_t)r->ne[2];
                memcpy(res_in + row * HC * D, LFLOATS(r), toks * HC * D * 4);
                row += toks;
            }
            CHECK(row == N_ALL, "layer %d: the oracle's input has %zu rows", il, row);
        }
        memcpy(res, res_in, sizeof(float) * N_ALL * HC * D);

        taps tp = {.n = 0};
        m->arena_used = 0;
        model_q4_run_layer(m, il, res, N_ALL, 0, last ? N_ALL - 1 : 0, tap_fn, &tp);
        m->arena_used = 0;

        // The named tensors against the oracle's first call (37 tokens): the k-th tap of a name is the k-th record of that name and layer.
        for (int k = 0; k < tp.n; k++) {
            const tap_rec *t = &tp.r[k];
            if (!strcmp(t->name, "l_last")) continue; // compared below, from the layer records
            char want[40];
            snprintf(want, sizeof want, "%s-%d", t->name, il);
            int mine = 0, hit = -1, cnt = 0;
            for (int j = 0; j < k; j++) mine += !strcmp(tp.r[j].name, t->name);
            for (int j = 0; j < first_call_end; j++) if (!strcmp(trec[j].name, want) && cnt++ == mine) hit = j;
            CHECK(hit >= 0, "layer %d: the oracle has no record %s (occurrence %d)", il, want, mine);
            if (hit < 0) continue;
            const orec *r = &trec[hit];
            const int ref_tokens = (int)(r->bytes / 4 / (size_t)t->width);
            CHECK((size_t)ref_tokens * (size_t)t->width * 4 == r->bytes, "layer %d %s: the oracle's record has %zu bytes, a token is %d floats", il, want, r->bytes, t->width);
            if (last && ref_tokens != N_PROMPT) continue; // the reference's last layer crops its rows before the combine: the oracle's one row is the prompt's last token, not comparable
            if (t->n < ref_tokens) continue;
            double c[N_PROMPT], med, p1;
            const float *ref = (const float *)(tdata + r->offset);
            for (int j = 0; j < ref_tokens; j++) c[j] = cosine(t->data + (size_t)j * (size_t)t->width, ref + (size_t)j * (size_t)t->width, t->width);
            dev_of(c, ref_tokens, &med, &p1);
            printf("%-5d %-20s %.3e          %.3e\n", il, want, med, p1);
            CHECK(med <= LIMIT_MEDIAN && p1 <= LIMIT_P1, "layer %d %s deviates: median %.3e (limit %.0e), p1 %.3e (limit %.0e)", il, want, med, LIMIT_MEDIAN, p1, LIMIT_P1);
        }

        // The layer's output against the oracle's records of all calls (the last layer: the last token only).
        {
            double c[N_ALL], med, p1;
            int nt = 0;
            size_t row = 0;
            for (int cl = 0; cl < N_CALLS; cl++) {
                const orec *r = LREC(cl, il);
                const size_t toks = (size_t)r->ne[2];
                const float *rf = LFLOATS(r);
                if (last) {
                    if (cl == N_CALLS - 1) c[nt++] = cosine(res + (size_t)(N_ALL - 1) * HC * D, rf, HC * D);
                } else {
                    for (size_t t = 0; t < toks; t++) c[nt++] = cosine(res + (row + t) * HC * D, rf + t * HC * D, HC * D);
                }
                row += toks;
            }
            dev_of(c, nt, &med, &p1);
            printf("%-5d %-20s %.3e          %.3e   (%d tokens)\n", il, "l_last", med, p1, nt);
            CHECK(med <= LIMIT_MEDIAN, "layer %d output deviates: median %.3e (limit %.0e), p1 %.3e", il, med, LIMIT_MEDIAN, p1);
        }

        // The dumps: the layer's output rows, one record per layer (53 tokens; the last layer one).
        const int rows_out = last ? 1 : N_ALL;
        fwrite(res + (size_t)(N_ALL - rows_out) * HC * D, 4, (size_t)rows_out * HC * D, f_layers);
        fprintf(f_idx, "l_last-%d %d %d %d 1\n", il, D, HC, rows_out);
        for (int k = 0; k < tp.n; k++) free(tp.r[k].data);
    }
    fclose(f_layers);
    fclose(f_idx);
    fclose(f_exp);
    printf(failures ? "q4_layers: %d of %d checks FAILED\n" : "q4_layers: %d checks, PASS\n", failures ? failures : checks, checks);
    model_free(m);
    return failures ? 1 : 0;
}
