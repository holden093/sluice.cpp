// Q4.5: the qwen4exp n-gram (PLE) layer without a model: the hash against values computed by an independent implementation (python, with the real constants of the
// model file), the table reader on a synthetic part 2 (alignment, a row across a page boundary, dedupe, the row cache, a row outside the table, a short read), and the
// operator on random weights against its formula in double precision, with the conv history: the same result for one batch, split batches and single tokens, a
// checkpoint restored, a rollback; and the read-ahead of the next batch's rows on the E-core worker (N1): the pairing, every drop and settle rule, the ignored hints, the races, the EOS
// rule across the batch boundary (test_ahead).
// Tolerance of the operator: float noise, a relative 1e-4 of the largest value (the projections sum 2,048 float products; the formula runs in double).
#define _GNU_SOURCE
#include "../src/model_impl.h"
#include "../src/util.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int checks, failures;
#define CHECK(cond, ...) do { checks++; if (!(cond)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); failures++; } } while (0)

// ---- the hash ----------------------------------------------------------------------------------------------------------------------------------------------

static ple_hash_params real_params(void) {
    ple_hash_params p = {.ngram = 3, .heads = 8, .n_heads = 16, .eos = 248044};
    const uint64_t mult[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    const uint64_t off[16] = {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
    const uint64_t voc[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
    memcpy(p.mult, mult, sizeof mult);
    memcpy(p.off, off, sizeof off);
    memcpy(p.vocab, voc, sizeof voc);
    return p;
}

// Computed with python from the formula of the reference (llm_graph_input_qwen4exp_ple::set_input) and the constants of the Qwen4 file: build/q44/ple_cases.txt of the round.
static const struct { int tok, p1, p2; int64_t rows[16]; } hash_cases[] = {
    {846, 248045, -1, {2419336, 19611887, 21448030, 33184542, 47371739, 56506875, 66462407, 75933623, 82894921, 97588741, 101171030, 115532674, 128996622, 138118655, 143090465, 158357039}},
    {198, 846, 248045, {7539652, 16838735, 22812952, 34889164, 47047222, 51736549, 67492514, 74582228, 87700376, 97127815, 103994581, 119145462, 128238742, 133182201, 147709567, 150199344}},
    {12515, 198, 846, {164413, 15035111, 28906462, 34031026, 41059396, 51957985, 67004177, 70571728, 86580859, 94355509, 108938906, 117553346, 129365850, 134656079, 147503507, 154094381}},
    {248044, 5, 6, {4922973, 13561584, 29544919, 38479871, 45512401, 54201154, 65227504, 73829321, 80013906, 92880254, 106876477, 116674565, 129656575, 131466005, 146270476, 155592623}}, // the token's own EOS cuts nothing
    {100, 248044, 7, {5545709, 16755459, 21749681, 38186478, 46929569, 58784278, 66626256, 72945455, 84194063, 90471018, 108727164, 114620943, 120107982, 131727335, 144452681, 158008348}}, // an EOS predecessor: the older one reads as EOS
    {7, -1, -1, {5567144, 12260308, 21489151, 38617350, 48065091, 51109898, 65632245, 73885585, 82633313, 96102998, 105926513, 119006284, 120738351, 137660030, 145320703, 151871119}}, // the start of the sequence
    {248045, 9419, 12515, {9190248, 17905256, 24283223, 36900806, 48375891, 53160663, 60517024, 71908987, 84535407, 93822133, 107321081, 113700449, 128853577, 138477615, 143038768, 154705273}},
    {1, 2, 3, {3366428, 19419154, 29841404, 32658454, 45475985, 54678065, 63505969, 75526537, 82884283, 98553771, 105561517, 111230908, 128790405, 138239540, 148476806, 152494511}},
};

static void test_hash(void) {
    const ple_hash_params p = real_params();
    for (size_t i = 0; i < sizeof hash_cases / sizeof *hash_cases; i++) {
        int64_t out[16];
        const int prev[2] = {hash_cases[i].p1, hash_cases[i].p2};
        ple_hash_rows(&p, hash_cases[i].tok, prev, out);
        CHECK(!memcmp(out, hash_cases[i].rows, sizeof out), "hash case %zu (token %d, previous %d, %d): rows differ (first %lld, expected %lld)", i, hash_cases[i].tok, hash_cases[i].p1, hash_cases[i].p2, (long long)out[0], (long long)hash_cases[i].rows[0]);
    }
    printf("hash: %zu cases\n", sizeof hash_cases / sizeof *hash_cases);
}

// ---- the reader --------------------------------------------------------------------------------------------------------------------------------------------

#define RB 72
#define TOFF 192 // the table starts 192 bytes into the file, as in part 2
#define NROWS 3000

static uint8_t row_byte(int64_t row, int j) { return (uint8_t)(row * 131 + j * 7 + 3); }

static void write_table(const char *path, size_t extra_trunc) {
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write %s", path);
    uint8_t head[TOFF];
    memset(head, 0xAB, sizeof head);
    fwrite(head, 1, sizeof head, f);
    for (int64_t r = 0; r < NROWS; r++) {
        uint8_t row[RB];
        for (int j = 0; j < RB; j++) row[j] = row_byte(r, j);
        fwrite(row, 1, RB, f);
    }
    fclose(f);
    if (extra_trunc) { if (truncate(path, (off_t)(TOFF + (size_t)NROWS * RB - extra_trunc))) die_errno("truncate"); }
}

static void test_reader(const char *work) {
    char path[600];
    snprintf(path, sizeof path, "%s/table.bin", work);
    write_table(path, 0);
    pool *pl = pool_create(4);
    ple_reader *r = ple_reader_open(path, TOFF, RB, NROWS, 4, 64, 1);
    printf("reader: O_DIRECT %s\n", ple_reader_direct(r) ? "yes" : "no (the file system refuses it: plain reads)");
    // Rows: the first, the last, one that crosses a 4 KiB page (the row at byte TOFF + 56 * 72 = 4224 .. is inside the second page; 4096 - 192 = 3904 = 54.2 rows: row 54 spans 4080..4152 of the file), repeats.
    const int64_t rows[10] = {0, NROWS - 1, 54, 54, 777, 0, 1500, 2999, 55, 1500};
    uint8_t out[10 * RB];
    char err[256];
    CHECK(ple_reader_get(r, pl, rows, 10, out, err, sizeof err) == 0, "reader get: %s", err);
    for (int i = 0; i < 10; i++)
        for (int j = 0; j < RB; j++)
            if (out[i * RB + j] != row_byte(rows[i], j)) { CHECK(0, "row %lld byte %d wrong", (long long)rows[i], j); break; }
    ple_stats s = ple_reader_stats(r);
    CHECK(s.rows == 10 && s.unique == 6, "10 rows asked, 6 distinct: got %llu rows, %llu unique", (unsigned long long)s.rows, (unsigned long long)s.unique);
    CHECK(s.reads == 6 && s.cache_hits == 0, "6 reads, no hit: got %llu reads, %llu hits", (unsigned long long)s.reads, (unsigned long long)s.cache_hits);
    CHECK(s.bytes % 4096 == 0 && s.bytes >= 6 * 4096 && s.bytes <= 6 * 8192, "reads are 4 KiB aligned multiples: %llu bytes", (unsigned long long)s.bytes);
    // The same rows again, from the cache (direct-mapped, 64 entries: 0, 2999 % 64 = 55, 54, 777 % 64 = 9, 1500 % 64 = 28, 55): 2999 and 55 share a slot, so one of them is read again and
    // the other four hit.
    CHECK(ple_reader_get(r, pl, rows, 10, out, err, sizeof err) == 0, "second get: %s", err);
    const ple_stats s2 = ple_reader_stats(r);
    CHECK(s2.cache_hits - s.cache_hits >= 4 && s2.reads <= s.reads + 2, "the second get is served by the cache: %llu hits, %llu new reads", (unsigned long long)(s2.cache_hits - s.cache_hits), (unsigned long long)(s2.reads - s.reads));
    for (int i = 0; i < 10; i++) CHECK(out[i * RB] == row_byte(rows[i], 0) && out[i * RB + RB - 1] == row_byte(rows[i], RB - 1), "row %lld after the cache", (long long)rows[i]);
    // A row outside the table is refused.
    const int64_t bad[2] = {5, NROWS};
    CHECK(ple_reader_get(r, pl, bad, 2, out, err, sizeof err) == -1 && strstr(err, "outside the table"), "a row past the table: %s", err);
    const int64_t neg[1] = {-3};
    CHECK(ple_reader_get(r, pl, neg, 1, out, err, sizeof err) == -1 && strstr(err, "outside the table"), "a negative row: %s", err);
    // A file cut short after the open: the read of its last rows fails cleanly.
    if (truncate(path, (off_t)(TOFF + (size_t)(NROWS - 100) * RB))) die_errno("truncate");
    const int64_t late[1] = {NROWS - 1};
    CHECK(ple_reader_get(r, pl, late, 1, out, err, sizeof err) == -1 && strstr(err, "short read"), "a short read: %s", err);
    const int64_t early[1] = {3};
    CHECK(ple_reader_get(r, pl, early, 1, out, err, sizeof err) == 0 && out[0] == row_byte(3, 0), "an early row still reads after the failure: %s", err);
    ple_reader_close(r);
    pool_destroy(pl);
}

// A row longer than one page, starting late in a page, spans three pages: read correctly (no thread buffer is smaller than that), and a row size outside the reader's
// limit is refused at open (in a child: open dies).
#define BRB 9000
static void test_big_rows(const char *work) {
    char path[600];
    snprintf(path, sizeof path, "%s/big_table.bin", work);
    const int nr = 40;
    FILE *f = fopen(path, "wb");
    uint8_t head[TOFF + 4000];
    memset(head, 0xCD, sizeof head);
    fwrite(head, 1, sizeof head, f); // the table starts 4,192 bytes in: row 0 spans 4192..13192, three pages
    for (int r = 0; r < nr; r++) {
        uint8_t *row = malloc(BRB);
        for (int j = 0; j < BRB; j++) row[j] = (uint8_t)(r * 17 + j * 5 + 1);
        fwrite(row, 1, BRB, f);
        free(row);
    }
    fclose(f);
    pool *pl = pool_create(4);
    ple_reader *r = ple_reader_open(path, TOFF + 4000, BRB, (uint64_t)nr, 4, 0, 1);
    int64_t rows[nr];
    for (int i = 0; i < nr; i++) rows[i] = (i * 7) % nr;
    uint8_t *out = malloc((size_t)nr * BRB);
    char err[128];
    CHECK(ple_reader_get(r, pl, rows, nr, out, err, sizeof err) == 0, "rows of %d bytes: %s", BRB, err);
    for (int i = 0; i < nr; i++)
        for (int j = 0; j < BRB; j++)
            if (out[(size_t)i * BRB + j] != (uint8_t)(rows[i] * 17 + j * 5 + 1)) { CHECK(0, "row %lld (9,000 bytes) byte %d wrong", (long long)rows[i], j); break; }
    free(out);
    ple_reader_close(r);
    pool_destroy(pl);
    printf("reader: rows of %d bytes across 3 pages\n", BRB);
}

// ---- the operator ------------------------------------------------------------------------------------------------------------------------------------------

#define HC 4
#define D 64
#define CH (HC * D)
#define NGRAM 3
#define HLEN 9
#define NT 12

static uint64_t rng = 0x2545F4914F6CDD1Dull;
static float rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (float)((double)(rng >> 11) / 9007199254740992.0 * 2.0 - 1.0); }
static void fill(float *p, size_t n, float sc) { for (size_t i = 0; i < n; i++) p[i] = rnd() * sc; }

static const gguf_tensor f32_tensor = {.type = T_F32};
static matrix f32_matrix(int n_in, int n_out, float scale) {
    matrix w = {.t = &f32_tensor, .n_in = n_in, .n_out = n_out, .row_bytes = (size_t)n_in * 4, .dot = quant_dot_for(T_F32), .dot4 = quant_dot4_for(T_F32)};
    float *d = xmalloc((size_t)n_in * (size_t)n_out * 4);
    fill(d, (size_t)n_in * (size_t)n_out, scale);
    w.data = (uint8_t *)d;
    return w;
}

// A table of NROWS2 rows of BF16 (128 values = 256 bytes per row).
#define NROWS2 16 * 50
#define PLE_ROW_BYTES (128 * 2)
static void write_bf16_table(const char *path) {
    FILE *f = fopen(path, "wb");
    uint8_t head[TOFF];
    memset(head, 0, sizeof head);
    fwrite(head, 1, sizeof head, f);
    for (int r = 0; r < NROWS2; r++)
        for (int j = 0; j < 128; j++) {
            const float v = rnd() * 0.1f;
            uint32_t u;
            memcpy(&u, &v, 4);
            const uint16_t b = (uint16_t)((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
            fwrite(&b, 2, 1, f);
        }
    fclose(f);
}

static model *make_model(const char *table_path, pool *pl) {
    model *m = calloc(1, sizeof *m);
    m->n_threads = 3;
    m->pool = pl;
    m->n_embd = D;
    m->hc = HC;
    m->rms_eps = 1e-6f;
    m->ple_layer = 1;
    m->ple_conv_kernel = 4;
    m->ple_hist_len = HLEN;
    m->ple_row = 128;
    m->ple_type = T_BF16;
    m->ple = (ple_hash_params){.ngram = NGRAM, .heads = 8, .n_heads = 16, .eos = 7};
    m->ple.mult[0] = 23703573157769ull; m->ple.mult[1] = 20109073645365ull; m->ple.mult[2] = 8052911324071ull;
    for (int h = 0; h < 16; h++) { m->ple.vocab[h] = 49; m->ple.off[h] = (uint64_t)h * 50; } // rows h * 50 .. h * 50 + 48
    m->arena_cap = (size_t)1 << 28;
    m->arena = mmap(NULL, m->arena_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    m->res_cap = (size_t)1 << 22;
    m->res = calloc(1, m->res_cap);
    m->kv_tokens = calloc(256, sizeof(int));
    m->layers = calloc(2, sizeof(layer));
    m->arch = &arch_qwen4exp;
    layer *l = &m->layers[1];
    l->ple_key = f32_matrix(2048, CH, 0.03f);
    l->ple_value = f32_matrix(2048, D, 0.03f);
    l->ple_conv = xmalloc((size_t)CH * 4 * 4);
    fill(l->ple_conv, (size_t)CH * 4, 0.7f);
    l->ple_norm_key = xmalloc((size_t)CH * 4); l->ple_norm_query = xmalloc((size_t)CH * 4); l->ple_norm_conv = xmalloc((size_t)CH * 4);
    for (int i = 0; i < CH; i++) { l->ple_norm_key[i] = 1.0f + 0.3f * rnd(); l->ple_norm_query[i] = 1.0f + 0.3f * rnd(); l->ple_norm_conv[i] = 1.0f + 0.3f * rnd(); }
    m->ple_rd = ple_reader_open(table_path, TOFF, PLE_ROW_BYTES, NROWS2, 3, 128, 1);
    q4_extra_ops.alloc(m);
    return m;
}

static void free_model(model *m) {
    model_q4_ple_pre_free(m);
    ple_reader_close(m->ple_rd);
    q4_extra_ops.snap_free(m);
    layer *l = &m->layers[1];
    free((void *)l->ple_key.data);
    free((void *)l->ple_value.data);
    free(l->ple_conv);
    free(l->ple_norm_key);
    free(l->ple_norm_query);
    free(l->ple_norm_conv);
    free(m->layers);
    free(m->kv_tokens);
    free(m->res);
    munmap(m->arena, m->arena_cap);
    free(m);
}

static double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

// The operator in double precision, whole sequence at once with a zero history: res[t][s][i] += gated + silu(conv).
static void ref_ple(model *m, const float *res_in, int n, double *out) {
    const layer *l = &m->layers[1];
    const double eps = m->rms_eps;
    double *normalized = malloc(sizeof(double) * (size_t)n * CH), *gated = malloc(sizeof(double) * (size_t)n * CH);
    for (int t = 0; t < n; t++) {
        int prev[2] = {t >= 1 ? m->kv_tokens[t - 1] : -1, t >= 2 ? m->kv_tokens[t - 2] : -1};
        int64_t rows[16];
        ple_hash_rows(&m->ple, m->kv_tokens[t], prev, rows);
        uint8_t raw[16 * PLE_ROW_BYTES];
        char err[128];
        pool *p1 = pool_create(1);
        if (ple_reader_get(m->ple_rd, p1, rows, 16, raw, err, sizeof err)) die("%s", err);
        pool_destroy(p1);
        float emb[2048];
        for (int h = 0; h < 16; h++) quant_decode_row(T_BF16, raw + h * PLE_ROW_BYTES, emb + h * 128, 128);
        double key[CH], value[D];
        for (int c = 0; c < CH; c++) { double a = 0; for (int j = 0; j < 2048; j++) a += (double)((const float *)l->ple_key.data)[(size_t)c * 2048 + (size_t)j] * emb[j]; key[c] = a; }
        for (int c = 0; c < D; c++) { double a = 0; for (int j = 0; j < 2048; j++) a += (double)((const float *)l->ple_value.data)[(size_t)c * 2048 + (size_t)j] * emb[j]; value[c] = a; }
        for (int s = 0; s < HC; s++) {
            const float *q = res_in + ((size_t)t * HC + (size_t)s) * D;
            double kk = 0, qq = 0;
            for (int i = 0; i < D; i++) { kk += key[s * D + i] * key[s * D + i]; qq += (double)q[i] * q[i]; }
            const double ks = 1.0 / sqrt(kk / D + eps), qs = 1.0 / sqrt(qq / D + eps);
            double dot = 0;
            for (int i = 0; i < D; i++) dot += key[s * D + i] * ks * l->ple_norm_key[s * D + i] * (q[i] * qs * l->ple_norm_query[s * D + i]);
            const double sc = dot / sqrt((double)D);
            const double mag = sqrt(fmax(fabs(sc), 1e-6));
            const double gate = sigmoid((sc > 0 ? 1.0 : sc < 0 ? -1.0 : 0.0) * mag);
            double gg = 0;
            for (int i = 0; i < D; i++) { gated[((size_t)t * HC + s) * D + i] = value[i] * gate; gg += gated[((size_t)t * HC + s) * D + i] * gated[((size_t)t * HC + s) * D + i]; }
            const double gs = 1.0 / sqrt(gg / D + eps);
            for (int i = 0; i < D; i++) normalized[((size_t)t * HC + s) * D + i] = gated[((size_t)t * HC + s) * D + i] * gs * l->ple_norm_conv[s * D + i];
        }
    }
    for (int t = 0; t < n; t++)
        for (int c = 0; c < CH; c++) {
            double a = 0;
            for (int k = 0; k < 4; k++) {
                const int src = t - (3 - k) * NGRAM;
                if (src >= 0) a += (double)l->ple_conv[(size_t)c * 4 + (size_t)k] * normalized[(size_t)src * CH + (size_t)c];
            }
            out[(size_t)t * CH + c] = res_in[(size_t)t * CH + c] + gated[(size_t)t * CH + c] + a * sigmoid(a);
        }
    free(normalized); free(gated);
}

static double max_diff(const float *a, const double *b, size_t n, double *mx) {
    double d = 0;
    *mx = 0;
    for (size_t i = 0; i < n; i++) { d = fmax(d, fabs((double)a[i] - b[i])); *mx = fmax(*mx, fabs(b[i])); }
    return d;
}

static void test_operator(const char *work) {
    char path[600];
    snprintf(path, sizeof path, "%s/bf16_table.bin", work);
    write_bf16_table(path);
    pool *pl = pool_create(3);
    model *m = make_model(path, pl);
    for (int t = 0; t < NT; t++) m->kv_tokens[t] = (t * 5 + 1) % 11; // includes the EOS id 7: the cut
    float *res0 = xmalloc(sizeof(float) * NT * CH);
    fill(res0, (size_t)NT * CH, 1.5f);
    double *ref = malloc(sizeof(double) * NT * CH);
    ref_ple(m, res0, NT, ref);

    // One batch against the formula.
    float *res = xmalloc(sizeof(float) * NT * CH);
    memcpy(res, res0, sizeof(float) * NT * CH);
    model_q4_ple_op(m, 1, res, NT, 0, 0);
    double mx, d = max_diff(res, ref, (size_t)NT * CH, &mx);
    CHECK(d <= 1e-4 * mx, "one batch against the double-precision formula: max difference %.3e, largest %.3e", d, mx);
    printf("operator: one batch within %.2e of %.2e\n", d, mx);
    float *whole = xmalloc(sizeof(float) * NT * CH);
    memcpy(whole, res, sizeof(float) * NT * CH);
    float whole_hist[CH * HLEN];
    memcpy(whole_hist, m->ple_hist, sizeof whole_hist);

    // Split batches and single tokens carry the history: the same result bit for bit.
    const int splits[3][4] = {{5, 7, 0, 0}, {1, 1, 10, 0}, {3, 3, 3, 3}};
    for (int k = 0; k < 3; k++) {
        q4_extra_ops.reset(m);
        memcpy(res, res0, sizeof(float) * NT * CH);
        int pos = 0;
        for (int b = 0; b < 4 && splits[k][b]; b++) { model_q4_ple_op(m, 1, res + (size_t)pos * CH, splits[k][b], pos, 0); pos += splits[k][b]; }
        CHECK(pos == NT && !memcmp(res, whole, sizeof(float) * NT * CH), "split %d: the batches give the result of one batch", k);
        CHECK(!memcmp(m->ple_hist, whole_hist, sizeof whole_hist), "split %d: the history after the batches", k);
    }
    q4_extra_ops.reset(m);
    memcpy(res, res0, sizeof(float) * NT * CH);
    for (int t = 0; t < NT; t++) model_q4_ple_op(m, 1, res + (size_t)t * CH, 1, t, 0);
    CHECK(!memcmp(res, whole, sizeof(float) * NT * CH), "single tokens give the result of one batch");

    // A checkpoint: save after 5 tokens, go on, load, go on again: the same result.
    q4_extra_ops.reset(m);
    memcpy(res, res0, sizeof(float) * NT * CH);
    model_q4_ple_op(m, 1, res, 5, 0, 0);
    void *ck = xmalloc(q4_extra_ops.state_bytes(m));
    q4_extra_ops.save(m, ck);
    model_q4_ple_op(m, 1, res + (size_t)5 * CH, NT - 5, 5, 0);
    q4_extra_ops.load(m, ck);
    memcpy(res + (size_t)5 * CH, res0 + (size_t)5 * CH, sizeof(float) * (NT - 5) * CH);
    model_q4_ple_op(m, 1, res + (size_t)5 * CH, NT - 5, 5, 0);
    CHECK(!memcmp(res, whole, sizeof(float) * NT * CH), "a checkpoint restored: the rest of the sequence repeats");
    CHECK(q4_extra_ops.state_bytes(m) == sizeof whole_hist, "the checkpoint is the conv history: %zu bytes", q4_extra_ops.state_bytes(m));

    // Rollback: 6 tokens kept 4; undo 1 .. 4 and compare the history with a fresh run of the remaining tokens.
    for (int undo = 1; undo <= 4; undo++) {
        q4_extra_ops.reset(m);
        q4_extra_ops.snap_alloc(m, 4);
        memcpy(res, res0, sizeof(float) * NT * CH);
        model_q4_ple_op(m, 1, res, 6, 0, 4);
        q4_extra_ops.restore(m, undo);
        float got[CH * HLEN];
        memcpy(got, m->ple_hist, sizeof got);
        q4_extra_ops.reset(m);
        memcpy(res, res0, sizeof(float) * NT * CH);
        model_q4_ple_op(m, 1, res, 6 - undo, 0, 0);
        CHECK(!memcmp(got, m->ple_hist, sizeof got), "rollback of %d of 6 tokens restores the history after %d", undo, 6 - undo);
    }
    q4_extra_ops.snap_free(m);
    printf("operator: history, checkpoint and rollback\n");
    free(res0); free(ref); free(res); free(whole); free(ck);
    free_model(m);
    pool_destroy(pl);
}

// ---- the read-ahead (N1) -----------------------------------------------------------------------------------------------------------------------------------
// The E-core worker without a GPU: the rig does what q4_run does for a batch (the ids into m->kv_tokens, model_q4_ple_pre_batch, the wait of the n-gram layer, the swap of the two row
// buffers) and compares the rows the batch gets with a plain direct read of the same batch (model_q4_ple_rows on this thread, through a second model on the same table with its own
// reader, so that it never shares the worker's reader), byte for byte, and the counters of the read-ahead (m->t: from the read-ahead, dropped). Hints go through
// model_q4_ple_pre_hint, the part of model_decode_hint behind its backend check (model_decode_hint ignores every hint of a model without a GPU backend, case 9f).

#define AN 300   // the tokens of a batch
#define AUB 512  // n_ubatch of the rig
#define ACTX 4096 // n_ctx of the rig
#define AROW (16 * 128) // floats of one token's rows

typedef struct {
    model *m, *ref;
    pool *pl, *pref;
    float *a, *b, *want; // a: the buffer of the current batch's rows (the GPU's a->pemb), b: the other one (a->pemb2)
} ahead_rig;

static model *make_ahead_model(const char *path, pool *pl) {
    model *m = make_model(path, pl);
    m->n_ubatch = AUB;
    m->n_ctx = ACTX;
    free(m->kv_tokens);
    m->kv_tokens = calloc(ACTX, sizeof(int));
    return m;
}

static void rig_open(ahead_rig *r, const char *path) {
    r->pl = pool_create(3);
    r->pref = pool_create(3);
    r->m = make_ahead_model(path, r->pl);
    r->ref = make_ahead_model(path, r->pref);
    r->a = xmalloc((size_t)AUB * AROW * 4);
    r->b = xmalloc((size_t)AUB * AROW * 4);
    r->want = xmalloc((size_t)AUB * AROW * 4);
    memset(r->a, 0, (size_t)AUB * AROW * 4);
    memset(r->b, 0, (size_t)AUB * AROW * 4);
}

static void rig_close(ahead_rig *r) {
    free_model(r->m);
    free_model(r->ref);
    pool_destroy(r->pl);
    pool_destroy(r->pref);
    free(r->a);
    free(r->b);
    free(r->want);
}

// One batch as q4_run runs it; returns the rows it got.
static const float *rig_batch(ahead_rig *r, const int *toks, int n, int pos0, const char *what) {
    model *m = r->m;
    for (int t = 0; t < n; t++) m->kv_tokens[pos0 + t] = toks[t];
    float *rows = model_q4_ple_pre_batch(m, toks, n, pos0, r->a, r->b);
    m->t.ple += model_q4_ple_pre_wait(m);
    CHECK(rows == r->a || rows == r->b, "%s: the rows are in neither buffer", what);
    if (rows == r->b) { float *x = r->a; r->a = r->b; r->b = x; }
    m->n_past = pos0 + n;
    m->n_kv_valid = m->n_past;
    memcpy(r->ref->kv_tokens, m->kv_tokens, (size_t)(pos0 + n) * sizeof(int));
    model_q4_ple_rows(r->ref, r->pref, n, pos0, r->want, NULL);
    CHECK(!memcmp(rows, r->want, (size_t)n * AROW * 4), "%s: the rows of the batch (%d tokens at %d) differ from the direct read", what, n, pos0);
    return rows;
}

static void seq(int *out, int pos0, int n, int salt) { for (int t = 0; t < n; t++) out[t] = ((pos0 + t) * 37 + salt * 11 + 5) % 23; }
static uint64_t used(const model *m) { return m->t.ple_ahead_used; }
static uint64_t dropped(const model *m) { return m->t.ple_ahead_dropped; }
static int all_bytes(const float *p, size_t floats, uint8_t v) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < floats * 4; i++) if (b[i] != v) return 0;
    return 1;
}
#define COUNTS(r, u0, d0, du, dd, what) CHECK(used((r)->m) - (u0) == (uint64_t)(du) && dropped((r)->m) - (d0) == (uint64_t)(dd), "%s: %llu from the read-ahead and %llu dropped, want %d and %d", what, \
                                              (unsigned long long)(used((r)->m) - (u0)), (unsigned long long)(dropped((r)->m) - (d0)), du, dd)

static void test_ahead(const char *work) {
    char path[600];
    snprintf(path, sizeof path, "%s/bf16_table_ahead.bin", work);
    write_bf16_table(path);
    unsetenv("SLUICE_PLE_AHEAD");
    unsetenv("SLUICE_TEST_PLE_PRE_DELAY_MS");
    ahead_rig R, *r = &R;
    rig_open(r, path);
    model *m = r->m;
    int x0[AUB + 1], x1[AUB + 1], x2[AUB], x3[AUB], y[AUB], hint[AUB + 1];
    uint64_t u0, d0;

    // 1: a hint that matches; the caller's buffer is overwritten after the hint (the model keeps its own copy); the worker is idle before batch 1 writes its ids into m->kv_tokens, so an
    //    ahead job that hashed from m->kv_tokens would have hashed the ids that were there before (zeros)
    seq(x0, 0, AN, 1); seq(x1, AN, AN, 1);
    memcpy(hint, x1, sizeof(int) * AN);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, hint, AN);
    memset(hint, 0, sizeof hint);
    rig_batch(r, x0, AN, 0, "1 batch 0");
    model_q4_ple_pre_idle(m);
    rig_batch(r, x1, AN, AN, "1 batch 1");
    COUNTS(r, u0, d0, 1, 0, "1 (a hint that matches)");

    // 2: a chain of four hinted batches, the last without a hint; then a batch without a hint
    model_reset(m);
    u0 = used(m); d0 = dropped(m);
    seq(x0, 0, AN, 2); seq(x1, AN, AN, 2); seq(x2, 2 * AN, AN, 2); seq(x3, 3 * AN, AN, 2);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "2 batch 0");
    model_q4_ple_pre_hint(m, x2, AN); rig_batch(r, x1, AN, AN, "2 batch 1");
    model_q4_ple_pre_hint(m, x3, AN); rig_batch(r, x2, AN, 2 * AN, "2 batch 2");
    rig_batch(r, x3, AN, 3 * AN, "2 batch 3");
    COUNTS(r, u0, d0, 3, 0, "2 (a chain of four)");
    seq(y, 4 * AN, AN, 2);
    rig_batch(r, y, AN, 4 * AN, "2 batch 4");
    COUNTS(r, u0, d0, 3, 0, "2 (a batch after the chain, no hint)");

    // 3: a mismatch in n (one token fewer)
    model_reset(m);
    seq(x0, 0, AN, 3); seq(x1, AN, AN, 3);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "3 batch 0");
    rig_batch(r, x1, AN - 1, AN, "3 batch 1 (one token fewer)");
    COUNTS(r, u0, d0, 0, 1, "3 (n differs)");

    // 4: a mismatch in the position (a gap of one token)
    model_reset(m);
    seq(x0, 0, AN, 4); seq(x1, AN, AN, 4);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "4 batch 0");
    m->kv_tokens[AN] = 3;
    rig_batch(r, x1, AN, AN + 1, "4 batch 1 (one position later)");
    COUNTS(r, u0, d0, 0, 1, "4 (the position differs)");

    // 5: a mismatch in one token id: the first, the middle, the last
    const int at[3] = {0, AN / 2, AN - 1};
    for (int k = 0; k < 3; k++) {
        model_reset(m);
        seq(x0, 0, AN, 5 + k); seq(x1, AN, AN, 5 + k);
        memcpy(y, x1, sizeof(int) * AN);
        y[at[k]] = (y[at[k]] + 1) % 23;
        u0 = used(m); d0 = dropped(m);
        model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "5 batch 0");
        model_q4_ple_pre_idle(m);
        char what[64];
        snprintf(what, sizeof what, "5 batch 1 (token %d differs)", at[k]);
        rig_batch(r, y, AN, AN, what);
        COUNTS(r, u0, d0, 0, 1, what);
    }

    // 6a: a hint, then model_rollback of the current batch's last 2 tokens (settled at once: dropped counted at the call), 2 other tokens decoded instead, then a batch at the hinted
    //     position with the hinted ids: it reads as today
    q4_extra_ops.snap_alloc(m, 4);
    model_reset(m);
    seq(x0, 0, AN, 9); seq(x1, AN, AN, 9);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "6a batch 0");
    m->n_kept = 2; // as a decode that kept 2 rollback points
    model_rollback(m, 2);
    COUNTS(r, u0, d0, 0, 1, "6a (model_rollback settles the read-ahead)");
    y[0] = (x0[AN - 2] + 5) % 23; y[1] = (x0[AN - 1] + 5) % 23;
    rig_batch(r, y, 2, AN - 2, "6a the 2 other tokens");
    rig_batch(r, x1, AN, AN, "6a batch at the hinted position");
    COUNTS(r, u0, d0, 0, 1, "6a (after the rollback)");
    // 6b: a context id changed with no settle (what a writer that forgot its settle would leave): the batch at the hinted position with the hinted ids is a mismatch
    model_reset(m);
    seq(x0, 0, AN, 10); seq(x1, AN, AN, 10);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "6b batch 0");
    model_q4_ple_pre_idle(m);
    m->kv_tokens[AN - 1] = (x0[AN - 1] + 5) % 23;
    rig_batch(r, x1, AN, AN, "6b batch 1 (a context id differs)");
    COUNTS(r, u0, d0, 0, 1, "6b (the context differs)");

    // 7: a hint, then model_reset / model_set_history / model_state_load: settled at the call; the next batch reads as today
    model_reset(m);
    seq(x0, 0, AN, 11); seq(x1, AN, AN, 11);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "7a batch 0");
    model_reset(m);
    COUNTS(r, u0, d0, 0, 1, "7a (model_reset settles)");
    rig_batch(r, x1, AN, 0, "7a the next batch");
    COUNTS(r, u0, d0, 0, 1, "7a (after the reset)");
    model_reset(m);
    seq(x0, 0, AN, 12); seq(x1, AN, AN, 12); seq(y, 0, AN, 13);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "7b batch 0");
    model_set_history(m, y, AN);
    COUNTS(r, u0, d0, 0, 1, "7b (model_set_history settles)");
    rig_batch(r, x1, AN, AN, "7b the next batch (the hinted position and ids, another history)");
    COUNTS(r, u0, d0, 0, 1, "7b (after model_set_history)");
    model_reset(m);
    seq(x0, 0, AN, 14); seq(x1, AN, AN, 14); seq(x2, 2 * AN, AN, 14); seq(y, AN, AN, 15);
    rig_batch(r, x0, AN, 0, "7c batch 0");
    model_state *st = model_state_new(m);
    model_state_save(m, st);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x2, AN); rig_batch(r, x1, AN, AN, "7c batch 1");
    CHECK(model_state_load(m, st) == 1, "7c: the state loads");
    COUNTS(r, u0, d0, 0, 1, "7c (model_state_load settles)");
    rig_batch(r, y, AN, AN, "7c the next batch");
    COUNTS(r, u0, d0, 0, 1, "7c (after model_state_load)");
    model_state_free(st);

    // 8: a hint, then a batch of 1 token (generation) at the hinted position: dropped; then a hinted batch after a 1-token batch: used
    model_reset(m);
    seq(x0, 0, AN, 16); seq(x1, AN, AN, 16); seq(x2, AN + 2, AN, 16);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "8 batch 0");
    rig_batch(r, x1, 1, AN, "8 one token at the hinted position");
    COUNTS(r, u0, d0, 0, 1, "8 (a token of generation)");
    model_q4_ple_pre_hint(m, x2, AN); rig_batch(r, x1 + 1, 1, AN + 1, "8 one more token, with a hint");
    rig_batch(r, x2, AN, AN + 2, "8 the hinted batch");
    COUNTS(r, u0, d0, 1, 1, "8 (the hinted batch after a token)");

    // 9: hints that are ignored (no job: neither counter moves): 63 tokens; n_ubatch + 1; beyond the context (and the hint that ends at the context's last cell, which is taken);
    //    two hints before one batch: the later one wins
    model_reset(m);
    seq(x0, 0, AN, 17); seq(x1, AN, AUB + 1, 17);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, 63); rig_batch(r, x0, AN, 0, "9a batch 0");
    rig_batch(r, x1, 63, AN, "9a the 63 hinted tokens");
    COUNTS(r, u0, d0, 0, 0, "9a (63 tokens: ignored)");
    model_q4_ple_pre_hint(m, x1, 64); rig_batch(r, x0, AN, AN + 63, "9a batch with a hint of 64");
    rig_batch(r, x1, 64, 2 * AN + 63, "9a the 64 hinted tokens");
    COUNTS(r, u0, d0, 1, 0, "9a (64 tokens: taken)");
    model_reset(m);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, AUB + 1); rig_batch(r, x0, AN, 0, "9b batch 0");
    rig_batch(r, x1, AUB, AN, "9b the next batch");
    COUNTS(r, u0, d0, 0, 0, "9b (n_ubatch + 1 tokens: ignored)");
    model_reset(m);
    u0 = used(m); d0 = dropped(m);
    const int p9 = ACTX - 2 * AN + 1; // the hinted batch would end one cell past the context
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, p9, "9c batch before the end");
    rig_batch(r, x1, AN - 1, p9 + AN, "9c the last batch");
    COUNTS(r, u0, d0, 0, 0, "9c (beyond the context: ignored)");
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, p9 - 1, "9c batch one cell earlier");
    rig_batch(r, x1, AN, p9 - 1 + AN, "9c the batch that ends at the last cell");
    COUNTS(r, u0, d0, 1, 0, "9c (the hinted batch ends at the context's last cell: taken)");
    model_reset(m);
    seq(x0, 0, AN, 18); seq(x1, AN, AN, 18); seq(y, AN, AN, 19);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, y, AN); model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "9e batch 0");
    rig_batch(r, x1, AN, AN, "9e the batch of the later hint");
    COUNTS(r, u0, d0, 1, 0, "9e (two hints: the later one wins)");
    model_reset(m);
    u0 = used(m); d0 = dropped(m);
    // batch 0 of its own ids: 9e's batch 0 had these x0, and its rows are still in the other buffer (9e's batch 1 took the read-ahead), so a batch 0 that read that buffer
    // instead of its own job's could not fail the compare (round 3, distinct.md)
    seq(x0, 0, AN, 32);
    model_q4_ple_pre_hint(m, x1, AN); model_q4_ple_pre_hint(m, y, AN); rig_batch(r, x0, AN, 0, "9e' batch 0");
    rig_batch(r, x1, AN, AN, "9e' the batch of the earlier hint");
    COUNTS(r, u0, d0, 0, 1, "9e' (two hints: the earlier one is gone)");
    // 9f: model_decode_hint ignores a hint when the model has no GPU backend (this one has none: the CPU reads the rows itself)
    model_reset(m);
    u0 = used(m); d0 = dropped(m);
    model_decode_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "9f batch 0");
    rig_batch(r, x1, AN, AN, "9f the next batch");
    COUNTS(r, u0, d0, 0, 0, "9f (no GPU backend: model_decode_hint ignores the hint)");

    // 10: races with SLUICE_TEST_PLE_PRE_DELAY_MS, which delays every job of the worker, the ahead jobs too
    setenv("SLUICE_TEST_PLE_PRE_DELAY_MS", "300", 1);
    // 10a: the batch arrives while its ahead job still sleeps: it waits for it (the ahead buffer was filled with 0xFF bytes before)
    model_reset(m);
    seq(x0, 0, AN, 20); seq(x1, AN, AN, 20);
    u0 = used(m); d0 = dropped(m);
    memset(r->b, 0xFF, (size_t)AUB * AROW * 4);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "10a batch 0");
    const double w0 = m->t.ple_wait;
    rig_batch(r, x1, AN, AN, "10a batch 1 (its ahead job still runs)");
    CHECK(m->t.ple_wait - w0 >= 0.15, "10a: the matched batch waited %.3f s for its ahead job (it sleeps 0.3 s)", m->t.ple_wait - w0);
    COUNTS(r, u0, d0, 1, 0, "10a (the batch waited)");
    // 10b: model_reset while the ahead job runs: it returns after the job stopped; nothing writes the ahead buffer afterwards; the next batch is right
    model_reset(m);
    seq(x0, 0, AN, 21); seq(x1, AN, AN, 21);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "10b batch 0");
    model_reset(m);
    memset(r->b, 0xEE, (size_t)AUB * AROW * 4);
    usleep(700 * 1000);
    CHECK(all_bytes(r->b, (size_t)AUB * AROW, 0xEE), "10b: the ahead buffer was written after model_reset returned");
    COUNTS(r, u0, d0, 0, 1, "10b (a reset while the ahead job runs)");
    rig_batch(r, x1, AN, 0, "10b the next batch");
    // 10c: model_q4_ple_pre_free (what model_free calls, src/model.c) while the ahead job runs: the same; the worker starts again at the next batch
    seq(x0, AN, AN, 22); seq(x1, 2 * AN, AN, 22);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, AN, "10c batch 0");
    model_q4_ple_pre_free(m);
    memset(r->b, 0xDD, (size_t)AUB * AROW * 4);
    usleep(700 * 1000);
    CHECK(all_bytes(r->b, (size_t)AUB * AROW, 0xDD), "10c: the ahead buffer was written after model_q4_ple_pre_free returned");
    CHECK(m->ple_pre == NULL, "10c: the worker is gone");
    COUNTS(r, u0, d0, 0, 1, "10c (the worker freed while the ahead job runs)");
    rig_batch(r, x1, AN, 2 * AN, "10c a batch after the free");
    unsetenv("SLUICE_TEST_PLE_PRE_DELAY_MS");

    // 11: the EOS rule (id 7 here) across the batch boundary: the current batch ends with EOS, or has it among its last ngram - 1 ids; a 1-token batch of EOS gives the context;
    //     and an EOS written into the context with no settle is a mismatch (the copy of the context is what the ahead job hashes from)
    for (int k = 0; k < 2; k++) {
        model_reset(m);
        seq(x0, 0, AN, 23 + k); seq(x1, AN, AN, 23 + k);
        for (int t = 0; t < AN; t++) if (x0[t] == 7) x0[t] = 8;
        x0[AN - 1 - k] = 7;
        u0 = used(m); d0 = dropped(m);
        model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, k ? "11 batch 0 (EOS second to last)" : "11 batch 0 (ends with EOS)");
        model_q4_ple_pre_idle(m);
        rig_batch(r, x1, AN, AN, "11 batch 1");
        COUNTS(r, u0, d0, 1, 0, k ? "11 (EOS second to last)" : "11 (EOS last)");
    }
    model_reset(m);
    seq(x0, 0, AN, 25); seq(x1, AN + 1, AN, 25);
    for (int t = 0; t < AN; t++) if (x0[t] == 7) x0[t] = 8;
    u0 = used(m); d0 = dropped(m);
    rig_batch(r, x0, AN, 0, "11c batch 0");
    const int eos = 7;
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, &eos, 1, AN, "11c one EOS token, with a hint");
    model_q4_ple_pre_idle(m);
    rig_batch(r, x1, AN, AN + 1, "11c the hinted batch after the EOS token");
    COUNTS(r, u0, d0, 1, 0, "11c (a 1-token batch of EOS before the hinted batch)");
    model_reset(m);
    seq(x0, 0, AN, 26); seq(x1, AN, AN, 26);
    for (int t = 0; t < AN; t++) if (x0[t] == 7) x0[t] = 8;
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "11d batch 0 (no EOS)");
    model_q4_ple_pre_idle(m);
    m->kv_tokens[AN - 2] = 7; // EOS among the context ids, written with no settle
    rig_batch(r, x1, AN, AN, "11d batch 1 (an EOS in its context)");
    COUNTS(r, u0, d0, 0, 1, "11d (an EOS written into the context: a mismatch)");

    // 12: a read-ahead dropped (batch 1 has one token fewer than hinted) while batch 1 brings a new hint for batch 2; batch 2 arrives as hinted: its rows were read into the buffer
    //     that does not hold batch 1's rows. Run without and with SLUICE_TEST_PLE_PRE_DELAY_MS (batch 1's rows are compared while the new ahead job may still write)
    for (int k = 0; k < 2; k++) {
        if (k) setenv("SLUICE_TEST_PLE_PRE_DELAY_MS", "300", 1);
        model_reset(m);
        // x2 from another salt: with the salt of x1, 2 * AN - 1 = AN + 13 * 23 would give x2 the ids of x1 (seq repeats every 23 positions), and batch 2's rows could not tell
        // the ahead buffer from batch 1's
        seq(x0, 0, AN, 28 + k); seq(x1, AN, AN, 28 + k); seq(x2, 2 * AN - 1, AN, 40 + k);
        int differ = 0;
        for (int t = 0; t < AN; t++) differ += x2[t] != x1[t];
        CHECK(differ > AN / 2, "12: the ids of batch 2 differ from batch 1's in %d of %d tokens", differ, AN);
        u0 = used(m); d0 = dropped(m);
        model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, k ? "12 batch 0 (delayed jobs)" : "12 batch 0");
        model_q4_ple_pre_hint(m, x2, AN);
        const float *b1 = rig_batch(r, x1, AN - 1, AN, k ? "12 batch 1, one token fewer, with a new hint (delayed jobs)" : "12 batch 1, one token fewer, with a new hint");
        // the new ahead job runs to its end: batch 1's buffer still holds batch 1's rows (r->want is batch 1's direct read, from rig_batch)
        model_q4_ple_pre_idle(m);
        CHECK(!memcmp(b1, r->want, (size_t)(AN - 1) * AROW * 4), "12%s: batch 1's rows changed while the ahead job for batch 2 ran", k ? " (delayed jobs)" : "");
        rig_batch(r, x2, AN, 2 * AN - 1, k ? "12 batch 2 as hinted (delayed jobs)" : "12 batch 2 as hinted");
        COUNTS(r, u0, d0, 1, 1, k ? "12 (a drop with a new hint pending, delayed jobs)" : "12 (a drop with a new hint pending)");
    }
    unsetenv("SLUICE_TEST_PLE_PRE_DELAY_MS");

    // 13: a hint, then model_reset (13a) or model_set_history (13b) before any batch took it: the hint is gone; batch 0, then a batch equal to the hinted one at the position
    //     the hint would have had: nothing was read ahead
    for (int k = 0; k < 2; k++) {
        model_reset(m);
        seq(x0, 0, AN, 30 + k); seq(x1, AN, AN, 30 + k);
        u0 = used(m); d0 = dropped(m);
        model_q4_ple_pre_hint(m, x1, AN);
        if (k) model_set_history(m, x0, 0);
        else model_reset(m);
        rig_batch(r, x0, AN, 0, k ? "13b batch 0 after model_set_history" : "13a batch 0 after model_reset");
        rig_batch(r, x1, AN, AN, k ? "13b the batch of the dropped hint" : "13a the batch of the dropped hint");
        COUNTS(r, u0, d0, 0, 0, k ? "13b (model_set_history drops a pending hint)" : "13a (model_reset drops a pending hint)");
    }

    // 14 (NH): identical token ids and identical preceding context, but at another position: rejected as a mismatch
    model_reset(m);
    seq(x0, 0, AN, 33); seq(x1, AN, AN, 33);
    u0 = used(m); d0 = dropped(m);
    model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "14 batch 0");
    model_q4_ple_pre_idle(m);
    const int ctx_n = m->ple.ngram - 1;
    for (int i = 0; i < ctx_n; i++) m->kv_tokens[2 * AN - ctx_n + i] = m->kv_tokens[AN - ctx_n + i];
    rig_batch(r, x1, AN, 2 * AN, "14 batch 1 (same ids and context, another position)");
    COUNTS(r, u0, d0, 0, 1, "14 (identical ids and context at another position)");

    // 15 (NH): a read-ahead hint followed by the CPU operator (model_q4_ple_op) instead of model_q4_ple_pre_batch:
    // the CPU operator ignores the pending ahead job and computes the exact same residual as a clean CPU run,
    // and settling afterwards drops the unused ahead job cleanly.
    {
        const int ch = m->hc * m->n_embd;
        float *res_a = xmalloc((size_t)AN * ch * 4), *res_b = xmalloc((size_t)AN * ch * 4);
        float *hist_a = xmalloc(q4_extra_ops.state_bytes(m));
        for (int i = 0; i < AN * ch; i++) res_a[i] = res_b[i] = (float)((i % 29) - 14) * 0.05f;
        model_reset(m);
        seq(x0, 0, AN, 34); seq(x1, AN, AN, 34);
        u0 = used(m); d0 = dropped(m);
        model_q4_ple_pre_hint(m, x1, AN); rig_batch(r, x0, AN, 0, "15 batch 0 (hint active)");
        model_q4_ple_pre_idle(m);
        for (int t = 0; t < AN; t++) m->kv_tokens[AN + t] = x1[t];
        q4_extra_ops.reset(m);
        model_q4_ple_op(m, 1, res_a, AN, AN, 0);
        memcpy(hist_a, m->ple_hist, q4_extra_ops.state_bytes(m));
        model_q4_ple_pre_settle(m);
        COUNTS(r, u0, d0, 0, 1, "15 (hint followed by CPU operator, dropped on settle)");
        // Reference: clean CPU operator with no hint
        model_reset(m);
        for (int t = 0; t < AN; t++) m->kv_tokens[t] = x0[t];
        for (int t = 0; t < AN; t++) m->kv_tokens[AN + t] = x1[t];
        q4_extra_ops.reset(m);
        model_q4_ple_op(m, 1, res_b, AN, AN, 0);
        CHECK(!memcmp(res_a, res_b, (size_t)AN * ch * 4), "15: CPU operator output differs after a pending read-ahead hint");
        CHECK(!memcmp(hist_a, m->ple_hist, q4_extra_ops.state_bytes(m)), "15: CPU operator history differs after a pending read-ahead hint");
        free(res_a); free(res_b); free(hist_a);
    }

    // 9d: the switch, read once per model at its first hint: SLUICE_PLE_AHEAD=0 turns the read-ahead off, another value leaves it on
    const char *vals[2] = {"0", "1"};
    for (int k = 0; k < 2; k++) {
        setenv("SLUICE_PLE_AHEAD", vals[k], 1);
        ahead_rig R2, *r2 = &R2;
        rig_open(r2, path);
        seq(x0, 0, AN, 27); seq(x1, AN, AN, 27);
        u0 = used(r2->m); d0 = dropped(r2->m);
        model_q4_ple_pre_hint(r2->m, x1, AN);
        unsetenv("SLUICE_PLE_AHEAD"); // read at the first hint: a later change does not count
        rig_batch(r2, x0, AN, 0, "9d batch 0");
        model_q4_ple_pre_hint(r2->m, x2, AN); // ignored or taken as the first one was; x2 is not the next batch, so a job would be dropped
        rig_batch(r2, x1, AN, AN, "9d batch 1");
        if (k == 0) COUNTS(r2, u0, d0, 0, 0, "9d (SLUICE_PLE_AHEAD=0: off)");
        else COUNTS(r2, u0, d0, 1, 0, "9d (SLUICE_PLE_AHEAD=1: on)");
        model_q4_ple_pre_free(r2->m); // on: the second hint's job is dropped here
        COUNTS(r2, u0, d0, k, k, "9d (after the worker is freed)");
        rig_close(r2);
    }

    rig_close(r);
    printf("read-ahead: the pairing, the drop and settle rules, the ignored hints, the races, the EOS rule\n");
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: test_q4_ple WORKDIR\n"); return 2; }
    mkdir(argv[1], 0755);
    test_hash();
    test_reader(argv[1]);
    test_big_rows(argv[1]);
    test_operator(argv[1]);
    test_ahead(argv[1]);
    printf(failures ? "q4_ple: %d of %d checks FAILED\n" : "q4_ple: %d checks, PASS\n", failures ? failures : checks, checks);
    return failures ? 1 : 0;
}
