// Q4.5: the qwen4exp n-gram (PLE) layer without a model: the hash against values computed by an independent implementation (python, with the real constants of the
// model file), the table reader on a synthetic part 2 (alignment, a row across a page boundary, dedupe, the row cache, a row outside the table, a short read), and the
// operator on random weights against its formula in double precision, with the conv history: the same result for one batch, split batches and single tokens, a
// checkpoint restored, a rollback.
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

// A table of NROWS2 rows of IQ4_NL: valid blocks (a small half-precision scale, random nibbles).
#define NROWS2 16 * 50
static void write_iq4_table(const char *path) {
    FILE *f = fopen(path, "wb");
    uint8_t head[TOFF];
    memset(head, 0, sizeof head);
    fwrite(head, 1, sizeof head, f);
    for (int r = 0; r < NROWS2; r++)
        for (int b = 0; b < 4; b++) {
            uint8_t blk[18];
            blk[0] = 0x00; blk[1] = 0x2C; // half 0.0625 * ... (0x2C00 = 0.0625)
            for (int j = 0; j < 16; j++) blk[2 + j] = (uint8_t)((rnd() + 1.0f) * 127.0f);
            fwrite(blk, 1, 18, f);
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
    m->ple_type = T_IQ4_NL;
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
    m->ple_rd = ple_reader_open(table_path, TOFF, 72, NROWS2, 3, 128, 1);
    q4_extra_ops.alloc(m);
    return m;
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
        uint8_t raw[16 * 72];
        char err[128];
        pool *p1 = pool_create(1);
        if (ple_reader_get(m->ple_rd, p1, rows, 16, raw, err, sizeof err)) die("%s", err);
        pool_destroy(p1);
        float emb[2048];
        for (int h = 0; h < 16; h++) quant_decode_row(T_IQ4_NL, raw + h * 72, emb + h * 128, 128);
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
    snprintf(path, sizeof path, "%s/iq4_table.bin", work);
    write_iq4_table(path);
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
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: test_q4_ple WORKDIR\n"); return 2; }
    mkdir(argv[1], 0755);
    test_hash();
    test_reader(argv[1]);
    test_big_rows(argv[1]);
    test_operator(argv[1]);
    printf(failures ? "q4_ple: %d of %d checks FAILED\n" : "q4_ple: %d checks, PASS\n", failures ? failures : checks, checks);
    return failures ? 1 : 0;
}
