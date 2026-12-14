// Q4.2: the multi-file GGUF loader, the qwen4exp descriptor and the model_load stop, on synthetic two-part files (tests/synth_qwen4.h). No model.
// Usage: test_q4_loader WORKDIR
#ifndef _GNU_SOURCE
#define _GNU_SOURCE // nftw
#endif
#include "synth_qwen4.h"

#include "arch.h"
#include "expert_cache.h"
#include "pool.h"
#include "gguf.h"
#include "model.h"
#include "model_impl.h"
#include "util.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static const char *work;
static int failures;

#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); failures++; } } while (0)

static void open_only(const char *path);
static void load_model(const char *path);
static void load_model_mtp(const char *path);
static void table_rows(const char *path);
static void mixed_run(const char *path);
static void dump_run(const char *path);
static void eof_experts(const char *dir);
static void table_load(const char *spec);
static int opens_with(const char *model, const char *table, char *err, size_t errn);
static void open_spec(const char *spec);
static void check_spec(const char *spec);
static void q8_decode(const char *spec);
static const struct { const char *name; void (*fn)(const char *); } cases[] = {{"open_only", open_only}, {"load_model", load_model}, {"load_model_mtp", load_model_mtp}, {"open_spec", open_spec}, {"check_spec", check_spec}, {"q8_decode", q8_decode}, {"table_rows", table_rows}, {"mixed_run", mixed_run}, {"dump_run", dump_run}, {"eof_experts", eof_experts}, {"table_load", table_load}};

// Runs fn in a child; returns the exit status and the child's stderr (at most cap bytes) in out.
static const char *self_path; // argv[0], for the child of in_child under an emulator
static int in_child(void (*fn)(const char *), const char *arg, char *out, size_t cap) {
    int fds[2];
    assert(pipe(fds) == 0);
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        dup2(fds[1], 2);
        close(fds[0]);
        // A fresh process image: a case that loads a model starts the GPU runtime in a SYCL build, and a fork of a process that already holds the driver's descriptors
        // makes the parent's exit abort (the driver's destructor). main() runs the case named by --case.
        for (size_t i = 0; i < sizeof cases / sizeof *cases; i++)
            if (cases[i].fn == fn) {
                // SLUICE_TEST_EMULATOR (docs/dev/build.md: sde64 -lnl --) puts the emulator in front of the child, for a machine without AVX-VNNI-INT8: under it /proc/self/exe is the emulator's own file
                const char *emu = getenv("SLUICE_TEST_EMULATOR");
                if (emu && *emu) {
                    char line[400], *words[20], *save = NULL, self[PATH_MAX];
                    snprintf(line, sizeof line, "%s", emu);
                    int n = 0;
                    for (char *w = strtok_r(line, " ", &save); w && n < 12; w = strtok_r(NULL, " ", &save)) words[n++] = w;
                    if (!realpath(self_path, self)) _exit(127);
                    words[n++] = self;
                    words[n++] = (char *)"--case";
                    words[n++] = (char *)cases[i].name;
                    words[n++] = (char *)arg;
                    words[n] = NULL;
                    execvp(words[0], words);
                    _exit(127);
                }
                execl("/proc/self/exe", "test_q4_loader", "--case", cases[i].name, arg, (char *)NULL);
                _exit(127);
            }
        fn(arg);
        _exit(0);
    }
    close(fds[1]);
    size_t n = 0;
    ssize_t r;
    while (n + 1 < cap && (r = read(fds[0], out + n, cap - 1 - n)) > 0) n += (size_t)r;
    out[n] = 0;
    close(fds[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

static void open_only(const char *path) { gguf_close(gguf_open(path)); }

static void table_rows(const char *path) {
    gguf *tg = gguf_open(path);
    model_params p = {.n_ctx = 256, .n_ubatch = 8, .n_threads = 2};
    model *tm = model_load(path, tg, &p);
    const int64_t rows[3] = {0, 17, 4000};
    uint8_t got[3 * 18];
    char gerr[128];
    if (!tm->ple_rd || ple_reader_get(tm->ple_rd, tm->pool, rows, 3, got, gerr, sizeof gerr)) die("the table reader: %s", tm->ple_rd ? gerr : "none");
    for (int r = 0; r < 3; r++)
        for (int j = 0; j < 18; j++)
            if (got[r * 18 + j] != q4byte("per_layer_token_embd.weight", (size_t)rows[r] * 18 + (size_t)j)) die("table row %lld byte %d is not the one of part 2", (long long)rows[r], j);
    fprintf(stderr, "table rows ok\n");
    _exit(0);
}

static void load_model(const char *path) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 256, .n_ubatch = 8, .n_threads = 1};
    model *m = model_load(path, g, &p);
    char why[300];
    if (!model_gpu_fit(m, why, sizeof why)) fprintf(stderr, "gpu refusal: %s\n", why);
}

static void load_model_mtp(const char *path) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 256, .n_ubatch = 8, .n_threads = 1, .mtp = 1, .draft_max = 2};
    model_load(path, g, &p);
}

// A file with mixed types loads with its draft head, its layers' experts of different types make several cache pools, the BF16 tensors are read as BF16, and a decode gives the same
// finite logits with a cache that holds everything and with the smallest one (experts evicted and read again from every pool).
static void mixed_run(const char *path) {
    gguf *g = gguf_open(path);
    const int ids[8] = {5, 17, 3, 5, 29, 11, 2, 8};
    float *keep = NULL;
    for (int small = 0; small < 2; small++) {
        model_params p = {.n_ctx = 256, .n_ubatch = 8, .n_threads = 2, .mtp = 1, .draft_max = 2, .expert_cache_bytes = small ? 0 : (size_t)256 << 20};
        model *m = model_load(path, g, &p);
        char why[300];
        if (!model_gpu_fit(m, why, sizeof why) && strstr(why, "hyper-connection")) die("the GPU refuses a qwen4exp file for its hyper-connection layers (Q4.9e lifted that): %s", why);
        if (model_n_pools(m) < 3) die("%d expert cache pools for layers of different expert types", model_n_pools(m));
        const gguf_tensor *ct = gguf_find_tensor(g, "blk.1.ple_conv1d.weight");
        for (int i = 0; i < 16; i++) { // 4 bytes a value in memory, 2 in the file
            const uint32_t u = (uint32_t)(q4byte(ct->name, 2 * (size_t)i) | q4byte(ct->name, 2 * (size_t)i + 1) << 8) << 16;
            if (memcmp(&m->layers[1].ple_conv[i], &u, 4)) die("ple_conv value %d is not the BF16 value of the file", i);
        }
        const int V = model_n_vocab(m);
        float *l = xmalloc((size_t)V * 4);
        for (int i = 0; i < 8; i++) model_decode(m, ids + i, 1, l);
        for (int i = 0; i < V; i++)
            if (!isfinite(l[i])) die("logit %d is not finite", i);
        if (!keep) keep = l;
        else if (memcmp(keep, l, (size_t)V * 4)) die("the logits depend on the size of the expert cache");
        model_free(m);
    }
    fprintf(stderr, "mixed run ok\n");
    _exit(0);
}

// Decodes 8 tokens with a minimal expert cache (every expert is read from its file again) and writes the last logits to <model>.logits.
static void dump_run(const char *path) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 256, .n_ubatch = 8, .n_threads = 2, .mtp = 1, .draft_max = 2};
    model *m = model_load(path, g, &p);
    const int ids[8] = {5, 17, 3, 5, 29, 11, 2, 8}, V = model_n_vocab(m);
    float *l = xmalloc((size_t)V * 4);
    for (int i = 0; i < 8; i++) model_decode(m, ids + i, 1, l);
    for (int i = 0; i < V; i++)
        if (!isfinite(l[i])) die("logit %d is not finite", i);
    char out[600];
    snprintf(out, sizeof out, "%s.logits", path);
    FILE *f = fopen(out, "wb");
    if (!f || fwrite(l, 4, (size_t)V, f) != (size_t)V || fclose(f)) die("write %s", out);
    fprintf(stderr, "dump ok\n");
    _exit(0);
}

// A part of a split model may end with an expert tensor, not on a page: the page-aligned read of its last expert then meets the end of the file. Two files, the down experts in the
// second one; the last expert alone, then the last two together in a batch (a merged read).
static void eof_experts(const char *dir) {
    enum { NE = 4, EB = 6016 };
    char first[600], second[600];
    snprintf(first, sizeof first, "%s/eof-first.bin", dir);
    snprintf(second, sizeof second, "%s/eof-second.bin", dir);
    static uint8_t bytes[2 * NE * EB];
    for (size_t i = 0; i < sizeof bytes; i++) bytes[i] = q4byte("eof", i);
    FILE *f = fopen(first, "wb");
    if (!f || fwrite(bytes, 1, sizeof bytes, f) != sizeof bytes || fclose(f)) die("write %s", first);
    f = fopen(second, "wb");
    if (!f || fwrite(bytes, 1, NE * EB, f) != NE * EB || fclose(f)) die("write %s", second);
    pool *p = pool_create(2);
    const expert_layer_spec spec = {.gate_off = 0, .gate_bytes = EB, .up_off = NE * EB, .up_bytes = EB, .down_off = ec_file_offset(1, 0), .down_bytes = EB};
    for (int batch = 0; batch < 2; batch++) {
        expert_cache *c = ec_create(p, first, (size_t)1 << 20, 1, NE, &spec);
        ec_add_file(c, 1, second);
        const int ids[2] = {NE - 2, NE - 1}, n = batch ? 2 : 1;
        expert_ptrs out[2];
        ec_acquire(c, 0, ids + 2 - n, n, batch, out);
        for (int i = 0; i < n; i++) {
            const int e = ids[2 - n + i];
            if (memcmp(out[i].gate, bytes + e * EB, EB) || memcmp(out[i].up, bytes + (NE + e) * EB, EB) || memcmp(out[i].down, bytes + e * EB, EB)) die("expert %d has other bytes", e);
        }
        ec_release(c);
        ec_destroy(c);
    }
    pool_destroy(p);
    fprintf(stderr, "eof ok\n");
    _exit(0);
}

// spec "model|table", the table written with exact_q8: loads the model, reads rows 17, 4000 and the last through the reader, decodes them the way the n-gram layer does
// (quant_decode_row with the table's type and the model's row width) and compares each value with the dequantisation computed here from the values that the writer put in
// (d = k/64, value = q * d)
static void q8_decode(const char *spec) {
    char model_path[512];
    snprintf(model_path, sizeof model_path, "%s", spec);
    char *table = strchr(model_path, '|');
    *table++ = 0;
    gguf *g = gguf_open_with(model_path, table);
    model_params p = {.n_ctx = 256, .n_ubatch = 8, .n_threads = 2};
    model *m = model_load(model_path, g, &p);
    if (m->ple_type != T_Q8_0) die("the table's type is %u, not Q8_0", m->ple_type);
    const size_t rb = gguf_row_bytes(m->ple_type, m->ple_row);
    const int64_t rows[3] = {17, 4000, Q4S_PLE_ROWS - 1};
    uint8_t *got = xmalloc(3 * rb);
    char err[128];
    if (!m->ple_rd || ple_reader_get(m->ple_rd, m->pool, rows, 3, got, err, sizeof err)) die("the table reader");
    float out[Q4S_PLE_ROW];
    for (int r = 0; r < 3; r++) {
        quant_decode_row(m->ple_type, got + (size_t)r * rb, out, m->ple_row);
        for (int j = 0; j < m->ple_row; j++) {
            const float want = (float)q4_q8_q(rows[r], j / 32, j % 32) * ((float)q4_q8_k(rows[r], j / 32) / 64.0f);
            if (memcmp(&want, &out[j], 4)) die("row %lld value %d decodes to %.9g, the dequantisation is %.9g", (long long)rows[r], j, (double)out[j], (double)want);
        }
    }
    fprintf(stderr, "q8 decode ok: %d values in each of 3 rows\n", m->ple_row);
}

// spec "model" or "model|table": gguf_open_with, then the descriptor's check of the file (headers only: nothing is read); prints "check ok" or its message and exits 1
static void check_spec(const char *spec) {
    char model_path[512], err[600];
    snprintf(model_path, sizeof model_path, "%s", spec);
    char *table = strchr(model_path, '|');
    if (table) *table++ = 0;
    gguf *g = gguf_open_with(model_path, table);
    const arch_desc *d = arch_from_gguf(g, err, sizeof err);
    if (!d) die("%s", err);
    arch_params p;
    d->read_params(d, g, &p);
    if (!d->check(d, g, &p, err, sizeof err, NULL)) {
        fprintf(stderr, "check: %s\n", err);
        exit(1);
    }
    fprintf(stderr, "check ok, table %s\n", g->table ? g->table : "in part 2 or in the model");
}

// spec "model" or "model|table": gguf_open_with (what main() calls); prints the number of parts when it opens
static void open_spec(const char *spec) {
    char model_path[512];
    snprintf(model_path, sizeof model_path, "%s", spec);
    char *table = strchr(model_path, '|');
    if (table) *table++ = 0;
    gguf *g = gguf_open_with(model_path, table);
    fprintf(stderr, "opened, %d parts\n", g->n_parts);
}

// spec "model|table": opens the model with that n-gram table, loads it and checks that a row the reader returns is the table file's row.
static void table_load(const char *spec) {
    char model_path[512];
    snprintf(model_path, sizeof model_path, "%s", spec);
    char *table = strchr(model_path, '|');
    *table++ = 0;
    gguf *g = gguf_open_with(model_path, table);
    model_params p = {.n_ctx = 256, .n_ubatch = 8, .n_threads = 2};
    model *m = model_load(model_path, g, &p);
    const gguf_tensor *t = gguf_find_tensor(g, "per_layer_token_embd.weight");
    const size_t rb = gguf_row_bytes(t->type, t->ne[0]);
    const int64_t rows[2] = {17, 4000};
    uint8_t *got = xmalloc(2 * rb);
    char err[128];
    if (!m->ple_rd || ple_reader_get(m->ple_rd, m->pool, rows, 2, got, err, sizeof err)) die("the table reader");
    for (int r = 0; r < 2; r++)
        for (size_t j = 0; j < rb; j++)
            if (got[(size_t)r * rb + j] != q4byte("a-separate-table", (size_t)rows[r] * rb + j)) die("row %lld is not the separate table's", (long long)rows[r]);
    fprintf(stderr, "separate table ok: type %u, identity %llu\n", t->type, (unsigned long long)gguf_identity(g));
    _exit(0);
}

// 0 when gguf_open_with opens the model (with the table, when one is given), 1 when it refuses; err gets what it said
static int opens_with(const char *model_path, const char *table, char *err, size_t errn) {
    char spec[1100];
    snprintf(spec, sizeof spec, "%s%s%s", model_path, table ? "|" : "", table ? table : "");
    const int rc = in_child(open_spec, spec, err, errn);
    return rc == 0 ? 0 : 1;
}

static char *path_of(const char *base, int n, int count) {
    static char b[8][512];
    static int k;
    char *p = b[k++ % 8];
    snprintf(p, 512, "%s/%s-%05d-of-%05d.gguf", work, base, n, count);
    return p;
}

// descriptor check of a written model: returns 1 and the error text
static int checked(const char *path, char *err, size_t cap) {
    gguf *g = gguf_open(path);
    const arch_desc *d = arch_from_gguf(g, err, cap);
    assert(d);
    arch_params p;
    d->read_params(d, g, &p);
    const int ok = d->check(d, g, &p, err, cap, NULL);
    gguf_close(g);
    return ok;
}

// PLE1: the headers of the real files (the first bytes of each: tests/ple_headers.md says where they come from) as sparse files of their real sizes: the loader reads the header and
// never the weights, so the whole open and the descriptor's check run on what the published files say. The files of HEADER_DIR carry the names below.
static void sparse(const char *header, const char *dst, off_t size) {
    FILE *in = fopen(header, "rb"), *o = fopen(dst, "wb");
    if (!in || !o) die("cannot make %s from %s", dst, header);
    char buf[1 << 16];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, in)) > 0) fwrite(buf, 1, n, o);
    fclose(in);
    if (fflush(o) || ftruncate(fileno(o), size)) die("cannot size %s", dst);
    fclose(o);
}

static void real_headers(const char *dir, const char *workdir, char *out, size_t cap) {
    static const struct { const char *hdr, *name; off_t size; } files[] = {
        {"gsq-iq3xxs-part1.hdr", "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15537914144ll},
        {"gsq-iq3s-part1.hdr", "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 16613949728ll},
        {"unsloth-q8kxl-part1.hdr", "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", 40530169952ll},
        {"unsloth-iq4xs-part1.hdr", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20516282464ll},
        {"unsloth-iq4xs-part2.hdr", "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", 11520258240ll},
        {"unsloth-engram-bf16.hdr", "table-unsloth-engram-bf16.gguf_file", 40960917696ll},
        {"daslab-ngram-bf16.hdr", "table-daslab-ngram-bf16.gguf", 40960917696ll},
        {"daslab-ngram-q8_0.hdr", "table-daslab-ngram-q8_0.gguf", 21760487616ll},
    };
    char h[600], d[600];
    for (size_t i = 0; i < sizeof files / sizeof *files; i++) {
        snprintf(h, sizeof h, "%s/%s", dir, files[i].hdr);
        snprintf(d, sizeof d, "%s/%s", workdir, files[i].name);
        sparse(h, d, files[i].size);
    }
    const char *gsq = files[0].name, *gsq3s = files[1].name, *xl = files[2].name, *iq4 = files[3].name;
    const char *tb_un = files[5].name, *tb_bf = files[6].name, *tb_q8 = files[7].name;
    const struct { const char *what, *model, *table; int rc; const char *msg; } cases_[] = {
        // the GSQ-RCO file: with any of the three tables the n-gram table is accepted and the check goes on to the types of the weights (Q4.12k-b); without one it says how to give it
        {"GSQ IQ3_XXS with Unsloth's BF16 engram file", gsq, tb_un, 0, "check ok"},
        {"GSQ IQ3_XXS with DASLab's BF16 table (a part 2 header)", gsq, tb_bf, 0, "check ok"},
        {"GSQ IQ3_XXS with DASLab's Q8_0 table (a part 2 header)", gsq, tb_q8, 0, "check ok"},
        {"GSQ IQ3_S with DASLab's Q8_0 table (a part 2 header)", gsq3s, tb_q8, 0, "check ok"},
        {"GSQ IQ3_S with DASLab's BF16 table (a part 2 header)", gsq3s, tb_bf, 0, "check ok"},
        {"GSQ IQ3_XXS without a table", gsq, NULL, 1, "--ngram-table"},
        // the files that are supported today, unchanged
        {"Unsloth UD-Q8_K_XL with Unsloth's BF16 table", xl, tb_un, 0, "check ok"},
        {"Unsloth UD-Q8_K_XL with DASLab's Q8_0 table (another distribution)", xl, tb_q8, 0, "check ok"},
        {"Unsloth UD-Q8_K_XL with DASLab's BF16 table", xl, tb_bf, 0, "check ok"},
        {"Unsloth UD-IQ4_XS with its own part 2 (the IQ4_NL table)", iq4, NULL, 0, "check ok"},
        {"Unsloth UD-IQ4_XS with DASLab's Q8_0 table in place of part 2", iq4, tb_q8, 0, "check ok"},
        {"Unsloth UD-IQ4_XS with Unsloth's BF16 table", iq4, tb_un, 0, "check ok"},
        // a table is judged by what it holds: Unsloth's Q8_K_XL file is not a table
        {"a model file given as the table", gsq, xl, 1, "does not match the model"},
    };
    for (size_t i = 0; i < sizeof cases_ / sizeof *cases_; i++) {
        char spec[1300];
        snprintf(spec, sizeof spec, "%s/%s%s%s%s", workdir, cases_[i].model, cases_[i].table ? "|" : "", cases_[i].table ? workdir : "", cases_[i].table ? "/" : "");
        if (cases_[i].table) { size_t n = strlen(spec); snprintf(spec + n, sizeof spec - n, "%s", cases_[i].table); }
        const int rc = in_child(check_spec, spec, out, cap);
        CHECK(rc == cases_[i].rc && strstr(out, cases_[i].msg), "%s: exit %d, said: %s", cases_[i].what, rc, out);
    }
}

static int case_n;
// One broken model: written, opened in a child; expects exit status 1 (or 0) and the text in the message.
static void broken(const char *what, q4opts o, const char *want_open, const char *want_check) {
    char base[32], path[512], out[2048], err[512];
    snprintf(base, sizeof base, "m%d", ++case_n);
    q4write(work, base, &o, path, NULL);
    const int rc = in_child(open_only, path, out, sizeof out);
    if (want_open) {
        CHECK(rc == 1 && strstr(out, want_open), "%s: opening should die with '%s', got status %d: %s", what, want_open, rc, out);
        return;
    }
    CHECK(rc == 0, "%s: opening failed: %s", what, out);
    if (rc != 0) return;
    const int ok = checked(path, err, sizeof err);
    if (want_check) CHECK(!ok && strstr(err, want_check), "%s: the descriptor check should refuse with '%s', got ok=%d: %s", what, want_check, ok, err);
    else CHECK(ok, "%s: the descriptor check refused: %s", what, err);
}

// After a PASS the synthetic models and the fingerprint sample over 1 MiB go (as tests/clean_dumps.sh does for the shell tests); a failing run keeps them and says where,
// and so does SLUICE_TEST_KEEP_DUMPS=1. Nothing is removed outside a directory that resolves to one strictly inside the build directory (SLUICE_TEST_BUILD_DIR, from CMake).
static bool inside_build(const char *build, const char *dir) {
    char b[PATH_MAX], d[PATH_MAX];
    if (!*build || !*dir || !realpath(build, b) || !realpath(dir, d) || !strcmp(b, "/")) return false;
    const size_t n = strlen(b);
    return !strncmp(d, b, n) && d[n] == '/' && d[n + 1];
}

static bool own_file(const char *name) { // the large files this test writes: GGUF parts and the fingerprint sample
    unsigned part, count;
    int end = 0;
    const char *tail = strlen(name) > 20 ? name + strlen(name) - 20 : "";
    return !strcmp(name, "fp.bin") || (sscanf(tail, "-%5u-of-%5u.gguf%n", &part, &count, &end) == 2 && end == 20);
}

static int remove_large(const char *build, const char *dir) {
    if (!inside_build(build, dir)) {
        printf("q4_loader: \"%s\" is not inside the build directory \"%s\": nothing removed\n", dir, build);
        return -1;
    }
    DIR *d = opendir(dir);
    if (!d) die_errno("open %s", dir);
    for (const struct dirent *e; (e = readdir(d));) {
        char path[1024];
        struct stat st;
        snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
        if (own_file(e->d_name) && !lstat(path, &st) && S_ISREG(st.st_mode) && st.st_size > 1 << 20 && unlink(path)) die_errno("remove %s", path);
    }
    closedir(d);
    return 0;
}

// The line a failing run ends with, printed however it stops: a failed check, die() or a failed assert. Children of in_child are not the run.
static char kept[PATH_MAX + 32];
static pid_t main_pid;
static bool passed;

static void say_kept(void) {
    if (!passed && getpid() == main_pid && write(STDOUT_FILENO, kept, strlen(kept)) < 0) _exit(1);
}

static void say_kept_signal(int sig) {
    (void)sig;
    say_kept(); // SA_RESETHAND: the signal then ends the process as before
}

static void keep_note(const char *dir) {
    char full[PATH_MAX];
    if (!realpath(dir, full)) die_errno("resolve %s", dir);
    snprintf(kept, sizeof kept, "dumps kept in %s\n", full);
    main_pid = getpid();
    setvbuf(stdout, NULL, _IOLBF, 0);
    atexit(say_kept);
    const struct sigaction sa = {.sa_handler = say_kept_signal, .sa_flags = SA_RESETHAND};
    if (sigaction(SIGABRT, &sa, NULL) || sigaction(SIGSEGV, &sa, NULL) || sigaction(SIGBUS, &sa, NULL)) die_errno("sigaction");
}

// The rows shared with the other two guards (tests/guard_rows.txt), on a throwaway tree inside the work directory.
static const char *guard_files[] = {"build/w", "build/w/deep", "build", "build-other", "build-other/w", "buildother", "buildother/w", "outside/w", "x"};
#define GUARD_FILES (int)(sizeof guard_files / sizeof *guard_files)
#define GUARD_NAME "m-00001-of-00002.gguf" // a name the test counts as its own

static void guard_tree(const char *top) {
    const char *dirs[] = {"", "/build", "/build/a", "/build/w", "/build/w/deep", "/build-other", "/build-other/w", "/buildother", "/buildother/w", "/outside", "/outside/w", "/x"};
    char p[1200], to[1200];
    for (size_t i = 0; i < sizeof dirs / sizeof *dirs; i++) {
        snprintf(p, sizeof p, "%s%s", top, dirs[i]);
        if (mkdir(p, 0755) && errno != EEXIST) die_errno("mkdir %s", p);
    }
    for (int i = 0; i < GUARD_FILES; i++) {
        snprintf(p, sizeof p, "%s/%s/" GUARD_NAME, top, guard_files[i]);
        const int fd = open(p, O_WRONLY | O_CREAT, 0644);
        if (fd < 0 || ftruncate(fd, 2 << 20) || close(fd)) die_errno("write %s", p);
    }
    snprintf(p, sizeof p, "%s/build/link", top);
    snprintf(to, sizeof to, "%s/outside", top);
    if (symlink(to, p) && errno != EEXIST) die_errno("link %s", p);
}

static bool guard_there(const char *top, const char *target) { // all must exist, except what lies below target (NULL: all)
    char p[1200], below[PATH_MAX] = "";
    if (target && !realpath(target, below)) die_errno("resolve %s", target);
    const size_t n = strlen(below);
    for (int i = 0; i < GUARD_FILES; i++) {
        snprintf(p, sizeof p, "%s/%s/" GUARD_NAME, top, guard_files[i]);
        if (!(n && !strncmp(p, below, n) && p[n] == '/') && access(p, F_OK)) return false;
    }
    return true;
}

static int guard_remove(const char *path, const struct stat *st, int type, struct FTW *ftw) { // nftw with FTW_PHYS: a link is removed, not followed
    (void)st, (void)type, (void)ftw;
    return remove(path);
}

static void check_remove_large(void) {
    char top[1024], full[PATH_MAX], line[512];
    if (!realpath(work, full)) die_errno("resolve %s", work);
    if (strlen(full) > 900) die("work directory path too long: %s", full);
    snprintf(top, sizeof top, "%.900s/rows", full);
    FILE *f = fopen(SLUICE_TEST_GUARD_ROWS, "r");
    if (!f) die_errno("open %s", SLUICE_TEST_GUARD_ROWS);
    int rows = 0;
    while (fgets(line, sizeof line, f)) {
        if (*line == '#') continue;
        line[strcspn(line, "\n")] = 0;
        char *field[4], *at = line, build[1600], dir[1600];
        for (int i = 0; i < 4; i++)
            if (!(field[i] = strsep(&at, "|"))) die("bad row in %s", SLUICE_TEST_GUARD_ROWS);
        const bool allow = !strcmp(field[0], "allow");
        snprintf(build, sizeof build, "%s%s", *field[2] == '@' ? top : "", field[2] + (*field[2] == '@'));
        snprintf(dir, sizeof dir, "%s%s", *field[3] == '@' ? top : "", field[3] + (*field[3] == '@'));
        guard_tree(top);
        rows++;
        if (!*build || !*dir || !strcmp(build, "/") || !strcmp(dir, "/")) { // never reaches a removal
            CHECK(!inside_build(build, dir), "guard accepts %s", field[1]);
        } else {
            const int rc = remove_large(build, dir);
            CHECK((rc == 0) == allow, "row \"%s %s\": cleanup returns %d", field[0], field[1], rc);
            if (allow) {
                char gone[1700];
                snprintf(gone, sizeof gone, "%s/" GUARD_NAME, dir);
                CHECK(access(gone, F_OK) && guard_there(top, dir), "row \"%s\": the wrong files are left", field[1]);
            } else
                CHECK(guard_there(top, NULL), "row \"%s\": a refused cleanup removed a file", field[1]);
        }
    }
    fclose(f);
    CHECK(rows >= 20, "%d shared rows read", rows);

    // inside an accepted directory only the test's own large files go
    char own[1200], foreign[1200], small[1200], build[1100], inner[1100];
    guard_tree(top);
    snprintf(build, sizeof build, "%s/build", top);
    snprintf(inner, sizeof inner, "%s/build/a", top);
    snprintf(own, sizeof own, "%s/fp.bin", inner);
    snprintf(foreign, sizeof foreign, "%s/somebody-else.bin", inner);
    snprintf(small, sizeof small, "%s/s-00001-of-00001.gguf", inner);
    const char *files[] = {own, foreign, small};
    for (int i = 0; i < 3; i++) {
        const int fd = open(files[i], O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0 || ftruncate(fd, i == 2 ? 100 : 2 << 20) || close(fd)) die_errno("write %s", files[i]);
    }
    CHECK(remove_large(build, inner) == 0, "cleanup refuses a directory inside the build directory");
    CHECK(access(own, F_OK), "the test's own large file stays");
    CHECK(!access(foreign, F_OK), "a large file the test does not write is gone");
    CHECK(!access(small, F_OK), "a small file is gone");
    if (nftw(top, guard_remove, 16, FTW_DEPTH | FTW_PHYS)) die_errno("remove %s", top);
}

int main(int argc, char **argv) {
    self_path = argv[0];
    if (argc == 4 && !strcmp(argv[1], "--case")) { // a child of in_child
        for (size_t i = 0; i < sizeof cases / sizeof *cases; i++)
            if (!strcmp(cases[i].name, argv[2])) { cases[i].fn(argv[3]); _exit(0); }
        return 127;
    }
    if (argc < 2 || argc > 4) { fprintf(stderr, "usage: test_q4_loader WORKDIR [qwen4 model part 1 | - HEADER_DIR]\n"); return 2; }
    work = argv[1];
    const bool made = !mkdir(work, 0755);
    if (!inside_build(SLUICE_TEST_BUILD_DIR, work)) {
        fprintf(stderr, "test_q4_loader: WORKDIR \"%s\" is not inside the build directory %s: nothing done\n", work, SLUICE_TEST_BUILD_DIR);
        if (made) rmdir(work);
        return 2;
    }
    keep_note(work);

    // ---- a good model: two parts, offsets across parts
    char path[512], out[4096], err[512];
    q4model *m;
    q4write(work, "good", &(q4opts){0}, path, &m);
    gguf *g = gguf_open(path);
    CHECK(g->n_parts == 2, "n_parts %d", g->n_parts);
    CHECK(g->n_tensors == m->n, "tensors %d, written %d", g->n_tensors, m->n);
    CHECK(strstr(gguf_part_path(g, 1), "-00002-of-00002.gguf") != NULL, "part path %s", gguf_part_path(g, 1));
    int fd[2] = {open(gguf_part_path(g, 0), O_RDONLY), open(gguf_part_path(g, 1), O_RDONLY)};
    assert(fd[0] >= 0 && fd[1] >= 0);
    int n_checked[2] = {0, 0};
    for (int i = 0; i < m->n; i++) {
        const q4t *w = &m->t[i];
        const gguf_tensor *t = gguf_find_tensor(g, w->name);
        CHECK(t != NULL, "tensor %s not found", w->name);
        if (!t) continue;
        CHECK(t->part == w->part && t->size == w->size, "%s: part %d size %llu, written part %d size %zu", w->name, t->part, (unsigned long long)t->size, w->part, w->size);
        // read a window of the tensor at its offset in the file of its part and compare with the bytes the writer derived from the name
        const size_t len = w->size < 200 ? w->size : 200;
        uint8_t buf[200];
        const ssize_t got = pread(fd[t->part], buf, len, (off_t)t->offset);
        int same = got == (ssize_t)len;
        for (size_t j = 0; same && j < len; j++) same = buf[j] == q4byte(w->name, j);
        CHECK(same, "%s: bytes at offset %llu of part %d differ from what was written", w->name, (unsigned long long)t->offset, t->part + 1);
        n_checked[t->part]++;
    }
    CHECK(n_checked[1] == 1 && n_checked[0] == m->n - 1, "tensors by part: %d and %d", n_checked[0], n_checked[1]);
    const gguf_tensor *tab = gguf_find_tensor(g, "per_layer_token_embd.weight");
    CHECK(tab && tab->part == 1 && tab->type == T_IQ4_NL && tab->ne[0] == Q4S_PLE_ROW && tab->size == (uint64_t)Q4S_PLE_ROWS * 18, "the table is a tensor of part 2 with 18-byte rows");
    close(fd[0]); close(fd[1]);
    gguf_close(g);

    // ---- the descriptor accepts it, with a report
    {
        g = gguf_open(path);
        const arch_desc *d = arch_from_gguf(g, err, sizeof err);
        CHECK(d && !strcmp(d->name, "qwen4exp"), "architecture: %s", d ? d->name : err);
        arch_params p;
        d->read_params(d, g, &p);
        CHECK(p.q4.hc == 4 && p.q4.hc_rank == 256 && p.q4.ple_n_heads == 4 && p.q4.ple_vocab[3] == 1021 && p.q4.ple_off[3] == 3041 && p.q4.ple_mult[2] == 8052911324071ull, "q4 parameters read");
        CHECK(p.q4.is_attn[3] && p.q4.is_attn[4] && !p.q4.is_attn[0] && p.q4.compress[3] == 4 && p.q4.compress[0] == 0, "layer kinds and compress ratios");
        arch_step s[ARCH_MAX_STEPS];
        const int n = arch_schedule(d, &p, (int)(p.n_block - p.n_mtp), s, err, sizeof err);
        CHECK(n == 4 && s[3].kind == ARCH_KIND_ATTN && s[0].kind == ARCH_KIND_GDN, "schedule: %d entries (%s)", n, err);
        char rep[1024];
        FILE *f = fmemopen(rep, sizeof rep, "w");
        const int ok = d->check(d, g, &p, err, sizeof err, f);
        fclose(f);
        CHECK(ok, "the good model is refused: %s", err);
        CHECK(strstr(rep, "qwen4exp: ") && strstr(rep, "2 file(s)"), "report: %s", rep);
        gguf_close(g);
    }

    // ---- broken models
    broken("a dropped tensor", (q4opts){.drop_tensor = 1}, NULL, "ffn_gate_inp");
    broken("wrong shape", (q4opts){.wrong_shape = 1}, NULL, "ssm_beta_alpha");
    broken("wrong type", (q4opts){.bad_type = 1}, NULL, "hc_attn_norm");
    broken("a weight of a type the model does not use", (q4opts){.wrong_weight_type = 1}, NULL, "ffn_gate_shexp.weight has weight type F32 (0)");
    broken("an unknown tensor", (q4opts){.extra_tensor = 1}, NULL, "does not know");
    broken("too few n-gram rows", (q4opts){.wrong_ple_rows = 1}, NULL, "rows");
    broken("the table in part 1", (q4opts){.table_in_part1 = 1}, NULL, "part 1");
    broken("part 2 missing", (q4opts){.no_part2 = 1}, "part 2 is missing", NULL);
    broken("a third part missing", (q4opts){.split_count = 3}, "part 3 is missing", NULL);
    broken("part 2 with a wrong split.count", (q4opts){.split_count2 = 3}, "says it is one of 3 files, the first part says 2", NULL);
    broken("part 2 with a wrong split.tensors.count", (q4opts){.tensors_count2 = 7}, "disagree on split.tensors.count", NULL);
    broken("a wrong total of tensors in both parts", (q4opts){.tensors_count_both = 7}, "split.tensors.count says 7", NULL);
    broken("wrong split.no", (q4opts){.split_no2 = 2}, "has split.no 2, expected 1", NULL);

    // opening part 2 directly is refused with the name of the first part
    {
        const int rc = in_child(open_only, path_of("good", 2, 2), out, sizeof out);
        CHECK(rc == 1 && strstr(out, "open the first part"), "part 2 opened directly: %d %s", rc, out);
    }
    // a split model with a name that has no part numbers
    {
        char renamed[512];
        snprintf(renamed, sizeof renamed, "%s/renamed.gguf", work);
        rename(path_of("good", 1, 2), renamed);
        const int rc = in_child(open_only, renamed, out, sizeof out);
        CHECK(rc == 1 && strstr(out, "the other parts cannot be found"), "renamed first part: %d %s", rc, out);
        rename(renamed, path_of("good", 1, 2));
    }

    // ---- model_load: the file is checked, the memory is reported and the model loads (the forward is built: no stop); --draft-max is refused
    {
        const int rc = in_child(load_model, path, out, sizeof out);
        CHECK(rc == 0 && strstr(out, "qwen4exp: ") && !strstr(out, "not implemented"), "model_load of the synthetic model: %d %s", rc, out);
        CHECK(!strstr(out, "hyper-connection"), "the GPU does not refuse a qwen4exp file for its hyper-connection layers (Q4.9e): %s", out);
        const int rc2 = in_child(load_model_mtp, path, out, sizeof out);
        CHECK(rc2 == 0 && strstr(out, "qwen4exp: "), "--draft-max is accepted for qwen4exp (its descriptor has the draft operations): %d %s", rc2, out);
    }
    // The n-gram table reader reads part 2: a row of the loaded model is the row the writer put in the table (the rows of the wrong file would differ). In a child: loading a
    // model may start the GPU runtime, which does not like the forks of the other cases afterwards.
    {
        const int rc = in_child(table_rows, path, out, sizeof out);
        CHECK(rc == 0 && strstr(out, "table rows ok"), "the n-gram table reader of the synthetic model: %d %s", rc, out);
    }
    // A row of the n-gram table that is not whole blocks, or longer than the reader's buffers (8,192 values), is refused at load, before any read.
    {
        q4write(work, "big_row", &(q4opts){.ple_row_kv = 8192}, path, NULL);
        const int rc = in_child(load_model, path, out, sizeof out);
        CHECK(rc == 1 && strstr(out, "embedding_length_per_layer_input is 8192"), "an oversized n-gram row is refused: %d %s", rc, out);
        q4write(work, "odd_row", &(q4opts){.ple_row_kv = 100}, path, NULL);
        const int rc2 = in_child(load_model, path, out, sizeof out);
        CHECK(rc2 == 1 && strstr(out, "multiple of 32"), "a row that is not whole blocks is refused: %d %s", rc2, out);
    }
    {
        q4write(work, "broken_load", &(q4opts){.wrong_shape = 1}, path, NULL);
        const int rc = in_child(load_model, path, out, sizeof out);
        CHECK(rc == 1 && strstr(out, "ssm_beta_alpha"), "model_load refuses a broken file: %d %s", rc, out);
    }

    // ---- weight types that no supported file uses are refused, with the list of supported files named
    broken("an expert type in a dense matrix", (q4opts){.low_dense = 1}, NULL, "ffn_gate_shexp.weight has weight type IQ2_S (22)");
    broken("Q3_K experts", (q4opts){.old_types = 1}, NULL, "blk.0.ffn_gate_exps.weight has weight type Q3_K (11)");
    broken("IQ4_NL experts", (q4opts){.old_types = 2}, NULL, "blk.0.ffn_gate_exps.weight has weight type IQ4_NL (20)");
    broken("an IQ2_S attention query", (q4opts){.old_types = 3}, NULL, "blk.3.attn_q.weight has weight type IQ2_S (22)");
    broken("an IQ2_S shared expert in the MTP block", (q4opts){.old_types = 4}, NULL, "blk.4.ffn_gate_shexp.weight has weight type IQ2_S (22)");
    broken("a refused type names the supported files", (q4opts){.old_types = 1}, NULL, "docs/models/supported-files.md");
    // a type that the supported files use elsewhere is refused where none of them has it
    broken("Q4_K beta-alpha", (q4opts){.wrong_role = 1}, NULL, "ssm_beta_alpha.weight has weight type Q4_K (12)");
    broken("IQ4_NL shared expert in the trunk", (q4opts){.wrong_role = 2}, NULL, "blk.1.ffn_gate_shexp.weight has weight type IQ4_NL (20)");
    broken("BF16 experts in a trunk layer", (q4opts){.bf16_expert = 1}, NULL, "blk.1.ffn_gate_exps.weight has weight type BF16 (30)");
    broken("IQ4_NL attention keys", (q4opts){.wrong_role = 4}, NULL, "blk.3.attn_k.weight has weight type IQ4_NL (20)");
    broken("IQ4_NL shared expert in the MTP block", (q4opts){.wrong_role = 5}, NULL, "blk.4.ffn_gate_shexp.weight has weight type IQ4_NL (20)");
    // Q4.12k-b1: the types of the GSQ-RCO files are accepted: IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_S, IQ1_M and Q4_K experts; IQ4_XS and Q4_K dense matrices (not beta-alpha, above); a decode runs
    {
        q4write(work, "daslab", &(q4opts){.mixed = 1, .daslab = 1}, path, NULL);
        const int ok = checked(path, err, sizeof err);
        CHECK(ok, "the descriptor refuses the GSQ-RCO types: %s", err);
        const int rc = in_child(mixed_run, path, out, sizeof out);
        CHECK(rc == 0 && strstr(out, "mixed run ok"), "the GSQ-RCO types model: %d %s", rc, out);
    }
    {
        q4write(work, "mixed", &(q4opts){.mixed = 1}, path, NULL);
        const int ok = checked(path, err, sizeof err);
        CHECK(ok, "the descriptor refuses the mixed types: %s", err);
        const int rc = in_child(mixed_run, path, out, sizeof out);
        CHECK(rc == 0 && strstr(out, "mixed run ok"), "the mixed model: %d %s", rc, out);
    }

    // ---- the n-gram table from a file of its own (--ngram-table)
    {
        q4write(work, "tab", &(q4opts){0}, path, NULL);
        char table[512], spec[1100];
        const q4table good = {.type = 30, .width = Q4S_PLE_ROW, .rows = Q4S_PLE_ROWS};
        snprintf(table, sizeof table, "%s/table-good.gguf", work);
        q4write_table(table, good);
        snprintf(spec, sizeof spec, "%s|%s", path, table);
        int rc = in_child(table_load, spec, out, sizeof out);
        CHECK(rc == 0 && strstr(out, "separate table ok: type 30"), "a BF16 table in place of part 2: %d %s", rc, out);
        gguf *plain = gguf_open(path);
        char want_not[64];
        snprintf(want_not, sizeof want_not, "identity %llu\n", (unsigned long long)gguf_identity(plain));
        CHECK(!strstr(out, want_not), "the model's identity (prompt cache, expert counts) does not change with another table");
        gguf_close(plain);
        unlink(path_of("tab", 2, 2));
        rc = in_child(table_load, spec, out, sizeof out);
        CHECK(rc == 0 && strstr(out, "separate table ok"), "without the part-2 file: %d %s", rc, out);

        // PLE1: the table types BF16, Q8_0 (DASLab's second table) and IQ4_NL, in the two headers that the published tables have (0 of 1: Unsloth's engram file; 1 of 2: a part 2),
        // are taken by what the file holds, not by its name or its split numbers
        {
            const int types[3] = {30, 8, 20};
            for (int ty = 0; ty < 3; ty++)
                for (int st = 0; st < 2; st++) {
                    q4write(work, "tab", &(q4opts){0}, path, NULL);
                    snprintf(table, sizeof table, "%s/some-other-name-%d-%d.gguf_file", work, ty, st);
                    q4write_table(table, (q4table){.type = types[ty], .width = Q4S_PLE_ROW, .rows = Q4S_PLE_ROWS, .part2_header = st});
                    snprintf(spec, sizeof spec, "%s|%s", path, table);
                    char want[64];
                    snprintf(want, sizeof want, "separate table ok: type %d", types[ty]);
                    rc = in_child(table_load, spec, out, sizeof out);
                    CHECK(rc == 0 && strstr(out, want), "a type %d table with the header %d: %d %s", types[ty], st, rc, out);
                }
        }
        q4write(work, "tab", &(q4opts){0}, path, NULL);
        const struct { const char *what; q4table t; const char *msg; } bad[] = {
            {"a narrower table", {.type = 30, .width = 64, .rows = Q4S_PLE_ROWS}, "64 values"},
            {"fewer rows", {.type = 30, .width = Q4S_PLE_ROW, .rows = Q4S_PLE_ROWS - 100}, "rows"},
            {"more rows", {.type = 30, .width = Q4S_PLE_ROW, .rows = Q4S_PLE_ROWS + 100}, "rows"},
            {"a type the table cannot have", {.type = 1, .width = Q4S_PLE_ROW, .rows = Q4S_PLE_ROWS}, "type F16"},
            {"a quantised type that is not a table type", {.type = 12, .width = 256, .rows = Q4S_PLE_ROWS}, "type Q4_K"},
            {"another tensor", {.type = 30, .width = Q4S_PLE_ROW, .rows = Q4S_PLE_ROWS, .name = "token_embd.weight"}, "token_embd.weight"},
            {"another architecture", {.type = 30, .width = Q4S_PLE_ROW, .rows = Q4S_PLE_ROWS, .arch = "qwen35moe"}, "general.architecture"},
            {"other hash parameters", {.type = 30, .width = Q4S_PLE_ROW, .rows = Q4S_PLE_ROWS, .ple_ngram = 4}, "qwen4exp.ple.ngram_size"},
        };
        for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
            snprintf(table, sizeof table, "%s/table-bad%zu.gguf", work, i);
            q4write_table(table, bad[i].t);
            snprintf(spec, sizeof spec, "%s|%s", path, table);
            rc = in_child(table_load, spec, out, sizeof out);
            CHECK(rc == 1 && strstr(out, bad[i].msg) && strstr(out, table) && strstr(out, path), "%s is refused naming both files: %d %s", bad[i].what, rc, out);
        }
    }

    // ---- PLE1: Q8_0 rows are decoded as the format says (d = fp16 of the block, then q * d), checked against a dequantisation made here; and four real rows
    {
        char table[512], spec[1100];
        q4write(work, "q8d", &(q4opts){0}, path, NULL);
        snprintf(table, sizeof table, "%s/table-q8-exact.gguf", work);
        q4write_table(table, (q4table){.type = 8, .width = Q4S_PLE_ROW, .rows = Q4S_PLE_ROWS, .exact_q8 = 1});
        snprintf(spec, sizeof spec, "%s|%s", path, table);
        const int rc = in_child(q8_decode, spec, out, sizeof out);
        CHECK(rc == 0 && strstr(out, "q8 decode ok"), "Q8_0 table rows decode to the dequantisation: %d %s", rc, out);
        // rows 0, 1, 12345 and 160003583 of DASLab's Q8_0 table (read by offset from the published file) and their dequantisation made with python's struct (tests/ple_headers.md)
        FILE *fr = fopen(SLUICE_TEST_PLE_Q8_ROWS ".raw", "rb"), *fe = fopen(SLUICE_TEST_PLE_Q8_ROWS ".f32", "rb");
        uint8_t raw[4 * 136];
        float want[4 * 128], got[128];
        const int read_ok = fr && fe && fread(raw, 1, sizeof raw, fr) == sizeof raw && fread(want, 4, 4 * 128, fe) == 4 * 128;
        CHECK(read_ok, "the rows of the real Q8_0 table are in tests/data");
        for (int r = 0; read_ok && r < 4; r++) {
            quant_decode_row(T_Q8_0, raw + r * 136, got, 128);
            CHECK(!memcmp(got, want + r * 128, sizeof got), "real Q8_0 row %d decodes to the python dequantisation", r);
        }
        if (fr) fclose(fr);
        if (fe) fclose(fe);
    }

    // ---- PLE1: what the loader says when a part is missing, with and without a table file
    {
        char sp[512], table[512];
        q4write(work, "gone", &(q4opts){0}, sp, NULL);
        unlink(path_of("gone", 2, 2));
        char err2[400];
        CHECK(opens_with(sp, NULL, err2, sizeof err2) == 1 && strstr(err2, "part 2 is missing") && strstr(err2, "--ngram-table"), "a missing part 2 names the option that can replace it: %s", err2);
        // a model of three parts (ggml-org's layout: weights in parts 2 and 3, the table among them): its part 2 is missing and a table is given: the table is not what is missing
        char three[512];
        q4write(work, "three_gone", &(q4opts){.spread = 1}, three, NULL);
        unlink(path_of("three_gone", 2, 3));
        snprintf(table, sizeof table, "%s/table-for-three.gguf", work);
        q4write_table(table, (q4table){.type = 30, .width = Q4S_PLE_ROW, .rows = Q4S_PLE_ROWS, .part2_header = 1});
        CHECK(opens_with(three, table, err2, sizeof err2) == 1 && strstr(err2, "a part other than the n-gram table is missing"), "a missing weights part with a table given: %s", err2);
        // two parts missing, a table given: the table takes the place of the first only; the second is named
        char four[512];
        q4write(work, "three_gone2", &(q4opts){.spread = 1}, four, NULL);
        unlink(path_of("three_gone2", 2, 3));
        unlink(path_of("three_gone2", 3, 3));
        CHECK(opens_with(four, table, err2, sizeof err2) == 1 && strstr(err2, "part 3 is missing") && strstr(err2, "takes the place of one part only"), "two missing parts with a table given: %s", err2);
    }

    // ---- the layouts and types of the two Q8_0 files: ggml-org's three-part split gives the logits of the two-part one; Unsloth's UD-Q8_K_XL types load and decode
    {
        char two[512], three[512], xl[512];
        q4write(work, "two", &(q4opts){0}, two, NULL);
        q4write(work, "three", &(q4opts){.spread = 1}, three, NULL);
        q4write(work, "xl", &(q4opts){.bf16 = 1}, xl, NULL);
        const char *files[3] = {two, three, xl};
        for (int i = 0; i < 3; i++) {
            const int rc = in_child(dump_run, files[i], out, sizeof out);
            CHECK(rc == 0 && strstr(out, "dump ok"), "decode of %s: %d %s", files[i], rc, out);
        }
        float a[Q4S_V], b[Q4S_V];
        char la[600], lb[600];
        snprintf(la, sizeof la, "%s.logits", two);
        snprintf(lb, sizeof lb, "%s.logits", three);
        FILE *fa = fopen(la, "rb"), *fb = fopen(lb, "rb");
        const int read_ok = fa && fb && fread(a, 4, Q4S_V, fa) == Q4S_V && fread(b, 4, Q4S_V, fb) == Q4S_V;
        CHECK(read_ok && !memcmp(a, b, sizeof a), "the three-part layout gives other logits than the two-part one");
        if (fa) fclose(fa);
        if (fb) fclose(fb);
    }

    {
        const int rc = in_child(eof_experts, work, out, sizeof out);
        CHECK(rc == 0 && strstr(out, "eof ok"), "experts at the end of a file: %d %s", rc, out);
    }

    // ---- antirez's layout and types: one file with the n-gram table inside; --ngram-table still takes its place
    {
        char one[512], table[512], spec[1100];
        q4write(work, "antirez", &(q4opts){.single = 1, .antirez = 1}, one, NULL);
        int rc = in_child(dump_run, one, out, sizeof out);
        CHECK(rc == 0 && strstr(out, "dump ok") && strstr(out, "in the model file"), "a one-file model with BF16 everywhere: %d %s", rc, out);
        snprintf(table, sizeof table, "%s/table-single.gguf", work);
        q4write_table(table, (q4table){.type = 30, .width = Q4S_PLE_ROW, .rows = Q4S_PLE_ROWS});
        snprintf(spec, sizeof spec, "%s|%s", one, table);
        rc = in_child(table_load, spec, out, sizeof out);
        CHECK(rc == 0 && strstr(out, "separate table ok: type 30"), "a table file in place of the one inside the model: %d %s", rc, out);
        q4write_table(table, (q4table){.type = 30, .width = 64, .rows = Q4S_PLE_ROWS});
        rc = in_child(table_load, spec, out, sizeof out);
        CHECK(rc == 1 && strstr(out, "64 values") && strstr(out, table) && strstr(out, one), "a narrower one is refused naming both files: %d %s", rc, out);
        q4write_table(table, (q4table){.type = 30, .width = Q4S_PLE_ROW, .rows = Q4S_PLE_ROWS, .name = "per_layer_other.weight"});
        rc = in_child(table_load, spec, out, sizeof out);
        CHECK(rc == 1 && strstr(out, "per_layer_other.weight") && strstr(out, table), "a file with another tensor is refused: %d %s", rc, out);
    }
    broken("IQ4_NL output", (q4opts){.nl_output = 1}, NULL, "output.weight has weight type IQ4_NL (20)");
    // an IQ4_NL token embedding (Unsloth's UD-Q4_K_XL and others) is accepted by the descriptor and by model_load, and the GPU backend takes its type
    {
        q4write(work, "nl_embd", &(q4opts){.nl_embd = 1}, path, NULL);
        const int ok = checked(path, err, sizeof err);
        CHECK(ok, "the descriptor refuses an IQ4_NL token embedding: %s", err);
        const int rc = in_child(load_model, path, out, sizeof out);
        CHECK(rc == 0 && !strstr(out, "token embedding has weight type"), "model_load with an IQ4_NL token embedding: %d %s", rc, out);
    }

    // ---- the supported tables of the descriptor: the published sizes and sample hashes (docs/models/supported-files.md)
    {
        const struct { const char *what; uint64_t size, head, tail; } want[] = {
            {"Unsloth BF16 (and DASLab's BF16: the same bytes)", 40960917696ull, 0x71829e5f9456e77eull, 0xe71dcf9d4d948f3cull},
            {"Unsloth IQ4_NL", 11520258240ull, 0x7e1395cda3988b7eull, 0xd9ed734fd5ef695dull},
            {"DASLab Q8_0", 21760487616ull, 0x295444f6d6cb78a5ull, 0x4e3cccd921943e97ull},
        };
        for (size_t i = 0; i < sizeof want / sizeof *want; i++) {
            int found = 0;
            for (int k = 0; k < arch_qwen4exp.n_tables; k++)
                found |= arch_qwen4exp.tables[k].size == want[i].size && arch_qwen4exp.tables[k].head == want[i].head && arch_qwen4exp.tables[k].tail == want[i].tail;
            CHECK(found, "the table list of qwen4exp has %s", want[i].what);
        }
        CHECK(arch_qwen4exp.n_tables == 3, "the table list of qwen4exp has %d entries", arch_qwen4exp.n_tables);
    }

    // ---- is a named table one of the supported ones? Size and two 1 MiB samples (at 1 MiB and at the end).
    {
        const size_t size = (size_t)3 << 20;
        uint8_t *b = xmalloc(size);
        for (size_t i = 0; i < size; i++) b[i] = q4byte("fingerprint", i);
        char f[512];
        snprintf(f, sizeof f, "%s/fp.bin", work);
        uint64_t h[2];
        for (int k = 0; k < 2; k++) { // FNV-1a 64 of the sample, computed here on its own
            h[k] = 0xcbf29ce484222325ull;
            const size_t at = k ? size - (1 << 20) : (size_t)1 << 20;
            for (size_t i = 0; i < (size_t)1 << 20; i++) h[k] = (h[k] ^ b[at + i]) * 0x100000001b3ull;
        }
        const arch_table list[2] = {{.size = 5, .head = 1, .tail = 2}, {.size = size, .head = h[0], .tail = h[1]}};
        const size_t flip[4] = {0 /* none */, (1 << 20) + 7, size - 1, 100 /* before the first sample */};
        const int want_known[4] = {1, 0, 0, 1};
        for (int v = 0; v < 4; v++) {
            if (v) b[flip[v]] ^= 1;
            FILE *o = fopen(f, "wb");
            if (!o || fwrite(b, 1, size, o) != size || fclose(o)) die("write %s", f);
            CHECK(ple_table_known(f, list, 2) == want_known[v], "fingerprint case %d", v);
            if (v) b[flip[v]] ^= 1;
        }
        CHECK(!ple_table_known(f, list, 1), "a file of another size is not known");
        free(b);
    }

    if (argc == 4) real_headers(argv[3], work, out, sizeof out);
    if (argc == 3) { // the real model: opens both parts, the descriptor accepts every tensor, the load reports its memory
        const int rc = in_child(load_model, argv[2], out, sizeof out);
        CHECK(rc == 0 && strstr(out, "qwen4exp: 911 + 1") == NULL && strstr(out, "912 tensors in 2 file(s)"), "real model: %d %s", rc, out);
        CHECK(!strstr(out, "gpu refusal"), "the real qwen4exp file fits the GPU backend (Q4.9e): %s", out);
        const int rc2 = in_child(load_model_mtp, argv[2], out, sizeof out);
        CHECK(rc2 == 0 && strstr(out, "912 tensors in 2 file(s)"), "real model with --draft-max loads the MTP head: %d %s", rc2, out);
        printf("real model load output: %s", out);
        in_child(load_model, argv[2], out, sizeof out);
        printf("%s", out);
    }
    check_remove_large();
    const char *keep = getenv("SLUICE_TEST_KEEP_DUMPS");
    if (!failures && keep && !strcmp(keep, "1")) printf("%.*s (SLUICE_TEST_KEEP_DUMPS=1)\n", (int)strlen(kept) - 1, kept);
    else if (!failures && remove_large(SLUICE_TEST_BUILD_DIR, work)) failures++;
    passed = !failures;
    printf(failures ? "q4_loader: %d FAILED\n" : "q4_loader: PASS\n", failures);
    return failures != 0;
}
