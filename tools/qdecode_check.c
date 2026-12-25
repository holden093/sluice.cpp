// Q4.12k-a: checks src/sycl/qdecode.h against llama.cpp's own dequantize_row_<type> (ggml, linked from reference/llama.cpp-qwen4: it is the oracle, and it is not
// part of the default build). The decoded value of every weight (qd_value: int8 q, integer scale, float scale, Q4_K's min) must equal ggml's float bit for bit, and
// the integer dot form of the header's contract (qd_dot32_ref) must equal the float dot within rounding, and the model of the dpas accumulation (one dpas, or two with the
// masked activations for IQ2_XS, IQ2_S, IQ1_M; tests/qdecode_exact.h) must equal the EXACT dot of ggml's float weights (Q4_K: within 2^-24; "exact" column of the totals).
//   qdecode_check random N          N random blocks of each of the 8 types, the edge kinds (zero scales, max scales, all sign bits set, all ones, all zeros) included
//   qdecode_check raw TYPE FILE     every block of a raw file of consecutive blocks of the type (TYPE as a name: Q4_K, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S)
//   qdecode_check gguf FILE         every block of every tensor of those 8 types in a GGUF file (4 threads)
//   qdecode_check gen OUT.bin [TYPE:FILE ...]   the committed golden set (tests/data/qdecode_blocks.bin): per type random and edge blocks, the cover blocks (every grid row and sign index used), and 2 real blocks of
//                                   each given raw file; per record: type byte, the block, the FNV-1a hash of ggml's 256 float bits (little endian)
// Exit 0 only when no block differs.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include "tables.h"
#include "sycl/qdecode.h"
#include "../tests/qdecode_exact.h"
#include "../tests/lowiq_batch_model.h"
#include "ggml.h"
#include "gguf.h"

static const qd_tables TB = {ksigns_iq2xs, iq2xxs_grid, iq2xs_grid, iq2s_grid, iq1s_grid, iq3xxs_grid, iq3s_grid};
static const int TYPES[8] = {QD_Q4_K, QD_IQ3_S, QD_IQ3_XXS, QD_IQ2_S, QD_IQ2_XS, QD_IQ2_XXS, QD_IQ1_M, QD_IQ1_S};
static const char *NAMES[8] = {"Q4_K", "IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S"};

static int type_by_name(const char *n) {
    for (int i = 0; i < 8; i++) if (!strcmp(n, NAMES[i])) return TYPES[i];
    fprintf(stderr, "unknown type %s\n", n);
    exit(2);
}
static const char *name_of(int t) {
    for (int i = 0; i < 8; i++) if (TYPES[i] == t) return NAMES[i];
    return "?";
}
static int slot(int t) {
    for (int i = 0; i < 8; i++) if (TYPES[i] == t) return i;
    return -1;
}

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
typedef struct { uint64_t blocks, bad, dot_bad, ex_bad, ex_skip; int qmin, qmax, imin, imax, mmax; uint64_t bm_bad, bm_skip, bm_n; } Stats;   // bm_*: the batch kernels' model (lowiq_batch_model.h)
static Stats stats_new(void) { Stats s = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}; s.qmin = 127; s.qmax = -128; s.imin = 1 << 20; return s; }
static void stats_add(Stats *a, const Stats *o) {
    a->blocks += o->blocks; a->bad += o->bad; a->dot_bad += o->dot_bad; a->ex_bad += o->ex_bad; a->ex_skip += o->ex_skip; a->bm_bad += o->bm_bad; a->bm_skip += o->bm_skip; a->bm_n += o->bm_n;
    a->qmin = MIN(a->qmin, o->qmin); a->qmax = MAX(a->qmax, o->qmax); a->imin = MIN(a->imin, o->imin); a->imax = MAX(a->imax, o->imax); a->mmax = MAX(a->mmax, o->mmax);
}

static uint64_t xs(uint64_t *s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }

static uint64_t fnv(const float *y, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, y + i, 4);
        for (int k = 0; k < 4; k++) { h ^= (u >> (8 * k)) & 255u; h *= 1099511628211ull; }
    }
    return h;
}

// One block against ggml's float dequantization. Returns the number of differing values (0 = exact); the first difference is printed.
static int check_block(int type, const uint8_t *b, Stats *st, uint64_t *rs, const char *what, float *ref_out) {
    float ref[256];
    ggml_get_type_traits((enum ggml_type)type)->to_float(b, ref, 256);
    if (ref_out) memcpy(ref_out, ref, sizeof ref);
    int bad = 0;
    int8_t a[256];
    for (int i = 0; i < 256; i++) a[i] = (int8_t)(xs(rs) >> 33);
    for (int s = 0; s < 8; s++) {
        qd_sub o;
        qd_decode(type, b, s, &TB, &o);
        for (int i = 0; i < 32; i++) {
            const float y = qd_value(&o, i);
            if (memcmp(&y, &ref[32 * s + i], 4) && !(y != y && ref[32 * s + i] != ref[32 * s + i])) {
                if (!bad) printf("MISMATCH %s %s sub %d weight %d: got %.9g (q %d isc %d dscale %.9g imin %d dmin %.9g), ggml %.9g\n", name_of(type), what, s, i, (double)y, o.q[i], o.isc[i >> 4], (double)o.dscale, o.imin, (double)o.dmin, (double)ref[32 * s + i]);
                bad++;
            }
            st->qmin = MIN(st->qmin, (int)o.q[i]); st->qmax = MAX(st->qmax, (int)o.q[i]);
        }
        st->imin = MIN(st->imin, (int)MIN(o.isc[0], o.isc[1])); st->imax = MAX(st->imax, (int)MAX(o.isc[0], o.isc[1])); st->mmax = MAX(st->mmax, (int)o.imin);
        // the dot form against a float dot of ggml's values (rounding of the 32 float weights only)
        double want = 0, size = 0;
        for (int i = 0; i < 32; i++) {
            want += (double)ref[32 * s + i] * a[32 * s + i];
            const float sc = o.dscale * (float)o.isc[i >> 4];
            size += fabs((double)(sc * (float)o.q[i]) * a[32 * s + i]) + fabs((double)(o.dmin * (float)o.imin) * a[32 * s + i]);
        }
        const double got = qd_dot32_ref(type, &o, a + 32 * s);
        const int ex = qx_check_sub(type, &o, a + 32 * s, ref + 32 * s);
        if (ex == 1) { if (!st->ex_bad) printf("EXACT %s %s sub %d: the dpas model differs from the exact dot of ggml's weights\n", name_of(type), what, s); st->ex_bad++; }
        st->ex_skip += ex == 2;
        const int bm = lowiq_batch_sub(type, &o, a + 32 * s, ref + 32 * s);
        if (bm == 1) { if (!st->bm_bad) printf("BATCH %s %s sub %d: the batch kernels' accumulation (two_scale_combine) differs from the exact dot of ggml's weights\n", name_of(type), what, s); st->bm_bad++; }
        st->bm_skip += bm == 2;
        st->bm_n += bm != 3;
        if (fabs(got - want) > 1e-6 * size + 1e-30) { if (!st->dot_bad) printf("DOT %s %s sub %d: formula %.12g, float dot %.12g\n", name_of(type), what, s, got, want); st->dot_bad++; }
    }
    st->blocks++;
    if (bad) st->bad++;
    return bad;
}

// Random and edge blocks. kind: 0 random, 1 zero scales, 2 max scales, 3 all sign bits set, 4 all ones, 5 all zeros. dk: 0 random finite d, 1 fp16 max, 2 smallest subnormal, 3 smallest normal, 4 one.
static void set_d(int type, uint8_t *b, uint32_t h) {
    if (type == QD_IQ1_M) {   // d lives in the top nibbles of the four scale words
        uint8_t *sc = b + 48;
        for (int k = 0; k < 4; k++) { sc[2 * k + 1] = (uint8_t)((sc[2 * k + 1] & 0x0f) | (((h >> (4 * k)) & 15u) << 4)); }
    } else {
        b[0] = (uint8_t)h; b[1] = (uint8_t)(h >> 8);
    }
}
static void make_block(int type, uint8_t *b, uint64_t *rs, int kind, int dk) {
    const int n = qd_block_bytes(type);
    for (int i = 0; i < n; i++) b[i] = kind == 4 ? 0xff : kind == 5 ? 0x00 : (uint8_t)(xs(rs) >> 40);
    uint32_t h;
    switch (dk) {
        case 1: h = 0x7bff; break;
        case 2: h = 0x0001; break;
        case 3: h = 0x0400; break;
        case 4: h = 0x3c00; break;
        default: h = (uint32_t)(xs(rs) >> 40) & 0xffffu; if (((h >> 10) & 31u) == 31u) h &= ~(1u << 10); break;   // finite
    }
    set_d(type, b, h);
    if (type == QD_Q4_K) { b[2] = (uint8_t)((xs(rs) >> 40)); b[3] = (uint8_t)(0x30 | ((xs(rs) >> 40) & 0x0f)); if (dk == 1) { b[2] = 0xff; b[3] = 0x7b; } }
    if (kind == 1 || kind == 2) {
        const uint8_t v = kind == 1 ? 0x00 : 0xff;
        switch (type) {
            case QD_Q4_K: memset(b + 4, v, 12); break;
            case QD_IQ3_S: memset(b + 106, v, 4); break;
            case QD_IQ3_XXS: case QD_IQ2_XXS: {
                const int off = type == QD_IQ3_XXS ? 2 + 64 : 2 + 4;
                for (int s = 0; s < 8; s++) { uint8_t *p = b + off + (type == QD_IQ3_XXS ? 4 : 8) * s; p[3] = (uint8_t)(kind == 1 ? (p[3] & 0x0f) : (p[3] | 0xf0)); }
                break;
            }
            case QD_IQ2_XS: memset(b + 66, v, 8); break;
            case QD_IQ2_S: memset(b + 74, v, 8); break;
            case QD_IQ1_S: for (int s = 0; s < 8; s++) { b[34 + 2 * s + 1] = (uint8_t)(kind == 1 ? (b[34 + 2 * s + 1] & 0x8f) : (b[34 + 2 * s + 1] | 0x70)); } break;
            case QD_IQ1_M: for (int k = 0; k < 4; k++) { b[48 + 2 * k] = v; b[48 + 2 * k + 1] = (uint8_t)((b[48 + 2 * k + 1] & 0xf0) | (v & 0x0f)); } break;
        }
        if (type == QD_IQ1_M) {   // the 3-bit scales only: bits 0..11 of each word; re-set d (the loop above set the low bytes fully)
            set_d(type, b, h);
        }
    } else if (kind == 3) {
        switch (type) {
            case QD_IQ3_S: memset(b + 74, 0xff, 32); break;
            case QD_IQ2_S: memset(b + 34, 0xff, 32); break;
            case QD_IQ3_XXS: case QD_IQ2_XXS: {
                const int off = type == QD_IQ3_XXS ? 2 + 64 : 2 + 4;
                for (int s = 0; s < 8; s++) { uint8_t *p = b + off + (type == QD_IQ3_XXS ? 4 : 8) * s; p[0] = p[1] = p[2] = 0xff; p[3] |= 0x0f; }
                break;
            }
            case QD_IQ2_XS: for (int i = 0; i < 32; i++) b[2 + 2 * i + 1] |= 0xfe; break;
            case QD_IQ1_S: for (int s = 0; s < 8; s++) b[34 + 2 * s + 1] |= 0x80; break;
            case QD_IQ1_M: for (int i = 0; i < 16; i++) b[32 + i] |= 0x88; break;
            default: break;
        }
    }
}

// Cover blocks (round 2): the k-th block of a type has its grid indices run through the rows k*N .. k*N + N - 1 (N indices per block) so that the first
// cover_count(type) blocks use every row of the type's grid, and its sign indices through the ksigns entries; the rest of the block (scales, d, signs not
// indexed) is random.
static int cover_count(int type) {
    switch (type) {
        case QD_IQ2_XXS: return 8;    // 32 indices per block, 256 rows
        case QD_IQ2_XS: return 16;    // 32 x 9 bits, 512 rows
        case QD_IQ2_S: return 32;     // 32 x 10 bits, 1024 rows
        case QD_IQ3_XXS: return 4;    // 64 indices, 256 rows
        case QD_IQ3_S: return 8;      // 64 x 9 bits, 512 rows
        case QD_IQ1_S: case QD_IQ1_M: return 64;   // 32 x 11 bits, 2048 rows
        default: return 0;
    }
}
static void make_cover(int type, uint8_t *b, uint64_t *rs, int k) {
    make_block(type, b, rs, 0, 0);
    switch (type) {
        case QD_IQ2_XXS:
            for (int s = 0; s < 8; s++) {
                uint8_t *p = b + 2 + 8 * s;
                uint32_t sg = 0;
                for (int l = 0; l < 4; l++) { p[l] = (uint8_t)((k * 32 + 4 * s + l) & 255); sg |= (uint32_t)((k * 32 + 4 * s + l) & 127) << (7 * l); }
                const uint32_t a1 = sg | (p[7] & 0xf0u) << 24;
                for (int l = 0; l < 4; l++) p[4 + l] = (uint8_t)(a1 >> (8 * l));
            }
            break;
        case QD_IQ3_XXS:
            for (int j = 0; j < 64; j++) b[2 + j] = (uint8_t)((k * 64 + j) & 255);
            for (int s = 0; s < 8; s++) {
                uint8_t *p = b + 2 + 64 + 4 * s;
                uint32_t sg = 0;
                for (int l = 0; l < 4; l++) sg |= (uint32_t)((k * 32 + 4 * s + l) & 127) << (7 * l);
                const uint32_t a = sg | (p[3] & 0xf0u) << 24;
                for (int l = 0; l < 4; l++) p[l] = (uint8_t)(a >> (8 * l));
            }
            break;
        case QD_IQ2_XS:
            for (int j = 0; j < 32; j++) {
                const uint32_t v = (uint32_t)((k * 32 + j) & 511) | (uint32_t)(((k * 32 + j) * 5 + 3) & 127) << 9;
                b[2 + 2 * j] = (uint8_t)v; b[2 + 2 * j + 1] = (uint8_t)(v >> 8);
            }
            break;
        case QD_IQ2_S:
            for (int s = 0; s < 8; s++) {
                uint8_t qh = 0;
                for (int l = 0; l < 4; l++) { const int idx = (k * 32 + 4 * s + l) & 1023; b[2 + 4 * s + l] = (uint8_t)idx; qh |= (uint8_t)((idx >> 8) << (2 * l)); }
                b[66 + s] = qh;
            }
            break;
        case QD_IQ3_S:
            for (int s = 0; s < 8; s++) {
                uint8_t qh = 0;
                for (int j = 0; j < 8; j++) { const int idx = (k * 64 + 8 * s + j) & 511; b[2 + 8 * s + j] = (uint8_t)idx; qh |= (uint8_t)((idx >> 8) << j); }
                b[66 + s] = qh;
            }
            break;
        case QD_IQ1_S:
            for (int s = 0; s < 8; s++) {
                uint32_t qh = qd_rd16(b + 34 + 2 * s) & 0xf000u;
                for (int l = 0; l < 4; l++) { const int idx = (k * 32 + 4 * s + l) & 2047; b[2 + 4 * s + l] = (uint8_t)idx; qh |= (uint32_t)(idx >> 8) << (3 * l); }
                b[34 + 2 * s] = (uint8_t)qh; b[34 + 2 * s + 1] = (uint8_t)(qh >> 8);
            }
            break;
        case QD_IQ1_M:
            for (int s = 0; s < 8; s++) {
                const int i0 = (k * 32 + 4 * s) & 2047, i1 = (k * 32 + 4 * s + 1) & 2047, i2 = (k * 32 + 4 * s + 2) & 2047, i3 = (k * 32 + 4 * s + 3) & 2047;
                b[4 * s] = (uint8_t)i0; b[4 * s + 1] = (uint8_t)i1; b[4 * s + 2] = (uint8_t)i2; b[4 * s + 3] = (uint8_t)i3;
                b[32 + 2 * s] = (uint8_t)((b[32 + 2 * s] & 0x88) | (i0 >> 8) | ((i1 >> 8) << 4));
                b[32 + 2 * s + 1] = (uint8_t)((b[32 + 2 * s + 1] & 0x88) | (i2 >> 8) | ((i3 >> 8) << 4));
            }
            break;
        default: break;
    }
}

static int run_random(int n) {
    Stats all[8];
    for (int t = 0; t < 8; t++) all[t] = stats_new();
    uint64_t rs = 88172645463325252ull;
    int fail = 0;
    for (int t = 0; t < 8; t++) {
        uint8_t b[256];
        for (int k = 0; k < n; k++) {
            const int kind = k % 6, dk = (k / 6) % 5;
            make_block(TYPES[t], b, &rs, kind, kind == 0 ? 0 : dk);
            const int bad = check_block(TYPES[t], b, &all[t], &rs, "random", NULL);
            if (bad && ++fail > 20) return 1;
        }
    }
    for (int t = 0; t < 8; t++) printf("%-8s blocks %llu  differing %llu  dot %llu  exact %llu (skipped %llu)  batch model %llu of %llu differing (skipped %llu)  q [%d, %d]  isc [%d, %d]  imin max %d\n", NAMES[t], (unsigned long long)all[t].blocks, (unsigned long long)all[t].bad, (unsigned long long)all[t].dot_bad, (unsigned long long)all[t].ex_bad, (unsigned long long)all[t].ex_skip, (unsigned long long)all[t].bm_bad, (unsigned long long)all[t].bm_n, (unsigned long long)all[t].bm_skip, all[t].qmin, all[t].qmax, all[t].imin, all[t].imax, all[t].mmax);
    for (int t = 0; t < 8; t++) if (all[t].bad || all[t].dot_bad || all[t].ex_bad || all[t].bm_bad) return 1;
    return 0;
}

typedef struct { int type; const uint8_t *data; uint64_t nblocks; const char *what; int i, nt; Stats st; } Job;
static void *job_run(void *p) {
    Job *j = p;
    uint64_t rs = 0x1234567ull + (uint64_t)j->i;
    const uint64_t bs = (uint64_t)qd_block_bytes(j->type);
    for (uint64_t k = (uint64_t)j->i; k < j->nblocks; k += (uint64_t)j->nt) check_block(j->type, j->data + k * bs, &j->st, &rs, j->what, NULL);
    return NULL;
}

static void run_blocks(int type, const uint8_t *data, uint64_t nblocks, const char *what, Stats *st) {
    enum { NT = 4 };
    Job jobs[NT];
    pthread_t th[NT];
    for (int i = 0; i < NT; i++) {
        jobs[i] = (Job){type, data, nblocks, what, i, NT, stats_new()};
        pthread_create(&th[i], NULL, job_run, &jobs[i]);
    }
    for (int i = 0; i < NT; i++) { pthread_join(th[i], NULL); stats_add(st, &jobs[i].st); }
}

static uint8_t *read_range(int fd, uint64_t off, uint64_t n) {
    uint8_t *v = malloc(n ? n : 1);
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = pread(fd, v + done, n - done, (off_t)(off + done));
        if (r <= 0) { fprintf(stderr, "read failed at %llu\n", (unsigned long long)(off + done)); exit(2); }
        done += (uint64_t)r;
    }
    return v;
}

static int run_gguf(const char *path) {
    struct gguf_init_params p = {true, NULL};
    struct gguf_context *g = gguf_init_from_file(path, p);
    if (!g) { fprintf(stderr, "cannot read %s\n", path); return 2; }
    const int fd = open(path, O_RDONLY);
    const uint64_t data_off = gguf_get_data_offset(g);
    Stats all[8];
    for (int t = 0; t < 8; t++) all[t] = stats_new();
    for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
        const int type = (int)gguf_get_tensor_type(g, i);
        if (slot(type) < 0) continue;
        const uint64_t size = gguf_get_tensor_size(g, i);
        uint8_t *buf = read_range(fd, data_off + gguf_get_tensor_offset(g, i), size);
        Stats st = stats_new();
        run_blocks(type, buf, size / (uint64_t)qd_block_bytes(type), gguf_get_tensor_name(g, i), &st);
        free(buf);
        printf("%-40s %-8s blocks %10llu differing %llu dot %llu  exact %llu (skipped %llu)  batch %llu of %llu\n", gguf_get_tensor_name(g, i), name_of(type), (unsigned long long)st.blocks, (unsigned long long)st.bad, (unsigned long long)st.dot_bad, (unsigned long long)st.ex_bad, (unsigned long long)st.ex_skip, (unsigned long long)st.bm_bad, (unsigned long long)st.bm_n);
        fflush(stdout);
        stats_add(&all[slot(type)], &st);
    }
    int rc = 0;
    for (int t = 0; t < 8; t++) {
        printf("TOTAL %-8s blocks %llu  differing %llu  dot %llu  exact %llu (skipped %llu)  batch model %llu of %llu differing (skipped %llu)  q [%d, %d]  isc [%d, %d]  imin max %d\n", NAMES[t], (unsigned long long)all[t].blocks, (unsigned long long)all[t].bad, (unsigned long long)all[t].dot_bad, (unsigned long long)all[t].ex_bad, (unsigned long long)all[t].ex_skip, (unsigned long long)all[t].bm_bad, (unsigned long long)all[t].bm_n, (unsigned long long)all[t].bm_skip, all[t].qmin, all[t].qmax, all[t].imin, all[t].imax, all[t].mmax);
        if (all[t].bad || all[t].dot_bad || all[t].ex_bad || all[t].bm_bad) rc = 1;
    }
    return rc;
}

static int run_raw(const char *tname, const char *path) {
    const int type = type_by_name(tname);
    const int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    const uint64_t size = (uint64_t)lseek(fd, 0, SEEK_END);
    uint8_t *buf = read_range(fd, 0, size);
    Stats st = stats_new();
    run_blocks(type, buf, size / (uint64_t)qd_block_bytes(type), path, &st);
    free(buf);
    printf("%s %s blocks %llu differing %llu dot %llu  exact %llu (skipped %llu)  batch model %llu of %llu differing (skipped %llu)  q [%d, %d]  isc [%d, %d]  imin max %d\n", path, tname, (unsigned long long)st.blocks, (unsigned long long)st.bad, (unsigned long long)st.dot_bad, (unsigned long long)st.ex_bad, (unsigned long long)st.ex_skip, (unsigned long long)st.bm_bad, (unsigned long long)st.bm_n, (unsigned long long)st.bm_skip, st.qmin, st.qmax, st.imin, st.imax, st.mmax);
    return st.bad || st.dot_bad || st.ex_bad || st.bm_bad || size % (uint64_t)qd_block_bytes(type) ? 1 : 0;
}

static FILE *gen_out;
static int gen_count;
static Stats gen_st;
static uint64_t gen_rs = 0xfeedfacecafebeefull;
static void emit(int type, const uint8_t *b) {
    float ref[256];
    if (check_block(type, b, &gen_st, &gen_rs, "gen", ref)) { fprintf(stderr, "refusing to write a golden record that the decoder does not reproduce\n"); exit(1); }
    const uint64_t h = fnv(ref, 256);
    const uint8_t t = (uint8_t)type;
    fwrite(&t, 1, 1, gen_out);
    fwrite(b, 1, (size_t)qd_block_bytes(type), gen_out);
    uint8_t hb[8];
    for (int k = 0; k < 8; k++) hb[k] = (uint8_t)(h >> (8 * k));
    fwrite(hb, 1, 8, gen_out);
    gen_count++;
}

static int run_gen(int argc, char **argv) {
    gen_out = fopen(argv[0], "wb");
    if (!gen_out) return 2;
    gen_st = stats_new();
    uint64_t *rs = &gen_rs;
    for (int t = 0; t < 8; t++) {
        uint8_t b[256];
        for (int k = 0; k < 6; k++) { make_block(TYPES[t], b, rs, 0, 0); emit(TYPES[t], b); }
        for (int kind = 1; kind <= 5; kind++) { make_block(TYPES[t], b, rs, kind, kind == 4 || kind == 5 ? 4 : 1); emit(TYPES[t], b); }
        make_block(TYPES[t], b, rs, 1, 2); emit(TYPES[t], b);
        make_block(TYPES[t], b, rs, 3, 3); emit(TYPES[t], b);
        make_block(TYPES[t], b, rs, 2, 1); emit(TYPES[t], b);
        for (int k = 0; k < cover_count(TYPES[t]); k++) { make_cover(TYPES[t], b, rs, k); emit(TYPES[t], b); }
        for (int a = 1; a < argc; a++) {   // TYPE:FILE
            char *arg = argv[a];
            char *c = strchr(arg, ':');
            if (!c) return 2;
            *c = 0;
            const int ty = type_by_name(arg);
            *c = ':';
            if (ty != TYPES[t]) continue;
            const int fd = open(c + 1, O_RDONLY);
            if (fd < 0) { fprintf(stderr, "cannot open %s\n", c + 1); return 2; }
            const uint64_t bs = (uint64_t)qd_block_bytes(ty), nb = (uint64_t)lseek(fd, 0, SEEK_END) / bs;
            const uint64_t idx[2] = {nb / 7, nb / 2 + 1};
            for (int r = 0; r < 2; r++) { uint8_t *v = read_range(fd, idx[r] * bs, bs); emit(ty, v); free(v); }
            close(fd);
        }
    }
    fclose(gen_out);
    printf("wrote %d records\n", gen_count);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 3 && !strcmp(argv[1], "random")) return run_random(atoi(argv[2]));
    if (argc >= 4 && !strcmp(argv[1], "raw")) return run_raw(argv[2], argv[3]);
    if (argc >= 3 && !strcmp(argv[1], "gguf")) return run_gguf(argv[2]);
    if (argc >= 3 && !strcmp(argv[1], "gen")) return run_gen(argc - 2, argv + 2);
    fprintf(stderr, "usage: qdecode_check random N | raw TYPE FILE | gguf FILE | gen OUT.bin [TYPE:FILE ...]\n");
    return 2;
}
