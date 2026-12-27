// Q4.12k-a: src/sycl/qdecode.h against the committed golden set tests/data/qdecode_blocks.bin: per record the type byte, one 256-weight block (qd_block_bytes) and the
// FNV-1a 64 hash (little endian) of the 256 float bit patterns of llama.cpp's dequantize_row_<type> for that block (written by tools/qdecode_check.c gen, which
// refuses to write a record its decoder does not reproduce; the file has random blocks, edge blocks (zero scales, max scales, all sign bits set, all ones, all zeros,
// fp16 extreme d), two real blocks of each type (GSQ-RCO IQ3_XXS file: IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M; antirez's file: Q4_K; Inkling-2-Mini-GSQ-RCO-Q2_K_XL:
// IQ1_S) and the cover blocks of round 2 (the grid indices run through every row of every grid table and the sign indices through every ksigns entry). No ggml and no
// model here: the oracle's output is the hash. Also checked: the integer ranges of the contract; the dot form of the contract in EXACT arithmetic with a model of the
// dpas accumulation (tests/qdecode_exact.h: int32 sums, one dpas or two with masked activations, then the float scale, against the exact sum of the decoded weights times
// the activations; a Q4_K block is within 2^-24 of it); that EVERY row of every grid table and every ksigns entry is used by the golden set (each row is flipped in
// turn and some record must decode differently); qd_f16 on all 65536 halves; and the IQ1_S scalar CPU dequantizer (iq1s_dequantize_row) against the same hashes.
// usage: test_qdecode qdecode_blocks.bin
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "tables.h"
#include "quant_iq1s.h"
#include "sycl/qdecode.h"
#include "qdecode_exact.h"
#include "lowiq_batch_model.h"
#include "lowiq_shapes.h"

static const qd_tables TB = {ksigns_iq2xs, iq2xxs_grid, iq2xs_grid, iq2s_grid, iq1s_grid, iq3xxs_grid, iq3s_grid};
static int failures;
#define CHECK(cond, ...) do { if (!(cond)) { if (failures++ < 20) { printf("FAIL: " __VA_ARGS__); printf("\n"); } } } while (0)

static uint64_t fnv(const float *y, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, y + i, 4);
        for (int k = 0; k < 4; k++) { h ^= (u >> (8 * k)) & 255u; h *= 1099511628211ull; }
    }
    return h;
}

static void check_f16() {
    for (uint32_t h = 0; h < 65536; h++) {
        const int e = (int)((h >> 10) & 31), m = (int)(h & 1023);
        const float got = qd_f16(h);
        if (e == 31) { CHECK(m ? (got != got) : isinf(got), "f16 %04x is not %s", h, m ? "NaN" : "Inf"); continue; }
        const double mag = e == 0 ? ldexp((double)m, -24) : ldexp((double)(1024 + m), e - 25);
        const double want = h & 0x8000 ? -mag : mag;
        CHECK((double)got == want && !!signbit(got) == !!signbit(want), "f16 %04x: %.9g, expected %.9g", h, (double)got, want);
    }
}

static uint64_t rng = 0x2545F4914F6CDD1Dull;
static uint32_t rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 32); }

enum { MAXREC = 1024 };
static int rtype[MAXREC];
static uint8_t rblk[MAXREC][256];
static int8_t rq[MAXREC][256];   // the decoded int8 values under the real tables (hash-checked)

static void decode_q(int type, const uint8_t *blk, const qd_tables *tb, int8_t *q) {
    for (int s = 0; s < 8; s++) {
        qd_sub o;
        qd_decode(type, blk, s, tb, &o);
        memcpy(q + 32 * s, o.q, 32);
    }
}

// every row of every table must be used: flip it, and some record that uses the table must decode differently
static void check_rows(int nrec) {
    static uint8_t ks[128];
    static uint64_t g2x[256], g2xs[512], g2s[1024], g1[2048];
    static uint32_t g3x[256], g3s[512];
    memcpy(ks, ksigns_iq2xs, sizeof ks); memcpy(g2x, iq2xxs_grid, sizeof g2x); memcpy(g2xs, iq2xs_grid, sizeof g2xs); memcpy(g2s, iq2s_grid, sizeof g2s);
    memcpy(g1, iq1s_grid, sizeof g1); memcpy(g3x, iq3xxs_grid, sizeof g3x); memcpy(g3s, iq3s_grid, sizeof g3s);
    const qd_tables tb = {ks, g2x, g2xs, g2s, g1, g3x, g3s};
    static const char *NAME[7] = {"ksigns_iq2xs", "iq2xxs_grid", "iq2xs_grid", "iq2s_grid", "iq1s_grid", "iq3xxs_grid", "iq3s_grid"};
    static const int ROWS[7] = {128, 256, 512, 1024, 2048, 256, 512};
    for (int t = 0; t < 7; t++) {
        int unused = 0;
        for (int r = 0; r < ROWS[t]; r++) {
            switch (t) {
                case 0: ks[r] ^= 1; break;
                case 1: g2x[r] ^= 0x0202020202020202ull; break;
                case 2: g2xs[r] ^= 0x0202020202020202ull; break;
                case 3: g2s[r] ^= 0x0202020202020202ull; break;
                case 4: g1[r] ^= 0x0202020202020202ull; break;
                case 5: g3x[r] ^= 0x02020202u; break;
                default: g3s[r] ^= 0x02020202u; break;
            }
            int used = 0;
            for (int k = 0; k < nrec && !used; k++) {
                const int ty = rtype[k];
                const int uses = t == 0 ? (ty == QD_IQ3_XXS || ty == QD_IQ2_XXS || ty == QD_IQ2_XS) : t == 1 ? ty == QD_IQ2_XXS : t == 2 ? ty == QD_IQ2_XS : t == 3 ? ty == QD_IQ2_S
                               : t == 4 ? (ty == QD_IQ1_S || ty == QD_IQ1_M) : t == 5 ? ty == QD_IQ3_XXS : ty == QD_IQ3_S;
                if (!uses) continue;
                int8_t q[256];
                decode_q(ty, rblk[k], &tb, q);
                used = memcmp(q, rq[k], 256) != 0;
            }
            switch (t) {
                case 0: ks[r] ^= 1; break;
                case 1: g2x[r] ^= 0x0202020202020202ull; break;
                case 2: g2xs[r] ^= 0x0202020202020202ull; break;
                case 3: g2s[r] ^= 0x0202020202020202ull; break;
                case 4: g1[r] ^= 0x0202020202020202ull; break;
                case 5: g3x[r] ^= 0x02020202u; break;
                default: g3s[r] ^= 0x02020202u; break;
            }
            if (!used) unused++;
        }
        CHECK(unused == 0, "%s: %d of %d rows are not used by the golden set", NAME[t], unused, ROWS[t]);
    }
}

static void check_e8m0() {
    for (int x = 0; x < 256; x++) {
        const float got = qd_e8m0_half((uint8_t)x);
        const float want = ldexpf(1.0f, x - 128);
        CHECK(memcmp(&got, &want, 4) == 0, "e8m0 %d: got %.9g, want %.9g", x, (double)got, (double)want);
    }
}

static void check_mxfp4() {
    static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    for (int round = 0; round < 256; round++) {
        uint8_t blk[136];
        for (int s = 0; s < 8; s++) {
            uint8_t *mb = blk + 17 * s;
            mb[0] = (uint8_t)((round + s * 31) & 255);
            for (int j = 0; j < 16; j++) mb[1 + j] = round == 0 ? 0 : round == 1 ? 0xff : (uint8_t)rnd();
        }
        int8_t a[256];
        for (int i = 0; i < 256; i++) a[i] = (int8_t)(rnd() >> 24);
        for (int s = 0; s < 8; s++) {
            const uint8_t *mb = blk + 17 * s;
            qd_sub o;
            qd_decode(QD_MXFP4, blk, s, &TB, &o);
            CHECK(o.isc[0] == 1 && o.isc[1] == 1 && o.imin == 0 && o.dmin == 0.0f, "MXFP4 round %d sub %d: bad scales/min", round, s);
            const float d = qd_e8m0_half(mb[0]);
            CHECK(memcmp(&o.dscale, &d, 4) == 0, "MXFP4 round %d sub %d: bad dscale", round, s);
            float y[32];
            double dsum = 0.0, size = 0.0;
            for (int j = 0; j < 16; j++) {
                const int8_t q0 = kv[mb[1 + j] & 0x0fu], q1 = kv[mb[1 + j] >> 4];
                CHECK(o.q[j] == q0 && o.q[j + 16] == q1, "MXFP4 round %d sub %d j %d: nibble decode mismatch", round, s, j);
            }
            for (int i = 0; i < 32; i++) {
                y[i] = qd_value(&o, i);
                const float ref = (float)o.q[i] * d;
                CHECK(memcmp(&y[i], &ref, 4) == 0, "MXFP4 round %d sub %d i %d: value mismatch", round, s, i);
                dsum += (double)y[i] * a[32 * s + i];
                size += fabs((double)y[i] * a[32 * s + i]);
            }
            if (mb[0] <= 251) { // y[i] stays finite in float32 (12 * 2^(251-128) < FLT_MAX)
                const double got = qd_dot32_ref(QD_MXFP4, &o, a + 32 * s);
                CHECK(fabs(got - dsum) <= 1e-6 * size + 1e-45, "MXFP4 round %d sub %d: dot form %.12g, ref %.12g", round, s, got, dsum);
            }
            if (mb[0] >= 2 && mb[0] <= 240) CHECK(lowiq_batch_sub(QD_MXFP4, &o, a + 32 * s, y) != 1, "MXFP4 round %d sub %d: batch model mismatch", round, s);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_qdecode qdecode_blocks.bin\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    check_f16();
    check_e8m0();
    check_mxfp4();
    int records[32] = {0}, n = 0, split_diff = 0, exact_skipped = 0, batch_skipped = 0, batch_n = 0, batch_split = 0, words_checked = 0;
    uint8_t tb;
    while (fread(&tb, 1, 1, f) == 1) {
        const int type = tb, bs = qd_block_bytes(type);
        CHECK(bs > 0, "record %d: unknown type %d", n, type);
        if (bs <= 0) return 1;
        uint8_t blk[256], hb[8];
        if (fread(blk, 1, (size_t)bs, f) != (size_t)bs || fread(hb, 1, 8, f) != 8) { printf("FAIL: record %d is truncated\n", n); return 1; }
        uint64_t want = 0;
        for (int k = 0; k < 8; k++) want |= (uint64_t)hb[k] << (8 * k);
        if (n >= MAXREC) { printf("FAIL: more than %d records\n", MAXREC); return 1; }
        rtype[n] = type;
        memcpy(rblk[n], blk, (size_t)bs);
        float y[256];
        int8_t a[256];
        for (int i = 0; i < 256; i++) a[i] = (int8_t)(rnd() >> 24);
        for (int s = 0; s < 8; s++) {
            qd_sub o;
            qd_decode(type, blk, s, &TB, &o);
            { // Q4.12k-b2-b: the word decoder of the IQ2 types gives the same 32 weights and scales
                uint32_t w[8];
                int16_t isc[2];
                float ds;
                const int took = qd_decode_words_iq2(type, blk, s, &TB, w, isc, &ds);
                CHECK(took == (type == QD_IQ2_S || type == QD_IQ2_XS || type == QD_IQ2_XXS), "record %d (%d): word decoder taken %d", n, type, took);
                if (took) {
                    int same = isc[0] == o.isc[0] && isc[1] == o.isc[1] && ds == o.dscale;
                    for (int i = 0; i < 32; i++) same &= (int8_t)(uint8_t)(w[i / 4] >> (8 * (i & 3))) == o.q[i];
                    CHECK(same, "record %d (%d) sub %d: the word decoder differs from the byte decoder", n, type, s);
                    words_checked++;
                }
            }
            double dsum = 0, size = 0;
            for (int i = 0; i < 32; i++) {
                y[32 * s + i] = qd_value(&o, i);
                const int q = o.q[i];
                // the contract's integer ranges
                if (type == QD_Q4_K) CHECK(q >= 0 && q <= 15, "record %d (%d) sub %d: Q4_K q %d", n, type, s, q);
                else if (type == QD_IQ1_S || type == QD_IQ1_M) CHECK(abs(q) <= 9 && (q & 1), "record %d (%d) sub %d: IQ1 q %d", n, type, s, q);
                else CHECK(q != 0 && abs(q) <= 62, "record %d (%d) sub %d: q %d", n, type, s, q);
                dsum += (double)y[32 * s + i] * a[32 * s + i];
                size += fabs((double)(o.dscale * (float)o.isc[i >> 4]) * q * a[32 * s + i]) + fabs((double)(o.dmin * (float)o.imin) * a[32 * s + i]);
            }
            CHECK(o.isc[0] >= (type == QD_Q4_K ? 0 : 1) && o.isc[1] >= (type == QD_Q4_K ? 0 : 1) && o.isc[0] <= 63 && o.isc[1] <= 63, "record %d (%d) sub %d: scale %d %d", n, type, s, o.isc[0], o.isc[1]);
            CHECK(type == QD_Q4_K || (o.imin == 0 && o.dmin == 0.0f), "record %d (%d) sub %d: min on a type without one", n, type, s);
            const double got = qd_dot32_ref(type, &o, a + 32 * s);
            CHECK(fabs(got - dsum) <= 1e-6 * size + 1e-30, "record %d (%d) sub %d: dot form %.12g, float dot %.12g", n, type, s, got, dsum);
            // the dpas model against the decoded weights, in exact arithmetic
            const int ex = qx_check_sub(type, &o, a + 32 * s, y + 32 * s);
            CHECK(ex != 1, "record %d (%d) sub %d: the dpas model (%s) differs from the exact dot of the decoded weights", n, type, s, qd_split16(type) ? "two dpas" : "one dpas");
            exact_skipped += ex == 2;
            // the batch kernels' accumulation per sub-block (src/sycl/two_scale.h, the function the kernels call), against the same exact dot (Q4.12k-b1 round 3)
            const int bm = lowiq_batch_sub(type, &o, a + 32 * s, y + 32 * s);
            CHECK(bm != 1, "record %d (%d) sub %d: the batch kernels' accumulation (%s) differs from the exact dot of the decoded weights", n, type, s, two_scale_type((uint32_t)type) ? "two steps" : "one step");
            batch_skipped += bm == 2;
            batch_n += bm != 3;
            batch_split += bm != 3 && two_scale_type((uint32_t)type) && o.isc[0] != o.isc[1];
            split_diff += qd_split16(type) && o.isc[0] != o.isc[1];
        }
        const uint64_t h = fnv(y, 256);
        CHECK(h == want, "record %d (%s): decoded values hash %016llx, ggml's %016llx", n, type == QD_Q4_K ? "Q4_K" : type == QD_IQ3_S ? "IQ3_S" : type == QD_IQ3_XXS ? "IQ3_XXS" : type == QD_IQ2_S ? "IQ2_S" : type == QD_IQ2_XS ? "IQ2_XS" : type == QD_IQ2_XXS ? "IQ2_XXS" : type == QD_IQ1_M ? "IQ1_M" : "IQ1_S", (unsigned long long)h, (unsigned long long)want);
        if (type == QD_IQ1_S) {
            float r[256];
            iq1s_dequantize_row(blk, r, 256);
            CHECK(fnv(r, 256) == want, "record %d: iq1s_dequantize_row hash %016llx, ggml's %016llx", n, (unsigned long long)fnv(r, 256), (unsigned long long)want);
        }
        decode_q(type, blk, &TB, rq[n]);
        records[type]++;
        n++;
    }
    fclose(f);
    check_rows(n);
    CHECK(split_diff >= 100, "only %d sub-blocks of the per-16 types have different scales in their halves", split_diff);
    CHECK(exact_skipped == 0, "%d sub-blocks were not representable in the exact model", exact_skipped);
    CHECK(batch_skipped == 0, "%d sub-blocks were not representable in the batch kernels' model", batch_skipped);
    CHECK(batch_split >= 100, "only %d sub-blocks with different half scales went through the batch kernels' two-step model", batch_split);
    // the shapes of the GPU check of the low-bit IQ kernels obey their rule (tests/lowiq_shapes.h)
    static const int LOWIQ_TYPES[6] = {QD_IQ3_XXS, QD_IQ2_XXS, QD_IQ2_XS, QD_IQ2_S, QD_IQ1_M, QD_IQ1_S};
    for (int t = 0; t < 6; t++)
        for (int k = 0; k < LOWIQ_NSHAPES; k++) CHECK(lowiq_row_ok(LOWIQ_TYPES[t], LOWIQ_SHAPES[k].n_in), "check_lowiq shape %d x %d: a row of type %d is not a multiple of 2 bytes (or n_in not a multiple of 64)", LOWIQ_SHAPES[k].n_in, LOWIQ_SHAPES[k].rows, LOWIQ_TYPES[t]);
    // 768 = 3 * 256 genuinely exercises non-4-byte (2-byte only) row alignment (IQ3_XXS: 3 * 98 = 294 bytes)
    CHECK(((768 / 256) * qd_block_bytes(QD_IQ3_XXS)) % 4 == 2, "expected 768-wide IQ3_XXS row to be 2-byte aligned, not 4-byte aligned");
    static const int ALL[8] = {QD_Q4_K, QD_IQ3_S, QD_IQ3_XXS, QD_IQ2_S, QD_IQ2_XS, QD_IQ2_XXS, QD_IQ1_M, QD_IQ1_S};
    for (int i = 0; i < 8; i++) CHECK(records[ALL[i]] >= 10, "type %d has %d records", ALL[i], records[ALL[i]]);
    // every sign byte on random and all-zero magnitudes: the 4-byte negate has no borrow between the bytes
    for (int sg = 0; sg < 256; sg++)
        for (int k = 0; k < 64; k++) {
            const uint32_t v = k ? rnd() : 0u, got = qd_neg_bytes(v, (uint32_t)sg & 15u);
            for (int j = 0; j < 4; j++) {
                const uint8_t x = (uint8_t)(v >> (8 * j)), want = (sg >> j) & 1 ? (uint8_t)(0 - x) : x;
                CHECK((uint8_t)(got >> (8 * j)) == want, "qd_neg_bytes(%08x, %x) byte %d is %02x, want %02x", v, sg & 15, j, (uint8_t)(got >> (8 * j)), want);
            }
        }
    CHECK(words_checked > 100, "the word decoder was checked on %d sub-blocks", words_checked);
    printf("%d records, %d sub-blocks with different half scales (%d of %d through the batch kernels' model), %d failures\n", n, split_diff, batch_split, batch_n, failures);
    return failures ? 1 : 0;
}
