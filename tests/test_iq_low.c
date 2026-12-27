// Q4.7b: the CPU kernels of the low-bit IQ types (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS) against llama.cpp's reference dequantization (ggml-quants.c, linked from
// reference/llama.cpp-qwen4/build): sluice's quant_decode_row must give the same floats bit for bit, and its dot products must equal a float dot of the dequantized weights with the
// dequantized Q8_K input within rounding; the four-input dot equals the single one exactly. Random blocks always; with a GGUF argument also real blocks of its tensors of each type
// (the registered file is Inkling-2-Mini-GSQ-RCO-Q2_K_XL, which has all five). The test reads that header itself: gguf.c refuses a file with a type sluice does not know (Inkling's Q2_0).
// usage: test_iq_low [model.gguf]
#define _GNU_SOURCE
#include "gguf.h"
#include "quant.h"
#include "util.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

void dequantize_row_iq1_s(const void *x, float *y, int64_t k);
void dequantize_row_iq1_m(const void *x, float *y, int64_t k);
void dequantize_row_iq2_xxs(const void *x, float *y, int64_t k);
void dequantize_row_iq2_xs(const void *x, float *y, int64_t k);
void dequantize_row_iq2_s(const void *x, float *y, int64_t k);
void dequantize_row_iq3_xxs(const void *x, float *y, int64_t k);

typedef struct { uint32_t type; const char *name; size_t block_bytes; void (*ref)(const void *, float *, int64_t); } kind;
static const kind KINDS[] = {
    {19, "IQ1_S", 50, dequantize_row_iq1_s},     {29, "IQ1_M", 56, dequantize_row_iq1_m},     {16, "IQ2_XXS", 66, dequantize_row_iq2_xxs},
    {17, "IQ2_XS", 74, dequantize_row_iq2_xs},   {22, "IQ2_S", 82, dequantize_row_iq2_s},     {18, "IQ3_XXS", 98, dequantize_row_iq3_xxs},
};
enum { NB = 8, N = NB * 256 };
typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } q8k;

static uint64_t state = 88172645463325252ull;
static uint32_t next_u32(void) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return (uint32_t)(state >> 32); }

static int failures;
static long blocks_checked;

// One row of NB blocks: decode bit for bit, dot and dot4 against the float dot.
static void check_row(const kind *k, const uint8_t *row, const char *what) {
    static float ref[N], got[N], x[4][N];
    static q8k y[4][NB];
    k->ref(row, ref, N);
    quant_decode_row(k->type, row, got, N);
    for (int i = 0; i < N; i++)
        if (memcmp(&ref[i], &got[i], 4)) {
            if (failures++ < 10) printf("FAIL %s %s: value %d is %.9g, the reference %.9g\n", k->name, what, i, (double)got[i], (double)ref[i]);
            return;
        }
    const void *in[4];
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < N; i++) x[j][i] = ((float)(next_u32() >> 8) / 8388608.0f - 1.0f) * 3.0f;
        quant_input(k->type, x[j], y[j], N);
        in[j] = y[j];
    }
    float four[4];
    quant_dot4_for(k->type)(N, row, in, four);
    for (int j = 0; j < 4; j++) {
        double want = 0, size = 0;
        for (int b = 0; b < NB; b++)
            for (int i = 0; i < 256; i++) {
                const double t = (double)ref[b * 256 + i] * (double)y[j][b].d * y[j][b].qs[i];
                want += t;
                size += fabs(t);
            }
        const float one = quant_dot_for(k->type)(N, row, y[j]);
        if (fabs(one - want) > 1e-5 * size + 1e-6) {
            if (failures++ < 10) printf("FAIL %s %s: dot %.9g, expected %.9g\n", k->name, what, (double)one, want);
            return;
        }
        if (memcmp(&one, &four[j], 4)) {
            if (failures++ < 10) printf("FAIL %s %s: input %d of the four-input dot gives %.9g, alone %.9g\n", k->name, what, j, (double)four[j], (double)one);
            return;
        }
    }
    blocks_checked += NB;
}

// A GGUF header, read only as far as the tensor list.
static void get(FILE *f, void *p, size_t n) { if (fread(p, 1, n, f) != n) die("short GGUF header"); }
static uint32_t get32(FILE *f) { uint32_t v; get(f, &v, 4); return v; }
static uint64_t get64(FILE *f) { uint64_t v; get(f, &v, 8); return v; }
static void get_string(FILE *f, char *out, size_t size) {
    const uint64_t n = get64(f);
    const size_t keep = n < size - 1 ? (size_t)n : size - 1;
    get(f, out, keep);
    out[keep] = 0;
    if (fseek(f, (long)(n - keep), SEEK_CUR)) die_errno("seek");
}
static void skip_value(FILE *f, uint32_t t) {
    static const int size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    char s[8];
    if (t == 8) get_string(f, s, sizeof s);
    else if (t == 9) {
        const uint32_t el = get32(f);
        for (uint64_t i = 0, n = get64(f); i < n; i++) skip_value(f, el);
    } else if (t < 13 && size[t]) { if (fseek(f, size[t], SEEK_CUR)) die_errno("seek"); }
    else die("GGUF value type %u", t);
}

static void check_file(const char *path, uint8_t *row) {
    FILE *f = fopen(path, "rb");
    if (!f) die_errno("open the model");
    if (get32(f) != 0x46554747u) die("%s is not a GGUF file", path);
    get32(f);
    const uint64_t nt = get64(f), nkv = get64(f);
    uint64_t alignment = 32;
    char name[96];
    for (uint64_t i = 0; i < nkv; i++) {
        get_string(f, name, sizeof name);
        const uint32_t t = get32(f);
        if (!strcmp(name, "general.alignment") && t == 4) alignment = get32(f);
        else skip_value(f, t);
    }
    typedef struct { char name[96]; uint32_t type; uint64_t values, offset; } info;
    info *ts = xcalloc(nt, sizeof *ts);
    for (uint64_t i = 0; i < nt; i++) {
        get_string(f, ts[i].name, sizeof ts[i].name);
        ts[i].values = 1;
        for (uint32_t d = 0, nd = get32(f); d < nd; d++) ts[i].values *= get64(f);
        ts[i].type = get32(f);
        ts[i].offset = get64(f);
    }
    const uint64_t base = ((uint64_t)ftell(f) + alignment - 1) / alignment * alignment;
    for (size_t t = 0; t < sizeof KINDS / sizeof *KINDS; t++) {
        const kind *k = &KINDS[t];
        long rows = 0;
        int tensors = 0;
        for (uint64_t i = 0; i < nt && !failures; i++) {
            if (ts[i].type != k->type) continue;
            tensors++;
            const uint64_t nblk = ts[i].values / 256;
            for (int s = 0; s < 64; s++, rows++) { // 64 stretches of 8 blocks spread over the tensor
                const uint64_t at = (nblk - NB) / 63 * (uint64_t)s;
                read_full(fileno(f), row, NB * k->block_bytes, base + ts[i].offset + at * k->block_bytes);
                check_row(k, row, ts[i].name);
            }
        }
        printf("%s: %d tensors of the model, %ld rows of %d real blocks, %d failures\n", k->name, tensors, rows, NB, failures);
        if (!tensors && k->type != 19) { printf("FAIL %s: the model has no tensor of this type\n", k->name); failures++; }
    }
    free(ts);
    fclose(f);
}

int main(int argc, char **argv) {
    uint8_t *row = xaligned(NB * 110);
    for (size_t t = 0; t < sizeof KINDS / sizeof *KINDS; t++) {
        const kind *k = &KINDS[t];
        if (gguf_row_bytes(k->type, N) != NB * k->block_bytes || !quant_dot_for(k->type) || !quant_dot4_for(k->type)) {
            printf("FAIL %s: no row size, dot or four-input dot for type %u\n", k->name, k->type);
            failures++;
            continue;
        }
        for (int round = 0; round < 3000; round++) {
            for (size_t i = 0; i < NB * k->block_bytes; i++) row[i] = round == 0 ? 0 : round == 1 ? 0xff : (uint8_t)next_u32();
            // a finite F16 block scale: the first two bytes, or for IQ1_M the top 4 bits of the first four 16-bit scale words (0x3???)
            for (int b = 0; b < NB; b++) {
                uint8_t *p = row + (size_t)b * k->block_bytes;
                const uint16_t d = (uint16_t)(0x3000 + (next_u32() & 0x0fff));
                if (k->type == 29) {
                    for (int w = 0; w < 4; w++) {
                        uint16_t s;
                        memcpy(&s, p + 48 + 2 * w, 2);
                        s = (uint16_t)((s & 0x0fff) | (((d >> (4 * w)) & 0xf) << 12));
                        memcpy(p + 48 + 2 * w, &s, 2);
                    }
                } else memcpy(p, &d, 2);
            }
            check_row(k, row, "random");
        }
        printf("%s: %ld random blocks checked so far, %d failures\n", k->name, blocks_checked, failures);
    }

    if (argc > 1 && !failures) check_file(argv[1], row);
    printf(failures ? "iq_low: %d FAILED\n" : "iq_low: PASS\n", failures);
    return failures ? 1 : 0;
}
