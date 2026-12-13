// Q4.10k-b-draft: the reference of the format-generic expert kernel check, made by sluice's own CPU code (run under Intel SDE on carl: the dot products need AVX-VNNI-INT8).
// usage: kb_ref_cpu TYPE RAW N_IN N_ROWS E_FIRST E_COUNT M SEED OUTDIR
//   RAW: a raw expert tensor [n_expert][N_ROWS][N_IN] (tools/qdecode_extract.py cuts one out of a GGUF by offset); TYPE the ggml type id (12 Q4_K, 18 IQ3_XXS, 16 IQ2_XXS, 17 IQ2_XS, 21 IQ3_S, 22 IQ2_S, 29 IQ1_M);
//   experts E_FIRST .. E_FIRST + E_COUNT - 1, M random inputs (Gaussian with a few outliers, seeded), each quantized by quant_input (the Q8_K form the GPU path reads too).
// Writes OUTDIR/q.bin (int8 [M][N_IN]), d.bin (float [M][N_IN / 256]: the Q8_K block scales), y.bin (float [E_COUNT][M][N_ROWS]: quant_dot_for(TYPE) of every row with every input).
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "quant.h"

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } q8k;

static uint64_t st;
static double rnd(void) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return (double)(st >> 11) / 9007199254740992.0; }
static float gauss(void) { return (float)(sqrt(-2.0 * log(rnd() + 1e-300)) * cos(6.283185307179586 * rnd())); }

int main(int argc, char **argv) {
    if (argc < 10) { fprintf(stderr, "usage: kb_ref_cpu TYPE RAW N_IN N_ROWS E_FIRST E_COUNT M SEED OUTDIR\n"); return 2; }
    const uint32_t type = (uint32_t)atoi(argv[1]);
    const char *raw = argv[2];
    const int n_in = atoi(argv[3]), n_rows = atoi(argv[4]), e0 = atoi(argv[5]), ne = atoi(argv[6]), M = atoi(argv[7]);
    st = 0x9E3779B97F4A7C15ull ^ (uint64_t)atoll(argv[8]);
    const char *out = argv[9];
    const size_t rb = quant_input_bytes(type, n_in) / (n_in / 256) / 1 * 0 + 0;  // placeholder to keep the include used
    (void)rb;
    // row bytes of the type
    size_t row_bytes = 0;
    switch (type) { case 12: row_bytes = 144; break; case 21: row_bytes = 110; break; case 18: row_bytes = 98; break; case 22: row_bytes = 82; break; case 17: row_bytes = 74; break; case 16: row_bytes = 66; break; case 29: row_bytes = 56; break; default: fprintf(stderr, "type %u\n", type); return 2; }
    row_bytes *= (size_t)(n_in / 256);
    const size_t exp_bytes = row_bytes * (size_t)n_rows;
    FILE *f = fopen(raw, "rb");
    if (!f) { perror(raw); return 2; }
    uint8_t *w = malloc(exp_bytes * (size_t)ne);
    fseek(f, (long)(exp_bytes * (size_t)e0), SEEK_SET);
    if (fread(w, 1, exp_bytes * (size_t)ne, f) != exp_bytes * (size_t)ne) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);
    const int nb = n_in / 256;
    q8k *in = malloc(sizeof(q8k) * (size_t)nb * (size_t)M);
    float *x = malloc(sizeof(float) * (size_t)n_in);
    for (int m = 0; m < M; m++) {
        for (int i = 0; i < n_in; i++) { x[i] = gauss() * (rnd() < 0.01 ? 8.0f : 1.0f); }
        quant_input(type, x, in + (size_t)m * (size_t)nb, n_in);
    }
    char path[1024];
    snprintf(path, sizeof path, "%s/q.bin", out); FILE *fq = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/d.bin", out); FILE *fd = fopen(path, "wb");
    snprintf(path, sizeof path, "%s/y.bin", out); FILE *fy = fopen(path, "wb");
    if (!fq || !fd || !fy) { perror("out"); return 2; }
    for (int m = 0; m < M; m++)
        for (int b = 0; b < nb; b++) { const q8k *blk = in + (size_t)m * (size_t)nb + (size_t)b; fwrite(blk->qs, 1, 256, fq); }
    for (int m = 0; m < M; m++)
        for (int b = 0; b < nb; b++) fwrite(&in[(size_t)m * (size_t)nb + (size_t)b].d, 4, 1, fd);
    quant_dot_fn dot = quant_dot_for(type);
    float *y = malloc(sizeof(float) * (size_t)n_rows);
    for (int e = 0; e < ne; e++)
        for (int m = 0; m < M; m++) {
            for (int r = 0; r < n_rows; r++) y[r] = dot(n_in, w + exp_bytes * (size_t)e + row_bytes * (size_t)r, in + (size_t)m * (size_t)nb);
            fwrite(y, 4, (size_t)n_rows, fy);
        }
    fclose(fq); fclose(fd); fclose(fy);
    printf("type %u n_in %d rows %d experts %d..%d members %d: wrote q.bin d.bin y.bin\n", type, n_in, n_rows, e0, e0 + ne - 1, M);
    return 0;
}
