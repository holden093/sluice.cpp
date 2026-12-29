// Unit tests for activation steering (src/steer.{h,c}):
//   - SHA-256 test vector
//   - mode & layer-range parsing and refusals
//   - GGUF v3 control-vector loading (F32, F16, BF16) and raw SLVS v1 loading
//   - refusal on bad dimensions, out-of-range layers, corrupt/truncated files, NaN/Inf, duplicate tensors, bad magic
//   - add & project math (including zero-norm vector skip, layer filtering)
//   - scale 0.0f strict byte-identity (including -0.0f)
//   - deterministic fingerprint invalidation on file, mode, scale, and layer-range changes
#include "steer.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_fail = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fail++; \
    } \
} while (0)

static void write_file(const char *path, const void *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    if (n && fwrite(data, 1, n, f) != n) { perror("fwrite"); exit(1); }
    fclose(f);
}

static void put_u16(FILE *f, uint16_t v) { fwrite(&v, 2, 1, f); }
static void put_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void put_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void put_str(FILE *f, const char *s) {
    const uint64_t n = strlen(s);
    put_u64(f, n);
    fwrite(s, 1, (size_t)n, f);
}

static uint16_t f32_to_fp16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return (uint16_t)(u >> 16);
}

static void write_gguf_cv(const char *path, int n_tensors, const int *layers, const uint32_t *types, int n_embd, const float *vecs) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    fwrite("GGUF", 1, 4, f);
    put_u32(f, 3);
    put_u64(f, (uint64_t)n_tensors);
    put_u64(f, 1); // 1 KV
    put_str(f, "general.type");
    put_u32(f, 8);
    put_str(f, "controlvector");

    uint64_t off = 0;
    for (int i = 0; i < n_tensors; i++) {
        char name[64];
        snprintf(name, sizeof name, "direction.%d", layers[i]);
        put_str(f, name);
        put_u32(f, 1);
        put_u64(f, (uint64_t)n_embd);
        put_u32(f, types[i]);
        put_u64(f, off);
        const size_t el = types[i] == 0 ? 4 : 2;
        uint64_t nb = (uint64_t)n_embd * el;
        nb = (nb + 31u) & ~(uint64_t)31u;
        off += nb;
    }
    long pos = ftell(f);
    while (pos % 32 != 0) { fputc(0, f); pos++; }
    for (int i = 0; i < n_tensors; i++) {
        const float *v = vecs + (size_t)i * (size_t)n_embd;
        for (int j = 0; j < n_embd; j++) {
            if (types[i] == 0) fwrite(&v[j], 4, 1, f);
            else if (types[i] == 1) put_u16(f, f32_to_fp16(v[j]));
            else put_u16(f, f32_to_bf16(v[j]));
        }
        long p = ftell(f);
        while (p % 32 != 0) { fputc(0, f); p++; }
    }
    fclose(f);
}

static void write_slvs(const char *path, uint32_t ver, uint32_t n_layer, uint32_t n_embd, uint32_t site, uint32_t flags, const float *vecs) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    fwrite("SLVS", 1, 4, f);
    put_u32(f, ver);
    put_u32(f, n_layer);
    put_u32(f, n_embd);
    put_u32(f, site);
    put_u32(f, flags);
    if (vecs) fwrite(vecs, sizeof(float), (size_t)n_layer * (size_t)n_embd, f);
    fclose(f);
}

static void test_sha256_vec(void) {
    uint8_t d[32];
    steer_sha256("abc", 3, d);
    const uint8_t want[32] = {
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
    };
    CHECK(memcmp(d, want, 32) == 0, "SHA-256('abc') mismatch");
}

static void test_parsers(void) {
    int m = -1, a = -1, b = -1;
    CHECK(steer_parse_mode("add", &m) == 0 && m == STEER_ADD, "parse add");
    CHECK(steer_parse_mode("project", &m) == 0 && m == STEER_PROJECT, "parse project");
    CHECK(steer_parse_mode("sub", &m) < 0, "reject bad mode");
    CHECK(steer_parse_mode("", &m) < 0, "reject empty mode");
    CHECK(steer_parse_layers("4-39", &a, &b) == 0 && a == 4 && b == 39, "parse 4-39");
    CHECK(steer_parse_layers("7", &a, &b) == 0 && a == 7 && b == 7, "parse 7");
    CHECK(steer_parse_layers("10-5", &a, &b) < 0, "reject reversed range");
    CHECK(steer_parse_layers("-1-5", &a, &b) < 0, "reject negative");
    CHECK(steer_parse_layers("1-2-3", &a, &b) < 0, "reject triple dash");
    CHECK(steer_parse_layers("abc", &a, &b) < 0, "reject non-numeric");
}

static void test_gguf_formats_and_math(void) {
    char p_gguf[128], p_gguf2[128], p_slvs[128], err[256];
    snprintf(p_gguf, sizeof p_gguf, "/tmp/test_steer_%d.gguf", (int)getpid());
    snprintf(p_gguf2, sizeof p_gguf2, "/tmp/test_steer2_%d.gguf", (int)getpid());
    snprintf(p_slvs, sizeof p_slvs, "/tmp/test_steer_%d.slvs", (int)getpid());

    const int D = 64, L = 4;
    const int layers[3] = {1, 2, 3};
    const uint32_t types[3] = {0, 1, 30}; // F32, F16, BF16
    float vecs[3 * 64];
    memset(vecs, 0, sizeof vecs);
    // layer 1 (F32): [3, 4, 0, ...] -> norm = 5
    vecs[0 * D + 0] = 3.0f;
    vecs[0 * D + 1] = 4.0f;
    // layer 2 (F16): [1, -1, 0, ...]
    vecs[1 * D + 0] = 1.0f;
    vecs[1 * D + 1] = -1.0f;
    // layer 3 (BF16): zero-norm vector (safe skip in project mode)
    write_gguf_cv(p_gguf, 3, layers, types, D, vecs);

    // Load in ADD mode with layer range 1-2
    steer_vec *sv_add = steer_load(p_gguf, L, D, STEER_ADD, 1, 2, err, sizeof err);
    CHECK(sv_add != NULL, "load gguf add failed: %s", err);
    if (sv_add) {
        CHECK(steer_format(sv_add) == STEER_FMT_GGUF, "format == GGUF");
        CHECK(steer_active_count(sv_add) == 2, "active count == 2, got %d", steer_active_count(sv_add));
        CHECK(!steer_layer_active(sv_add, 0, 1.0f), "layer 0 inactive");
        CHECK(steer_layer_active(sv_add, 1, 1.0f), "layer 1 active");
        CHECK(steer_layer_active(sv_add, 2, 1.0f), "layer 2 active");
        CHECK(!steer_layer_active(sv_add, 3, 1.0f), "layer 3 filtered out");
        CHECK(!steer_layer_active(sv_add, 1, 0.0f), "scale 0 inactive");

        // Scale 0.0f is byte-identical no-op
        float h0[64], h_ref[64];
        for (int j = 0; j < D; j++) h0[j] = h_ref[j] = (float)(j - 10) * 0.25f;
        steer_apply_cpu(steer_layer_vec(sv_add, 1), STEER_ADD, 0.0f, h0, 1, D);
        CHECK(memcmp(h0, h_ref, sizeof h0) == 0, "scale 0 modified h");

        // ADD math
        steer_apply_cpu(steer_layer_vec(sv_add, 1), STEER_ADD, 0.5f, h0, 1, D);
        CHECK(fabsf(h0[0] - (h_ref[0] + 1.5f)) < 1e-6f, "add h[0]");
        CHECK(fabsf(h0[1] - (h_ref[1] + 2.0f)) < 1e-6f, "add h[1]");
        CHECK(h0[2] == h_ref[2], "add h[2] unchanged");

        // F16 converted cleanly at layer 2
        const float *v2 = steer_layer_vec(sv_add, 2);
        CHECK(v2 && v2[0] == 1.0f && v2[1] == -1.0f, "F16 conversion mismatch");
    }

    // Load in PROJECT mode across all layers: layer 1 normalized to (0.6, 0.8), layer 3 zero-norm skipped!
    steer_vec *sv_proj = steer_load(p_gguf, L, D, STEER_PROJECT, -1, -1, err, sizeof err);
    CHECK(sv_proj != NULL, "load gguf project failed: %s", err);
    if (sv_proj) {
        CHECK(steer_active_count(sv_proj) == 2, "zero-norm layer 3 must be skipped, active=%d", steer_active_count(sv_proj));
        CHECK(!steer_layer_active(sv_proj, 3, 1.0f), "zero-norm layer 3 inactive");
        const float *v1 = steer_layer_vec(sv_proj, 1);
        CHECK(v1 && fabsf(v1[0] - 0.6f) < 1e-6f && fabsf(v1[1] - 0.8f) < 1e-6f, "normalized v1 mismatch");

        float h[64];
        memset(h, 0, sizeof h);
        h[0] = 3.0f;
        h[1] = 4.0f;
        h[5] = 7.0f;
        steer_apply_cpu(v1, STEER_PROJECT, 1.0f, h, 1, D);
        CHECK(fabsf(h[0]) < 1e-5f && fabsf(h[1]) < 1e-5f, "project did not remove component: %f %f", h[0], h[1]);
        CHECK(fabsf(h[5] - 7.0f) < 1e-6f, "project disturbed orthogonal component");

        // Fingerprint invalidation checks
        char fp0[65], fp_neg0[65], fp_add[65], fp_p1[65], fp_p2[65], fp_sub[65], fp_file2[65];
        steer_fingerprint(sv_proj, 0.0f, fp0);
        steer_fingerprint(sv_proj, -0.0f, fp_neg0);
        steer_fingerprint(sv_add, 1.0f, fp_add);
        steer_fingerprint(sv_proj, 1.0f, fp_p1);
        steer_fingerprint(sv_proj, 0.5f, fp_p2);
        CHECK(fp0[0] == '\0' && fp_neg0[0] == '\0', "scale 0/-0 fingerprint must be empty");
        CHECK(steer_fingerprint_u64(sv_proj, 0.0f) == 0, "scale 0 u64 fingerprint must be 0");
        CHECK(strcmp(fp_add, fp_p1) != 0, "mode change must change fingerprint");
        CHECK(strcmp(fp_p1, fp_p2) != 0, "scale change must change fingerprint");

        steer_vec *sv_proj_sub = steer_load(p_gguf, L, D, STEER_PROJECT, 1, 1, err, sizeof err);
        steer_fingerprint(sv_proj_sub, 1.0f, fp_sub);
        CHECK(strcmp(fp_p1, fp_sub) != 0, "layer range change must change fingerprint");
        steer_free(sv_proj_sub);

        vecs[0] = 5.0f;
        write_gguf_cv(p_gguf2, 3, layers, types, D, vecs);
        steer_vec *sv_f2 = steer_load(p_gguf2, L, D, STEER_PROJECT, -1, -1, err, sizeof err);
        steer_fingerprint(sv_f2, 1.0f, fp_file2);
        CHECK(strcmp(fp_p1, fp_file2) != 0, "file change must change fingerprint");
        steer_free(sv_f2);
    }

    // Raw SLVS round-trip
    float raw_vecs[4 * 64];
    memset(raw_vecs, 0, sizeof raw_vecs);
    raw_vecs[0 * D + 2] = 2.0f;
    write_slvs(p_slvs, 1, (uint32_t)L, (uint32_t)D, STEER_SITE_FFN, 0, raw_vecs);
    steer_vec *sv_raw = steer_load(p_slvs, L, D, STEER_ADD, -1, -1, err, sizeof err);
    CHECK(sv_raw != NULL, "load raw SLVS failed: %s", err);
    if (sv_raw) {
        CHECK(steer_format(sv_raw) == STEER_FMT_RAW, "format == RAW");
        const float *v0 = steer_layer_vec(sv_raw, 0);
        CHECK(v0 && v0[2] == 2.0f, "raw value mismatch");
        steer_free(sv_raw);
    }

    // Refusals: bad magic, bad dim, out-of-range layer, corrupt raw size, non-finite value
    char p_bad[128];
    snprintf(p_bad, sizeof p_bad, "/tmp/test_steer_bad_%d.bin", (int)getpid());
    write_file(p_bad, "NOPE1234567890", 14);
    CHECK(steer_load(p_bad, L, D, STEER_ADD, -1, -1, err, sizeof err) == NULL, "reject bad magic");

    write_slvs(p_bad, 1, (uint32_t)L, (uint32_t)(D + 8), 0, 0, NULL);
    CHECK(steer_load(p_bad, L, D, STEER_ADD, -1, -1, err, sizeof err) == NULL, "reject raw bad dim");

    write_slvs(p_bad, 1, (uint32_t)L, (uint32_t)D, 0, 0, NULL); // truncated payload
    CHECK(steer_load(p_bad, L, D, STEER_ADD, -1, -1, err, sizeof err) == NULL, "reject raw truncated");

    raw_vecs[0] = NAN;
    write_slvs(p_bad, 1, (uint32_t)L, (uint32_t)D, 0, 0, raw_vecs);
    CHECK(steer_load(p_bad, L, D, STEER_ADD, -1, -1, err, sizeof err) == NULL, "reject raw NaN");

    raw_vecs[0] = 0.0f;
    err[0] = '\0';
    write_slvs(p_bad, 1, (uint32_t)L, (uint32_t)D, STEER_SITE_ATTN, 0, raw_vecs);
    CHECK(steer_load(p_bad, L, D, STEER_ADD, -1, -1, err, sizeof err) == NULL, "reject raw site=1 (attn)");
    CHECK(strstr(err, "site=1") != NULL, "site=1 refusal message mentions site=1, got: %s", err);

    const int bad_layers[1] = {L};
    const uint32_t bad_types[1] = {0};
    write_gguf_cv(p_bad, 1, bad_layers, bad_types, D, vecs);
    CHECK(steer_load(p_bad, L, D, STEER_ADD, -1, -1, err, sizeof err) == NULL, "reject gguf layer >= n_layer");

    const int dup_layers[2] = {1, 1};
    const uint32_t dup_types[2] = {0, 0};
    write_gguf_cv(p_bad, 2, dup_layers, dup_types, D, vecs);
    CHECK(steer_load(p_bad, L, D, STEER_ADD, -1, -1, err, sizeof err) == NULL, "reject gguf duplicate layer");

    write_gguf_cv(p_bad, 1, layers, bad_types, D - 16, vecs);
    CHECK(steer_load(p_bad, L, D, STEER_ADD, -1, -1, err, sizeof err) == NULL, "reject gguf dim mismatch");

    steer_free(sv_add);
    steer_free(sv_proj);
    unlink(p_gguf);
    unlink(p_gguf2);
    unlink(p_slvs);
    unlink(p_bad);
}

int main(void) {
    test_sha256_vec();
    test_parsers();
    test_gguf_formats_and_math();
    if (g_fail) {
        fprintf(stderr, "test_steer: %d FAILED\n", g_fail);
        return 1;
    }
    printf("test_steer: PASS\n");
    return 0;
}
