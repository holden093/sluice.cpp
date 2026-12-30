#include "gguf.h"
#include "lora.h"
#include "util.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Minimal GGUF v3 writer for synthetic model and LoRA adapter fixtures.

typedef struct {
    uint8_t *buf;
    size_t len, cap;
} buf_t;

static void b_put(buf_t *b, const void *p, size_t n) {
    if (b->len + n > b->cap) {
        b->cap = (b->len + n) * 2 + 256;
        b->buf = realloc(b->buf, b->cap);
        assert(b->buf);
    }
    memcpy(b->buf + b->len, p, n);
    b->len += n;
}
static void b_u32(buf_t *b, uint32_t v) { b_put(b, &v, 4); }
static void b_u64(buf_t *b, uint64_t v) { b_put(b, &v, 8); }
static void b_f32(buf_t *b, float v) { b_put(b, &v, 4); }
static void b_str(buf_t *b, const char *s) {
    const uint64_t n = strlen(s);
    b_u64(b, n);
    b_put(b, s, (size_t)n);
}
static void b_kv_str(buf_t *b, const char *k, const char *v) {
    b_str(b, k); b_u32(b, 8); b_str(b, v);
}
static void b_kv_f32(buf_t *b, const char *k, float v) {
    b_str(b, k); b_u32(b, 6); b_f32(b, v);
}
static void b_align32(buf_t *b) {
    while (b->len & 31) { uint8_t z = 0; b_put(b, &z, 1); }
}

static uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = (x & 0x7fffffu) + 0x1000u;
    if (mant & 0x800000u) { mant = 0; exp++; }
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static uint16_t f32_to_bf16_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t rb = 0x7fffu + ((x >> 16) & 1u);
    return (uint16_t)((x + rb) >> 16);
}

typedef struct {
    const char *name;
    int n_dims;
    int64_t ne[4];
    uint32_t type;
    const float *data; // length = prod(ne); converted if F16/BF16
} tspec_t;

static void write_gguf(const char *path,
                       const char *general_type,
                       const char *arch,
                       const char *adapter_type,
                       int has_alpha, float alpha,
                       const tspec_t *ts, int nt) {
    buf_t hdr = {0}, data = {0};
    uint64_t nkv = (general_type ? 1 : 0) + (arch ? 1 : 0) + (adapter_type ? 1 : 0) + (has_alpha ? 1 : 0);
    b_u32(&hdr, 0x46554747u);
    b_u32(&hdr, 3);
    b_u64(&hdr, (uint64_t)nt);
    b_u64(&hdr, nkv);
    if (general_type) b_kv_str(&hdr, "general.type", general_type);
    if (arch) b_kv_str(&hdr, "general.architecture", arch);
    if (adapter_type) b_kv_str(&hdr, "adapter.type", adapter_type);
    if (has_alpha) b_kv_f32(&hdr, "adapter.lora.alpha", alpha);

    for (int i = 0; i < nt; i++) {
        b_align32(&data);
        const uint64_t off = data.len;
        b_str(&hdr, ts[i].name);
        b_u32(&hdr, (uint32_t)ts[i].n_dims);
        size_t count = 1;
        for (int d = 0; d < ts[i].n_dims; d++) {
            b_u64(&hdr, (uint64_t)ts[i].ne[d]);
            count *= (size_t)ts[i].ne[d];
        }
        b_u32(&hdr, ts[i].type);
        b_u64(&hdr, off);
        for (size_t k = 0; k < count; k++) {
            const float v = ts[i].data ? ts[i].data[k] : 0.0f;
            if (ts[i].type == T_F32) b_f32(&data, v);
            else if (ts[i].type == T_F16) { uint16_t h = f32_to_f16_bits(v); b_put(&data, &h, 2); }
            else if (ts[i].type == T_BF16) { uint16_t b = f32_to_bf16_bits(v); b_put(&data, &b, 2); }
            else assert(0);
        }
    }
    b_align32(&hdr);
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(hdr.buf, 1, hdr.len, f) == hdr.len);
    if (data.len) assert(fwrite(data.buf, 1, data.len, f) == data.len);
    fclose(f);
    free(hdr.buf);
    free(data.buf);
}

static void naive_lora_add(const float *x, float *y, int n_rows, int n_in, int n_out, int rank,
                           float scale, const float *a, const float *b) {
    for (int t = 0; t < n_rows; t++) {
        for (int o = 0; o < n_out; o++) {
            double sum = 0.0;
            for (int r = 0; r < rank; r++) {
                double ax = 0.0;
                for (int i = 0; i < n_in; i++) ax += (double)a[r * n_in + i] * (double)x[t * n_in + i];
                sum += (double)b[o * rank + r] * ax;
            }
            y[t * n_out + o] += (float)((double)scale * sum);
        }
    }
}

static int closef(float a, float b, float tol) {
    const float diff = fabsf(a - b);
    const float scale = fmaxf(1.0f, fmaxf(fabsf(a), fabsf(b)));
    return diff <= tol * scale;
}

static void fill_seq(float *p, size_t n, float seed) {
    for (size_t i = 0; i < n; i++) p[i] = sinf(seed + (float)i * 0.37f) * 0.5f;
}

static void check_sha256_abc(void) {
    // FIPS 180-4 test vector for "abc"
    const uint8_t want[32] = {
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad
    };
    uint8_t got[32];
    lora_sha256((const uint8_t *)"abc", 3, got);
    assert(memcmp(got, want, 32) == 0);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    const char *dir = argv[1];
    char cmd[512];
    snprintf(cmd, sizeof cmd, "mkdir -p '%s'", dir);
    assert(system(cmd) == 0);

    check_sha256_abc();

    char p_model[512], p_f32[512], p_f16[512], p_bf16[512], p_attn[512], p_bad[512];
    snprintf(p_model, sizeof p_model, "%s/model.gguf", dir);
    snprintf(p_f32, sizeof p_f32, "%s/ad_f32.gguf", dir);
    snprintf(p_f16, sizeof p_f16, "%s/ad_f16.gguf", dir);
    snprintf(p_bf16, sizeof p_bf16, "%s/ad_bf16.gguf", dir);
    snprintf(p_attn, sizeof p_attn, "%s/ad_attn.gguf", dir);
    snprintf(p_bad, sizeof p_bad, "%s/ad_bad.gguf", dir);

    // Build synthetic base model with output.weight and blk.39.attn_{q,k,v,output}.weight.
    enum { D = 16, V = 20, NQ = 12, NK = 8, NV = 8, RANK = 37, RANK_A = 8, N_ROWS = 3 };
    tspec_t model_ts[] = {
        {"output.weight", 2, {D, V, 1, 1}, T_F32, NULL},
        {"blk.39.attn_q.weight", 2, {D, NQ, 1, 1}, T_F32, NULL},
        {"blk.39.attn_k.weight", 2, {D, NK, 1, 1}, T_F32, NULL},
        {"blk.39.attn_v.weight", 2, {D, NV, 1, 1}, T_F32, NULL},
        {"blk.39.attn_output.weight", 2, {NQ, D, 1, 1}, T_F32, NULL},
    };
    write_gguf(p_model, "model", "qwen4exp", NULL, 0, 0.0f, model_ts, 5);
    gguf *mg = gguf_open_first(p_model);
    const uint64_t base_id = gguf_identity(mg);

    // 1. Parse spec tests (including valid, default scale, invalid scales, and config list).
    {
        lora_spec sp = {0};
        char err[256];
        assert(lora_parse_spec("/no/such/file.gguf", &sp, err, sizeof err) == 0);
        assert(strcmp(sp.path, "/no/such/file.gguf") == 0 && sp.scale == 1.0f);
        free(sp.path);

        assert(lora_parse_spec("/no/such/file.gguf:0.5", &sp, err, sizeof err) == 0);
        assert(strcmp(sp.path, "/no/such/file.gguf") == 0 && fabsf(sp.scale - 0.5f) < 1e-7f);
        free(sp.path);

        assert(lora_parse_spec("/no/such/file.gguf:-0.25", &sp, err, sizeof err) == 0);
        assert(fabsf(sp.scale - (-0.25f)) < 1e-7f);
        free(sp.path);

        assert(lora_parse_spec("/no/such/file.gguf:", &sp, err, sizeof err) != 0);
        assert(lora_parse_spec("/no/such/file.gguf:nan", &sp, err, sizeof err) != 0);
        assert(lora_parse_spec("/no/such/file.gguf:inf", &sp, err, sizeof err) != 0);
        assert(lora_parse_spec("/no/such/file.gguf:-inf", &sp, err, sizeof err) != 0);
        assert(lora_parse_spec("/no/such/file.gguf:abc", &sp, err, sizeof err) != 0);
        assert(lora_parse_spec(":1.0", &sp, err, sizeof err) != 0);
        assert(lora_parse_spec("", &sp, err, sizeof err) != 0);

        lora_spec *list = NULL;
        int nlist = 0;
        assert(lora_parse_config_list(" a.gguf:1.0 , b.gguf:0.5 , , c.gguf ", &list, &nlist, err, sizeof err) == 0);
        assert(nlist == 3);
        assert(strcmp(list[0].path, "a.gguf") == 0 && list[0].scale == 1.0f);
        assert(strcmp(list[1].path, "b.gguf") == 0 && list[1].scale == 0.5f);
        assert(strcmp(list[2].path, "c.gguf") == 0 && list[2].scale == 1.0f);
        lora_free_specs(list, nlist);

        // Filename with colon that actually exists on disk keeps scale=1.0
        char p_colon[512];
        snprintf(p_colon, sizeof p_colon, "%s/foo:bar.gguf", dir);
        FILE *cf = fopen(p_colon, "wb");
        assert(cf); fputs("x", cf); fclose(cf);
        assert(lora_parse_spec(p_colon, &sp, err, sizeof err) == 0);
        assert(strcmp(sp.path, p_colon) == 0 && sp.scale == 1.0f);
        free(sp.path);
    }

    // 2. Output layer LoRAs in F32, F16, and BF16 (rank 37, alpha 37 and alpha 18.5).
    float a_out[RANK * D], b_out[V * RANK];
    fill_seq(a_out, RANK * D, 1.0f);
    fill_seq(b_out, V * RANK, 2.0f);
    tspec_t out_f32[] = {
        {"output.weight.lora_a", 2, {D, RANK, 1, 1}, T_F32, a_out},
        {"output.weight.lora_b", 2, {RANK, V, 1, 1}, T_F32, b_out},
    };
    tspec_t out_f16[] = {
        {"output.weight.lora_a", 2, {D, RANK, 1, 1}, T_F16, a_out},
        {"output.weight.lora_b", 2, {RANK, V, 1, 1}, T_F16, b_out},
    };
    tspec_t out_bf16[] = {
        {"output.weight.lora_a", 2, {D, RANK, 1, 1}, T_BF16, a_out},
        {"output.weight.lora_b", 2, {RANK, V, 1, 1}, T_BF16, b_out},
    };
    write_gguf(p_f32, "adapter", "qwen4exp", "lora", 1, 18.5f, out_f32, 2); // alpha/rank = 0.5
    write_gguf(p_f16, "adapter", NULL, "lora", 1, 37.0f, out_f16, 2);       // optional arch omitted, alpha/rank = 1.0
    write_gguf(p_bf16, "adapter", "qwen4exp", "lora", 0, 0.0f, out_bf16, 2); // alpha omitted -> scale = user_scale

    float x[N_ROWS * D], y_base[N_ROWS * V], y_got[N_ROWS * V], y_ref[N_ROWS * V];
    fill_seq(x, N_ROWS * D, 3.0f);
    fill_seq(y_base, N_ROWS * V, 4.0f);

    char err[512];
    // F32 with alpha=18.5, rank=37, user_scale=0.6 -> scale_eff = 0.6 * 18.5 / 37 = 0.3
    {
        lora_spec sp = {p_f32, 0.6f};
        lora_set *ls = lora_load(mg, &sp, 1, err, sizeof err);
        assert(ls != NULL);
        assert(lora_active(ls) == 1);
        assert(strlen(lora_fingerprint(ls)) == 64);
        assert(lora_identity_mix(base_id, ls) != base_id);

        memcpy(y_got, y_base, sizeof y_base);
        memcpy(y_ref, y_base, sizeof y_base);
        lora_apply(ls, "output.weight", x, y_got, N_ROWS);
        naive_lora_add(x, y_ref, N_ROWS, D, V, RANK, 0.6f * 18.5f / 37.0f, a_out, b_out);
        for (int i = 0; i < N_ROWS * V; i++) assert(closef(y_got[i], y_ref[i], 1e-5f));
        lora_free(ls);
    }

    // F16 (tolerance accounts for F16 rounding)
    {
        lora_spec sp = {p_f16, 1.0f};
        lora_set *ls = lora_load(mg, &sp, 1, err, sizeof err);
        assert(ls != NULL);
        memcpy(y_got, y_base, sizeof y_base);
        memcpy(y_ref, y_base, sizeof y_base);
        lora_apply(ls, "output.weight", x, y_got, N_ROWS);
        naive_lora_add(x, y_ref, N_ROWS, D, V, RANK, 1.0f, a_out, b_out);
        for (int i = 0; i < N_ROWS * V; i++) {
            if (!closef(y_got[i], y_ref[i], 5e-3f)) {
                fprintf(stderr, "F16 mismatch i=%d got=%g ref=%g diff=%g\n", i, y_got[i], y_ref[i], fabsf(y_got[i] - y_ref[i]));
                assert(0);
            }
        }
        lora_free(ls);
    }

    // BF16 (no alpha key -> scale_eff = user_scale)
    {
        lora_spec sp = {p_bf16, 0.75f};
        lora_set *ls = lora_load(mg, &sp, 1, err, sizeof err);
        assert(ls != NULL);
        memcpy(y_got, y_base, sizeof y_base);
        memcpy(y_ref, y_base, sizeof y_base);
        lora_apply(ls, "output.weight", x, y_got, N_ROWS);
        naive_lora_add(x, y_ref, N_ROWS, D, V, RANK, 0.75f, a_out, b_out);
        for (int i = 0; i < N_ROWS * V; i++) assert(closef(y_got[i], y_ref[i], 2e-2f));
        lora_free(ls);
    }

    // 3. Scale 0 is a strict byte-identical no-op (data AND identity fingerprint).
    {
        lora_spec sp0 = {p_f32, 0.0f};
        lora_set *ls0 = lora_load(mg, &sp0, 1, err, sizeof err);
        assert(ls0 != NULL);
        assert(lora_active(ls0) == 0);
        assert(strcmp(lora_fingerprint(ls0), "") == 0);
        assert(lora_identity_mix(base_id, ls0) == base_id);
        memcpy(y_got, y_base, sizeof y_base);
        lora_apply(ls0, "output.weight", x, y_got, N_ROWS);
        assert(memcmp(y_got, y_base, sizeof y_base) == 0);
        lora_free(ls0);

        // NULL adapter is also byte-identical.
        assert(lora_active(NULL) == 0);
        assert(lora_identity_mix(base_id, NULL) == base_id);
    }

    // 4. Multi-adapter stacking and fingerprint sensitivity (scale, file, order).
    {
        lora_spec s_ab[2] = {{p_f32, 0.4f}, {p_f16, 0.2f}};
        lora_spec s_ba[2] = {{p_f16, 0.2f}, {p_f32, 0.4f}};
        lora_spec s_sc[2] = {{p_f32, 0.5f}, {p_f16, 0.2f}};
        lora_spec s_b[1] = {{p_f16, 0.2f}};
        lora_spec s_zb[2] = {{p_f32, 0.0f}, {p_f16, 0.2f}};

        lora_set *ls_ab = lora_load(mg, s_ab, 2, err, sizeof err);
        lora_set *ls_ba = lora_load(mg, s_ba, 2, err, sizeof err);
        lora_set *ls_sc = lora_load(mg, s_sc, 2, err, sizeof err);
        lora_set *ls_b = lora_load(mg, s_b, 1, err, sizeof err);
        lora_set *ls_zb = lora_load(mg, s_zb, 2, err, sizeof err);
        assert(ls_ab && ls_ba && ls_sc && ls_b && ls_zb);

        assert(strcmp(lora_fingerprint(ls_ab), lora_fingerprint(ls_ba)) != 0);
        assert(strcmp(lora_fingerprint(ls_ab), lora_fingerprint(ls_sc)) != 0);
        assert(strcmp(lora_fingerprint(ls_ab), lora_fingerprint(ls_b)) != 0);
        // Skipping scale-0 adapter produces the same fingerprint as omitting it.
        assert(strcmp(lora_fingerprint(ls_zb), lora_fingerprint(ls_b)) == 0);

        memcpy(y_got, y_base, sizeof y_base);
        memcpy(y_ref, y_base, sizeof y_base);
        lora_apply(ls_ab, "output.weight", x, y_got, N_ROWS);
        naive_lora_add(x, y_ref, N_ROWS, D, V, RANK, 0.4f * 18.5f / 37.0f, a_out, b_out);
        naive_lora_add(x, y_ref, N_ROWS, D, V, RANK, 0.2f * 37.0f / 37.0f, a_out, b_out);
        for (int i = 0; i < N_ROWS * V; i++) {
            if (!closef(y_got[i], y_ref[i], 5e-3f)) {
                fprintf(stderr, "F16 mismatch i=%d got=%g ref=%g diff=%g\n", i, y_got[i], y_ref[i], fabsf(y_got[i] - y_ref[i]));
                assert(0);
            }
        }

        lora_free(ls_ab); lora_free(ls_ba); lora_free(ls_sc); lora_free(ls_b); lora_free(ls_zb);
    }

    // 5. Full-attention q/k/v/o LoRA (rank 8, alpha 16).
    {
        float aq[RANK_A * D], bq[NQ * RANK_A], ak[RANK_A * D], bk[NK * RANK_A];
        float av[RANK_A * D], bv[NV * RANK_A], ao[RANK_A * NQ], bo[D * RANK_A];
        fill_seq(aq, sizeof aq / 4, 5.0f); fill_seq(bq, sizeof bq / 4, 6.0f);
        fill_seq(ak, sizeof ak / 4, 7.0f); fill_seq(bk, sizeof bk / 4, 8.0f);
        fill_seq(av, sizeof av / 4, 9.0f); fill_seq(bv, sizeof bv / 4, 10.0f);
        fill_seq(ao, sizeof ao / 4, 11.0f); fill_seq(bo, sizeof bo / 4, 12.0f);
        tspec_t ats[] = {
            {"blk.39.attn_q.weight.lora_a", 2, {D, RANK_A, 1, 1}, T_F32, aq},
            {"blk.39.attn_q.weight.lora_b", 2, {RANK_A, NQ, 1, 1}, T_F32, bq},
            {"blk.39.attn_k.weight.lora_a", 2, {D, RANK_A, 1, 1}, T_F32, ak},
            {"blk.39.attn_k.weight.lora_b", 2, {RANK_A, NK, 1, 1}, T_F32, bk},
            {"blk.39.attn_v.weight.lora_a", 2, {D, RANK_A, 1, 1}, T_F32, av},
            {"blk.39.attn_v.weight.lora_b", 2, {RANK_A, NV, 1, 1}, T_F32, bv},
            {"blk.39.attn_output.weight.lora_a", 2, {NQ, RANK_A, 1, 1}, T_F32, ao},
            {"blk.39.attn_output.weight.lora_b", 2, {RANK_A, D, 1, 1}, T_F32, bo},
        };
        write_gguf(p_attn, "adapter", "qwen4exp", "lora", 1, 16.0f, ats, 8);
        lora_spec sp = {p_attn, 0.5f}; // scale_eff = 0.5 * 16 / 8 = 1.0
        lora_set *ls = lora_load(mg, &sp, 1, err, sizeof err);
        assert(ls != NULL);

        float qg[N_ROWS * NQ] = {0}, qr[N_ROWS * NQ] = {0};
        float kg[N_ROWS * NK] = {0}, kr[N_ROWS * NK] = {0};
        float vg[N_ROWS * NV] = {0}, vr[N_ROWS * NV] = {0};
        float og[N_ROWS * D] = {0}, or_[N_ROWS * D] = {0};
        float xo[N_ROWS * NQ]; fill_seq(xo, N_ROWS * NQ, 13.0f);

        lora_apply(ls, "blk.39.attn_q.weight", x, qg, N_ROWS);
        naive_lora_add(x, qr, N_ROWS, D, NQ, RANK_A, 1.0f, aq, bq);
        for (int i = 0; i < N_ROWS * NQ; i++) assert(closef(qg[i], qr[i], 1e-5f));

        lora_apply(ls, "blk.39.attn_k.weight", x, kg, N_ROWS);
        naive_lora_add(x, kr, N_ROWS, D, NK, RANK_A, 1.0f, ak, bk);
        for (int i = 0; i < N_ROWS * NK; i++) assert(closef(kg[i], kr[i], 1e-5f));

        lora_apply(ls, "blk.39.attn_v.weight", x, vg, N_ROWS);
        naive_lora_add(x, vr, N_ROWS, D, NV, RANK_A, 1.0f, av, bv);
        for (int i = 0; i < N_ROWS * NV; i++) assert(closef(vg[i], vr[i], 1e-5f));

        lora_apply(ls, "blk.39.attn_output.weight", xo, og, N_ROWS);
        naive_lora_add(xo, or_, N_ROWS, NQ, D, RANK_A, 1.0f, ao, bo);
        for (int i = 0; i < N_ROWS * D; i++) assert(closef(og[i], or_[i], 1e-5f));

        // Unadapted tensor is a no-op
        float y_same[N_ROWS * NQ]; fill_seq(y_same, N_ROWS * NQ, 14.0f);
        float y_copy[N_ROWS * NQ]; memcpy(y_copy, y_same, sizeof y_same);
        lora_apply(ls, "blk.0.attn_q.weight", x, y_same, N_ROWS);
        assert(memcmp(y_same, y_copy, sizeof y_same) == 0);

        lora_free(ls);
    }

    // 6. Refusal cases: wrong arch, wrong general.type, wrong adapter.type, unpaired tensor,
    //    shape mismatch, rank mismatch, unsupported target, missing tensor in model.
    {
        lora_spec sp = {p_bad, 1.0f};
        // Wrong arch
        write_gguf(p_bad, "adapter", "other_arch", "lora", 1, 37.0f, out_f32, 2);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // Wrong general.type
        write_gguf(p_bad, "model", "qwen4exp", "lora", 1, 37.0f, out_f32, 2);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // Wrong adapter.type
        write_gguf(p_bad, "adapter", "qwen4exp", "control_vector", 1, 37.0f, out_f32, 2);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // Unpaired lora_a
        write_gguf(p_bad, "adapter", "qwen4exp", "lora", 1, 37.0f, out_f32, 1);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // Shape mismatch on output.weight (wrong n_in)
        tspec_t bad_shape[] = {
            {"output.weight.lora_a", 2, {D + 2, 4, 1, 1}, T_F32, NULL},
            {"output.weight.lora_b", 2, {4, V, 1, 1}, T_F32, NULL},
        };
        write_gguf(p_bad, "adapter", "qwen4exp", "lora", 1, 4.0f, bad_shape, 2);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // Rank mismatch
        tspec_t bad_rank[] = {
            {"output.weight.lora_a", 2, {D, 4, 1, 1}, T_F32, NULL},
            {"output.weight.lora_b", 2, {5, V, 1, 1}, T_F32, NULL},
        };
        write_gguf(p_bad, "adapter", "qwen4exp", "lora", 1, 4.0f, bad_rank, 2);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // Unsupported target (e.g. FFN/expert tensor)
        tspec_t bad_target[] = {
            {"blk.0.ffn_gate.weight.lora_a", 2, {D, 4, 1, 1}, T_F32, NULL},
            {"blk.0.ffn_gate.weight.lora_b", 2, {4, D, 1, 1}, T_F32, NULL},
        };
        write_gguf(p_bad, "adapter", "qwen4exp", "lora", 1, 4.0f, bad_target, 2);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // Missing layer in model
        tspec_t bad_layer[] = {
            {"blk.7.attn_q.weight.lora_a", 2, {D, 4, 1, 1}, T_F32, NULL},
            {"blk.7.attn_q.weight.lora_b", 2, {4, NQ, 1, 1}, T_F32, NULL},
        };
        write_gguf(p_bad, "adapter", "qwen4exp", "lora", 1, 4.0f, bad_layer, 2);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // Unexpected suffix
        tspec_t bad_suf[] = {
            {"output.weight.scale", 2, {D, 4, 1, 1}, T_F32, NULL},
        };
        write_gguf(p_bad, "adapter", "qwen4exp", "lora", 1, 4.0f, bad_suf, 1);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // Scale 0 still refuses invalid adapter!
        lora_spec sp_zero_bad = {p_bad, 0.0f};
        assert(lora_load(mg, &sp_zero_bad, 1, err, sizeof err) == NULL);

        // Non-finite values in lora_a (F32, F16, BF16) and lora_b (F32) are refused
        float nan_a[RANK_A * D]; fill_seq(nan_a, RANK_A * D, 5.0f);
        float ok_b[NQ * RANK_A]; fill_seq(ok_b, NQ * RANK_A, 6.0f);
        nan_a[3] = NAN;
        tspec_t bad_nan_f32[] = {
            {"blk.39.attn_q.weight.lora_a", 2, {D, RANK_A, 1, 1}, T_F32, nan_a},
            {"blk.39.attn_q.weight.lora_b", 2, {RANK_A, NQ, 1, 1}, T_F32, ok_b},
        };
        write_gguf(p_bad, "adapter", "qwen4exp", "lora", 1, 8.0f, bad_nan_f32, 2);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // Inf in F16 lora_a (overflowing F16 exponent in raw writer)
        nan_a[3] = INFINITY;
        tspec_t bad_inf_f16[] = {
            {"blk.39.attn_q.weight.lora_a", 2, {D, RANK_A, 1, 1}, T_F16, nan_a},
            {"blk.39.attn_q.weight.lora_b", 2, {RANK_A, NQ, 1, 1}, T_F16, ok_b},
        };
        write_gguf(p_bad, "adapter", "qwen4exp", "lora", 1, 8.0f, bad_inf_f16, 2);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // NaN in BF16 lora_a
        nan_a[3] = NAN;
        tspec_t bad_nan_bf16[] = {
            {"blk.39.attn_q.weight.lora_a", 2, {D, RANK_A, 1, 1}, T_BF16, nan_a},
            {"blk.39.attn_q.weight.lora_b", 2, {RANK_A, NQ, 1, 1}, T_BF16, ok_b},
        };
        write_gguf(p_bad, "adapter", "qwen4exp", "lora", 1, 8.0f, bad_nan_bf16, 2);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // -Inf in lora_b (F32)
        float ok_a[RANK_A * D]; fill_seq(ok_a, RANK_A * D, 5.0f);
        float inf_b[NQ * RANK_A]; fill_seq(inf_b, NQ * RANK_A, 6.0f);
        inf_b[1] = -INFINITY;
        tspec_t bad_inf_b[] = {
            {"blk.39.attn_q.weight.lora_a", 2, {D, RANK_A, 1, 1}, T_F32, ok_a},
            {"blk.39.attn_q.weight.lora_b", 2, {RANK_A, NQ, 1, 1}, T_F32, inf_b},
        };
        write_gguf(p_bad, "adapter", "qwen4exp", "lora", 1, 8.0f, bad_inf_b, 2);
        assert(lora_load(mg, &sp, 1, err, sizeof err) == NULL);

        // Overflowing effective scale: user_scale * alpha / rank -> Inf
        tspec_t ok_scale[] = {
            {"blk.39.attn_q.weight.lora_a", 2, {D, RANK_A, 1, 1}, T_F32, ok_a},
            {"blk.39.attn_q.weight.lora_b", 2, {RANK_A, NQ, 1, 1}, T_F32, ok_b},
        };
        write_gguf(p_bad, "adapter", "qwen4exp", "lora", 1, 1e38f, ok_scale, 2);
        lora_spec sp_ovf = {p_bad, 1e38f};
        assert(lora_load(mg, &sp_ovf, 1, err, sizeof err) == NULL);

        // Missing file
        lora_spec sp_miss = {"/nonexistent/lora.gguf", 1.0f};
        assert(lora_load(mg, &sp_miss, 1, err, sizeof err) == NULL);
    }

    gguf_close(mg);
    printf("test_lora: ok\n");
    return 0;
}
