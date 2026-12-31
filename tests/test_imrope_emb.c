// Model-free CPU synthetic forward test for Qwen4 IMRoPE and model_decode_rows_emb.
// Verifies:
//   1. Non-zero rope_sections make distinct (pos_t, pos_h, pos_w) produce logits that
//      differ meaningfully from uniform linear positions.
//   2. model_rope_pos advances to max(mrope_pos3) + 1 in every case:
//      - max + 1 < pos0 + n (typical 2D image grid)
//      - max + 1 > pos0 + n (high offsets)
//      - each axis (t, h, w) individually being the maximum
//   3. m->kv_rope_pos3 records the exact (t, h, w) triples at pos0 + i.
//   4. Subsequent text decode uses rope_pos + t (not n_past + t) and advances rope_pos by n.
//   5. Chunked ext_emb with non-zero row_offset matches single-call logits bit-for-bit.
// Usage: test_imrope_emb [WORKDIR]
#define _POSIX_C_SOURCE 200809L
#include "model_impl.h"
#include "synth_gguf.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static model *load_synth(const char *path, gguf **gp) {
    gguf *g = gguf_open(path);
    model_params p = {
        .n_ctx = 64,
        .n_ubatch = 16,
        .expert_cache_bytes = (size_t)64 << 20,
        .n_threads = 2,
    };
    model *m = model_load(path, g, &p);
    assert(m != NULL);
    *gp = g;
    /* Enable genuine 3D IMRoPE sections (sum == n_rot / 2 for synth_gguf n_rot = 16 -> half = 8). */
    const int half = m->n_rot / 2;
    assert(half >= 3);
    int s0 = half / 3;
    int s1 = half / 3;
    int s2 = half - s0 - s1;
    m->rope_sections[0] = s0;
    m->rope_sections[1] = s1;
    m->rope_sections[2] = s2;
    m->rope_sections[3] = 0;
    return m;
}

static float max_abs_diff(const float *a, const float *b, int n) {
    float md = 0.0f;
    for (int i = 0; i < n; i++) {
        assert(isfinite(a[i]) && isfinite(b[i]));
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

int main(int argc, char **argv) {
    char tmpdir[] = "/tmp/test_imrope_emb_XXXXXX";
    const char *dir = NULL;
    int own_dir = 0;
    if (argc >= 2) {
        dir = argv[1];
        mkdir(dir, 0777);
    } else {
        assert(mkdtemp(tmpdir) != NULL);
        dir = tmpdir;
        own_dir = 1;
    }

    char path[512];
    snprintf(path, sizeof(path), "%s/imrope.gguf", dir);
    cfg c = {
        .n_layer = 4, .n_expert = 6, .n_used = 3,
        .H = 8, .HK = 2, .Dh = 32, .salt = 17,
        .vocab = 64, .D = 64, .F = 32, .Fs = 32,
    };
    write_model(path, &c);

    gguf *g = NULL;
    model *m = load_synth(path, &g);
    const int D = model_n_embd(m);
    const int V = model_n_vocab(m);
    const int prefix[3] = { 1, 2, 3 };
    const int img_tok = 40;
    const int img_ids[6] = { img_tok, img_tok, img_tok, img_tok, img_tok, img_tok };

    float *emb = xmalloc((size_t)6 * (size_t)D * sizeof(float));
    for (int i = 0; i < 6 * D; i++) emb[i] = 0.25f * sinf((float)i * 0.17f);
    model_ext_emb ext = { .data = emb, .n_rows = 6, .row_offset = 0, .img_tok = img_tok };

    float *lg_lin = xaligned((size_t)V * sizeof(float));
    float *lg_mrope = xaligned((size_t)V * sizeof(float));
    float *lg_tail_m = xaligned((size_t)V * sizeof(float));
    float *lg_chunk = xaligned((size_t)V * sizeof(float));

    /* Case A: 2D grid where max(mrope_pos3) + 1 = 6 < pos0 + n = 9 */
    const int pos3_grid[6 * 3] = {
        3, 3, 3,  3, 3, 4,  3, 3, 5,
        3, 4, 3,  3, 4, 4,  3, 4, 5,
    };
    model_reset(m);
    model_decode(m, prefix, 3, lg_lin);
    model_decode_rows_emb(m, img_ids, &ext, NULL, 6, 1, 0);
    model_row_logits(m, 0, lg_lin);
    assert(model_n_past(m) == 9 && model_rope_pos(m) == 9);

    model_reset(m);
    model_decode(m, prefix, 3, lg_mrope);
    model_decode_rows_emb(m, img_ids, &ext, pos3_grid, 6, 1, 0);
    model_row_logits(m, 0, lg_mrope);
    assert(model_n_past(m) == 9 && model_rope_pos(m) == 6);
    float diff_a = max_abs_diff(lg_lin, lg_mrope, V);
    assert(diff_a > 1e-4f);

    /* Verify exact kv_rope_pos3 storage for all 6 image cells */
    for (int i = 0; i < 6; i++) {
        assert(m->kv_rope_pos3[(3 + i) * 3 + 0] == pos3_grid[i * 3 + 0]);
        assert(m->kv_rope_pos3[(3 + i) * 3 + 1] == pos3_grid[i * 3 + 1]);
        assert(m->kv_rope_pos3[(3 + i) * 3 + 2] == pos3_grid[i * 3 + 2]);
    }

    /* Subsequent text token uses rope_pos (6), NOT n_past (9) */
    const int tail_tok[2] = { 5, 7 };
    model_decode(m, tail_tok, 2, lg_tail_m);
    assert(model_n_past(m) == 11 && model_rope_pos(m) == 8);
    assert(m->kv_rope_pos3[9 * 3 + 0] == 6 && m->kv_rope_pos3[9 * 3 + 1] == 6 && m->kv_rope_pos3[9 * 3 + 2] == 6);
    assert(m->kv_rope_pos3[10 * 3 + 0] == 7 && m->kv_rope_pos3[10 * 3 + 1] == 7 && m->kv_rope_pos3[10 * 3 + 2] == 7);

    /* Case B: Chunked ext_emb with non-zero row_offset matches single-call bit-for-bit */
    model_reset(m);
    model_decode(m, prefix, 3, lg_chunk);
    model_ext_emb e0 = { .data = emb, .n_rows = 6, .row_offset = 0, .img_tok = img_tok };
    model_ext_emb e1 = { .data = emb, .n_rows = 6, .row_offset = 2, .img_tok = img_tok };
    model_decode_rows_emb(m, img_ids, &e0, pos3_grid, 2, 1, 0);
    assert(model_n_past(m) == 5 && model_rope_pos(m) == 5);
    model_decode_rows_emb(m, img_ids + 2, &e1, pos3_grid + 2 * 3, 4, 1, 0);
    model_row_logits(m, 0, lg_chunk);
    assert(model_n_past(m) == 9 && model_rope_pos(m) == 6);
    assert(memcmp(lg_mrope, lg_chunk, (size_t)V * sizeof(float)) == 0);

    /* Case C: max(mrope_pos3) + 1 > pos0 + n, testing each axis (t, h, w) as the max */
    const int axis_cases[3][4 * 3] = {
        /* t is max (20) */ { 20, 2, 3,   4, 5, 6,   1, 2, 3,   5, 5, 5 },
        /* h is max (27) */ { 2, 27, 3,   4, 5, 6,   1, 2, 3,   5, 5, 5 },
        /* w is max (33) */ { 2, 3, 33,   4, 5, 6,   1, 2, 3,   5, 5, 5 },
    };
    const int expected_rp[3] = { 21, 28, 34 };
    float *lg_axis[3];
    for (int ax = 0; ax < 3; ax++) {
        lg_axis[ax] = xaligned((size_t)V * sizeof(float));
        model_reset(m);
        model_decode_rows_emb(m, img_ids, &ext, axis_cases[ax], 4, 1, 0);
        model_row_logits(m, 0, lg_axis[ax]);
        assert(model_n_past(m) == 4);
        assert(model_rope_pos(m) == expected_rp[ax]);
        for (int i = 0; i < 4; i++) {
            assert(m->kv_rope_pos3[i * 3 + 0] == axis_cases[ax][i * 3 + 0]);
            assert(m->kv_rope_pos3[i * 3 + 1] == axis_cases[ax][i * 3 + 1]);
            assert(m->kv_rope_pos3[i * 3 + 2] == axis_cases[ax][i * 3 + 2]);
        }
    }
    /* All three axis-max configurations must produce distinct logits */
    assert(max_abs_diff(lg_axis[0], lg_axis[1], V) > 1e-4f);
    assert(max_abs_diff(lg_axis[1], lg_axis[2], V) > 1e-4f);
    assert(max_abs_diff(lg_axis[0], lg_axis[2], V) > 1e-4f);

    for (int ax = 0; ax < 3; ax++) free(lg_axis[ax]);
    free(lg_chunk);
    free(lg_tail_m);
    free(lg_mrope);
    free(lg_lin);
    free(emb);
    model_free(m);
    gguf_close(g);
    free_ref(&c);
    unlink(path);
    if (own_dir) rmdir(dir);
    printf("PASS: imrope_emb (diff_a=%.4g, axis_rp=21/28/34, chunked bit-exact)\n", diff_a);
    return 0;
}
