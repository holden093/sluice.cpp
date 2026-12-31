#define _POSIX_C_SOURCE 200809L
#include "ov_ir_vision.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Dynamic byte/string buffer ---- */

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
    int oom;
} ov_buf;

static void ob_free(ov_buf *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    b->oom = 0;
}

static int ob_reserve(ov_buf *b, size_t extra) {
    if (b->oom) return -1;
    if (extra > SIZE_MAX - b->len) {
        b->oom = 1;
        return -1;
    }
    size_t need = b->len + extra;
    if (need <= b->cap) return 0;
    size_t nc = b->cap ? b->cap : 4096u;
    while (nc < need) {
        if (nc > SIZE_MAX / 2u) {
            nc = need;
            break;
        }
        nc *= 2u;
    }
    uint8_t *p = (uint8_t *)realloc(b->data, nc);
    if (!p) {
        b->oom = 1;
        return -1;
    }
    b->data = p;
    b->cap = nc;
    return 0;
}

static int ob_bytes(ov_buf *b, const void *src, size_t n) {
    if (n == 0) return 0;
    if (ob_reserve(b, n) != 0) return -1;
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return 0;
}

static int ob_printf(ov_buf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static int ob_printf(ov_buf *b, const char *fmt, ...) {
    if (b->oom) return -1;
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) {
        va_end(ap2);
        b->oom = 1;
        return -1;
    }
    if (ob_reserve(b, (size_t)need + 1u) != 0) {
        va_end(ap2);
        return -1;
    }
    vsnprintf((char *)(b->data + b->len), (size_t)need + 1u, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)need;
    return 0;
}

/* ---- IR v11 builder ---- */

typedef struct {
    int layer_id;
    int port_id;
} ov_port;

typedef struct {
    ov_buf layers;
    ov_buf edges;
    ov_buf weights;
    int next_id;
} ov_ir;

static void ir_free(ov_ir *ir) {
    ob_free(&ir->layers);
    ob_free(&ir->edges);
    ob_free(&ir->weights);
    ir->next_id = 0;
}

static int ir_ok(const ov_ir *ir) {
    return !ir->layers.oom && !ir->edges.oom && !ir->weights.oom;
}

static void ir_dims_xml(ov_buf *b, const int64_t *shape, int nd) {
    for (int i = 0; i < nd; i++) ob_printf(b, "<dim>%lld</dim>", (long long)shape[i]);
}

static void ir_shape_attr(ov_buf *b, const int64_t *shape, int nd) {
    for (int i = 0; i < nd; i++) ob_printf(b, "%s%lld", i ? "," : "", (long long)shape[i]);
}

static void ir_edge(ov_ir *ir, ov_port from, ov_port to) {
    ob_printf(&ir->edges,
              "<edge from-layer=\"%d\" from-port=\"%d\" to-layer=\"%d\" to-port=\"%d\"/>\n",
              from.layer_id, from.port_id, to.layer_id, to.port_id);
}

static ov_port ir_param(ov_ir *ir, const char *name, const char *et, const int64_t *shape, int nd) {
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"Parameter\" version=\"opset1\">\n", id, name);
    ob_printf(&ir->layers, "<data shape=\"");
    ir_shape_attr(&ir->layers, shape, nd);
    ob_printf(&ir->layers, "\" element_type=\"%s\"/>\n", et);
    ob_printf(&ir->layers, "<output><port id=\"0\" precision=\"%s\" names=\"%s\">", et, name);
    ir_dims_xml(&ir->layers, shape, nd);
    ob_printf(&ir->layers, "</port></output>\n</layer>\n");
    ov_port p = { id, 0 };
    return p;
}

static ov_port ir_const_raw(ov_ir *ir, const char *name, const char *et,
                            const int64_t *shape, int nd, const void *data, size_t nbytes) {
    size_t offset = ir->weights.len;
    ob_bytes(&ir->weights, data, nbytes);
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"Const\" version=\"opset1\">\n", id, name);
    ob_printf(&ir->layers, "<data element_type=\"%s\" shape=\"", et);
    ir_shape_attr(&ir->layers, shape, nd);
    ob_printf(&ir->layers, "\" offset=\"%zu\" size=\"%zu\"/>\n", offset, nbytes);
    ob_printf(&ir->layers, "<output><port id=\"0\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, shape, nd);
    ob_printf(&ir->layers, "</port></output>\n</layer>\n");
    ov_port p = { id, 0 };
    return p;
}

static ov_port ir_const_i64(ov_ir *ir, const char *name, const int64_t *shape, int nd, const int64_t *vals) {
    size_t n = 1;
    for (int i = 0; i < nd; i++) n *= (size_t)shape[i];
    return ir_const_raw(ir, name, "i64", shape, nd, vals, n * sizeof(int64_t));
}

static ov_port ir_const_f16_from_f32(ov_ir *ir, const char *name, const int64_t *shape, int nd, const float *vals) {
    size_t n = 1;
    for (int i = 0; i < nd; i++) n *= (size_t)shape[i];
    uint16_t *h = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!h) {
        ir->weights.oom = 1;
        ov_port p = { -1, 0 };
        return p;
    }
    for (size_t i = 0; i < n; i++) h[i] = mmproj_f32_to_f16(vals[i]);
    ov_port p = ir_const_raw(ir, name, "f16", shape, nd, h, n * sizeof(uint16_t));
    free(h);
    return p;
}

static ov_port ir_const_f16_from_mat(ov_ir *ir, const char *name, const mmproj_tensor_ref *w,
                                     size_t row_off, int64_t n_rows, int64_t n_cols) {
    size_t n = (size_t)n_rows * (size_t)n_cols;
    uint16_t *h = (uint16_t *)malloc(n * sizeof(uint16_t));
    if (!h) {
        ir->weights.oom = 1;
        ov_port p = { -1, 0 };
        return p;
    }
    size_t start = row_off * (size_t)n_cols;
    if (w->type == MMPROJ_GGUF_BF16) {
        const uint16_t *src = (const uint16_t *)w->data + start;
        for (size_t i = 0; i < n; i++) h[i] = mmproj_f32_to_f16(mmproj_bf16_to_f32(src[i]));
    } else {
        const float *src = (const float *)w->data + start;
        for (size_t i = 0; i < n; i++) h[i] = mmproj_f32_to_f16(src[i]);
    }
    int64_t shape[2] = { n_rows, n_cols };
    ov_port p = ir_const_raw(ir, name, "f16", shape, 2, h, n * sizeof(uint16_t));
    free(h);
    return p;
}

static ov_port ir_unary(ov_ir *ir, const char *type, const char *ver, const char *name,
                        ov_port in, const char *et, const int64_t *shape, int nd, const char *attrs) {
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"%s\" version=\"%s\">\n", id, name, type, ver);
    if (attrs && attrs[0]) ob_printf(&ir->layers, "<data %s/>\n", attrs);
    ob_printf(&ir->layers, "<input><port id=\"0\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, shape, nd);
    ob_printf(&ir->layers, "</port></input>\n<output><port id=\"1\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, shape, nd);
    ob_printf(&ir->layers, "</port></output>\n</layer>\n");
    ov_port dst = { id, 0 };
    ir_edge(ir, in, dst);
    ov_port out = { id, 1 };
    return out;
}

static ov_port ir_binary(ov_ir *ir, const char *type, const char *name,
                         ov_port a, const int64_t *as, int and_,
                         ov_port b, const int64_t *bs, int bnd,
                         const char *et, const int64_t *os, int ond) {
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"%s\" version=\"opset1\">\n", id, name, type);
    ob_printf(&ir->layers, "<data auto_broadcast=\"numpy\"/>\n<input>");
    ob_printf(&ir->layers, "<port id=\"0\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, as, and_);
    ob_printf(&ir->layers, "</port><port id=\"1\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, bs, bnd);
    ob_printf(&ir->layers, "</port></input>\n<output><port id=\"2\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, os, ond);
    ob_printf(&ir->layers, "</port></output>\n</layer>\n");
    ov_port d0 = { id, 0 }, d1 = { id, 1 };
    ir_edge(ir, a, d0);
    ir_edge(ir, b, d1);
    ov_port out = { id, 2 };
    return out;
}

static ov_port ir_matmul(ov_ir *ir, const char *name,
                         ov_port a, const int64_t *as, int and_,
                         ov_port b, const int64_t *bs, int bnd,
                         const char *et, const int64_t *os, int ond,
                         int transpose_a, int transpose_b) {
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"MatMul\" version=\"opset1\">\n", id, name);
    ob_printf(&ir->layers, "<data transpose_a=\"%s\" transpose_b=\"%s\"/>\n<input>",
              transpose_a ? "true" : "false", transpose_b ? "true" : "false");
    ob_printf(&ir->layers, "<port id=\"0\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, as, and_);
    ob_printf(&ir->layers, "</port><port id=\"1\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, bs, bnd);
    ob_printf(&ir->layers, "</port></input>\n<output><port id=\"2\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, os, ond);
    ob_printf(&ir->layers, "</port></output>\n</layer>\n");
    ov_port d0 = { id, 0 }, d1 = { id, 1 };
    ir_edge(ir, a, d0);
    ir_edge(ir, b, d1);
    ov_port out = { id, 2 };
    return out;
}

static ov_port ir_mvn(ov_ir *ir, const char *name, ov_port in, ov_port axes,
                      const char *et, const int64_t *shape, int nd, float eps) {
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"MVN\" version=\"opset6\">\n", id, name);
    ob_printf(&ir->layers,
              "<data eps=\"%.8g\" eps_mode=\"inside_sqrt\" normalize_variance=\"true\"/>\n<input>",
              (double)eps);
    ob_printf(&ir->layers, "<port id=\"0\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, shape, nd);
    ob_printf(&ir->layers, "</port><port id=\"1\" precision=\"i64\"><dim>1</dim></port></input>\n");
    ob_printf(&ir->layers, "<output><port id=\"2\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, shape, nd);
    ob_printf(&ir->layers, "</port></output>\n</layer>\n");
    ov_port d0 = { id, 0 }, d1 = { id, 1 };
    ir_edge(ir, in, d0);
    ir_edge(ir, axes, d1);
    ov_port out = { id, 2 };
    return out;
}

static ov_port ir_const_i64_scalar(ov_ir *ir, const char *name, int64_t val) {
    size_t offset = ir->weights.len;
    ob_bytes(&ir->weights, &val, sizeof(val));
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"Const\" version=\"opset1\">\n", id, name);
    ob_printf(&ir->layers, "<data element_type=\"i64\" shape=\"\" offset=\"%zu\" size=\"%zu\"/>\n",
              offset, sizeof(val));
    ob_printf(&ir->layers, "<output><port id=\"0\" precision=\"i64\"/></output>\n</layer>\n");
    ov_port p = { id, 0 };
    return p;
}

static ov_port ir_reshape(ov_ir *ir, const char *name, ov_port in,
                          const int64_t *in_s, int in_nd,
                          const int64_t *out_s, int out_nd, const char *et) {
    char pnm[128];
    snprintf(pnm, sizeof(pnm), "%s_pat", name);
    int64_t pat_s[1] = { out_nd };
    ov_port pat = ir_const_i64(ir, pnm, pat_s, 1, out_s);
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"Reshape\" version=\"opset1\">\n", id, name);
    ob_printf(&ir->layers, "<data special_zero=\"false\"/>\n<input>");
    ob_printf(&ir->layers, "<port id=\"0\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, in_s, in_nd);
    ob_printf(&ir->layers, "</port><port id=\"1\" precision=\"i64\"><dim>%d</dim></port></input>\n", out_nd);
    ob_printf(&ir->layers, "<output><port id=\"2\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, out_s, out_nd);
    ob_printf(&ir->layers, "</port></output>\n</layer>\n");
    ov_port d0 = { id, 0 }, d1 = { id, 1 };
    ir_edge(ir, in, d0);
    ir_edge(ir, pat, d1);
    ov_port out = { id, 2 };
    return out;
}

static ov_port ir_transpose(ov_ir *ir, const char *name, ov_port in,
                            const int64_t *in_s, const int64_t *perm,
                            const int64_t *out_s, int nd, const char *et) {
    char onm[128];
    snprintf(onm, sizeof(onm), "%s_ord", name);
    int64_t ord_s[1] = { nd };
    ov_port ord = ir_const_i64(ir, onm, ord_s, 1, perm);
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"Transpose\" version=\"opset1\">\n", id, name);
    ob_printf(&ir->layers, "<input><port id=\"0\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, in_s, nd);
    ob_printf(&ir->layers, "</port><port id=\"1\" precision=\"i64\"><dim>%d</dim></port></input>\n", nd);
    ob_printf(&ir->layers, "<output><port id=\"2\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, out_s, nd);
    ob_printf(&ir->layers, "</port></output>\n</layer>\n");
    ov_port d0 = { id, 0 }, d1 = { id, 1 };
    ir_edge(ir, in, d0);
    ir_edge(ir, ord, d1);
    ov_port out = { id, 2 };
    return out;
}

static void ir_split2(ov_ir *ir, const char *name, ov_port in,
                      const int64_t *in_s, int nd, int64_t axis_val,
                      const int64_t *out_s, const char *et,
                      ov_port *out0, ov_port *out1) {
    char anm[128];
    snprintf(anm, sizeof(anm), "%s_ax", name);
    ov_port ax = ir_const_i64_scalar(ir, anm, axis_val);
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"Split\" version=\"opset1\">\n", id, name);
    ob_printf(&ir->layers, "<data num_splits=\"2\"/>\n<input>");
    ob_printf(&ir->layers, "<port id=\"0\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, in_s, nd);
    ob_printf(&ir->layers, "</port><port id=\"1\" precision=\"i64\"/></input>\n<output>");
    ob_printf(&ir->layers, "<port id=\"2\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, out_s, nd);
    ob_printf(&ir->layers, "</port><port id=\"3\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, out_s, nd);
    ob_printf(&ir->layers, "</port></output>\n</layer>\n");
    ov_port d0 = { id, 0 }, d1 = { id, 1 };
    ir_edge(ir, in, d0);
    ir_edge(ir, ax, d1);
    out0->layer_id = id; out0->port_id = 2;
    out1->layer_id = id; out1->port_id = 3;
}

static ov_port ir_concat2(ov_ir *ir, const char *name,
                          ov_port a, ov_port b,
                          const int64_t *in_s, const int64_t *out_s, int nd,
                          int64_t axis_val, const char *et) {
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"Concat\" version=\"opset1\">\n", id, name);
    ob_printf(&ir->layers, "<data axis=\"%lld\"/>\n<input>", (long long)axis_val);
    ob_printf(&ir->layers, "<port id=\"0\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, in_s, nd);
    ob_printf(&ir->layers, "</port><port id=\"1\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, in_s, nd);
    ob_printf(&ir->layers, "</port></input>\n<output><port id=\"2\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, out_s, nd);
    ob_printf(&ir->layers, "</port></output>\n</layer>\n");
    ov_port d0 = { id, 0 }, d1 = { id, 1 };
    ir_edge(ir, a, d0);
    ir_edge(ir, b, d1);
    ov_port out = { id, 2 };
    return out;
}

static ov_port ir_softmax(ov_ir *ir, const char *name, ov_port in,
                          const char *et, const int64_t *shape, int nd, int axis) {
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"Softmax\" version=\"opset8\">\n", id, name);
    ob_printf(&ir->layers, "<data axis=\"%d\"/>\n<input><port id=\"0\" precision=\"%s\">", axis, et);
    ir_dims_xml(&ir->layers, shape, nd);
    ob_printf(&ir->layers, "</port></input>\n<output><port id=\"1\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, shape, nd);
    ob_printf(&ir->layers, "</port></output>\n</layer>\n");
    ov_port dst = { id, 0 };
    ir_edge(ir, in, dst);
    ov_port out = { id, 1 };
    return out;
}

static ov_port ir_sdpa_masked(ov_ir *ir, const char *name,
                              ov_port q, ov_port k, ov_port v, ov_port mask,
                              const int64_t *qkv_s, const int64_t *mask_s, const char *et) {
    int id = ir->next_id++;
    ob_printf(&ir->layers,
              "<layer id=\"%d\" name=\"%s\" type=\"ScaledDotProductAttention\" version=\"opset13\">\n",
              id, name);
    ob_printf(&ir->layers, "<data causal=\"false\"/>\n<input>");
    for (int i = 0; i < 3; i++) {
        ob_printf(&ir->layers, "<port id=\"%d\" precision=\"%s\">", i, et);
        ir_dims_xml(&ir->layers, qkv_s, 4);
        ob_printf(&ir->layers, "</port>");
    }
    ob_printf(&ir->layers, "<port id=\"3\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, mask_s, 4);
    ob_printf(&ir->layers, "</port></input>\n<output><port id=\"4\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, qkv_s, 4);
    ob_printf(&ir->layers, "</port></output>\n</layer>\n");
    ov_port d0 = { id, 0 }, d1 = { id, 1 }, d2 = { id, 2 }, d3 = { id, 3 };
    ir_edge(ir, q, d0);
    ir_edge(ir, k, d1);
    ir_edge(ir, v, d2);
    ir_edge(ir, mask, d3);
    ov_port out = { id, 4 };
    return out;
}

static void ir_result(ov_ir *ir, const char *name, ov_port in, const char *et, const int64_t *shape, int nd) {
    int id = ir->next_id++;
    ob_printf(&ir->layers, "<layer id=\"%d\" name=\"%s\" type=\"Result\" version=\"opset1\">\n", id, name);
    ob_printf(&ir->layers, "<input><port id=\"0\" precision=\"%s\">", et);
    ir_dims_xml(&ir->layers, shape, nd);
    ob_printf(&ir->layers, "</port></input>\n</layer>\n");
    ov_port dst = { id, 0 };
    ir_edge(ir, in, dst);
}

static ov_port ir_layernorm(ov_ir *ir, const char *p, ov_port in,
                            const int64_t *shape3, int64_t D, float eps,
                            const float *gamma, const float *beta) {
    char nm[112];
    int64_t ax_s[1] = { 1 };
    int64_t ax_v[1] = { -1 };
    int64_t p_s[3] = { 1, 1, D };
    snprintf(nm, sizeof(nm), "%s_ax", p);
    ov_port ax = ir_const_i64(ir, nm, ax_s, 1, ax_v);
    ov_port n = ir_mvn(ir, p, in, ax, "f16", shape3, 3, eps);
    snprintf(nm, sizeof(nm), "%s_g", p);
    ov_port cg = ir_const_f16_from_f32(ir, nm, p_s, 3, gamma);
    snprintf(nm, sizeof(nm), "%s_m", p);
    n = ir_binary(ir, "Multiply", nm, n, shape3, 3, cg, p_s, 3, "f16", shape3, 3);
    snprintf(nm, sizeof(nm), "%s_b", p);
    ov_port cb = ir_const_f16_from_f32(ir, nm, p_s, 3, beta);
    snprintf(nm, sizeof(nm), "%s_a", p);
    return ir_binary(ir, "Add", nm, n, shape3, 3, cb, p_s, 3, "f16", shape3, 3);
}

static ov_port ir_linear_bias(ov_ir *ir, const char *p, ov_port x, int64_t M, int64_t K, int64_t N,
                              const mmproj_tensor_ref *w, size_t w_row_off, const float *b) {
    char nm[112];
    int64_t xs[2] = { M, K };
    int64_t ws[2] = { N, K };
    int64_t os[2] = { M, N };
    int64_t bs[2] = { 1, N };
    snprintf(nm, sizeof(nm), "%s_w", p);
    ov_port cw = ir_const_f16_from_mat(ir, nm, w, w_row_off, N, K);
    snprintf(nm, sizeof(nm), "%s_mm", p);
    ov_port y = ir_matmul(ir, nm, x, xs, 2, cw, ws, 2, "f16", os, 2, 0, 1);
    if (b) {
        snprintf(nm, sizeof(nm), "%s_b", p);
        ov_port cb = ir_const_f16_from_f32(ir, nm, bs, 2, b);
        snprintf(nm, sizeof(nm), "%s_ba", p);
        y = ir_binary(ir, "Add", nm, y, os, 2, cb, bs, 2, "f16", os, 2);
    }
    return y;
}

static ov_port ir_apply_rope(ov_ir *ir, const char *p, ov_port t4,
                             ov_port rope_cos, ov_port rope_sin,
                             const int64_t *t4_s, const int64_t *half_s, const int64_t *cs_s) {
    char nm[112];
    ov_port h0, h1;
    snprintf(nm, sizeof(nm), "%s_sp", p);
    ir_split2(ir, nm, t4, t4_s, 4, 3, half_s, "f16", &h0, &h1);

    snprintf(nm, sizeof(nm), "%s_0c", p);
    ov_port h0c = ir_binary(ir, "Multiply", nm, h0, half_s, 4, rope_cos, cs_s, 4, "f16", half_s, 4);
    snprintf(nm, sizeof(nm), "%s_1s", p);
    ov_port h1s = ir_binary(ir, "Multiply", nm, h1, half_s, 4, rope_sin, cs_s, 4, "f16", half_s, 4);
    snprintf(nm, sizeof(nm), "%s_r0", p);
    ov_port r0 = ir_binary(ir, "Subtract", nm, h0c, half_s, 4, h1s, half_s, 4, "f16", half_s, 4);

    snprintf(nm, sizeof(nm), "%s_0s", p);
    ov_port h0s = ir_binary(ir, "Multiply", nm, h0, half_s, 4, rope_sin, cs_s, 4, "f16", half_s, 4);
    snprintf(nm, sizeof(nm), "%s_1c", p);
    ov_port h1c = ir_binary(ir, "Multiply", nm, h1, half_s, 4, rope_cos, cs_s, 4, "f16", half_s, 4);
    snprintf(nm, sizeof(nm), "%s_r1", p);
    ov_port r1 = ir_binary(ir, "Add", nm, h0s, half_s, 4, h1c, half_s, 4, "f16", half_s, 4);

    snprintf(nm, sizeof(nm), "%s_cat", p);
    return ir_concat2(ir, nm, r0, r1, half_s, t4_s, 4, 3, "f16");
}

int mmproj_ov_build_vit_chunk(const mmproj *mp,
                              int layer_start,
                              int n_layers,
                              int64_t S,
                              int use_sdpa,
                              mp_ze_graph_compiler_version_info_t cver,
                              uint8_t **out_buf,
                              size_t *out_len,
                              char *err,
                              size_t errsz) {
    if (!mp || !out_buf || !out_len || n_layers <= 0 || S <= 0 ||
        layer_start < 0 || layer_start + n_layers > mp->hp.n_layer) {
        mmproj_set_err(err, errsz, "invalid mmproj_ov_build_vit_chunk arguments");
        return -1;
    }
    *out_buf = NULL;
    *out_len = 0;

    const mmproj_hparams *hp = &mp->hp;
    const int64_t D = hp->n_embd;
    const int64_t H = hp->n_head;
    const int64_t HD = hp->d_head;
    const int64_t HD2 = HD / 2;
    const int64_t MLP = hp->n_ff;
    const float inv_sqrt_hd = 1.0f / sqrtf((float)HD);

    const int64_t s_x[3] = { 1, S, D };
    const int64_t s_x2[2] = { S, D };
    const int64_t s_cs[4] = { 1, 1, S, HD2 };
    const int64_t s_mask[4] = { 1, 1, S, S };
    const int64_t s_qkv_r[4] = { 1, S, H, HD };
    const int64_t s_qkv_4[4] = { 1, H, S, HD };
    const int64_t s_half_4[4] = { 1, H, S, HD2 };
    const int64_t s_sc[4] = { 1, H, S, S };
    const int64_t s_sc1[4] = { 1, 1, 1, 1 };
    const int64_t s_h[2] = { S, MLP };
    const int64_t perm_bshd_bhsd[4] = { 0, 2, 1, 3 };

    ov_ir ir;
    memset(&ir, 0, sizeof(ir));

    ov_port cur = ir_param(&ir, "x", "f16", s_x, 3);
    ov_port rope_cos = ir_param(&ir, "rope_cos", "f16", s_cs, 4);
    ov_port rope_sin = ir_param(&ir, "rope_sin", "f16", s_cs, 4);
    ov_port attn_mask = ir_param(&ir, "attn_mask", "f16", s_mask, 4);

    for (int i = 0; i < n_layers; i++) {
        const int il = layer_start + i;
        const mmproj_layer *l = &mp->layers[il];
        char p[32], nm[96];
        snprintf(p, sizeof(p), "l%d_", il);

        snprintf(nm, sizeof(nm), "%sln1", p);
        ov_port ln1 = ir_layernorm(&ir, nm, cur, s_x, D, hp->eps, l->ln1_w, l->ln1_b);
        snprintf(nm, sizeof(nm), "%sn1_2d", p);
        ov_port n1_2d = ir_reshape(&ir, nm, ln1, s_x, 3, s_x2, 2, "f16");

        /* Separate Q, K, V projections from packed qkv_w [3*D, D] and qkv_b [3*D]. */
        snprintf(nm, sizeof(nm), "%sq", p);
        ov_port q2 = ir_linear_bias(&ir, nm, n1_2d, S, D, D, &l->qkv_w, 0, l->qkv_b);
        snprintf(nm, sizeof(nm), "%sk", p);
        ov_port k2 = ir_linear_bias(&ir, nm, n1_2d, S, D, D, &l->qkv_w, (size_t)D, l->qkv_b + D);
        snprintf(nm, sizeof(nm), "%sv", p);
        ov_port v2 = ir_linear_bias(&ir, nm, n1_2d, S, D, D, &l->qkv_w, (size_t)(2 * D), l->qkv_b + 2 * D);

        snprintf(nm, sizeof(nm), "%sqr", p);
        ov_port qr = ir_reshape(&ir, nm, q2, s_x2, 2, s_qkv_r, 4, "f16");
        snprintf(nm, sizeof(nm), "%sqt", p);
        ov_port q4 = ir_transpose(&ir, nm, qr, s_qkv_r, perm_bshd_bhsd, s_qkv_4, 4, "f16");

        snprintf(nm, sizeof(nm), "%skr", p);
        ov_port kr = ir_reshape(&ir, nm, k2, s_x2, 2, s_qkv_r, 4, "f16");
        snprintf(nm, sizeof(nm), "%skt", p);
        ov_port k4 = ir_transpose(&ir, nm, kr, s_qkv_r, perm_bshd_bhsd, s_qkv_4, 4, "f16");

        snprintf(nm, sizeof(nm), "%svr", p);
        ov_port vr = ir_reshape(&ir, nm, v2, s_x2, 2, s_qkv_r, 4, "f16");
        snprintf(nm, sizeof(nm), "%svt", p);
        ov_port v4 = ir_transpose(&ir, nm, vr, s_qkv_r, perm_bshd_bhsd, s_qkv_4, 4, "f16");

        snprintf(nm, sizeof(nm), "%sqrp", p);
        q4 = ir_apply_rope(&ir, nm, q4, rope_cos, rope_sin, s_qkv_4, s_half_4, s_cs);
        snprintf(nm, sizeof(nm), "%skrp", p);
        k4 = ir_apply_rope(&ir, nm, k4, rope_cos, rope_sin, s_qkv_4, s_half_4, s_cs);

        ov_port ao4;
        if (use_sdpa) {
            snprintf(nm, sizeof(nm), "%ssdpa", p);
            ao4 = ir_sdpa_masked(&ir, nm, q4, k4, v4, attn_mask, s_qkv_4, s_mask, "f16");
        } else {
            snprintf(nm, sizeof(nm), "%sqk", p);
            ov_port sc = ir_matmul(&ir, nm, q4, s_qkv_4, 4, k4, s_qkv_4, 4, "f16", s_sc, 4, 0, 1);
            snprintf(nm, sizeof(nm), "%ssc", p);
            ov_port cs = ir_const_f16_from_f32(&ir, nm, s_sc1, 4, &inv_sqrt_hd);
            snprintf(nm, sizeof(nm), "%sqks", p);
            sc = ir_binary(&ir, "Multiply", nm, sc, s_sc, 4, cs, s_sc1, 4, "f16", s_sc, 4);
            snprintf(nm, sizeof(nm), "%sqkm", p);
            sc = ir_binary(&ir, "Add", nm, sc, s_sc, 4, attn_mask, s_mask, 4, "f16", s_sc, 4);
            snprintf(nm, sizeof(nm), "%ssm", p);
            ov_port pr = ir_softmax(&ir, nm, sc, "f16", s_sc, 4, -1);
            snprintf(nm, sizeof(nm), "%spv", p);
            ao4 = ir_matmul(&ir, nm, pr, s_sc, 4, v4, s_qkv_4, 4, "f16", s_qkv_4, 4, 0, 0);
        }

        snprintf(nm, sizeof(nm), "%saot", p);
        ov_port aot = ir_transpose(&ir, nm, ao4, s_qkv_4, perm_bshd_bhsd, s_qkv_r, 4, "f16");
        snprintf(nm, sizeof(nm), "%sao3", p);
        ov_port ao2 = ir_reshape(&ir, nm, aot, s_qkv_r, 4, s_x2, 2, "f16");
        snprintf(nm, sizeof(nm), "%sproj", p);
        ov_port po2 = ir_linear_bias(&ir, nm, ao2, S, D, D, &l->o_w, 0, l->o_b);
        snprintf(nm, sizeof(nm), "%spo", p);
        ov_port po = ir_reshape(&ir, nm, po2, s_x2, 2, s_x, 3, "f16");
        snprintf(nm, sizeof(nm), "%sres1", p);
        ov_port r1 = ir_binary(&ir, "Add", nm, cur, s_x, 3, po, s_x, 3, "f16", s_x, 3);

        snprintf(nm, sizeof(nm), "%sln2", p);
        ov_port ln2 = ir_layernorm(&ir, nm, r1, s_x, D, hp->eps, l->ln2_w, l->ln2_b);
        snprintf(nm, sizeof(nm), "%sn2_2d", p);
        ov_port n2_2d = ir_reshape(&ir, nm, ln2, s_x, 3, s_x2, 2, "f16");
        snprintf(nm, sizeof(nm), "%sfc1", p);
        ov_port h1 = ir_linear_bias(&ir, nm, n2_2d, S, D, MLP, &l->ffn_up_w, 0, l->ffn_up_b);
        /* Match llama.cpp qwen3vl FFN_GELU = gelu_pytorch_tanh (verified in Step 1). */
        snprintf(nm, sizeof(nm), "%sgelu", p);
        h1 = ir_unary(&ir, "Gelu", "opset7", nm, h1, "f16", s_h, 2, "approximation_mode=\"tanh\"");
        snprintf(nm, sizeof(nm), "%sfc2", p);
        ov_port h2_2d = ir_linear_bias(&ir, nm, h1, S, MLP, D, &l->ffn_down_w, 0, l->ffn_down_b);
        snprintf(nm, sizeof(nm), "%sh2", p);
        ov_port h2 = ir_reshape(&ir, nm, h2_2d, s_x2, 2, s_x, 3, "f16");
        snprintf(nm, sizeof(nm), "%sres2", p);
        cur = ir_binary(&ir, "Add", nm, r1, s_x, 3, h2, s_x, 3, "f16", s_x, 3);

        if (!ir_ok(&ir)) {
            ir_free(&ir);
            mmproj_set_err(err, errsz, "out of memory building OpenVINO IR for layer %d", il);
            return -1;
        }
    }

    ir_result(&ir, "y", cur, "f16", s_x, 3);
    if (!ir_ok(&ir)) {
        ir_free(&ir);
        mmproj_set_err(err, errsz, "out of memory finalizing OpenVINO IR");
        return -1;
    }

    /* Assemble IR v11 XML document. */
    ov_buf xml;
    memset(&xml, 0, sizeof(xml));
    ob_printf(&xml, "<?xml version=\"1.0\"?>\n<net name=\"q3vl_c%d_L%d_S%lld\" version=\"11\">\n<layers>\n",
              layer_start, n_layers, (long long)S);
    ob_bytes(&xml, ir.layers.data, ir.layers.len);
    ob_printf(&xml, "</layers>\n<edges>\n");
    ob_bytes(&xml, ir.edges.data, ir.edges.len);
    ob_printf(&xml,
              "</edges>\n<rt_info>\n<is_new_api value=\"true\"/>\n"
              "<use_indices_for_io_metadata value=\"true\"/>\n"
              "<version value=\"11\"/>\n</rt_info>\n</net>\n");
    if (xml.oom) {
        ob_free(&xml);
        ir_free(&ir);
        mmproj_set_err(err, errsz, "out of memory assembling OpenVINO IR XML");
        return -1;
    }

    /* Pack NGRAPH_LITE wire format:
     * [cver.major(u16), cver.minor(u16), numInputData=2(u32),
     *  xmlSize(u64), xmlBytes, binSize(u64), binBytes] */
    const uint32_t num_inputs = 2u;
    const uint64_t xml_sz = (uint64_t)xml.len;
    const uint64_t bin_sz = (uint64_t)ir.weights.len;
    const size_t total = sizeof(cver) + sizeof(num_inputs) + sizeof(xml_sz) +
                         xml.len + sizeof(bin_sz) + ir.weights.len;

    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) {
        ob_free(&xml);
        ir_free(&ir);
        mmproj_set_err(err, errsz, "out of memory packing NGRAPH_LITE buffer (%zu bytes)", total);
        return -1;
    }
    size_t off = 0;
    memcpy(buf + off, &cver, sizeof(cver)); off += sizeof(cver);
    memcpy(buf + off, &num_inputs, sizeof(num_inputs)); off += sizeof(num_inputs);
    memcpy(buf + off, &xml_sz, sizeof(xml_sz)); off += sizeof(xml_sz);
    memcpy(buf + off, xml.data, xml.len); off += xml.len;
    memcpy(buf + off, &bin_sz, sizeof(bin_sz)); off += sizeof(bin_sz);
    if (ir.weights.len > 0) {
        memcpy(buf + off, ir.weights.data, ir.weights.len);
    }

    ob_free(&xml);
    ir_free(&ir);
    *out_buf = buf;
    *out_len = total;
    return 0;
}
