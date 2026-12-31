#define _POSIX_C_SOURCE 200809L
#include "mmproj.h"
#include "vision/mmproj_internal.h"
#include "vision/ov_ir_vision.h"
#include "vision/ze_graph_ext_min.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ---- Tiny synthetic mmproj builder (for ov_ir_vision.c tests) ---- */

typedef struct {
    mmproj mp;
    mmproj_layer layers[2];
    float *bufs[64];
    uint16_t *hbufs[32];
    int n_bufs;
    int n_hbufs;
} syn_mp;

static float *smp_f32(syn_mp *s, size_t n, float base) {
    float *p = (float *)malloc(n * sizeof(float));
    assert(p != NULL);
    for (size_t i = 0; i < n; i++) p[i] = base + (float)((int)(i % 13) - 6) * 0.01f;
    assert(s->n_bufs < 64);
    s->bufs[s->n_bufs++] = p;
    return p;
}

static uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}

static mmproj_tensor_ref smp_mat(syn_mp *s, int64_t ne0, int64_t ne1, int use_bf16, float base) {
    size_t n = (size_t)ne0 * (size_t)ne1;
    mmproj_tensor_ref r;
    memset(&r, 0, sizeof(r));
    r.n_dims = 2;
    r.ne[0] = ne0;
    r.ne[1] = ne1;
    r.ne[2] = 1;
    r.ne[3] = 1;
    if (use_bf16) {
        uint16_t *p = (uint16_t *)malloc(n * sizeof(uint16_t));
        assert(p != NULL);
        for (size_t i = 0; i < n; i++) {
            p[i] = f32_to_bf16_rn(base + (float)((int)(i % 17) - 8) * 0.01f);
        }
        assert(s->n_hbufs < 32);
        s->hbufs[s->n_hbufs++] = p;
        r.data = p;
        r.type = MMPROJ_GGUF_BF16;
        r.bytes = n * sizeof(uint16_t);
    } else {
        float *p = smp_f32(s, n, base);
        r.data = p;
        r.type = MMPROJ_GGUF_F32;
        r.bytes = n * sizeof(float);
    }
    return r;
}

static void smp_init(syn_mp *s, int n_layer, int use_bf16) {
    memset(s, 0, sizeof(*s));
    const int D = 16, H = 2, HD = 8, FF = 32;
    s->mp.hp.n_layer = n_layer;
    s->mp.hp.n_embd = D;
    s->mp.hp.n_head = H;
    s->mp.hp.d_head = HD;
    s->mp.hp.n_ff = FF;
    s->mp.hp.eps = 1e-6f;
    s->mp.layers = s->layers;
    for (int i = 0; i < n_layer; i++) {
        mmproj_layer *l = &s->layers[i];
        l->ln1_w = smp_f32(s, (size_t)D, 1.0f);
        l->ln1_b = smp_f32(s, (size_t)D, 0.0f);
        l->qkv_w = smp_mat(s, D, 3 * D, use_bf16, 0.05f);
        l->qkv_b = smp_f32(s, (size_t)(3 * D), 0.0f);
        l->o_w = smp_mat(s, D, D, use_bf16, -0.02f);
        l->o_b = smp_f32(s, (size_t)D, 0.0f);
        l->ln2_w = smp_f32(s, (size_t)D, 1.0f);
        l->ln2_b = smp_f32(s, (size_t)D, 0.0f);
        l->ffn_up_w = smp_mat(s, D, FF, use_bf16, 0.03f);
        l->ffn_up_b = smp_f32(s, (size_t)FF, 0.0f);
        l->ffn_down_w = smp_mat(s, FF, D, use_bf16, -0.01f);
        l->ffn_down_b = smp_f32(s, (size_t)D, 0.0f);
    }
}

static void smp_free(syn_mp *s) {
    for (int i = 0; i < s->n_bufs; i++) free(s->bufs[i]);
    for (int i = 0; i < s->n_hbufs; i++) free(s->hbufs[i]);
    memset(s, 0, sizeof(*s));
}

/* ---- Strict minimal XML & IR v11 validator ---- */

typedef struct {
    char key[64];
    char val[160];
} xml_attr;

typedef struct {
    int exists;
    char name[160];
    char type[160];
    uint32_t in_mask;
    uint32_t out_mask;
    uint32_t used_in_mask;
} ir_layer_info;

typedef struct {
    uint64_t off;
    uint64_t sz;
} const_span;

static const char *attr_get(const xml_attr *a, int na, const char *key) {
    for (int i = 0; i < na; i++) {
        if (strcmp(a[i].key, key) == 0) return a[i].val;
    }
    return NULL;
}

static int parse_u64_strict(const char *s, uint64_t *out) {
    if (!s || !s[0]) return -1;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (!end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int cmp_span(const void *a, const void *b) {
    const const_span *sa = (const const_span *)a;
    const const_span *sb = (const const_span *)b;
    if (sa->off < sb->off) return -1;
    if (sa->off > sb->off) return 1;
    return 0;
}

static void validate_ir_xml(const char *xml, size_t xml_len, uint64_t bin_sz,
                            int layer_start, int n_layers, int64_t S, int use_sdpa,
                            int64_t D, int64_t HD2) {
    /* Must be NUL-free valid ASCII/UTF-8 text */
    assert(memchr(xml, '\0', xml_len) == NULL);

    /* Ensure XML declaration at start */
    assert(xml_len > 21 && strncmp(xml, "<?xml version=\"1.0\"?>", 21) == 0);

    char stack[32][32];
    int sp = 0;
    int saw_net = 0, saw_layers = 0, saw_edges = 0, saw_rt = 0;
    int in_layers = 0, in_edges = 0, in_input = 0, in_output = 0, in_port = 0, in_dim = 0;
    int cur_layer_id = -1;
    int cur_is_param = 0, cur_is_result = 0;
    char cur_param_name[160] = {0};
    char dim_buf[64] = {0};
    size_t dim_len = 0;
    int64_t port_dims[8];
    int n_port_dims = 0;

    int cap_layers = 1024;
    ir_layer_info *layers = (ir_layer_info *)calloc((size_t)cap_layers, sizeof(*layers));
    assert(layers != NULL);
    int n_seen_layers = 0;
    int max_layer_id = -1;

    int cap_spans = 512;
    const_span *spans = (const_span *)malloc((size_t)cap_spans * sizeof(*spans));
    assert(spans != NULL);
    int n_spans = 0;
    uint64_t max_end = 0;

    int n_params = 0, n_results = 0, n_edges = 0;
    int saw_mvn = 0, saw_matmul = 0, saw_reshape = 0, saw_transpose = 0;
    int saw_split = 0, saw_concat = 0, saw_add = 0, saw_sub = 0, saw_mul = 0;
    int saw_gelu_tanh = 0, saw_sdpa = 0, saw_softmax = 0;
    int saw_x = 0, saw_cos = 0, saw_sin = 0, saw_mask = 0, saw_y = 0;

    size_t i = 21;
    while (i < xml_len) {
        if (xml[i] == '<') {
            i++;
            if (i < xml_len && xml[i] == '/') {
                /* Closing tag */
                i++;
                char tag[32];
                size_t tl = 0;
                while (i < xml_len && xml[i] != '>' && tl + 1 < sizeof(tag)) tag[tl++] = xml[i++];
                tag[tl] = '\0';
                assert(i < xml_len && xml[i] == '>');
                i++;
                assert(sp > 0 && strcmp(stack[sp - 1], tag) == 0);
                sp--;

                if (strcmp(tag, "dim") == 0) {
                    assert(in_dim);
                    dim_buf[dim_len] = '\0';
                    char *end = NULL;
                    long long dv = strtoll(dim_buf, &end, 10);
                    assert(end && *end == '\0' && dv > 0);
                    assert(n_port_dims < 8);
                    port_dims[n_port_dims++] = (int64_t)dv;
                    in_dim = 0;
                } else if (strcmp(tag, "port") == 0) {
                    if (cur_is_param && in_output) {
                        if (strcmp(cur_param_name, "x") == 0) {
                            assert(n_port_dims == 3 && port_dims[0] == 1 && port_dims[1] == S && port_dims[2] == D);
                            saw_x = 1;
                        } else if (strcmp(cur_param_name, "rope_cos") == 0) {
                            assert(n_port_dims == 4 && port_dims[0] == 1 && port_dims[1] == 1 && port_dims[2] == S && port_dims[3] == HD2);
                            saw_cos = 1;
                        } else if (strcmp(cur_param_name, "rope_sin") == 0) {
                            assert(n_port_dims == 4 && port_dims[0] == 1 && port_dims[1] == 1 && port_dims[2] == S && port_dims[3] == HD2);
                            saw_sin = 1;
                        } else if (strcmp(cur_param_name, "attn_mask") == 0) {
                            assert(n_port_dims == 4 && port_dims[0] == 1 && port_dims[1] == 1 && port_dims[2] == S && port_dims[3] == S);
                            saw_mask = 1;
                        } else {
                            assert(0 && "unexpected Parameter name");
                        }
                    } else if (cur_is_result && in_input) {
                        assert(n_port_dims == 3 && port_dims[0] == 1 && port_dims[1] == S && port_dims[2] == D);
                        saw_y = 1;
                    }
                    in_port = 0;
                } else if (strcmp(tag, "input") == 0) {
                    in_input = 0;
                } else if (strcmp(tag, "output") == 0) {
                    in_output = 0;
                } else if (strcmp(tag, "layer") == 0) {
                    cur_layer_id = -1;
                    cur_is_param = 0;
                    cur_is_result = 0;
                } else if (strcmp(tag, "layers") == 0) {
                    in_layers = 0;
                } else if (strcmp(tag, "edges") == 0) {
                    in_edges = 0;
                }
                continue;
            }

            /* Opening or self-closing tag */
            char tag[32];
            size_t tl = 0;
            while (i < xml_len && xml[i] != ' ' && xml[i] != '\t' && xml[i] != '\n' &&
                   xml[i] != '/' && xml[i] != '>' && tl + 1 < sizeof(tag)) {
                tag[tl++] = xml[i++];
            }
            tag[tl] = '\0';
            assert(tl > 0);

            xml_attr attrs[12];
            int na = 0;
            int self_close = 0;
            for (;;) {
                while (i < xml_len && (xml[i] == ' ' || xml[i] == '\t' || xml[i] == '\n' || xml[i] == '\r')) i++;
                assert(i < xml_len);
                if (xml[i] == '/') {
                    self_close = 1;
                    i++;
                    assert(i < xml_len && xml[i] == '>');
                    i++;
                    break;
                }
                if (xml[i] == '>') {
                    i++;
                    break;
                }
                assert(na < 12);
                size_t kl = 0;
                while (i < xml_len && xml[i] != '=' && kl + 1 < sizeof(attrs[na].key)) {
                    attrs[na].key[kl++] = xml[i++];
                }
                attrs[na].key[kl] = '\0';
                assert(i + 1 < xml_len && xml[i] == '=' && xml[i + 1] == '"');
                i += 2;
                size_t vl = 0;
                while (i < xml_len && xml[i] != '"' && vl + 1 < sizeof(attrs[na].val)) {
                    attrs[na].val[vl++] = xml[i++];
                }
                attrs[na].val[vl] = '\0';
                assert(i < xml_len && xml[i] == '"');
                i++;
                na++;
            }

            if (strcmp(tag, "net") == 0) {
                assert(sp == 0);
                const char *ver = attr_get(attrs, na, "version");
                const char *nm = attr_get(attrs, na, "name");
                assert(ver && strcmp(ver, "11") == 0);
                char expected_name[64];
                snprintf(expected_name, sizeof(expected_name), "q3vl_c%d_L%d_S%lld",
                         layer_start, n_layers, (long long)S);
                assert(nm && strcmp(nm, expected_name) == 0);
                saw_net = 1;
            } else if (strcmp(tag, "layers") == 0) {
                saw_layers = 1;
                in_layers = 1;
            } else if (strcmp(tag, "edges") == 0) {
                saw_edges = 1;
                in_edges = 1;
            } else if (strcmp(tag, "rt_info") == 0) {
                saw_rt = 1;
            } else if (strcmp(tag, "layer") == 0) {
                assert(in_layers);
                const char *id_s = attr_get(attrs, na, "id");
                const char *nm = attr_get(attrs, na, "name");
                const char *ty = attr_get(attrs, na, "type");
                assert(id_s && nm && ty);
                uint64_t id_u = 0;
                assert(parse_u64_strict(id_s, &id_u) == 0 && id_u < 100000u);
                int id = (int)id_u;
                if (id >= cap_layers) {
                    int ncap = cap_layers * 2;
                    while (ncap <= id) ncap *= 2;
                    layers = (ir_layer_info *)realloc(layers, (size_t)ncap * sizeof(*layers));
                    assert(layers != NULL);
                    memset(layers + cap_layers, 0, (size_t)(ncap - cap_layers) * sizeof(*layers));
                    cap_layers = ncap;
                }
                assert(!layers[id].exists);
                layers[id].exists = 1;
                snprintf(layers[id].name, sizeof(layers[id].name), "%s", nm);
                snprintf(layers[id].type, sizeof(layers[id].type), "%s", ty);
                if (id > max_layer_id) max_layer_id = id;
                cur_layer_id = id;
                n_seen_layers++;

                if (strcmp(ty, "Parameter") == 0) {
                    n_params++;
                    cur_is_param = 1;
                    snprintf(cur_param_name, sizeof(cur_param_name), "%s", nm);
                } else if (strcmp(ty, "Result") == 0) {
                    n_results++;
                    cur_is_result = 1;
                } else if (strcmp(ty, "MVN") == 0) {
                    saw_mvn = 1;
                } else if (strcmp(ty, "MatMul") == 0) {
                    saw_matmul = 1;
                } else if (strcmp(ty, "Reshape") == 0) {
                    saw_reshape = 1;
                } else if (strcmp(ty, "Transpose") == 0) {
                    saw_transpose = 1;
                } else if (strcmp(ty, "Split") == 0) {
                    saw_split = 1;
                } else if (strcmp(ty, "Concat") == 0) {
                    saw_concat = 1;
                } else if (strcmp(ty, "Add") == 0) {
                    saw_add = 1;
                } else if (strcmp(ty, "Subtract") == 0) {
                    saw_sub = 1;
                } else if (strcmp(ty, "Multiply") == 0) {
                    saw_mul = 1;
                } else if (strcmp(ty, "ScaledDotProductAttention") == 0) {
                    saw_sdpa = 1;
                } else if (strcmp(ty, "Softmax") == 0) {
                    saw_softmax = 1;
                }
            } else if (strcmp(tag, "data") == 0 && cur_layer_id >= 0) {
                const char *ty = layers[cur_layer_id].type;
                if (strcmp(ty, "Const") == 0) {
                    const char *off_s = attr_get(attrs, na, "offset");
                    const char *sz_s = attr_get(attrs, na, "size");
                    assert(off_s && sz_s);
                    uint64_t off = 0, sz = 0;
                    assert(parse_u64_strict(off_s, &off) == 0);
                    assert(parse_u64_strict(sz_s, &sz) == 0);
                    assert(off <= bin_sz && sz <= bin_sz - off);
                    if (n_spans == cap_spans) {
                        cap_spans *= 2;
                        spans = (const_span *)realloc(spans, (size_t)cap_spans * sizeof(*spans));
                        assert(spans != NULL);
                    }
                    spans[n_spans].off = off;
                    spans[n_spans].sz = sz;
                    n_spans++;
                    if (off + sz > max_end) max_end = off + sz;
                } else if (strcmp(ty, "Gelu") == 0) {
                    const char *am = attr_get(attrs, na, "approximation_mode");
                    assert(am && strcmp(am, "tanh") == 0);
                    saw_gelu_tanh = 1;
                }
            } else if (strcmp(tag, "input") == 0) {
                in_input = 1;
            } else if (strcmp(tag, "output") == 0) {
                in_output = 1;
            } else if (strcmp(tag, "port") == 0) {
                assert(cur_layer_id >= 0 && (in_input || in_output));
                const char *pid_s = attr_get(attrs, na, "id");
                assert(pid_s);
                uint64_t pid = 0;
                assert(parse_u64_strict(pid_s, &pid) == 0 && pid < 32u);
                if (in_input) layers[cur_layer_id].in_mask |= (1u << pid);
                if (in_output) layers[cur_layer_id].out_mask |= (1u << pid);
                n_port_dims = 0;
                in_port = !self_close;
            } else if (strcmp(tag, "dim") == 0) {
                assert(in_port && !self_close);
                in_dim = 1;
                dim_len = 0;
            } else if (strcmp(tag, "edge") == 0) {
                assert(in_edges && self_close);
                uint64_t fl = 0, fp = 0, tl_id = 0, tp = 0;
                assert(parse_u64_strict(attr_get(attrs, na, "from-layer"), &fl) == 0);
                assert(parse_u64_strict(attr_get(attrs, na, "from-port"), &fp) == 0);
                assert(parse_u64_strict(attr_get(attrs, na, "to-layer"), &tl_id) == 0);
                assert(parse_u64_strict(attr_get(attrs, na, "to-port"), &tp) == 0);
                assert(fl < (uint64_t)cap_layers && layers[fl].exists);
                assert(tl_id < (uint64_t)cap_layers && layers[tl_id].exists);
                assert(fp < 32u && (layers[fl].out_mask & (1u << fp)) != 0);
                assert(tp < 32u && (layers[tl_id].in_mask & (1u << tp)) != 0);
                assert((layers[tl_id].used_in_mask & (1u << tp)) == 0);
                layers[tl_id].used_in_mask |= (1u << tp);
                n_edges++;
            }

            if (!self_close) {
                assert(sp < 32);
                snprintf(stack[sp++], sizeof(stack[0]), "%s", tag);
            }
        } else {
            if (in_dim) {
                assert(dim_len + 1 < sizeof(dim_buf));
                dim_buf[dim_len++] = xml[i];
            }
            i++;
        }
    }

    assert(sp == 0);
    assert(saw_net && saw_layers && saw_edges && saw_rt);
    assert(n_seen_layers == max_layer_id + 1);
    assert(n_params == 4 && saw_x && saw_cos && saw_sin && saw_mask);
    assert(n_results == 1 && saw_y);
    assert(n_edges > 0);
    assert(saw_mvn && saw_matmul && saw_reshape && saw_transpose &&
           saw_split && saw_concat && saw_add && saw_sub && saw_mul && saw_gelu_tanh);
    assert(saw_sdpa == (use_sdpa ? 1 : 0));
    assert(saw_softmax == (use_sdpa ? 0 : 1));

    /* Every non-Parameter/Const input port must have an incoming edge */
    for (int id = 0; id <= max_layer_id; id++) {
        assert(layers[id].exists);
        assert(layers[id].in_mask == layers[id].used_in_mask);
    }

    /* Const spans must be contiguous, non-overlapping, and cover [0, bin_sz) exactly */
    assert(n_spans > 0);
    qsort(spans, (size_t)n_spans, sizeof(*spans), cmp_span);
    uint64_t cur = 0;
    for (int k = 0; k < n_spans; k++) {
        assert(spans[k].off == cur);
        cur += spans[k].sz;
    }
    assert(max_end == bin_sz && cur == bin_sz);

    free(spans);
    free(layers);
}

static void check_ngraph_lite(const uint8_t *buf, size_t len,
                              mp_ze_graph_compiler_version_info_t cver,
                              int layer_start, int n_layers, int64_t S, int use_sdpa,
                              int64_t D, int64_t HD2) {
    assert(buf != NULL);
    assert(len >= sizeof(cver) + 4u + 8u + 8u);
    mp_ze_graph_compiler_version_info_t got_cver;
    uint32_t num_inputs = 0;
    uint64_t xml_sz = 0, bin_sz = 0;
    size_t off = 0;
    memcpy(&got_cver, buf + off, sizeof(got_cver)); off += sizeof(got_cver);
    memcpy(&num_inputs, buf + off, sizeof(num_inputs)); off += sizeof(num_inputs);
    memcpy(&xml_sz, buf + off, sizeof(xml_sz)); off += sizeof(xml_sz);
    assert(got_cver.major == cver.major && got_cver.minor == cver.minor);
    assert(num_inputs == 2u);
    assert(xml_sz > 0 && xml_sz <= len - off);
    const char *xml = (const char *)(buf + off);
    off += (size_t)xml_sz;
    assert(len - off >= sizeof(bin_sz));
    memcpy(&bin_sz, buf + off, sizeof(bin_sz)); off += sizeof(bin_sz);
    assert(bin_sz == len - off);

    validate_ir_xml(xml, (size_t)xml_sz, bin_sz, layer_start, n_layers, S, use_sdpa, D, HD2);
}

static void test_ov_ir_all_buckets(void) {
    static const int64_t buckets[5] = { 256, 576, 1024, 1600, 2304 };
    mp_ze_graph_compiler_version_info_t cver = { .major = 7, .minor = 12 };
    char err[256];

    for (int use_bf16 = 0; use_bf16 <= 1; use_bf16++) {
        syn_mp s;
        smp_init(&s, 2, use_bf16);
        for (int bi = 0; bi < 5; bi++) {
            for (int use_sdpa = 0; use_sdpa <= 1; use_sdpa++) {
                uint8_t *buf = NULL;
                size_t len = 0;
                err[0] = '\0';
                int rc = mmproj_ov_build_vit_chunk(&s.mp, 0, 2, buckets[bi], use_sdpa,
                                                   cver, &buf, &len, err, sizeof(err));
                assert(rc == 0 && buf != NULL && len > 0);
                check_ngraph_lite(buf, len, cver, 0, 2, buckets[bi], use_sdpa,
                                  s.mp.hp.n_embd, s.mp.hp.d_head / 2);
                free(buf);
            }
        }
        /* Also test partial chunks: layer 0 only and layer 1 only */
        uint8_t *buf = NULL;
        size_t len = 0;
        assert(mmproj_ov_build_vit_chunk(&s.mp, 0, 1, 256, 1, cver, &buf, &len, err, sizeof(err)) == 0);
        check_ngraph_lite(buf, len, cver, 0, 1, 256, 1, s.mp.hp.n_embd, s.mp.hp.d_head / 2);
        free(buf);
        assert(mmproj_ov_build_vit_chunk(&s.mp, 1, 1, 576, 0, cver, &buf, &len, err, sizeof(err)) == 0);
        check_ngraph_lite(buf, len, cver, 1, 1, 576, 0, s.mp.hp.n_embd, s.mp.hp.d_head / 2);
        free(buf);
        smp_free(&s);
    }
    printf("PASS: ov_ir_all_buckets (S=256/576/1024/1600/2304, sdpa=0/1, F32/BF16, chunks)\n");
}

static void test_ov_ir_errors(void) {
    syn_mp s;
    smp_init(&s, 2, 0);
    mp_ze_graph_compiler_version_info_t cver = { .major = 7, .minor = 12 };
    uint8_t *buf = (uint8_t *)0x1;
    size_t len = 99;
    char err[256];

    assert(mmproj_ov_build_vit_chunk(NULL, 0, 1, 256, 1, cver, &buf, &len, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_ov_build_vit_chunk(&s.mp, 0, 1, 256, 1, cver, NULL, &len, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_ov_build_vit_chunk(&s.mp, 0, 1, 256, 1, cver, &buf, NULL, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_ov_build_vit_chunk(&s.mp, 0, 0, 256, 1, cver, &buf, &len, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_ov_build_vit_chunk(&s.mp, 0, -1, 256, 1, cver, &buf, &len, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_ov_build_vit_chunk(&s.mp, 0, 1, 0, 1, cver, &buf, &len, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_ov_build_vit_chunk(&s.mp, 0, 1, -16, 1, cver, &buf, &len, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_ov_build_vit_chunk(&s.mp, -1, 1, 256, 1, cver, &buf, &len, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_ov_build_vit_chunk(&s.mp, 1, 2, 256, 1, cver, &buf, &len, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_ov_build_vit_chunk(&s.mp, 2, 1, 256, 1, cver, &buf, &len, err, sizeof(err)) != 0 && err[0] != '\0');

    /* Zero layers in model */
    s.mp.hp.n_layer = 0;
    assert(mmproj_ov_build_vit_chunk(&s.mp, 0, 1, 256, 1, cver, &buf, &len, err, sizeof(err)) != 0 && err[0] != '\0');
    smp_free(&s);
    printf("PASS: ov_ir_errors\n");
}

/* ---- Minimal synthetic GGUF writer (for cache-key SHA256 & fallback tests) ---- */

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} gbuf;

static void gb_put(gbuf *b, const void *p, size_t n) {
    if (b->len + n > b->cap) {
        size_t nc = b->cap ? b->cap * 2 : 4096;
        while (nc < b->len + n) nc *= 2;
        b->data = (uint8_t *)realloc(b->data, nc);
        assert(b->data != NULL);
        b->cap = nc;
    }
    if (n) memcpy(b->data + b->len, p, n);
    b->len += n;
}
static void gb_u8(gbuf *b, uint8_t v)   { gb_put(b, &v, 1); }
static void gb_u32(gbuf *b, uint32_t v) { gb_put(b, &v, 4); }
static void gb_u64(gbuf *b, uint64_t v) { gb_put(b, &v, 8); }
static void gb_f32(gbuf *b, float v)    { gb_put(b, &v, 4); }
static void gb_str(gbuf *b, const char *s) { uint64_t n = strlen(s); gb_u64(b, n); gb_put(b, s, n); }
static void gb_kv_s(gbuf *b, const char *k, const char *v) { gb_str(b, k); gb_u32(b, 8); gb_str(b, v); }
static void gb_kv_u(gbuf *b, const char *k, uint32_t v)    { gb_str(b, k); gb_u32(b, 4); gb_u32(b, v); }
static void gb_kv_f(gbuf *b, const char *k, float v)       { gb_str(b, k); gb_u32(b, 6); gb_f32(b, v); }
static void gb_kv_b(gbuf *b, const char *k, uint8_t v)     { gb_str(b, k); gb_u32(b, 7); gb_u8(b, v); }
static void gb_kv_fa(gbuf *b, const char *k, const float *v, uint64_t n) {
    gb_str(b, k); gb_u32(b, 9); gb_u32(b, 6); gb_u64(b, n); gb_put(b, v, (size_t)n * 4);
}
static void gb_align(gbuf *b, size_t a) {
    while (b->len % a) gb_u8(b, 0);
}
static void gb_tensor(gbuf *hdr, gbuf *data, const char *name, int nd,
                      int64_t n0, int64_t n1, int64_t n2, int64_t n3,
                      uint32_t type, float val, int flip_first) {
    gb_align(data, 32);
    uint64_t off = (uint64_t)data->len;
    size_t n = (size_t)n0 * (size_t)n1 * (size_t)n2 * (size_t)n3;
    for (size_t i = 0; i < n; i++) {
        float v = val + (flip_first && i == 0 ? 0.125f : 0.0f);
        if (type == MMPROJ_GGUF_BF16) {
            uint16_t h = f32_to_bf16_rn(v);
            gb_put(data, &h, 2);
        } else {
            gb_put(data, &v, 4);
        }
    }
    gb_str(hdr, name);
    gb_u32(hdr, (uint32_t)nd);
    int64_t ne[4] = { n0, n1, n2, n3 };
    for (int d = 0; d < nd; d++) gb_u64(hdr, (uint64_t)ne[d]);
    gb_u32(hdr, type);
    gb_u64(hdr, off);
}

static void write_tiny_mmproj(const char *path, int use_bf16, int flip_weight, int n_layer) {
    const int D = 16, FF = 32, H = 2, P = 4, M = 2, MD = D * M * M, PROJ = 12, SIDE = 4;
    const uint32_t mt = use_bf16 ? MMPROJ_GGUF_BF16 : MMPROJ_GGUF_F32;
    const float ms[3] = { 0.5f, 0.5f, 0.5f };
    gbuf hdr = {0}, data = {0};
    uint64_t nt = 10u + (uint64_t)n_layer * 12u;
    gb_u32(&hdr, 0x46554747u);
    gb_u32(&hdr, 3u);
    gb_u64(&hdr, nt);
    gb_u64(&hdr, 16u);
    gb_kv_s(&hdr, "general.architecture", "clip");
    gb_kv_s(&hdr, "general.type", "mmproj");
    gb_kv_b(&hdr, "clip.has_vision_encoder", 1);
    gb_kv_u(&hdr, "clip.vision.projection_dim", (uint32_t)PROJ);
    gb_kv_u(&hdr, "clip.vision.image_size", (uint32_t)(SIDE * P));
    gb_kv_u(&hdr, "clip.vision.patch_size", (uint32_t)P);
    gb_kv_u(&hdr, "clip.vision.embedding_length", (uint32_t)D);
    gb_kv_u(&hdr, "clip.vision.feed_forward_length", (uint32_t)FF);
    gb_kv_u(&hdr, "clip.vision.block_count", (uint32_t)n_layer);
    gb_kv_u(&hdr, "clip.vision.attention.head_count", (uint32_t)H);
    gb_kv_fa(&hdr, "clip.vision.image_mean", ms, 3);
    gb_kv_fa(&hdr, "clip.vision.image_std", ms, 3);
    gb_kv_s(&hdr, "clip.projector_type", "qwen3vl_merger");
    gb_kv_b(&hdr, "clip.use_gelu", 1);
    gb_kv_u(&hdr, "clip.vision.spatial_merge_size", (uint32_t)M);
    gb_kv_f(&hdr, "clip.vision.attention.layer_norm_epsilon", 1e-6f);

    gb_tensor(&hdr, &data, "v.patch_embd.weight",    4, P, P, 3, D, MMPROJ_GGUF_F32, 0.02f, flip_weight);
    gb_tensor(&hdr, &data, "v.patch_embd.weight.1",  4, P, P, 3, D, MMPROJ_GGUF_F32, 0.02f, 0);
    gb_tensor(&hdr, &data, "v.patch_embd.bias",      1, D, 1, 1, 1, MMPROJ_GGUF_F32, 0.0f, 0);
    gb_tensor(&hdr, &data, "v.position_embd.weight", 2, D, SIDE * SIDE, 1, 1, MMPROJ_GGUF_F32, 0.01f, 0);
    gb_tensor(&hdr, &data, "v.post_ln.weight",       1, D, 1, 1, 1, MMPROJ_GGUF_F32, 1.0f, 0);
    gb_tensor(&hdr, &data, "v.post_ln.bias",         1, D, 1, 1, 1, MMPROJ_GGUF_F32, 0.0f, 0);
    gb_tensor(&hdr, &data, "mm.0.weight",            2, MD, MD, 1, 1, mt, 0.01f, 0);
    gb_tensor(&hdr, &data, "mm.0.bias",              1, MD, 1, 1, 1, MMPROJ_GGUF_F32, 0.0f, 0);
    gb_tensor(&hdr, &data, "mm.2.weight",            2, MD, PROJ, 1, 1, mt, 0.01f, 0);
    gb_tensor(&hdr, &data, "mm.2.bias",              1, PROJ, 1, 1, 1, MMPROJ_GGUF_F32, 0.0f, 0);
    for (int i = 0; i < n_layer; i++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.weight", i);       gb_tensor(&hdr, &data, nm, 1, D, 1, 1, 1, MMPROJ_GGUF_F32, 1.0f, 0);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.bias", i);         gb_tensor(&hdr, &data, nm, 1, D, 1, 1, 1, MMPROJ_GGUF_F32, 0.0f, 0);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_qkv.weight", i);  gb_tensor(&hdr, &data, nm, 2, D, 3 * D, 1, 1, mt, 0.01f, 0);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_qkv.bias", i);    gb_tensor(&hdr, &data, nm, 1, 3 * D, 1, 1, 1, MMPROJ_GGUF_F32, 0.0f, 0);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.weight", i);  gb_tensor(&hdr, &data, nm, 2, D, D, 1, 1, mt, 0.01f, 0);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.bias", i);    gb_tensor(&hdr, &data, nm, 1, D, 1, 1, 1, MMPROJ_GGUF_F32, 0.0f, 0);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.weight", i);       gb_tensor(&hdr, &data, nm, 1, D, 1, 1, 1, MMPROJ_GGUF_F32, 1.0f, 0);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.bias", i);         gb_tensor(&hdr, &data, nm, 1, D, 1, 1, 1, MMPROJ_GGUF_F32, 0.0f, 0);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.weight", i);    gb_tensor(&hdr, &data, nm, 2, D, FF, 1, 1, mt, 0.01f, 0);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.bias", i);      gb_tensor(&hdr, &data, nm, 1, FF, 1, 1, 1, MMPROJ_GGUF_F32, 0.0f, 0);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.weight", i);  gb_tensor(&hdr, &data, nm, 2, FF, D, 1, 1, mt, 0.01f, 0);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.bias", i);    gb_tensor(&hdr, &data, nm, 1, D, 1, 1, 1, MMPROJ_GGUF_F32, 0.0f, 0);
    }
    gb_align(&hdr, 32);
    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    assert(fwrite(hdr.data, 1, hdr.len, fp) == hdr.len);
    assert(fwrite(data.data, 1, data.len, fp) == data.len);
    fclose(fp);
    free(hdr.data);
    free(data.data);
}

static void test_npu_dl_api_and_cache_key(void) {
    /* Public/internal API safety */
    int p1 = mmproj_npu_preinit();
    int p2 = mmproj_npu_preinit();
    assert((p1 == 0 || p1 == 1) && p1 == p2);
    int avail = mmproj_npu_available();
    assert(avail == 0 || avail == 1);

    mmproj_npu_destroy(NULL);

    int64_t bucket = -7;
    double c_ms = -1.0, r_ms = -2.0, i_ms = -3.0;
    size_t blob_bytes = 99;
    int hits = 11, misses = 22;
    mmproj_npu_last_stats(NULL, &bucket, &c_ms, &r_ms, &i_ms, &blob_bytes, &hits, &misses);
    assert(bucket == -7 && c_ms == -1.0 && r_ms == -2.0 && i_ms == -3.0 &&
           blob_bytes == 99 && hits == 11 && misses == 22);

    char err[256];
    mmproj_preproc pp;
    memset(&pp, 0, sizeof(pp));
    mmproj_img_emb emb;
    memset(&emb, 0, sizeof(emb));
    err[0] = '\0';
    assert(mmproj_npu_encode(NULL, &pp, &emb, err, sizeof(err)) != 0 && err[0] != '\0');

    /* Cache-key SHA256 determinism and sensitivity (feeds vision_npu_dl.c blob filename). */
    char p_base[] = "/tmp/test_vnpu_base_XXXXXX";
    char p_same[] = "/tmp/test_vnpu_same_XXXXXX";
    char p_wflip[] = "/tmp/test_vnpu_wflip_XXXXXX";
    char p_bf16[] = "/tmp/test_vnpu_bf16_XXXXXX";
    char p_1l[] = "/tmp/test_vnpu_1l_XXXXXX";
    int fd;
    fd = mkstemp(p_base);  assert(fd >= 0); close(fd);
    fd = mkstemp(p_same);  assert(fd >= 0); close(fd);
    fd = mkstemp(p_wflip); assert(fd >= 0); close(fd);
    fd = mkstemp(p_bf16);  assert(fd >= 0); close(fd);
    fd = mkstemp(p_1l);    assert(fd >= 0); close(fd);

    write_tiny_mmproj(p_base, 0, 0, 2);
    write_tiny_mmproj(p_same, 0, 0, 2);
    write_tiny_mmproj(p_wflip, 0, 1, 2);
    write_tiny_mmproj(p_bf16, 1, 0, 2);
    write_tiny_mmproj(p_1l, 0, 0, 1);

    mmproj_opts opts = mmproj_opts_default();
    opts.device = MMPROJ_DEV_CPU;
    opts.cache_dir = "/dev/null/impossible_npu_cache";
    opts.min_pixels = 64;
    opts.max_pixels = 65536;

    mmproj *m_base  = mmproj_load(p_base, &opts, err, sizeof(err));  assert(m_base != NULL);
    mmproj *m_same  = mmproj_load(p_same, &opts, err, sizeof(err));  assert(m_same != NULL);
    mmproj *m_wflip = mmproj_load(p_wflip, &opts, err, sizeof(err)); assert(m_wflip != NULL);
    mmproj *m_bf16  = mmproj_load(p_bf16, &opts, err, sizeof(err));  assert(m_bf16 != NULL);
    mmproj *m_1l    = mmproj_load(p_1l, &opts, err, sizeof(err));    assert(m_1l != NULL);

    const char *h_base = mmproj_sha256_hex(m_base);
    assert(strlen(h_base) == 64);
    assert(strcmp(h_base, mmproj_sha256_hex(m_same)) == 0);
    assert(strncmp(h_base, mmproj_sha256_hex(m_wflip), 16) != 0);
    assert(strncmp(h_base, mmproj_sha256_hex(m_bf16), 16) != 0);
    assert(strncmp(h_base, mmproj_sha256_hex(m_1l), 16) != 0);

    /* mmproj_npu_last_stats and mmproj_npu_encode on CPU-only mmproj */
    mmproj_npu_last_stats(m_base, &bucket, &c_ms, &r_ms, &i_ms, &blob_bytes, &hits, &misses);
    assert(bucket == -7 && hits == 11 && misses == 22);
    err[0] = '\0';
    assert(mmproj_npu_encode(m_base, &pp, &emb, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_npu_encode(m_base, NULL, &emb, err, sizeof(err)) != 0 && err[0] != '\0');
    assert(mmproj_npu_encode(m_base, &pp, NULL, err, sizeof(err)) != 0 && err[0] != '\0');

    /* Log stream setter works cleanly */
    FILE *tf = tmpfile();
    assert(tf != NULL);
    mmproj_set_log(m_base, tf);
    mmproj_set_log(m_base, NULL);
    fclose(tf);

    /* No-NPU clean failure & AUTO CPU fallback with impossible cache dir */
    if (!avail) {
        err[0] = '\0';
        assert(mmproj_npu_create("/dev/null/impossible_npu_cache", err, sizeof(err)) == NULL);
        assert(err[0] != '\0');

        mmproj_opts nopts = opts;
        nopts.device = MMPROJ_DEV_NPU;
        err[0] = '\0';
        assert(mmproj_load(p_base, &nopts, err, sizeof(err)) == NULL);
        assert(err[0] != '\0');

        mmproj_opts aopts = opts;
        aopts.device = MMPROJ_DEV_AUTO;
        aopts.cache_dir = "/dev/null/impossible_npu_cache";
        mmproj *m_auto = mmproj_load(p_base, &aopts, err, sizeof(err));
        assert(m_auto != NULL);
        assert(strcmp(mmproj_device_name(m_auto), "cpu") == 0);

        uint8_t rgb[16 * 16 * 3];
        for (size_t i = 0; i < sizeof(rgb); i++) rgb[i] = (uint8_t)((i * 29 + 7) & 0xffu);
        mmproj_img_emb out;
        assert(mmproj_encode_rgb(m_auto, rgb, 16, 16, &out, err, sizeof(err)) == 0);
        assert(strcmp(out.dev_used, "cpu") == 0 && out.n_tokens == 4 && out.n_embd == 12);
        for (int i = 0; i < out.n_tokens * out.n_embd; i++) assert(isfinite(out.data[i]));
        mmproj_img_emb_free(&out);
        mmproj_free(m_auto);
    }

    mmproj_free(m_1l);
    mmproj_free(m_bf16);
    mmproj_free(m_wflip);
    mmproj_free(m_same);
    mmproj_free(m_base);

    unlink(p_base);
    unlink(p_same);
    unlink(p_wflip);
    unlink(p_bf16);
    unlink(p_1l);
    printf("PASS: npu_dl_api_and_cache_key (preinit=%d avail=%d)\n", p1, avail);
}

int main(void) {
    test_ov_ir_all_buckets();
    test_ov_ir_errors();
    test_npu_dl_api_and_cache_key();
    return 0;
}
