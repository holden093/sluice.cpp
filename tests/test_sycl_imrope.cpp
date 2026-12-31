// Model-free CPU-vs-GPU SYCL parity test for Qwen4 IMRoPE and model_decode_rows_emb.
// Guards q4_forward rope_pos advancement with mrope_pos3 (and kv_rope_pos3 + ext_emb injection).
// Builds a minimal synthetic 2-layer qwen4exp .sluice v1 file with non-zero rope.dimension_sections.
// Skips with exit 77 when no Level Zero GPU is available.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" {
#include "gguf.h"
#include "model.h"
#include "model_impl.h"
#include "sluice_fmt.h"
#include "util.h"
}
#include "sycl/sycl_mem.h"

namespace {

static uint32_t rng_s = 0x51a9d3c7u;
static uint32_t xorshift() {
    uint32_t x = rng_s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_s = x;
    return x;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = ((int)((u >> 23) & 0xffu)) - 127 + 15;
    uint32_t mant = u & 0x007fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static void wr_u32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static void wr_u64(uint8_t *p, uint64_t v) { memcpy(p, &v, 8); }

struct TensorSpec {
    std::string name;
    uint32_t dtype;
    uint32_t ndims;
    uint64_t ne[4];
    uint64_t p0;
    uint32_t pb[3];
    uint32_t estride;
};

static void fill_xe2(uint8_t *base, uint32_t dtype, uint32_t n_in, uint32_t n_rows, uint32_t n_exp, uint32_t estride) {
    const uint32_t subs = n_in / 32;
    const uint32_t rpb0 = (uint32_t)xe2_plane_row_bytes(dtype, 0, (int)n_in);
    const uint32_t rpb1 = (uint32_t)xe2_plane_row_bytes(dtype, 1, (int)n_in);
    const size_t o1 = (size_t)xe2_align_up((uint64_t)n_rows * rpb0, 64);
    for (uint32_t e = 0; e < n_exp; e++) {
        uint8_t *dst = base + (size_t)e * estride;
        for (uint32_t r = 0; r < n_rows; r++) {
            uint8_t *p0 = dst + (size_t)r * rpb0;
            uint8_t *p1 = dst + o1 + (size_t)r * rpb1;
            for (uint32_t i = 0; i < rpb0; i++) {
                uint8_t b = (uint8_t)(xorshift() & 0xffu);
                if (dtype == T_XE2_Q8) b = (uint8_t)((int8_t)(b % 15) - 7);
                p0[i] = b;
            }
            for (uint32_t sb = 0; sb < subs; sb++) {
                float sc = (dtype == T_XE2_Q8 ? 0.005f : 0.02f) + 0.002f * (float)(xorshift() % 7);
                if (xorshift() & 1) sc = -sc;
                uint16_t h = f32_to_f16(sc);
                memcpy(p1 + sb * 2, &h, 2);
            }
        }
    }
}

static void fill_tensor(uint8_t *dst, const TensorSpec &ts) {
    if (gguf_is_xe2(ts.dtype)) {
        fill_xe2(dst, ts.dtype, (uint32_t)ts.ne[0], (uint32_t)ts.ne[1],
                 ts.ndims == 3 ? (uint32_t)ts.ne[2] : 1u, ts.estride);
        return;
    }
    const size_t n = (size_t)ts.ne[0] * ts.ne[1] * ts.ne[2] * ts.ne[3];
    if (ts.dtype == T_F32) {
        float *fp = reinterpret_cast<float *>(dst);
        const bool is_norm = ts.name.find("norm") != std::string::npos;
        const bool is_a = ts.name.find("ssm_a") != std::string::npos;
        const bool is_gate_inp = ts.name.find("ffn_gate_inp.weight") != std::string::npos;
        const uint64_t n_in = ts.ne[0];
        for (size_t i = 0; i < n; i++) {
            float v = ((float)(int)(xorshift() % 2001 - 1000)) * 0.001f;
            if (is_norm) v = 1.0f + 0.1f * v;
            else if (is_a) v = -0.1f - 0.05f * fabsf(v);
            else if (is_gate_inp) {
                /* Distinct expert-specific feature bias so top-8/16 routing never sits on an fp32 tie. */
                const uint64_t e = i / n_in;
                const uint64_t d = i % n_in;
                v = (d == e) ? (1.5f + 0.25f * (float)e) : (0.05f * v);
            } else v *= 0.25f;
            fp[i] = v;
        }
    } else if (ts.dtype == T_BF16) {
        uint16_t *hp = reinterpret_cast<uint16_t *>(dst);
        for (size_t i = 0; i < n; i++) {
            float v = ((float)(int)(xorshift() % 2001 - 1000)) * 0.0001f;
            hp[i] = f32_to_bf16(v);
        }
    }
}

static void write_synth_sluice(const char *path) {
    const int E = 512, HC = 4, HCD = HC * E, R = 64, FF = 64, NE = 16;
    const int H = 8, HK = 1, HD = 256, QD = H * HD, KD = HK * HD;
    const int S = 128, G = 1, VH = 2, INNER = VH * S, KCONV = 4, CONV = 2 * G * S + INNER;
    const int IDXH = 4, IDXD = 128, PLEROW = 64, PLECONV = 4, V = 64;

    std::vector<TensorSpec> specs;
    auto add = [&](const std::string &name, uint32_t dt, uint32_t nd, uint64_t n0, uint64_t n1 = 1, uint64_t n2 = 1) {
        TensorSpec ts = {};
        ts.name = name; ts.dtype = dt; ts.ndims = nd;
        ts.ne[0] = n0; ts.ne[1] = n1; ts.ne[2] = n2; ts.ne[3] = 1;
        if (gguf_is_xe2(dt)) {
            ts.pb[0] = (uint32_t)(n1 * xe2_plane_row_bytes(dt, 0, (int)n0));
            ts.pb[1] = (uint32_t)(n1 * xe2_plane_row_bytes(dt, 1, (int)n0));
            ts.pb[2] = (uint32_t)(n1 * xe2_plane_row_bytes(dt, 2, (int)n0));
            ts.estride = (nd == 3) ? xe2_expert_stride(dt, (int)n0, (int)n1, 4096) : 0u;
        } else {
            size_t es = (dt == T_F32) ? 4 : 2;
            ts.pb[0] = (uint32_t)(n1 * n0 * es);
        }
        specs.push_back(ts);
    };

    add("token_embd.weight", T_XE2_Q8, 2, E, V);
    add("output.weight", T_XE2_Q4, 2, E, V);
    add("output_hc_norm.weight", T_F32, 1, HCD);
    add("output_hc_down.weight", T_BF16, 2, HCD, R);
    add("output_hc_up.weight", T_BF16, 2, R, HCD);
    add("per_layer_token_embd.weight", T_BF16, 2, PLEROW, V);

    for (int il = 0; il < 2; il++) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add(p + "hc_attn_norm.weight", T_F32, 1, HCD);
        add(p + "hc_ffn_norm.weight", T_F32, 1, HCD);
        add(p + "hc_attn_down_inject.weight", T_XE2_Q8, 2, HCD, R + HC);
        add(p + "hc_ffn_down_inject.weight", T_XE2_Q4, 2, HCD, R + HC);
        add(p + "hc_attn_up.weight", T_XE2_Q8, 2, R, HCD);
        add(p + "hc_ffn_up.weight", T_XE2_Q4, 2, R, HCD);
        add(p + "ffn_gate_inp.weight", T_F32, 2, E, NE);
        add(p + "ffn_gate_inp_shexp.weight", T_F32, 1, E);
        add(p + "ffn_gate_exps.weight", T_XE2_Q8, 3, E, FF, NE);
        add(p + "ffn_up_exps.weight", T_XE2_Q8, 3, E, FF, NE);
        add(p + "ffn_down_exps.weight", T_XE2_Q4, 3, FF, E, NE);
        add(p + "ffn_gate_shexp.weight", T_XE2_Q8, 2, E, FF);
        add(p + "ffn_up_shexp.weight", T_XE2_Q8, 2, E, FF);
        add(p + "ffn_down_shexp.weight", T_XE2_Q4, 2, FF, E);
        if (il == 0) {
            add(p + "attn_qkv_gate.weight", T_XE2_Q8, 2, E, CONV + INNER);
            add(p + "ssm_beta_alpha.weight", T_BF16, 2, E, 2 * VH);
            add(p + "ssm_conv1d.weight", T_F32, 2, KCONV, CONV);
            add(p + "ssm_dt.bias", T_F32, 1, VH);
            add(p + "ssm_a", T_F32, 1, VH);
            add(p + "ssm_norm.weight", T_F32, 1, S);
            add(p + "ssm_out.weight", T_XE2_Q4, 2, INNER, E);
            add(p + "ple_key.weight", T_BF16, 2, PLEROW, HCD);
            add(p + "ple_value.weight", T_BF16, 2, PLEROW, E);
            add(p + "ple_conv1d.weight", T_BF16, 2, PLECONV, HCD);
            add(p + "ple_norm_key.weight", T_F32, 1, HCD);
            add(p + "ple_norm_query.weight", T_F32, 1, HCD);
            add(p + "ple_norm_conv.weight", T_F32, 1, HCD);
        } else {
            add(p + "attn_q.weight", T_XE2_Q8, 2, E, 2 * QD);
            add(p + "attn_k.weight", T_XE2_Q4, 2, E, KD);
            add(p + "attn_v.weight", T_XE2_Q4, 2, E, KD);
            add(p + "attn_output.weight", T_XE2_Q8, 2, QD, E);
            add(p + "attn_q_norm.weight", T_F32, 1, HD);
            add(p + "attn_k_norm.weight", T_F32, 1, HD);
            add(p + "indexer.q_proj.weight", T_BF16, 2, E, IDXH * IDXD);
            add(p + "indexer.k_proj.weight", T_BF16, 2, E, IDXD);
            add(p + "indexer.q_norm.weight", T_F32, 1, IDXD);
            add(p + "indexer.k_norm.weight", T_F32, 1, IDXD);
        }
    }

    std::string vocab = "[";
    for (int i = 0; i < V; i++) {
        if (i) vocab += ",";
        if (i == 0) vocab += "\"<bos>\"";
        else if (i == 1) vocab += "\"<|im_end|>\"";
        else vocab += "\"t" + std::to_string(i) + "\"";
    }
    vocab += "]";
    const std::string meta =
        "{\"arch\":{\"architecture\":\"qwen4exp\",\"block_count\":2,\"nextn_predict_layers\":0,"
        "\"embedding_length\":512,\"expert_count\":16,\"expert_feed_forward_length\":64,\"expert_used_count\":8,"
        "\"attention.head_count\":8,\"attention.head_count_kv\":1,\"attention.key_length\":256,"
        "\"ssm.state_size\":128,\"ssm.group_count\":1,\"ssm.time_step_rank\":2,\"ssm.conv_kernel\":4,\"ssm.inner_size\":256,"
        "\"attention.layer_norm_rms_epsilon\":0.000001,\"rope.freq_base\":10000000.0,\"rope.dimension_count\":64,"
        "\"rope.dimension_sections\":[11,11,10,0],"
        "\"full_attention_interval\":2,\"hyper_connection.count\":4,\"hyper_connection.low_rank\":64,"
        "\"attention.indexer.head_count\":4,\"attention.indexer.key_length\":128,\"attention.indexer.top_k\":8,"
        "\"attention.compress_ratios\":[0,4],\"attention.recurrent_layers\":[1,0],"
        "\"ple.layers\":[0],\"ple.ngram_size\":2,\"ple.heads_per_ngram\":1,\"ple.conv_kernel\":4,"
        "\"ple.eos_token_id\":0,\"embedding_length_per_layer_input\":64,"
        "\"ple.layer_multipliers\":[1,2],\"ple.head_offsets\":[0],\"ple.head_vocab_sizes\":[64]},"
        "\"tokenizer\":{\"pretok\":\"qwen4\",\"bos_token_id\":0,\"eos_token_id\":1,"
        "\"vocab\":" + vocab + ",\"merges\":[],\"special_token_ids\":[0,1]},"
        "\"hotlist\":{\"top_k\":2,\"layers\":[{\"layer\":0,\"top_experts\":[0,1],\"top_counts\":[10,5]},"
        "{\"layer\":1,\"top_experts\":[2,3],\"top_counts\":[10,5]}]}}";

    uint64_t off = 0;
    for (auto &ts : specs) {
        if (ts.ndims == 3) {
            off = xe2_align_up(off, 4096);
            ts.p0 = off;
            off += (uint64_t)ts.ne[2] * ts.estride;
        } else {
            off = xe2_align_up(off, 64);
            ts.p0 = off;
            if (gguf_is_xe2(ts.dtype)) {
                off += xe2_align_up(ts.pb[0], 64) + xe2_align_up(ts.pb[1], 64);
            } else {
                off += ts.pb[0];
            }
        }
    }

    const size_t toc_off = (size_t)xe2_align_up(128 + meta.size(), 64);
    const size_t toc_len = specs.size() * 128;
    const size_t payload_off = (size_t)xe2_align_up(toc_off + toc_len, 4096);
    const size_t total = payload_off + (size_t)off;

    std::vector<uint8_t> buf(total, 0);
    memcpy(buf.data(), "SLCE", 4);
    wr_u32(buf.data() + 4, 1);
    wr_u32(buf.data() + 8, SLCE_FLAG_EXPERT_4K_ALIGN);
    wr_u32(buf.data() + 12, 128);
    wr_u64(buf.data() + 16, 128);
    wr_u64(buf.data() + 24, meta.size());
    wr_u64(buf.data() + 32, toc_off);
    wr_u64(buf.data() + 40, toc_len);
    wr_u64(buf.data() + 48, payload_off);
    wr_u64(buf.data() + 56, specs.size());
    for (int i = 0; i < 32; i++) buf[64 + i] = (uint8_t)(0x30 + i);
    for (int i = 0; i < 32; i++) buf[96 + i] = (uint8_t)(0xb0 + i);
    memcpy(buf.data() + 128, meta.data(), meta.size());

    for (size_t i = 0; i < specs.size(); i++) {
        const auto &ts = specs[i];
        uint8_t *e = buf.data() + toc_off + i * 128;
        strncpy((char *)e, ts.name.c_str(), 63);
        wr_u32(e + 64, ts.dtype);
        wr_u32(e + 68, ts.ndims);
        for (int k = 0; k < 4; k++) wr_u64(e + 72 + 8 * k, ts.ne[k]);
        wr_u64(e + 104, ts.p0);
        wr_u32(e + 112, ts.pb[0]);
        wr_u32(e + 116, ts.pb[1]);
        wr_u32(e + 120, ts.pb[2]);
        wr_u32(e + 124, ts.estride);
        fill_tensor(buf.data() + payload_off + ts.p0, ts);
    }

    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) die_errno("create %s", path);
    size_t pos = 0;
    while (pos < buf.size()) {
        ssize_t w = write(fd, buf.data() + pos, buf.size() - pos);
        if (w <= 0) die_errno("write %s", path);
        pos += (size_t)w;
    }
    close(fd);
}

static double rel_diff(const float *a, const float *b, int n) {
    double ma = 0.0, md = 0.0;
    for (int i = 0; i < n; i++) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        ma = std::max(ma, (double)fabsf(a[i]));
        md = std::max(md, (double)fabsf(a[i] - b[i]));
    }
    return ma > 0.0 ? md / ma : md;
}

} // namespace

int main() {
    if (!sy_available()) {
        printf("no Level Zero GPU (%s): skipped\n", sy_error());
        return 77;
    }
    char path[] = "/tmp/sluice_imrope_XXXXXX.sluice";
    int fd = mkstemps(path, 7);
    if (fd < 0) die_errno("mkstemps");
    close(fd);

    rng_s = 0x51a9d3c7u;
    write_synth_sluice(path);
    setenv("SLUICE_PLE_CPU", "1", 1);

    gguf *gc = gguf_open(path);
    gguf *gg = gguf_open(path);
    model_params pc = {};
    pc.n_ctx = 128;
    pc.n_ubatch = 64;
    pc.expert_cache_bytes = (size_t)64 << 20;
    pc.n_threads = 4;
    pc.gpu = 0;
    model_params pg = pc;
    pg.gpu = 1;
    model *mc = model_load(path, gc, &pc);
    model *mg = model_load(path, gg, &pg);
    assert(mc != nullptr && mg != nullptr && mg->gpu != nullptr);

    const int D = model_n_embd(mc);
    const int V = model_n_vocab(mc);
    const int img_tok = 40;
    const int prefix[3] = { 2, 5, 9 };
    const int img_ids[6] = { img_tok, img_tok, img_tok, img_tok, img_tok, img_tok };
    const int tail[2] = { 7, 11 };

    std::vector<float> emb((size_t)6 * (size_t)D);
    for (size_t i = 0; i < emb.size(); i++) emb[i] = 0.25f * sinf((float)i * 0.13f);
    model_ext_emb ext = {};
    ext.data = emb.data();
    ext.n_rows = 6;
    ext.row_offset = 0;
    ext.img_tok = img_tok;

    std::vector<float> lc(V), lg(V), lc_lin(V);
    int ok = 1;

    /* Case A: max(mrope_pos3) + 1 = 6 < pos0 + n = 9, followed by text tail */
    const int pos3_grid[6 * 3] = {
        3, 3, 3,  3, 3, 4,  3, 3, 5,
        3, 4, 3,  3, 4, 4,  3, 4, 5,
    };
    model_reset(mc);
    model_decode(mc, prefix, 3, lc_lin.data());
    model_decode_rows_emb(mc, img_ids, &ext, nullptr, 6, 1, 0);
    model_row_logits(mc, 0, lc_lin.data());

    model_reset(mc); model_reset(mg);
    model_decode(mc, prefix, 3, lc.data());
    model_decode(mg, prefix, 3, lg.data());
    model_decode_rows_emb(mc, img_ids, &ext, pos3_grid, 6, 1, 0);
    model_decode_rows_emb(mg, img_ids, &ext, pos3_grid, 6, 1, 0);
    model_row_logits(mc, 0, lc.data());
    model_row_logits(mg, 0, lg.data());
    double r_grid = rel_diff(lc.data(), lg.data(), V);
    double r_lin = rel_diff(lc.data(), lc_lin.data(), V);
    int kv_ok = (memcmp(mc->kv_rope_pos3, mg->kv_rope_pos3, (size_t)9 * 3 * sizeof(int)) == 0);
    fprintf(stderr, "imrope grid: rp=%d/%d (exp 6) rel=%.3e diff_lin=%.3e kv_ok=%d\n",
            model_rope_pos(mc), model_rope_pos(mg), r_grid, r_lin, kv_ok);
    ok &= (model_rope_pos(mc) == 6 && model_rope_pos(mg) == 6 && r_grid <= 1e-4 && r_lin > 1e-4 && kv_ok);

    model_decode(mc, tail, 2, lc.data());
    model_decode(mg, tail, 2, lg.data());
    double r_tail = rel_diff(lc.data(), lg.data(), V);
    int tail_kv_ok = (memcmp(mc->kv_rope_pos3, mg->kv_rope_pos3, (size_t)11 * 3 * sizeof(int)) == 0);
    for (int i = 0; i < 2; i++) {
        tail_kv_ok &= (mc->kv_rope_pos3[(9 + i) * 3 + 0] == 6 + i &&
                       mc->kv_rope_pos3[(9 + i) * 3 + 1] == 6 + i &&
                       mc->kv_rope_pos3[(9 + i) * 3 + 2] == 6 + i);
    }
    fprintf(stderr, "imrope tail: rp=%d/%d (exp 8) rel=%.3e kv_ok=%d\n",
            model_rope_pos(mc), model_rope_pos(mg), r_tail, tail_kv_ok);
    ok &= (model_rope_pos(mc) == 8 && model_rope_pos(mg) == 8 && r_tail <= 1e-4 && tail_kv_ok);

    /* Case B: max(mrope_pos3) + 1 > pos0 + n across all three axes */
    const int axis_cases[3][4 * 3] = {
        { 20, 2, 3,   4, 5, 6,   1, 2, 3,   5, 5, 5 },
        { 2, 27, 3,   4, 5, 6,   1, 2, 3,   5, 5, 5 },
        { 2, 3, 33,   4, 5, 6,   1, 2, 3,   5, 5, 5 },
    };
    const int expected_rp[3] = { 21, 28, 34 };
    for (int ax = 0; ax < 3; ax++) {
        model_reset(mc); model_reset(mg);
        model_decode_rows_emb(mc, img_ids, &ext, axis_cases[ax], 4, 1, 0);
        model_decode_rows_emb(mg, img_ids, &ext, axis_cases[ax], 4, 1, 0);
        model_row_logits(mc, 0, lc.data());
        model_row_logits(mg, 0, lg.data());
        double r = rel_diff(lc.data(), lg.data(), V);
        fprintf(stderr, "imrope axis %d: rp=%d/%d (exp %d) rel=%.3e\n",
                ax, model_rope_pos(mc), model_rope_pos(mg), expected_rp[ax], r);
        ok &= (model_rope_pos(mc) == expected_rp[ax] &&
               model_rope_pos(mg) == expected_rp[ax] && r <= 1e-4);
    }

    unsetenv("SLUICE_PLE_CPU");
    model_free(mg);
    model_free(mc);
    gguf_close(gg);
    gguf_close(gc);
    unlink(path);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
