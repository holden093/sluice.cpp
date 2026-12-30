// Fast synthetic .sluice v1 GPU end-to-end test (<2 s, no 16 GiB model files required).
// Builds a minimal valid 2-layer qwen4exp .sluice v1 file (layer 0 = DeltaNet + PLE, layer 1 = Attention + Indexer)
// exercising ALL FOUR XE2_* formats (XE2_Q8, XE2_Q4, XE2_Q3, XE2_Q2) including mixed-type routed experts
// (layer 0: XE2_Q2 gate + XE2_Q3 up + XE2_Q4 down; layer 1: XE2_Q8 gate + XE2_Q8 up + XE2_Q3 down),
// embedded hotlist, and payload_sha256 identity.
// Verifies:
//   1. Short prompt (n=5) + 4 greedy decode steps (few-member mv_experts + mixed Q2+Q3 fused mv + xe2_mvn).
//   2. Batch prefill (n=68 >= SK_MM_MIN_N, xe2_decode_weights + xe2_mm_pre + pack_stage + ew_quant_pack + mixed Q2+Q3 fused mm).
//   3. Rollback check (snapshot + rollback + re-decode bit-identical to fresh decode).
//   4. payload_sha256 identity check.
// Skips with exit 77 when no Level Zero GPU is available.
#include <algorithm>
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

static uint32_t rng_s = 0x12345678u;
static uint32_t xorshift() {
    uint32_t x = rng_s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_s = x;
    return x;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = ((int)((u >> 23) & 0xffu)) - 127 + 15;
    uint32_t mant = u & 0x007fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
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

static void fill_xe2_data(uint8_t *base, uint32_t dtype, uint32_t n_in, uint32_t n_rows, uint32_t n_exp, uint32_t estride) {
    const uint32_t subs = n_in / 32;
    const uint32_t rpb0 = (uint32_t)xe2_plane_row_bytes(dtype, 0, (int)n_in);
    const uint32_t rpb1 = (uint32_t)xe2_plane_row_bytes(dtype, 1, (int)n_in);
    const uint32_t rpb2 = (uint32_t)xe2_plane_row_bytes(dtype, 2, (int)n_in);
    const size_t o1 = (size_t)xe2_align_up((uint64_t)n_rows * rpb0, 64);
    const size_t o2 = o1 + (size_t)xe2_align_up((uint64_t)n_rows * rpb1, 64);
    for (uint32_t e = 0; e < n_exp; e++) {
        uint8_t *dst = base + (size_t)e * estride;
        for (uint32_t r = 0; r < n_rows; r++) {
            uint8_t *p0 = dst + (size_t)r * rpb0;
            uint8_t *p1 = dst + o1 + (size_t)r * rpb1;
            uint8_t *p2 = (dtype == T_XE2_Q3) ? (dst + o2 + (size_t)r * rpb2) : nullptr;
            for (uint32_t i = 0; i < rpb0; i++) {
                uint8_t b = (uint8_t)(xorshift() & 0xffu);
                if (dtype == T_XE2_Q8) b = (uint8_t)((int8_t)(b % 15) - 7);
                p0[i] = b;
            }
            if (r == 0 && rpb0 > 0) {
                if (dtype == T_XE2_Q8) {
                    p0[0] = 0x80u; // -128 (GSQ v2 full signed int8 min)
                    if (rpb0 > 1) p0[1] = 0x81u; // -127
                    if (rpb0 > 2) p0[2] = 0x7fu; // +127
                } else {
                    p0[0] = 0x00u; // u == 0 (Q4=-8, Q3=-4, Q2=-2)
                }
            }
            if (dtype == T_XE2_Q3) {
                for (uint32_t i = 0; i < rpb1; i++) p1[i] = (uint8_t)(xorshift() & 0xffu);
                if (r == 0 && rpb1 > 0) p1[0] = 0x00u; // hi bit == 0 so u == 0 (q == -4) for Q3
                for (uint32_t sb = 0; sb < subs; sb++) {
                    float sc = 0.02f + 0.005f * (float)(xorshift() % 7);
                    if (xorshift() & 1) sc = -sc;
                    uint16_t h = f32_to_f16(sc);
                    memcpy(p2 + sb * 2, &h, 2);
                }
            } else {
                for (uint32_t sb = 0; sb < subs; sb++) {
                    float sc = (dtype == T_XE2_Q8 ? 0.005f : 0.02f) + 0.002f * (float)(xorshift() % 7);
                    if (xorshift() & 1) sc = -sc;
                    if (dtype == T_XE2_Q8 && r == 0 && sb == 0) sc *= 0.03125f; // exact /32 keeps -128/+127 well-scaled (~0.02 vs ~0.035)
                    uint16_t h = f32_to_f16(sc);
                    memcpy(p1 + sb * 2, &h, 2);
                }
            }
        }
    }
}

static void fill_tensor(uint8_t *dst, const TensorSpec &ts) {
    if (gguf_is_xe2(ts.dtype)) {
        fill_xe2_data(dst, ts.dtype, (uint32_t)ts.ne[0], (uint32_t)ts.ne[1],
                      ts.ndims == 3 ? (uint32_t)ts.ne[2] : 1u, ts.estride);
        return;
    }
    const size_t n = (size_t)ts.ne[0] * ts.ne[1] * ts.ne[2] * ts.ne[3];
    if (ts.dtype == T_F32) {
        float *fp = reinterpret_cast<float *>(dst);
        const bool is_norm = ts.name.find("norm") != std::string::npos;
        const bool is_a = ts.name.find("ssm_a") != std::string::npos;
        for (size_t i = 0; i < n; i++) {
            float v = ((float)(int)(xorshift() % 2001 - 1000)) * 0.001f;
            if (is_norm) v = 1.0f + 0.1f * v;
            else if (is_a) v = -0.1f - 0.05f * fabsf(v);
            else v *= 0.25f;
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

static std::string write_synth_sluice(const char *path, uint8_t sha_flip) {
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
        add(p + "hc_attn_down_inject.weight", il == 0 ? T_XE2_Q8 : T_XE2_Q3, 2, HCD, R + HC);
        add(p + "hc_ffn_down_inject.weight", il == 0 ? T_XE2_Q4 : T_XE2_Q2, 2, HCD, R + HC);
        add(p + "hc_attn_up.weight", il == 0 ? T_XE2_Q3 : T_XE2_Q8, 2, R, HCD);
        add(p + "hc_ffn_up.weight", il == 0 ? T_XE2_Q2 : T_XE2_Q4, 2, R, HCD);
        add(p + "ffn_gate_inp.weight", T_F32, 2, E, NE);
        add(p + "ffn_gate_inp_shexp.weight", T_F32, 1, E);
        // Layer 0: mixed XE2_Q2 gate + XE2_Q3 up + XE2_Q4 down; Layer 1: same-type XE2_Q8 gate/up + XE2_Q3 down
        add(p + "ffn_gate_exps.weight", il == 0 ? T_XE2_Q2 : T_XE2_Q8, 3, E, FF, NE);
        add(p + "ffn_up_exps.weight", il == 0 ? T_XE2_Q3 : T_XE2_Q8, 3, E, FF, NE);
        add(p + "ffn_down_exps.weight", il == 0 ? T_XE2_Q4 : T_XE2_Q3, 3, FF, E, NE);
        add(p + "ffn_gate_shexp.weight", il == 0 ? T_XE2_Q3 : T_XE2_Q8, 2, E, FF);
        add(p + "ffn_up_shexp.weight", il == 0 ? T_XE2_Q2 : T_XE2_Q8, 2, E, FF);
        add(p + "ffn_down_shexp.weight", il == 0 ? T_XE2_Q4 : T_XE2_Q3, 2, FF, E);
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
            add(p + "attn_v.weight", T_XE2_Q3, 2, E, KD);
            add(p + "attn_output.weight", T_XE2_Q2, 2, QD, E);
            add(p + "attn_q_norm.weight", T_F32, 1, HD);
            add(p + "attn_k_norm.weight", T_F32, 1, HD);
            add(p + "indexer.q_proj.weight", T_BF16, 2, E, IDXH * IDXD);
            add(p + "indexer.k_proj.weight", T_BF16, 2, E, IDXD);
            add(p + "indexer.q_norm.weight", T_F32, 1, IDXD);
            add(p + "indexer.k_norm.weight", T_F32, 1, IDXD);
        }
    }

    // Build JSON metadata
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
                uint64_t sz = xe2_align_up(ts.pb[0], 64) + xe2_align_up(ts.pb[1], 64);
                if (ts.dtype == T_XE2_Q3) sz += xe2_align_up(ts.pb[2], 64);
                off += sz;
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
    for (int i = 0; i < 32; i++) buf[64 + i] = (uint8_t)((0x20 + i) ^ (i == 0 ? sha_flip : 0));
    for (int i = 0; i < 32; i++) buf[96 + i] = (uint8_t)(0xa0 + i);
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
    return path;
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

static int argmax(const float *a, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (a[i] > a[best]) best = i;
    return best;
}

} // namespace

int main() {
    if (!sy_available()) {
        printf("no Level Zero GPU (%s): skipped\n", sy_error());
        return 77;
    }
    char path_a[] = "/tmp/sluice_e2e_a_XXXXXX.sluice";
    char path_b[] = "/tmp/sluice_e2e_b_XXXXXX.sluice";
    int fda = mkstemps(path_a, 7), fdb = mkstemps(path_b, 7);
    if (fda < 0 || fdb < 0) die_errno("mkstemps");
    close(fda); close(fdb);

    rng_s = 0x12345678u;
    write_synth_sluice(path_a, 0x00);
    rng_s = 0x12345678u;
    write_synth_sluice(path_b, 0x01);

    int ok = 1;
    gguf *ga = gguf_open(path_a);
    gguf *gb = gguf_open(path_b);
    // 4. Identity reflects payload_sha256
    if (gguf_identity(ga) == gguf_identity(gb)) {
        fprintf(stderr, "FAIL: payload_sha256 flip did not change gguf_identity\n");
        ok = 0;
    }
    gguf_close(gb);

    gguf *gc = gguf_open(path_a);
    model_params pc = {};
    pc.n_ctx = 256;
    pc.n_ubatch = 128;
    pc.expert_cache_bytes = (size_t)64 << 20;
    pc.n_threads = 4;
    pc.gpu = 0;
    model_params pg = pc;
    pg.gpu = 1;
    model *mc = model_load(path_a, gc, &pc);
    model *mg = model_load(path_a, ga, &pg);
    if (!mg->gpu) {
        fprintf(stderr, "FAIL: GPU backend not initialized\n");
        ok = 0;
    }
    const int V = model_n_vocab(mc);
    std::vector<float> lc(V), lg(V);

    // 1. Default GPU path (incl. GPU PLE + sparse attention past token 11): greedy tokens match CPU
    {
        const int prompt[5] = {2, 9, 16, 23, 30};
        model_reset(mc); model_reset(mg);
        model_decode(mc, prompt, 5, lc.data());
        model_decode(mg, prompt, 5, lg.data());
        double r = rel_diff(lc.data(), lg.data(), V);
        int tc = argmax(lc.data(), V), tg = argmax(lg.data(), V);
        fprintf(stderr, "e2e short prompt n=5 (default): rel=%.3e top=%d/%d  %s\n", r, tc, tg, (r <= 5e-2 && tc == tg) ? "ok" : "FAIL");
        ok &= (r <= 5e-2 && tc == tg);
        int tok = tc;
        for (int s = 0; s < 4; s++) {
            model_decode(mc, &tok, 1, lc.data());
            model_decode(mg, &tok, 1, lg.data());
            r = rel_diff(lc.data(), lg.data(), V);
            tc = argmax(lc.data(), V); tg = argmax(lg.data(), V);
            fprintf(stderr, "e2e decode step %d (default):   rel=%.3e top=%d/%d  %s\n", s, r, tc, tg, (r <= 5e-2 && tc == tg) ? "ok" : "FAIL");
            ok &= (r <= 5e-2 && tc == tg);
            tok = tc;
        }
    }

    // 2. Batch prefill n=68 (default GPU path: xe2_decode_weights, xe2_mm_pre, pack_stage, ew_quant_pack, mixed Q2+Q3 fused mm, sparse attn)
    {
        std::vector<int> prompt(68);
        for (int i = 0; i < 68; i++) prompt[i] = 2 + ((i * 7 + 3) % (V - 2));
        model_reset(mc); model_reset(mg);
        model_decode(mc, prompt.data(), 68, lc.data());
        model_decode(mg, prompt.data(), 68, lg.data());
        double r = rel_diff(lc.data(), lg.data(), V);
        int tc = argmax(lc.data(), V), tg = argmax(lg.data(), V);
        fprintf(stderr, "e2e batch n=68 (default):       rel=%.3e top=%d/%d  %s\n", r, tc, tg, (r <= 5e-2 && tc == tg) ? "ok" : "FAIL");
        ok &= (r <= 5e-2 && tc == tg);
    }

    // 3. Strict <= 1e-5 kernel parity on n=1,2,5,12,68 with SLUICE_PLE_CPU=1 (isolates XE2 kernels from BF16 PLE rounding)
    {
        setenv("SLUICE_PLE_CPU", "1", 1);
        for (int nn : {1, 2, 5, 12, 68}) {
            std::vector<int> prompt(nn);
            for (int i = 0; i < nn; i++) prompt[i] = 2 + ((i * 7 + 3) % (V - 2));
            model_reset(mc); model_reset(mg);
            model_decode(mc, prompt.data(), nn, lc.data());
            model_decode(mg, prompt.data(), nn, lg.data());
            double r = rel_diff(lc.data(), lg.data(), V);
            int tc = argmax(lc.data(), V), tg = argmax(lg.data(), V);
            fprintf(stderr, "e2e strict n=%2d (PLE_CPU=1):    rel=%.3e top=%d/%d  %s\n", nn, r, tc, tg, (r <= 1e-5 && tc == tg) ? "ok" : "FAIL");
            ok &= (r <= 1e-5 && tc == tg);
        }
        unsetenv("SLUICE_PLE_CPU");
    }

    // 4. Rollback check on GPU: decode with keep snapshots, rollback, re-decode bit-identical to fresh decode
    {
        const int prompt[5] = {3, 9, 15, 29, 41};
        const int tail[3] = {7, 13, 19};
        std::vector<float> l_fresh(V), l_rb(V);
        model_reset(mg);
        model_decode(mg, prompt, 5, lg.data());
        model_decode(mg, tail, 1, lg.data());
        model_decode(mg, tail + 1, 1, l_fresh.data());

        model_reset(mg);
        model_decode(mg, prompt, 5, lg.data());
        model_decode_rows(mg, tail, 3, 1, 2);
        model_rollback(mg, 2);
        model_decode(mg, tail + 1, 1, l_rb.data());
        const int diff = memcmp(l_fresh.data(), l_rb.data(), (size_t)V * 4) != 0;
        fprintf(stderr, "e2e rollback bit-exact: diff=%d  %s\n", diff, diff ? "FAIL" : "ok");
        ok &= (diff == 0);
    }

    model_free(mg);
    model_free(mc);
    gguf_close(ga);
    gguf_close(gc);
    unlink(path_a);
    unlink(path_b);
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
