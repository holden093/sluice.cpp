// End-to-end NemoChonk GPU backend test (src/sycl/gpu_nemochonk.inc) against the CPU path.
// Linked with tests/sycl_cpu_dev_gpu.cpp so the real gpu_sycl.cpp runs on the OpenCL CPU device
// in JIT builds (or Level Zero GPU when present).
// Usage:
//   test_sycl_nc_fwd                (model-free sanity check -> PASS)
//   test_sycl_nc_fwd <nc_tiny_dir>  (full parity checks: bf16, iq, iq+mxfp4 mtp, short/sparse/rollback/speculative)
extern "C" {
#include "gguf.h"
#include "model.h"
#include "util.h"
}

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int argmax_f(const float *x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best]) best = i;
    return best;
}

static double cosine_f(const float *a, const float *b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 1.0;
}

static float max_abs_f(const float *a, const float *b, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; i++) {
        const float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

struct Opened {
    gguf *g = nullptr;
    model *m = nullptr;
    ~Opened() {
        if (m) model_free(m);
        if (g) gguf_close(g);
    }
};

static Opened open_nc(const std::string &path, const std::string &draft, int gpu, int n_ctx, int n_ubatch, int draft_max) {
    Opened o;
    o.g = gguf_open(path.c_str());
    model_params p = {};
    p.n_ctx = n_ctx;
    p.n_ubatch = n_ubatch;
    p.n_threads = 2;
    p.expert_cache_bytes = (size_t)256 << 20;
    p.mtp = !draft.empty();
    p.draft_max = draft_max;
    p.draft_model = draft.empty() ? nullptr : draft.c_str();
    p.gpu = gpu;
    p.fixed_cache = 1;
    o.m = model_load(path.c_str(), o.g, &p);
    return o;
}

static void check_fwd_parity(const std::string &dir, const std::string &name, const int *prompt, int n_prompt, int n_gen,
                             double min_cos, bool req_argmax_match) {
    const std::string path = dir + "/" + name;
    Opened oc = open_nc(path, "", 0, 64, 32, 0);
    Opened og = open_nc(path, "", 1, 64, 32, 0);
    model *mc = oc.m, *mg = og.m;
    const int V = model_n_vocab(mc);
    std::vector<float> lc(V), lg(V);

    model_decode_rows(mc, prompt, n_prompt, 1, 0);
    model_row_logits(mc, 0, lc.data());
    model_decode_rows(mg, prompt, n_prompt, 1, 0);
    model_row_logits(mg, 0, lg.data());

    double worst_cos = cosine_f(lc.data(), lg.data(), V);
    int matches = argmax_f(lc.data(), V) == argmax_f(lg.data(), V) ? 1 : 0;
    int total = 1;
    printf("      [%-26s step 0] cos=%.6f argmax=%d/%d\n", name.c_str(), worst_cos, argmax_f(lc.data(), V), argmax_f(lg.data(), V));
    for (int g = 0; g < n_gen; g++) {
        const int next = argmax_f(lc.data(), V);
        model_decode_rows(mc, &next, 1, 1, 0);
        model_row_logits(mc, 0, lc.data());
        model_decode_rows(mg, &next, 1, 1, 0);
        model_row_logits(mg, 0, lg.data());
        const double c = cosine_f(lc.data(), lg.data(), V);
        if (c < worst_cos) worst_cos = c;
        if (argmax_f(lc.data(), V) == argmax_f(lg.data(), V)) matches++;
        total++;
        printf("      [%-26s step %d] cos=%.6f argmax=%d/%d\n", name.c_str(), g + 1, c, argmax_f(lc.data(), V), argmax_f(lg.data(), V));
    }
    printf("PASS? [%-28s n=%2d+%d] min_cos=%.6f argmax=%d/%d\n", name.c_str(), n_prompt, n_gen, worst_cos, matches, total);
    if (worst_cos < min_cos || (req_argmax_match && matches != total)) {
        fprintf(stderr, "FAIL [%s n=%d]: worst_cos=%.6f < %.6f or argmax %d/%d\n",
                name.c_str(), n_prompt, worst_cos, min_cos, matches, total);
        exit(1);
    }

    // Rollback bit-equality check on GPU (decode 4 tokens with keep=4, rollback 2, compare with fresh decode of first 2)
    int rb_toks[4] = {10, 20, 30, 40};
    const int chk = 55;
    std::vector<float> ref_lg(V), got_lg(V);
    model_reset(mg);
    model_decode_rows(mg, prompt, n_prompt, 1, 0);
    model_decode_rows(mg, rb_toks, 2, 1, 0);
    model_decode_rows(mg, &chk, 1, 1, 0);
    model_row_logits(mg, 0, ref_lg.data());

    model_reset(mg);
    model_decode_rows(mg, prompt, n_prompt, 1, 0);
    model_decode_rows(mg, rb_toks, 4, 1, 4);
    model_rollback(mg, 2);
    model_decode_rows(mg, &chk, 1, 1, 0);
    model_row_logits(mg, 0, got_lg.data());
    const float rb_err = max_abs_f(ref_lg.data(), got_lg.data(), V);
    if (rb_err != 0.0f) {
        fprintf(stderr, "FAIL [%s rollback n=%d]: max_abs=%g != 0\n", name.c_str(), n_prompt, rb_err);
        exit(1);
    }
    printf("PASS  [%-28s rollback] bit-exact\n", name.c_str());
}

static void check_mtp_and_spec(const std::string &dir, const int *prompt, int n_prompt, const char *label) {
    const std::string path = dir + "/nc_tiny-iq.gguf";
    const std::string dpath = dir + "/nc_tiny-mtp-mxfp4.gguf";
    Opened oc = open_nc(path, dpath, 0, 64, 32, 3);
    Opened og = open_nc(path, dpath, 1, 64, 32, 3);
    model *mc = oc.m, *mg = og.m;
    const int V = model_n_vocab(mc);
    const int H = model_h_width(mc);
    std::vector<float> lc(V), lg(V), hc(H), hg(H);

    // 1. Verify GPU MTP parity vs CPU MTP on identical prompt + h_in
    model_decode(mc, prompt, n_prompt, lc.data());
    model_decode(mg, prompt, n_prompt, lg.data());
    double min_lcos = cosine_f(lc.data(), lg.data(), V);
    int tok = argmax_f(lc.data(), V);
    for (int step = 0; step < 4; step++) {
        const float *h_in = model_mtp_pending_h(mc);
        model_mtp_step(mc, tok, h_in, lc.data(), hc.data());
        model_mtp_step(mg, tok, h_in, lg.data(), hg.data());
        const double lcos = cosine_f(lc.data(), lg.data(), V);
        const double hcos = cosine_f(hc.data(), hg.data(), H);
        if (lcos < min_lcos) min_lcos = lcos;
        printf("      [mtp %-6s step %d] logits_cos=%.6f h_cos=%.6f argmax=%d/%d\n",
               label, step, lcos, hcos, argmax_f(lc.data(), V), argmax_f(lg.data(), V));
        const double mtp_min = !strcmp(label, "sparse") ? 0.90 : 0.999;
        if (lcos < mtp_min || hcos < mtp_min) {
            fprintf(stderr, "FAIL [mtp %s step %d]: lcos=%.6f hcos=%.6f (min %.3f)\n", label, step, lcos, hcos, mtp_min);
            exit(1);
        }
        tok = argmax_f(lc.data(), V);
    }
    printf("PASS  [mtp+mxfp4 %-18s] min_logits_cos=%.6f\n", label, min_lcos);

    // 2. Speculative decoding depth = 1, 2, 3 on GPU must match undrafted GPU decode bit-for-bit
    Opened o0 = open_nc(path, "", 1, 64, 32, 0);
    model *m0 = o0.m;
    std::vector<float> base((size_t)4 * (size_t)V);
    model_decode_rows(m0, prompt, n_prompt, n_prompt, 0);
    model_row_logits(m0, n_prompt - 1, base.data());
    int cur = argmax_f(base.data(), V);
    for (int g = 1; g < 4; g++) {
        model_decode_rows(m0, &cur, 1, 1, 0);
        model_row_logits(m0, 0, base.data() + (size_t)g * (size_t)V);
        cur = argmax_f(base.data() + (size_t)g * (size_t)V, V);
    }

    // Verify step 0 CPU-vs-GPU parity matches regardless of output row count (n_output=1 GPU vs n_output=n CPU logits)
    Opened o_dbg = open_nc(path, "", 1, 64, 32, 0);
    model_decode_rows(o_dbg.m, prompt, n_prompt, 1, 0);
    std::vector<float> l1(V);
    model_row_logits(o_dbg.m, 0, l1.data());
    printf("      [spec %-6s n_out=n vs 1] cos=%.7f max_abs=%.3e\n", label, cosine_f(base.data(), l1.data(), V), max_abs_f(base.data(), l1.data(), V));

    for (int depth = 1; depth <= 3; depth++) {
        model_reset(mg);
        std::vector<float> got(V);
        model_decode(mg, prompt, n_prompt, got.data());
        if (memcmp(got.data(), base.data(), (size_t)V * 4) != 0) {
            fprintf(stderr, "FAIL [spec %s depth=%d step 0]\n", label, depth);
            exit(1);
        }
        int last = argmax_f(got.data(), V);
        int g = 1;
        while (g < 4) {
            int drafted[3];
            std::vector<float> dlog((size_t)3 * (size_t)V);
            int k = 0;
            const float *hp = model_mtp_pending_h(mg);
            std::vector<float> hbuf(H);
            int dtok = last;
            while (k < depth && g + k < 4) {
                model_mtp_step(mg, dtok, k == 0 ? hp : hbuf.data(), dlog.data() + (size_t)k * (size_t)V, hbuf.data());
                drafted[k] = argmax_f(dlog.data() + (size_t)k * (size_t)V, V);
                dtok = drafted[k];
                k++;
            }
            model_mtp_rewind(mg);
            int vtoks[4] = {last};
            for (int i = 0; i < k; i++) vtoks[i + 1] = drafted[i];
            const int vn = k + 1;
            model_decode_rows(mg, vtoks, vn, vn, vn);
            int acc = 0;
            std::vector<float> vlog((size_t)vn * (size_t)V);
            for (int i = 0; i < vn; i++) model_row_logits(mg, i, vlog.data() + (size_t)i * (size_t)V);
            while (acc < k && argmax_f(vlog.data() + (size_t)acc * (size_t)V, V) == drafted[acc]) acc++;
            const int keep = acc + 1;
            std::vector<float> hrows((size_t)(keep + 1) * (size_t)H);
            memcpy(hrows.data(), model_mtp_pending_h(mg), (size_t)H * 4);
            for (int i = 0; i < keep; i++) memcpy(hrows.data() + (size_t)(i + 1) * (size_t)H, model_row_h(mg, i), (size_t)H * 4);
            if (vn > keep) model_rollback(mg, vn - keep);
            for (int i = 0; i < keep && g + i < 4; i++) {
                if (memcmp(vlog.data() + (size_t)i * (size_t)V, base.data() + (size_t)(g + i) * (size_t)V, (size_t)V * 4) != 0) {
                    const float err = max_abs_f(vlog.data() + (size_t)i * (size_t)V, base.data() + (size_t)(g + i) * (size_t)V, V);
                    fprintf(stderr, "FAIL [spec %s depth=%d g=%d]: max_abs=%g != 0\n", label, depth, g + i, err);
                    exit(1);
                }
            }
            model_mtp_catchup(mg, vtoks, hrows.data(), keep, hrows.data() + (size_t)keep * (size_t)H);
            last = argmax_f(vlog.data() + (size_t)acc * (size_t)V, V);
            g += keep;
        }
        printf("PASS  [spec %-6s depth=%d        ] bit-exact vs undrafted GPU\n", label, depth);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        puts("sycl_nc_fwd (model-free): PASS");
        return 0;
    }
    const std::string dir = argv[1];
    const int p_short[7] = {1, 42, 7, 13, 99, 5, 18};
    const int p_sparse[24] = {1, 42, 7, 13, 99, 5, 18, 22, 31, 44, 61, 3, 17, 29, 88, 12, 6, 51, 73, 19, 8, 90, 27, 14};

    check_fwd_parity(dir, "nc_tiny-bf16.gguf", p_short, 7, 4, 0.9999, true);
    check_fwd_parity(dir, "nc_tiny-bf16.gguf", p_sparse, 24, 4, 0.9999, true);
    check_fwd_parity(dir, "nc_tiny-iq.gguf", p_short, 7, 4, 0.999, false);
    check_fwd_parity(dir, "nc_tiny-iq.gguf", p_sparse, 24, 4, 0.95, false);
    check_mtp_and_spec(dir, p_short, 7, "short");
    check_mtp_and_spec(dir, p_sparse, 24, "sparse");

    puts("sycl_nc_fwd: PASS");
    return 0;
}
