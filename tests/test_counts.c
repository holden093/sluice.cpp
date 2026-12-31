// The CPU path runs on the model's own counts (experts used per token, experts per layer, query heads per KV head), and the GPU backend refuses a model
// outside the counts it is built for. No model file: the test writes small random qwen4exp GGUFs (BF16 matrices) into a work directory.
//   1. attention ratios: a model with H query heads sharing HK KV heads gives, bit for bit, the logits of the same model with H KV heads whose
//      K/V weights repeat those of the HK (ratios 12 and 10, so the last slice of eight query heads is a partial one; decodes of one token take the
//      split-scan path, longer ones the per-token path).
//   2. experts used: a one-layer model (attention output and shared expert zeroed) with n_expert experts of which 3 or 5 are used per token gives
//      the expert ids and logits of a straightforward double-precision computation (softmax, top-k, renormalized weights, SiLU experts, residual,
//      output norm), up to the noise of the 8-bit activations.
//   3. the GPU refusal: model_load with gpu = 1 dies, naming the count, for each count the GPU backend is not built for.
// Usage: test_counts WORKDIR
#define _GNU_SOURCE
#include "model.h"
#include "arch.h"
#include "util.h"

#include <assert.h>
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "synth_gguf.h"

// ---- running the engine --------------------------------------------------------------------------------------------------------------------

static model *load(const char *path, int gpu, gguf **gp) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)64 << 20, .n_threads = 2, .gpu = gpu};
    model *m = model_load(path, g, &p);
    if (gp) *gp = g;
    return m;
}

// Logits after decoding the tokens in batches of the given sizes, [vocab]
static float *run_logits(model *m, const int *tok, const int *batches, int nb) {
    float *lg = xaligned((size_t)model_n_vocab(m) * 4);
    int at = 0;
    for (int i = 0; i < nb; i++) {
        model_decode(m, tok + at, batches[i], lg);
        at += batches[i];
    }
    return lg;
}

// 1. attention ratios
static void test_ratio(const char *dir, int H, int HK) {
    char pa[512], pb[512];
    snprintf(pa, sizeof pa, "%s/ratio_a.gguf", dir);
    snprintf(pb, sizeof pb, "%s/ratio_b.gguf", dir);
    cfg a = {.n_layer = 2, .n_expert = 6, .n_used = 3, .H = H, .HK = HK, .Dh = 32, .salt = 7, .vocab = 64, .D = 64, .F = 32, .Fs = 32};
    cfg b = a;
    b.HK = H;        // every query head has its own KV head
    b.kv_from = HK;  // ... whose weights are those of KV head h / (H / HK)
    write_model(pa, &a);
    write_model(pb, &b);
    int tok[51];
    for (int i = 0; i < 51; i++) tok[i] = (i * 7 + 5) % 64;
    // a prompt of 48 tokens (three batches: the per-token scan path, scans past the first half of the 64-cell context), then single tokens (the split
    // scan path in A, the per-token path in B)
    const int batches[6] = {16, 16, 16, 1, 1, 1};
    gguf *ga = NULL, *gb = NULL;
    model *ma = load(pa, 0, &ga);
    model *mb = load(pb, 0, &gb);
    float *la = run_logits(ma, tok, batches, 6);
    float *lb = run_logits(mb, tok, batches, 6);
    int nan = 0;
    for (int i = 0; i < model_n_vocab(ma); i++) nan += !isfinite(la[i]);
    assert(!nan);
    if (memcmp(la, lb, (size_t)model_n_vocab(ma) * 4)) {
        double worst = 0;
        for (int i = 0; i < model_n_vocab(ma); i++) worst = fmax(worst, fabs((double)la[i] - (double)lb[i]));
        fprintf(stderr, "ratio %d/%d: logits differ from the repeated-KV model (max diff %g)\n", H, HK, worst);
        exit(1);
    }
    printf("ratio %d query heads / %d KV head(s): bit-identical to %d KV heads with repeated weights\n", H, HK, H);
    model_free(ma);
    gguf_close(ga);
    model_free(mb);
    gguf_close(gb);
    free(la);
    free(lb);
    free_ref(&a);
    free_ref(&b);
}

// 2. experts used
static float rms_ref(int n, const double *x, const float *w, double eps, double *y) {
    double s = 0;
    for (int i = 0; i < n; i++) s += x[i] * x[i];
    const double sc = 1.0 / sqrt(s / n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * sc * w[i];
    return 0;
}

// The reference for one token of a one-layer model: its expert ids (the engine's last layer runs the last row only, so these are the ids it dumps)
// and the logits. Dies when the engine's ids or logits differ.
// With got_ids NULL it only tells whether the router separates the token's experts well enough (returns 1), without running the engine.
static int check_token(const cfg *c, int used, int token, const int *got_ids, const float *got_logits, const char *what) {
    const int D = c->D, F = c->F, V = c->vocab, E = c->n_expert;
    assert(D > 0);
    double *h = malloc((size_t)D * 8), *x = malloc((size_t)D * 8), *acc = malloc((size_t)D * 8), *pr = malloc((size_t)E * 8), *raw = malloc((size_t)E * 8), *hid = malloc((size_t)F * 8);
    for (int i = 0; i < D; i++) h[i] = c->emb[(size_t)token * (size_t)D + (size_t)i];
    rms_ref(D, h, c->post_norm, 1e-6, x); // attention, PLE, and HC projections are zero: sigmoid(0) = 0.5, inject = 2 * sigmoid(0) = 1.0
    for (int i = 0; i < D; i++) x[i] *= 0.5;
    double mx = -1e30, sum = 0;
    for (int e = 0; e < E; e++) {
        double s = 0;
        for (int i = 0; i < D; i++) s += (double)c->gate_inp[(size_t)e * (size_t)D + (size_t)i] * x[i];
        pr[e] = raw[e] = s;
        if (s > mx) mx = s;
    }
    for (int e = 0; e < E; e++) { pr[e] = exp(pr[e] - mx); sum += pr[e]; }
    for (int e = 0; e < E; e++) pr[e] /= sum;
    int top[16];
    double tw = 0;
    for (int k = 0; k < used; k++) {
        int best = -1;
        for (int e = 0; e < E; e++) {
            int taken = 0;
            for (int j = 0; j < k; j++) taken |= top[j] == e;
            if (!taken && (best < 0 || pr[e] > pr[best])) best = e;
        }
        top[k] = best;
        tw += pr[best];
    }
    // the router logits must separate the used experts from the rest by more than the noise of the 8-bit input, or the reference ids prove nothing
    for (int e = 0; e < E; e++) {
        int in = 0;
        for (int k = 0; k < used; k++) in |= top[k] == e;
        if (!in && raw[top[used - 1]] - raw[e] < 0.3) {
            if (!got_ids) {
                free(h); free(x); free(acc); free(pr); free(raw); free(hid);
                return 0;
            }
            fprintf(stderr, "%s: token %d: expert %d is too close to the used ones for the test data\n", what, token, e);
            exit(1);
        }
    }
    if (!got_ids) {
        free(h); free(x); free(acc); free(pr); free(raw); free(hid);
        return 1;
    }
    for (int k = 0; k < used; k++)
        if (got_ids[k] != top[k]) {
            fprintf(stderr, "%s: token %d slot %d: engine routed to %d, reference %d\n", what, token, k, got_ids[k], top[k]);
            exit(1);
        }
    if (tw < 6.103515625e-5) tw = 6.103515625e-5;
    for (int i = 0; i < D; i++) acc[i] = h[i];
    for (int k = 0; k < used; k++) {
        const int e = top[k];
        for (int r = 0; r < F; r++) {
            double g = 0, u = 0;
            for (int i = 0; i < D; i++) {
                g += (double)c->gate_e[((size_t)e * (size_t)F + (size_t)r) * (size_t)D + (size_t)i] * x[i];
                u += (double)c->up_e[((size_t)e * (size_t)F + (size_t)r) * (size_t)D + (size_t)i] * x[i];
            }
            hid[r] = g / (1.0 + exp(-g)) * u;
        }
        for (int r = 0; r < D; r++) {
            double d = 0;
            for (int i = 0; i < F; i++) d += (double)c->down_e[((size_t)e * (size_t)D + (size_t)r) * (size_t)F + (size_t)i] * hid[i];
            acc[r] += pr[e] / tw * d;
        }
    }
    double *y = malloc((size_t)D * 8), worst = 0, peak = 0;
    rms_ref(D, acc, c->out_norm, 1e-6, y);
    for (int i = 0; i < D; i++) y[i] *= 0.5;
    for (int v = 0; v < V; v++) {
        double s = 0;
        for (int i = 0; i < D; i++) s += (double)c->output[(size_t)v * (size_t)D + (size_t)i] * y[i];
        worst = fmax(worst, fabs(s - (double)got_logits[v]));
        peak = fmax(peak, fabs(s));
    }
    if (getenv("COUNTS_VERBOSE")) fprintf(stderr, "%s token %d: max diff %g of peak %g\n", what, token, worst, peak);
    if (!(worst < 0.03 * peak)) {
        fprintf(stderr, "%s: token %d: logits differ from the reference (max diff %g of peak %g)\n", what, token, worst, peak);
        exit(1);
    }
    free(h); free(x); free(acc); free(pr); free(raw); free(hid); free(y);
    return 1;
}

// Decodes tokens with the expert dump on and returns the ids of the row the last layer computed (used of them) in got
static void decode_ids(model *m, const char *idsf, const int *tok, int n, int used, int *got, float *lg) {
    FILE *ids = fopen(idsf, "wb");
    assert(ids);
    model_set_debug(m, NULL, ids);
    model_decode(m, tok, n, lg);
    model_set_debug(m, NULL, NULL);
    fclose(ids);
    ids = fopen(idsf, "rb");
    assert(ids && fread(got, sizeof(int), (size_t)used, ids) == (size_t)used);
    char extra;
    assert(fread(&extra, 1, 1, ids) == 0); // one layer, one row
    fclose(ids);
}

static void test_experts(const char *dir, int E, int used, int with_key, int salt) {
    char path[512], idsf[512], what[96];
    snprintf(path, sizeof path, "%s/experts.gguf", dir);
    snprintf(idsf, sizeof idsf, "%s/ids.bin", dir);
    snprintf(what, sizeof what, "experts %d of %d%s", used, E, with_key ? "" : " (default count, no key)");
    cfg c = {.n_layer = 1, .n_expert = E, .n_used = with_key ? used : -1, .H = 12, .HK = 1, .Dh = 32, .zero_out = 1, .salt = salt, .vocab = 64, .D = 64, .F = 32, .Fs = 32};
    write_model(path, &c);
    enum { N = 5 };
    int tok[N];
    for (int t = 0, n = 0; n < N; t++) { // the first tokens whose experts the router separates from the others
        assert(t < c.vocab);
        if (check_token(&c, used, t, NULL, NULL, what)) tok[n++] = t;
    }
    int got[16];
    float *lg = xaligned((size_t)c.vocab * 4);
    gguf *g = NULL;
    model *m = load(path, 0, &g);
    for (int t = 0; t < N; t++) { // one token at a time
        decode_ids(m, idsf, tok + t, 1, used, got, lg);
        check_token(&c, used, tok[t], got, lg, what);
    }
    model_reset(m);
    decode_ids(m, idsf, tok, N, used, got, lg); // the same tokens as one batch: the last row is the one the last layer computes
    check_token(&c, used, tok[N - 1], got, lg, what);
    printf("%s: expert ids and logits equal the double-precision reference (%d single decodes and one batch of %d)\n", what, N, N);
    model_free(m);
    gguf_close(g);
    free(lg);
    free_ref(&c);
}

// 3. the GPU refusal, in a child (model_load dies)
static void check_gpu_refusal(const char *dir, const char *name, cfg c, const char *want) {
    char path[512];
    snprintf(path, sizeof path, "%s/fit.gguf", dir);
    write_model(path, &c);
    int fds[2];
    assert(pipe(fds) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        // a fresh process: a fork of one that has initialized the GPU runtime is not safe to exit
        close(fds[0]);
        dup2(fds[1], 2);
        execl("/proc/self/exe", "test_counts", "--gpu-child", path, (char *)NULL);
        _exit(127);
    }
    close(fds[1]);
    char out[1024];
    size_t n = 0;
    ssize_t r;
    while ((r = read(fds[0], out + n, sizeof out - 1 - n)) > 0) n += (size_t)r;
    out[n] = 0;
    close(fds[0]);
    int st;
    assert(waitpid(pid, &st, 0) == pid);
#ifndef SLUICE_SYCL
    // A CPU-only build has no GPU backend to protect: the model loads and runs on the CPU whatever the GPU flag says.
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0 || strstr(out, "cannot run this model")) {
        fprintf(stderr, "CPU-only build, GPU flag, '%s': wanted a normal load, got status %d: %s\n", name, st, out);
        exit(1);
    }
    printf("CPU-only build: '%s' loads with the GPU flag set (no GPU fit check)\n", name);
    free_ref(&c);
    return;
#endif
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 1 || !strstr(out, "the GPU backend cannot run this model") || !strstr(out, want) || !strstr(out, "use --cpu")) {
        fprintf(stderr, "GPU refusal '%s': wanted exit 1 and a message with '%s', got status %d: %s\n", name, want, st, out);
        exit(1);
    }
    printf("GPU refusal '%s': %s", name, strstr(out, "the GPU"));
    free_ref(&c);
}

// 4. a bad rotary dimension count (odd, or above the head size) is refused at load, whatever the backend, in a child
static void check_rot_refusal(const char *dir, int n_rot) {
    char path[512];
    snprintf(path, sizeof path, "%s/rot.gguf", dir);
    cfg c = {.n_layer = 1, .n_expert = 8, .n_used = 3, .H = 8, .HK = 1, .Dh = 32, .salt = 3, .vocab = 64, .D = 64, .F = 32, .Fs = 32, .n_rot = n_rot};
    write_model(path, &c);
    int fds[2];
    assert(pipe(fds) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], 2);
        execl("/proc/self/exe", "test_counts", "--cpu-child", path, (char *)NULL);
        _exit(127);
    }
    close(fds[1]);
    char out[1024];
    size_t n = 0;
    ssize_t r;
    while ((r = read(fds[0], out + n, sizeof out - 1 - n)) > 0) n += (size_t)r;
    out[n] = 0;
    close(fds[0]);
    int st;
    assert(waitpid(pid, &st, 0) == pid);
    char want[128];
    snprintf(want, sizeof want, "the rotary dimension count is %d, it must be even and at most the head size 32", n_rot);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 1 || !strstr(out, want)) {
        fprintf(stderr, "rotary dimension count %d: wanted exit 1 and '%s', got status %d: %s\n", n_rot, want, st, out);
        exit(1);
    }
    printf("rotary dimension count %d refused at load: %s", n_rot, strstr(out, "the rotary"));
    free_ref(&c);
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--cpu-child")) {
        gguf *g = NULL;
        model *m = load(argv[2], 0, &g);
        model_free(m);
        gguf_close(g);
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "--gpu-child")) {
        gguf *g = NULL;
        model *m = load(argv[2], 1, &g);
        model_free(m);
        gguf_close(g);
        return 0;
    }
    if (argc != 2) die("usage: test_counts WORKDIR");
    mkdir(argv[1], 0777);
    test_ratio(argv[1], 12, 1);
    test_ratio(argv[1], 20, 2);
    test_experts(argv[1], 6, 3, 1, 11);
    test_experts(argv[1], 10, 5, 1, 21);
    test_experts(argv[1], 12, 8, 0, 31); // no expert_used_count key: the architecture's default of 8
    cfg base = {.n_layer = 1, .n_expert = 8, .n_used = 8, .H = 8, .HK = 1, .Dh = 256, .salt = 3, .vocab = 64, .D = 64, .F = 32, .Fs = 32};
    cfg c = base;
    c.n_expert = 6; c.n_used = 3; c.Dh = 32;
    check_gpu_refusal(argv[1], "3 experts used", c, "routes 3 experts per token");
    c = base; c.n_expert = 300; c.Dh = 32;
    check_gpu_refusal(argv[1], "300 experts", c, "300 experts per layer");
    c = base; c.H = 12; c.Dh = 32;
    check_gpu_refusal(argv[1], "12 query heads per KV head", c, "12 query heads per KV head");
    c = base; c.Dh = 32;
    check_gpu_refusal(argv[1], "head size 32", c, "head size is 32");
    c = base; c.n_expert = 12; c.n_used = 9; c.Dh = 32; // more than 8 used: the count differs upward
    check_gpu_refusal(argv[1], "9 experts used", c, "routes 9 experts per token");
    c = base; c.H = 4; c.Dh = 32; // fewer than 8 query heads per KV head
    check_gpu_refusal(argv[1], "4 query heads per KV head", c, "4 query heads per KV head");
    // the expert width must be a multiple of 64 (qwen4exp shares the same width for the shared expert)
    c = base; c.interval = 1; c.D = 512; c.F = 48; c.Fs = 48; c.n_expert = 8; c.n_used = 8;
    check_gpu_refusal(argv[1], "expert width 48", c, "expert width 48 is not a multiple of 64");
    check_rot_refusal(argv[1], 15);
    check_rot_refusal(argv[1], 64);
    puts("counts: PASS");
    return 0;
}
