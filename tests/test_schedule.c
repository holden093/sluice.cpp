// The layer schedule (src/arch.h): construction and validation without a model, and a forward pass that follows a schedule that is not the plain layer
// order, on small random GGUFs written by the test (tests/synth_gguf.h).
//   1. qwen4exp's schedule: 40 layers, one visit each, every 4th layer full attention, state slot = layer, pass 0.
//   2. malformed schedules are refused with a reason.
//   3. a model whose schedule permutes its layers (and so their kinds) gives, bit for bit, the logits of a model whose layers are the same weights stored in
//      the schedule's order with the plain order; and the permutation is not the identity (the logits differ from the same file run in plain order).
//   4. a layer visited twice on one state slot (recurrent or full attention) is refused at load, whatever its pass numbers: the visits would share one state,
//      which no decode computes correctly. On slots of their own it runs (tests/test_state.c).
//   5. the GPU backend refuses a schedule that is not the plain order (a SYCL build only).
// Usage: test_schedule WORKDIR
#define _GNU_SOURCE
#include "arch.h"
#include "model.h"
#include "synth_gguf.h"

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

// ---- 1, 2 ----------------------------------------------------------------------------------------------------------------------------------

static void test_qwen4exp_schedule(void) {
    arch_params p = {.attn_every = 4};
    for (int i = 0; i < 40; i++) p.q4.is_attn[i] = ((i + 1) % 4 == 0);
    arch_step s[ARCH_MAX_STEPS];
    char err[256];
    int n = arch_schedule(&arch_qwen4exp, &p, 40, s, err, sizeof err);
    assert(n == 40);
    int attn = 0;
    for (int i = 0; i < n; i++) {
        assert(s[i].physical == i && s[i].slot == i && s[i].pass == 0 && s[i].prev_bank == -1);
        assert(s[i].kind == ((i + 1) % 4 ? ARCH_KIND_GDN : ARCH_KIND_ATTN));
        attn += s[i].kind == ARCH_KIND_ATTN;
    }
    assert(attn == 10);
    for (int i = 0; i < 3; i++) p.q4.is_attn[i] = 1; // every layer full attention
    assert(arch_schedule(&arch_qwen4exp, &p, 3, s, err, sizeof err) == 3 && s[0].kind == ARCH_KIND_ATTN && s[2].kind == ARCH_KIND_ATTN);
    assert(arch_schedule(&arch_qwen4exp, &p, ARCH_MAX_STEPS + 1, s, err, sizeof err) < 0);
    puts("schedule: qwen4exp builds 40 visits, 10 of them full attention, identity order and slots");
}

static void expect_refused(const char *what, const arch_step *s, int n, int n_layer, const char *want) {
    char err[256] = "";
    if (arch_schedule_check(s, n, n_layer, err, sizeof err) || !strstr(err, want)) {
        fprintf(stderr, "schedule '%s': wanted a refusal containing '%s', got '%s'\n", what, want, err);
        exit(1);
    }
}

static void test_validation(void) {
    char err[256];
    arch_step ok[3] = {{0, ARCH_KIND_GDN, 0, 0, -1}, {1, ARCH_KIND_ATTN, 1, 0, -1}, {2, ARCH_KIND_GDN, 2, 0, -1}};
    assert(arch_schedule_check(ok, 3, 3, err, sizeof err));
    arch_step b[3];
    memcpy(b, ok, sizeof b);
    expect_refused("no entries", b, 0, 3, "0 entries");
    expect_refused("too many entries", b, ARCH_MAX_STEPS + 1, 3, "entries");
    b[1].physical = 3;
    expect_refused("layer out of range", b, 3, 3, "visits layer 3");
    memcpy(b, ok, sizeof b);
    b[1].physical = -1;
    expect_refused("negative layer", b, 3, 3, "visits layer -1");
    memcpy(b, ok, sizeof b);
    expect_refused("a layer never visited", b, 2, 3, "never visits layer 2");
    memcpy(b, ok, sizeof b);
    b[0].kind = ARCH_KIND_COUNT;
    expect_refused("unknown kind", b, 3, 3, "unknown layer kind");
    memcpy(b, ok, sizeof b);
    b[1].slot = 0;
    expect_refused("two layers share a slot", b, 3, 3, "share state slot");
    memcpy(b, ok, sizeof b);
    b[0].slot = -1;
    expect_refused("negative slot", b, 3, 3, "state slot -1");
    memcpy(b, ok, sizeof b);
    b[1].pass = 1;
    expect_refused("a first visit that is not pass 0", b, 3, 3, "expected pass 0");
    memcpy(b, ok, sizeof b);
    b[1].prev_bank = 0;
    expect_refused("pass 0 with a previous bank", b, 3, 3, "continues from entry");
    memcpy(b, ok, sizeof b);
    b[2].prev_bank = 7;
    expect_refused("previous bank out of range", b, 3, 3, "continues from entry 7");
    // A state slot holds one visit's state: a layer visited again needs a slot of its own, and is refused on a shared one, whatever the kind and pass numbers.
    const char *twice = "visits layer 1 twice with one state slot";
    arch_step r[3] = {{0, ARCH_KIND_GDN, 0, 0, -1}, {1, ARCH_KIND_ATTN, 1, 0, -1}, {1, ARCH_KIND_ATTN, 1, 1, 1}};
    expect_refused("a full-attention layer visited twice on one slot", r, 3, 2, twice);
    r[1].kind = r[2].kind = ARCH_KIND_GDN;
    expect_refused("a recurrent layer visited twice on one slot", r, 3, 2, twice);
    r[2].pass = 0;
    r[2].prev_bank = -1;
    expect_refused("a layer visited twice on one slot, both as pass 0", r, 3, 2, twice);
    arch_step back[3] = {{0, ARCH_KIND_ATTN, 0, 0, -1}, {1, ARCH_KIND_ATTN, 1, 0, -1}, {0, ARCH_KIND_ATTN, 0, 1, 0}};
    expect_refused("layers 0, 1, 0 on one slot", back, 3, 2, "visits layer 0 twice with one state slot");
    // ... and accepted on a slot of its own, for either kind
    arch_step own[3] = {{0, ARCH_KIND_GDN, 0, 0, -1}, {1, ARCH_KIND_ATTN, 1, 0, -1}, {1, ARCH_KIND_ATTN, 2, 1, 1}};
    assert(arch_schedule_check(own, 3, 2, err, sizeof err));
    own[1].kind = own[2].kind = ARCH_KIND_GDN;
    assert(arch_schedule_check(own, 3, 2, err, sizeof err));
    own[2].kind = ARCH_KIND_ATTN;
    expect_refused("a layer visited as two kinds", own, 3, 2, "with a different kind");
    own[2].kind = ARCH_KIND_GDN;
    own[2].pass = 0;
    own[2].prev_bank = -1;
    expect_refused("a second visit numbered pass 0", own, 3, 2, "expected pass 1");
    arch_step share[3] = {{0, ARCH_KIND_GDN, 0, 0, -1}, {1, ARCH_KIND_GDN, 1, 0, -1}, {0, ARCH_KIND_GDN, 1, 1, 0}};
    expect_refused("a second visit on another layer's slot", share, 3, 2, "layers 1 and 0 share state slot 1");
    puts("schedule: 15 malformed schedules refused, layers visited twice refused on a shared slot and accepted on slots of their own");
}

// ---- 3, 4, 5 -------------------------------------------------------------------------------------------------------------------------------

// A descriptor like qwen4exp's with a schedule the test sets: sched_n entries in sched
static arch_step sched[ARCH_MAX_STEPS];
static int sched_n;
static int build_test_schedule(const arch_desc *d, const arch_params *p, int n_layer, arch_step *out, char *err, size_t errsz) {
    (void)d; (void)p; (void)n_layer; (void)err; (void)errsz;
    memcpy(out, sched, (size_t)sched_n * sizeof *sched);
    return sched_n;
}
static arch_desc test_arch;

static void set_schedule(const int *physical, const int *kind, const int *pass, int n) {
    for (int i = 0; i < n; i++) {
        int first = i;
        for (int j = 0; j < i; j++) if (physical[j] == physical[i]) { first = j; break; }
        sched[i] = (arch_step){.physical = physical[i], .kind = kind[i], .slot = physical[i], .pass = pass[i], .prev_bank = pass[i] ? first : -1};
    }
    sched_n = n;
}

static model *load_with(const char *path, const arch_desc *a, gguf **gp) {
    gguf *g = gguf_open(path);
    model_params p = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)64 << 20, .n_threads = 2, .arch_override = a};
    model *m = model_load(path, g, &p);
    if (gp) *gp = g;
    return m;
}

static float *decode_all(model *m, const int *tok, const int *batches, int nb) {
    float *lg = xaligned((size_t)model_n_vocab(m) * 4);
    int at = 0;
    for (int i = 0; i < nb; i++) {
        model_decode(m, tok + at, batches[i], lg);
        at += batches[i];
    }
    return lg;
}

static void same_bits(const char *what, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++)
        if (!isfinite(a[i]) || memcmp(&a[i], &b[i], 4)) {
            fprintf(stderr, "%s: logit %d is %.9g, expected %.9g\n", what, i, (double)a[i], (double)b[i]);
            exit(1);
        }
}

static void test_permutation(const char *dir) {
    char pa[512], pb[512];
    snprintf(pa, sizeof pa, "%s/sched_a.gguf", dir);
    snprintf(pb, sizeof pb, "%s/sched_b.gguf", dir);
    // File A: layers 0..3 are GDN, full attention, GDN, full attention (the plain rule). Layer 0 stays at position 0 (PLE layer);
    // the schedule visits them as 0, 3, 2, 1 (Wait: swap 1 and 2 so kinds change: 0, 2, 1, 3 -> GDN, GDN, ATTN, ATTN).
    cfg a = {.n_layer = 4, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = 5, .vocab = 64, .D = 64, .F = 32, .Fs = 32};
    write_model(pa, &a);
    // File B stores those weights in the visiting order, kinds GDN, GDN, attention, attention, and is run in plain order.
    cfg b = a;
    b.emb = b.post_norm = b.out_norm = b.gate_inp = b.gate_e = b.up_e = b.down_e = b.output = NULL;
    b.has_kinds = 1;
    b.has_src = 1;
    const int perm[4] = {0, 2, 1, 3}, kinds_b[4] = {ARCH_KIND_GDN, ARCH_KIND_GDN, ARCH_KIND_ATTN, ARCH_KIND_ATTN};
    for (int i = 0; i < 4; i++) { b.src[i] = perm[i]; b.kinds[i] = kinds_b[i]; }
    write_model(pb, &b);

    test_arch = arch_qwen4exp;
    test_arch.build_schedule = build_test_schedule;
    int tok[12];
    for (int i = 0; i < 12; i++) tok[i] = (i * 5 + 3) % 64;
    const int batches[4] = {6, 4, 1, 1}; // a prompt, a second prompt batch on its state, single tokens
    const int pass0[4] = {0, 0, 0, 0}, kinds_a[4] = {ARCH_KIND_GDN, ARCH_KIND_ATTN, ARCH_KIND_GDN, ARCH_KIND_ATTN};

    gguf *ga = NULL, *gb = NULL, *gp = NULL;
    set_schedule(perm, kinds_b, pass0, 4); // A, permuted
    model *ma = load_with(pa, &test_arch, &ga);
    float *la = decode_all(ma, tok, batches, 4);
    int plain[4] = {0, 1, 2, 3};
    set_schedule(plain, kinds_b, pass0, 4); // B, in its own order
    model *mb = load_with(pb, &test_arch, &gb);
    float *lb = decode_all(mb, tok, batches, 4);
    same_bits("permuted schedule against the same weights stored in that order", la, lb, model_n_vocab(ma));
    set_schedule(plain, kinds_a, pass0, 4); // A in plain order
    model *mp = load_with(pa, &test_arch, &gp);
    float *lp = decode_all(mp, tok, batches, 4);
    int differ = 0;
    for (int i = 0; i < model_n_vocab(ma); i++) differ += memcmp(&la[i], &lp[i], 4) != 0;
    assert(differ > 0); // the schedule changes the result
    printf("schedule: permuted order 0,2,1,3 (kinds GDN, GDN, attention, attention) is bit-identical to the same weights stored in that order; %d of %d logits differ from plain order\n", differ, model_n_vocab(ma));
    model_free(ma); gguf_close(ga);
    model_free(mb); gguf_close(gb);
    model_free(mp); gguf_close(gp);
    free(la); free(lb); free(lp);
    free_ref(&a); free_ref(&b);
}

// Runs this program again as `--xxx-child PATH [ARG]` with stderr captured in out; returns the wait status.
static int run_child(char *out, size_t cap, const char *flag, const char *path, const char *arg) {
    int fds[2];
    assert(pipe(fds) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], 2);
        execl("/proc/self/exe", "test_schedule", flag, path, arg, (char *)NULL);
        _exit(127);
    }
    close(fds[1]);
    size_t n = 0;
    ssize_t r;
    while ((r = read(fds[0], out + n, cap - 1 - n)) > 0) n += (size_t)r;
    out[n] = 0;
    close(fds[0]);
    int st;
    assert(waitpid(pid, &st, 0) == pid);
    return st;
}

// model_load of a model with a layer visited twice dies with the reason (in a fresh process: the die exits, and a fork of a process that has initialized the
// GPU runtime is not safe to exit). mode 1: one GDN layer twice; 2: one full-attention layer twice; 3: layers 0, 1, 0 (attention).
static void check_repeat_refused(const char *dir, const char *what, int mode, int n_layer, int kind0) {
    char path[512];
    snprintf(path, sizeof path, "%s/repeat_%d.gguf", dir, mode);
    cfg c = {.n_layer = n_layer, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = 9, .vocab = 64, .D = 64, .F = 32, .Fs = 32, .has_kinds = 1};
    for (int i = 0; i < n_layer; i++) c.kinds[i] = i == 0 ? kind0 : ARCH_KIND_ATTN;
    write_model(path, &c);
    char m[16];
    snprintf(m, sizeof m, "%d", mode);
    char out[1024];
    int st = run_child(out, sizeof out, "--load-child", path, m);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 1 || !strstr(out, "twice with one state slot")) {
        fprintf(stderr, "repeat '%s': wanted a refusal at load, got status %d: %s\n", what, st, out);
        exit(1);
    }
    printf("schedule: %s is refused at load (%s", what, strstr(out, "schedule"));
    free_ref(&c);
}

// The GPU refusal of a schedule that is not the plain order, in a fresh process
static void check_gpu_schedule(const char *dir) {
#ifdef SLUICE_SYCL
    char path[512];
    snprintf(path, sizeof path, "%s/gpu_sched.gguf", dir);
    cfg c = {.n_layer = 2, .n_expert = 8, .n_used = 8, .H = 8, .HK = 1, .Dh = 256, .salt = 3, .vocab = 64, .D = 64, .F = 32, .Fs = 32};
    write_model(path, &c);
    char out[1024];
    const int st = run_child(out, sizeof out, "--gpu-child", path, "x");
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 1 || !strstr(out, "the GPU backend cannot run this model") || !strstr(out, "layer schedule is not each layer once")) {
        fprintf(stderr, "GPU and a permuted schedule: wanted a refusal, got status %d: %s\n", st, out);
        exit(1);
    }
    puts("schedule: the GPU backend refuses a schedule that is not the plain order");
    free_ref(&c);
#else
    (void)dir;
#endif
}

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "--load-child")) {
        const int mode = atoi(argv[3]);
        const int phys1[2] = {0, 0}, phys3[3] = {0, 1, 0}, pass1[2] = {0, 1}, pass3[3] = {0, 0, 1};
        const int kind_gdn[2] = {ARCH_KIND_GDN, ARCH_KIND_GDN}, kind_attn[3] = {ARCH_KIND_ATTN, ARCH_KIND_ATTN, ARCH_KIND_ATTN};
        if (mode == 1) set_schedule(phys1, kind_gdn, pass1, 2);
        else if (mode == 2) set_schedule(phys1, kind_attn, pass1, 2);
        else set_schedule(phys3, kind_attn, pass3, 3);
        test_arch = arch_qwen4exp;
        test_arch.build_schedule = build_test_schedule;
        gguf *g = NULL;
        model *m = load_with(argv[2], &test_arch, &g);
        model_free(m);
        gguf_close(g);
        return 0;
    }
    if (argc == 4 && !strcmp(argv[1], "--gpu-child")) {
        // layer order 1, 0 of two layers
        const int phys[2] = {1, 0}, kind[2] = {ARCH_KIND_ATTN, ARCH_KIND_ATTN}, pass[2] = {0, 0};
        set_schedule(phys, kind, pass, 2);
        test_arch = arch_qwen4exp;
        test_arch.build_schedule = build_test_schedule;
        gguf *g = gguf_open(argv[2]);
        model_params p = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)64 << 20, .n_threads = 2, .gpu = 1, .arch_override = &test_arch};
        model_load(argv[2], g, &p);
        return 0;
    }
    if (argc != 2) die("usage: test_schedule WORKDIR");
    mkdir(argv[1], 0777);
    test_qwen4exp_schedule();
    test_validation();
    test_permutation(argv[1]);
    check_repeat_refused(argv[1], "a Gated DeltaNet layer visited twice", 1, 1, ARCH_KIND_GDN);
    check_repeat_refused(argv[1], "a full-attention layer visited twice", 2, 1, ARCH_KIND_ATTN);
    check_repeat_refused(argv[1], "layers 0, 1, 0", 3, 2, ARCH_KIND_ATTN);
    check_gpu_schedule(argv[1]);
    puts("schedule: PASS");
    return 0;
}
