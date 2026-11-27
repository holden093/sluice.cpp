// The GPU backend's choice of kernel set and the sizes of its buffers, without a device (a SYCL build; no model file):
//   1. gpu_impl_for: qwen35moe's counts pick the top-8 kernels, any other count has no GPU implementation and says which; the limits are exact (256 and 257
//      experts); model_gpu_fit adds the layer schedule (each layer once, in order).
//   2. the activation region is sized from the model's experts-used count: n_used + 4 experts per token make every routed buffer that much wider, not the
//      constant that was compiled in.
extern "C" {
#include "model_impl.h"
#include "util.h"
}
#include "sycl/gpu_sycl_test.h"

#include <assert.h>
#include <malloc.h>
#include <initializer_list>
#include <stdio.h>
#include <string.h>

// A model with only the counts the dispatch and the layout read
static model fake(int n_used, int n_expert, int n_head, int n_head_kv, int head_dim) {
    model m = {};
    m.n_used = n_used;
    m.n_expert = n_expert;
    m.n_head = n_head;
    m.n_head_kv = n_head_kv;
    m.head_dim = head_dim;
    return m;
}

static void expect_refused(const char *what, const model *m, const char *want) {
    char why[256] = "";
    if (gpu_impl_for(m, why, sizeof why) || !strstr(why, want)) {
        fprintf(stderr, "dispatch '%s': wanted a refusal containing '%s', got '%s'\n", what, want, why);
        exit(1);
    }
}

static void dispatch(void) {
    char why[256];
    model q = fake(8, 256, 16, 2, 256); // qwen35moe's counts (8 of 256 experts, 8 query heads per KV head, 256 dims)
    const gpu_impl *impl = gpu_impl_for(&q, why, sizeof why);
    assert(impl && impl->n_used == 8 && impl->max_experts == 256 && impl->group == 8 && impl->head_dim == 256 && strstr(impl->name, "qwen35moe"));
    model fewer = fake(8, 60, 32, 4, 256); // fewer experts: the same kernels
    assert(gpu_impl_for(&fewer, why, sizeof why) == impl);
    model e257 = fake(8, 257, 16, 2, 256);
    expect_refused("257 experts", &e257, "257 experts per layer");
    model u7 = fake(7, 256, 16, 2, 256), u9 = fake(9, 256, 16, 2, 256), u3 = fake(3, 8, 16, 2, 256);
    expect_refused("7 experts used", &u7, "routes 7 experts per token");
    expect_refused("9 experts used", &u9, "routes 9 experts per token");
    expect_refused("3 experts used", &u3, "routes 3 experts per token");
    model g12 = fake(8, 256, 24, 2, 256), g4 = fake(8, 256, 8, 2, 256), g1 = fake(8, 256, 16, 16, 256);
    expect_refused("12 query heads per KV head", &g12, "12 query heads per KV head");
    expect_refused("4 query heads per KV head", &g4, "4 query heads per KV head");
    expect_refused("1 query head per KV head", &g1, "1 query heads per KV head");
    model hd128 = fake(8, 256, 16, 2, 128), hd512 = fake(8, 256, 16, 2, 512);
    expect_refused("head size 128", &hd128, "head size is 128");
    expect_refused("head size 512", &hd512, "head size is 512");

    // the schedule: each layer once, in order
    arch_step plain[3] = {{0, ARCH_KIND_GDN, 0, 0, -1}, {1, ARCH_KIND_GDN, 1, 0, -1}, {2, ARCH_KIND_ATTN, 2, 0, -1}};
    q.n_layer = 3;
    q.sched = plain;
    q.n_sched = 3;
    assert(model_gpu_fit(&q, why, sizeof why));
    arch_step swapped[3] = {plain[1], plain[0], plain[2]};
    q.sched = swapped;
    assert(!model_gpu_fit(&q, why, sizeof why) && strstr(why, "layer schedule"));
    arch_step moved[3] = {plain[0], plain[1], {2, ARCH_KIND_ATTN, 5, 0, -1}}; // each layer once, in order, but layer 2 keeps its state in slot 5
    q.sched = moved;
    assert(!model_gpu_fit(&q, why, sizeof why) && strstr(why, "layer schedule"));
    q.sched = plain;
    q.n_sched = 2;
    assert(!model_gpu_fit(&q, why, sizeof why) && strstr(why, "layer schedule"));
    q.n_sched = 3;
    model bad = fake(3, 256, 16, 2, 256);
    bad.n_layer = 3; bad.sched = plain; bad.n_sched = 3;
    assert(!model_gpu_fit(&bad, why, sizeof why) && strstr(why, "routes 3 experts"));
    puts("gpu dispatch: qwen35moe's counts pick the top-8 kernels; 11 other count sets refused with their count; the schedule must be each layer once, in order");
}

// The handoff's per-expert arrays and the prefetch candidates are as long as the model's expert count (the group start offsets one more), so a model with
// more experts than the stack arrays this replaced would have held gets arrays that long; a short allocation fails here, without a sanitizer.
static void scratch(void) {
    // the arrays the backend allocates are as long as that (glibc's usable size is at least the request, and a short request shows)
    for (int e : {8, 60, 256, 300}) {
        model m = fake(8, e, 16, 2, 256);
        const gpu_scratch_sizes z = gpu_sycl_scratch_sizes(&m);
        const size_t E = (size_t)e;
        if (z.count != E || z.group_of != E || z.uniq != E || z.start != E + 1 || z.fill != E || z.cand != E || z.ptrs != E) {
            fprintf(stderr, "scratch arrays for %d experts: count %zu group_of %zu uniq %zu start %zu fill %zu cand %zu ptrs %zu\n", e, z.count, z.group_of, z.uniq, z.start, z.fill, z.cand, z.ptrs);
            exit(1);
        }
    }
    for (int e : {8, 256, 300}) {
        model m = fake(8, e, 16, 2, 256);
        gpu_scratch s = gpu_sycl_scratch_new(&m);
        const size_t E = (size_t)e, I = sizeof(int);
        const struct { const void *p; size_t want; const char *name; } arr[] = {{s.count, E * I, "count"}, {s.group_of, E * I, "group_of"}, {s.uniq, E * I, "uniq"}, {s.start, (E + 1) * I, "start"},
                                                                                {s.fill, E * I, "fill"}, {s.cand, E * I, "cand"}, {s.ptrs, E * sizeof(expert_ptrs), "ptrs"}};
        for (const auto &a : arr)
            if (malloc_usable_size((void *)a.p) < a.want) {
                fprintf(stderr, "scratch array %s for %d experts: %zu bytes usable, %zu needed\n", a.name, e, malloc_usable_size((void *)a.p), a.want);
                exit(1);
            }
        gpu_sycl_scratch_free(&s);
    }
    puts("gpu buffers: the handoff arrays and prefetch candidates are n_expert long (the group starts n_expert + 1), for 8 to 300 experts");
}

static void layout(void) {
    // Sizes chosen so every routed buffer is a whole number of 256-byte units and the per-expert growth a whole number of pages for 4 more experts.
    const int N = 64, D = 2048, F = 512, FS = 512;
    model a = fake(8, 256, 16, 2, 256), b = fake(12, 256, 16, 2, 256);
    for (model *m : {&a, &b}) {
        m->n_ubatch = N; m->n_embd = D; m->n_ff = F; m->n_rot = 64; m->n_vocab = 1024;
        m->ssm_inner = 4096; m->ssm_groups = 16; m->ssm_state = 128; m->ssm_vheads = 32;
    }
    const size_t base = gpu_sycl_act_bytes(&a, FS), more = gpu_sycl_act_bytes(&b, FS);
    // per expert used and token: ids, weights, mem_tok, mem_row (4 bytes each), tiles (16), gate, up, hid (F floats each), down (D floats), qhid (F bytes), qhidd (F / 32 floats)
    const size_t per_expert = (size_t)N * (4 * 4 + 16) + (size_t)N * F * 4 * 3 + (size_t)N * D * 4 + (size_t)N * F + (size_t)N * (F / 32) * 4;
    if (more - base != 4 * per_expert) {
        fprintf(stderr, "activation region: %zu bytes for 8 experts used, %zu for 12; expected %zu more, got %zu\n", base, more, 4 * per_expert, more - base);
        exit(1);
    }
    printf("gpu buffers: the activation region grows by %zu bytes for 4 more experts used per token (%zu -> %zu bytes), as the routed buffers do\n", more - base, base, more);
}

int main() {
    dispatch();
    scratch();
    layout();
    puts("kernel_sets: PASS");
    return 0;
}
