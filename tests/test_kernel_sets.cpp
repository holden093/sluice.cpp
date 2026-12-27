// The GPU backend's choice of kernel set and the sizes of its buffers, without a device (a SYCL build; no model file):
//   1. gpu_impl_for: qwen35moe's sizes pick the top-8 kernels; a model outside them (counts, hidden size, expert width, DeltaNet sizes, fewest and most experts)
//      is refused naming the dimension; the limits are exact (256 and 257 experts); model_gpu_fit adds the layer schedule (each layer once, in order).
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
    static arch_step gdn_layer[1] = {{0, ARCH_KIND_GDN, 0, 0, -1}}; // a model with a DeltaNet layer: the DeltaNet sizes below matter
    m.sched = gdn_layer;
    m.n_sched = 1;
    m.n_layer = 1;
    // qwen35moe's other sizes: hidden 2048, expert width 512, DeltaNet 32 heads of 128 (inner 4096, 16 groups), conv width 4
    m.n_embd = 2048; m.n_ff = 512; m.ssm_state = 128; m.ssm_vheads = 32; m.ssm_inner = 4096; m.ssm_groups = 16; m.ssm_kernel = 4;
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

    // the other sizes the kernels assume (docs/dev/gpu-backend.md, GPU kernel set sizes): each is refused with the dimension named
    {
        model e = fake(8, 256, 16, 2, 256);
        e.n_embd = 2560; expect_refused("hidden size 2560", &e, "hidden size is 2560, the GPU backend handles at most 2048");
        e = fake(8, 256, 16, 2, 256); e.n_embd = 4096; expect_refused("hidden size 4096", &e, "hidden size is 4096");
        e = fake(8, 256, 16, 2, 256); e.n_embd = 2048; assert(gpu_impl_for(&e, why, sizeof why)); e.n_embd = 2000; expect_refused("hidden size 2000", &e, "hidden size 2000 is not a multiple of 512");
        e = fake(8, 256, 16, 2, 256); e.n_ff = 700; expect_refused("expert width 700", &e, "expert width 700 is not a multiple of 64"); e.n_ff = 704; assert(gpu_impl_for(&e, why, sizeof why)); // 64 is enough
        e = fake(8, 7, 16, 2, 256); expect_refused("7 experts", &e, "7 experts per layer, the GPU backend needs at least 8");
        e = fake(8, 256, 16, 2, 256); e.ssm_state = 64; e.ssm_inner = 2048; expect_refused("DeltaNet state 64", &e, "DeltaNet state size is 64");
        e = fake(8, 256, 16, 2, 256); e.ssm_inner = 4000; expect_refused("DeltaNet inner size", &e, "DeltaNet inner size 4000 is not 32 heads of 128");
        e = fake(8, 256, 16, 2, 256); e.ssm_kernel = 9; expect_refused("conv width 9", &e, "conv width is 9");
        e = fake(8, 256, 16, 2, 256); e.ssm_kernel = 1; expect_refused("conv width 1", &e, "conv width is 1");
        e = fake(8, 256, 16, 2, 256); e.ssm_kernel = 2; assert(gpu_impl_for(&e, why, sizeof why)); e.ssm_kernel = 8; assert(gpu_impl_for(&e, why, sizeof why));
        static arch_step attn_only[1] = {{0, ARCH_KIND_ATTN, 0, 0, -1}};
        e = fake(8, 256, 16, 2, 256); e.sched = attn_only; e.ssm_state = 64; e.ssm_inner = 4000; e.ssm_kernel = 9; assert(gpu_impl_for(&e, why, sizeof why)); // no DeltaNet layer: no DeltaNet limits
    }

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
    // Q4.9b: the embedding types the backend decodes (quant_decode_row on the CPU), and the weight types its kernels read; qwen4exp (hc > 0) is accepted since Q4.9e
    q.n_sched = 3;
    for (uint32_t t : {(uint32_t)T_F32, (uint32_t)T_Q8_0, (uint32_t)T_Q5_K, (uint32_t)T_BF16, (uint32_t)T_F16}) {
        q.embd_type = t;
        assert(model_gpu_fit(&q, why, sizeof why));
    }
    for (uint32_t t : {(uint32_t)T_Q4_K, (uint32_t)T_Q6_K, (uint32_t)T_IQ4_XS, (uint32_t)T_IQ4_NL}) {
        q.embd_type = t;
        assert(!model_gpu_fit(&q, why, sizeof why) && strstr(why, "token embedding has weight type") && strstr(why, "does not decode"));
    }
    q.embd_type = T_Q5_K;
    q.hc = 4; // Q4.9e: qwen4exp runs on the GPU
    assert(model_gpu_fit(&q, why, sizeof why));
    q.hc = 0;
    for (uint32_t t : {(uint32_t)T_F32, (uint32_t)T_Q8_0, (uint32_t)T_IQ3_S, (uint32_t)T_IQ4_XS, (uint32_t)T_Q6_K, (uint32_t)T_Q4_K, (uint32_t)T_Q5_K, (uint32_t)T_BF16,
                       (uint32_t)T_IQ3_XXS, (uint32_t)T_IQ2_XXS, (uint32_t)T_IQ2_XS, (uint32_t)T_IQ2_S, (uint32_t)T_IQ1_M, (uint32_t)T_IQ1_S, (uint32_t)T_MXFP4}) assert(gpu_sycl_type_ok(t));
    for (uint32_t t : {(uint32_t)T_F16, (uint32_t)T_IQ4_NL, 99u}) assert(!gpu_sycl_type_ok(t));
    // Q4.9c: the routed experts take the types whose input is Q8_K (IQ3_S, IQ4_XS, Q4_K, Q5_K, Q6_K, low-bit IQ), gate and up of one type; anything else is refused with a message, in any position
    {
        const uint32_t ok[] = {T_IQ3_S, T_IQ4_XS, T_Q4_K, T_Q5_K, T_Q6_K, T_IQ1_S}, no[] = {T_BF16, T_F32, T_F16, T_Q8_0, T_IQ4_NL, 99};
        for (uint32_t g : ok)
            for (uint32_t d : ok) assert(!gpu_sycl_expert_refusal(g, g, d));
        for (uint32_t b : no) {
            for (uint32_t g : ok) {
                assert(gpu_sycl_expert_refusal(b, b, g) && gpu_sycl_expert_refusal(g, b, g) && gpu_sycl_expert_refusal(b, g, g) && gpu_sycl_expert_refusal(g, g, b));
                const char *msg = gpu_sycl_expert_refusal(g, g, b);
                assert(strstr(msg, "routed expert") && strstr(msg, "IQ4_XS"));
            }
        }
        assert(gpu_sycl_expert_refusal(T_Q4_K, T_Q5_K, T_Q4_K) && strstr(gpu_sycl_expert_refusal(T_Q4_K, T_Q5_K, T_Q4_K), "gate and up"));
        // 2-part non-gated MoE (gate == UINT32_MAX, NemoChonk — T_F32 is 0): accepts all supported SYCL types including MXFP4, IQ1_S, BF16, Q8_0
        for (uint32_t u : {(uint32_t)T_MXFP4, (uint32_t)T_IQ1_S, (uint32_t)T_IQ2_XXS, (uint32_t)T_IQ3_S, (uint32_t)T_BF16, (uint32_t)T_Q8_0, (uint32_t)T_F32})
            assert(!gpu_sycl_expert_refusal(UINT32_MAX, u, u));
        for (uint32_t b : {(uint32_t)T_F16, (uint32_t)T_IQ4_NL, 99u}) {
            assert(gpu_sycl_expert_refusal(UINT32_MAX, b, T_MXFP4) && gpu_sycl_expert_refusal(UINT32_MAX, T_MXFP4, b));
        }
    }
    puts("gpu dispatch: qwen35moe's sizes pick the top-8 kernels; models outside them (counts, hidden size, expert width, DeltaNet sizes, minimum experts) are refused with the dimension; the schedule must be each layer once, in order");

    // nemochonk: top-10 routing, 16 query heads per KV head, head size 256, rectangular GDP [h][64][128], hidden size up to 3072 (multiple of 256)
    auto fake_nc = [&](int n_expert, int n_embd, int ssm_vheads, int ssm_inner, int ssm_kernel) {
        model m = fake(10, n_expert, 16, 1, 256);
        m.n_embd = n_embd;
        m.n_ff = 4096;
        m.ssm_state = 128;
        m.ssm_vheads = ssm_vheads;
        m.ssm_inner = ssm_inner;
        m.ssm_groups = ssm_vheads;
        m.ssm_kernel = ssm_kernel;
        return m;
    };
    model nc_real = fake_nc(512, 3072, 24, 1536, 4);
    const gpu_impl *nc_impl = gpu_impl_for(&nc_real, why, sizeof why);
    assert(nc_impl && nc_impl->n_used == 10 && nc_impl->max_experts == 512 && nc_impl->group == 16 && nc_impl->head_dim == 256 &&
           nc_impl->ssm_v_dim == 64 && strstr(nc_impl->name, "nemochonk"));
    model nc_tiny = fake_nc(32, 512, 4, 256, 4);
    assert(gpu_impl_for(&nc_tiny, why, sizeof why) == nc_impl);
    model nc_e513 = fake_nc(513, 3072, 24, 1536, 4);
    expect_refused("nemochonk 513 experts", &nc_e513, "513 experts per layer");
    model nc_h3328 = fake_nc(512, 3328, 24, 1536, 4);
    expect_refused("nemochonk hidden 3328", &nc_h3328, "hidden size is 3328");
    model nc_h3000 = fake_nc(512, 3000, 24, 1536, 4);
    expect_refused("nemochonk hidden 3000", &nc_h3000, "hidden size 3000 is not a multiple of 256");
    model nc_inner = fake_nc(512, 3072, 24, 3072, 4);
    expect_refused("nemochonk inner 3072", &nc_inner, "DeltaNet inner size 3072 is not 24 heads of 64");
    model nc_conv3 = fake_nc(512, 3072, 24, 1536, 3);
    expect_refused("nemochonk conv 3", &nc_conv3, "conv width is 3");
    puts("gpu dispatch: nemochonk real and tiny shapes pick the top-10/MQA-16/GDP kernel set; limits refused with dimension");
}

// The handoff's per-expert arrays and the prefetch candidates are as long as the model's expert count (the group start offsets one more), so a model with
// more experts than the stack arrays this replaced would have held gets arrays that long; a short allocation fails here, without a sanitizer.
static void scratch(void) {
    for (int e : {8, 60, 256, 300, 512}) {
        model m = fake(8, e, 16, 2, 256);
        const gpu_scratch_sizes z = gpu_sycl_scratch_sizes(&m);
        const size_t E = (size_t)e;
        if (z.count != E || z.group_of != E || z.uniq != E || z.start != E + 1 || z.fill != E || z.cand != E || z.ptrs != E) {
            fprintf(stderr, "scratch arrays for %d experts: count %zu group_of %zu uniq %zu start %zu fill %zu cand %zu ptrs %zu\n", e, z.count, z.group_of, z.uniq, z.start, z.fill, z.cand, z.ptrs);
            exit(1);
        }
    }
    for (int e : {8, 256, 300, 512}) {
        model m = fake(8, e, 16, 2, 256);
        // the arrays the backend allocates are as long as the sizes say (glibc's usable size is at least the request, and a short request shows)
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
