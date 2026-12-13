// Q4.10k-b: the routed-expert prompt kernels timed on real expert tensors of a GGUF. A test-only tool (no engine change).
// Load: all 256 experts of one gate, one up and one down tensor per routed-expert type of the file (in shared, device-readable memory). Routing as in a prompt of N tokens: every token takes 8 of
// the 256 experts, drawn at random; the members of an expert are its tokens, in tiles of 64 (the engine's handoff makes the same lists). Activations random, quantized by sk_quant_q8_k.
// Per type, N in {512, 1314} and case:
//   gate+up: "current" = sk_mm_experts2 (what the engine runs; only types the current kernels take), "generic" = sk_mm_experts_gen2 (one launch).
//   down:    "current" = sk_mm_experts, "generic" = sk_mm_experts_gen.
// Time per case: REPS back-to-back launches, one wait, the time per launch pair; the median of 5 such batches, in microseconds. SLUICE_GENERIC_EXPERTS_NT selects the generic tiles a sub-group.
// One RES line per case. Usage: moe_gen_bench model.gguf [--type NAME] [--reps N]. Needs a Level Zero GPU.
#include <algorithm>
#include <chrono>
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
#include "util.h"
}
#include "sycl/kernels_moe_gen.h"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

namespace {

double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

const char *type_name(uint32_t t) {
    switch (t) {
        case T_Q4_K: return "Q4_K";
        case T_IQ3_S: return "IQ3_S";
        case T_IQ3_XXS: return "IQ3_XXS";
        case T_IQ2_XXS: return "IQ2_XXS";
        case T_IQ2_XS: return "IQ2_XS";
        case T_IQ2_S: return "IQ2_S";
        case T_IQ1_M: return "IQ1_M";
        default: return "?";
    }
}
bool current_takes(uint32_t) { return true; } // since Q4.12k-b1 the current kernels take every routed-expert type

struct Matrix {
    const gguf_tensor *t = nullptr;
    size_t row_bytes = 0, mat = 0;
    int n_in = 0, n_rows = 0;
    uint8_t *w = nullptr;
    const void **table = nullptr;
};

void load(gguf *g, const gguf_tensor *t, Matrix &m) {
    m.t = t;
    m.n_in = (int)t->ne[0];
    m.n_rows = (int)t->ne[1];
    const int ne = (int)t->ne[2];
    m.row_bytes = gguf_row_bytes(t->type, m.n_in);
    m.mat = m.row_bytes * (size_t)m.n_rows;
    m.w = (uint8_t *)sy_alloc_shared(m.mat * (size_t)ne);
    if (!m.w) die("moe bench: %zu bytes: %s", m.mat * (size_t)ne, sy_error());
    const int fd = open(gguf_part_path(g, t->part), O_RDONLY);
    if (fd < 0) die("moe bench: open");
    for (size_t o = 0; o < m.mat * (size_t)ne;) {
        const ssize_t k = pread(fd, m.w + o, m.mat * (size_t)ne - o, (off_t)(t->offset + o));
        if (k <= 0) die("moe bench: short read");
        o += (size_t)k;
    }
    close(fd);
    m.table = (const void **)sy_alloc_shared((size_t)ne * sizeof(void *));
    for (int e = 0; e < ne; e++) m.table[e] = m.w + (size_t)e * m.mat;
}

void drop(Matrix &m) {
    sy_free(m.w);
    sy_free(m.table);
}

// a prompt's routing: n tokens, 8 distinct experts of 256 each; the tiles by expert, members in token order
struct Routing {
    uint32_t *tiles = nullptr, *in_idx = nullptr, *out_idx = nullptr;
    int n_tiles = 0, total = 0;
};
Routing route(int n, unsigned seed) {
    std::vector<std::vector<uint32_t>> by(256);
    for (int t = 0; t < n; t++) {
        bool used[256] = {};
        for (int k = 0; k < 8; k++) {
            int e;
            do e = rand_r(&seed) % 256;
            while (used[e]);
            used[e] = true;
            by[(size_t)e].push_back((uint32_t)t);
        }
    }
    Routing r;
    r.total = 8 * n;
    r.in_idx = (uint32_t *)sy_alloc_shared((size_t)r.total * 4);
    r.out_idx = (uint32_t *)sy_alloc_shared((size_t)r.total * 4);
    std::vector<uint32_t> tl;
    int m = 0;
    for (int e = 0; e < 256; e++) {
        const std::vector<uint32_t> &v = by[(size_t)e];
        for (size_t a = 0; a < v.size(); a += 64) {
            tl.push_back((uint32_t)e);
            tl.push_back((uint32_t)(m + (int)a));
            tl.push_back((uint32_t)std::min<size_t>(64, v.size() - a));
            tl.push_back(0);
        }
        for (uint32_t tok : v) {
            r.in_idx[m] = tok;
            r.out_idx[m] = (uint32_t)m;
            m++;
        }
    }
    r.n_tiles = (int)tl.size() / 4;
    r.tiles = (uint32_t *)sy_alloc_shared(tl.size() * 4);
    memcpy(r.tiles, tl.data(), tl.size() * 4);
    return r;
}

template <class F> double time_us(F call, int reps) {
    call();
    sk_wait();
    std::vector<double> v;
    for (int r = 0; r < 5; r++) {
        const double t0 = now_us();
        for (int i = 0; i < reps; i++) call();
        sk_wait();
        v.push_back((now_us() - t0) / reps);
    }
    std::sort(v.begin(), v.end());
    return v[2];
}

} // namespace

int main(int argc, char **argv) {
    const char *only = nullptr;
    int reps = 8;
    if (argc < 2) die("usage: moe_gen_bench model.gguf [--type NAME] [--reps N]");
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--type") && i + 1 < argc) only = argv[++i];
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else die("usage: moe_gen_bench model.gguf [--type NAME] [--reps N]");
    }
    if (!sy_available()) die("no Level Zero GPU: %s", sy_error());
    gguf *g = gguf_open_first(argv[1]);
    const char *nt = getenv("SLUICE_GENERIC_EXPERTS_NT");
    // per type: the first layer that has a gate, up and down tensor of it (gate and up share a type)
    std::vector<uint32_t> done;
    for (int i = 0; i < g->n_tensors; i++) {
        const gguf_tensor *t = &g->tensors[i];
        const std::string nm = t->name;
        if (nm.find("ffn_gate_exps") == std::string::npos || !strcmp(type_name(t->type), "?")) continue;
        if (only && strcmp(only, type_name(t->type))) continue;
        if (std::find(done.begin(), done.end(), t->type) != done.end()) continue;
        std::string up = nm, down = nm;
        up.replace(up.find("gate"), 4, "up");
        down.replace(down.find("gate"), 4, "down");
        const gguf_tensor *tu = gguf_find_tensor(g, up.c_str());
        // the down matrix of the type, from any layer
        const gguf_tensor *td = nullptr;
        for (int k = 0; k < g->n_tensors && !td; k++)
            if (std::string(g->tensors[k].name).find("ffn_down_exps") != std::string::npos && g->tensors[k].type == t->type) td = &g->tensors[k];
        if (!tu || tu->type != t->type) continue;
        done.push_back(t->type);
        Matrix gate, upm, dn;
        load(g, t, gate);
        load(g, tu, upm);
        if (td) load(g, td, dn);
        for (int n : {512, 1314}) {
            Routing r = route(n, 77);
            unsigned seed = 5;
            const int n_in = gate.n_in, n_hid = td ? dn.n_in : 512; // a type without a down matrix (IQ1_M): gate+up only
            float *x = (float *)sy_alloc_shared((size_t)n * n_in * 4), *xh = (float *)sy_alloc_shared((size_t)r.total * n_hid * 4);
            int8_t *q = (int8_t *)sy_alloc_shared((size_t)n * n_in), *qh = (int8_t *)sy_alloc_shared((size_t)r.total * n_hid);
            float *d = (float *)sy_alloc_shared((size_t)n * (n_in / 256) * 4 + 64), *dh = (float *)sy_alloc_shared((size_t)r.total * (n_hid / 256) * 4 + 64);
            float *yg = (float *)sy_alloc_shared((size_t)r.total * gate.n_rows * 4), *yu = (float *)sy_alloc_shared((size_t)r.total * upm.n_rows * 4);
            float *yd = (float *)sy_alloc_shared((size_t)r.total * (td ? dn.n_rows : 1) * 4);
            for (size_t k = 0; k < (size_t)n * n_in; k++) x[k] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 3.0f;
            for (size_t k = 0; k < (size_t)r.total * n_hid; k++) xh[k] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 3.0f;
            sk_quant_q8_k(x, q, d, n * n_in);
            sk_quant_q8_k(xh, qh, dh, r.total * n_hid);
            sk_wait();
            const char *ntv = nt ? nt : "2";
            if (current_takes(t->type)) {
                const double cur = time_us([&] { sk_mm_experts2(t->type, t->type, gate.table, upm.table, r.tiles, r.n_tiles, r.in_idx, r.out_idx, gate.row_bytes, upm.row_bytes, x, q, d, yg, yu, n_in, gate.n_rows, gate.n_rows); }, reps);
                printf("RES type=%s case=gate+up n=%d path=current tiles=%d us=%.1f\n", type_name(t->type), n, r.n_tiles, cur);
                const double curd = !td ? 0.0 : time_us([&] { sk_mm_experts(t->type, dn.table, r.tiles, r.n_tiles, r.out_idx, r.out_idx, dn.row_bytes, xh, qh, dh, yd, n_hid, dn.n_rows, dn.n_rows); }, reps);
                if (td) printf("RES type=%s case=down n=%d path=current tiles=%d us=%.1f\n", type_name(t->type), n, r.n_tiles, curd);
            }
            const double gen = time_us(
                [&] { sk_mm_experts_gen2(t->type, gate.table, upm.table, r.tiles, r.n_tiles, r.in_idx, r.out_idx, gate.row_bytes, q, d, yg, yu, n_in, gate.n_rows, gate.n_rows); },
                reps);
            printf("RES type=%s case=gate+up n=%d path=generic NT=%s tiles=%d us=%.1f\n", type_name(t->type), n, ntv, r.n_tiles, gen);
            const double gend = !td ? 0.0 : time_us([&] { sk_mm_experts_gen(t->type, dn.table, r.tiles, r.n_tiles, r.out_idx, r.out_idx, dn.row_bytes, qh, dh, yd, n_hid, dn.n_rows, dn.n_rows); }, reps);
            if (td) printf("RES type=%s case=down n=%d path=generic NT=%s tiles=%d us=%.1f\n", type_name(t->type), n, ntv, r.n_tiles, gend);
            fflush(stdout);
            sy_free(x); sy_free(xh); sy_free(q); sy_free(qh); sy_free(d); sy_free(dh); sy_free(yg); sy_free(yu); sy_free(yd);
            sy_free(r.tiles); sy_free(r.in_idx); sy_free(r.out_idx);
        }
        drop(gate);
        drop(upm);
        if (td) drop(dn);
    }
    gguf_close(g);
    return 0;
}
