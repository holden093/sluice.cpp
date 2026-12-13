// Q4.10k-b: the format-generic routed-expert kernel (src/sycl/kernels_moe_gen.*) on the GPU, on real expert tensors of a GGUF, for every weight type the file's routed experts have.
// For each type: the gate matrix (n_in 2048) and the down matrix (n_in 512) of the first tensors of that type; experts {0, 17, 101} with 7, 100 and 130 members (tiles of 64), member inputs
// scattered (in_idx), outputs scattered (out_idx, pre-filled with NaN: a row no member owns must stay NaN). Compared:
//   1. against the CPU (quant.c's quant_dot_for on quant_input's blocks of the same activations): max |difference| / max |value| <= 1e-5;
//   2. the current GPU kernel sk_mm_experts (the low-bit kernels of Q4.12k-b1 for IQ3_XXS, IQ2_*, IQ1_M) against the CPU within 1e-5, and Q4_K bit-identical to the generic kernel in a prompt (the same expression in the same order).
// A decode step (members 1,1,1 and 2,3,3) must take the few-member kernel, except IQ3_S with several members a tile, which takes the batch kernel by design (mv_experts_pick).
// SLUICE_GENERIC_EXPERTS_NT=1|2 selects the tiles a sub-group (read once a process). Usage: test_sycl_moegen model.gguf. Skips (77) without a GPU.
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
#include "quant.h"
#include "util.h"
}
#include "sycl/kernels_moe_gen.h"
#include "sycl/sycl_kernels.h"
#include "sycl/sycl_mem.h"

namespace {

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

bool generic_type(uint32_t t) { return t == T_Q4_K || t == T_IQ3_S || t == T_IQ3_XXS || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ1_M; }

// members: members of the 3 experts (7, 100, 130 for a prompt; 1, 1, 1 or 2, 3, 3 for a decode step, which takes the few-member kernel)
int check_tensor(gguf *g, const gguf_tensor *t, const int *members, bool decode) {
    const int n_in = (int)t->ne[0], n_rows = (int)t->ne[1], n_exp = (int)t->ne[2];
    const size_t row_bytes = gguf_row_bytes(t->type, n_in), mat = row_bytes * (size_t)n_rows;
    const int experts[3] = {0, 17 < n_exp ? 17 : 1, 101 < n_exp ? 101 : 2};
    const int total = members[0] + members[1] + members[2], n_inputs = 277; // more inputs than members: in_idx scatters
    const int fd = open(gguf_part_path(g, t->part), O_RDONLY);
    if (fd < 0) die("moegen check: open %s", gguf_part_path(g, t->part));
    const void **table = (const void **)sy_alloc_shared(3 * sizeof(void *));
    std::vector<uint8_t *> w(3);
    for (int e = 0; e < 3; e++) {
        w[e] = (uint8_t *)sy_alloc_shared(mat);
        if (!w[e]) die("moegen check: %zu bytes: %s", mat, sy_error());
        if (pread(fd, w[e], mat, (off_t)(t->offset + (size_t)experts[e] * mat)) != (ssize_t)mat) die("moegen check: short read of %s", t->name);
        table[e] = w[e];
    }
    close(fd);
    std::vector<uint32_t> tl;
    uint32_t *in_idx = (uint32_t *)sy_alloc_shared((size_t)total * 4), *out_idx = (uint32_t *)sy_alloc_shared((size_t)total * 4);
    int m0 = 0;
    for (int gx = 0; gx < 3; gx++) {
        for (int a = m0; a < m0 + members[gx]; a += 64) {
            tl.push_back((uint32_t)gx);
            tl.push_back((uint32_t)a);
            tl.push_back((uint32_t)std::min(64, m0 + members[gx] - a));
            tl.push_back(0);
        }
        m0 += members[gx];
    }
    const int n_tiles = (int)tl.size() / 4;
    uint32_t *tiles = (uint32_t *)sy_alloc_shared(tl.size() * 4);
    memcpy(tiles, tl.data(), tl.size() * 4);
    unsigned seed = (unsigned)(t->type * 31 + n_in + n_rows);
    for (int m = 0; m < total; m++) {
        in_idx[m] = (uint32_t)((m * 7 + 3) % n_inputs);
        out_idx[m] = (uint32_t)((m * 11 + 5) % n_inputs); // 11 and 277 are coprime: no two members share an output row
    }
    float *x = (float *)sy_alloc_shared((size_t)n_inputs * n_in * 4);
    int8_t *q = (int8_t *)sy_alloc_shared((size_t)n_inputs * n_in);
    float *d = (float *)sy_alloc_shared((size_t)n_inputs * (n_in / 256) * 4 + 64);
    float *y = (float *)sy_alloc_shared((size_t)n_inputs * n_rows * 4), *yc = (float *)sy_alloc_shared((size_t)n_inputs * n_rows * 4);
    for (size_t i = 0; i < (size_t)n_inputs * n_in; i++) x[i] = ((float)rand_r(&seed) / (float)RAND_MAX - 0.5f) * 3.0f;
    sk_quant_q8_k(x, q, d, n_inputs * n_in);
    sk_wait();
    for (size_t i = 0; i < (size_t)n_inputs * n_rows; i++) y[i] = yc[i] = NAN;
    sk_mm_experts_gen(t->type, table, tiles, n_tiles, in_idx, out_idx, row_bytes, q, d, y, n_in, n_rows, n_rows);
    sk_wait();
    // the CPU: quant_input of each member's input, then the dot of every row of its expert's weights
    const size_t qb = quant_input_bytes(t->type, n_in);
    std::vector<uint8_t> cq(qb * (size_t)n_inputs);
    for (int i = 0; i < n_inputs; i++) quant_input(t->type, x + (size_t)i * n_in, cq.data() + (size_t)i * qb, n_in);
    quant_dot_fn dot = quant_dot_for(t->type);
    std::vector<char> owned((size_t)n_inputs, 0);
    double max_ref = 0, max_diff = 0;
    bool bad_nan = false;
    int gx = 0, m1 = members[0];
    for (int m = 0; m < total; m++) {
        while (m >= m1) m1 += members[++gx];
        const uint32_t orow = out_idx[m], irow = in_idx[m];
        owned[orow] = 1;
        for (int r = 0; r < n_rows; r++) {
            const double ref = dot(n_in, w[gx] + (size_t)r * row_bytes, cq.data() + (size_t)irow * qb);
            const double got = y[(size_t)orow * n_rows + r];
            max_ref = std::max(max_ref, fabs(ref));
            if (!std::isfinite(got)) max_diff = INFINITY;
            else max_diff = std::max(max_diff, fabs(got - ref));
        }
    }
    for (int i = 0; i < n_inputs; i++)
        if (!owned[i])
            for (int r = 0; r < n_rows; r++) bad_nan |= !std::isnan(y[(size_t)i * n_rows + r]);
    const double rel = max_diff / (max_ref > 0 ? max_ref : 1);
    int ok = rel <= 1e-5 && !bad_nan;
    printf("%-34s %-8s %4d x %4d %s generic vs CPU max diff / max value %.2e  unowned rows written: %s  %s\n", t->name, type_name(t->type), n_rows, n_in, decode ? "decode" : "prompt", rel, bad_nan ? "yes" : "no", ok ? "ok" : "FAIL");
    if (!decode) { // the fused gate + up launch: the second table holds the same experts' weights, rotated by one; both outputs must be bit-identical to two single launches
        const void **table2 = (const void **)sy_alloc_shared(3 * sizeof(void *));
        for (int e = 0; e < 3; e++) table2[e] = table[(e + 1) % 3];
        float *y2 = (float *)sy_alloc_shared((size_t)n_inputs * n_rows * 4), *ya = (float *)sy_alloc_shared((size_t)n_inputs * n_rows * 4), *yb = (float *)sy_alloc_shared((size_t)n_inputs * n_rows * 4);
        for (size_t i = 0; i < (size_t)n_inputs * n_rows; i++) y2[i] = ya[i] = yb[i] = NAN;
        sk_mm_experts_gen(t->type, table2, tiles, n_tiles, in_idx, out_idx, row_bytes, q, d, y2, n_in, n_rows, n_rows);
        sk_mm_experts_gen2(t->type, table, table2, tiles, n_tiles, in_idx, out_idx, row_bytes, q, d, ya, yb, n_in, n_rows, n_rows);
        sk_wait();
        const bool same = !memcmp(ya, y, (size_t)n_inputs * n_rows * 4) && !memcmp(yb, y2, (size_t)n_inputs * n_rows * 4);
        printf("%-34s %-8s fused gate + up (two tables) against two launches: %s  %s\n", t->name, type_name(t->type), same ? "bit-identical" : "differ", same ? "ok" : "FAIL");
        ok &= same;
        sy_free(table2);
        sy_free(y2);
        sy_free(ya);
        sy_free(yb);
    }
    { // the current kernel (sk_mm_experts: the prompt kernels, or the few-member kernel for a decode step) against the CPU; Q4_K (in a prompt) also bit for bit against the generic kernel
        for (size_t i = 0; i < (size_t)n_inputs * n_rows; i++) yc[i] = NAN;
        sk_mm_experts(t->type, table, tiles, n_tiles, in_idx, out_idx, row_bytes, x, q, d, yc, n_in, n_rows, n_rows);
        sk_wait();
        const int kind = sk_experts_last();
        double md = 0;
        size_t differ = 0;
        bool unowned = false;
        int gx2 = 0, m2 = members[0];
        for (int m = 0; m < total; m++) {
            while (m >= m2) m2 += members[++gx2];
            const uint32_t orow = out_idx[m], irow = in_idx[m];
            for (int r = 0; r < n_rows; r++) {
                const double ref = dot(n_in, w[gx2] + (size_t)r * row_bytes, cq.data() + (size_t)irow * qb);
                const double got = yc[(size_t)orow * n_rows + r];
                md = std::isfinite(got) ? std::max(md, fabs(got - ref)) : INFINITY;
                differ += memcmp(&yc[(size_t)orow * n_rows + r], &y[(size_t)orow * n_rows + r], 4) != 0;
            }
        }
        for (int i = 0; i < n_inputs; i++)
            if (!owned[i])
                for (int r = 0; r < n_rows; r++) unowned |= !std::isnan(yc[(size_t)i * n_rows + r]);
        const double crel = md / (max_ref > 0 ? max_ref : 1);
        const bool few = kind == SK_EXP_MV;
        const int same_ok = crel <= 1e-5 && !unowned && !(decode && !few && !(t->type == T_IQ3_S && members[1] > 1)) && !(t->type == T_Q4_K && !decode && differ);
        printf("%-34s %-8s %4d x %4d %s current kernel (%s) vs CPU %.2e, values differing from the generic in any bit %zu  %s\n", t->name, type_name(t->type), n_rows, n_in, decode ? "decode" : "prompt", few ? "few-member" : "batch", crel, differ,
               same_ok ? "ok" : "FAIL");
        ok &= same_ok;
    }
    sy_free(table);
    for (auto p : w) sy_free(p);
    sy_free(in_idx);
    sy_free(out_idx);
    sy_free(tiles);
    sy_free(x);
    sy_free(q);
    sy_free(d);
    sy_free(y);
    sy_free(yc);
    return ok;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: test_sycl_moegen model.gguf\n");
        return 2;
    }
    if (!sy_available()) {
        fprintf(stderr, "no Level Zero GPU (%s): skipped\n", sy_error());
        return 77;
    }
    gguf *g = gguf_open_first(argv[1]); // the routed experts are all in part 1 (the n-gram table part is not needed)
    // per weight type of the routed experts: the first gate (or up) matrix and the first down matrix
    std::vector<const gguf_tensor *> picks;
    for (int i = 0; i < g->n_tensors; i++) {
        const gguf_tensor *t = &g->tensors[i];
        const std::string nm = t->name;
        if (nm.find("_exps.") == std::string::npos || !generic_type(t->type)) continue;
        if (t->n_dims != 3) continue;
        const bool down = nm.find("ffn_down_exps") != std::string::npos;
        bool have = false;
        for (const gguf_tensor *p : picks) have |= p->type == t->type && (std::string(p->name).find("ffn_down_exps") != std::string::npos) == down;
        if (!have) picks.push_back(t);
    }
    if (picks.empty()) die("moegen check: no routed expert tensor in %s", argv[1]);
    int ok = 1;
    const int prompt[3] = {7, 100, 130}, one[3] = {1, 1, 1}, few[3] = {2, 3, 3};
    for (const gguf_tensor *t : picks) ok &= check_tensor(g, t, prompt, false) & check_tensor(g, t, one, true) & check_tensor(g, t, few, true);
    gguf_close(g);
    printf("%s (%zu tensors)\n", ok ? "PASS" : "FAIL", picks.size());
    return ok ? 0 : 1;
}
