// The top-k of the qwen4exp indexer: the k first entries of the total order (score descending, block id ascending), the same rule as the GPU's selection
// (lp_idx_topk, src/sycl/kernels_lp.hpp). The scores are sums of relu from +0: no NaN and no -0, so float order is the GPU's key order. The set is fixed by
// the rule, not by the algorithm: a heap finds the k-th largest score (the loop of libstdc++'s std::partial_sort), then, when not every entry equal to it
// is kept, the lowest ids among them are taken. The reference (llama.cpp) keeps the entries std::partial_sort itself keeps at equal scores, so the two can
// differ there. No dependency on the model (tests/test_q4_topk.cpp).
#include "model_topk.h"


typedef struct { const float *d; } cmp_ctx;
// comp(a, b): a ranks before b (a larger score)
#define COMP(c, a, b) ((c)->d[(a)] > (c)->d[(b)])

// libstdc++ bits/stl_heap.h: __adjust_heap with __push_heap, over int indices.
static void adjust_heap(int *first, long hole, long len, int value, const cmp_ctx *c) {
    const long top = hole;
    long second = hole;
    while (second < (len - 1) / 2) {
        second = 2 * (second + 1);
        if (COMP(c, first[second], first[second - 1])) second--;
        first[hole] = first[second];
        hole = second;
    }
    if ((len & 1) == 0 && second == (len - 2) / 2) {
        second = 2 * (second + 1);
        first[hole] = first[second - 1];
        hole = second - 1;
    }
    long parent = (hole - 1) / 2;
    while (hole > top && COMP(c, first[parent], value)) {
        first[hole] = first[parent];
        hole = parent;
        parent = (hole - 1) / 2;
    }
    first[hole] = value;
}

static void make_heap_(int *first, long len, const cmp_ctx *c) {
    if (len < 2) return;
    long parent = (len - 2) / 2;
    for (;;) {
        const int value = first[parent];
        adjust_heap(first, parent, len, value, c);
        if (parent == 0) return;
        parent--;
    }
}

void model_topk(const float *score, int n, int k, int *tmp) {
    const cmp_ctx c = {score};
    for (int j = 0; j < n; j++) tmp[j] = j;
    if (k <= 0) return;
    if (k > n) k = n;
    make_heap_(tmp, k, &c);
    for (int i = k; i < n; i++) {
        if (COMP(&c, tmp[i], tmp[0])) { // the entry takes the root's place, the root goes to i
            const int value = tmp[i];
            tmp[i] = tmp[0];
            adjust_heap(tmp, 0, k, value, &c);
        }
    }
    // the tie rule. The root is the k-th largest score; unless every entry equal to it is kept, take the larger ones and then the lowest ids equal to it.
    // (The order of the picks is of no consequence: the caller sorts them by block.)
    const float kth = score[tmp[0]];
    int all = 0, kept = 0;
    for (int i = 0; i < n; i++) all += score[i] == kth;
    for (int j = 0; j < k; j++) kept += score[tmp[j]] == kth;
    if (all == kept) return;
    int m = 0;
    for (int i = 0; i < n; i++) if (score[i] > kth) tmp[m++] = i;
    for (int i = 0; m < k; i++) if (score[i] == kth) tmp[m++] = i;
}

