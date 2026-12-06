// The top-k of the qwen4exp indexer as the reference takes it: std::partial_sort(first, first + k, last, [&](a, b) { return score[a] > score[b]; }) of libstdc++ over the
// indices of the scores, replicated step by step, so that equal scores at the boundary of the selection keep the entries the reference keeps. No dependency on the model
// (tests/test_q4_topk.cpp compares it with std::partial_sort itself).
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
    make_heap_(tmp, k, &c); // __heap_select(first, middle, last)
    for (int i = k; i < n; i++) {
        if (COMP(&c, tmp[i], tmp[0])) { // __pop_heap(first, middle, i): the entry takes the root's place, the root goes to i
            const int value = tmp[i];
            tmp[i] = tmp[0];
            adjust_heap(tmp, 0, k, value, &c);
        }
    }
    // (partial_sort then sorts the heap: the order of the picks is of no consequence here)
}

