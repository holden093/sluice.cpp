#pragma once
// The k largest of score[0..n) by index into tmp[0..k) (tmp has n entries), as libstdc++'s std::partial_sort with a "greater score" comparison selects them: the same set,
// ties included (the order of the k is not the reference's). k > n is clamped to n.
#ifdef __cplusplus
extern "C" {
#endif
void model_topk(const float *score, int n, int k, int *tmp);
#ifdef __cplusplus
}
#endif
