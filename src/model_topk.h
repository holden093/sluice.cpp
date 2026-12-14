#pragma once
// The k first entries of the total order (score descending, index ascending) of score[0..n), by index into tmp[0..k) in no particular order (tmp has n
// entries); no NaN and no -0 among the scores. k > n is clamped to n. The GPU's selection has the same rule.
#ifdef __cplusplus
extern "C" {
#endif
void model_topk(const float *score, int n, int k, int *tmp);
#ifdef __cplusplus
}
#endif
