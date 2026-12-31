#pragma once
#include "mmproj_internal.h"
#include "ze_graph_ext_min.h"

#include <stddef.h>
#include <stdint.h>

/* Build an OpenVINO IR v11 NGRAPH_LITE buffer for a contiguous chunk of
 * qwen3vl_merger ViT transformer layers [layer_start .. layer_start + n_layers - 1].
 *
 * Graph inputs (FP16):
 *   0: x         [1, S, D]
 *   1: rope_cos  [1, 1, S, d_head/2]
 *   2: rope_sin  [1, 1, S, d_head/2]
 *   3: attn_mask [1, 1, S, S]         (additive mask: 0 for real keys, negative for pad)
 * Graph output (FP16):
 *   0: y         [1, S, D]
 *
 * Caller frees *out_buf with free(). Returns 0 on success, -1 on error. */
int mmproj_ov_build_vit_chunk(const mmproj *mp,
                              int layer_start,
                              int n_layers,
                              int64_t S,
                              int use_sdpa,
                              mp_ze_graph_compiler_version_info_t cver,
                              uint8_t **out_buf,
                              size_t *out_len,
                              char *err,
                              size_t errsz);
