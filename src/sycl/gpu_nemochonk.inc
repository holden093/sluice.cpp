// NemoChonk (Mistral 5 Nano Preview) SYCL GPU forward pass and companion MTP draft head.
// Included by src/sycl/gpu_sycl.cpp inside its anonymous namespace, after q4_decode / gpu_q4_mtp.inc.
// Uses the backend's shared mm(), block_in(), handoff(), cache_policy(), gpu_prefetch_pump(),
// and the NemoChonk / DSA kernels of src/sycl/kernels_nemochonk.h.

// Single-matrix routed expert launch (non-gated 2-part MoE).
// On GPU: uses generic kernel for low-bit IQ types (when not few-member) or sk_mm_experts.
// On non-GPU OpenCL CPU device (functional verification only): uses mv_experts when eligible,
// otherwise per-member sk_mv so all batch sizes and types run without joint_matrix.
void nc_experts_one(gpu *g, uint32_t type, const void *const *tab, int n_tiles,
                    const uint32_t *in_idx, const uint32_t *out_idx, size_t row_bytes,
                    const float *x, const int8_t *q, const float *d, float *y,
                    int n_in, int n_rows, int y_stride) {
    if (n_tiles <= 0) return;
    Acts *a = &g->a;
    static const bool on_gpu = sk_queue().get_device().is_gpu();
    if (on_gpu) {
        if (use_generic(g, type, n_tiles, n_in))
            sk_mm_experts_gen(type, tab, a->tiles, n_tiles, in_idx, out_idx, row_bytes, q, d, y, n_in, n_rows, y_stride);
        else
            sk_mm_experts(type, tab, a->tiles, n_tiles, in_idx, out_idx, row_bytes, x, q, d, y, n_in, n_rows, y_stride);
        return;
    }
    const int fmt = in_format(type);
    if (fmt != GPU_IN_FLOAT && sk_mm_experts_few(type, a->tiles, n_tiles, n_in)) {
        sk_mm_experts(type, tab, a->tiles, n_tiles, in_idx, out_idx, row_bytes, x, q, d, y, n_in, n_rows, y_stride);
        return;
    }
    const size_t xblk = (fmt == GPU_IN_Q8_0) ? 32 : 256;
    for (int ti = 0; ti < n_tiles; ti++) {
        const uint32_t grp = a->tiles[4 * ti];
        const uint32_t m0 = a->tiles[4 * ti + 1];
        const uint32_t cnt = a->tiles[4 * ti + 2];
        const void *w = tab[grp];
        for (uint32_t k = 0; k < cnt; k++) {
            const uint32_t mi = m0 + k;
            const uint32_t xi = in_idx ? in_idx[mi] : mi;
            const uint32_t yi = out_idx ? out_idx[mi] : mi;
            const float *xr = x ? x + (size_t)xi * (size_t)n_in : nullptr;
            const int8_t *qr = q ? q + (size_t)xi * (size_t)n_in : nullptr;
            const float *dr = d ? d + (size_t)xi * ((size_t)n_in / xblk) : nullptr;
            sk_mv(type, w, row_bytes, xr, qr, dr, y + (size_t)yi * (size_t)y_stride, n_in, n_rows);
        }
    }
}

void nc_gdp_gpu(gpu *g, const layer *l, const slot_state *st, const float *x, int n, float *out) {
    model *m = g->m;
    Acts *a = &g->a;
    const int h = m->ssm_groups, d = m->ssm_state, v = m->ssm_inner / h, r = m->nc.n_householder, K = m->ssm_kernel;
    const int hd = h * d, ch = h * (d + r * (d + v));
    const int keep = m->gpu_keep;
    if (keep > 0) {
        if (m->conv_bytes != (size_t)(K - 1) * (size_t)ch * sizeof(float) || m->dn_bytes != (size_t)h * (size_t)v * (size_t)d * sizeof(float))
            die("gpu: nemochonk rollback snapshot size mismatch (conv %zu, dn %zu)", m->conv_bytes, m->dn_bytes);
        if (keep > n || !st->conv_snap || !st->dn_snap)
            die("gpu: nemochonk %d rollback points for %d tokens, snapshots not allocated", keep, n);
    }
    In in = block_in(g, x, n, fmt_mask({&l->wq, &l->wk, &l->wv, &l->ssm_alpha, &l->ssm_beta, &l->wqkv_gate}));
    // Layout big1 = [qo | ko | vo] so all three projections fit inside big1 without overlapping.
    float *qo = a->big1;
    float *ko = qo + (size_t)n * (size_t)hd;
    float *vo = ko + (size_t)n * (size_t)hd * (size_t)r;
    mm(&l->wq, in, qo, n);
    mm(&l->wk, in, ko, n);
    mm(&l->wv, in, vo, n);
    sk_nc_gdp_conv_silu_l2(qo, ko, vo, st->conv_state, keep > 0 ? st->conv_snap : nullptr,
                           l->ssm_conv1d, a->big4, n, keep, h, d, v, r, K, 1e-6f);
    mm(&l->ssm_alpha, in, a->alpha, n);
    mm(&l->ssm_beta, in, a->beta, n);
    sk_nc_gdp_decay(a->alpha, l->ssm_dt, l->ssm_a, a->gamma, a->beta, a->beta, n, h, r, m->nc.ssm_decay_min);
    sk_nc_gdp_update(st->dn_state, keep > 0 ? st->dn_snap : nullptr, a->big4, a->gamma, a->beta,
                     a->big3, n, keep, h, d, v, r);
    mm(&l->wqkv_gate, in, a->big2, n);
    const int fo = in_format(l->ssm_out.t->type);
    sk_nc_gdp_gate_norm(fo != GPU_IN_FLOAT ? l->ssm_out.t->type : 0, a->big3, a->big2, l->ssm_norm,
                        a->big3, a->qbig, a->qbigd, n, h, v, m->rms_eps);
    mm(&l->ssm_out, in_one(fo, a->big3, a->qbig, a->qbigd), out, n);
}

void nc_mqa_dsa_gpu(gpu *g, const layer *l, const slot_state *st, const float *x, int n, int pos0, float *out) {
    model *m = g->m;
    Acts *a = &g->a;
    const int E = m->n_embd, H = m->n_head, HD = m->head_dim, ih = m->idx_heads, id = m->idx_dim;
    const int top_k = m->nc.idx_top_k;
    const int sparse = (pos0 + n) > top_k;
    In in = block_in(g, x, n, fmt_mask({&l->wq, &l->wk, &l->wv, &l->idx_k, sparse ? &l->idx_proj : &l->idx_k}));
    mm(&l->wq, in, a->big1, n);
    mm(&l->wk, in, a->k, n);
    mm(&l->wv, in, a->v, n);
    mm(&l->idx_k, in, a->nc_ik, n);
    sk_nc_layernorm(0, a->nc_ik, l->idx_k_norm, l->idx_k_norm_b, a->nc_ik, nullptr, nullptr, n, id, m->nc.ln_eps);
    sk_nc_kv_store(a->k, a->v, a->nc_ik, st->kv_k, st->kv_v, st->idx_raw, n, pos0, m->n_ctx, HD, id);

    if (sparse) {
        // Compute idx_proj from x BEFORE sk_nc_layernorm overwrites a->qx0 / a->qx0d for idx_q!
        mm(&l->idx_proj, in, a->nc_iw, n);
        const int fiq = in_format(l->idx_q.t->type);
        sk_nc_layernorm(fiq != GPU_IN_FLOAT ? l->idx_q.t->type : 0, x, l->idx_q_norm, l->idx_q_norm_b,
                        a->nc_xln, a->qx0, a->qx0d, n, E, m->nc.ln_eps);
        mm(&l->idx_q, in_one(fiq, a->nc_xln, a->qx0, a->qx0d), a->nc_iq, n);
        const float wscale = 1.0f / sqrtf((float)(ih * id));
        const int ld = pos0 + n;
        for (int t0 = 0; t0 < n; t0 += g->nc_dsa_chunk) {
            const int nt = (n - t0 < g->nc_dsa_chunk) ? (n - t0) : g->nc_dsa_chunk;
            sk_nc_dsa_score(a->nc_iq + (size_t)t0 * (size_t)ih * (size_t)id,
                            a->nc_iw + (size_t)t0 * (size_t)ih,
                            st->idx_raw, g->nc_scores, nt, pos0 + t0, ld, ld, ih, id, wscale);
            sk_nc_dsa_topk(g->nc_scores,
                           g->nc_cells + (size_t)t0 * (size_t)top_k,
                           g->nc_cnt + t0, nt, pos0 + t0, ld, top_k);
        }
        sk_nc_attn_mqa16(a->big1, st->kv_k, st->kv_v, g->nc_cells, g->nc_cnt, a->big3, g->nc_attn_ws, n, pos0, m->n_ctx, top_k);
    } else {
        sk_nc_attn_mqa16(a->big1, st->kv_k, st->kv_v, nullptr, nullptr, a->big3, g->nc_attn_ws, n, pos0, m->n_ctx, 0);
    }
    const int fo = in_format(l->wo.t->type);
    if (fo != GPU_IN_FLOAT) quant_fmt(fo, a->big3, n, H * HD, a->qbig, a->qbigd);
    mm(&l->wo, in_one(fo, a->big3, a->qbig, a->qbigd), out, n);
}

void nc_dense_ffn_gpu(gpu *g, const layer *l, const float *x, int n, float *out) {
    model *m = g->m;
    Acts *a = &g->a;
    const int F = l->ffn_up.n_out;
    In in = block_in(g, x, n, fmt_mask({&l->ffn_up}));
    mm(&l->ffn_up, in, a->sh_up, n);
    const int fd = in_format(l->ffn_down.t->type);
    if (fd == GPU_IN_FLOAT)
        sk_nc_relu_sqr_clamp(a->sh_up, a->sh_hid, (size_t)n * (size_t)F, m->nc.relu_clamp);
    else
        sk_nc_relu_sqr_clamp_quant(l->ffn_down.t->type, a->sh_up, a->sh_hid, a->qshid, a->qshidd, (size_t)n * (size_t)F, m->nc.relu_clamp);
    mm(&l->ffn_down, in_one(fd, a->sh_hid, a->qshid, a->qshidd), out, n);
}

void nc_moe_gpu(gpu *g, const layer *l, int il, int si, const float *x_shared, const float *x_routed, int n, float *out) {
    model *m = g->m;
    Acts *a = &g->a;
    const int D = m->n_embd, E_exp = m->n_expert, K = m->n_used, d_lat = m->nc.moe_latent, F = l->up_shexp.n_out;
    const float limit = m->nc.relu_clamp;

    In in_r = block_in(g, x_routed, n, fmt_mask({&l->gate_inp, &l->ffn_latent_down}));
    mm(&l->gate_inp, in_r, a->logits_r, n);
    sk_nc_route(a->logits_r, l->exp_probs_b, a->ids, a->weights, n, E_exp, K,
                m->nc.router_bias_on_logits, m->nc.exp_weights_norm, m->nc.exp_weights_scale);
    mm(&l->ffn_latent_down, in_r, a->nc_lat_in, n);
    const int fup = in_format(l->type_up);
    if (fup != GPU_IN_FLOAT) quant_fmt(fup, a->nc_lat_in, n, d_lat, a->qx, a->qxd);
    sk_wait();
    const int n_tiles = handoff(g, il, si, n, 0);

    // Routed up -> clamped ReLU^2 (+ quant) -> routed down
    nc_experts_one(g, l->type_up, a->tab_up, n_tiles, a->mem_tok, a->mem_row, l->row_up,
                   fup == GPU_IN_FLOAT ? a->nc_lat_in : nullptr, a->qx, a->qxd, a->gate, d_lat, F, F);
    const int fdn = in_format(l->type_down);
    if (fdn == GPU_IN_FLOAT)
        sk_nc_relu_sqr_clamp(a->gate, a->hid, (size_t)n * (size_t)K * (size_t)F, limit);
    else
        sk_nc_relu_sqr_clamp_quant(l->type_down, a->gate, a->hid, a->qhid, a->qhidd, (size_t)n * (size_t)K * (size_t)F, limit);
    nc_experts_one(g, l->type_down, a->tab_down, n_tiles, a->mem_row, a->mem_row, l->row_down,
                   fdn == GPU_IN_FLOAT ? a->hid : nullptr, a->qhid, a->qhidd, a->down, F, d_lat, d_lat);

    // Combine top-K latent outputs + RMSNorm (+ fused quant for ffn_latent_up)
    const int flu = in_format(l->ffn_latent_up.t->type);
    sk_nc_combine_norm(flu != GPU_IN_FLOAT ? l->ffn_latent_up.t->type : 0, a->down, a->weights, l->ffn_routed_norm,
                       a->nc_lat_out, a->qbig, a->qbigd, n, K, d_lat, m->rms_eps);
    mm(&l->ffn_latent_up, in_one(flu, a->nc_lat_out, a->qbig, a->qbigd), a->nc_routed, n);

    // Shared expert on x_shared (post-mixer residual)
    In in_s = block_in(g, x_shared, n, fmt_mask({&l->up_shexp}));
    mm(&l->up_shexp, in_s, a->sh_up, n);
    const int fsd = in_format(l->down_shexp.t->type);
    if (fsd == GPU_IN_FLOAT)
        sk_nc_relu_sqr_clamp(a->sh_up, a->sh_hid, (size_t)n * (size_t)F, limit);
    else
        sk_nc_relu_sqr_clamp_quant(l->down_shexp.t->type, a->sh_up, a->sh_hid, a->qshid, a->qshidd, (size_t)n * (size_t)F, limit);
    mm(&l->down_shexp, in_one(fsd, a->sh_hid, a->qshid, a->qshidd), a->sh_down, n);

    sk_nc_add(a->sh_down, a->nc_routed, out, (size_t)n * (size_t)D);
    if (g->q4_pf_on && si >= 0) gpu_prefetch_pump(m, si, g->q4_pf_n, g->q4_pf_nout);
    sk_wait();
    if (si >= 0) ec_release(m->caches[m->visit_cache[si]]);
}

void nc_prefetch_setup(gpu *g, int n, int n_output) {
    model *m = g->m;
    g->q4_pf_on = 0;
    if (g->no_prefetch || m->n_caches == 0) return;
    const bool reads_ahead = n >= g->q4_pf_min;
    cache_policy(m);
    for (int ic = 0; ic < m->n_caches; ic++) ec_set_quota(m->caches[ic], reads_ahead && g->cache_quota[ic]);
    if (!reads_ahead) return;
    const int L = m->n_layer, NS = m->n_sched;
    for (size_t i = 0; i < (size_t)L * (size_t)m->n_expert; i++) g->key[i] = sk_order_key(m->expert_counts[i], g->heat[i]);
    for (int il = 0; il < L; il++)
        if (m->layer_cache[il] >= 0)
            ec_set_key(m->caches[m->layer_cache[il]], m->layer_local[il], &g->key[(size_t)il * (size_t)m->n_expert]);
    for (int ic = 0; ic < m->n_caches; ic++) ec_expect_next(m->caches[ic], 0);
    memset(g->issued, 0, (size_t)NS);
    g->pf0_seq = g->wait0_seq = 0;
    g->q4_pf_on = 1;
    g->q4_pf_n = n;
    g->q4_pf_nout = n_output;
    gpu_prefetch_pump(m, -1, n, n_output);
}

void nc_decode(model *m, const int *tokens, int n, int n_output) {
    gpu *g = m->gpu;
    Acts *a = &g->a;
    const int D = m->n_embd, S = m->nc.n_stream, pos0 = m->n_past;
    const size_t row = (size_t)S * (size_t)D;
    if (m->gpu_keep > 0 && n >= SK_MM_MIN_N) die("gpu: nemochonk rollback decode of %d tokens (must be < %d)", n, SK_MM_MIN_N);
    if (n < 1 || n > m->n_ubatch || n_output < 1 || n_output > n || pos0 + n > m->n_ctx)
        die("gpu: nemochonk batch of %d tokens (%d outputs) at %d (ubatch %d, context %d)", n, n_output, pos0, m->n_ubatch, m->n_ctx);
    const double t0 = now_sec();
    m->n_kept = 0;
    m->n_h = 0;
    m->gpu_logits = 0;
    sk_wait();
    for (int t = 0; t < n; t++) m->kv_tokens[pos0 + t] = tokens[t];
    nc_prefetch_setup(g, n, n_output);

    gpu_sycl_embed(m->embd_type, m->embd_fd, m->embd_off, m->embd_row, tokens, n, D, a->cur);
    for (int t = 0; t < n; t++)
        for (int s = 0; s < S; s++)
            memcpy(a->res + (size_t)t * row + (size_t)s * (size_t)D, a->cur + (size_t)t * (size_t)D, (size_t)D * sizeof(float));

    for (int il = 0; il < m->n_layer; il++) {
        sk_layer = il;
        const layer *l = &m->layers[il];
        const slot_state *st = &m->slots[m->sched[il].slot];
        sk_nc_hc_read_norm(0, a->res, l->hc_attn_read, l->attn_norm, a->mixed, nullptr, nullptr, n, D, m->rms_eps);
        // Shortcut MoE reads from the PRE-mixer residual streams
        if (l->nc_is_moe)
            sk_nc_hc_read_norm(0, a->res, l->hc_moe_read, l->ffn_pre_exp_norm, a->post, nullptr, nullptr, n, D, m->rms_eps);
        if (l->recurrent) nc_gdp_gpu(g, l, st, a->mixed, n, a->blk);
        else nc_mqa_dsa_gpu(g, l, st, a->mixed, n, pos0, a->blk);
        sk_nc_hc_write(a->res, l->hc_attn_mix, l->hc_attn_write, a->blk, n, D);

        if (l->nc_has_ffn) {
            const int crop = (il == m->n_layer - 1 && !m->dbg_layer) ? (n - n_output) : 0;
            const int fn = n - crop;
            float *res_f = a->res + (size_t)crop * row;
            sk_nc_hc_read_norm(0, res_f, l->hc_ffn_read, l->ffn_norm, a->mixed, nullptr, nullptr, fn, D, m->rms_eps);
            if (l->nc_is_moe) nc_moe_gpu(g, l, il, il, a->mixed, a->post + (size_t)crop * (size_t)D, fn, a->blk);
            else nc_dense_ffn_gpu(g, l, a->mixed, fn, a->blk);
            sk_nc_hc_write(res_f, l->hc_ffn_mix, l->hc_ffn_write, a->blk, fn, D);
        }

        if (m->dbg_layer) {
            sk_wait();
            for (int t = 0; t < n; t++) {
                const float *st_t = a->res + (size_t)t * row;
                for (int j = 0; j < D; j++) {
                    float vals[3] = {st_t[j], st_t[D + j], st_t[2 * D + j]};
                    fwrite(vals, sizeof(float), 3, m->dbg_layer);
                }
            }
        }
    }

    sk_nc_hc_read_norm(0, a->res + (size_t)(n - n_output) * row, m->hc_head_read, m->output_norm, a->hout, nullptr, nullptr, n_output, D, m->rms_eps);
    if (n_output <= GPU_LOGIT_ROWS) {
        const int fmt = in_format(m->output.t->type);
        if (fmt != GPU_IN_FLOAT) quant_fmt(fmt, a->hout, n_output, D, a->qh, a->qhd);
        mm(&m->output, in_one(fmt, a->hout, a->qh, a->qhd), a->logits, n_output);
        m->gpu_logits = n_output;
    }
    sk_wait();
    m->h = a->hout;
    m->n_h = n_output;
    m->hid = NULL;
    m->n_past = pos0 + n;
    m->n_kv_valid = m->n_past;
    m->t.gpu += now_sec() - t0;
}

bool nc_mtp_gpu_on() {
    static const bool on = getenv("SLUICE_NC_MTP_GPU") == nullptr || strcmp(getenv("SLUICE_NC_MTP_GPU"), "0") != 0;
    return on;
}

bool nc_mtp_gpu_usable(const model *m) {
    if (!nc_mtp_gpu_on() || !m->nc.enabled || !m->mtp) return false;
    const layer *l = &m->layers[m->head];
    for (const matrix *w : std::initializer_list<const matrix *>{
             &m->eh_proj, &m->output, &l->wq, &l->wk, &l->wv, &l->wo,
             &l->idx_q, &l->idx_k, &l->idx_proj, &l->gate_inp,
             &l->ffn_latent_down, &l->ffn_latent_up, &l->up_shexp, &l->down_shexp})
        if (w->t && !type_ok(w->t->type)) return false;
    if (expert_refusal(UINT32_MAX, l->type_up, l->type_down)) return false;
    return true;
}

int nc_mtp_gpu(model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits) {
    gpu *g = m->gpu;
    if (!g || !m->nc.enabled || !m->mtp) return 0;
    const int D = m->n_embd, pos0 = m->mtp_past;
    if (n < 1 || n > m->n_ubatch || pos0 + n > m->n_ctx) return 0;
    if (!nc_mtp_gpu_usable(m)) return 0;
    const layer *l = &m->layers[m->head];
    Acts *a = &g->a;
    const model_timers saved = m->t;
    const double t0 = now_sec();
    sk_wait();
    g->q4_pf_on = 0;
    sk_layer = m->head;

    gpu_sycl_embed(m->embd_type, m->embd_fd, m->embd_off, m->embd_row, tokens, n, D, a->cur);
    memcpy(a->res, h_in, (size_t)n * (size_t)D * sizeof(float));
    const int fe = in_format(m->eh_proj.t->type);
    sk_nc_eh_concat(fe != GPU_IN_FLOAT ? m->eh_proj.t->type : 0, a->cur, a->res, m->enorm, m->hnorm,
                    a->mtp_cat, a->mtp_q, a->mtp_qd, n, D, m->rms_eps);
    mm(&m->eh_proj, in_one(fe, a->mtp_cat, a->mtp_q, a->mtp_qd), a->blk, n);

    sk_rms pa = rms_rows(a->blk, a->mixed, l->attn_norm, D, m->rms_eps, n);
    sk_rmsnorm(&pa);
    nc_mqa_dsa_gpu(g, l, &m->slots[m->head_slot], a->mixed, n, pos0, a->attn);

    // residual = x (a->blk) + attn (a->attn) -> a->cur; norm with ffn_norm -> a->mixed
    sk_rms pf = rms_rows(a->blk, a->mixed, l->ffn_norm, D, m->rms_eps, n);
    pf.add = a->attn;
    pf.sum = a->cur;
    sk_rmsnorm(&pf);

    const float *routed = a->mixed;
    if (l->ffn_pre_exp_norm) {
        sk_rms pr = rms_rows(a->blk, a->post, l->ffn_pre_exp_norm, D, m->rms_eps, n);
        sk_rmsnorm(&pr);
        routed = a->post;
    }
    nc_moe_gpu(g, l, m->head, -1, a->mixed, routed, n, a->blk);

    // h_out = rmsnorm(residual (a->cur) + ff (a->blk), shared_head_norm) -> a->hout
    sk_rms ph = rms_rows(a->cur, a->hout, m->shared_head_norm, D, m->rms_eps, n);
    ph.add = a->blk;
    ph.sum = a->sa;
    sk_rmsnorm(&ph);
    sk_wait();
    memcpy(h_out, a->hout, (size_t)n * (size_t)D * sizeof(float));

    if (logits) {
        const int fo = in_format(m->output.t->type);
        const float *last_h = a->hout + (size_t)(n - 1) * (size_t)D;
        if (fo != GPU_IN_FLOAT) quant_fmt(fo, last_h, 1, D, a->qh, a->qhd);
        mm(&m->output, in_one(fo, last_h, a->qh, a->qhd), a->mtp_logits, 1);
        sk_wait();
        memcpy(logits, a->mtp_logits, (size_t)m->n_vocab * sizeof(float));
    }
    m->mtp_past += n;
    m->n_h = 0;
    m->hid = NULL;
    m->t = saved;
    m->t.mtp += now_sec() - t0;
    return 1;
}
