// Q4.9f-c-draft: qwen4exp's MTP head on the GPU (the CPU twin is model_q4_mtp_forward, src/model_qwen4.c). THIS FILE IS INCLUDED by gpu_sycl.cpp, inside its anonymous namespace, after q4_decode: it uses the backend's own
// mm, quant_fmt, Q4Run, q4_hc_mix and q4_layer_run. Switches (both read once): the head runs here unless SLUICE_Q4_MTP_GPU=0 (then on the CPU); SLUICE_Q4_MTP_VOCAB=K (K > 0, off by default; only with the head here) drafts over the K tokens
// the head of THIS model has seen most (decayed counts, per model, cleared when the head's sequence starts over: mtp_vocab.h) instead of the whole vocabulary.
//
// One call is one head pass over n tokens (the draft loop's step, its catch-up over the verified rows, the prompt's positions): the input of each stream is built on the host exactly as the CPU does it (the token's
// embedding row normed with enorm, the stream's row of h normed with its hnorm: 4 * n rows of 2 * D values in a->mtp_cat, a few KB of work), then on the GPU: eh_proj over the n * hc rows into the residual a->res,
// the head layer through q4_layer_run (its KV slot, the indexer's keys by the GPU kernels as for any attention layer (Q4.10i), the MoE on the head's resident experts), and, for the logits, the head mixer on the last row and output.weight
// (the whole matrix, or the rows of the reduced vocabulary). The head's expert weights are resident (map_shared, imported with the rest): no cache visit, no read. (Most bytes of a step are output.weight's, not the head's layer: docs/dev/gpu-backend.md.)
// THE SHORT PASS (F2): a call with h_out NULL wants only the head's state after the tokens (mtp_catchup, model.c: the prompt's positions and the verified rows of a round, whose head output nobody reads).
// It writes exactly what the full pass writes into the head's slot (the K and V cells, the raw and pooled indexer keys, idx_pooled) and advances mtp_past, with the full pass's kernels on the same inputs
// (q4_head_cells), and skips the rest of the layer: the queries, the selection, the attention, the FFN side's mixer and the MoE. A call that asks for h_out runs the full layer, with or without logits.
// SLUICE_Q4_MTP_FULL_CATCHUP=1 (exactly 1, read once) runs the full layer for h_out NULL too, as before F2: the reference the short pass is compared with. The head's experts are counted (m->head_used) only
// by the passes that run its MoE.
// A call the GPU cannot take (context past the dense attention's reach, a weight type without a kernel, a batch above the ubatch) returns 0 and the CPU head runs: both write the same slot and state.

// tests only (gpu_sycl_q4_mtp_tap): a callback that sees the head's stages: "mtp_eh" (the residual [n][hc * D] after eh_proj), "mtp_layer" (after the head layer), "mtp_head_h" ([1][D], the head mixer's output) and
// "mtp_logits" ([1][V], or [1][K] for the reduced vocabulary: the values of its rows, in the order of gpu_sycl_q4_mtp_subset).
gpu_q4_tap_fn g_mtp_tap = nullptr;
void *g_mtp_tap_ctx = nullptr;
void mtp_tap(const char *name, float *data, int n, int width) {
    if (!g_mtp_tap) return;
    sk_wait();
    g_mtp_tap(g_mtp_tap_ctx, name, -1, data, n, width);
}

bool mtp_gpu_on() {
    static const bool on = getenv("SLUICE_Q4_MTP_GPU") == nullptr || strcmp(getenv("SLUICE_Q4_MTP_GPU"), "0") != 0;
    return on;
}
// The head runs on the GPU: not switched off, and the kernels take the types of its matrices and experts (else every pass falls to the CPU head).
bool mtp_gpu_usable(const model *m) {
    if (!mtp_gpu_on()) return false;
    const layer *l = &m->layers[m->head];
    for (const matrix *w : std::initializer_list<const matrix *>{&m->eh_proj, &m->mtp_hc_down, &m->mtp_hc_up, &m->output, &l->hc_attn_down, &l->hc_attn_up, &l->hc_ffn_down, &l->hc_ffn_up, &l->gate_inp, &l->gate_inp_shexp, &l->gate_shexp, &l->up_shexp,
                            &l->down_shexp, &l->wq, &l->wk, &l->wv, &l->wo})
        if (w->t && !type_ok(w->t->type)) return false;
    if (expert_refusal(l->type_gate, l->type_up, l->type_down)) return false;
    return true;
}
bool mtp_full_catchup() {
    static const bool full = getenv("SLUICE_Q4_MTP_FULL_CATCHUP") != nullptr && strcmp(getenv("SLUICE_Q4_MTP_FULL_CATCHUP"), "1") == 0;
    return full;
}
int mtp_vocab_k(const model *m) {
    static int k = -1;
    if (k < 0) {
        const char *v = getenv("SLUICE_Q4_MTP_VOCAB");
        k = 0;
        if (v && *v) {
            char *end = nullptr;
            errno = 0;
            const long x = strtol(v, &end, 10);
            if (*end || errno == ERANGE || x < 0 || x > INT_MAX) die("SLUICE_Q4_MTP_VOCAB='%s': the size of the draft vocabulary must be a whole number from 0 (the whole vocabulary) up", v);
            k = (int)x;
        }
    }
    return k >= m->n_vocab ? 0 : k; // a subset as large as the vocabulary is the vocabulary
}

// The reduced vocabulary's state is PER MODEL: one MtpVocabGpu in the model's gpu struct (g->mtp_vocab), sized from that model's n_vocab, cleared when the head's sequence starts over (src/sycl/mtp_vocab.h states the
// rule and the scope), its row copy freed by gpu_destroy. The host-only part is MtpVocab; the compact copy of the subset's rows of output.weight lives here (device-visible memory).
struct MtpVocabGpu {
    MtpVocab v;
    uint8_t *rows = nullptr;
    size_t rows_bytes = 0;
};
MtpVocabGpu &mv_of(gpu *g) {
    if (!g->mtp_vocab) g->mtp_vocab = new MtpVocabGpu();
    return *static_cast<MtpVocabGpu *>(g->mtp_vocab);
}
void mtp_vocab_release(gpu *g) { // gpu_destroy: the queue is drained by the caller
    MtpVocabGpu *mv = static_cast<MtpVocabGpu *>(g->mtp_vocab);
    if (!mv) return;
    if (mv->rows) sy_free(mv->rows);
    delete mv;
    g->mtp_vocab = nullptr;
}
// The subset's rows of output.weight, copied into mv.rows (device-visible); the previous copy may still be read by an enqueued product.
void mtp_vocab_rows(const model *m, MtpVocabGpu &mv) {
    const uint32_t type = m->output.t->type;
    const size_t K = mv.v.ids.size();
    sk_wait();
    if (gguf_is_xe2(type)) {
        const size_t rp0 = xe2_plane_row_bytes(type, 0, m->output.n_in);
        const size_t rp1 = xe2_plane_row_bytes(type, 1, m->output.n_in);
        const size_t rp2 = xe2_plane_row_bytes(type, 2, m->output.n_in);
        const size_t o1 = (size_t)xe2_align_up(K * rp0, 64);
        const size_t o2 = o1 + (size_t)xe2_align_up(K * rp1, 64);
        const size_t need = rp2 ? o2 + K * rp2 : o1 + K * rp1;
        if (need > mv.rows_bytes) {
            if (mv.rows) sy_free(mv.rows);
            mv.rows = (uint8_t *)sy_alloc_shared(need);
            if (!mv.rows) die("gpu: the draft vocabulary's %zu bytes of output rows failed", need);
            mv.rows_bytes = need;
        }
        for (size_t i = 0; i < K; i++) {
            const size_t id = (size_t)mv.v.ids[i];
            memcpy(mv.rows + i * rp0, m->output.plane[0] + id * rp0, rp0);
            memcpy(mv.rows + o1 + i * rp1, m->output.plane[1] + id * rp1, rp1);
            if (rp2) memcpy(mv.rows + o2 + i * rp2, m->output.plane[2] + id * rp2, rp2);
        }
        return;
    }
    const size_t rb = m->output.row_bytes, need = K * rb;
    if (need > mv.rows_bytes) {
        if (mv.rows) sy_free(mv.rows);
        mv.rows = (uint8_t *)sy_alloc_shared(need);
        if (!mv.rows) die("gpu: the draft vocabulary's %zu bytes of output rows failed", need);
        mv.rows_bytes = need;
    }
    for (size_t i = 0; i < K; i++) memcpy(mv.rows + i * rb, m->output.data + (size_t)mv.v.ids[i] * rb, rb);
}

// A pass that starts a new sequence of the head (epoch changed by the draft reset / a checkpoint load / a cache fill, or head position 0) or finds counts of another vocabulary size clears the state first.
void mtp_vocab_session(const model *m, int pos0, MtpVocabGpu &mv) {
    if (!mv.v.current(m->n_vocab, m->mtp_epoch) || pos0 == 0) mv.v.reset(m->n_vocab, m->mtp_epoch);
}

// The short pass over the head's layer, a->res [n][hc][D] in: the first part of q4_layer_run (the attention side's mixer, the indexer's keys) and of q4_attention (K and V up to the write of the cells).
void q4_head_cells(gpu *g, int n, int pos0) {
    model *m = g->m;
    Acts *a = &g->a;
    const int il = m->head;
    sk_layer = il; // the GPU failure and guard messages name it
    const layer *l = &m->layers[il];
    const slot_state *st = &m->slots[m->head_slot];
    const Q4Run r = {g, il, n, nullptr, nullptr, nullptr, !getenv("SLUICE_HC_UNFUSED")};
    if (g->q4_delay_iters > 0) sk_test_spin(reinterpret_cast<int *>(a->sh_g), g->q4_delay_iters); // tests only, as in q4_layer_run
    q4_hc_mix(r, l->hc_attn_norm, &l->hc_attn_down, &l->hc_attn_up, m->hc, a->res, a->mixed, a->inject);
    if (l->idx_k.t) q4_idx_keys(g, il, st, a->mixed, n, pos0);
    q4_attention(r, l, st, pos0, a->mixed, nullptr);
}

// 1 when the GPU ran the pass (h_out, logits and the head's position are the CPU path's), 0 when it cannot and the caller runs the CPU head.
// h_out NULL (then logits is NULL too): the caller needs the head's state only, and the short pass runs (see the top of this file); 0 means the same as for a full pass.
int q4_mtp_gpu(model *m, const int *tokens, const float *h_in, int n, float *h_out, float *logits) {
    gpu *g = m->gpu;
    if (!g || !m->hc || !m->mtp) return 0;
    const int hc = m->hc, D = m->n_embd, pos0 = m->mtp_past;
    const size_t row = (size_t)hc * (size_t)D;
    char why[300];
    if (!h_out && logits) die("gpu: the MTP head's logits need its full pass");
    if (n < 1 || n > m->n_ubatch || pos0 + n > m->n_ctx || q4_over_budget(m, pos0, n, why, sizeof why)) return 0;
    if (!mtp_gpu_usable(m)) return 0;
    const layer *l = &m->layers[m->head];
    Acts *a = &g->a;
    const model_timers saved = m->t;
    const double t0 = now_sec();
    sk_wait(); // nothing of an earlier batch is pending; the host writes the input rows next
    g->plast = t0;
    g->q4s = {};
    g->q4_pf_on = 0; // the head's experts are resident: no read-ahead, no cache visit
    g->q4_batch_n = n;
    g->q4_delay_iters = getenv("SLUICE_TEST_Q4_DELAY_ITERS") ? atoi(getenv("SLUICE_TEST_Q4_DELAY_ITERS")) : 0;
    for (int t = 0; t < n; t++) model_rope_table(m, (m->rope_pos - m->n_past) + pos0 + t, a->rope + (size_t)t * (size_t)m->n_rot);
    // the input of each stream, as model_q4_mtp_forward builds it
    if (gguf_is_xe2(m->embd_type))
        for (int t = 0; t < n; t++) model_read_embed_row(m, tokens[t], a->cur + (size_t)t * (size_t)D);
    else
        gpu_sycl_embed(m->embd_type, m->embd_fd, m->embd_off, m->embd_row, tokens, n, D, a->cur);
    std::vector<float> en((size_t)D);
    for (int t = 0; t < n; t++) {
        model_rms_norm_mul(D, en.data(), a->cur + (size_t)t * (size_t)D, m->enorm, m->rms_eps);
        for (int s = 0; s < hc; s++) {
            float *r = a->mtp_cat + ((size_t)t * (size_t)hc + (size_t)s) * (size_t)D * 2;
            memcpy(r, en.data(), (size_t)D * sizeof(float));
            model_rms_norm_mul(D, r + D, h_in + ((size_t)t * (size_t)hc + (size_t)s) * (size_t)D, m->hnorm + (size_t)s * (size_t)D, m->rms_eps);
        }
    }
    const int rows = n * hc, fe = in_format(m->eh_proj.t->type);
    if (fe != GPU_IN_FLOAT) quant_fmt(fe, a->mtp_cat, rows, 2 * D, a->mtp_q, a->mtp_qd);
    mm(&m->eh_proj, in_one(fe, a->mtp_cat, a->mtp_q, a->mtp_qd), a->res, rows);
    mtp_tap("mtp_eh", a->res, n, (int)row);
    if (q4_idx_on_gpu(m, l)) { // the head layer's indexer keys are GPU kernels too (Q4.10i): the rope rows of the blocks its slot pools (no kernel reads them yet)
        int first_new, nb_total;
        q4_idx_range(m, &m->slots[m->head_slot], n, pos0, &first_new, &nb_total);
        q4_idx_rope_rows(g, first_new, nb_total);
    }
    if (!h_out && !mtp_full_catchup()) {
        q4_head_cells(g, n, pos0);
        sk_wait();
    } else {
        q4_layer_run(g, m->head, -1, n, pos0, 0, nullptr, nullptr, nullptr);
        sk_wait();
        mtp_tap("mtp_layer", a->res, n, (int)row);
        std::vector<float> unread(h_out ? 0 : (size_t)n * row); // the reference pass does the work of before F2, the copy of the unread output included
        memcpy(h_out ? h_out : unread.data(), a->res, (size_t)n * row * sizeof(float));
    }
    if (logits) {
        const Q4Run rh = {g, -1, 1, nullptr, nullptr, nullptr, !getenv("SLUICE_HC_UNFUSED")};
        q4_hc_mix(rh, m->mtp_hc_norm, &m->mtp_hc_down, &m->mtp_hc_up, 0, a->res + (size_t)(n - 1) * row, a->mtp_hout, nullptr);
        mtp_tap("mtp_head_h", a->mtp_hout, 1, D);
        const int fo = in_format(m->output.t->type), V = m->n_vocab, K = mtp_vocab_k(m);
        if (fo != GPU_IN_FLOAT) quant_fmt(fo, a->mtp_hout, 1, D, a->qh, a->qhd);
        const In in = in_one(fo, a->mtp_hout, a->qh, a->qhd);
        if (K > 0) {
            MtpVocabGpu &mv = mv_of(g);
            mtp_vocab_session(m, pos0, mv);
            const bool counted = mv.v.see(tokens, n); // a token outside the vocabulary would already have failed in the embedding; counted is for the bound
            if (counted && mv.v.due()) { mv.v.pick(K); mtp_vocab_rows(m, mv); }
            if (!mv.v.built) die("gpu: the draft vocabulary was not built");
            matrix sub = m->output;
            sub.n_out = K;
            sub.data = mv.rows;
            if (gguf_is_xe2(m->output.t->type)) {
                const uint32_t ot = m->output.t->type;
                const size_t rp0 = xe2_plane_row_bytes(ot, 0, m->output.n_in);
                const size_t rp1 = xe2_plane_row_bytes(ot, 1, m->output.n_in);
                const size_t rp2 = xe2_plane_row_bytes(ot, 2, m->output.n_in);
                const size_t o1 = (size_t)xe2_align_up((size_t)K * rp0, 64);
                const size_t o2 = o1 + (size_t)xe2_align_up((size_t)K * rp1, 64);
                sub.plane[0] = mv.rows;
                sub.plane[1] = mv.rows + o1;
                sub.plane[2] = rp2 ? mv.rows + o2 : nullptr;
            }
            mm(&sub, in, a->mtp_logits, 1);
            if (g->lora) gpu_lora_apply_rows(g, m->output.t->name, a->mtp_hout, a->mtp_logits, 1, K, mv.v.ids.data());
            mtp_tap("mtp_logits", a->mtp_logits, 1, K);
            sk_wait();
            for (int i = 0; i < V; i++) logits[i] = -INFINITY;
            for (int i = 0; i < K; i++) logits[mv.v.ids[(size_t)i]] = a->mtp_logits[i];
        } else {
            mm(&m->output, in, a->mtp_logits, 1);
            if (g->lora) gpu_lora_apply(g, m->output.t->name, a->mtp_hout, a->mtp_logits, 1);
            mtp_tap("mtp_logits", a->mtp_logits, 1, V);
            sk_wait();
            memcpy(logits, a->mtp_logits, (size_t)V * sizeof(float));
        }
    } else if (mtp_vocab_k(m) > 0) {
        MtpVocabGpu &mv = mv_of(g);
        mtp_vocab_session(m, pos0, mv);
        mv.v.see(tokens, n);
    }
    sk_wait();
    m->mtp_past += n;
    m->n_h = 0; // the rows of the main model's decode are gone (the head reused the residual)
    m->hid = NULL;
    m->t = saved;
    m->t.mtp += now_sec() - t0;
    return 1;
}
