// Drives llama.cpp's MTP context on a list of token ids and writes what `engine --dump-mtp`
// writes: for each greedy generated token, 3 draft steps of head logits and h.
// Usage: ref_mtp model.gguf tokens.txt n_gen out_file
#include "common.h"
#include "llama.h"
#include "llama-ext.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <cstring>
#include <vector>

static void process(llama_context *ctx, common_batch &b) {
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { fprintf(stderr, "decode failed\n"); exit(1); }
}

// REF_MTP_DUMP=PREFIX (the operator check of the head): PREFIX.calls holds every call of the head (int32 tokens n, position, 1 for a draft step; the n ids; the n hidden states fed
// with them), PREFIX.tensors and .tensors.idx ("name ne0 ne1 bytes") the hyper-connection tensors and the residual of the head in the draft steps.
static FILE *g_calls, *g_tensors, *g_tensors_idx;
static bool g_step;

static bool on_eval(ggml_tensor *t, bool ask, void *) {
    const bool want = g_step && (!strncmp(t->name, "hc_", 3) || !strncmp(t->name, "l_last", 6)) && !strchr(t->name, ' ') && t->type == GGML_TYPE_F32;
    if (ask || !want) return want;
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    size_t bytes = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t r = 0; r < t->ne[1]; r++, bytes += (size_t)t->ne[0] * 4)
                fwrite(buf.data() + (size_t)i3 * t->nb[3] + (size_t)i2 * t->nb[2] + (size_t)r * t->nb[1], 4, (size_t)t->ne[0], g_tensors);
    fprintf(g_tensors_idx, "%s %lld %zu\n", t->name, (long long)t->ne[0], bytes);
    return true;
}

static void dump_call(const llama_token *ids, int n, llama_pos pos, int step, const float *h, int ne) {
    if (!g_calls) return;
    const int32_t head[3] = {n, (int32_t)pos, step};
    fwrite(head, 4, 3, g_calls);
    fwrite(ids, 4, (size_t)n, g_calls);
    fwrite(h, 4, (size_t)n * (size_t)ne, g_calls);
}

int main(int argc, char **argv) {
    if (argc != 5 && argc != 6) { fprintf(stderr, "usage: ref_mtp model.gguf tokens.txt n_gen out_file [draft.gguf]\n"); return 2; }
    std::vector<llama_token> tokens;
    std::ifstream in(argv[2]);
    for (int id; in >> id;) tokens.push_back(id);
    const int n_gen = atoi(argv[3]);
    FILE *out = fopen(argv[4], "wb");
    if (!out || tokens.empty()) { perror("input"); return 1; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.load_mtp = (argc == 5);
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_model *draft_model = model;
    if (argc == 6) {
        llama_model_params mp_dft = llama_model_default_params();
        mp_dft.load_mtp = true;
        draft_model = llama_model_load_from_file(argv[5], mp_dft);
        if (!draft_model) return 1;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)tokens.size() + (uint32_t)n_gen + 16;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 8;
    llama_context *tgt = llama_init_from_model(model, cp);
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.n_rs_seq = 0;
    cp.ctx_other = tgt;
    if (const char *prefix = getenv("REF_MTP_DUMP")) {
        g_calls = fopen((std::string(prefix) + ".calls").c_str(), "wb");
        g_tensors = fopen((std::string(prefix) + ".tensors").c_str(), "wb");
        g_tensors_idx = fopen((std::string(prefix) + ".tensors.idx").c_str(), "w");
        if (!g_calls || !g_tensors || !g_tensors_idx) { perror("REF_MTP_DUMP"); return 1; }
        cp.cb_eval = on_eval;
    }
    llama_context *dft = llama_init_from_model(draft_model, cp);
    if (!tgt || !dft) { fprintf(stderr, "context failed\n"); return 1; }
    llama_set_embeddings_nextn(tgt, true, false);
    llama_set_embeddings_nextn(dft, true, true);

    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int ne = llama_model_n_embd_out(model);
    std::vector<float> pending(ne, 0.0f), h(ne);
    common_batch bt(tgt), bd(dft);

    auto decode = [&](const llama_token *ids, int n, llama_pos pos) {
        bt.clear();
        for (int k = 0; k < n; k++) bt.add(ids[k], pos + k, 0, true);
        process(tgt, bt);
        const float *rows = llama_get_embeddings_nextn(tgt);
        bd.clear();
        for (int k = 0; k < n; k++) {
            const int idx = bd.add(ids[k], pos + k, 0, false);
            bd.set_embd_state(idx, {k == 0 ? pending.data() : rows + (size_t)(k - 1) * ne, 1, (size_t)ne});
        }
        if (g_calls) { // the hidden states paired with these tokens: the pending one, then the trunk's rows but the last
            std::vector<float> in(pending);
            in.insert(in.end(), rows, rows + (size_t)(n - 1) * ne);
            dump_call(ids, n, pos, 0, in.data(), ne);
        }
        process(dft, bd);
        std::copy(rows + (size_t)(n - 1) * ne, rows + (size_t)n * ne, pending.begin());
    };

    llama_pos pos = 0;
    for (size_t i = 0; i < tokens.size(); i += 512) {
        const int n = (int)std::min<size_t>(tokens.size() - i, 512);
        decode(tokens.data() + i, n, pos);
        pos += n;
    }
    const auto argmax = [&](const float *l) { llama_token b = 0; for (int i = 1; i < nv; i++) if (l[i] > l[b]) b = i; return b; };
    // REF_FORCE_TOKENS=FILE: the trunk's tokens come from FILE (as in ref_dump), so a noise run keeps the oracle's inputs.
    std::vector<llama_token> forced;
    if (const char *path = getenv("REF_FORCE_TOKENS")) {
        std::ifstream f(path);
        for (long v; f >> v;) forced.push_back((llama_token)v);
        if ((int)forced.size() < n_gen) { fprintf(stderr, "%s has %zu ids, %d are needed\n", path, forced.size(), n_gen); return 1; }
    }
    llama_token tok = argmax(llama_get_logits_ith(tgt, -1));
    for (int g = 0; g < n_gen; g++) {
        if (!forced.empty()) tok = forced[(size_t)g];
        h = pending;
        llama_token step_tok = tok;
        for (int step = 0; step < 3; step++) {
            bd.clear();
            const int idx = bd.add(step_tok, pos + step, 0, true);
            bd.set_embd_state(idx, {h.data(), 1, (size_t)ne});
            dump_call(&step_tok, 1, pos + step, 1, h.data(), ne);
            g_step = true;
            process(dft, bd);
            g_step = false;
            const float *l = llama_get_logits_ith(dft, 0);
            const float *hn = llama_get_embeddings_nextn_ith(dft, 0);
            fwrite(l, 4, (size_t)nv, out);
            fwrite(hn, 4, (size_t)ne, out);
            step_tok = argmax(l);
            std::copy(hn, hn + ne, h.begin());
        }
        llama_memory_seq_rm(llama_get_memory(dft), 0, pos, -1);
        decode(&tok, 1, pos);
        pos++;
        tok = argmax(llama_get_logits_ith(tgt, -1));
    }
    fclose(out);
    llama_free(dft);
    llama_free(tgt);
    if (draft_model != model) llama_model_free(draft_model);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
