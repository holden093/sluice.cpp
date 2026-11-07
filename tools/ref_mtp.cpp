// Drives llama.cpp's MTP context on a list of token ids and writes what `engine --dump-mtp`
// writes: for each greedy generated token, 3 draft steps of head logits and h.
// Usage: ref_mtp model.gguf tokens.txt n_gen out_file
#include "common.h"
#include "llama.h"
#include "llama-ext.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

static void process(llama_context *ctx, common_batch &b) {
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) { fprintf(stderr, "decode failed\n"); exit(1); }
}

int main(int argc, char **argv) {
    if (argc != 5) { fprintf(stderr, "usage: ref_mtp model.gguf tokens.txt n_gen out_file\n"); return 2; }
    std::vector<llama_token> tokens;
    std::ifstream in(argv[2]);
    for (int id; in >> id;) tokens.push_back(id);
    const int n_gen = atoi(argv[3]);
    FILE *out = fopen(argv[4], "wb");
    if (!out || tokens.empty()) { perror("input"); return 1; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.load_mtp = true;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)tokens.size() + (uint32_t)n_gen + 16;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 8;
    llama_context *tgt = llama_init_from_model(model, cp);
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.n_rs_seq = 0;
    cp.ctx_other = tgt;
    llama_context *dft = llama_init_from_model(model, cp);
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
    llama_token tok = argmax(llama_get_logits_ith(tgt, -1));
    for (int g = 0; g < n_gen; g++) {
        h = pending;
        llama_token step_tok = tok;
        for (int step = 0; step < 3; step++) {
            bd.clear();
            const int idx = bd.add(step_tok, pos + step, 0, true);
            bd.set_embd_state(idx, {h.data(), 1, (size_t)ne});
            process(dft, bd);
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
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
