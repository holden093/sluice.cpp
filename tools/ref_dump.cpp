// Runs the llama.cpp reference on a list of token ids and writes logits, layer
// outputs and routed experts in the same format as `engine --dump-*`.
// Usage: ref_dump model.gguf tokens.txt n_gen n_ubatch out_prefix
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static FILE *g_layers, *g_experts;

static bool on_eval(ggml_tensor *t, bool ask, void *) {
    const bool is_layer = strncmp(t->name, "l_out-", 6) == 0;
    const bool is_topk = strncmp(t->name, "ffn_moe_topk-", 13) == 0;
    if (!is_layer && !is_topk) return false;
    if (ask) return true;
    // topk is a view into the full argsort, so rows can have a wider stride.
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    const size_t row = (size_t)t->ne[0] * ggml_type_size(t->type);
    for (int64_t r = 0; r < t->ne[1]; r++) fwrite(buf.data() + (size_t)r * t->nb[1], 1, row, is_layer ? g_layers : g_experts);
    return true;
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: ref_dump model.gguf tokens.txt n_gen n_ubatch out_prefix\n");
        return 2;
    }
    const int n_gen = atoi(argv[3]);
    const int n_ubatch = atoi(argv[4]);
    const std::string prefix = argv[5];

    std::vector<llama_token> tokens;
    std::ifstream in(argv[2]);
    for (int id; in >> id;) tokens.push_back(id);
    if (tokens.empty()) { fprintf(stderr, "no tokens\n"); return 1; }

    // REF_NO_DUMP=1 is for timing: the eval callback splits the graph and writes files.
    const bool dump = !getenv("REF_NO_DUMP");
    FILE *f_logits = nullptr;
    if (dump) {
        g_layers = fopen((prefix + ".layers").c_str(), "wb");
        g_experts = fopen((prefix + ".experts").c_str(), "wb");
        f_logits = fopen((prefix + ".logits").c_str(), "wb");
        if (!g_layers || !g_experts || !f_logits) { perror("open output"); return 1; }
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)tokens.size() + (uint32_t)n_gen + 8;
    cp.n_batch = (uint32_t)n_ubatch;
    cp.n_ubatch = (uint32_t)n_ubatch;
    cp.n_threads = 8;
    cp.n_threads_batch = 8;
    if (dump) cp.cb_eval = on_eval;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto t0 = std::chrono::steady_clock::now();

    for (size_t i = 0; i < tokens.size(); i += (size_t)n_ubatch) {
        const int n = std::min<size_t>(tokens.size() - i, (size_t)n_ubatch);
        llama_batch b = llama_batch_get_one(tokens.data() + i, n);
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
    }
    if (dump) fwrite(llama_get_logits_ith(ctx, -1), 4, (size_t)nv, f_logits);
    const auto t1 = std::chrono::steady_clock::now();

    // Greedy continuation, so both engines walk the same tokens when they agree.
    for (int g = 0; g < n_gen; g++) {
        const float *l = llama_get_logits_ith(ctx, -1);
        llama_token best = 0;
        for (int i = 1; i < nv; i++) if (l[i] > l[best]) best = i;
        llama_batch b = llama_batch_get_one(&best, 1);
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        if (dump) fwrite(llama_get_logits_ith(ctx, -1), 4, (size_t)nv, f_logits);
    }
    const auto t2 = std::chrono::steady_clock::now();
    const double tp = std::chrono::duration<double>(t1 - t0).count();
    const double tg = std::chrono::duration<double>(t2 - t1).count();
    fprintf(stderr, "ref prompt %zu tokens in %.2f s (%.2f tok/s), generation %d tokens in %.2f s (%.2f tok/s)\n",
            tokens.size(), tp, (double)tokens.size() / tp, n_gen, tg, tg > 0 ? n_gen / tg : 0.0);

    if (dump) {
        fclose(f_logits);
        fclose(g_layers);
        fclose(g_experts);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
