// Runs the llama.cpp reference on a list of token ids and writes logits, layer
// outputs and routed experts in the same format as `engine --dump-*`.
// Usage: ref_dump model.gguf tokens.txt n_gen n_ubatch out_prefix
// Files: <prefix>.logits (the logits after the prompt and after every generated token), .layers (+ .layers.idx: one line "name ne0 ne1 ne2 ne3" a record),
// .experts (the routed ids), and with REF_DUMP_NAMES=a,b,c (callback names without the layer number: hc_norm, hc_inject, hc_gate, hc_mixed, hc_combine,
// ple_embd, ple_gate, ple_gated_value, ple_conv_out, result_norm, h_nextn, ...) .tensors (raw F32) + .tensors.idx ("name ne0 ne1 ne2 ne3 bytes offset").
// REF_THREADS=N sets the threads (default 8); GGML_CPU_TILED_MM=0 turns the tiled kernels off (the noise gauge).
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

static FILE *g_layers, *g_experts, *g_names, *g_names_idx, *g_layers_idx;
static std::vector<std::string> g_want; // REF_DUMP_NAMES: tensor names (without the "-<layer>" suffix) to dump into <prefix>.tensors
static uint64_t g_names_off;

// Writes every row of a tensor in logical order (rows of ne[0] values over ne[1], ne[2], ne[3]), so a view with a wider stride is dumped as its values.
// qwen35moe: "l_out-N" is [n_embd, tokens]. qwen4exp: "l_last-N" is the 4-stream residual [n_embd, 4, tokens]: per token, per stream, n_embd floats.
static size_t dump_rows(const ggml_tensor *t, FILE *f) {
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    const size_t row = (size_t)t->ne[0] * ggml_type_size(t->type) / (size_t)ggml_blck_size(t->type);
    size_t n = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t r = 0; r < t->ne[1]; r++) {
                fwrite(buf.data() + (size_t)i3 * t->nb[3] + (size_t)i2 * t->nb[2] + (size_t)r * t->nb[1], 1, row, f);
                n += row;
            }
    return n;
}

// True when name is base or base-<digits> exactly (no " (view)", " (reshaped)" suffix: those are other tensors of the graph that alias the same values).
static bool exact_name(const char *name, const char *base, size_t n) {
    if (strncmp(name, base, n)) return false;
    const char *r = name + n;
    if (!*r) return true;
    if (*r++ != '-' || !*r) return false;
    for (; *r; r++) if (*r < '0' || *r > '9') return false;
    return true;
}

static bool wanted(const char *name) {
    for (const auto &w : g_want) if (exact_name(name, w.c_str(), w.size())) return true;
    return false;
}

static bool on_eval(ggml_tensor *t, bool ask, void *) {
    const bool is_layer = strncmp(t->name, "l_out-", 6) == 0 || exact_name(t->name, "l_last", 6);
    const bool is_topk = strncmp(t->name, "ffn_moe_topk-", 13) == 0;
    const bool is_named = !g_want.empty() && wanted(t->name);
    if (!is_layer && !is_topk && !is_named) return false;
    if (ask) return true;
    if (is_layer) {
        dump_rows(t, g_layers);
        fprintf(g_layers_idx, "%s %lld %lld %lld %lld\n", t->name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    } else if (is_topk) {
        // topk is a view into the full argsort, so rows can have a wider stride.
        dump_rows(t, g_experts);
    }
    if (is_named) {
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) { fprintf(stderr, "REF_DUMP_NAMES: %s is not F32 or I32, skipped\n", t->name); return true; }
        const size_t n = dump_rows(t, g_names);
        fprintf(g_names_idx, "%s %lld %lld %lld %lld %zu %llu\n", t->name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3], n, (unsigned long long)g_names_off);
        g_names_off += n;
    }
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
        g_layers_idx = fopen((prefix + ".layers.idx").c_str(), "w");
        g_names = fopen((prefix + ".tensors").c_str(), "wb");
        g_names_idx = fopen((prefix + ".tensors.idx").c_str(), "w");
        if (const char *w = getenv("REF_DUMP_NAMES")) {
            std::string cur;
            for (const char *c = w;; c++) {
                if (*c == ',' || !*c) { if (!cur.empty()) g_want.push_back(cur); cur.clear(); if (!*c) break; }
                else cur += *c;
            }
        }
        f_logits = fopen((prefix + ".logits").c_str(), "wb");
        if (!g_layers || !g_experts || !f_logits || !g_layers_idx || !g_names || !g_names_idx) { perror("open output"); return 1; }
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)tokens.size() + (uint32_t)n_gen + 8;
    cp.n_batch = (uint32_t)n_ubatch;
    cp.n_ubatch = (uint32_t)n_ubatch;
    const int threads = getenv("REF_THREADS") ? atoi(getenv("REF_THREADS")) : 8;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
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

    // Greedy continuation, so both engines walk the same tokens when they agree. REF_FORCE_TOKENS=FILE feeds the ids of FILE instead (as SLUICE_TEST_FORCE_TOKENS does in sluice):
    // a noise run that would flip a near tie then still computes every later position from the oracle's inputs.
    std::vector<llama_token> forced;
    if (const char *path = getenv("REF_FORCE_TOKENS")) {
        std::ifstream f(path);
        for (long v; f >> v;) forced.push_back((llama_token)v);
        if ((int)forced.size() < n_gen) { fprintf(stderr, "%s has %zu ids, %d are needed\n", path, forced.size(), n_gen); return 1; }
    }
    for (int g = 0; g < n_gen; g++) {
        const float *l = llama_get_logits_ith(ctx, -1);
        llama_token best = 0;
        for (int i = 1; i < nv; i++) if (l[i] > l[best]) best = i;
        if (!forced.empty()) best = forced[(size_t)g];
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
        fclose(g_layers_idx);
        fclose(g_names);
        fclose(g_names_idx);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
