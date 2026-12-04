// The vocabulary self-test of the reference (Q4.3): for every token that is not control and not unused of MODEL's vocabulary, the text of the token (llama_token_to_piece, special off:
// the bytes the token stands for) is tokenized again with llama_tokenize (parse_special on, as llama-tokenize does) and every token whose ids are not exactly
// [its own id] is written as "ID: ids..." (stdout) with a count on stderr. tests/data/qwen4/vocab_ref.txt is this output; tests/test_tok_q4.c compares sluice to it.
// Build (REF_FLAVOR=qwen4 tools/build_reference.sh first): see docs/dev/model.md "Recording the Qwen4 ids". Loads the vocabulary only (no weights).
#include "llama.h"
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: ref_tok_vocab MODEL.gguf\n"); return 2; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    int checked = 0, differ = 0;
    std::vector<char> piece(4096);
    std::vector<llama_token> out(8192);
    for (int id = 0; id < n; id++) {
        const llama_token_attr attr = llama_vocab_get_attr(vocab, id);
        if (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNUSED)) continue; // the [PAD...] placeholders have no text
        const int w = llama_token_to_piece(vocab, id, piece.data(), (int)piece.size(), 0, false);
        if (w < 0) { fprintf(stderr, "piece of %d does not fit\n", id); return 1; }
        const int k = llama_tokenize(vocab, piece.data(), w, out.data(), (int)out.size(), false, true);
        checked++;
        if (k == 1 && out[0] == id) continue;
        differ++;
        printf("%d:", id);
        for (int i = 0; i < k; i++) printf(" %d", out[i]);
        printf("\n");
    }
    fprintf(stderr, "%d tokens checked, %d are not tokenized back to their own id\n", checked, differ);
    llama_model_free(model);
    return 0;
}
