#pragma once
// Q4.9f-c-draft: the host state of the MTP head's reduced draft vocabulary (SLUICE_Q4_MTP_VOCAB), kept apart from the GPU code so that it is plain C++ (tests/test_mtp_vocab.cpp runs it under ASan and UBSan).
//
// SCOPE: one MtpVocab belongs to ONE model's GPU backend (struct gpu, gpu_q4_mtp.inc: mv_of), is sized from THAT model's vocabulary and is never shared between models. It describes one sequence of the head:
// it is cleared (reset) when the head's sequence starts over (`epoch`: model.c bumps m->mtp_epoch in the draft reset - a new sequence, a FRESH start, a key change that resets the slot -, in a checkpoint load and in
// a cache fill) and when a pass starts at head position 0; a rollback (the same sequence) keeps it. So the tokens of one session never choose the subset of another session that starts over, and
// two models in one process cannot touch each other's counts. The decayed counts: every token the head embeds adds the current weight, which grows 0.3% a token (half life about 230 tokens); when it passes
// 1e20 the counts are scaled back. The subset: the K tokens with the largest counts, ties by token id, rebuilt every 32 head tokens.
#include <algorithm>
#include <cstdint>
#include <vector>

struct MtpVocab {
    int vocab = 0;           // the model's n_vocab the counts were sized for (0: not started)
    unsigned epoch = 0;      // the head's epoch (model.mtp_epoch) the counts belong to
    std::vector<float> count;
    float weight = 1.0f;
    std::vector<int> ids;    // the subset, ascending token id
    int since = 0;           // head tokens seen since the subset was built
    bool built = false;      // ids is the subset of the current counts (and the caller's rows copy matches it)

    // Starts over for a model of n_vocab tokens at head epoch `ep`.
    void reset(int n_vocab, unsigned ep) {
        vocab = n_vocab;
        epoch = ep;
        count.assign((size_t)(n_vocab > 0 ? n_vocab : 0), 0.0f);
        weight = 1.0f;
        ids.clear();
        since = 0;
        built = false;
    }
    // True when the state belongs to this model's vocabulary and this sequence (else the caller resets it).
    bool current(int n_vocab, unsigned ep) const { return vocab == n_vocab && epoch == ep; }
    // Counts n tokens; false (and nothing counted) when one of them is outside the vocabulary.
    bool see(const int *tokens, int n) {
        for (int t = 0; t < n; t++)
            if (tokens[t] < 0 || tokens[t] >= vocab) return false;
        for (int t = 0; t < n; t++) {
            count[(size_t)tokens[t]] += weight;
            weight *= 1.003f;
            if (weight > 1e20f) {
                for (float &c : count) c *= 1e-20f;
                weight = 1.0f;
            }
        }
        since += n;
        return true;
    }
    bool due() const { return !built || since >= 32; }
    // The subset of K tokens (0 < K < vocab) of the current counts into ids; marks the state built.
    void pick(int K) {
        std::vector<int> idx((size_t)vocab);
        for (int i = 0; i < vocab; i++) idx[(size_t)i] = i;
        const auto better = [&](int x, int y) { return count[(size_t)x] != count[(size_t)y] ? count[(size_t)x] > count[(size_t)y] : x < y; };
        std::nth_element(idx.begin(), idx.begin() + K, idx.end(), better);
        idx.resize((size_t)K);
        std::sort(idx.begin(), idx.end());
        ids = idx;
        since = 0;
        built = true;
    }
};
