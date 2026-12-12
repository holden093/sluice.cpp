// Q4.9f-c-draft: the reduced draft vocabulary's host state (src/sycl/mtp_vocab.h) on its own, no SYCL, no model: tests/test_mtp_vocab.sh always builds it with
// ASan and UBSan. Checks: two states of different vocabulary sizes in one process do not touch each other (the larger one used after the smaller, bounds checked by the sanitizer); an
// out-of-range token is refused and counts nothing; the subset is the top K by decayed count with ties by id; a reset between two sequences leaves nothing of the first (its tokens are not in the next subset);
// `current` follows the vocabulary and the epoch; the weight's rescale keeps the order. Exit 0 when every check passes.
#include "sycl/mtp_vocab.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

int main() {
    MtpVocab small, big;
    small.reset(1000, 1);
    big.reset(5000, 1);
    CHECK(small.current(1000, 1) && !small.current(5000, 1) && !small.current(1000, 2), "current() follows the vocabulary and the epoch");
    // different sizes, interleaved use: the large state takes tokens the small one cannot
    std::vector<int> a, b;
    for (int i = 0; i < 40; i++) { a.push_back(900 + i % 7); b.push_back(4000 + i % 11); }
    CHECK(small.see(a.data(), (int)a.size()), "the small state takes its own tokens");
    CHECK(big.see(b.data(), (int)b.size()), "the large state takes its own tokens");
    CHECK(!small.see(b.data(), (int)b.size()), "the small state refuses tokens of the larger vocabulary");
    CHECK(small.since == 40, "a refused batch counts nothing (%d)", small.since);
    int neg = -1;
    CHECK(!big.see(&neg, 1), "a negative token is refused");
    small.pick(16);
    big.pick(16);
    CHECK((int)small.ids.size() == 16 && (int)big.ids.size() == 16, "subsets of 16");
    bool ok = true;
    for (int i = 900; i < 907; i++) ok &= std::binary_search(small.ids.begin(), small.ids.end(), i);
    CHECK(ok, "the small state's subset holds the tokens it saw");
    ok = true;
    for (int i = 4000; i < 4011; i++) ok &= std::binary_search(big.ids.begin(), big.ids.end(), i);
    CHECK(ok, "the large state's subset holds the tokens it saw");
    CHECK(!std::binary_search(small.ids.begin(), small.ids.end(), 4000) && !std::binary_search(big.ids.begin(), big.ids.end(), 900), "neither state has the other's tokens");
    // ties by id: with no counts the subset is the lowest ids
    MtpVocab zero;
    zero.reset(64, 0);
    zero.pick(8);
    ok = true;
    for (int i = 0; i < 8; i++) ok &= zero.ids[(size_t)i] == i;
    CHECK(ok, "ties by id");
    // the session boundary: the first sequence's tokens are gone after the reset, the next sequence's are in
    MtpVocab v;
    v.reset(2000, 5);
    std::vector<int> s1(200, 1900);
    for (int i = 0; i < 200; i++) s1[(size_t)i] = 1800 + i % 100;
    CHECK(v.see(s1.data(), (int)s1.size()), "session 1");
    v.pick(32);
    ok = (int)v.ids.size() == 32;
    for (int id : v.ids) ok &= id >= 1800 && id < 1900; // the 32 most recent of its 100 tokens
    CHECK(ok, "session 1 chose its tokens");
    CHECK(!v.current(2000, 6), "the next sequence has another epoch");
    v.reset(2000, 6);
    CHECK(v.ids.empty() && !v.built && v.since == 0, "reset clears the subset");
    std::vector<int> s2 = {3, 4, 5, 6, 7};
    CHECK(v.see(s2.data(), 5), "session 2");
    v.pick(32);
    ok = true;
    for (int i = 1800; i < 1900; i++) ok &= !std::binary_search(v.ids.begin(), v.ids.end(), i);
    CHECK(ok, "nothing of session 1 is in session 2's subset");
    ok = true;
    for (int i = 3; i < 8; i++) ok &= std::binary_search(v.ids.begin(), v.ids.end(), i);
    CHECK(ok, "session 2's tokens are in");
    // the rescale: an old token seen long ago is still below a recent one after the weight passed 1e20
    MtpVocab w;
    w.reset(100, 0);
    int old_tok = 10, new_tok = 20;
    w.see(&old_tok, 1);
    std::vector<int> filler(15500, 50);
    w.see(filler.data(), (int)filler.size()); // 15500 * ln(1.003) = 46 -> e^46 = 1e20
    w.see(&new_tok, 1);
    CHECK(w.weight < 1e20f && w.count[20] > w.count[10], "after the rescale the recent token outranks the old one (weight %g)", (double)w.weight);
    // a resize: a state reset for a smaller vocabulary after a larger one is bounded by the new size
    big.reset(100, 2);
    CHECK((int)big.count.size() == 100 && !big.see(b.data(), (int)b.size()), "a reset for a smaller vocabulary resizes the counts");
    printf(fails ? "mtp_vocab: FAIL (%d)\n" : "mtp_vocab: PASS\n", fails);
    return fails ? 1 : 0;
}
