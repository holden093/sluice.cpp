// Presence penalty and min-p against llama.cpp's rules (llama_sampler_penalties_apply with penalty_repeat 1 and
// penalty_freq 0, window penalty_last_n 64; llama_sampler_min_p_apply). No model needed.
#define _GNU_SOURCE
#include "sampler.h"
#include "util.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>

enum { N = 8 };
static const float L[N] = {2.0f, 1.5f, 0.5f, -0.25f, 3.0f, -1.0f, 0.0f, 1.0f};

static void expect(const float *got, const float *want, int n, const char *what) {
    for (int i = 0; i < n; i++)
        if (got[i] != want[i]) { fprintf(stderr, "%s: token %d got %.9g want %.9g\n", what, i, got[i], want[i]); assert(0); }
}

int main(void) {
    float out[N], want[N];
    sampler s;
    sampler_scored buf[N];

    // Penalty 0 and an empty history change nothing.
    sampler_init(&s, 1.0f, 0, 1.0f, 3);
    sampler_penalized(&s, L, N, out);
    expect(out, L, N, "no penalty");
    sampler_set_presence(&s, 1.5f);
    sampler_penalized(&s, L, N, out);
    expect(out, L, N, "empty history");

    // Tokens 4, 1, 4: each distinct token present loses the penalty exactly once (a count of 2 is not 2 penalties).
    sampler_accept(&s, 4);
    sampler_accept(&s, 1);
    sampler_accept(&s, 4);
    for (int i = 0; i < N; i++) want[i] = L[i];
    want[4] = 3.0f - 1.5f;
    want[1] = 1.5f - 1.5f;
    sampler_penalized(&s, L, N, out);
    expect(out, want, N, "presence once per distinct token");
    // Tokens absent from the history are untouched (also negative ones: no multiplication, only a subtraction).
    assert(out[5] == -1.0f && out[0] == 2.0f);
    // The input is not modified.
    assert(L[4] == 3.0f);

    // The penalty applies before the choice: greedy picks token 0 (2.0) instead of 4 (3.0 -> 1.5).
    s.temp = 0;
    assert(sampler_sample(&s, L, N, buf) == 0);
    sampler_free(&s);
    sampler_init(&s, 0, 0, 1.0f, 3);
    assert(sampler_sample(&s, L, N, buf) == 4); // presence 0: plain argmax

    // The same holds for a sampled token: top_p 0 keeps only the best penalized token.
    sampler_init(&s, 0.7f, 5, 0.0f, 3);
    sampler_set_presence(&s, 1.5f);
    sampler_accept(&s, 4);
    assert(sampler_sample(&s, L, N, buf) == 0);
    // 4 is penalized to 1.5 and ties with token 1; the lower id ranks first.
    assert(buf[0].id == 0 && buf[1].id == 1 && buf[2].id == 4 && buf[3].id == 7);
    sampler_free(&s);

    // Window: only the last SAMPLER_HISTORY accepted tokens count. Token 4 is accepted first, then 64 tokens that are not 4.
    sampler_init(&s, 1.0f, 0, 1.0f, 3);
    sampler_set_presence(&s, 1.5f);
    sampler_accept(&s, 4);
    for (int i = 0; i < SAMPLER_HISTORY - 1; i++) sampler_accept(&s, 7);
    sampler_penalized(&s, L, N, out);
    assert(out[4] == 1.5f); // 4 is the oldest of 64: still in the window
    sampler_accept(&s, 7);
    sampler_penalized(&s, L, N, out);
    assert(out[4] == 3.0f); // pushed out
    assert(out[7] == 1.0f - 1.5f);
    sampler_free(&s);

    // Drafts: the history is what was emitted. Round: token 4 emitted, draft 1 accepted, draft 2 rejected.
    sampler_init(&s, 0, 0, 1.0f, 3);
    sampler_set_presence(&s, 1.5f);
    sampler_accept(&s, 4);               // the token being decoded
    sampler_penalized(&s, L, N, out);    // row 0 sees {4}
    assert(out[4] == 1.5f && out[1] == 1.5f && out[2] == 0.5f);
    sampler_accept(&s, 1);               // draft 1 matched the sample of row 0: emitted
    sampler_penalized(&s, L, N, out);    // row 1 sees {4, 1}
    assert(out[1] == 0.0f && out[4] == 1.5f);
    // Draft 2 does not match the sample of row 1: it is never accepted, so token 2 is not penalized in row 2.
    sampler_accept(&s, 6);               // the sampled replacement
    sampler_penalized(&s, L, N, out);
    assert(out[2] == 0.5f && out[6] == -1.5f);
    // Without drafts, the same emitted sequence gives the same penalized logits.
    sampler t;
    sampler_init(&t, 0, 0, 1.0f, 3);
    sampler_set_presence(&t, 1.5f);
    sampler_accept(&t, 4); sampler_accept(&t, 1); sampler_accept(&t, 6);
    float out2[N];
    sampler_penalized(&t, L, N, out2);
    expect(out2, out, N, "drafts vs no drafts");
    sampler_free(&s);
    sampler_free(&t);

    // min-p: logits 0, -0.1, -0.5, -2, -5 at temp 1: the threshold is max + ln(0.5) = -0.693, so tokens 0, 1, 2 stay.
    const float M[5] = {0.0f, -0.1f, -0.5f, -2.0f, -5.0f};
    int seen[5] = {0}, seen0[5] = {0};
    sampler_scored mb[5];
    for (uint64_t seed = 1; seed <= 3000; seed++) {
        sampler_init(&s, 1.0f, 0, 1.0f, seed);
        sampler_set_min_p(&s, 0.5f);
        seen[sampler_sample(&s, M, 5, mb)]++;
        sampler_init(&s, 1.0f, 0, 1.0f, seed);
        seen0[sampler_sample(&s, M, 5, mb)]++;
    }
    assert(seen[0] > 0 && seen[1] > 0 && seen[2] > 0 && seen[3] == 0 && seen[4] == 0);
    assert(seen0[3] > 0); // without min-p the token is reachable
    // min-p of a very high value keeps only the best token.
    sampler_init(&s, 1.0f, 0, 1.0f, 5);
    sampler_set_min_p(&s, 0.99f);
    for (int i = 0; i < 50; i++) assert(sampler_sample(&s, M, 5, mb) == 0);
    sampler_free(&s);
    printf("sampler penalty: ok\n");
    return 0;
}
