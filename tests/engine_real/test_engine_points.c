// Coverage of the equality checks: the synthetic models and tiny-q4k only. A reused turn equals a fresh one only where the batch-size rule holds (docs/dev/sycl-kernels.md, "Batch size and
// bits"): not for DASLab's IQ3 files at batches of 4 or more, and nothing is promised for any file when one way reads 64 or more rows at once on the GPU.
// M2p-b: the real engine's restore points, resume modes, slot report, cancel and errors, on real forward passes: the two synthetic models (tests/synth_vocab.h) and, when
// SLUICE_TEST_TINY_QWEN4_GGUF names it, the tiny Qwen4 (docs/dev/testing.md, "Qwen4 tiny"). Requests are made of tokens (engine_start needs only them, the mode and `keep`), built from
// the template's own pieces, so every case is exact. With SLUICE_TEST_POINTS_GPU=1 the engine is asked for the GPU and only the cases that depend on the device run, on the tiny Qwen4, without
// drafting (the GPU backend refuses the synthetic models; the tiny Qwen4 is opened with depth 0 here: its point sizes are the formula without the head); SLUICE_TEST_POINTS_UBATCH sets the batch (cmake/gpu_reach.cmake). The rule that every case checks: a turn that reuses (EXTEND, RESTORE) generates the very tokens of a turn that starts over
// on the same prompt (greedy), and `cached_tokens` is what was really reused. Usage: test_engine_points WORKDIR
#define _GNU_SOURCE
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "engine_real.h"
#include "gguf.h"
#include "tokenizer.h"
#include "util.h"
#define bytes sg_bytes
#include "synth_gguf.h"
#undef bytes
#include "synth_qwen4.h"

static int failed;
static int gpu_mode, gpu_required, ubatch = 16; // SLUICE_TEST_POINTS_GPU (1, or "require": a missing GPU fails), SLUICE_TEST_POINTS_UBATCH
#define CHECK(x, ...) \
    do { \
        if (!(x)) { \
            printf("FAIL line %d: %s ", __LINE__, #x); \
            printf("" __VA_ARGS__); \
            printf("\n"); \
            failed++; \
            return 1; \
        } \
    } while (0)

typedef struct {
    engine *e;
    engine_open_result r; // a second instance of the model, for its tokenizer only
    const char *name;
    int draft;
    int tiny;
    int q4;            // the architecture is qwen4exp
    const char *path;
    int id_end, id_nl; // <|im_end|> and the newline that follows it in the template
} W;

static const char *label = "";
static const char *work_dir = ".";

static int *enc(W *w, const char *text, int *n) { return tokenizer_encode(w->r.tk, text, strlen(text), n); }

typedef struct {
    int rc;
    engine_event_type last;
    engine_finish finish;
    int64_t prompt, cached_prompt, cached_done, completion;
    engine_token *slot;
    int64_t n_slot;
    size_t pts[64];
    size_t n_pts;
    int err_status;
} tr;

static void next_ev(engine *e, engine_event *ev) {
    while (!engine_next(e, ev)) {
        struct pollfd p = {.fd = engine_fd(e), .events = POLLIN};
        if (poll(&p, 1, 600000) != 1) { printf("FAIL: no event for 600 s\n"); exit(1); }
    }
}

// cancel_ms > 0: cancels that long after ENG_PROMPT; cancel_ms < 0: after that many pieces of the answer
static void run(W *w, const int *toks, size_t n, engine_resume mode, size_t keep, const char *adapters, int max_tokens, int cancel_ms, tr *o) {
    memset(o, 0, sizeof *o);
    engine_request r = {.enable_thinking = 0, .tool_choice = ENG_TOOL_AUTO, .tokens = (const engine_token *)toks, .n_tokens = n, .resume = mode, .keep = keep, .adapters = adapters,
                        .set = ENG_SET_TEMPERATURE, .temperature = 0, .max_tokens = max_tokens};
    o->rc = engine_start(w->e, &r);
    if (o->rc) return;
    engine_event ev;
    int cancelled = 0, pieces = 0;
    for (;;) {
        next_ev(w->e, &ev);
        if ((ev.type == ENG_CONTENT || ev.type == ENG_REASONING) && cancel_ms < 0 && ++pieces == -cancel_ms && !cancelled) { engine_cancel(w->e); cancelled = 1; }
        if (ev.type == ENG_PROMPT) {
            o->prompt = ev.prompt_tokens;
            o->cached_prompt = ev.cached_tokens;
            if (cancel_ms > 0 && !cancelled) { usleep((useconds_t)cancel_ms * 1000); engine_cancel(w->e); cancelled = 1; }
        } else if (ev.type == ENG_DONE || ev.type == ENG_ERROR) {
            o->last = ev.type;
            o->finish = ev.finish;
            o->cached_done = ev.cached_tokens;
            o->completion = ev.completion_tokens;
            o->err_status = ev.error_status;
            o->n_slot = ev.n_slot_tokens;
            if (ev.n_slot_tokens > 0) { o->slot = malloc((size_t)ev.n_slot_tokens * sizeof *o->slot); memcpy(o->slot, ev.slot_tokens, (size_t)ev.n_slot_tokens * sizeof *o->slot); }
            o->n_pts = ev.n_points < 64 ? ev.n_points : 64;
            for (size_t i = 0; i < o->n_pts; i++) o->pts[i] = ev.points[i];
            return;
        }
    }
}

static const engine_token *gen_of(const tr *t) { return t->slot + t->prompt; }

static int same_gen(const tr *a, const tr *b) {
    return a->completion == b->completion && a->completion > 0 && !memcmp(gen_of(a), gen_of(b), (size_t)a->completion * sizeof(engine_token));
}

// the prompt as the template writes it: a system turn, then a user turn and the answer's opening; `n_users` user turns each ended by the turn end, the last followed by the opening
static int *prompt_of(W *w, int n_users, int *n) {
    char text[8192];
    size_t o = (size_t)snprintf(text, sizeof text, "<|im_start|>system\nYou are a test.<|im_end|>\n");
    for (int k = 0; k < n_users; k++) o += (size_t)snprintf(text + o, sizeof text - o, "<|im_start|>user\nquestion number %d about the weather<|im_end|>\n", k);
    snprintf(text + o, sizeof text - o, "<|im_start|>assistant\n");
    return enc(w, text, n);
}

// where the template's turn ends are in the tokens: after each <|im_end|> that the newline follows
static size_t boundaries(const W *w, const int *t, size_t n, size_t *out) {
    size_t k = 0;
    for (size_t i = 0; i + 1 < n; i++) if (t[i] == w->id_end && t[i + 1] == w->id_nl) out[k++] = i + 2;
    return k;
}

static int *concat(const engine_token *a, size_t na, const int *b, size_t nb, size_t *n) {
    int *r = malloc((na + nb) * sizeof *r);
    memcpy(r, a, na * sizeof *r);
    memcpy(r + na, b, nb * sizeof *r);
    *n = na + nb;
    return r;
}

static int *tail_user(W *w, int k, int *n) { // a user turn and the answer's opening
    char text[256];
    snprintf(text, sizeof text, "<|im_start|>user\nanother question %d, now about the sea<|im_end|>\n<|im_start|>assistant\n", k);
    return enc(w, text, n);
}

// ---- the cases

static int c_extend(W *w) {
    int n1;
    int *p1 = prompt_of(w, 1, &n1);
    tr t1, t2, f2;
    run(w, p1, (size_t)n1, ENG_RESUME_FRESH, 0, NULL, 6, 0, &t1);
    CHECK(!t1.rc && t1.last == ENG_DONE && t1.cached_prompt == 0 && t1.cached_done == 0, "turn 1: rc %d cached %lld", t1.rc, (long long)t1.cached_prompt);
    CHECK(t1.n_slot >= n1 + t1.completion && !memcmp(t1.slot, p1, (size_t)n1 * sizeof *p1), "the slot of turn 1 does not start with its prompt");
    CHECK(t1.n_pts >= 2 && t1.pts[t1.n_pts - 1] == (size_t)n1, "points %zu, the last at %zu, prompt %d", t1.n_pts, t1.n_pts ? t1.pts[t1.n_pts - 1] : 0, n1);
    int nt;
    int *tl = tail_user(w, 1, &nt);
    size_t n2;
    int *p2 = concat(t1.slot, (size_t)t1.n_slot, tl, (size_t)nt, &n2);
    engine_real_info i0, i1, i2;
    engine_real_info_get(w->e, &i0);
    run(w, p2, n2, ENG_RESUME_EXTEND, (size_t)t1.n_slot, NULL, 6, 0, &t2);
    engine_real_info_get(w->e, &i1);
    CHECK(!t2.rc && t2.last == ENG_DONE, "EXTEND: rc %d", t2.rc);
    CHECK(t2.cached_prompt == t1.n_slot && t2.cached_done == t1.n_slot, "EXTEND: cached %lld/%lld, the slot was %lld", (long long)t2.cached_prompt, (long long)t2.cached_done, (long long)t1.n_slot);
    run(w, p2, n2, ENG_RESUME_FRESH, 0, NULL, 6, 0, &f2);
    engine_real_info_get(w->e, &i2);
    CHECK(i1.prompt_processed - i0.prompt_processed == (int64_t)n2 - t1.n_slot, "the EXTEND processed %lld prompt tokens, %lld were new", (long long)(i1.prompt_processed - i0.prompt_processed), (long long)(n2 - t1.n_slot));
    CHECK(i2.prompt_processed - i1.prompt_processed == (int64_t)n2, "the turn that starts over processed %lld of %zu tokens", (long long)(i2.prompt_processed - i1.prompt_processed), n2);
    if (w->draft) CHECK(i1.draft_hash != 0 && i1.draft_hash == i2.draft_hash, "the draft head proposed other tokens after the EXTEND than after a fresh prompt (%llx, %llx)", (unsigned long long)i1.draft_hash, (unsigned long long)i2.draft_hash);
    CHECK(f2.cached_done == 0 && same_gen(&t2, &f2), "the reused turn generated other tokens than the turn that started over (%lld and %lld tokens)", (long long)t2.completion, (long long)f2.completion);
    // the slot after the reused turn is prompt + answer + suffix, the points are ascending and the old ones are kept
    CHECK(!memcmp(t2.slot, p2, n2 * sizeof *p2), "the slot of the reused turn does not start with its prompt");
    for (size_t i = 1; i < t2.n_pts; i++) CHECK(t2.pts[i - 1] < t2.pts[i], "points not ascending");
    CHECK(t2.n_pts >= 3 && t2.pts[0] == t1.pts[0], "the first point of the slot is gone after an EXTEND");
    free(p1); free(p2); free(tl); free(t1.slot); free(t2.slot); free(f2.slot);
    return 0;
}

static int c_restore(W *w) {
    int n;
    int *p = prompt_of(w, 4, &n); // sys + 4 user turns
    tr base;
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 4, 0, &base);
    CHECK(!base.rc && base.last == ENG_DONE && base.n_pts >= 5, "base turn: %zu points", base.n_pts);
    size_t B[64], nb = boundaries(w, p, (size_t)n, B);
    CHECK(nb == 5 && base.n_pts == 6, "5 turn ends expected in the prompt, %zu found; %zu points", nb, base.n_pts);
    for (size_t i = 0; i < nb; i++) CHECK(base.pts[i] == B[i], "point %zu at %zu, the turn end is at %zu", i, base.pts[i], B[i]);
    CHECK(base.pts[nb] == (size_t)n, "no point at the start of the answer (%zu, prompt %d)", base.pts[nb], n);
    const size_t pts[6] = {base.pts[0], base.pts[1], base.pts[2], base.pts[3], base.pts[4], base.pts[5]};
    free(base.slot);
    for (size_t pi = 0; pi < 6; pi++) {
        const size_t pos = pts[pi];
        if (pi) { tr again; run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 4, 0, &again); free(again.slot); } // the slot with all its points again
        int nt;
        int *tl = tail_user(w, (int)pi, &nt);
        size_t n2;
        int *p2 = concat((const engine_token *)p, pos, tl, (size_t)nt, &n2);
        tr rs, f;
        engine_real_info r0, r1, r2;
        engine_real_info_get(w->e, &r0);
        run(w, p2, n2, ENG_RESUME_RESTORE, pos, NULL, 6, 0, &rs);
        engine_real_info_get(w->e, &r1);
        CHECK(!rs.rc && rs.last == ENG_DONE && rs.cached_prompt == (int64_t)pos && rs.cached_done == (int64_t)pos, "RESTORE at %zu: rc %d cached %lld/%lld", pos, rs.rc, (long long)rs.cached_prompt, (long long)rs.cached_done);
        // the points: those at or below `pos` stay, the ones above are gone, the new turn ends and the start of the answer are new
        size_t exp[64], ne = 0;
        for (size_t i = 0; i < 6; i++) if (pts[i] <= pos) exp[ne++] = pts[i];
        size_t B2[64], nb2 = boundaries(w, p2, n2, B2);
        for (size_t i = 0; i < nb2; i++) if (B2[i] > pos) exp[ne++] = B2[i];
        if (exp[ne - 1] != n2) exp[ne++] = n2;
        CHECK(rs.n_pts == ne && !memcmp(rs.pts, exp, ne * sizeof *exp), "RESTORE at %zu: %zu points reported, %zu expected (the points above the restored one must go)", pos, rs.n_pts, ne);
        run(w, p2, n2, ENG_RESUME_FRESH, 0, NULL, 6, 0, &f);
        engine_real_info_get(w->e, &r2);
        CHECK(r1.prompt_processed - r0.prompt_processed == (int64_t)(n2 - pos), "RESTORE at %zu processed %lld prompt tokens, %zu were new", pos, (long long)(r1.prompt_processed - r0.prompt_processed), n2 - pos);
        CHECK(same_gen(&rs, &f), "RESTORE at %zu generated other tokens than a turn that starts over", pos);
        if (w->draft) CHECK(r1.draft_hash != 0 && r1.draft_hash == r2.draft_hash, "RESTORE at %zu: the draft head proposed other tokens than after a fresh prompt (%llx, %llx)", pos, (unsigned long long)r1.draft_hash, (unsigned long long)r2.draft_hash);
        free(tl); free(p2); free(rs.slot); free(f.slot);
    }
    free(p);
    return 0;
}

// at most max_points points: the first one stays, the oldest of the others goes; a point that is gone makes a RESTORE start over
static int c_point_limit(W *w) {
    int n;
    int *p = prompt_of(w, 11, &n);
    tr t;
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 3, 0, &t);
    size_t B[64], nb = boundaries(w, p, (size_t)n, B);
    CHECK(!t.rc && nb == 12, "%zu turn ends", nb);
    const size_t exp[4] = {B[0], B[10], B[11], (size_t)n};
    CHECK(t.n_pts == 4 && !memcmp(t.pts, exp, sizeof exp), "with 4 points: %zu points [%zu %zu %zu %zu], expected the first, the last two turn ends and the start of the answer [%zu %zu %zu %zu]", t.n_pts, t.pts[0], t.pts[1], t.pts[2], t.pts[3], exp[0], exp[1], exp[2], exp[3]);
    free(t.slot);
    // B[1] was dropped: RESTORE there starts over
    int nt;
    int *tl = tail_user(w, 3, &nt);
    size_t n2;
    int *p2 = concat((const engine_token *)p, B[1], tl, (size_t)nt, &n2);
    tr g, f;
    run(w, p2, n2, ENG_RESUME_RESTORE, B[1], NULL, 5, 0, &g);
    CHECK(!g.rc && g.cached_prompt == 0 && g.cached_done == 0, "a RESTORE at a point that is gone was honoured: cached %lld", (long long)g.cached_prompt);
    run(w, p2, n2, ENG_RESUME_FRESH, 0, NULL, 5, 0, &f);
    CHECK(same_gen(&g, &f), "the fallback generated other tokens");
    // and the first point is still there for a new session of the same client: RESTORE at it works (after the fallback turn the slot is p2's: its first point is the same)
    free(g.slot); free(f.slot);
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 3, 0, &t);
    free(t.slot);
    free(p2);
    p2 = concat((const engine_token *)p, B[0], tl, (size_t)nt, &n2);
    run(w, p2, n2, ENG_RESUME_RESTORE, B[0], NULL, 5, 0, &g);
    CHECK(!g.rc && g.cached_prompt == (int64_t)B[0], "the first point could not be restored: cached %lld", (long long)g.cached_prompt);
    free(g.slot); free(p2); free(tl); free(p);
    engine_real_info pi;
    engine_real_info_get(w->e, &pi);
    CHECK(pi.points_peak == 4, "a budget of 4 points had %d states alive", pi.points_peak);
    return 0;
}

// every mode that cannot be honoured starts over (cached 0) and generates what a fresh turn does
static int c_fallbacks(W *w) {
    int n;
    int *p = prompt_of(w, 2, &n);
    tr t, g, f;
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 4, 0, &t);
    CHECK(!t.rc && t.last == ENG_DONE, "base");
    const size_t keep = (size_t)t.n_slot, p1 = t.pts[1];
    int nt;
    int *tl = tail_user(w, 5, &nt);
    size_t n2;
    int *p2 = concat(t.slot, keep, tl, (size_t)nt, &n2);
    run(w, p2, n2, ENG_RESUME_FRESH, 0, NULL, 4, 0, &f); // the reference; the slot is p2's now, so repeat the base first for each case
    const engine_token *ref = gen_of(&f);
    (void)ref;
    free(f.slot);
#define BASE() do { tr b_; run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 4, 0, &b_); CHECK(b_.n_slot == t.n_slot, "the base turn is not repeatable"); free(b_.slot); } while (0)
    // TRUNCATE is refused under POINTS
    BASE();
    run(w, p2, n2, ENG_RESUME_TRUNCATE, keep - 3, NULL, 4, 0, &g);
    CHECK(!g.rc && g.cached_prompt == 0 && g.cached_done == 0, "TRUNCATE was honoured: cached %lld", (long long)g.cached_prompt);
    free(g.slot);
    // another key (the adapter set): no reuse
    BASE();
    run(w, p2, n2, ENG_RESUME_EXTEND, keep, "lora-b", 4, 0, &g);
    CHECK(!g.rc && g.cached_prompt == 0, "an EXTEND under another key was honoured: cached %lld", (long long)g.cached_prompt);
    free(g.slot);
    // the slot of an earlier key is not reused by a RESTORE either
    BASE();
    run(w, p2, n2, ENG_RESUME_RESTORE, p1, "lora-b", 4, 0, &g);
    CHECK(!g.rc && g.cached_prompt == 0, "a RESTORE under another key was honoured");
    free(g.slot);
    // EXTEND whose keep is not the slot's length, and one whose tokens differ from the slot's
    BASE();
    run(w, p2, n2, ENG_RESUME_EXTEND, keep - 1, NULL, 4, 0, &g);
    CHECK(!g.rc && g.cached_prompt == 0, "an EXTEND at %zu of a slot of %zu was honoured", keep - 1, keep);
    free(g.slot);
    BASE();
    int *p3 = malloc(n2 * sizeof *p3);
    memcpy(p3, p2, n2 * sizeof *p3);
    p3[5] = (p3[5] + 1) % 200; // another token inside the part that the slot holds
    run(w, p3, n2, ENG_RESUME_EXTEND, keep, NULL, 4, 0, &g);
    CHECK(!g.rc && g.cached_prompt == 0, "an EXTEND over tokens that differ from the slot's was honoured");
    free(g.slot);
    // RESTORE at an existing point whose prefix differs from the slot's: a token changed below keep, and a keep that lies above the first difference. The engine does not restore to it: it starts over
    // (cached 0, what a fresh turn generates); the same RESTORE with the change above keep is honoured
    for (int variant = 0; variant < 3; variant++) {
        BASE();
        int *p4 = malloc(n2 * sizeof *p4);
        memcpy(p4, p2, n2 * sizeof *p4);
        size_t at = variant == 0 ? 3 : variant == 1 ? t.pts[0] + 2 : p1 + 2; // below the first point; between the first and the second point; above the second point
        p4[at] = (p4[at] + 1) % 200;
        run(w, p4, n2, ENG_RESUME_RESTORE, p1, NULL, 4, 0, &g);
        const int honoured = variant == 2;
        CHECK(!g.rc && g.cached_prompt == (honoured ? (int64_t)p1 : 0) && g.cached_done == g.cached_prompt, "RESTORE at %zu with a token changed at %zu (%s): cached %lld", p1, at, variant == 2 ? "above keep" : "below keep", (long long)g.cached_prompt);
        run(w, p4, n2, ENG_RESUME_FRESH, 0, NULL, 4, 0, &f);
        CHECK(same_gen(&g, &f), "RESTORE over other tokens generated other tokens than a fresh turn (variant %d)", variant);
        free(g.slot); free(f.slot); free(p4);
    }
    // RESTORE at a position that is no point
    BASE();
    run(w, p2, n2, ENG_RESUME_RESTORE, p1 + 1, NULL, 4, 0, &g);
    CHECK(!g.rc && g.cached_prompt == 0, "a RESTORE at a position without a point was honoured");
    free(g.slot);
    // after any fallback the turn is exactly the fresh one
    BASE();
    run(w, p2, n2, ENG_RESUME_EXTEND, keep - 1, NULL, 4, 0, &g);
    run(w, p2, n2, ENG_RESUME_FRESH, 0, NULL, 4, 0, &f);
    CHECK(same_gen(&g, &f), "the fallback generated other tokens than a fresh turn");
    free(g.slot); free(f.slot);
    // the start rules
    CHECK(engine_start(w->e, &(engine_request){.tokens = (const engine_token *)p2, .n_tokens = n2, .resume = ENG_RESUME_EXTEND, .keep = n2, .enable_thinking = 0}) == -1, "keep == n_tokens was taken");
    CHECK(engine_start(w->e, &(engine_request){.tokens = (const engine_token *)p2, .n_tokens = n2, .resume = ENG_RESUME_FRESH, .keep = 3, .enable_thinking = 0}) == -1, "FRESH with keep > 0 was taken");
    CHECK(engine_start(w->e, &(engine_request){.n_tokens = 0, .enable_thinking = 0}) == -1, "a request without tokens was taken");
    free(t.slot); free(p); free(p2); free(p3); free(tl);
    return 0;
}

// a cancel in the middle of the prompt: the slot is what was processed, never the planned length; the same request, extended from it, reports that length as cached
static int c_cancel_prompt(W *w) {
    int n;
    int *p = prompt_of(w, 9, &n);
    tr c, g, f;
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 4, 3 * 80, &c);
    CHECK(!c.rc && c.last == ENG_DONE && c.finish == ENG_FINISH_CANCELLED, "no cancelled end: last %d finish %d", (int)c.last, (int)c.finish);
    CHECK(c.n_slot > 0 && c.n_slot < n, "the slot after a cancel in the prompt holds %lld of %d tokens (never the planned length)", (long long)c.n_slot, n);
    CHECK(!memcmp(c.slot, p, (size_t)c.n_slot * sizeof *p), "the slot after the cancel is not the start of the prompt");
    for (size_t i = 0; i < c.n_pts; i++) CHECK(c.pts[i] <= (size_t)c.n_slot, "a point (%zu) above the slot (%lld)", c.pts[i], (long long)c.n_slot);
    const int64_t kept = c.n_slot;
    run(w, p, (size_t)n, ENG_RESUME_EXTEND, (size_t)kept, NULL, 4, 0, &g);
    CHECK(!g.rc && g.last == ENG_DONE && g.cached_prompt == kept && g.cached_done == kept, "the same request after the cancel: cached %lld/%lld, the consistent length was %lld", (long long)g.cached_prompt, (long long)g.cached_done, (long long)kept);
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 4, 0, &f);
    CHECK(same_gen(&g, &f), "the request after a cancel generated other tokens than a fresh one");
    free(c.slot); free(g.slot); free(f.slot); free(p);
    return 0;
}

// a cancel in the middle of the answer: the slot is the prompt and the tokens that were fed, with the turn's end; the next request extends it
static int c_cancel_answer(W *w) {
    int n;
    int *p = prompt_of(w, 1, &n);
    tr c, g, f;
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 200, -3, &c);
    CHECK(!c.rc && c.last == ENG_DONE && c.finish == ENG_FINISH_CANCELLED && c.completion > 0 && c.completion < 200, "cancel in the answer: finish %d, %lld tokens", (int)c.finish, (long long)c.completion);
    CHECK(c.n_slot > n + c.completion && !memcmp(c.slot, p, (size_t)n * sizeof *p), "the slot is not the prompt and the answer so far");
    int nt;
    int *tl = tail_user(w, 2, &nt);
    size_t n2;
    int *p2 = concat(c.slot, (size_t)c.n_slot, tl, (size_t)nt, &n2);
    run(w, p2, n2, ENG_RESUME_EXTEND, (size_t)c.n_slot, NULL, 4, 0, &g);
    CHECK(!g.rc && g.cached_prompt == c.n_slot, "after a cancel in the answer: cached %lld, slot %lld", (long long)g.cached_prompt, (long long)c.n_slot);
    run(w, p2, n2, ENG_RESUME_FRESH, 0, NULL, 4, 0, &f);
    CHECK(same_gen(&g, &f), "other tokens after a cancel in the answer");
    free(c.slot); free(g.slot); free(f.slot); free(p); free(p2); free(tl);
    return 0;
}

// errors: a prompt that does not fit ends with ENG_ERROR and leaves the slot as it was
static int c_error_keeps_slot(W *w) {
    int n;
    int *p = prompt_of(w, 1, &n);
    tr a, e, g;
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 4, 0, &a);
    size_t big_n = 100000;
    int *big = calloc(big_n, sizeof *big);
    for (size_t i = 0; i < big_n; i++) big[i] = 40 + (int)(i % 50);
    run(w, big, big_n, ENG_RESUME_FRESH, 0, NULL, 4, 0, &e);
    CHECK(!e.rc && e.last == ENG_ERROR && e.err_status == 400, "the error: last %d status %d", (int)e.last, e.err_status);
    CHECK(e.n_slot == a.n_slot && !memcmp(e.slot, a.slot, (size_t)a.n_slot * sizeof *a.slot) && e.n_pts == a.n_pts, "the slot after the error is not the one before it (%lld and %lld tokens, %zu and %zu points)", (long long)e.n_slot, (long long)a.n_slot, e.n_pts, a.n_pts);
    int nt;
    int *tl = tail_user(w, 0, &nt);
    size_t n2;
    int *p2 = concat(a.slot, (size_t)a.n_slot, tl, (size_t)nt, &n2);
    run(w, p2, n2, ENG_RESUME_EXTEND, (size_t)a.n_slot, NULL, 4, 0, &g);
    CHECK(!g.rc && g.cached_prompt == a.n_slot, "the turn after the error did not reuse the slot: cached %lld", (long long)g.cached_prompt);
    free(a.slot); free(e.slot); free(g.slot); free(big); free(p); free(p2); free(tl);
    return 0;
}

// two clients that take turns on the one slot: each turn reuses what the slot and its points allow (the common prefix with the slot decides, as the server core's prefix.c does), and
// generates what a turn that starts over would
static int c_two_clients(W *w) {
    int hist[2][8], nh[2] = {0, 0};
    int *tok[2] = {NULL, NULL};
    size_t ntok[2] = {0, 0};
    for (int round = 0; round < 6; round++) {
        const int c = round % 2;
        int n;
        int *base;
        if (!tok[c]) {
            char text[512];
            snprintf(text, sizeof text, "<|im_start|>system\nYou are a test.<|im_end|>\n<|im_start|>user\nclient %c asks about %d things<|im_end|>\n<|im_start|>assistant\n", 'A' + c, 3 + c);
            base = enc(w, text, &n);
            ntok[c] = (size_t)n;
        } else { // the client's next prompt: its last slot (prompt + answer + end) and a new user turn
            int nt;
            int *tl = tail_user(w, round, &nt);
            size_t m;
            base = concat((const engine_token *)tok[c], ntok[c], tl, (size_t)nt, &m);
            ntok[c] = m;
            n = (int)m;
            free(tl);
            free(tok[c]);
        }
        (void)hist; (void)nh;
        // what does the slot hold? run a no-op: the previous turn's report is kept in last_slot
        static engine_token *last_slot; static int64_t n_last; static size_t last_pts[64]; static size_t n_lp;
        size_t L = 0;
        while (last_slot && L < (size_t)n_last && L < (size_t)n && last_slot[L] == base[L]) L++;
        engine_resume mode = ENG_RESUME_FRESH;
        size_t keep = 0;
        if (last_slot && L == (size_t)n_last && L < (size_t)n) { mode = ENG_RESUME_EXTEND; keep = L; }
        else { size_t cap = L < (size_t)n ? L : (size_t)n - 1; for (size_t i = 0; i < n_lp; i++) if (last_pts[i] <= cap && last_pts[i] > 0) { mode = ENG_RESUME_RESTORE; keep = last_pts[i]; } }
        tr t, f;
        run(w, base, (size_t)n, mode, keep, NULL, 5, 0, &t);
        CHECK(!t.rc && t.last == ENG_DONE && t.cached_prompt == (int64_t)keep, "round %d, client %c: mode %d keep %zu, cached %lld", round, 'A' + c, (int)mode, keep, (long long)t.cached_prompt);
        if (round >= 2) CHECK(keep > 0, "round %d: nothing of the slot was reused (the system turn is common to both clients)", round);
        tr fresh_copy = t;
        free(last_slot);
        last_slot = malloc((size_t)t.n_slot * sizeof *last_slot);
        memcpy(last_slot, t.slot, (size_t)t.n_slot * sizeof *last_slot);
        n_last = t.n_slot;
        n_lp = t.n_pts;
        memcpy(last_pts, t.pts, sizeof last_pts);
        run(w, base, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 5, 0, &f);
        CHECK(same_gen(&fresh_copy, &f), "round %d, client %c: the reused turn generated other tokens than a fresh one", round, 'A' + c);
        // the fresh run replaced the slot: put the reused one back as the state of the slot by running the reused turn again is not needed: the next round decides from the fresh slot,
        // which is the same tokens and points
        free(last_slot);
        last_slot = malloc((size_t)f.n_slot * sizeof *last_slot);
        memcpy(last_slot, f.slot, (size_t)f.n_slot * sizeof *last_slot);
        n_last = f.n_slot;
        n_lp = f.n_pts;
        memcpy(last_pts, f.pts, sizeof last_pts);
        tok[c] = malloc((size_t)f.n_slot * sizeof *tok[c]);
        memcpy(tok[c], f.slot, (size_t)f.n_slot * sizeof *tok[c]);
        ntok[c] = (size_t)f.n_slot;
        free(t.slot); free(f.slot); free(base);
    }
    free(tok[0]); free(tok[1]);
    return 0;
}

static const char *cfg_file; // a config file for the next engine (the config key test), else none
static int flag_mib;         // restore_points_mib as a flag for the next engine (the precedence test): -1 for 0
static int cache_flag = 256;  // cache_mib of the next engine: the points come out of it
static FILE *log_file;        // the log of the next engine (the clamp test reads it back), else none
static double gov_gib;        // --mem-target-gib of the next engine: 0, no governor
static const char *outside_file; // the governor's test hook SLUICE_TEST_GOV_OUTSIDE_FILE (set before the first engine that runs one)
static double idle_s;          // --idle-release of the next engine, which is then a program that waits for requests; 0: none

static engine *make(const char *path, int draft, size_t budget_bytes, int delay_ms, char *err, size_t errsz);

// no governor here: the points come out of the configured cache size (cache_mib - restore_points_mib), and never sit on top of the cache
static int c_cache_size(W *w) {
    char err[300];
    const int cases[][2] = {{64, 0}, {64, 1}, {64, 63}, {63, 0}, {1, 1}, {1, 3}}; // {cache_mib, restore_points_mib}
    size_t got[6] = {0};
    for (int i = 0; i < 6; i++) {
        const size_t C = (size_t)cases[i][0] << 20, P = (size_t)cases[i][1] << 20;
        engine_open_opts oo = {.model = w->path, .no_config = 1, .n_ctx = 512, .n_ubatch = 16, .n_threads = 1, .restore_points_mib = cases[i][1] ? cases[i][1] : -1, .given = 1u << PK_CACHE_MIB | 1u << PK_DRAFT_MAX, .flag = {[PK_DRAFT_MAX] = 0, [PK_CACHE_MIB] = (double)cases[i][0]}};
        engine_open_result r;
        CHECK(!engine_open(&oo, &r, err, sizeof err), "engine_open: %s", err);
        got[i] = r.cache_bytes;
        const size_t want_req = C > P ? C - P : 0, room = C > r.cache_bytes ? C - r.cache_bytes : 0;
        CHECK(r.cache_request_bytes == want_req, "cache_mib %d, restore_points_mib %d: the cache was asked for %zu bytes, not %zu", cases[i][0], cases[i][1], r.cache_request_bytes, want_req);
        CHECK(r.restore_points_bytes == (P < room ? P : room), "cache_mib %d, restore_points_mib %d: the points get %zu bytes (cache %zu)", cases[i][0], cases[i][1], r.restore_points_bytes, r.cache_bytes);
        CHECK(r.cache_bytes > 0 && (r.cache_bytes > C || r.cache_bytes + r.restore_points_bytes <= C), "cache %zu + points %zu above the configured %zu", r.cache_bytes, r.restore_points_bytes, C);
        engine_open_close(&r);
    }
    CHECK(got[2] == got[5] || got[2] >= got[5], "a smaller request gave a larger cache");
    CHECK(got[1] == got[3], "64 MiB with 1 MiB of points holds %zu bytes of cache, 63 MiB without points %zu", got[1], got[3]);
    fprintf(stderr, "cache bytes: 64/0 %zu, 64/63 %zu, 1/1 %zu\n", got[0], got[2], got[4]);
    return 0;
}

// the real engine with a cache_mib that cannot hold the smallest cache and the points (w was made with cache_flag and flag_mib, no test budget, and log_file): the cache keeps its minimum,
// the points get what is left or nothing, the log says so, and with no room for a point every turn runs from the start
static int c_clamp(W *w) {
    char err[300];
    engine_open_opts oo = {.model = w->path, .no_config = 1, .n_ctx = 2048, .n_ubatch = ubatch, .n_threads = 2, .gpu = gpu_mode, .restore_points_mib = flag_mib, .given = 1u << PK_CACHE_MIB | 1u << PK_DRAFT_MAX, .flag = {[PK_DRAFT_MAX] = 0, [PK_CACHE_MIB] = (double)cache_flag}};
    engine_open_result r;
    CHECK(!engine_open(&oo, &r, err, sizeof err), "engine_open: %s", err);
    const size_t clamped = r.restore_points_bytes;
    engine_open_close(&r);
    CHECK(clamped < (size_t)flag_mib << 20, "cache_mib %d leaves room for all %d MiB of points (%zu bytes): the case tests nothing", cache_flag, flag_mib, clamped);
    engine_status st;
    engine_get_status(w->e, &st);
    CHECK(st.restore_points_budget_bytes == (int64_t)clamped, "cache_mib %d, restore_points_mib %d: the engine's budget is %lld bytes, engine_open left %zu", cache_flag, flag_mib, (long long)st.restore_points_budget_bytes, clamped);
    char log[4096];
    rewind(log_file);
    log[fread(log, 1, sizeof log - 1, log_file)] = 0;
    fseek(log_file, 0, SEEK_END);
    CHECK(strstr(log, "restore points:") && strstr(log, "raise cache_mib"), "cache_mib %d: no log line about the points' budget: \"%s\"", cache_flag, log);
    const size_t pb = engine_real_point_bytes(w->e);
    int n;
    int *p = prompt_of(w, 3, &n);
    tr t, g, f;
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 3, 0, &t);
    CHECK(!t.rc && t.last == ENG_DONE && t.n_pts * pb <= clamped && (clamped >= pb) == (t.n_pts > 0), "cache_mib %d: %zu points of %zu bytes with a budget of %zu", cache_flag, t.n_pts, pb, clamped);
    if (clamped < pb) {
        int nt;
        int *tl = tail_user(w, 1, &nt);
        size_t n2;
        int *p2 = concat(t.slot, (size_t)t.n_slot, tl, (size_t)nt, &n2);
        run(w, p2, n2, ENG_RESUME_RESTORE, (size_t)n - 1, NULL, 3, 0, &g);
        CHECK(!g.rc && g.cached_prompt == 0 && g.cached_done == 0 && g.n_pts == 0, "with no room for a point a RESTORE reused %lld tokens", (long long)g.cached_prompt);
        run(w, p2, n2, ENG_RESUME_EXTEND, (size_t)t.n_slot, NULL, 3, 0, &f);
        CHECK(!f.rc && f.cached_prompt == 0 && f.n_pts == 0, "an EXTEND at the old length after the slot grew reused %lld tokens", (long long)f.cached_prompt);
        free(g.slot); free(f.slot); free(p2); free(tl);
    }
    fprintf(stderr, "clamp: cache_mib %d, budget %zu bytes, %zu points\n", cache_flag, clamped, t.n_pts);
    free(t.slot); free(p);
    return 0;
}

// the memory governor takes restore points back when the target cannot hold the smallest cache and all of them: the oldest after the first go first, the first last
static void outside_set(size_t bytes) {
    FILE *f = fopen(outside_file, "w");
    fprintf(f, "%zu\n", bytes);
    fclose(f);
}

static int c_governor(W *w) { // w was made with gov_gib = 1
    int n;
    int *p = prompt_of(w, 4, &n);
    tr t, g, f;
    outside_set(0);
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 3, 0, &t);
    size_t B[64], nb = boundaries(w, p, (size_t)n, B);
    CHECK(!t.rc && t.last == ENG_DONE && nb == 5 && t.n_pts == nb + 1, "a calm governor keeps every point: %zu points, %zu turn ends", t.n_pts, nb);
    engine_status st;
    engine_get_status(w->e, &st);
    const size_t target = (size_t)1 << 30, pb = engine_real_point_bytes(w->e), min = (size_t)st.governor_min_bytes;
    CHECK(st.governor_target_bytes == (int64_t)target && st.governor_min_bytes > 0 && st.restore_points_dropped == 0 && st.cache_target_bytes > (int64_t)min && st.restore_points_budget_bytes == (int64_t)(512 << 20),
          "status: target %lld, min %lld, cache budget %lld, dropped %lld, points budget %lld", (long long)st.governor_target_bytes, (long long)st.governor_min_bytes, (long long)st.cache_target_bytes, (long long)st.restore_points_dropped, (long long)st.restore_points_budget_bytes);
    // every point the slot ever had: the turn ends and the ends of the prompts
    size_t all[64], n_all = 0;
    for (size_t i = 0; i < t.n_pts; i++) all[n_all++] = t.pts[i];
    size_t cur_n = t.n_slot, dropped = 0;
    engine_token *cur = malloc(cur_n * sizeof *cur);
    memcpy(cur, t.slot, cur_n * sizeof *cur);
    const int keep_k[4] = {3, 2, 1, 0}; // room for so many points beside the smallest cache
    for (int step = 0; step < 4; step++) {
        const size_t k = (size_t)keep_k[step];
        outside_set(target - min - k * pb);
        int nt;
        int *tl = tail_user(w, step, &nt);
        size_t n2;
        int *p2 = concat(cur, cur_n, tl, (size_t)nt, &n2);
        tr u;
        run(w, p2, n2, ENG_RESUME_EXTEND, cur_n, NULL, 3, 0, &u);
        CHECK(!u.rc && u.cached_prompt == (int64_t)cur_n, "step %d: the slot was not extended (cached %lld of %zu)", step, (long long)u.cached_prompt, cur_n);
        size_t B2[128], nb2 = boundaries(w, p2, n2, B2);
        for (size_t i = 0; i < nb2; i++) if (B2[i] > cur_n) all[n_all++] = B2[i];
        all[n_all++] = n2;
        // expected: the first of all, then the newest k-1
        size_t exp[8], n_exp = 0;
        if (k) exp[n_exp++] = all[0];
        for (size_t i = n_all - (k ? k - 1 : 0); i < n_all; i++) exp[n_exp++] = all[i];
        CHECK(u.n_pts == n_exp && !memcmp(u.pts, exp, n_exp * sizeof *exp), "room for %zu points: %zu are left [%zu %zu %zu], expected %zu [%zu %zu %zu]", k, u.n_pts, u.n_pts > 0 ? u.pts[0] : 0, u.n_pts > 1 ? u.pts[1] : 0,
              u.n_pts > 2 ? u.pts[2] : 0, n_exp, n_exp > 0 ? exp[0] : 0, n_exp > 1 ? exp[1] : 0, n_exp > 2 ? exp[2] : 0);
        // the survivors are what the next step drops from
        n_all = 0;
        for (size_t i = 0; i < u.n_pts; i++) all[n_all++] = u.pts[i];
        engine_get_status(w->e, &st);
        CHECK(st.restore_points_dropped > (int64_t)dropped && st.restore_points == (int64_t)u.n_pts, "step %d: status says %lld dropped, %lld points", step, (long long)st.restore_points_dropped, (long long)st.restore_points);
        dropped = (size_t)st.restore_points_dropped;
        CHECK(st.cache_target_bytes == (int64_t)min && st.n_cache_events > 0, "step %d: the cache budget is %lld, not its smallest %zu", step, (long long)st.cache_target_bytes, min);
        free(cur);
        cur_n = u.n_slot;
        cur = malloc(cur_n * sizeof *cur);
        memcpy(cur, u.slot, cur_n * sizeof *cur);
        free(u.slot); free(p2); free(tl);
    }
    int saw = 0, saw_shrink = 0;
    for (size_t i = 0; i < st.n_cache_events; i++) { saw |= !strcmp(st.cache_events[i].kind, "drop-points"); saw_shrink |= !strcmp(st.cache_events[i].kind, "shrink"); }
    CHECK(saw, "no drop-points event among the %zu of the status", st.n_cache_events);
    (void)saw_shrink;
    char rep[4096];
    engine_real_mem_report(w->e, rep, sizeof rep);
    CHECK(strstr(rep, "governor on") && strstr(rep, "restore points dropped") && strstr(rep, "last action"), "the memory report: %s", rep);
    // a dropped point: the turn starts over and says so; the answer is the fresh one
    int nt;
    int *tl = tail_user(w, 9, &nt);
    size_t n2;
    int *p2 = concat((const engine_token *)p, B[1], tl, (size_t)nt, &n2);
    outside_set(0);
    run(w, p2, n2, ENG_RESUME_RESTORE, B[1], NULL, 5, 0, &g);
    CHECK(!g.rc && g.cached_prompt == 0, "a RESTORE at a dropped point reused %lld tokens", (long long)g.cached_prompt);
    run(w, p2, n2, ENG_RESUME_FRESH, 0, NULL, 5, 0, &f);
    CHECK(same_gen(&g, &f), "after the drop the fallback generated other tokens");
    // calm again: the cache grows back and points are kept again
    engine_get_status(w->e, &st);
    int grew = 0;
    for (size_t i = 0; i < st.n_cache_events; i++) grew |= !strcmp(st.cache_events[i].kind, "grow");
    CHECK(st.cache_target_bytes > (int64_t)min && grew && f.n_pts > 0, "calm again: budget %lld (smallest %zu), %zu points", (long long)st.cache_target_bytes, min, f.n_pts);
    free(t.slot); free(g.slot); free(f.slot); free(p); free(p2); free(tl); free(cur);
    return 0;
}

// the idle release and what starts the regrow: a tokenization (a chat request has arrived) does, a memory report does not
static const char *phase_of(W *w) {
    engine_status st;
    engine_get_status(w->e, &st);
    return st.cache_phase ? st.cache_phase : "";
}

static int c_idle(W *w) { // w was made with idle_s = 1.5
    int n;
    int *p = prompt_of(w, 1, &n);
    tr t;
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 2, 0, &t);
    CHECK(!t.rc && !strcmp(phase_of(w), "steady"), "after a turn the cache is \"%s\"", phase_of(w));
    usleep(3000 * 1000);
    CHECK(!strcmp(phase_of(w), "released"), "3 s after the turn, with an idle time of 1.5 s, the cache is \"%s\"", phase_of(w));
    char rep[4096];
    engine_real_mem_report(w->e, rep, sizeof rep);
    usleep(500 * 1000);
    CHECK(!strcmp(phase_of(w), "released"), "a memory report brought the cache back (\"%s\")", phase_of(w));
    engine_message m = {.role = "user", .content = "hello"};
    engine_request r = {.messages = &m, .n_messages = 1, .enable_thinking = 0, .tool_choice = ENG_TOOL_AUTO};
    CHECK(!engine_tokenize(w->e, &r, 41), "tokenize refused");
    engine_event ev;
    do next_ev(w->e, &ev);
    while (ev.type != ENG_TOKENS);
    int woke = 0;
    for (int i = 0; i < 100 && !woke; i++) {
        woke = strcmp(phase_of(w), "released") != 0;
        if (!woke) usleep(10 * 1000);
    }
    CHECK(woke, "1 s after a tokenization the cache is still given back");
    free(t.slot); free(p);
    return 0;
}

// the byte budget: one point fits, or none; the status and the memory report say what the points hold
static int c_budget(W *w) { // w has a budget of exactly one point
    int n;
    int *p = prompt_of(w, 3, &n);
    tr t, g;
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 3, 0, &t);
    size_t B[64], nb = boundaries(w, p, (size_t)n, B);
    CHECK(!t.rc && nb == 4 && t.n_pts == 1 && t.pts[0] == B[0], "a budget of one point: %zu points, the first at %zu (the end of the system turn is at %zu)", t.n_pts, t.n_pts ? t.pts[0] : 0, B[0]);
    engine_status st;
    engine_get_status(w->e, &st);
    CHECK(st.restore_points == 1 && st.restore_points_bytes == (int64_t)engine_real_point_bytes(w->e) && st.restore_points_budget_bytes == (int64_t)engine_real_point_bytes(w->e), "status: %lld points, %lld bytes, budget %lld", (long long)st.restore_points, (long long)st.restore_points_bytes, (long long)st.restore_points_budget_bytes);
    char rep[4096];
    engine_real_mem_report(w->e, rep, sizeof rep);
    CHECK(strstr(rep, "restore points") && strstr(rep, "1 of at most 1"), "the memory report does not show the restore points: %s", rep);
    int nt;
    int *tl = tail_user(w, 0, &nt);
    size_t n2;
    int *p2 = concat((const engine_token *)p, B[0], tl, (size_t)nt, &n2);
    run(w, p2, n2, ENG_RESUME_RESTORE, B[0], NULL, 3, 0, &g);
    CHECK(!g.rc && g.cached_prompt == (int64_t)B[0], "the one point could not be restored: cached %lld", (long long)g.cached_prompt);
    engine_real_info pi;
    engine_real_info_get(w->e, &pi);
    CHECK(pi.points_peak == 1, "a budget of one point had %d states alive", pi.points_peak);
    free(t.slot); free(g.slot); free(p); free(p2); free(tl);
    return 0;
}

static int c_budget_none(W *w) { // w has a budget that holds no point: the turns just run from the start
    int n;
    int *p = prompt_of(w, 2, &n);
    tr t, g, f;
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 3, 0, &t);
    CHECK(!t.rc && t.last == ENG_DONE && t.n_pts == 0, "no point fits, %zu were kept", t.n_pts);
    engine_status st;
    engine_get_status(w->e, &st);
    CHECK(st.restore_points == 0 && st.restore_points_bytes == 0 && st.restore_points_budget_bytes < st.restore_point_bytes, "status with no room: %lld points, budget %lld, one point %lld", (long long)st.restore_points, (long long)st.restore_points_budget_bytes, (long long)st.restore_point_bytes);
    int nt;
    int *tl = tail_user(w, 1, &nt);
    size_t n2;
    int *p2 = concat(t.slot, (size_t)t.n_slot, tl, (size_t)nt, &n2);
    run(w, p2, n2, ENG_RESUME_RESTORE, (size_t)n - 1, NULL, 3, 0, &g);
    CHECK(!g.rc && g.cached_prompt == 0, "a RESTORE with no points was honoured");
    run(w, p2, n2, ENG_RESUME_EXTEND, (size_t)t.n_slot, NULL, 3, 0, &f); // the slot itself is still there to extend
    CHECK(!f.rc && f.cached_prompt == 0, "after the RESTORE that started over the slot was %lld tokens: an EXTEND at the old length reused %lld", (long long)g.n_slot, (long long)f.cached_prompt);
    free(t.slot); free(g.slot); free(f.slot); free(p); free(p2); free(tl);
    return 0;
}

// the budget from the config key, and the flag over it
static int c_config(W *w) {
    char path[600], cfgp[700];
    (void)w;
    snprintf(path, sizeof path, "%s", w->path);
    snprintf(cfgp, sizeof cfgp, "%s/c_config.cfg", work_dir);
    FILE *f = fopen(cfgp, "w");
    CHECK(f != NULL, "fopen %s failed", cfgp);
    CHECK(fputs("restore_points_mib = 2\n", f) >= 0, "fputs %s failed", cfgp);
    CHECK(fclose(f) == 0, "fclose %s failed", cfgp);
    char err[300];
    cfg_file = cfgp;
    flag_mib = 0;
    engine *e = make(path, 0, 0, 0, err, sizeof err);
    CHECK(e, "engine_real_create with the config: %s", err);
    engine_status st;
    engine_get_status(e, &st);
    CHECK(st.restore_points_budget_bytes == (2 << 20), "restore_points_mib = 2 in the config gave a budget of %lld bytes", (long long)st.restore_points_budget_bytes);
    engine_destroy(e);
    flag_mib = 1; // the flag wins
    e = make(path, 0, 0, 0, err, sizeof err);
    CHECK(e, "engine_real_create with the flag: %s", err);
    engine_get_status(e, &st);
    CHECK(st.restore_points_budget_bytes == (1 << 20), "the flag 1 over the config 2 gave %lld bytes", (long long)st.restore_points_budget_bytes);
    engine_destroy(e);
    flag_mib = -1; // given as 0: no points
    e = make(path, 0, 0, 0, err, sizeof err);
    engine_get_status(e, &st);
    CHECK(st.restore_points_budget_bytes == 0, "a flag of 0 gave %lld bytes", (long long)st.restore_points_budget_bytes);
    engine_destroy(e);
    cfg_file = NULL;
    flag_mib = 0;
    cache_flag = 2048; // room for the whole default
    e = make(path, 0, 0, 0, err, sizeof err); // neither: the default
    engine_get_status(e, &st);
    CHECK(st.restore_points_budget_bytes == ((int64_t)RESTORE_POINTS_MIB_DEFAULT << 20), "the default budget is %lld bytes", (long long)st.restore_points_budget_bytes);
    engine_destroy(e);
    cache_flag = 256;
    unlink(cfgp);
    return 0;
}

// the size of a point from the model's dimensions (docs/dev/server.md, "The real engine"): recurrent layers x (conv + DeltaNet state) + the n-gram history (qwen4exp) + the draft head's
// pending state + the token copy, all floats and ints
static int c_formula(W *w) {
    const gguf *g = w->r.g;
    const char *pre = w->q4 ? "qwen4exp." : "qwen35moe.";
    char key[128];
#define KEY(name) (snprintf(key, sizeof key, "%s%s", pre, name), (size_t)gguf_u32(g, key))
    const size_t ck = KEY("ssm.conv_kernel"), inner = KEY("ssm.inner_size"), groups = KEY("ssm.group_count"), state = KEY("ssm.state_size"), vheads = KEY("ssm.time_step_rank"), D = KEY("embedding_length"), blocks = KEY("block_count");
    size_t n_rec = 0;
    for (size_t il = 0; il < blocks; il++) {
        char nm[64];
        snprintf(nm, sizeof nm, "blk.%zu.ssm_conv1d.weight", il);
        n_rec += gguf_find_tensor(g, nm) != NULL;
    }
    size_t want = n_rec * ((ck - 1) * (inner + 2 * groups * state) * 4 + vheads * state * state * 4);
    size_t hw = D;
    if (w->q4) {
        const size_t hc = KEY("hyper_connection.count"), pconv = KEY("ple.conv_kernel"), png = KEY("ple.ngram_size");
        want += hc * D * (pconv - 1) * png * 4; // the n-gram layer's conv history
        hw = hc * D;
    }
    if (w->draft) want += hw * 4; // the draft head's pending h
    want += 2048 * 4 + 3 * sizeof(void *) + sizeof(size_t); // the token copy (n_ctx 2048 here) and the object's header
    if (w->q4 && !w->tiny && !w->draft) CHECK(want == 61984, "the figure of docs/dev/server.md for the synthetic qwen4exp is 61,984 bytes, the formula gives %zu", want);
    CHECK(engine_real_point_bytes(w->e) == want, "a point holds %zu bytes, the formula says %zu (%zu recurrent layers)", engine_real_point_bytes(w->e), want, n_rec);
    return 0;
}

// the state key of a request (ENG_TOKENS)
static void key_of(engine *e, char *key, size_t cap) {
    engine_message m = {.role = "user", .content = "hello"};
    engine_request r = {.messages = &m, .n_messages = 1, .enable_thinking = 0, .tool_choice = ENG_TOOL_AUTO};
    key[0] = 0;
    if (engine_tokenize(e, &r, 7)) return;
    engine_event ev;
    do next_ev(e, &ev);
    while (ev.type != ENG_TOKENS);
    if (ev.state_key) snprintf(key, cap, "%s", ev.state_key);
}

static int c_restore_device(W *w) {
    int n;
    int *p = prompt_of(w, 2, &n); // sys + 2 user turns: points after each and at the start of the answer
    tr base;
    run(w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 4, 0, &base);
    CHECK(!base.rc && base.last == ENG_DONE && base.n_pts == 4, "base turn: %zu points", base.n_pts);
    const size_t first = base.pts[0], second = base.pts[1];
    free(base.slot);
    const size_t at[2] = {second, first};
    for (int k = 0; k < 2; k++) {
        int nt;
        int *tl = tail_user(w, k, &nt);
        size_t n2;
        int *p2 = concat((const engine_token *)p, at[k], tl, (size_t)nt, &n2);
        tr rs, f;
        run(w, p2, n2, ENG_RESUME_RESTORE, at[k], NULL, 4, 0, &rs);
        CHECK(!rs.rc && rs.last == ENG_DONE && rs.cached_prompt == (int64_t)at[k] && rs.cached_done == (int64_t)at[k], "RESTORE at %zu: rc %d cached %lld/%lld", at[k], rs.rc, (long long)rs.cached_prompt, (long long)rs.cached_done);
        engine_real_info i, j;
        engine_real_info_get(w->e, &i);
        run(w, p2, n2, ENG_RESUME_FRESH, 0, NULL, 4, 0, &f);
        engine_real_info_get(w->e, &j);
        if (w->draft) CHECK(i.draft_hash != 0xcbf29ce484222325ull && i.draft_hash == j.draft_hash, "RESTORE at %zu: the draft head proposed %llx, after a fresh prompt %llx", at[k], (unsigned long long)i.draft_hash, (unsigned long long)j.draft_hash);
        CHECK(same_gen(&rs, &f), "RESTORE at %zu: other tokens than a fresh turn (%lld and %lld tokens)", at[k], (long long)rs.completion, (long long)f.completion);
        free(rs.slot); free(f.slot); free(p2); free(tl);
    }
    free(p);
    return 0;
}

// ---- the models

static engine *make(const char *path, int draft, size_t budget_bytes, int delay_ms, char *err, size_t errsz) {
    engine_real_options o = {.log = log_file, .tokenize_threads = 2, .test_restore_points_bytes = budget_bytes, .test_delay_ms = delay_ms, .test_ascii_only = 0};
    o.open = (engine_open_opts){.model = path, .no_config = cfg_file == NULL, .config_path = cfg_file, .restore_points_mib = flag_mib, .n_ctx = 2048, .n_ubatch = ubatch, .n_threads = 2, .gpu = gpu_mode, .given = 1u << PK_CACHE_MIB | 1u << PK_DRAFT_MAX, .flag = {[PK_CACHE_MIB] = (double)cache_flag, [PK_DRAFT_MAX] = draft}};
    if (idle_s > 0) { o.open.interactive = 1; o.open.idle_release = idle_s; o.open.gov_given |= 1u << CK_IDLE_RELEASE; }
    if (gov_gib > 0) { o.open.mem_target_gib = gov_gib; o.open.gov_given |= 1u << CK_MEM_TARGET_GIB; }
    return engine_real_create(&o, err, errsz);
}

static int open_w(W *w, const char *path, int draft, size_t budget_bytes, int delay_ms) {
    char err[400];
    w->e = make(path, draft, budget_bytes, delay_ms, err, sizeof err);
    if (!w->e) { printf("FAIL: engine_real_create(%s): %s\n", path, err); failed++; return 1; }
    { // the state key names the device that the loaded model decodes on, not the one asked for
        engine_real_info i;
        engine_real_info_get(w->e, &i);
        char key[256];
        key_of(w->e, key, sizeof key);
        if (!strstr(key, i.on_gpu ? ";dev=gpu;" : ";dev=cpu;")) { printf("FAIL: the model decodes on the %s, the state key says %s\n", i.on_gpu ? "GPU" : "CPU", key); failed++; return 1; }
        if (gpu_required && !i.on_gpu) { printf("FAIL: there is a device and the model does not decode on it\n"); exit(1); }
        if (gpu_mode && !i.on_gpu) { printf(failed ? "FAILED\n" : "no Level Zero GPU (the model decodes on the CPU): skipped\n"); exit(failed ? 1 : 77); }
    }
    engine_open_opts oo = {.model = path, .no_config = 1, .n_ctx = 512, .n_ubatch = 16, .n_threads = 1, .given = 1u << PK_CACHE_MIB | 1u << PK_DRAFT_MAX, .flag = {[PK_DRAFT_MAX] = 0, [PK_CACHE_MIB] = 64}};
    if (engine_open(&oo, &w->r, err, sizeof err)) { printf("FAIL: engine_open: %s\n", err); failed++; return 1; }
    int n;
    int *x = enc(w, "<|im_end|>\n", &n);
    if (n != 2) { printf("FAIL: the turn end is %d tokens\n", n); failed++; return 1; }
    w->id_end = x[0];
    w->id_nl = x[1];
    free(x);
    w->draft = draft;
    w->q4 = strstr(w->name, "qwen4") != NULL || strstr(w->name, "Qwen4") != NULL;
    return 0;
}

static void close_w(W *w) { engine_destroy(w->e); engine_open_close(&w->r); }

#define RUN(f, w) do { fprintf(stderr, "== %s on %s\n", #f, label); if (f(w)) printf("in %s (%s)\n", #f, label); } while (0)

// The GPU mode with drafting: a synthetic qwen35moe in the shape that the GPU backend takes (8 routed experts, 8 query heads per KV head of 256, DeltaNet state 128) with an MTP block. The head
// of random weights is mostly wrong, so the verify decodes roll back on the device; a greedy turn must give the same tokens with drafting as without it.
static void run_gpu_q35(const char *work) {
    label = "synthetic qwen35moe on the GPU path";
    char path[600];
    snprintf(path, sizeof path, "%s/pts_q35_gpu.gguf", work);
    cfg k = {.n_layer = 2, .n_expert = 8, .n_used = 8, .H = 8, .HK = 1, .Dh = 256, .salt = 5, .D = 512, .F = 256, .Fs = 64, .vocab_text = 1, .mtp = 1, .sstate = 128, .gpu_types = 1};
    write_model(path, &k);
    int plain[64];
    int64_t n_plain = 0;
    for (int draft = 0; draft <= 2; draft += 2) {
        label = draft ? "synthetic qwen35moe on the GPU path, drafting 2" : "synthetic qwen35moe on the GPU path";
        W w = {.name = "synthetic qwen35moe", .tiny = 0};
        if (open_w(&w, path, draft, 0, 0)) return;
        int n;
        int *p = prompt_of(&w, 2, &n);
        tr t;
        run(&w, p, (size_t)n, ENG_RESUME_FRESH, 0, NULL, 24, 0, &t);
        if (t.rc || t.last != ENG_DONE || t.completion < 8 || t.completion > 64) { printf("FAIL: %s: the greedy turn: rc %d, %lld tokens\n", label, t.rc, (long long)t.completion); failed++; }
        else if (!draft) { n_plain = t.completion; memcpy(plain, gen_of(&t), (size_t)n_plain * sizeof *plain); }
        else if (t.completion != n_plain || memcmp(plain, gen_of(&t), (size_t)n_plain * sizeof *plain)) { printf("FAIL: %s: drafting gives other tokens than no drafting (%lld and %lld)\n", label, (long long)t.completion, (long long)n_plain); failed++; }
        free(t.slot); free(p);
        RUN(c_extend, &w);
        RUN(c_restore_device, &w);
        close_w(&w);
    }
}

// the GPU mode: the cases that depend on the device
static void run_gpu(const char *path) {
    label = "tiny Qwen4 on the GPU path";
    W w = {.name = "tiny Qwen4", .tiny = 1};
    if (open_w(&w, path, 0, 0, 0)) return;
    RUN(c_extend, &w);
    RUN(c_restore_device, &w);
    close_w(&w);
    W ws = {.name = "tiny Qwen4", .tiny = 1};
    if (open_w(&ws, path, 0, 0, 80)) return;
    RUN(c_cancel_answer, &ws);
    close_w(&ws);
}

static void run_model(const char *path, const char *name, int draft, int tiny) {
    W w = {.name = name, .tiny = tiny};
    char l[200];
    snprintf(l, sizeof l, "%s%s", name, draft ? ", drafting 2" : "");
    label = l;
    if (open_w(&w, path, draft, 0, 0)) return;
    fprintf(stderr, "%s: one restore point holds %zu bytes of recurrent and conv state\n", label, engine_real_point_bytes(w.e));
    RUN(c_extend, &w);
    RUN(c_restore, &w);
    if (!draft) { RUN(c_fallbacks, &w); RUN(c_error_keeps_slot, &w); }
    if (!draft && tiny) RUN(c_two_clients, &w);
    RUN(c_formula, &w);
    const size_t pb = engine_real_point_bytes(w.e);
    close_w(&w);
    if (draft) return;
    W w4 = {.name = name, .tiny = tiny};
    if (open_w(&w4, path, 0, 4 * pb, 0)) return;
    RUN(c_point_limit, &w4);
    close_w(&w4);
    W w1 = {.name = name, .tiny = tiny};
    if (open_w(&w1, path, 0, pb, 0)) return;
    RUN(c_budget, &w1);
    close_w(&w1);
    W w0 = {.name = name, .tiny = tiny};
    if (open_w(&w0, path, 0, pb - 1, 0)) return;
    RUN(c_budget_none, &w0);
    close_w(&w0);
    W wc = {.name = name, .tiny = tiny, .path = path};
    RUN(c_config, &wc);
    RUN(c_cache_size, &wc);
    {
        idle_s = 1.5;
        W wi = {.name = name, .tiny = tiny, .path = path};
        if (open_w(&wi, path, 0, 0, 0)) return;
        RUN(c_idle, &wi);
        close_w(&wi);
        idle_s = 0;
    }
    {
        gov_gib = 1;
        W wg = {.name = name, .tiny = tiny, .path = path};
        if (open_w(&wg, path, 0, 0, 0)) return;
        RUN(c_governor, &wg);
        close_w(&wg);
        gov_gib = 0;
    }
    for (int cache = 1; cache >= 0; cache--) { // below the smallest cache plus the points: some room for points (synthetic models), and none
        cache_flag = cache;
        flag_mib = 3;
        log_file = tmpfile();
        W wm = {.name = name, .tiny = tiny, .path = path};
        if (!log_file || open_w(&wm, path, 0, 0, 0)) return;
        RUN(c_clamp, &wm);
        close_w(&wm);
        fclose(log_file);
    }
    log_file = NULL;
    cache_flag = 256;
    flag_mib = 0;
    W ws = {.name = name, .tiny = tiny};
    if (open_w(&ws, path, 0, 0, 80)) return;
    RUN(c_cancel_prompt, &ws);
    RUN(c_cancel_answer, &ws);
    close_w(&ws);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_engine_points WORKDIR\n"); return 2; }
    const char *work = argv[1];
    work_dir = work;
    const char *gm = getenv("SLUICE_TEST_POINTS_GPU");
    gpu_required = gm && !strcmp(gm, "require");
    gpu_mode = gm && (gpu_required || atoi(gm) != 0);
    if (getenv("SLUICE_TEST_POINTS_UBATCH")) ubatch = atoi(getenv("SLUICE_TEST_POINTS_UBATCH"));
    mkdir(work, 0777);
    // the governor's readings: calm scripted system memory (whatever carl has free), and the process memory outside the cache and the restore points from a file that the cases write
    static char outside[600], script[600];
    snprintf(outside, sizeof outside, "%s/gov-outside", work);
    snprintf(script, sizeof script, "%s/gov-script", work);
    FILE *sf = fopen(script, "w");
    fputs("0 32768 0\n", sf);
    fclose(sf);
    setenv("SLUICE_TEST_GOV_SCRIPT", script, 1);
    setenv("SLUICE_TEST_GOV_OUTSIDE_FILE", outside, 1);
    outside_file = outside;
    char q4[600], q35[600], q35m[600];
    q4write(work, "pts_q4", &(q4opts){.vocab_text = 1}, q4, NULL);
    snprintf(q35, sizeof q35, "%s/pts_q35.gguf", work);
    snprintf(q35m, sizeof q35m, "%s/pts_q35_mtp.gguf", work);
    cfg k = {.n_layer = 4, .n_expert = 6, .n_used = 3, .H = 8, .HK = 2, .Dh = 32, .salt = 5, .D = 64, .F = 32, .Fs = 32, .vocab_text = 1};
    write_model(q35, &k);
    cfg k2 = k;
    k2.mtp = 1;
    write_model(q35m, &k2);
    const char *gpu_tiny = getenv("SLUICE_TEST_TINY_QWEN4_GGUF");
    if (gpu_mode && getenv("SLUICE_TEST_POINTS_QWEN35")) {
        run_gpu_q35(work);
        printf(failed ? "FAILED\n" : "ok\n");
        return failed ? 1 : 0;
    }
    if (gpu_mode) {
        if (!gpu_tiny || !*gpu_tiny) { printf("no tiny Qwen4 (SLUICE_TEST_TINY_QWEN4_GGUF): skipped\n"); return 77; }
        run_gpu(gpu_tiny);
        printf(failed ? "FAILED\n" : "ok\n");
        return failed ? 1 : 0;
    }
    run_model(q4, "synthetic qwen4exp", 0, 0);
    run_model(q4, "synthetic qwen4exp", 2, 0);
    run_model(q35, "synthetic qwen35moe", 0, 0);
    run_model(q35m, "synthetic qwen35moe with MTP block", 2, 0);
    const char *tiny = getenv("SLUICE_TEST_TINY_QWEN4_GGUF");
    if (tiny && *tiny) {
        run_model(tiny, "tiny Qwen4", 0, 1);
        run_model(tiny, "tiny Qwen4", 2, 1);
    } else fprintf(stderr, "no tiny Qwen4 (SLUICE_TEST_TINY_QWEN4_GGUF): its cases are skipped\n");
    printf(failed ? "FAILED\n" : "ok\n");
    return failed ? 1 : 0;
}
