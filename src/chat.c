#define _GNU_SOURCE
// The turn logic and conversation template rendering, with no terminal UI in it: see chat.h.
#include "chat.h"
#include "draft_ctl.h"
#include "gpu.h"
#include "term.h"
#include "util.h"

#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#define MIN_REPLY 16 // a turn is refused when it plus the assistant suffix plus this many tokens do not fit

static void msg(chat *ch, chat_msg_kind kind, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void msg(chat *ch, chat_msg_kind kind, const char *fmt, ...) {
    char *buf = NULL;
    va_list ap;
    va_start(ap, fmt);
    if (vasprintf(&buf, fmt, ap) < 0) die("out of memory");
    va_end(ap);
    ch->ui.message(ch->ui.u, kind, buf);
    free(buf);
}

static int chat_int(chat *ch) { return ch->int_local || (ch->ui.interrupted && ch->ui.interrupted(ch->ui.u)); }
static void chat_int_clear(chat *ch) {
    ch->int_local = 0;
    if (ch->ui.interrupt_clear) ch->ui.interrupt_clear(ch->ui.u);
}
static void status_tick(chat *ch) { if (ch->ui.status) ch->ui.status(ch->ui.u); }
static void think_ev(chat *ch, chat_think_ev ev) { if (ch->ui.think) ch->ui.think(ch->ui.u, ev); }

chat *chat_new(chat_cfg *c, const chat_ui *ui) {
    chat *ch = xcalloc(1, sizeof *ch);
    ch->c = c;
    ch->ui = *ui;
    ch->system = c->system ? xstrdup(c->system) : NULL;
    ch->show_think = 1;
    ch->tp = tools_active(c->st) ? tool_parser_new(c->st) : NULL;
    tokenizer_add_render_list(c->tk, c->st->v[PK_RENDER_TOKENS].str); // control tokens the profile wants shown (Qwen4's <think> and <tool_call> tags)
    ch->think_end = tokenizer_lookup(c->tk, c->st->v[PK_THINK_CLOSE].str);
    const char *ia = getenv("SLUICE_TEST_INTERRUPT_AFTER");
    ch->test_interrupt_after = ia ? atoi(ia) : 0;
    const char *ip = getenv("SLUICE_TEST_INTERRUPT_PREFILL");
    ch->hook_turn = ip ? atoi(ip) : 0;
    ch->hook_last = ip && strchr(ip, ':') != NULL;
    return ch;
}

void chat_free(chat *ch) {
    if (!ch) return;
    tool_parser_free(ch->tp);
    for (int i = 0; i < ch->n_always; i++) free(ch->always[i]);
    free(ch->system);
    free(ch->hint_preset);
    if (ch->saved) model_state_free(ch->saved);
    draft_ctl_free(ch->dctl);
    free(ch);
}

// ---- output of a reply

static void think_start(chat *ch) {
    if (ch->in_think && ch->show_think) think_ev(ch, CHAT_THINK_BEGIN);
    else if (ch->in_think) think_ev(ch, CHAT_THINK_BEGIN_HIDDEN);
}

static void emit_tok(chat *ch, int tok) {
    char piece[512];
    const size_t w = tokenizer_decode(ch->c->tk, tok, piece, sizeof piece);
    const int hidden = ch->in_think && !ch->show_think;
    ch->ui.token(ch->ui.u, piece, w, hidden);
    if (ch->tp && !ch->in_think) tool_parser_feed(ch->tp, piece, w); // the call is in the text the model wrote after its thinking
    if (ch->in_think && tok == ch->think_end) {
        ch->in_think = 0;
        if (ch->show_think) think_ev(ch, CHAT_THINK_END);
    }
    ch->live_n++;
    if (ch->test_interrupt_after > 0 && ch->live_n >= ch->test_interrupt_after) { ch->test_interrupt_after = -1; ch->int_local = 1; }
    status_tick(ch);
}

typedef enum { STOP_EOS, STOP_LENGTH, STOP_INT, STOP_FULL, STOP_REACH } stop_reason;
static const char *const stop_name[] = {"eos", "length", "interrupted", "context full", "gpu limit"};

static void decode_tokens(chat *ch, const int *ids, int n, int check_int, int *done) {
    chat_cfg *c = ch->c;
    int i = 0;
    for (; i < n; i += c->n_ubatch) {
        if (check_int && i > 0 && chat_int(ch)) break;
        const int k = n - i < c->n_ubatch ? n - i : c->n_ubatch;
        const int left = n - i - k; // N1: the next batch, for the n-gram read-ahead (an interrupt before it only costs the read)
        if (left > 0) model_decode_hint(c->m, ids + i + k, left < c->n_ubatch ? left : c->n_ubatch);
        model_decode(c->m, ids + i, k, c->logits);
        if (check_int && ch->hook_turn == ch->attempts && (ch->hook_last ? i + k >= n : (i == 0 && i + k < n))) { ch->hook_turn = 0; ch->int_local = 1; }
        status_tick(ch);
    }
    *done = i < n ? i : n;
}

// Generates the reply from the logits of the prefill. Every emitted token ends up in the context.
static stop_reason generate(chat *ch, int lim, int *n_gen_out) {
    chat_cfg *c = ch->c;
    const int nv = model_n_vocab(c->m);
    int n_gen = 0;
    stop_reason why = STOP_LENGTH;
    c->smp->n_hist = 0; // the presence window is one reply
    c->smp->hist_pos = 0;
    ch->live = 1;
    ch->live_n = 0;
    ch->live_t0 = now_sec();
    think_start(ch);
    if (c->draft_max > 0) {
        const int D = model_h_width(c->m), n_max = c->draft_max;
        float *dlogits = xaligned((size_t)nv * 4), *dh = xaligned((size_t)D * 4), *rows = xaligned((size_t)(n_max + 2) * (size_t)D * 4);
        int *batch = xmalloc((size_t)(n_max + 1) * sizeof(int));
        if (!ch->dctl) ch->dctl = draft_ctl_new(n_max, c->draft_cost); // kept over the replies: the verify times and the acceptance carry on
        draft_ctl *dc = ch->dctl;
        int done = 0, tok = sampler_sample(c->smp, c->logits, nv, c->sbuf);
        while (!done) {
            if (n_gen >= c->n_predict) { why = STOP_LENGTH; break; }
            if (chat_int(ch)) { why = STOP_INT; break; }
            if (model_n_past(c->m) >= lim) { why = STOP_FULL; break; }
            if (!c->ignore_eos && tokenizer_is_eog(c->tk, tok)) { why = STOP_EOS; break; }
            emit_tok(ch, tok);
            n_gen++;
            sampler_accept(c->smp, tok);
            if (n_gen >= c->n_predict) { // the emitted token still goes into the context
                model_decode(c->m, &tok, 1, c->logits);
                why = STOP_LENGTH;
                break;
            }
            const int cap = draft_ctl_begin(dc);
            int room = lim - model_n_past(c->m) - 1, want = c->n_predict - n_gen - 1;
            int limit = cap < room ? cap : room;
            if (want < limit) limit = want;
            if (limit < 0 || chat_int(ch)) limit = 0; // Ctrl-C during this token: no drafts, the reply ends here
            int n_draft = 0;
            batch[0] = tok;
            memcpy(dh, model_mtp_pending_h(c->m), (size_t)D * 4);
            while (n_draft < limit) {
                const double th = now_sec();
                model_mtp_step(c->m, batch[n_draft], dh, dlogits, dh);
                draft_ctl_head_time(dc, now_sec() - th);
                float top_p_value;
                const int d = sampler_draft(dlogits, nv, &top_p_value);
                if (top_p_value < c->draft_p_min) break;
                const int sr = draft_ctl_step(dc, n_draft + 1, top_p_value);
                if (sr == DRAFT_DROP) break;
                batch[++n_draft] = d;
                if (sr == DRAFT_KEEP_STOP) break;
            }
            model_mtp_rewind(c->m);
            ch->drafted += (uint64_t)n_draft;
            const double tv = now_sec();
            model_decode_rows(c->m, batch, n_draft + 1, n_draft + 1, n_draft);
            const double t_verify = now_sec() - tv;
            const uint64_t acc_before = ch->accepted;
            memcpy(rows, model_mtp_pending_h(c->m), (size_t)D * 4);
            int r = 0, next = 0;
            for (;; r++) {
                model_row_logits(c->m, r, c->logits);
                memcpy(rows + (size_t)(r + 1) * (size_t)D, model_row_h(c->m, r), (size_t)D * 4);
                next = sampler_sample(c->smp, c->logits, nv, c->sbuf);
                if (r == n_draft || next != batch[r + 1]) break;
                ch->accepted++;
                if (!c->ignore_eos && tokenizer_is_eog(c->tk, next)) { done = 1; why = STOP_EOS; }
                if (!done) { emit_tok(ch, next); n_gen++; sampler_accept(c->smp, next); }
                if (done) break;
                if (chat_int(ch)) { // Ctrl-C: keep the tokens up to this one, roll back the rest of the accepted batch
                    r++;
                    model_row_logits(c->m, r, c->logits);
                    memcpy(rows + (size_t)(r + 1) * (size_t)D, model_row_h(c->m, r), (size_t)D * 4);
                    next = batch[r]; // not emitted: the loop head sees the interrupt and stops
                    break;
                }
            }
            if (r < n_draft) model_rollback(c->m, n_draft - r);
            const double tc = now_sec();
            model_mtp_catchup(c->m, batch, rows, r + 1, rows + (size_t)(r + 1) * (size_t)D);
            draft_ctl_head_time(dc, (now_sec() - tc) / (double)(r + 1));
            draft_ctl_end(dc, n_draft, (int)(ch->accepted - acc_before), t_verify);
            tok = next;
        }
        free(dlogits);
        free(dh);
        free(rows);
        free(batch);
    } else {
        for (;; n_gen++) {
            if (n_gen >= c->n_predict) { why = STOP_LENGTH; break; }
            if (chat_int(ch)) { why = STOP_INT; break; }
            if (model_n_past(c->m) >= lim) { why = STOP_FULL; break; }
            const int tok = sampler_sample(c->smp, c->logits, nv, c->sbuf);
            if (!c->ignore_eos && tokenizer_is_eog(c->tk, tok)) { why = STOP_EOS; break; }
            sampler_accept(c->smp, tok);
            emit_tok(ch, tok);
            model_decode(c->m, &tok, 1, c->logits);
        }
    }
    if (ch->in_think && ch->show_think) { ch->in_think = 0; think_ev(ch, CHAT_THINK_CUT); }
    ch->live = 0;
    *n_gen_out = n_gen;
    return why;
}

// ---- one turn

static int encode_suffix(chat *ch, int **ids) {
    const char *as = ch->c->st->v[PK_ASSISTANT_SUFFIX].str;
    int n = 0;
    *ids = tokenizer_encode(ch->c->tk, as, strlen(as), &n);
    return n;
}

// ---- tool calls

static int class_allowed(const chat *ch, const char *cls) {
    for (int i = 0; i < ch->n_always; i++) if (!strcmp(ch->always[i], cls)) return 1;
    return 0;
}

// Runs one call (asking when the rules say so) and returns the result text for the model.
// user: the call was typed with /tool.
static char *run_one_call(chat *ch, const tool_call *c, int user, int *status_out) {
    char summary[300], why[256], cls[64];
    tools_describe(c, summary, sizeof summary);
    const int n = ++ch->tool_n;
    if (ch->ui.tool_call) ch->ui.tool_call(ch->ui.u, n, summary);
    int status = 0, allow = 0, need = 0;
    char *res = NULL;
    const tool_verdict v = tools_check(c, why, sizeof why, cls, sizeof cls, &need);
    if (c->error || !c->name) status = 3;
    if (v == TV_REFUSE) {
        status = 2;
        char t[400];
        snprintf(t, sizeof t, "error: refused: %s. Tools only read inside the project root.", why);
        res = xstrdup(t);
    } else if (v == TV_ASK && !class_allowed(ch, cls)) {
        const int a = ch->ui.tool_approve ? ch->ui.tool_approve(ch->ui.u, c, why, cls) : 0;
        if (a == 2 && ch->n_always < 16) ch->always[ch->n_always++] = xstrdup(cls);
        if (a > 0) allow = need; // the approval opens what the call's own target needs, nothing more
        else {
            status = 1;
            char t[400];
            snprintf(t, sizeof t, "error: the user did not allow this call (%s)", why);
            res = xstrdup(t);
        }
    } else if (v == TV_ASK) allow = need;
    if (!res) {
        int cut = 0;
        res = tools_execute(c, allow, &cut);
        if (!status && !strncmp(res, "error: ", 7)) status = 3;
    }
    if (status_out) *status_out = status;
    if (ch->ui.tool_result) ch->ui.tool_result(ch->ui.u, n, summary, res, status, user);
    return res;
}

#define TOOL_TURN_BYTES (64 * 1024) // the results of one user turn together

static char *run_tool_call(chat *ch, const tool_call *c) {
    if (ch->tool_turn_calls >= tools_max_calls()) { // a call beyond the limit is answered with an error, in the result turn like any result, and the model answers
        char t[200];
        snprintf(t, sizeof t, "error: tool call limit reached (%d calls this turn); answer with what you have", tools_max_calls());
        ch->tool_n++;
        if (ch->ui.tool_result) ch->ui.tool_result(ch->ui.u, ch->tool_n, c->name ? c->name : "(malformed call)", t, 2, 0);
        return xstrdup(t);
    }
    ch->tool_turn_calls++;
    char *res = run_one_call(ch, c, 0, NULL);
    size_t len = strlen(res);
    if (ch->tool_turn_bytes + len > TOOL_TURN_BYTES) {
        const size_t room = TOOL_TURN_BYTES > ch->tool_turn_bytes ? TOOL_TURN_BYTES - ch->tool_turn_bytes : 0;
        size_t l = room < len ? room : len;
        while (l && ((unsigned char)res[l] & 0xc0) == 0x80) l--;
        char *r2 = xmalloc(l + 100);
        snprintf(r2, l + 100, "%.*s\n[cut: the results of this turn reached 64 KiB]", (int)l, res);
        free(res);
        res = r2;
        len = strlen(res);
    }
    ch->tool_turn_bytes += len;
    return res;
}

// The text of the next pass after tool calls: the user turn with the results, the assistant prefix and the thinking switch. The results are cut to what fits the context (with a
// note in each cut result), keeping room for the assistant suffix and a reply; NULL (after a message) when even the shortest cut does not fit.
#define REPLY_RESERVE 256
static char *tool_follow_up(chat *ch, char *const *results, int n) {
    chat_cfg *c = ch->c;
    settings *st = c->st;
    const char *us = st->v[PK_USER_SUFFIX].str;
    const char *ap = st->v[PK_ASSISTANT_PREFIX].str ? st->v[PK_ASSISTANT_PREFIX].str : "";
    const char *think = st->v[st->v[PK_THINK].num != 0 ? PK_THINK_ON : PK_THINK_OFF].str;
    const int add_suf = !(st->v[PK_TOOL_RESPONSE_SUFFIX].str && !strcmp(st->v[PK_TOOL_RESPONSE_SUFFIX].str, "off"));
    int *suf;
    const int n_suf = encode_suffix(ch, &suf);
    free(suf);
    const int room = c->n_ctx - model_n_past(c->m) - n_suf - MIN_REPLY - REPLY_RESERVE;
    size_t cap = 0;
    for (int i = 0; i < n; i++) if (strlen(results[i]) > cap) cap = strlen(results[i]);
    char **cutr = xmalloc((size_t)n * sizeof *cutr);
    for (int attempt = 0;; attempt++) {
        for (int i = 0; i < n; i++) {
            const size_t len = strlen(results[i]);
            if (len <= cap) { cutr[i] = xstrdup(results[i]); continue; }
            size_t l = cap;
            while (l && ((unsigned char)results[i][l] & 0xc0) == 0x80) l--;
            cutr[i] = xmalloc(l + 64);
            snprintf(cutr[i], l + 64, "%.*s\n[cut: the result was cut to fit the context]", (int)l, results[i]);
        }
        char *turn = tools_response_turn(st, cutr, n);
        for (int i = 0; i < n; i++) free(cutr[i]);
        const char *suf_s = add_suf ? us : "";
        const size_t cp = strlen(turn) + strlen(suf_s) + strlen(ap) + strlen(think) + 1;
        char *w = xmalloc(cp);
        snprintf(w, cp, "%s%s%s%s", turn, suf_s, ap, think);
        free(turn);
        int n_ids = 0;
        int *ids = tokenizer_encode(c->tk, w, strlen(w), &n_ids);
        free(ids);
        if (n_ids <= room) {
            free(cutr);
            if (attempt) msg(ch, CHAT_ERR, "note: the tool results were cut to fit the context (%d of %d tokens left)\n", c->n_ctx - model_n_past(c->m), c->n_ctx);
            return w;
        }
        free(w);
        if (cap <= 32 || room <= 0) {
            free(cutr);
            msg(ch, CHAT_ERR, "the context is full: the tool results do not fit even cut (%d of %d tokens left). /reset starts a new conversation\n", c->n_ctx - model_n_past(c->m), c->n_ctx);
            return NULL;
        }
        cap /= 2;
    }
}

// One model pass: the prompt text w (owned) is encoded, prefilled, the reply generated and the assistant suffix added. 0: done (ch->last_why says how the reply stopped),
// 1: Ctrl-C dropped it before the first reply token, 2: it does not fit the context.
static int run_prompt(chat *ch, char *w) {
    chat_cfg *c = ch->c;
    settings *st = c->st;
    (void)st;
    if (ch->tp) tool_parser_reset(ch->tp);
    int n_ids;
    int *ids = tokenizer_encode(c->tk, w, strlen(w), &n_ids);
    free(w);
    int *suf;
    const int n_suf = encode_suffix(ch, &suf);
    const int n_past = model_n_past(c->m);
    char reach_why[300];
    const int reach = model_context_reach(c->m, reach_why, sizeof reach_why);
    if (reach_why[0] && n_past + n_ids > reach) { // nothing is inserted
        msg(ch, CHAT_ERR, "this turn (%d tokens) does not fit: the context holds %d and %s. Nothing was added; /reset starts a new conversation\n", n_ids, n_past, reach_why);
        free(ids);
        free(suf);
        return 2;
    }
    if (n_ids + n_suf + MIN_REPLY > c->n_ctx - n_past) { // nothing is inserted
        char a[24], b[24], d[24];
        fmt_int(a, sizeof a, n_ids);
        fmt_int(b, sizeof b, n_past);
        fmt_int(d, sizeof d, c->n_ctx);
        msg(ch, CHAT_ERR, "this turn (%s tokens) does not fit: the context holds %s of %s tokens. Nothing was added; /reset starts a new conversation\n", a, b, d);
        free(ids);
        free(suf);
        return 2;
    }
    chat_int_clear(ch);
    if (ch->test_interrupt_after == 0) ch->test_interrupt_after = -1;
    ch->in_think = st->v[PK_THINK].num != 0;
    const int n_before = n_past;
    // The state is saved before every turn: Ctrl-C before the first reply token drops the turn (the context is exactly as before it),
    // Ctrl-C after that keeps the partial reply.
    if (!ch->saved) ch->saved = model_state_new(c->m);
    model_state_save(c->m, ch->saved);
    ch->attempts++;
    const double t0 = now_sec();
    int n_done = 0;
    decode_tokens(ch, ids, n_ids, 1, &n_done);
    const double t1 = now_sec();
    int n_gen = 0;
    stop_reason why = STOP_INT;
    if (n_done == n_ids && !chat_int(ch)) why = generate(ch, reach - n_suf, &n_gen);
    if (why == STOP_FULL && reach_why[0]) why = STOP_REACH;
    if (why == STOP_INT && n_gen == 0) {
        if (!model_state_load(c->m, ch->saved)) die("cannot restore the state before the interrupted turn");
        chat_int_clear(ch);
        ch->live = 0;
        msg(ch, CHAT_ERR, "\ninterrupted before the first reply token: turn dropped, nothing was added\n");
        free(ids);
        free(suf);
        if (ch->ui.turn_end) ch->ui.turn_end(ch->ui.u, 1);
        return 1;
    }
    const int ctx_after_prompt = n_before + n_ids;
    const double t2 = now_sec();
    if (chat_int(ch)) chat_int_clear(ch);
    int dummy;
    if (!reach_why[0] || model_n_past(c->m) + n_suf <= reach) decode_tokens(ch, suf, n_suf, 0, &dummy); // the end of the assistant turn, as the template wants (not past the GPU's reach)
    if (ch->ui.reply_end) ch->ui.reply_end(ch->ui.u);
    free(ids);
    free(suf);
    ch->turns++;
    ch->sess_turns++;
    ch->usage.prompt_tokens += n_done;
    ch->usage.completion_tokens += n_gen;
    ch->usage.prefill_s += t1 - t0;
    ch->usage.gen_s += t2 - t1;
    ch->usage.passes++;
    ch->sess_prompt += n_done;
    ch->sess_gen += n_gen;
    ch->sess_prefill_s += t1 - t0;
    ch->sess_gen_s += t2 - t1;
    if (t1 > t0 && n_done > 0) ch->last_prefill_tps = n_done / (t1 - t0);
    if (t2 > t1 && n_gen > 0) ch->last_gen_tps = n_gen / (t2 - t1);
    if (why == STOP_FULL) msg(ch, CHAT_ERR, "context full at %d tokens: the reply stopped. /reset starts a new conversation\n", c->n_ctx);
    else if (why == STOP_REACH) msg(ch, CHAT_ERR, "the reply stopped: %s. /reset starts a new conversation\n", reach_why);
    else if (why == STOP_INT) msg(ch, CHAT_ERR, "(interrupted)\n");
    if ((int)(100.0 * model_n_past(c->m) / c->n_ctx) >= 90 && why != STOP_FULL) msg(ch, CHAT_ERR, "ctx %d%% - /reset starts a new conversation\n", (int)(100.0 * model_n_past(c->m) / c->n_ctx));
    if (c->stats)
        msg(ch, CHAT_ERR, "turn %d: prompt %d tokens (context %d -> %d) in %.2f s, generated %d tokens in %.2f s (%.2f tok/s), stop %s, context now %d/%d\n", ch->sess_turns, n_done,
            n_before, ctx_after_prompt, t1 - t0, n_gen, t2 - t1, t2 > t1 ? n_gen / (t2 - t1) : 0.0, stop_name[why],
            model_n_past(c->m), c->n_ctx);
    if (c->stats && getenv("SLUICE_TEST_MEM_TRACE")) { // test only (tools/soak.py): the SYCL imports after each turn
        size_t imp_total, imp_live;
        gpu_import_counts(&imp_total, &imp_live);
        msg(ch, CHAT_ERR, "mem %d: imports total %zu live %zu\n", ch->sess_turns, imp_total, imp_live);
    }
    if (ch->ui.turn_end) ch->ui.turn_end(ch->ui.u, 0);
    if (ch->tp) tool_parser_finish(ch->tp);
    ch->last_why = (int)why;
    return 0;
}


static void run_turn_impl(chat *ch, const char *text);

// A turn: the idle clock stops while it runs, and an expert cache given back while idle is regrown first (normally the first key of the input started that, and this
// only waits).
void chat_run_turn(chat *ch, const char *text) {
    model_regrow_cache(ch->c->m);
    term_idle_busy(1);
    run_turn_impl(ch, text);
    term_idle_busy(0);
}

static char *system_turn(const settings *st, const char *system, const char *tools_block, char *err, size_t errsz);

// The text of a user message with everything the template puts around it (docs/dev/model.md, "Chat rendering"). `first` is the first message of a conversation: it
// starts with the system turn. Without chat.effort_line (Qwen3.6) that turn exists only when there is a system prompt or a tools block, and holds them (the tools
// block, chat.system_join and the prompt in one turn). With it (Qwen4) the turn is always there: the effort line, then the tools block, and the system prompt
// follows as a turn of its own when chat.system_separate is on (in the same turn after chat.system_join otherwise). The user turn ends with the assistant prefix and
// the thinking switch (chat.think_on, or chat.think_off when thinking is off, which is also effort `off`). Returns a malloc'd string, or NULL with the reason in err.
char *chat_render_prompt(const settings *st, const char *system, const char *tools_block, int first, const char *text, char *err, size_t errsz) {
    const char *up = st->v[PK_USER_PREFIX].str, *us = st->v[PK_USER_SUFFIX].str;
    const char *ap = st->v[PK_ASSISTANT_PREFIX].str ? st->v[PK_ASSISTANT_PREFIX].str : "";
    const char *think = st->v[st->v[PK_THINK].num != 0 ? PK_THINK_ON : PK_THINK_OFF].str;
    if (!up || !us || !think || !st->v[PK_ASSISTANT_SUFFIX].str) {
        snprintf(err, errsz, "the model's profile lacks chat.user_prefix, user_suffix, assistant_suffix, think_on or think_off");
        return NULL;
    }
    char *head = first ? system_turn(st, system, tools_block, err, errsz) : xstrdup("");
    if (!head) return NULL;
    const size_t cap = strlen(head) + strlen(text) + strlen(up) + strlen(us) + strlen(ap) + strlen(think) + 1;
    char *w = xmalloc(cap);
    snprintf(w, cap, "%s%s%s%s%s%s", head, up, text, us, ap, think);
    free(head);
    return w;
}

static void run_turn_impl(chat *ch, const char *text) {
    chat_cfg *c = ch->c;
    settings *st = c->st;
    ch->usage = (chat_usage){0}; // a turn that is refused before it begins (a profile without its pieces) leaves nothing of the one before
    char *tools_block = ch->turns == 0 && ch->tp ? tools_system_block(st) : NULL; // the first turn of a conversation tells the model about the tools
    char err[512];
    char *w = chat_render_prompt(st, ch->system, tools_block, ch->turns == 0, text, err, sizeof err);
    free(tools_block);
    if (!w) { msg(ch, CHAT_ERR, "error: %s\n", err); return; }
    ch->tool_turn_calls = 0;
    ch->tool_turn_bytes = 0;
    ch->usage.cached_tokens = model_n_past(c->m); // the tokens the model state already holds
    ch->usage.prompt_tokens = ch->usage.cached_tokens;
    int rc = run_prompt(ch, w);
    int limit_passes = 0;
    while (rc == 0 && ch->tp && ch->last_why != STOP_INT && tool_parser_count(ch->tp) > 0) {
        const int nc = tool_parser_count(ch->tp);
        if (ch->tool_turn_calls >= tools_max_calls() && ++limit_passes > 3) { // the model keeps calling after the limit errors: say so and end the turn
            msg(ch, CHAT_ERR, "(tool call limit of %d reached: the model kept calling tools; the turn is stopped)\n", tools_max_calls());
            break;
        }
        char **results = xmalloc((size_t)nc * sizeof *results);
        int n_res = 0, stopped = 0;
        for (int i = 0; i < nc; i++) {
            if (chat_int(ch)) { stopped = 1; break; }
            results[n_res++] = run_tool_call(ch, tool_parser_call(ch->tp, i));
        }
        if (stopped || chat_int(ch)) {
            for (int i = 0; i < n_res; i++) free(results[i]);
            free(results);
            chat_int_clear(ch);
            msg(ch, CHAT_ERR, "(tool calls interrupted)\n");
            break;
        }
        w = tool_follow_up(ch, results, n_res);
        for (int i = 0; i < n_res; i++) free(results[i]);
        free(results);
        if (!w) break;
        rc = run_prompt(ch, w);
    }
}

// ---- commands

void chat_new_conversation(chat *ch) {
    model_reset(ch->c->m);
    ch->turns = 0;
    if (ch->ui.new_conversation) ch->ui.new_conversation(ch->ui.u);
}

// ---- the message-list entry (M2p-a): a whole conversation rendered as the CLI's turns would have rendered it, for the server's engine

typedef struct { char *p; size_t n, cap; } rbuf;
static void rb_add_n(rbuf *b, const char *s, size_t l) {
    if (!s || !l) return;
    if (b->n + l + 1 > b->cap) { b->cap = (b->n + l + 1) * 2; b->p = realloc(b->p, b->cap); if (!b->p) die("out of memory"); }
    memcpy(b->p + b->n, s, l);
    b->n += l;
    b->p[b->n] = 0;
}
static void rb_add(rbuf *b, const char *s) {
    if (!s) return;
    rb_add_n(b, s, strlen(s));
}
static char *rb_take(rbuf *b) { if (!b->p) rb_add(b, ""); return b->p; }

static int tool_is_json(const settings *st) {
    return st->v[PK_TOOL_FORMAT].str && !strcmp(st->v[PK_TOOL_FORMAT].str, "json");
}

static void rb_json_str(rbuf *b, const char *s) {
    rb_add(b, "\"");
    for (const unsigned char *p = (const unsigned char *)s; p && *p; p++) {
        char esc[8];
        if (*p == '"') rb_add(b, "\\\"");
        else if (*p == '\\') rb_add(b, "\\\\");
        else if (*p == '\b') rb_add(b, "\\b");
        else if (*p == '\f') rb_add(b, "\\f");
        else if (*p == '\n') rb_add(b, "\\n");
        else if (*p == '\r') rb_add(b, "\\r");
        else if (*p == '\t') rb_add(b, "\\t");
        else if (*p < 0x20) { snprintf(esc, sizeof esc, "\\u%04x", *p); rb_add(b, esc); }
        else { esc[0] = (char)*p; esc[1] = 0; rb_add(b, esc); }
    }
    rb_add(b, "\"");
}

// The system turn of the first message of a conversation, "" when there is none (chat_render_prompt's rule, see there). NULL with err when a piece is missing.
static char *system_turn(const settings *st, const char *system, const char *tools_block, char *err, size_t errsz) {
    const char *sp = st->v[PK_SYSTEM_PREFIX].str, *ss = st->v[PK_SYSTEM_SUFFIX].str;
    const char *join = st->v[PK_TOOL_SYSTEM_JOIN].str, *effort_line = st->v[PK_EFFORT_LINE].str;
    const char *bos = st->v[PK_BOS].str;
    const int has_sys = system && *system;
    const int separate = st->v[PK_SYSTEM_SEPARATE].str && !strcmp(st->v[PK_SYSTEM_SEPARATE].str, "on");
    const int sys_first = st->v[PK_SYSTEM_FIRST].str && !strcmp(st->v[PK_SYSTEM_FIRST].str, "on");
    if (!(bos || effort_line || has_sys || tools_block)) return xstrdup("");
    if ((has_sys || (!sys_first && (effort_line || tools_block))) && (!sp || !ss)) {
        snprintf(err, errsz, "a system prompt needs chat.system_prefix and chat.system_suffix in the model's profile");
        return NULL;
    }
    char *line = NULL;
    if (effort_line) {
        const char *level = settings_effort(st), *at = strstr(effort_line, "{effort}");
        if (!level || !at) {
            snprintf(err, errsz, "the model's profile has chat.effort_line without a usable effort level");
            return NULL;
        }
        line = xmalloc(strlen(effort_line) + strlen(level) + 1);
        sprintf(line, "%.*s%s%s", (int)(at - effort_line), effort_line, level, at + strlen("{effort}"));
    }
    rbuf b = {0};
    if (bos) rb_add(&b, bos);
    if (sys_first) {
        if (has_sys) { rb_add(&b, sp); rb_add(&b, system); rb_add(&b, ss); }
        if (tools_block) rb_add(&b, tools_block);
        if (line) rb_add(&b, line);
        free(line);
        return rb_take(&b);
    }
    if (effort_line || has_sys || tools_block) {
        rb_add(&b, sp);
        rb_add(&b, line);
        rb_add(&b, tools_block);
        if (!(effort_line && separate)) {
            if (tools_block && has_sys) rb_add(&b, join);
            if (has_sys) rb_add(&b, system);
        }
        rb_add(&b, ss);
        if (effort_line && separate && has_sys) {
            rb_add(&b, sp);
            rb_add(&b, system);
            rb_add(&b, ss);
        }
    }
    free(line);
    return rb_take(&b);
}

static int tool_pieces_ok(const settings *st) {
    if (tool_is_json(st)) {
        static const int jkeys[] = {PK_TOOL_SYSTEM_HEAD, PK_TOOL_SYSTEM_TAIL, PK_TOOL_CALL_OPEN, PK_TOOL_ARGS_OPEN, PK_TOOL_RESPONSE_OPEN, PK_TOOL_RESPONSE_CLOSE};
        for (size_t i = 0; i < sizeof jkeys / sizeof *jkeys; i++) if (!st->v[jkeys[i]].str) return 0;
        return 1;
    }
    static const int keys[] = {PK_TOOL_SYSTEM_HEAD, PK_TOOL_ITEM_PREFIX, PK_TOOL_SYSTEM_TAIL, PK_TOOL_CALL_OPEN, PK_TOOL_CALL_CLOSE, PK_TOOL_FUNCTION_OPEN, PK_TOOL_FUNCTION_CLOSE,
                               PK_TOOL_PARAM_OPEN, PK_TOOL_PARAM_CLOSE, PK_TOOL_NAME_END, PK_TOOL_RESPONSE_TURN, PK_TOOL_RESPONSE_OPEN, PK_TOOL_RESPONSE_CLOSE};
    for (size_t i = 0; i < sizeof keys / sizeof *keys; i++) if (!st->v[keys[i]].str) return 0;
    return 1;
}

// One call as the model writes it: XML (<tool_call>\n<function=NAME>...) or JSON ([TOOL_CALLS]NAME[ARGS]{...}).
static void render_call(rbuf *b, const settings *st, const chat_call *c) {
    if (tool_is_json(st)) {
        rb_add(b, st->v[PK_TOOL_CALL_OPEN].str);
        rb_add(b, c->name);
        rb_add(b, st->v[PK_TOOL_ARGS_OPEN].str);
        rb_add(b, "{");
        for (size_t i = 0; i < c->n; i++) {
            if (i) rb_add(b, ", ");
            rb_json_str(b, c->k[i]);
            rb_add(b, ": ");
            rb_json_str(b, c->v[i]);
        }
        rb_add(b, "}");
        return;
    }
    rb_add(b, st->v[PK_TOOL_CALL_OPEN].str);
    rb_add(b, "\n");
    rb_add(b, st->v[PK_TOOL_FUNCTION_OPEN].str);
    rb_add(b, c->name);
    rb_add(b, st->v[PK_TOOL_NAME_END].str);
    rb_add(b, "\n");
    for (size_t i = 0; i < c->n; i++) {
        rb_add(b, st->v[PK_TOOL_PARAM_OPEN].str);
        rb_add(b, c->k[i]);
        rb_add(b, st->v[PK_TOOL_NAME_END].str);
        rb_add(b, "\n");
        rb_add(b, c->v[i]);
        rb_add(b, "\n");
        rb_add(b, st->v[PK_TOOL_PARAM_CLOSE].str);
        rb_add(b, "\n");
    }
    rb_add(b, st->v[PK_TOOL_FUNCTION_CLOSE].str);
    rb_add(b, "\n");
    rb_add(b, st->v[PK_TOOL_CALL_CLOSE].str);
}

static int render_text_with_images(rbuf *o, const settings *st, const chat_message *m, char *err, size_t errsz) {
    if (m->n_images && m->image_offsets) {
        const char *vs = st->v[PK_VISION_START].str;
        const char *ip = st->v[PK_IMAGE_PAD].str;
        const char *ve = st->v[PK_VISION_END].str;
        if (!vs || !ip || !ve) {
            snprintf(err, errsz, "the model's profile lacks chat.vision_start, chat.image_pad, or chat.vision_end");
            return -1;
        }
        const char *content = m->content ? m->content : "";
        const size_t clen = strlen(content);
        size_t cur = 0;
        for (size_t k = 0; k < m->n_images; k++) {
            size_t off = m->image_offsets[k];
            if (off > clen) off = clen;
            if (off < cur) off = cur;
            rb_add_n(o, content + cur, off - cur);
            rb_add(o, vs);
            rb_add(o, ip);
            rb_add(o, ve);
            cur = off;
        }
        rb_add_n(o, content + cur, clen - cur);
    } else {
        rb_add(o, m->content);
    }
    return 0;
}

char *chat_render_messages(const settings *st, const chat_conversation *c, char *err, size_t errsz) {
    const char *up = st->v[PK_USER_PREFIX].str, *us = st->v[PK_USER_SUFFIX].str;
    const char *ap = st->v[PK_ASSISTANT_PREFIX].str ? st->v[PK_ASSISTANT_PREFIX].str : "";
    const char *as = st->v[PK_ASSISTANT_SUFFIX].str;
    const char *sp = st->v[PK_SYSTEM_PREFIX].str, *ss = st->v[PK_SYSTEM_SUFFIX].str, *join = st->v[PK_TOOL_SYSTEM_JOIN].str, *close = st->v[PK_THINK_CLOSE].str;
    const char *think_on = st->v[PK_THINK_ON].str, *think_off = st->v[PK_THINK_OFF].str;
    const char *think = st->v[st->v[PK_THINK].num != 0 ? PK_THINK_ON : PK_THINK_OFF].str;
    const int json_tools = tool_is_json(st);
    const int add_resp_suf = !(st->v[PK_TOOL_RESPONSE_SUFFIX].str && !strcmp(st->v[PK_TOOL_RESPONSE_SUFFIX].str, "off"));
    if (!up || !us || !as || !think_on || !think_off) {
        snprintf(err, errsz, "the model's profile lacks chat.user_prefix, user_suffix, assistant_suffix, think_on or think_off");
        return NULL;
    }
    if ((c->n_tools || c->force_call) && !tool_pieces_ok(st)) {
        snprintf(err, errsz, "the model's profile has no tool calling (the tool.* keys): tools cannot be rendered");
        return NULL;
    }
    size_t i = 0;
    rbuf sys = {0};
    int n_sys = 0;
    for (; i < c->n && !strcmp(c->msgs[i].role, "system"); i++) { // the leading system messages are one system prompt
        if (n_sys++ && join) rb_add(&sys, join);
        rb_add(&sys, c->msgs[i].content);
    }
    rbuf tb = {0};
    if (c->n_tools) {
        rb_add(&tb, st->v[PK_TOOL_SYSTEM_HEAD].str);
        for (size_t k = 0; k < c->n_tools; k++) {
            if (k && st->v[PK_TOOL_ITEM_SEP].str) rb_add(&tb, st->v[PK_TOOL_ITEM_SEP].str);
            if (st->v[PK_TOOL_ITEM_PREFIX].str) rb_add(&tb, st->v[PK_TOOL_ITEM_PREFIX].str);
            rb_add(&tb, c->tools[k]);
        }
        rb_add(&tb, st->v[PK_TOOL_SYSTEM_TAIL].str);
    }
    char *head = system_turn(st, sys.p, tb.p, err, errsz);
    free(sys.p);
    free(tb.p);
    if (!head) return NULL;
    rbuf o = {0};
    rb_add(&o, head);
    free(head);
    for (; i < c->n; i++) {
        const chat_message *m = &c->msgs[i];
        if (!strcmp(m->role, "user")) {
            rb_add(&o, up);
            if (render_text_with_images(&o, st, m, err, errsz)) {
                free(o.p);
                return NULL;
            }
            rb_add(&o, us);
        } else if (!strcmp(m->role, "assistant")) {
            rb_add(&o, ap);
            if (m->reasoning && close) {
                rb_add(&o, think_on);
                rb_add(&o, m->reasoning);
                rb_add(&o, close);
            } else rb_add(&o, think_off);
            rb_add(&o, m->content);
            if (m->n_calls && !tool_pieces_ok(st)) {
                snprintf(err, errsz, "the model's profile has no tool calling (the tool.* keys): the assistant's tool calls cannot be rendered");
                free(o.p);
                return NULL;
            }
            for (size_t k = 0; k < m->n_calls; k++) {
                if (!json_tools) rb_add(&o, k ? "\n" : m->content && *m->content ? "\n\n" : "");
                render_call(&o, st, &m->calls[k]);
            }
            rb_add(&o, as);
        } else if (!strcmp(m->role, "tool")) {
            size_t j = i;
            while (j < c->n && !strcmp(c->msgs[j].role, "tool")) j++;
            if (!tool_pieces_ok(st)) {
                snprintf(err, errsz, "the model's profile has no tool calling (the tool.* keys): tool results cannot be rendered");
                free(o.p);
                return NULL;
            }
            const size_t nt = j - i;
            char **res = xmalloc(nt * sizeof *res);
            char **owned = xcalloc(nt, sizeof *owned);
            for (size_t k = i; k < j; k++) {
                const chat_message *tm = &c->msgs[k];
                if (tm->n_images && tm->image_offsets) {
                    rbuf tmp = {0};
                    if (render_text_with_images(&tmp, st, tm, err, errsz)) {
                        free(tmp.p);
                        for (size_t q = 0; q < nt; q++) free(owned[q]);
                        free(owned);
                        free(res);
                        free(o.p);
                        return NULL;
                    }
                    owned[k - i] = rb_take(&tmp);
                    res[k - i] = owned[k - i];
                } else {
                    res[k - i] = (char *)(tm->content ? tm->content : "");
                }
            }
            char *turn = tools_response_turn(st, res, (int)nt);
            rb_add(&o, turn);
            if (add_resp_suf) rb_add(&o, us);
            free(turn);
            for (size_t q = 0; q < nt; q++) free(owned[q]);
            free(owned);
            free(res);
            i = j - 1;
        } else if (!strcmp(m->role, "system")) { // a system message after the conversation began
            if (!sp || !ss) {
                snprintf(err, errsz, "a system prompt needs chat.system_prefix and chat.system_suffix in the model's profile");
                free(o.p);
                return NULL;
            }
            rb_add(&o, sp);
            rb_add(&o, m->content);
            rb_add(&o, ss);
        } else {
            snprintf(err, errsz, "unknown message role '%s'", m->role);
            free(o.p);
            return NULL;
        }
    }
    rb_add(&o, ap);
    rb_add(&o, c->force_call ? think_off : think); // a forced call is the answer itself, never part of the thinking
    if (c->force_call) { // the call is forced: the answer starts with the profile's opener of a call (and the function's name)
        rb_add(&o, st->v[PK_TOOL_CALL_OPEN].str);
        if (json_tools) {
            if (c->force_name) {
                rb_add(&o, c->force_name);
                rb_add(&o, st->v[PK_TOOL_ARGS_OPEN].str);
            }
        } else {
            rb_add(&o, "\n");
            rb_add(&o, st->v[PK_TOOL_FUNCTION_OPEN].str);
            if (c->force_name) {
                rb_add(&o, c->force_name);
                rb_add(&o, st->v[PK_TOOL_NAME_END].str);
                rb_add(&o, "\n");
            }
        }
    }
    rb_add(&o, c->prefill);
    return rb_take(&o);
}

chat_usage chat_last_usage(const chat *ch) { return ch->usage; }
