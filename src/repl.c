#define _GNU_SOURCE
// The interactive mode (-i): conversation turns in one process, commands, Ctrl-C, and the status bar on the terminal's last line.
// One thread, one writer: the bar is redrawn from the generation loop and at the prompt, never from a signal handler.
// Where the terminal is restored: term_restore() (raw mode off, bracketed paste off, scroll region reset, bar line cleared) runs from bar_end() on a
// normal return, from atexit (exit() and die()), and from on_fatal() for SIGTERM, SIGHUP, SIGSEGV, SIGABRT, SIGBUS, SIGFPE and SIGILL, which then re-raise.
// The line editor's raw mode and bracketed paste (on from the first prompt) are undone by ed_leave(), which term_restore() calls first.
#include "repl.h"
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>

#define MIN_REPLY 16 // a turn is refused when it plus the assistant suffix plus this many tokens do not fit
#define PROMPT_QUIT_SECONDS 3.0

static volatile sig_atomic_t g_int, g_winch, g_restore_armed;
static int bar_on, bar_rows, bar_cols, fancy;
static char restore_seq[64];
static size_t restore_len;

static void wr(const char *s, size_t n) {
    while (n) {
        const ssize_t w = write(1, s, n);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return;
        s += w;
        n -= (size_t)w;
    }
}

static struct termios ed_orig;
static volatile sig_atomic_t g_ed_active;

// Cooked mode and bracketed paste off; tcsetattr and write are async-signal-safe, so the fatal-signal handler may call this.
static void ed_leave(void) {
    if (!g_ed_active) return;
    g_ed_active = 0;
    tcsetattr(0, TCSANOW, &ed_orig);
    wr("\033[?2004l", 8);
}

static void term_restore(void) {
    ed_leave();
    if (!g_restore_armed) return;
    g_restore_armed = 0;
    wr(restore_seq, restore_len);
}

static void on_fatal(int sig) {
    term_restore();
    signal(sig, SIG_DFL);
    raise(sig);
}
// The handlers set a flag and write a byte to a self-pipe, which the prompt polls together with stdin: whichever thread the kernel hands
// the signal to, the main thread wakes up and sees the flag. main.c also blocks SIGINT and SIGWINCH while the worker threads are created.
static int sig_pipe[2] = {-1, -1};
static void wake_main(void) {
    const int e = errno;
    const char b = 1;
    if (sig_pipe[1] >= 0) { ssize_t r = write(sig_pipe[1], &b, 1); (void)r; }
    errno = e;
}
static void on_int(int sig) { (void)sig; g_int = 1; wake_main(); }
static void on_winch(int sig) { (void)sig; g_winch = 1; wake_main(); }

static void install_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sigemptyset(&sa.sa_mask);
    sa.sa_handler = on_fatal;
    sa.sa_flags = SA_RESETHAND | SA_NODEFER;
    const int fatal[] = {SIGTERM, SIGHUP, SIGSEGV, SIGABRT, SIGBUS, SIGFPE, SIGILL};
    for (size_t i = 0; i < sizeof fatal / sizeof *fatal; i++) sigaction(fatal[i], &sa, NULL);
    sa.sa_flags = 0; // no SA_RESTART: a read at the prompt returns EINTR
    sa.sa_handler = on_int;
    sigaction(SIGINT, &sa, NULL);
    sa.sa_handler = on_winch;
    sigaction(SIGWINCH, &sa, NULL);
}

// ---- conversation and session state

typedef struct {
    repl_cfg *c;
    char *system;
    int show_think, in_think, think_end, turns, sess_turns; // turns: in this conversation; sess_turns: since the start
    long sess_prompt, sess_gen;
    double sess_prefill_s, sess_gen_s, last_prefill_tps, last_gen_tps;
    uint64_t drafted, accepted;
    int live; // a reply is being generated: the bar shows its live rate
    double live_t0;
    int live_n;
    double last_draw;
    int hook_turn, hook_last, attempts; // SLUICE_TEST_INTERRUPT_PREFILL=K[:last]: Ctrl-C in the prefill of the K-th turn tried, after its first batch (more than one batch) or after its last batch (test only)
    model_state *saved;         // the state before every turn, restored when Ctrl-C drops the turn
    int test_interrupt_after; // SLUICE_TEST_INTERRUPT_AFTER: acts as Ctrl-C after this many generated tokens of the first reply (test only)
    char *hint_preset;
} rstate;
static rstate R;

// Pastes and files inserted in the editor. An object lives until the session ends (a recalled history line may still hold it); `num` is the number
// shown in the label and used by /paste (0 for a file), `conv` the conversation it belongs to: /reset starts the numbering again at 1.
typedef struct { char *text; size_t len; char *label; int num, conv; } paste_t;
static paste_t **pastes;
static size_t npastes, cpastes;
static int p_next = 1, p_conv;

static void fmt_int(char *out, size_t n, long v) {
    char t[32];
    snprintf(t, sizeof t, "%ld", v);
    size_t len = strlen(t), o = 0;
    for (size_t i = 0; i < len && o + 2 < n; i++) {
        if (i && (len - i) % 3 == 0) out[o++] = ',';
        out[o++] = t[i];
    }
    out[o] = 0;
}

static double mem_available_gib(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    double r = -1;
    while (fgets(line, sizeof line, f)) {
        unsigned long long kb;
        if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { r = (double)kb / (1 << 20); break; }
    }
    fclose(f);
    return r;
}

static int read_sysfs(const char *dir, const char *name, char *out, size_t n) {
    char path[256];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    const char *got = fgets(out, (int)n, f);
    fclose(f);
    if (!got) return -1;
    out[strcspn(out, "\n")] = 0;
    return 0;
}

// The GPU clock and throttle reasons, from the sysfs files the sweep scripts read (tools/sycl/sweep_cell.py). 0 when unreadable.
static int gpu_state(int *mhz, int *throttled, char *reasons, size_t n) {
    static const char *dirs[] = {"/sys/class/drm/card1/device/tile0/gt0/freq0", "/sys/class/drm/card0/device/tile0/gt0/freq0"};
    char v[64];
    for (size_t i = 0; i < sizeof dirs / sizeof *dirs; i++) {
        if (read_sysfs(dirs[i], "act_freq", v, sizeof v)) continue;
        *mhz = atoi(v);
        *throttled = 0;
        snprintf(reasons, n, "none");
        if (!read_sysfs(dirs[i], "throttle/reasons", reasons, n)) *throttled = reasons[0] && strcmp(reasons, "none") != 0 && strcmp(reasons, "0") != 0;
        return 1;
    }
    return 0;
}

static double hit_rate(const expert_stats *s) {
    const uint64_t t = s->hits + s->misses;
    return t ? 100.0 * (double)s->hits / (double)t : -1;
}

static int ctx_pct(void) { return (int)(100.0 * model_n_past(R.c->m) / R.c->n_ctx); }

// ---- the status bar

static int read_geometry(int *rows, int *cols) {
    struct winsize ws;
    if (ioctl(1, TIOCGWINSZ, &ws) != 0 || ws.ws_row < 3 || ws.ws_col < 10) return 0;
    *rows = ws.ws_row;
    *cols = ws.ws_col;
    return 1;
}

static void set_restore_seq(void) {
    restore_len = (size_t)snprintf(restore_seq, sizeof restore_seq, "\033[0m\033[r\033[%d;1H\033[2K", bar_rows);
}

// Fields in priority order; a field that needs attention starts with '!' (and is bold).
static void bar_sync(void);
static void bar_draw(void) {
    if (!bar_on) return;
    bar_sync(); // the size is read at every redraw, so a lost or coalesced SIGWINCH is recovered here
    char f[6][96];
    int n = 0, warn[6] = {0};
    const repl_cfg *c = R.c;
    snprintf(f[n++], sizeof f[0], "%s, think %s", c->preset ? c->preset : "no preset", c->st->v[PK_THINK].num != 0 ? "on" : "off");
    char a[24], b[24];
    fmt_int(a, sizeof a, model_n_past(c->m));
    fmt_int(b, sizeof b, c->n_ctx);
    if (ctx_pct() >= 90) { warn[n] = 1; snprintf(f[n++], sizeof f[0], "!ctx %s/%s (%d%%) /reset", a, b, ctx_pct()); }
    else snprintf(f[n++], sizeof f[0], "ctx %s/%s (%d%%)", a, b, ctx_pct());
    double tps = R.last_gen_tps;
    if (R.live && R.live_n > 0 && now_sec() > R.live_t0) tps = R.live_n / (now_sec() - R.live_t0);
    if (tps > 0) snprintf(f[n++], sizeof f[0], "gen %.1f tok/s", tps);
    else snprintf(f[n++], sizeof f[0], "gen --");
    const expert_stats es = model_expert_stats(c->m);
    if (hit_rate(&es) >= 0) snprintf(f[n++], sizeof f[0], "cache %.1f%%", hit_rate(&es));
    else snprintf(f[n++], sizeof f[0], "cache --");
    const double av = mem_available_gib();
    if (av >= 0) {
        if (av < 2.0) { warn[n] = 1; snprintf(f[n++], sizeof f[0], "!avail %.1f GiB", av); }
        else snprintf(f[n++], sizeof f[0], "avail %.1f GiB", av);
    }
    int mhz, thr;
    char reasons[64];
    if (gpu_state(&mhz, &thr, reasons, sizeof reasons)) {
        if (thr) { warn[n] = 1; snprintf(f[n++], sizeof f[0], "!GPU %d MHz throttled (%s)", mhz, reasons); }
        else snprintf(f[n++], sizeof f[0], "GPU %d MHz", mhz);
    }
    char out[1024];
    size_t o = 0, width = 0;
    o += (size_t)snprintf(out + o, sizeof out - o, "\0337\033[%d;1H\033[7m ", bar_rows);
    for (int i = 0; i < n; i++) {
        const size_t len = strlen(f[i]), sep = i ? 3 : 0;
        if (width + sep + len + 2 > (size_t)bar_cols) break; // the rightmost fields go first
        if (i) { o += (size_t)snprintf(out + o, sizeof out - o, " | "); width += sep; }
        if (warn[i]) o += (size_t)snprintf(out + o, sizeof out - o, "\033[1m%s\033[22m", f[i]);
        else o += (size_t)snprintf(out + o, sizeof out - o, "%s", f[i]);
        width += len;
    }
    for (size_t w = width + 1; w + 1 < (size_t)bar_cols && o + 32 < sizeof out; w++) out[o++] = ' ';
    o += (size_t)snprintf(out + o, sizeof out - o, "\033[0m\0338");
    fflush(stdout);
    wr(out, o);
    R.last_draw = now_sec();
}

// Re-reads the window size; when it changed, moves the scroll region and clears the old bar line.
static void bar_sync(void) {
    g_winch = 0;
    int rows, cols;
    if (!read_geometry(&rows, &cols) || (rows == bar_rows && cols == bar_cols)) return;
    const int old_rows = bar_rows;
    bar_rows = rows;
    bar_cols = cols;
    set_restore_seq();
    char s[96];
    const size_t n = (size_t)snprintf(s, sizeof s, "\0337\033[r\033[%d;1H\033[2K\033[1;%dr\0338", old_rows, bar_rows - 1);
    fflush(stdout);
    wr(s, n);
}

static void bar_winch(void) { bar_draw(); }

static void bar_tick(void) { // from the generation loop: about 4 times a second
    if (!bar_on) return;
    if (g_winch || now_sec() - R.last_draw >= 0.25) bar_draw();
}

static void bar_start(void) {
    char s[64];
    if (!read_geometry(&bar_rows, &bar_cols)) { bar_on = 0; fancy = 0; return; }
    set_restore_seq();
    g_restore_armed = 1;
    const size_t n = (size_t)snprintf(s, sizeof s, "\n\033[A\0337\033[1;%dr\0338", bar_rows - 1);
    wr(s, n);
    bar_draw();
}

static void bar_end(void) { // the scroll region is reset and the bar line cleared; the cursor is left on that line
    term_restore();
}

// ---- output of a reply

static void think_start(void) {
    if (R.in_think && R.show_think) { if (fancy) wr("\033[2m", 4); else fputs("[thinking]\n", stdout); }
    else if (R.in_think) fputs("[thinking hidden]\n", stdout);
}

static void think_close(void) {
    if (!R.show_think) return;
    if (fancy) wr("\033[22m", 5);
    else fputs("\n[/thinking]\n", stdout);
}

static void emit_tok(int tok) {
    char piece[512];
    const size_t w = tokenizer_decode(R.c->tk, tok, piece, sizeof piece);
    const int hidden = R.in_think && !R.show_think;
    if (!hidden) fwrite(piece, 1, w, stdout);
    if (R.in_think && tok == R.think_end) { R.in_think = 0; fflush(stdout); think_close(); }
    fflush(stdout);
    R.live_n++;
    if (R.test_interrupt_after > 0 && R.live_n >= R.test_interrupt_after) { R.test_interrupt_after = -1; g_int = 1; }
    bar_tick();
}

typedef enum { STOP_EOS, STOP_LENGTH, STOP_INT, STOP_FULL } stop_reason;
static const char *const stop_name[] = {"eos", "length", "interrupted", "context full"};

static void decode_tokens(const int *ids, int n, int check_int, int *done) {
    repl_cfg *c = R.c;
    int i = 0;
    for (; i < n; i += c->n_ubatch) {
        if (check_int && i > 0 && g_int) break;
        const int k = n - i < c->n_ubatch ? n - i : c->n_ubatch;
        model_decode(c->m, ids + i, k, c->logits);
        if (check_int && R.hook_turn == R.attempts && (R.hook_last ? i + k >= n : (i == 0 && i + k < n))) { R.hook_turn = 0; g_int = 1; }
        bar_tick();
    }
    *done = i < n ? i : n;
}

// Generates the reply from the logits of the prefill. Every emitted token ends up in the context.
static stop_reason generate(int lim, int *n_gen_out) {
    repl_cfg *c = R.c;
    const int nv = model_n_vocab(c->m);
    int n_gen = 0;
    stop_reason why = STOP_LENGTH;
    c->smp->n_hist = 0; // the presence window is one reply
    c->smp->hist_pos = 0;
    R.live = 1;
    R.live_n = 0;
    R.live_t0 = now_sec();
    think_start();
    if (c->draft_max > 0) {
        const int D = model_n_embd(c->m), n_max = c->draft_max;
        float *dlogits = xaligned((size_t)nv * 4), *dh = xaligned((size_t)D * 4), *rows = xaligned((size_t)(n_max + 2) * (size_t)D * 4);
        int *batch = xmalloc((size_t)(n_max + 1) * sizeof(int));
        int done = 0, tok = sampler_sample(c->smp, c->logits, nv, c->sbuf);
        while (!done) {
            if (n_gen >= c->n_predict) { why = STOP_LENGTH; break; }
            if (g_int) { why = STOP_INT; break; }
            if (model_n_past(c->m) >= lim) { why = STOP_FULL; break; }
            if (!c->ignore_eos && tokenizer_is_eog(c->tk, tok)) { why = STOP_EOS; break; }
            emit_tok(tok);
            n_gen++;
            sampler_accept(c->smp, tok);
            if (n_gen >= c->n_predict) { // the emitted token still goes into the context
                model_decode(c->m, &tok, 1, c->logits);
                why = STOP_LENGTH;
                break;
            }
            int room = lim - model_n_past(c->m) - 1, want = c->n_predict - n_gen - 1;
            int limit = n_max < room ? n_max : room;
            if (want < limit) limit = want;
            if (limit < 0 || g_int) limit = 0; // Ctrl-C during this token: no drafts, the reply ends here
            int n_draft = 0;
            batch[0] = tok;
            memcpy(dh, model_mtp_pending_h(c->m), (size_t)D * 4);
            while (n_draft < limit) {
                model_mtp_step(c->m, batch[n_draft], dh, dlogits, dh);
                float top_p_value;
                const int d = sampler_draft(dlogits, nv, &top_p_value);
                if (top_p_value < c->draft_p_min) break;
                batch[++n_draft] = d;
            }
            model_mtp_rewind(c->m);
            R.drafted += (uint64_t)n_draft;
            model_decode_rows(c->m, batch, n_draft + 1, n_draft + 1, n_draft);
            memcpy(rows, model_mtp_pending_h(c->m), (size_t)D * 4);
            int r = 0, next = 0;
            for (;; r++) {
                model_row_logits(c->m, r, c->logits);
                memcpy(rows + (size_t)(r + 1) * (size_t)D, model_row_h(c->m, r), (size_t)D * 4);
                next = sampler_sample(c->smp, c->logits, nv, c->sbuf);
                if (r == n_draft || next != batch[r + 1]) break;
                R.accepted++;
                if (!c->ignore_eos && tokenizer_is_eog(c->tk, next)) { done = 1; why = STOP_EOS; }
                if (!done) { emit_tok(next); n_gen++; sampler_accept(c->smp, next); }
                if (done) break;
                if (g_int) { // Ctrl-C: keep the tokens up to this one, roll back the rest of the accepted batch
                    r++;
                    model_row_logits(c->m, r, c->logits);
                    memcpy(rows + (size_t)(r + 1) * (size_t)D, model_row_h(c->m, r), (size_t)D * 4);
                    next = batch[r]; // not emitted: the loop head sees g_int and stops
                    break;
                }
            }
            if (r < n_draft) model_rollback(c->m, n_draft - r);
            model_mtp_catchup(c->m, batch, rows, r + 1, rows + (size_t)(r + 1) * (size_t)D);
            tok = next;
        }
        free(dlogits);
        free(dh);
        free(rows);
        free(batch);
    } else {
        for (;; n_gen++) {
            if (n_gen >= c->n_predict) { why = STOP_LENGTH; break; }
            if (g_int) { why = STOP_INT; break; }
            if (model_n_past(c->m) >= lim) { why = STOP_FULL; break; }
            const int tok = sampler_sample(c->smp, c->logits, nv, c->sbuf);
            if (!c->ignore_eos && tokenizer_is_eog(c->tk, tok)) { why = STOP_EOS; break; }
            sampler_accept(c->smp, tok);
            emit_tok(tok);
            model_decode(c->m, &tok, 1, c->logits);
        }
    }
    if (R.in_think && R.show_think) { R.in_think = 0; if (fancy) wr("\033[22m", 5); }
    R.live = 0;
    *n_gen_out = n_gen;
    return why;
}

// ---- one turn

static int encode_suffix(int **ids) {
    const char *as = R.c->st->v[PK_ASSISTANT_SUFFIX].str;
    int n = 0;
    *ids = tokenizer_encode(R.c->tk, as, strlen(as), &n);
    return n;
}

static void run_turn(const char *text) {
    repl_cfg *c = R.c;
    settings *st = c->st;
    const char *up = st->v[PK_USER_PREFIX].str, *us = st->v[PK_USER_SUFFIX].str, *ap = st->v[PK_ASSISTANT_PREFIX].str;
    const char *sp = st->v[PK_SYSTEM_PREFIX].str, *ss = st->v[PK_SYSTEM_SUFFIX].str, *as = st->v[PK_ASSISTANT_SUFFIX].str;
    const char *think = st->v[st->v[PK_THINK].num != 0 ? PK_THINK_ON : PK_THINK_OFF].str;
    if (!up || !us || !ap || !think || !as) { fprintf(stderr, "error: the model's profile lacks chat.user_prefix, user_suffix, assistant_prefix, assistant_suffix, think_on or think_off\n"); return; }
    const int with_system = R.turns == 0 && R.system && *R.system;
    if (with_system && (!sp || !ss)) { fprintf(stderr, "error: a system prompt needs chat.system_prefix and chat.system_suffix in the model's profile\n"); return; }
    const size_t cap = strlen(text) + strlen(up) + strlen(us) + strlen(ap) + strlen(think) + (with_system ? strlen(sp) + strlen(R.system) + strlen(ss) : 0) + 1;
    char *w = xmalloc(cap);
    snprintf(w, cap, "%s%s%s%s%s%s%s%s", with_system ? sp : "", with_system ? R.system : "", with_system ? ss : "", up, text, us, ap, think);
    int n_ids;
    int *ids = tokenizer_encode(c->tk, w, strlen(w), &n_ids);
    free(w);
    int *suf;
    const int n_suf = encode_suffix(&suf);
    const int n_past = model_n_past(c->m);
    if (n_ids + n_suf + MIN_REPLY > c->n_ctx - n_past) { // nothing is inserted
        char a[24], b[24], d[24];
        fmt_int(a, sizeof a, n_ids);
        fmt_int(b, sizeof b, n_past);
        fmt_int(d, sizeof d, c->n_ctx);
        fprintf(stderr, "this turn (%s tokens) does not fit: the context holds %s of %s tokens. Nothing was added; /reset starts a new conversation\n", a, b, d);
        free(ids);
        free(suf);
        return;
    }
    g_int = 0;
    if (R.test_interrupt_after == 0) R.test_interrupt_after = -1;
    R.in_think = st->v[PK_THINK].num != 0;
    const int n_before = n_past;
    // The state is saved before every turn: Ctrl-C before the first reply token drops the turn (the context is exactly as before it),
    // Ctrl-C after that keeps the partial reply.
    if (!R.saved) R.saved = model_state_new(c->m);
    model_state_save(c->m, R.saved);
    R.attempts++;
    const double t0 = now_sec();
    int n_done = 0;
    decode_tokens(ids, n_ids, 1, &n_done);
    const double t1 = now_sec();
    int n_gen = 0;
    stop_reason why = STOP_INT;
    if (n_done == n_ids && !g_int) why = generate(c->n_ctx - n_suf, &n_gen);
    if (why == STOP_INT && n_gen == 0) {
        if (!model_state_load(c->m, R.saved)) die("cannot restore the state before the interrupted turn");
        g_int = 0;
        R.live = 0;
        fprintf(stderr, "\ninterrupted before the first reply token: turn dropped, nothing was added\n");
        free(ids);
        free(suf);
        bar_draw();
        return;
    }
    const int ctx_after_prompt = n_before + n_ids;
    const double t2 = now_sec();
    if (g_int) g_int = 0;
    int dummy;
    decode_tokens(suf, n_suf, 0, &dummy); // the end of the assistant turn, as the template wants
    fputc('\n', stdout);
    fflush(stdout);
    free(ids);
    free(suf);
    R.turns++;
    R.sess_turns++;
    R.sess_prompt += n_done;
    R.sess_gen += n_gen;
    R.sess_prefill_s += t1 - t0;
    R.sess_gen_s += t2 - t1;
    if (t1 > t0 && n_done > 0) R.last_prefill_tps = n_done / (t1 - t0);
    if (t2 > t1 && n_gen > 0) R.last_gen_tps = n_gen / (t2 - t1);
    if (why == STOP_FULL) fprintf(stderr, "context full at %d tokens: the reply stopped. /reset starts a new conversation\n", c->n_ctx);
    else if (why == STOP_INT) fprintf(stderr, "(interrupted)\n");
    if (ctx_pct() >= 90 && why != STOP_FULL) fprintf(stderr, "ctx %d%% - /reset starts a new conversation\n", ctx_pct());
    if (c->stats)
        fprintf(stderr, "turn %d: prompt %d tokens (context %d -> %d) in %.2f s, generated %d tokens in %.2f s (%.2f tok/s), stop %s, context now %d/%d\n", R.sess_turns, n_done,
                n_before, ctx_after_prompt, t1 - t0, n_gen, t2 - t1, t2 > t1 ? n_gen / (t2 - t1) : 0.0, stop_name[why],
                model_n_past(c->m), c->n_ctx);
    bar_draw();
}

// ---- commands

static void new_conversation(void) {
    model_reset(R.c->m);
    R.turns = 0;
    p_next = 1;
    p_conv++;
}

static void print_stats_view(void) {
    repl_cfg *c = R.c;
    char a[24], b[24];
    fmt_int(a, sizeof a, model_n_past(c->m));
    fmt_int(b, sizeof b, c->n_ctx);
    const expert_stats es = model_expert_stats(c->m);
    const double kv = (double)c->n_ctx * (double)model_kv_cell_bytes(c->m) / (1 << 30);
    unsigned long long total, resident;
    double rss = 0;
    FILE *f = fopen("/proc/self/statm", "r");
    if (f) { if (fscanf(f, "%llu %llu", &total, &resident) == 2) rss = (double)resident * 4096 / (1 << 30); fclose(f); }
    printf("conversation  %s of %s tokens (%d%%), %d turns, preset %s, thinking %s (%s)\n", a, b, ctx_pct(), R.turns, c->preset ? c->preset : "none",
           c->st->v[PK_THINK].num != 0 ? "on" : "off", R.show_think ? "shown" : "hidden");
    printf("session       %ld prompt tokens, %ld generated tokens\n", R.sess_prompt, R.sess_gen);
    printf("prefill       last %.1f tok/s, average %.1f tok/s\n", R.last_prefill_tps, R.sess_prefill_s > 0 ? (double)R.sess_prompt / R.sess_prefill_s : 0.0);
    printf("generation    last %.1f tok/s, average %.1f tok/s\n", R.last_gen_tps, R.sess_gen_s > 0 ? (double)R.sess_gen / R.sess_gen_s : 0.0);
    if (c->draft_max > 0)
        printf("drafting      up to %d per step, %llu drafted, %llu accepted (%.1f%%)\n", c->draft_max, (unsigned long long)R.drafted, (unsigned long long)R.accepted,
               R.drafted ? 100.0 * (double)R.accepted / (double)R.drafted : 0.0);
    else printf("drafting      off\n");
    printf("expert cache  %.2f GiB of %.2f GiB used, hit rate %.1f%%, %.2f GiB read from NVMe\n", (double)es.used_bytes / (1 << 30), (double)es.pool_bytes / (1 << 30),
           hit_rate(&es) < 0 ? 0.0 : hit_rate(&es), (double)es.bytes_read / (1 << 30));
    const double av = mem_available_gib();
    printf("memory        RSS %.2f GiB, KV %.2f GiB reserved, MemAvailable %.2f GiB\n", rss, kv, av);
    int mhz, thr;
    char reasons[64];
    if (gpu_state(&mhz, &thr, reasons, sizeof reasons)) printf("gpu           %d MHz, throttle: %s\n", mhz, reasons);
    else printf("gpu           clock not readable\n");
    fflush(stdout);
}

static void print_help(void) {
    fputs("/help                 this list\n"
          "/quit                 leave (also Ctrl-D at the prompt)\n"
          "/reset                new conversation: the context is cleared, the system prompt stays\n"
          "/preset NAME          sampling and thinking of a preset for the next turns (drafting and the cache stay as loaded)\n"
          "/think on|off         thinking for the next turns\n"
          "/think show|hide      show or hide the thinking text on screen (it stays in the context)\n"
          "/system TEXT          set the system prompt and start a new conversation (no TEXT clears it)\n"
          "/stats                tokens, speeds, expert cache, memory, GPU\n"
          "/paste N              print paste N of this conversation in full\n"
          "/file PATH            insert a text file (up to 1 MiB) into the message being typed\n"
          "a typed line ending in \\ continues on the next line; a typed line of \"\"\" starts and ends a block (pasted ones are literal text)\n"
          "editor: Alt-Enter or Ctrl-J new line, Up/Down history, Ctrl-U clears, Ctrl-C clears or (empty line, twice) exits\n"
          "Ctrl-C stops a reply; at the prompt press it twice to exit\n",
          stdout);
    fflush(stdout);
}

static void apply_sampling(void) {
    repl_cfg *c = R.c;
    sampler *s = c->smp;
    s->temp = (float)c->st->v[PK_TEMP].num;
    s->top_k = (int)c->st->v[PK_TOP_K].num;
    s->top_p = (float)c->st->v[PK_TOP_P].num;
    sampler_set_min_p(s, (float)c->st->v[PK_MIN_P].num);
    sampler_set_presence(s, (float)c->st->v[PK_PRESENCE].num);
}

// Returns 1 to quit.
static int run_command(char *line) {
    repl_cfg *c = R.c;
    char *arg = line;
    while (*arg && *arg != ' ' && *arg != '\t') arg++;
    if (*arg) *arg++ = 0;
    while (*arg == ' ' || *arg == '\t') arg++;
    for (char *e = arg + strlen(arg); e > arg && (e[-1] == ' ' || e[-1] == '\t');) *--e = 0;
    if (!strcmp(line, "/help")) print_help();
    else if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) return 1;
    else if (!strcmp(line, "/reset")) { new_conversation(); fputs("new conversation\n", stdout); fflush(stdout); }
    else if (!strcmp(line, "/stats")) print_stats_view();
    else if (!strcmp(line, "/paste")) {
        char *end;
        const long n = strtol(arg, &end, 10);
        const paste_t *found = NULL;
        if (*arg && !*end) for (size_t i = 0; i < npastes; i++) if (pastes[i]->conv == p_conv && pastes[i]->num == n && n > 0) found = pastes[i];
        if (!*arg || *end) fputs("usage: /paste N\n", stdout);
        else if (!found) { fprintf(stderr, "no paste #%ld in this conversation\n", n); return 0; }
        else { fwrite(found->text, 1, found->len, stdout); if (!found->len || found->text[found->len - 1] != '\n') fputc('\n', stdout); }
        fflush(stdout);
    } else if (!strcmp(line, "/file")) fputs("/file works in the interactive editor only (stdin and stdout must be terminals and --status on)\n", stderr);
    else if (!strcmp(line, "/system")) {
        free(R.system);
        R.system = *arg ? xstrdup(arg) : NULL;
        new_conversation();
        printf("%s; new conversation\n", R.system ? "system prompt set" : "system prompt cleared");
        fflush(stdout);
    } else if (!strcmp(line, "/think")) {
        if (!strcmp(arg, "on") || !strcmp(arg, "off")) {
            settings_set_num(c->st, PK_THINK, !strcmp(arg, "on"), "/think");
            printf("thinking %s for the next turns\n", arg);
        } else if (!strcmp(arg, "show") || !strcmp(arg, "hide")) {
            R.show_think = !strcmp(arg, "show");
            printf("thinking text %s on screen (it stays in the context)\n", R.show_think ? "shown" : "hidden");
        } else fputs("usage: /think on|off|show|hide\n", stdout);
        fflush(stdout);
    } else if (!strcmp(line, "/preset")) {
        if (!*arg) { fputs("usage: /preset NAME\n", stdout); fflush(stdout); return 0; }
        settings next;
        char err[2048];
        if (c->set_preset(c->set_preset_ctx, arg, &next, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 0; }
        settings_free(c->st);
        *c->st = next;
        free(R.hint_preset);
        R.hint_preset = xstrdup(arg);
        c->preset = R.hint_preset;
        apply_sampling();
        const int dm = (int)next.v[PK_DRAFT_MAX].num;
        const size_t cm = (size_t)next.v[PK_CACHE_MIB].num;
        if (dm != c->draft_max) fprintf(stderr, "note: preset %s has draft_max %d, drafting stays as loaded (%d)\n", arg, dm, c->draft_max);
        if (cm != c->cache_mib) fprintf(stderr, "note: preset %s has cache_mib %zu, the expert cache stays as loaded (%zu)\n", arg, cm, c->cache_mib);
        printf("preset %s for the next turns\n", arg);
        fflush(stdout);
    } else fprintf(stderr, "unknown command '%s' (try /help)\n", line);
    return 0;
}

// ---- input

static char *ibuf;
static size_t ilen, icap;

// One line without its newline. NULL with *status -1 at end of input, -2 when Ctrl-C arrived while waiting.
static char *read_line(int *status) {
    *status = 0;
    for (;;) {
        char *nl = memchr(ibuf, '\n', ilen);
        if (nl) {
            const size_t n = (size_t)(nl - ibuf);
            char *line = xmalloc(n + 1);
            memcpy(line, ibuf, n);
            line[n] = 0;
            memmove(ibuf, nl + 1, ilen - n - 1);
            ilen -= n + 1;
            if (n && line[n - 1] == '\r') line[n - 1] = 0;
            return line;
        }
        if (icap - ilen < 4096) {
            icap = icap ? icap * 2 : 8192;
            ibuf = realloc(ibuf, icap);
            if (!ibuf) die("out of memory");
        }
        if (g_winch) bar_winch();
        if (g_int) { g_int = 0; *status = -2; return NULL; }
        struct pollfd pf[2] = {{.fd = 0, .events = POLLIN}, {.fd = sig_pipe[0], .events = POLLIN}};
        const int pr = poll(pf, 2, -1);
        if (pf[1].revents) { char junk[64]; while (read(sig_pipe[0], junk, sizeof junk) > 0) {} }
        if (pr < 0 || !(pf[0].revents & (POLLIN | POLLHUP | POLLERR))) continue; // a signal: the flags are looked at above
        const ssize_t r = read(0, ibuf + ilen, icap - ilen);
        if (r > 0) { ilen += (size_t)r; continue; }
        if (r < 0 && errno == EINTR) continue;
        if (ilen) { // the last line has no newline
            char *line = xmalloc(ilen + 1);
            memcpy(line, ibuf, ilen);
            line[ilen] = 0;
            ilen = 0;
            return line;
        }
        *status = -1;
        return NULL;
    }
}

static void prompt(int tty, const char *p) {
    if (!tty) return;
    fputs(p, stdout);
    fflush(stdout);
}

// ---- the line editor (stdin and stdout are terminals, the bar is on)
// Raw mode and bracketed paste are on from the first prompt to the end (ed_enter, ed_pause between lines; ed_leave from term_restore); during a reply
// ISIG is on, so Ctrl-C there is a real SIGINT. The buffer is a vector of items: one code point, or one paste/file object shown as its label. Backspace and the cursor move by item.
// Display width: 0 for combining marks and zero-width characters, 2 for the East Asian wide and emoji ranges in cpw(), 1 otherwise (no full wcwidth
// table, no grapheme clusters: a family emoji or a flag counts by its code points). Lines wrap at the window width; an input taller than the scroll
// region is not redrawn correctly. Keys: see docs/runbook.md section 13.

#define PASTE_MIN_CHARS 200 // a paste with more characters or more than PASTE_MIN_LINES lines collapses to a label
#define PASTE_MIN_LINES 3
#define PASTE_MAX_BYTES (4u << 20)
#define FILE_MAX_BYTES (1u << 20)
#define HIST_MAX 200

typedef struct { uint32_t cp; int paste; int pst; } item; // paste >= 0: index into pastes[]; pst: a character that came from a paste (a label counts as pasted too)
typedef struct { item *v; size_t n, cap; } ivec;
typedef struct { char *p; size_t n, cap; } sbuf;

static int line_fence;
static int line_slash, msg_cmd; // line_slash: the last line read starts with a typed '/'; msg_cmd: the message is a command (editor: only typed text can start one)
static ivec *hist;
static size_t hist_n;
static int ed_crow, ed_rows = 1; // rows from the first row of the input to the cursor row / rows the input took when last drawn

static void iv_ins(ivec *b, size_t at, item it) {
    if (b->n == b->cap) { b->cap = b->cap ? b->cap * 2 : 64; b->v = realloc(b->v, b->cap * sizeof(item)); if (!b->v) die("out of memory"); }
    memmove(b->v + at + 1, b->v + at, (b->n - at) * sizeof(item));
    b->v[at] = it;
    b->n++;
}
static void iv_del(ivec *b, size_t at) { memmove(b->v + at, b->v + at + 1, (b->n - at - 1) * sizeof(item)); b->n--; }
static ivec iv_dup(const ivec *b) {
    ivec c = {0};
    if (b->n) { c.v = xmalloc(b->n * sizeof(item)); memcpy(c.v, b->v, b->n * sizeof(item)); c.n = c.cap = b->n; }
    return c;
}
static void sb_add(sbuf *s, const char *d, size_t n) {
    if (s->n + n + 1 > s->cap) { s->cap = (s->n + n + 1) * 2; s->p = realloc(s->p, s->cap); if (!s->p) die("out of memory"); }
    memcpy(s->p + s->n, d, n);
    s->n += n;
    s->p[s->n] = 0;
}
static void sb_addf(sbuf *s, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void sb_addf(sbuf *s, const char *fmt, ...) {
    char t[64];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(t, sizeof t, fmt, ap);
    va_end(ap);
    if (n > 0 && (size_t)n < sizeof t) sb_add(s, t, (size_t)n);
}

// Length of the UTF-8 sequence at p (1-4) with its code point, 0 when it is incomplete, -1 when it is invalid (skip one byte).
static int u8dec(const unsigned char *p, size_t n, uint32_t *cp) {
    if (!n) return 0;
    const unsigned char c = p[0];
    int len;
    uint32_t v;
    if (c < 0x80) { *cp = c; return 1; }
    else if (c >= 0xc2 && c <= 0xdf) { len = 2; v = c & 0x1f; }
    else if (c >= 0xe0 && c <= 0xef) { len = 3; v = c & 0x0f; }
    else if (c >= 0xf0 && c <= 0xf4) { len = 4; v = c & 0x07; }
    else return -1;
    for (int i = 1; i < len; i++) {
        if ((size_t)i >= n) return 0;
        if ((p[i] & 0xc0) != 0x80) return -1;
        v = v << 6 | (p[i] & 0x3f);
    }
    if ((len == 3 && (v < 0x800 || (v >= 0xd800 && v <= 0xdfff))) || (len == 4 && (v < 0x10000 || v > 0x10ffff))) return -1;
    *cp = v;
    return len;
}
static size_t u8enc(uint32_t c, char *o) {
    if (c < 0x80) { o[0] = (char)c; return 1; }
    if (c < 0x800) { o[0] = (char)(0xc0 | c >> 6); o[1] = (char)(0x80 | (c & 0x3f)); return 2; }
    if (c < 0x10000) { o[0] = (char)(0xe0 | c >> 12); o[1] = (char)(0x80 | ((c >> 6) & 0x3f)); o[2] = (char)(0x80 | (c & 0x3f)); return 3; }
    o[0] = (char)(0xf0 | c >> 18); o[1] = (char)(0x80 | ((c >> 12) & 0x3f)); o[2] = (char)(0x80 | ((c >> 6) & 0x3f)); o[3] = (char)(0x80 | (c & 0x3f));
    return 4;
}
static int cpw(uint32_t c) {
    if (c < 0x300) return 1;
    if ((c >= 0x300 && c <= 0x36f) || (c >= 0x200b && c <= 0x200f) || (c >= 0xfe00 && c <= 0xfe0f) || c == 0xfeff) return 0;
    if ((c >= 0x1100 && c <= 0x115f) || (c >= 0x2e80 && c <= 0xa4cf) || (c >= 0xac00 && c <= 0xd7a3) || (c >= 0xf900 && c <= 0xfaff) || (c >= 0xfe30 && c <= 0xfe6f) ||
        (c >= 0xff00 && c <= 0xff60) || (c >= 0xffe0 && c <= 0xffe6) || (c >= 0x1f300 && c <= 0x1faff) || (c >= 0x20000 && c <= 0x3fffd))
        return 2;
    return 1;
}

static int add_paste(char *text, size_t len, char *label, int numbered) {
    paste_t *p = xmalloc(sizeof *p);
    p->text = text;
    p->len = len;
    p->label = label;
    p->num = numbered ? p_next++ : 0;
    p->conv = p_conv;
    if (npastes == cpastes) { cpastes = cpastes ? cpastes * 2 : 16; pastes = realloc(pastes, cpastes * sizeof *pastes); if (!pastes) die("out of memory"); }
    pastes[npastes] = p;
    return (int)npastes++;
}

// Walks the items before `upto`, giving the row and column after them, and appends the bytes to draw (labels in cyan) to *o when o is set.
// A column equal to `cols` is the terminal's pending wrap: the next character goes to the next row.
static void ed_walk(const ivec *b, size_t upto, int cols, sbuf *o, int *row, int *col) {
    int r = 0, c = 2;
#define PLACE(CP) do { const uint32_t cp_ = (CP); const int w_ = cpw(cp_); if (w_ && c + w_ > cols) { r++; c = 0; } c += w_; \
                       if (o) { char u_[4]; sb_add(o, u_, u8enc(cp_, u_)); } } while (0)
    for (size_t i = 0; i < upto; i++) {
        const item it = b->v[i];
        if (it.paste >= 0) {
            if (o) sb_add(o, "\033[36m", 5);
            const unsigned char *s = (const unsigned char *)pastes[it.paste]->label;
            for (size_t k = strlen((const char *)s); k;) {
                uint32_t cp;
                const int l = u8dec(s, k, &cp);
                if (l <= 0) break;
                PLACE(cp);
                s += l;
                k -= (size_t)l;
            }
            if (o) sb_add(o, "\033[39m", 5);
        } else if (it.cp == '\n') {
            r++;
            c = 2;
            if (o) sb_add(o, "\r\n. ", 4);
        } else PLACE(it.cp == '\t' ? ' ' : it.cp);
    }
#undef PLACE
    *row = r;
    *col = c;
}

// Redraws the whole input: back to its first row, each old row cleared (never the bar line), prompt and items written, cursor put at item `cur`.
static void ed_draw(const ivec *b, size_t cur, const char *pr) {
    const int cols = bar_cols > 10 ? bar_cols : 80;
    sbuf o = {0};
    sb_add(&o, "\r", 1);
    if (ed_crow) sb_addf(&o, "\033[%dA", ed_crow);
    for (int r = 0; r < ed_rows; r++) { sb_add(&o, "\033[2K", 4); if (r < ed_rows - 1) sb_add(&o, "\033[B", 3); }
    if (ed_rows > 1) sb_addf(&o, "\033[%dA", ed_rows - 1);
    sb_add(&o, "\r", 1);
    sb_add(&o, pr, strlen(pr));
    int er, ec, cr, cc;
    ed_walk(b, b->n, cols, &o, &er, &ec);
    if (ec == cols) { sb_add(&o, " \r", 2); er++; ec = 0; } // leave the pending wrap: the cursor is on the next row
    ed_walk(b, cur, cols, NULL, &cr, &cc);
    if (cc == cols) { cr++; cc = 0; }
    if (er > cr) sb_addf(&o, "\033[%dA", er - cr);
    sb_addf(&o, "\033[%dG", cc + 1);
    ed_crow = cr;
    ed_rows = er + 1;
    fflush(stdout);
    wr(o.p, o.n);
    free(o.p);
}

static char *ed_expand(const ivec *b, size_t *len) { // the text the model gets: each label replaced by its full text
    sbuf s = {0};
    sb_add(&s, "", 0);
    for (size_t i = 0; i < b->n; i++) {
        if (b->v[i].paste >= 0) sb_add(&s, pastes[b->v[i].paste]->text, pastes[b->v[i].paste]->len);
        else { char u[4]; sb_add(&s, u, u8enc(b->v[i].cp, u)); }
    }
    if (len) *len = s.n;
    return s.p;
}

// Raw mode (no ICANON, ECHO, ICRNL) stays on from the first prompt to the end of the session, so keys typed ahead while a reply is generated keep
// their meaning; only ISIG changes: off while a line is edited (Ctrl-C is a key), on during a reply (Ctrl-C is a real SIGINT). term_restore() undoes it all.
static struct termios ed_raw;

static void ed_enter(void) {
    if (!g_ed_active) {
        if (tcgetattr(0, &ed_orig)) die_errno("tcgetattr");
        ed_raw = ed_orig;
        ed_raw.c_lflag &= ~(tcflag_t)(ICANON | ECHO | IEXTEN);
        ed_raw.c_iflag &= ~(tcflag_t)(ICRNL | INLCR | IXON);
        ed_raw.c_cc[VMIN] = 1;
        ed_raw.c_cc[VTIME] = 0;
        g_ed_active = 1; // set before the change, so a signal in between restores
        if (tcsetattr(0, TCSANOW, &ed_raw)) die_errno("tcsetattr");
        fflush(stdout);
        wr("\033[?2004h", 8);
    }
    struct termios t = ed_raw;
    t.c_lflag &= ~(tcflag_t)ISIG;
    if (tcsetattr(0, TCSANOW, &t)) die_errno("tcsetattr");
}

static void ed_pause(void) {
    if (g_ed_active) tcsetattr(0, TCSANOW, &ed_raw);
}

// Waits for input (and for the signal pipe). 1: bytes were added to ibuf; 0: timeout or a signal; -1: end of input.
static int ed_wait(int timeout_ms) {
    if (icap - ilen < 4096) {
        icap = icap ? icap * 2 : 8192;
        ibuf = realloc(ibuf, icap);
        if (!ibuf) die("out of memory");
    }
    struct pollfd pf[2] = {{.fd = 0, .events = POLLIN}, {.fd = sig_pipe[0], .events = POLLIN}};
    const int pr = poll(pf, 2, timeout_ms);
    if (pf[1].revents) { char junk[64]; while (read(sig_pipe[0], junk, sizeof junk) > 0) {} }
    if (pr <= 0 || !(pf[0].revents & (POLLIN | POLLHUP | POLLERR))) return 0;
    const ssize_t r = read(0, ibuf + ilen, icap - ilen);
    if (r > 0) { ilen += (size_t)r; return 1; }
    if (r < 0 && errno == EINTR) return 0;
    return -1;
}
static void ibuf_eat(size_t n) { memmove(ibuf, ibuf + n, ilen - n); ilen -= n; }

static void fmt_size(char *o, size_t n, size_t bytes) {
    if (bytes < 1024) snprintf(o, n, "%zu B", bytes);
    else snprintf(o, n, "%.1f KB", (double)bytes / 1024.0);
}

// Text of a finished paste: CRLF and CR become LF; control characters other than LF and TAB (ESC included), C1 controls and invalid UTF-8 are dropped,
// so nothing in it can reach the terminal as an escape sequence. Short ones go in as plain text, long ones as one labelled object.
static void ed_insert_paste(ivec *b, size_t *cur, const unsigned char *raw, size_t n) {
    sbuf t = {0};
    sb_add(&t, "", 0);
    long nchars = 0, nl = 0;
    for (size_t i = 0; i < n;) {
        uint32_t cp;
        const int l = u8dec(raw + i, n - i, &cp);
        if (l <= 0) { i++; continue; }
        i += (size_t)l;
        if (cp == '\r') { if (i < n && raw[i] == '\n') i++; cp = '\n'; }
        if (cp == '\n') nl++;
        else if (cp < 0x20 && cp != '\t') continue;
        else if (cp == 0x7f || (cp >= 0x80 && cp <= 0x9f)) continue;
        char u[4];
        sb_add(&t, u, u8enc(cp, u));
        nchars++;
    }
    const long lines = nl + (t.n && t.p[t.n - 1] == '\n' ? 0 : 1);
    if (nchars > PASTE_MIN_CHARS || lines > PASTE_MIN_LINES) {
        char a[24], l2[24], label[128];
        fmt_int(a, sizeof a, nchars);
        fmt_int(l2, sizeof l2, lines);
        const int num = p_next;
        if (lines == 1) snprintf(label, sizeof label, "[pasted #%d · %s chars · 1 line]", num, a);
        else snprintf(label, sizeof label, "[pasted #%d · %s chars · %s lines]", num, a, l2);
        iv_ins(b, (*cur)++, (item){0, add_paste(t.p, t.n, xstrdup(label), 1), 0});
        return;
    }
    for (size_t i = 0; i < t.n;) {
        uint32_t cp;
        const int l = u8dec((const unsigned char *)t.p + i, t.n - i, &cp);
        i += (size_t)l;
        iv_ins(b, (*cur)++, (item){cp, -1, 1});
    }
    free(t.p);
}

// /file PATH: returns the object index, or -1 after a message on stderr.
static int ed_load_file(const char *arg) {
    char *path = NULL;
    if (arg[0] == '~' && (arg[1] == '/' || !arg[1]) && getenv("HOME")) {
        path = xmalloc(strlen(getenv("HOME")) + strlen(arg) + 1);
        sprintf(path, "%s%s", getenv("HOME"), arg + 1);
    } else path = xstrdup(arg);
    int idx = -1;
    struct stat sb;
    FILE *f = NULL;
    char *buf = NULL;
    if (!*arg) fputs("usage: /file PATH\n", stderr);
    else if (stat(path, &sb)) fprintf(stderr, "/file: cannot read '%s': %s\n", arg, strerror(errno));
    else if (!S_ISREG(sb.st_mode)) fprintf(stderr, "/file: '%s' is not a regular file\n", arg);
    else if ((uint64_t)sb.st_size > FILE_MAX_BYTES) {
        char a[24];
        fmt_int(a, sizeof a, (long)sb.st_size);
        fprintf(stderr, "/file: '%s' is %s bytes; the limit is 1 MiB (1,048,576 bytes). Nothing was inserted\n", arg, a);
    } else if (!(f = fopen(path, "rb"))) fprintf(stderr, "/file: cannot read '%s': %s\n", arg, strerror(errno));
    else {
        buf = xmalloc((size_t)sb.st_size + 1);
        const size_t got = fread(buf, 1, (size_t)sb.st_size, f);
        int ok = !ferror(f);
        if (!ok) fprintf(stderr, "/file: cannot read '%s': %s\n", arg, strerror(errno));
        for (size_t i = 0; ok && i < got;) {
            uint32_t cp;
            const int l = u8dec((const unsigned char *)buf + i, got - i, &cp);
            if (l <= 0 || cp == 0) { fprintf(stderr, "/file: '%s' is not UTF-8 text (binary or invalid bytes). Nothing was inserted\n", arg); ok = 0; break; }
            i += (size_t)l;
        }
        if (ok) {
            const char *base = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
            char sz[32];
            fmt_size(sz, sizeof sz, got);
            const size_t ln = strlen(base) + 64;
            char *label = xmalloc(ln);
            snprintf(label, ln, "[file %s · %s]", base, sz);
            buf[got] = 0;
            idx = add_paste(buf, got, label, 0);
            buf = NULL;
        }
    }
    if (f) fclose(f);
    free(buf);
    free(path);
    return idx;
}

static void hist_add(const ivec *b) {
    if (!b->n) return;
    if (hist_n && hist[hist_n - 1].n == b->n && !memcmp(hist[hist_n - 1].v, b->v, b->n * sizeof(item))) return;
    if (hist_n == HIST_MAX) { free(hist[0].v); memmove(hist, hist + 1, (HIST_MAX - 1) * sizeof *hist); hist_n--; }
    if (!hist) hist = xmalloc(HIST_MAX * sizeof *hist);
    hist[hist_n++] = iv_dup(b);
}

static void iv_set(ivec *b, const ivec *src) { free(b->v); *b = iv_dup(src); }

// One line in the editor. Returns the text the model gets (labels expanded); NULL with *status -1 at Ctrl-D on an empty line and -2 at Ctrl-C on an
// empty line. *plain_bs: the line ends in a typed (not pasted) backslash; line_fence is set when the line is exactly a typed `"""`; line_slash when its first character is typed '/'. Enter sends; Ctrl-J and Alt-Enter (ESC CR) insert a newline.
static char *ed_read(const char *pr, int *status, int *plain_bs) {
    *status = 0;
    *plain_bs = 0;
    ivec b = {0}, draft = {0};
    size_t cur = 0, hi = hist_n;
    int inpaste = 0, partial = 0, cut = 0;
    sbuf pb = {0};
    char *result = NULL;
    ed_crow = 0;
    ed_rows = 1;
    ed_enter();
    ed_draw(&b, cur, pr);
    for (;;) {
        int redraw = 0, act = 0; // act: 1 send, 2 end of input, 3 interrupted
        partial = 0;
        if (g_int) { g_int = 0; if (b.n) { b.n = 0; cur = 0; redraw = 1; } else act = 3; }
        while (ilen && !act) {
            const unsigned char *p = (const unsigned char *)ibuf;
            if (inpaste) {
                const char *end = memmem(ibuf, ilen, "\033[201~", 6);
                size_t take = end ? (size_t)(end - ibuf) : (ilen > 5 ? ilen - 5 : 0);
                if (pb.n + take > PASTE_MAX_BYTES) { cut = 1; take = take > PASTE_MAX_BYTES - pb.n ? PASTE_MAX_BYTES - pb.n : 0; }
                if (take) sb_add(&pb, ibuf, take);
                ibuf_eat((end ? (size_t)(end - ibuf) : (ilen > 5 ? ilen - 5 : 0)) + (end ? 6 : 0));
                if (!end) break;
                inpaste = 0;
                ed_insert_paste(&b, &cur, (const unsigned char *)pb.p, pb.n);
                pb.n = 0;
                redraw = 1;
                if (cut) { cut = 0; wr("\r\nnote: the paste was cut at 4 MiB\r\n", 36); ed_crow = 0; ed_rows = 1; }
                continue;
            }
            const unsigned char c = p[0];
            if (c == 0x1b) {
                if (ilen < 2) { partial = 1; break; }
                if (p[1] == '[') {
                    size_t i = 2;
                    while (i < ilen && p[i] >= 0x20 && p[i] <= 0x3f) i++;
                    if (i >= ilen) { if (ilen > 40) { ibuf_eat(2); continue; } partial = 1; break; }
                    char par[32];
                    const size_t pl = i - 2 < sizeof par - 1 ? i - 2 : sizeof par - 1;
                    memcpy(par, p + 2, pl);
                    par[pl] = 0;
                    const unsigned char fin = p[i];
                    ibuf_eat(i + 1);
                    if (fin == 'A' || fin == 'B') {
                        if (fin == 'A' && hi > 0) { if (hi == hist_n) iv_set(&draft, &b); hi--; iv_set(&b, &hist[hi]); cur = b.n; redraw = 1; }
                        else if (fin == 'B' && hi < hist_n) { hi++; iv_set(&b, hi == hist_n ? &draft : &hist[hi]); cur = b.n; redraw = 1; }
                    } else if (fin == 'C') { if (cur < b.n) { cur++; redraw = 1; } }
                    else if (fin == 'D') { if (cur > 0) { cur--; redraw = 1; } }
                    else if (fin == 'H') { cur = 0; redraw = 1; }
                    else if (fin == 'F') { cur = b.n; redraw = 1; }
                    else if (fin == '~') {
                        const int k = atoi(par);
                        if (k == 200) inpaste = 1;
                        else if (k == 1 || k == 7) { cur = 0; redraw = 1; }
                        else if (k == 4 || k == 8) { cur = b.n; redraw = 1; }
                        else if (k == 3 && cur < b.n) { iv_del(&b, cur); redraw = 1; }
                    }
                } else if (p[1] == 'O') {
                    if (ilen < 3) { partial = 1; break; }
                    const unsigned char fin = p[2];
                    ibuf_eat(3);
                    if (fin == 'H') { cur = 0; redraw = 1; }
                    else if (fin == 'F') { cur = b.n; redraw = 1; }
                } else if (p[1] == '\r' || p[1] == '\n') { ibuf_eat(2); iv_ins(&b, cur++, (item){'\n', -1, 0}); redraw = 1; }
                else ibuf_eat(2); // Alt-key: ignored
                continue;
            }
            if (c == '\r') { ibuf_eat(1); act = 1; break; }
            if (c == '\n') { ibuf_eat(1); iv_ins(&b, cur++, (item){'\n', -1, 0}); redraw = 1; continue; }
            if (c == 0x03) { ibuf_eat(1); if (b.n) { b.n = 0; cur = 0; redraw = 1; } else act = 3; continue; }
            if (c == 0x04) { ibuf_eat(1); if (!b.n) act = 2; else if (cur < b.n) { iv_del(&b, cur); redraw = 1; } continue; }
            if (c == 0x01) { ibuf_eat(1); cur = 0; redraw = 1; continue; }
            if (c == 0x05) { ibuf_eat(1); cur = b.n; redraw = 1; continue; }
            if (c == 0x02) { ibuf_eat(1); if (cur > 0) { cur--; redraw = 1; } continue; }
            if (c == 0x06) { ibuf_eat(1); if (cur < b.n) { cur++; redraw = 1; } continue; }
            if (c == 0x15) { ibuf_eat(1); b.n = 0; cur = 0; redraw = 1; continue; }
            if (c == 0x0c) { ibuf_eat(1); redraw = 1; continue; }
            if (c == 0x7f || c == 0x08) { ibuf_eat(1); if (cur > 0) { iv_del(&b, --cur); redraw = 1; } continue; }
            if (c < 0x20 || c == 0x7f) { ibuf_eat(1); continue; }
            uint32_t cp;
            const int l = u8dec(p, ilen, &cp);
            if (l == 0) { partial = 2; break; }
            ibuf_eat(l > 0 ? (size_t)l : 1);
            if (l > 0 && !(cp >= 0x80 && cp <= 0x9f)) { iv_ins(&b, cur++, (item){cp, -1, 0}); redraw = 1; }
        }
        if (act == 1) { // Enter: a /file command inserts the file and goes on composing on a new line, anything else is sent
            char *txt = ed_expand(&b, NULL);
            int cmd5 = b.n >= 2 && b.v[0].paste < 0 && !b.v[0].pst; // a command line starts with a typed '/'; the command is read from the whole expanded line, later characters may be typed or pasted (short or collapsed)
            const int is_file = cmd5 && !strncmp(txt, "/file", 5) && (!txt[5] || txt[5] == ' ' || txt[5] == '\t');
            cur = b.n;
            ed_draw(&b, cur, pr);
            wr("\r\n", 2);
            ed_crow = 0;
            ed_rows = 1;
            if (is_file) {
                const char *a = txt + 5;
                while (*a == ' ' || *a == '\t') a++;
                char *arg = xstrdup(a);
                for (char *e = arg + strlen(arg); e > arg && (e[-1] == ' ' || e[-1] == '\t');) *--e = 0;
                const int idx = ed_load_file(arg);
                free(arg);
                free(txt);
                b.n = 0;
                cur = 0;
                if (idx >= 0) iv_ins(&b, cur++, (item){0, idx, 0});
                ed_draw(&b, cur, pr);
                continue;
            }
            if (b.n && b.v[b.n - 1].paste < 0 && !b.v[b.n - 1].pst && b.v[b.n - 1].cp == '\\') *plain_bs = 1;
            line_fence = b.n == 3;
            for (size_t i = 0; i < b.n && i < 3; i++) if (b.v[i].paste >= 0 || b.v[i].pst || b.v[i].cp != '"') line_fence = 0;
            hist_add(&b);
            line_slash = b.n && b.v[0].paste < 0 && !b.v[0].pst && b.v[0].cp == '/'; // only a typed first character can start a command
            result = txt;
            break;
        }
        if (act == 2) { *status = -1; break; }
        if (act == 3) { *status = -2; break; }
        if (g_winch) { bar_winch(); redraw = 1; }
        if (redraw) ed_draw(&b, cur, pr);
        if (g_int) continue;
        const int w = ed_wait(partial == 1 ? 50 : -1);
        if (w < 0) { *status = -1; break; }
        if (w == 0 && partial == 1 && ilen) ibuf_eat(1); // a lone ESC, or the start of a sequence that never finished
    }
    ed_pause();
    free(b.v);
    free(draft.v);
    free(pb.p);
    return result;
}

static int use_editor;

// One input line: from the editor, or from read_line() after the prompt. *plain_bs: it ends in a typed backslash that continues the message (a pasted one is literal).
static char *input_line(int tty, const char *p, int *status, int *plain_bs) {
    if (use_editor) return ed_read(p, status, plain_bs);
    prompt(tty, p);
    char *l = read_line(status);
    line_slash = l && l[0] == '/';
    line_fence = l && !strcmp(l, "\"\"\"");
    *plain_bs = l && *l && l[strlen(l) - 1] == '\\';
    return l;
}

// A whole message: a line, joined with the following ones while it ends in a backslash, or a block between lines of """.
// NULL at end of input; *interrupted when Ctrl-C arrived at the prompt.
static char *read_message(int tty, int *interrupted) {
    int st, bs;
    *interrupted = 0;
    msg_cmd = 0;
    char *line = input_line(tty, "> ", &st, &bs);
    if (!line) { if (st == -2) *interrupted = 1; return NULL; }
    const int first_slash = line_slash;
    if (line_fence) {
        free(line);
        size_t cap = 256, len = 0;
        int got = 0;
        char *msg = xmalloc(cap);
        msg[0] = 0;
        for (;;) {
            line = input_line(tty, ". ", &st, &bs);
            if (!line) { if (st == -2) { *interrupted = 1; free(msg); return NULL; } break; }
            if (line_fence) { free(line); break; }
            if (!got) msg_cmd = line_slash;
            got = 1;
            const size_t n = strlen(line);
            while (len + n + 2 > cap) { cap *= 2; msg = realloc(msg, cap); if (!msg) die("out of memory"); }
            if (len) msg[len++] = '\n';
            memcpy(msg + len, line, n + 1);
            len += n;
            free(line);
        }
        return msg;
    }
    size_t n = strlen(line);
    msg_cmd = first_slash;
    while (n && bs && !first_slash) {
        line[n - 1] = 0;
        char *next = input_line(tty, ". ", &st, &bs);
        if (!next) { if (st == -2) { *interrupted = 1; free(line); return NULL; } break; }
        char *joined = xmalloc(n + strlen(next) + 2);
        snprintf(joined, n + strlen(next) + 2, "%s\n%s", line, next);
        free(line);
        free(next);
        line = joined;
        n = strlen(line);
    }
    return line;
}

static void fmt_ctx_line(void) {
    char a[24], kv[32];
    fmt_int(a, sizeof a, R.c->n_ctx);
    snprintf(kv, sizeof kv, "%.2f GiB KV", (double)R.c->n_ctx * (double)model_kv_cell_bytes(R.c->m) / (1 << 30));
    fprintf(stderr, "context %s tokens (%s). /help lists the commands, /quit leaves\n", a, kv);
}

int repl_run(repl_cfg *c) {
    memset(&R, 0, sizeof R);
    R.c = c;
    p_next = 1;
    p_conv = 0;
    R.system = c->system ? xstrdup(c->system) : NULL;
    R.show_think = 1;
    R.think_end = tokenizer_lookup(c->tk, c->st->v[PK_THINK_CLOSE].str);
    const char *ia = getenv("SLUICE_TEST_INTERRUPT_AFTER");
    R.test_interrupt_after = ia ? atoi(ia) : 0;
    const char *ip = getenv("SLUICE_TEST_INTERRUPT_PREFILL");
    R.hook_turn = ip ? atoi(ip) : 0;
    R.hook_last = ip && strchr(ip, ':') != NULL;
    const char *term = getenv("TERM");
    const int tty_out = isatty(1) && term && strcmp(term, "dumb") != 0;
    bar_on = tty_out && c->status;
    fancy = bar_on;
    if (pipe2(sig_pipe, O_NONBLOCK | O_CLOEXEC)) die_errno("pipe");
    install_handlers();
    atexit(term_restore);
    fmt_ctx_line();
    if (bar_on) bar_start();
    const int tty_in = isatty(0);
    use_editor = fancy && tty_in; // the editor needs the bar's escape sequences on: --status off, TERM=dumb and any pipe keep plain line input
    double last_int = 0;
    for (;;) {
        bar_draw();
        int interrupted;
        char *msg = read_message(tty_in, &interrupted);
        if (!msg) {
            if (interrupted) {
                const double now = now_sec();
                g_int = 0;
                if (last_int > 0 && now - last_int < PROMPT_QUIT_SECONDS) { fputc('\n', stdout); break; }
                last_int = now;
                fputs("\npress Ctrl-C again or /quit to exit\n", stdout);
                fflush(stdout);
                continue;
            }
            if (tty_in) fputc('\n', stdout);
            break; // end of input
        }
        last_int = 0;
        size_t n = strlen(msg);
        while (n && (msg[n - 1] == '\n' || msg[n - 1] == ' ' || msg[n - 1] == '\t')) msg[--n] = 0;
        if (!n) { free(msg); continue; }
        int quit = 0;
        if (msg_cmd) quit = run_command(msg);
        else run_turn(msg);
        free(msg);
        if (quit) break;
    }
    const char *hist_path = getenv("SLUICE_TEST_DUMP_HISTORY"); // test only: the token ids of the context
    if (hist_path) {
        FILE *f = fopen(hist_path, "w");
        if (!f) die_errno("open %s", hist_path);
        int n;
        const int *h = model_history(c->m, &n);
        const int np = model_n_past(c->m);
        for (int i = 0; i < np && i < n; i++) fprintf(f, "%d\n", h[i]);
        fclose(f);
    }
    bar_end();
    free(R.system);
    free(R.hint_preset);
    if (R.saved) model_state_free(R.saved);
    free(ibuf);
    for (size_t i = 0; i < hist_n; i++) free(hist[i].v);
    free(hist);
    hist = NULL;
    hist_n = 0;
    for (size_t i = 0; i < npastes; i++) { free(pastes[i]->text); free(pastes[i]->label); free(pastes[i]); }
    free(pastes);
    pastes = NULL;
    npastes = cpastes = 0;
    return 0;
}
