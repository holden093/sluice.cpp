#define _GNU_SOURCE
// The interactive mode (-i): conversation turns in one process, commands, Ctrl-C, and the status bar on the terminal's last line.
// One thread, one writer: the bar is redrawn from the generation loop and at the prompt, never from a signal handler.
// Where the terminal is restored: term_restore() (scroll region reset, bar line cleared) runs from bar_end() on a normal return,
// from atexit (exit() and die()), and from on_fatal() for SIGTERM, SIGHUP, SIGSEGV, SIGABRT, SIGBUS, SIGFPE and SIGILL, which then re-raise.
#include "repl.h"
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <string.h>
#include <sys/ioctl.h>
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

static void term_restore(void) {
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
    model_state *saved;         // the state before a turn longer than a batch, restored when Ctrl-C drops the turn
    int test_interrupt_after; // SLUICE_TEST_INTERRUPT_AFTER: acts as Ctrl-C after this many generated tokens of the first reply (test only)
    char *hint_preset;
} rstate;
static rstate R;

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
            if (limit < 0) limit = 0;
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
          "a line ending in \\ continues on the next line; a line of \"\"\" starts and ends a block\n"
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

// A whole message: a line, joined with the following ones while it ends in a backslash, or a block between lines of """.
// NULL at end of input; *interrupted when Ctrl-C arrived at the prompt.
static char *read_message(int tty, int *interrupted) {
    int st;
    *interrupted = 0;
    prompt(tty, "> ");
    char *line = read_line(&st);
    if (!line) { if (st == -2) *interrupted = 1; return NULL; }
    if (!strcmp(line, "\"\"\"")) {
        free(line);
        size_t cap = 256, len = 0;
        char *msg = xmalloc(cap);
        msg[0] = 0;
        for (;;) {
            prompt(tty, ". ");
            line = read_line(&st);
            if (!line) { if (st == -2) { *interrupted = 1; free(msg); return NULL; } break; }
            if (!strcmp(line, "\"\"\"")) { free(line); break; }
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
    while (n && line[n - 1] == '\\' && line[0] != '/') {
        line[n - 1] = 0;
        char *next;
        prompt(tty, ". ");
        next = read_line(&st);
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
    R.system = c->system ? xstrdup(c->system) : NULL;
    R.show_think = 1;
    R.think_end = tokenizer_lookup(c->tk, "</think>");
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
        if (msg[0] == '/') quit = run_command(msg);
        else run_turn(msg);
        free(msg);
        if (quit) break;
    }
    const char *hist = getenv("SLUICE_TEST_DUMP_HISTORY"); // test only: the token ids of the context
    if (hist) {
        FILE *f = fopen(hist, "w");
        if (!f) die_errno("open %s", hist);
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
    return 0;
}
