#define _GNU_SOURCE
// The interactive mode (-i): conversation turns in one process, commands, Ctrl-C, and the status bar on the terminal's last line.
// This file is the -i UI: the scrolling-region bar and the callbacks that print a reply. The turns are chat.c (no terminal in it); the terminal state,
// signals, raw mode, keys and the line editor are term.c.
// One thread, one writer: the bar is redrawn from the generation loop and at the prompt, never from a signal handler.
// Where the terminal is restored: term_restore() (raw mode off, bracketed paste off, then the bar's slot: scroll region reset, bar line cleared) runs from
// bar_end() on a normal return, from atexit (exit() and die()), and from the fatal-signal handler of term.c, which then re-raises.
#include "repl.h"
#include "chat.h"
#include "term.h"
#include "util.h"

#include <stdarg.h>
#include <string.h>
#include <unistd.h>

#define PROMPT_QUIT_SECONDS 3.0

static chat *C;
static int bar_on, bar_rows, bar_cols, fancy, bar_slot;
static double last_draw;
static FILE *trace; // SLUICE_TEST_CHAT_TRACE=FILE (test only): one line per chat callback, to check the sequence the UI is given

static void tr(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void tr(const char *fmt, ...) {
    if (!trace) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(trace, fmt, ap);
    va_end(ap);
    fputc('\n', trace);
    fflush(trace);
}

// ---- the status bar

static void set_restore_seq(void) {
    char seq[64];
    const size_t n = (size_t)snprintf(seq, sizeof seq, "\033[0m\033[r\033[%d;1H\033[2K", bar_rows);
    if (term_restore_set(bar_slot, seq, n)) die("the terminal restore string is too long");
}

// Fields in priority order; a field that needs attention starts with '!' (and is bold).
static void bar_sync(void);
static void bar_draw(void) {
    if (!bar_on) return;
    bar_sync(); // the size is read at every redraw, so a lost or coalesced SIGWINCH is recovered here
    char f[6][96];
    int warn[6];
    const int n = chat_bar_fields(C, f, warn);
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
    term_wr(out, o);
    last_draw = now_sec();
}

// Re-reads the window size; when it changed, moves the scroll region and clears the old bar line.
static void bar_sync(void) {
    term_winch = 0;
    int rows, cols;
    if (!term_geometry(&rows, &cols) || (rows == bar_rows && cols == bar_cols)) return;
    const int old_rows = bar_rows;
    bar_rows = rows;
    bar_cols = cols;
    set_restore_seq();
    char s[96];
    const size_t n = (size_t)snprintf(s, sizeof s, "\0337\033[r\033[%d;1H\033[2K\033[1;%dr\0338", old_rows, bar_rows - 1);
    fflush(stdout);
    term_wr(s, n);
}

static void bar_winch(void) { bar_draw(); }
static int bar_width(void) { return bar_cols; }

static void bar_tick(void) { // from the generation loop: about 4 times a second
    if (!bar_on) return;
    if (term_winch || now_sec() - last_draw >= 0.25) bar_draw();
}

static void bar_start(void) {
    char s[64];
    if (!term_geometry(&bar_rows, &bar_cols)) { bar_on = 0; fancy = 0; return; }
    set_restore_seq();
    term_restore_arm(bar_slot);
    const size_t n = (size_t)snprintf(s, sizeof s, "\n\033[A\0337\033[1;%dr\0338", bar_rows - 1);
    term_wr(s, n);
    bar_draw();
}

static void bar_end(void) { // the scroll region is reset and the bar line cleared; the cursor is left on that line
    term_restore();
}

// ---- what the chat module reports, printed

static void ui_token(void *u, const char *piece, size_t n, int hidden) {
    (void)u;
    tr("token");
    if (!hidden) fwrite(piece, 1, n, stdout);
    fflush(stdout);
}

static void ui_think(void *u, chat_think_ev ev) {
    (void)u;
    tr("think %d", (int)ev);
    switch (ev) {
    case CHAT_THINK_BEGIN: if (fancy) term_wr("\033[2m", 4); else fputs("[thinking]\n", stdout); break;
    case CHAT_THINK_BEGIN_HIDDEN: fputs("[thinking hidden]\n", stdout); break;
    case CHAT_THINK_END:
        if (fancy) term_wr("\033[22m", 5);
        else fputs("\n[/thinking]\n", stdout);
        fflush(stdout);
        break;
    case CHAT_THINK_CUT: if (fancy) term_wr("\033[22m", 5); break;
    }
}

static void ui_reply_end(void *u) {
    (void)u;
    tr("reply_end");
    fputc('\n', stdout);
    fflush(stdout);
}

static void ui_message(void *u, chat_msg_kind kind, const char *text) {
    (void)u;
    if (trace) {
        char t[40];
        size_t o = 0;
        for (const char *p = text; *p && o + 1 < sizeof t; p++) t[o++] = *p == '\n' ? '|' : *p;
        t[o] = 0;
        tr("message %s %s", kind == CHAT_OUT ? "out" : "err", t);
    }
    char *safe = term_clean(text, strlen(text), 1, 0); // a message can quote a path or a file name
    if (kind == CHAT_OUT) { fputs(safe, stdout); fflush(stdout); }
    else fputs(safe, stderr);
    free(safe);
}

static void ui_status(void *u) { (void)u; bar_tick(); }

static void ui_turn_end(void *u, int dropped) {
    (void)u;
    tr("turn_end %d", dropped);
    bar_draw();
}

static int ui_interrupted(void *u) { (void)u; return term_int; }
static void ui_interrupt_clear(void *u) { (void)u; term_int = 0; }

static void ui_new_conversation(void *u) {
    (void)u;
    tr("new_conversation");
    term_paste_new_conversation();
}

// ---- tool calls (docs/dev/tools-calling.md): printed as lines; approval is one key on the terminal

static void ui_tool_call(void *u, int n, const char *summary) {
    (void)u;
    tr("tool_call %d %s", n, summary);
    char *cs = term_clean(summary, strlen(summary), 0, 0);
    printf("[tool %d] %s\n", n, cs);
    free(cs);
    fflush(stdout);
}

static int ui_tool_approve(void *u, const tool_call *c, const char *why, const char *cls) {
    (void)u;
    (void)c;
    (void)cls;
    tr("tool_approve %s", why);
    char *cw = term_clean(why, strlen(why), 0, 0);
    if (!isatty(0) || !isatty(1)) { printf("[tool] not allowed without a terminal to ask on (%s)\n", cw); fflush(stdout); free(cw); return 0; }
    printf("[tool] allow this call? %s [y]es / [n]o / [a]lways for this kind: ", cw);
    free(cw);
    fflush(stdout);
    int answer = 0;
    while (!answer) {
        if (term_int) { answer = -1; break; }
        const int w = term_wait(200);
        if (w < 0) { answer = -1; break; }
        while (term_pending() && !answer) {
            term_key k;
            const term_key_kind kind = term_key_decode(&k);
            if (kind == TK_CHAR && (k.cp == 'y' || k.cp == 'Y')) answer = 1;
            else if (kind == TK_CHAR && (k.cp == 'a' || k.cp == 'A')) answer = 2;
            else if (kind == TK_CHAR && (k.cp == 'n' || k.cp == 'N')) answer = -1;
            else if (kind == TK_ENTER || kind == TK_CTRL_C) answer = -1;
        }
    }
    printf("%s\n", answer == 1 ? "yes" : answer == 2 ? "always" : "no");
    fflush(stdout);
    return answer > 0 ? answer : 0;
}

static void ui_tool_result(void *u, int n, const char *summary, const char *result, int status, int user) {
    (void)u;
    (void)summary;
    tr("tool_result %d %d", n, status);
    static const char *const word[] = {"ran", "not allowed by the user", "refused", "error"};
    size_t lines = 0;
    for (const char *p = result; *p; p++) lines += *p == '\n';
    printf("[tool %d] %s: %zu lines, %zu bytes\n", n, word[status], lines, strlen(result));
    if (user) {
        char *safe = term_clean(result, strlen(result), 1, 0); // file text and names are shown, never obeyed
        fputs(safe, stdout);
        if (*safe && safe[strlen(safe) - 1] != '\n') fputc('\n', stdout);
        free(safe);
    }
    fflush(stdout);
}

// ---- commands: /paste and /file need the editor's objects, everything else is the chat module's

// Returns 1 to quit.
static int run_command(char *line) {
    char *arg = chat_split_command(line);
    if (!strcmp(line, "/paste")) {
        char *end;
        const long n = strtol(arg, &end, 10);
        const char *text = NULL;
        size_t len = 0;
        const int found = *arg && !*end && term_paste_find(n, &text, &len);
        if (!*arg || *end) fputs("usage: /paste N\n", stdout);
        else if (!found) { fprintf(stderr, "no paste #%ld in this conversation\n", n); return 0; }
        else { fwrite(text, 1, len, stdout); if (!len || text[len - 1] != '\n') fputc('\n', stdout); }
        fflush(stdout);
        return 0;
    }
    if (!strcmp(line, "/file")) { fputs("/file works in the interactive editor only (stdin and stdout must be terminals and --status on)\n", stderr); return 0; }
    return chat_command(C, line, arg);
}

static void fmt_ctx_line(const repl_cfg *c) {
    char a[24], kv[32];
    fmt_int(a, sizeof a, c->n_ctx);
    snprintf(kv, sizeof kv, "%.2f GiB KV", (double)c->n_ctx * (double)model_kv_cell_bytes(c->m) / (1 << 30));
    fprintf(stderr, "context %s tokens (%s). /help lists the commands, /quit leaves\n", a, kv);
}

int repl_run(repl_cfg *c) {
    const chat_ui ui = {.u = NULL, .token = ui_token, .think = ui_think, .reply_end = ui_reply_end, .message = ui_message, .status = ui_status, .turn_end = ui_turn_end,
                        .interrupted = ui_interrupted, .interrupt_clear = ui_interrupt_clear, .new_conversation = ui_new_conversation,
                        .tool_call = ui_tool_call, .tool_approve = ui_tool_approve, .tool_result = ui_tool_result};
    C = chat_new(c, &ui);
    const char *tp = getenv("SLUICE_TEST_CHAT_TRACE");
    if (tp && !(trace = fopen(tp, "w"))) die_errno("open %s", tp);
    const char *term = getenv("TERM");
    const int tty_out = isatty(1) && term && strcmp(term, "dumb") != 0;
    bar_on = tty_out && c->status;
    fancy = bar_on;
    term_init();
    if (getenv("SLUICE_TEST_EXTRA_RESTORE")) { // test only: a second registered restore, written before the bar's
        static const char mark[] = "\033]0;extra-restore\007";
        const int id = term_restore_register();
        if (!strcmp(getenv("SLUICE_TEST_EXTRA_RESTORE"), "oversize")) { // a string over the slot size must be refused, not cut
            char big[200];
            memset(big, 'x', sizeof big);
            if (term_restore_set(id, big, sizeof big)) die("the terminal restore string is too long");
        }
        if (term_restore_set(id, mark, sizeof mark - 1)) die("the terminal restore string is too long");
        term_restore_arm(id);
    }
    bar_slot = term_restore_register();
    const term_ui tui = {.winch = bar_winch, .cols = bar_width};
    term_set_ui(&tui);
    fmt_ctx_line(c);
    if (bar_on) bar_start();
    const int tty_in = isatty(0);
    term_use_editor(fancy && tty_in); // the editor needs the bar's escape sequences on: --status off, TERM=dumb and any pipe keep plain line input
    double last_int = 0;
    for (;;) {
        bar_draw();
        int interrupted, is_cmd;
        char *msg = term_read_message(tty_in, &interrupted, &is_cmd);
        if (!msg) {
            if (interrupted) {
                const double now = now_sec();
                term_int = 0;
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
        if (is_cmd) quit = run_command(msg);
        else chat_run_turn(C, msg);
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
    chat_free(C);
    C = NULL;
    term_free();
    if (trace) { fclose(trace); trace = NULL; }
    return 0;
}
