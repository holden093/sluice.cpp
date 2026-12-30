#define _GNU_SOURCE
// The terminal, shared by the interactive modes: terminal state and its restore, signals, raw mode and bracketed paste, key decoding, and the line
// editor core (items, pastes and files, the rules for typed and pasted text). No UI of its own: a UI (sluice-agent / sluice-cli's
// full-screen interface) registers what it needs restored with term_restore_register() and gives the editor its window width and resize hook.
// Where the terminal is restored: term_restore() (raw mode off, bracketed paste off, then every armed registered restore, in registration order) runs
// from the UI on a normal return, from atexit (exit() and die()), and from on_fatal() for SIGTERM, SIGHUP, SIGSEGV, SIGABRT, SIGBUS, SIGFPE and SIGILL,
// which then re-raise. Everything in that path is async-signal-safe (tcsetattr, write).
#include "term.h"
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

volatile sig_atomic_t term_int, term_winch;
static term_ui ui_hooks;

void term_wr(const char *s, size_t n) {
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
    term_wr("\033[?2004l", 8);
}

// The restores a UI registered (the scroll region of the bar, later the alternate screen): a fixed table the signal handler can walk.
#define RESTORE_SLOTS 4
#define RESTORE_BYTES 96
// Two buffers per slot: term_restore_set fills the one not in use and then switches `cur` with one store, and term_restore reads `cur` once. A handler
// that interrupts a set (or runs on another thread during one: SIGSEGV, SIGBUS, SIGFPE and SIGILL are delivered to the faulting thread, while the
// main thread may be in bar_sync) therefore writes a complete old or a complete new string, never a mix. It does not cover two sets during one handler run
// (the second would overwrite the buffer the handler is reading); nothing calls set that often.
static struct { char seq[2][RESTORE_BYTES]; size_t len[2]; volatile sig_atomic_t cur, armed; } rslot[RESTORE_SLOTS];
static volatile sig_atomic_t nrslot;

int term_restore_register(void) {
    if (nrslot == RESTORE_SLOTS) die("too many terminal restores registered");
    return nrslot++;
}

// Sets the bytes written to undo the slot's changes (a later call replaces them, e.g. after a resize; safe while the slot is armed and a signal can
// arrive). Returns -1 and changes nothing when the string is longer than RESTORE_BYTES.
int term_restore_set(int id, const char *seq, size_t len) {
    if (len > RESTORE_BYTES) return -1;
    const int other = !rslot[id].cur;
    memcpy(rslot[id].seq[other], seq, len);
    rslot[id].len[other] = len;
    atomic_signal_fence(memory_order_release); // the copy and the length are complete before the switch
    rslot[id].cur = other;
    return 0;
}

void term_restore_arm(int id) { rslot[id].armed = 1; }

// stderr captured while a full-screen UI owns the screen (term_capture_stderr): fd 2 is a memfd, and term_restore copies it to the saved real stderr after the
// screen is back. Only dup2, lseek, read, write, close: async-signal-safe.
static volatile sig_atomic_t g_err_save = -1, g_err_mem = -1;
#define ERR_KEEP (64 * 1024) // the captured stderr keeps its last 64 KiB; term_stderr_trim cuts it when it reaches twice that
static volatile long g_err_cut;

void term_capture_stderr(void) {
    if (g_err_mem >= 0) return;
    const int save = dup(2), mem = memfd_create("sluice-stderr", MFD_CLOEXEC);
    if (save < 0 || mem < 0) die_errno("capture stderr");
    fflush(stderr);
    if (fcntl(mem, F_SETFL, O_APPEND)) die_errno("fcntl"); // writes always go to the end, also after a trim
    if (dup2(mem, 2) < 0) die_errno("dup2");
    g_err_save = save;
    g_err_mem = mem;
}

// The kept tail goes to a new memfd (O_APPEND like the first) that replaces fd 2 with dup2; the flags and the offset of the shared open file description are never touched,
// so a write from another thread cannot land past the end and leave a hole. The window is the time from the first fstat to the dup2 (microseconds; the test switch
// SLUICE_TEST_TRIM_PAUSE_US holds it open): what other threads write to the old file in it is copied to the new file afterwards (after the newer lines, so out of
// order; every byte stays). After the copy only a write that is already running on the old file at the second fstat can be lost (one such write per writer thread: with several threads writing at that
// instant each can lose a line; the lost bytes are not counted in the cut note). The copy of the window can also cut another thread's line in two, a byte is not lost by it.
void term_stderr_trim(void) {
    const int mem = g_err_mem;
    if (mem < 0) return;
    struct stat sb;
    if (fstat(mem, &sb) || sb.st_size <= 2 * ERR_KEEP) return;
    char *keep = malloc(ERR_KEEP);
    if (!keep) return;
    const off_t from = sb.st_size - ERR_KEEP;
    const int nm = memfd_create("sluice-stderr", MFD_CLOEXEC);
    if (nm < 0) { free(keep); return; }
    if (pread(mem, keep, ERR_KEEP, from) != ERR_KEEP || write(nm, keep, ERR_KEEP) != ERR_KEEP || fcntl(nm, F_SETFL, O_APPEND)) { close(nm); free(keep); return; }
    free(keep);
    if (getenv("SLUICE_TEST_TRIM_PAUSE_US")) usleep((useconds_t)atoi(getenv("SLUICE_TEST_TRIM_PAUSE_US")));
    g_err_cut += (long)from;
    g_err_mem = nm;
    dup2(nm, 2);
    // The copy of the window: what was written to the old file after the first fstat is appended to the new one.
    struct stat sb2;
    if (!fstat(mem, &sb2) && sb2.st_size > sb.st_size) {
        char buf[4096];
        for (off_t o = sb.st_size; o < sb2.st_size;) {
            const ssize_t r = pread(mem, buf, sizeof buf < (size_t)(sb2.st_size - o) ? sizeof buf : (size_t)(sb2.st_size - o), o);
            if (r <= 0 || write(nm, buf, (size_t)r) != r) break;
            o += r;
        }
    }
    close(mem);
}

static void err_replay(void) {
    const int mem = g_err_mem, save = g_err_save;
    if (mem < 0) return;
    g_err_mem = -1;
    g_err_save = -1;
    dup2(save, 2);
    close(save);
    char b[1024];
    off_t off = 0;
    struct stat sb;
    long cut = g_err_cut;
    if (!fstat(mem, &sb) && sb.st_size > ERR_KEEP) { off = sb.st_size - ERR_KEEP; cut += (long)off; }
    if (cut > 0) { // "[sluice: N bytes of earlier error output were cut]" without stdio: the handler may be a fatal signal
        char m[96] = "[sluice: ";
        size_t o = 9;
        char dg[24];
        int nd = 0;
        for (long v = cut; v > 0; v /= 10) dg[nd++] = (char)('0' + v % 10);
        while (nd) m[o++] = dg[--nd];
        static const char tail[] = " bytes of earlier error output were cut]\n";
        memcpy(m + o, tail, sizeof tail - 1);
        o += sizeof tail - 1;
        if (write(2, m, o) < 0) {}
    }
    for (;;) {
        const ssize_t r = pread(mem, b, sizeof b, off);
        if (r <= 0) break;
        off += r;
        for (ssize_t w = 0; w < r;) {
            const ssize_t k = write(2, b + w, (size_t)(r - w));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) break;
            w += k;
        }
    }
    close(mem);
}

void term_restore(void) {
    ed_leave();
    for (int i = 0; i < nrslot; i++) {
        if (!rslot[i].armed) continue;
        rslot[i].armed = 0;
        const int cur = rslot[i].cur; // read once: the pointer and the length come from the same buffer
        term_wr(rslot[i].seq[cur], rslot[i].len[cur]);
    }
    err_replay();
}

static _Atomic(void (*)(void)) g_fatal_hook;

void term_set_fatal_hook(void (*fn)(void)) {
    atomic_store_explicit(&g_fatal_hook, fn, memory_order_release);
}

static void on_fatal(int sig) {
    term_restore();
    void (*hook)(void) = atomic_load_explicit(&g_fatal_hook, memory_order_acquire);
    if (hook) hook();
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
static void on_int(int sig) { (void)sig; term_int = 1; wake_main(); }
static void on_winch(int sig) { (void)sig; term_winch = 1; wake_main(); }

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

// Pastes and files inserted in the editor. An object lives until the session ends (a recalled history line may still hold it); `num` is the number
// shown in the label and used by /paste (0 for a file), `conv` the conversation it belongs to: /reset starts the numbering again at 1.
typedef struct { char *text; size_t len; char *label; int num, conv; } paste_t;
static int number_files; // 1 (--tui): a /file chip is numbered like a paste, "[file #N name · size]", so /paste N and a click can open it; -i keeps the unnumbered label
static paste_t **pastes;
static size_t npastes, cpastes;
static int p_next = 1, p_conv;

void term_init(void) {
    p_next = 1;
    p_conv = 0;
    if (pipe2(sig_pipe, O_NONBLOCK | O_CLOEXEC)) die_errno("pipe");
    install_handlers();
    atexit(term_restore);
}

void term_set_ui(const term_ui *ui) { ui_hooks = *ui; }

void fmt_int(char *out, size_t n, long v) {
    char t[32];
    snprintf(t, sizeof t, "%ld", v);
    size_t len = strlen(t), o = 0;
    for (size_t i = 0; i < len && o + 2 < n; i++) {
        if (i && (len - i) % 3 == 0) out[o++] = ',';
        out[o++] = t[i];
    }
    out[o] = 0;
}

int term_winsize(int *rows, int *cols) {
    struct winsize ws;
    if (ioctl(1, TIOCGWINSZ, &ws) != 0) return 0;
    *rows = ws.ws_row;
    *cols = ws.ws_col;
    return 1;
}

int term_geometry(int *rows, int *cols) {
    struct winsize ws;
    if (ioctl(1, TIOCGWINSZ, &ws) != 0 || ws.ws_row < 3 || ws.ws_col < 10) return 0;
    *rows = ws.ws_row;
    *cols = ws.ws_col;
    return 1;
}

static char *ibuf;
static size_t ilen, icap;
static int idle_timeout(int timeout_ms); // the idle callbacks, below
static void idle_input(const char *p, size_t n);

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
        if (term_winch && ui_hooks.winch) ui_hooks.winch();
        if (term_int) { term_int = 0; *status = -2; return NULL; }
        struct pollfd pf[2] = {{.fd = 0, .events = POLLIN}, {.fd = sig_pipe[0], .events = POLLIN}};
        const int pr = poll(pf, 2, idle_timeout(-1));
        if (pf[1].revents) { char junk[64]; while (read(sig_pipe[0], junk, sizeof junk) > 0) {} }
        if (pr < 0 || !(pf[0].revents & (POLLIN | POLLHUP | POLLERR))) continue; // a signal: the flags are looked at above
        const ssize_t r = read(0, ibuf + ilen, icap - ilen);
        if (r > 0) { idle_input(ibuf + ilen, (size_t)r); ilen += (size_t)r; continue; }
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
// table; the one cluster rule is the zero-width joiner between two emoji, see cp_width: a family emoji is one 2-cell cluster; any other wide character after
// a joiner, flags and skin-tone modifiers still count by their code points). Lines wrap at the window width; an input taller than the scroll
// region is not redrawn correctly. Keys: see docs/runbook/running.md.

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
static char *ed_line_disp; // the last edited line with its labels (ed_read), for term_message_display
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

// Text that comes from outside (a file name or path, a tool call, a tool result, an error that quotes a path) made safe for the terminal: C0 controls (ESC, CR, BEL, ...),
// DEL, C1 controls, NUL, invalid or incomplete UTF-8 and the bidi / line-separator controls each become U+FFFD; multiline keeps LF and TAB. max_cells > 0: the result is at most
// that many terminal cells wide (the cell rules of the editor) and a longer text is cut at a character boundary, with an ellipsis. Returns a malloc'd string.
static int cp_width(uint32_t c, term_wstate *st);
char *term_clean(const char *s, size_t n, int multiline, int max_cells) {
    sbuf o = {0};
    size_t cap = n + 1;
    size_t *off = xmalloc(cap * sizeof *off); // the byte offset in o of each character, and the cells before it
    int *cells = xmalloc((cap + 1) * sizeof *cells);
    int *zero = xmalloc(cap * sizeof *zero); // the character adds no cells (a joiner's partner, a combining mark)
    size_t nc = 0;
    int tot = 0;
    term_wstate ws = {0, 0};
    for (size_t i = 0; i < n;) {
        uint32_t cp;
        const int l = u8dec((const unsigned char *)s + i, n - i, &cp);
        size_t step = l > 0 ? (size_t)l : 1;
        const int bad = l <= 0 || cp < 0x20 || (cp >= 0x7f && cp <= 0x9f) || cp == 0x2028 || cp == 0x2029 || (cp >= 0x202a && cp <= 0x202e) || (cp >= 0x2066 && cp <= 0x2069) || cp == 0x200e ||
                        cp == 0x200f || cp == 0x061c;
        if (!bad || (multiline && (cp == '\n' || cp == '\t'))) { /* kept */ } else cp = 0xfffd;
        const int w = (cp == '\n' || cp == '\t') ? 1 : cp_width(cp, &ws);
        off[nc] = o.n;
        cells[nc] = tot;
        zero[nc] = w == 0;
        nc++;
        char u[4];
        const size_t ul = u8enc(cp, u);
        sb_add(&o, u, ul);
        tot += w;
        i += step;
    }
    cells[nc] = tot;
    char *res;
    if (max_cells > 0 && tot > max_cells) { // the longest prefix of at most max_cells-1 cells that ends before a character that has width (never between a joiner and its partner)
        size_t keep = 0;
        for (size_t k = 0; k <= nc; k++) if (cells[k] <= max_cells - 1 && (k == nc || !zero[k])) keep = k;
        const size_t bytes = keep < nc ? off[keep] : o.n;
        res = xmalloc(bytes + 4);
        memcpy(res, o.p, bytes);
        memcpy(res + bytes, "\xe2\x80\xa6", 4); // the ellipsis and the end of the string
    } else {
        res = xmalloc(o.n + 1);
        if (o.n) memcpy(res, o.p, o.n);
        res[o.n] = 0;
    }
    free(o.p);
    free(off);
    free(cells);
    free(zero);
    return res;
}

// The width in terminal cells of text that term_clean has made safe.
int term_text_cells(const char *s) {
    term_wstate ws = {0, 0};
    int c = 0;
    for (size_t i = 0, n = strlen(s); i < n;) {
        uint32_t cp;
        const int l = u8dec((const unsigned char *)s + i, n - i, &cp);
        if (l <= 0) { i++; c++; continue; }
        c += cp_width(cp, &ws);
        i += (size_t)l;
    }
    return c;
}

// The status bar: the rightmost fields go first, and the bar never reaches the last cell, so it never wraps whatever the fields hold.
int term_bar_fit(char f[][96], int n, int cols, int *used) {
    int width = 0, k = 0;
    for (int i = 0; i < n; i++) {
        const int sep = i ? 3 : 0, cw = term_text_cells(f[i]);
        if (width + sep + cw + 2 > cols) break;
        width += sep + cw;
        k++;
    }
    if (used) *used = width;
    return k;
}

int term_u8dec(const unsigned char *p, size_t n, uint32_t *cp) { return u8dec(p, n, cp); }
int term_cpw(uint32_t cp) { return cpw(cp); }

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

// A zero-width joiner between two emoji joins them into one cluster: the second adds no cells. Any other code point after a joiner keeps its own width.
typedef term_wstate wstate; // last_emoji: the last visible code point was an emoji; joined: it was followed by a joiner
static int is_emoji(uint32_t c) { return c >= 0x1f300 && c <= 0x1faff; }
static int cp_width(uint32_t c, term_wstate *st) {
    int w = cpw(c);
    if (c == 0x200d) { st->joined = st->last_emoji; return w; }
    if (c >= 0xfe00 && c <= 0xfe0f) return w; // a variation selector leaves the cluster state as it was
    if (st->joined && is_emoji(c)) w = 0;
    st->joined = 0;
    st->last_emoji = is_emoji(c);
    return w;
}

int term_cell_width(uint32_t cp, term_wstate *st) { return cp_width(cp, st); }

// Walks the items before `upto`, giving the row and column after them, and appends the bytes to draw (labels in cyan) to *o when o is set.
// A column equal to `cols` is the terminal's pending wrap: the next character goes to the next row.
static int walk_wrap; // the UI draws the box (ui_hooks.draw): a wrap is written as a row break
static void ed_walk(const ivec *b, size_t upto, int cols, sbuf *o, int *row, int *col) {
    int r = 0, c = 2;
    wstate ws = {0, 0};
#define PLACE(CP) do { const uint32_t cp_ = (CP); const int w_ = cp_width(cp_, &ws); if (w_ && c + w_ > cols) { r++; c = 0; if (o && walk_wrap) sb_add(o, "\r\n", 2); } c += w_; \
                       if (o) { char u_[4]; sb_add(o, u_, u8enc(cp_, u_)); } } while (0)
    for (size_t i = 0; i < upto; i++) {
        const item it = b->v[i];
        if (it.paste >= 0) {
            ws = (wstate){0, 0};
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
            ws = (wstate){0, 0}; // a new row starts a new cluster state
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
    const int bc = ui_hooks.cols ? ui_hooks.cols() : 0;
    const int cols = bc > 10 ? bc : 80;
    sbuf o = {0};
    if (ui_hooks.draw) { // the full-screen UI places the rows itself
        sb_add(&o, pr, strlen(pr));
        int er, ec, cr, cc;
        walk_wrap = 1;
        ed_walk(b, b->n, cols, &o, &er, &ec);
        ed_walk(b, cur, cols, NULL, &cr, &cc);
        walk_wrap = 0;
        if (ec == cols) { sb_add(&o, "\r\n", 2); er++; }
        if (cc == cols) { cr++; cc = 0; }
        ui_hooks.draw(o.p, o.n, er + 1, cr, cc);
        free(o.p);
        return;
    }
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
    term_wr(o.p, o.n);
    free(o.p);
}

static char *ed_display(const ivec *b) { // the line as the box shows it: each label stays a label
    sbuf s = {0};
    sb_add(&s, "", 0);
    for (size_t i = 0; i < b->n; i++) {
        if (b->v[i].paste >= 0) sb_add(&s, pastes[b->v[i].paste]->label, strlen(pastes[b->v[i].paste]->label));
        else { char u[4]; sb_add(&s, u, u8enc(b->v[i].cp, u)); }
    }
    return s.p;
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

void term_raw_enter(void) {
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
        term_wr("\033[?2004h", 8);
    }
    struct termios t = ed_raw;
    t.c_lflag &= ~(tcflag_t)ISIG;
    if (tcsetattr(0, TCSANOW, &t)) die_errno("tcsetattr");
}

// ---- idle callbacks (term_idle_set)
static double idle_s, idle_t0;
static int idle_fired, idle_busy;
static int idle_cmd;      // inside a command line (it began with "/"): until its Enter
static int idle_esc;      // 0 outside an escape sequence, 1 after ESC, 2 inside a CSI or SS3 sequence (until its final byte)
static double idle_esc_t; // when the ESC arrived
static void (*idle_on)(void *), (*idle_active)(void *);
static void *idle_ctx;
static double idle_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
void term_idle_set(double seconds, void (*on_idle)(void *), void (*on_active)(void *), void *ctx) {
    idle_s = seconds > 0 ? seconds : 0;
    idle_on = on_idle;
    idle_active = on_active;
    idle_ctx = ctx;
    idle_fired = 0;
    idle_t0 = idle_now();
}
void term_idle_busy(int busy) {
    idle_busy = busy;
    if (!busy) { // a turn is over: the idle clock and its state are re-armed whatever started the input (a bracketed paste and a history recall begin with ESC)
        idle_t0 = idle_now();
        idle_fired = 0;
        idle_cmd = 0;
        idle_esc = 0;
    }
}
// Background work for the idle UI (E5.6): step() runs once before every wait for input, never while a turn runs; it returns 1 (more to do now: the wait is not entered), 2 (waiting for
// something: a short wait) or 0 (done: it is not called again). The work is a chunk of tens of milliseconds, so a key is seen at once.
static int (*bg_step)(void *);
static void *bg_ctx;
int term_busy(void) { return idle_busy; }
void term_bg_set(int (*step)(void *), void *ctx) {
    bg_step = step;
    bg_ctx = ctx;
}
static int idle_timeout_inner(int timeout_ms);
static int idle_timeout(int timeout_ms) {
    if (bg_step && !idle_busy) {
        const int r = bg_step(bg_ctx);
        if (r == 0) bg_step = NULL;
        else if (r == 1) timeout_ms = 0;
        else if (timeout_ms < 0 || timeout_ms > 20) timeout_ms = 20;
    }
    return idle_timeout_inner(timeout_ms);
}
// Before a wait: fires the idle callback when the time is up, and returns the poll timeout shortened to the time that is left (timeout_ms < 0: none).
static int idle_timeout_inner(int timeout_ms) {
    if (idle_s <= 0 || idle_fired || idle_busy) return timeout_ms;
    const double left = idle_s - (idle_now() - idle_t0);
    if (left <= 0) {
        idle_fired = 1;
        if (idle_on) idle_on(idle_ctx);
        return timeout_ms;
    }
    const int ms = (int)(left * 1000) + 1;
    return timeout_ms < 0 || ms < timeout_ms ? ms : timeout_ms;
}
// Input arrived (n bytes at p): the idle clock restarts. The callback that undoes the idle work (the regrow) runs for the first key of a new message only: the bytes
// are scanned with the state of an escape sequence kept across reads, so a sequence split over two reads (ESC | "[5~", as over a slow link) is not taken for typing
// (a lone ESC is pending for 50 ms, as the UI's own wait for the rest of a sequence), and an escape sequence (an arrow, a mouse wheel, a function key) or a line that
// starts with "/" (a command: it does not need the cache) leaves the cache given back, the rest of that command line too. A turn regrows it anyway before it starts.
static void idle_input(const char *p, size_t n) {
    if (idle_s <= 0) return;
    const double now = idle_now();
    idle_t0 = now;
    if (idle_esc == 1 && now - idle_esc_t > 0.05) idle_esc = 0; // a lone ESC key: what follows is a new key
    for (size_t i = 0; i < n; i++) {
        const unsigned char b = (unsigned char)p[i];
        if (idle_esc == 1) { idle_esc = (b == '[' || b == 'O') ? 2 : 0; continue; } // ESC + [ or O: a sequence; ESC + another byte: an Alt key
        if (idle_esc == 2) { if (b >= 0x40 && b <= 0x7e) idle_esc = 0; continue; }
        if (b == 0x1b) { idle_esc = 1; idle_esc_t = now; continue; }
        if (b == '\n' || b == '\r') { idle_cmd = 0; continue; }
        if (b < 0x20 || b == 0x7f || idle_cmd) continue;
        if (b == '/') { idle_cmd = 1; continue; }
        if (idle_fired) { // the first key of a message
            idle_fired = 0;
            if (idle_active) idle_active(idle_ctx);
        }
    }
}

void term_raw_pause(void) {
    if (g_ed_active) tcsetattr(0, TCSANOW, &ed_raw);
}

// Waits for input (and for the signal pipe). 1: bytes were added to ibuf; 0: timeout or a signal; -1: end of input.
int term_pending(void) { return ilen > 0; }

int term_wait(int timeout_ms) {
    if (icap - ilen < 4096) {
        icap = icap ? icap * 2 : 8192;
        ibuf = realloc(ibuf, icap);
        if (!ibuf) die("out of memory");
    }
    struct pollfd pf[2] = {{.fd = 0, .events = POLLIN}, {.fd = sig_pipe[0], .events = POLLIN}};
    const int pr = poll(pf, 2, idle_timeout(timeout_ms));
    if (pf[1].revents) { char junk[64]; while (read(sig_pipe[0], junk, sizeof junk) > 0) {} }
    if (pr <= 0 || !(pf[0].revents & (POLLIN | POLLHUP | POLLERR))) return 0;
    const ssize_t r = read(0, ibuf + ilen, icap - ilen);
    if (r > 0) { idle_input(ibuf + ilen, (size_t)r); ilen += (size_t)r; return 1; }
    if (r < 0 && errno == EINTR) return 0;
    return -1;
}
// The incomplete sequence at the front of the queue (TK_MORE_ESC / TK_MORE_UTF8): its length. ESC [ with its parameter bytes, ESC O, a lone ESC, or one byte.
size_t term_partial_len(void) {
    if (!ilen) return 0;
    const unsigned char *p = (const unsigned char *)ibuf;
    if (p[0] != 0x1b || ilen < 2) return 1;
    if (p[1] == '[') { size_t i = 2; while (i < ilen && p[i] >= 0x20 && p[i] <= 0x3f) i++; return i; }
    return p[1] == 'O' ? 2 : 1;
}
static void ibuf_eat(size_t n) { memmove(ibuf, ibuf + n, ilen - n); ilen -= n; }

// Decodes the next key from the input queue and consumes it. TK_MORE_ESC and TK_MORE_UTF8 consume nothing: the sequence is not complete yet (the
// caller waits a moment for the rest; a lone ESC is dropped by the caller). TK_NONE: bytes were consumed that mean nothing (an unknown sequence, a
// control character, a C1 character, an invalid byte). Ctrl-A/E/B/F are Home/End/Left/Right; Ctrl-J and Alt-Enter (ESC CR) are TK_NEWLINE; a Ctrl-C
// typed in raw mode (ISIG off) is the byte 0x03, TK_CTRL_C. Requires ilen > 0.
term_key_kind term_key_decode(term_key *k) {
    k->cp = 0;
    k->mb = k->mx = k->my = k->mrel = 0;
    const unsigned char *p = (const unsigned char *)ibuf;
    const unsigned char c = p[0];
    if (c == 0x1b) {
        if (ilen < 2) return TK_MORE_ESC;
        if (p[1] == '[') {
            size_t i = 2;
            while (i < ilen && p[i] >= 0x20 && p[i] <= 0x3f) i++;
            if (i >= ilen) { if (ilen > 40) { ibuf_eat(2); return TK_NONE; } return TK_MORE_ESC; }
            char par[32];
            const size_t pl = i - 2 < sizeof par - 1 ? i - 2 : sizeof par - 1;
            memcpy(par, p + 2, pl);
            par[pl] = 0;
            if (p[i] < 0x20) { ibuf_eat(i); return TK_NONE; } // a C0 control byte cannot end a sequence: it cancels it and is read as itself next (Ctrl-C)
            const unsigned char fin = p[i];
            ibuf_eat(i + 1);
            if (fin == 'M' || fin == 'm') { // SGR mouse: ESC [ < b ; x ; y M (press) or m (release)
                int b, x, y;
                if (par[0] == '<' && sscanf(par + 1, "%d;%d;%d", &b, &x, &y) == 3) { k->mb = b; k->mx = x; k->my = y; k->mrel = fin == 'm'; return TK_MOUSE; }
                return TK_NONE;
            }
            const int ctrl = strstr(par, ";5") != NULL || !strcmp(par, "5");
            const int alt = strstr(par, ";3") != NULL || !strcmp(par, "3");
            if (fin == 'A') return TK_UP;
            if (fin == 'B') return TK_DOWN;
            if (fin == 'C') return ctrl ? TK_CTRL_RIGHT : alt ? TK_ALT_RIGHT : TK_RIGHT;
            if (fin == 'D') return ctrl ? TK_CTRL_LEFT : alt ? TK_ALT_LEFT : TK_LEFT;
            if (fin == 'Z') return TK_SHIFT_TAB;
            if (fin == 'H') return ctrl ? TK_CTRL_HOME : TK_HOME;
            if (fin == 'F') return ctrl ? TK_CTRL_END : TK_END;
            if (fin == '~') {
                const int n = atoi(par);
                if (n == 200) return TK_PASTE_BEGIN;
                if (n == 1 || n == 7) return TK_HOME;
                if (n == 4 || n == 8) return TK_END;
                if (n == 3) return TK_DELETE;
                if (n == 5) return TK_PGUP;
                if (n == 6) return TK_PGDN;
                if (n == 11) return TK_F1;
                if (n == 201) return TK_PASTE_END;
            }
            return TK_NONE;
        }
        if (p[1] == 'O') {
            if (ilen < 3) return TK_MORE_ESC;
            const unsigned char fin = p[2];
            if (fin < 0x20) { ibuf_eat(2); return TK_NONE; } // a C0 byte cancels the sequence and is read as itself next
            ibuf_eat(3);
            return fin == 'H' ? TK_HOME : fin == 'F' ? TK_END : fin == 'P' ? TK_F1 : TK_NONE;
        }
        const int nl = p[1] == '\r' || p[1] == '\n';
        if (p[1] == 0x7f || p[1] == 0x08) { ibuf_eat(2); return TK_ALT_BACKSPACE; }
        if (p[1] < 0x20 && !nl) { ibuf_eat(1); return TK_NONE; } // ESC before another C0 byte (Ctrl-C, ESC): a plain Escape, the byte is read as itself next
        const unsigned char a = p[1];
        ibuf_eat(2); // Alt-Enter is a newline, Alt+b/f/d navigate/delete words, any other Alt-key is ignored
        if (nl) return TK_NEWLINE;
        if (a == 'b') return TK_ALT_B;
        if (a == 'f') return TK_ALT_F;
        if (a == 'd') return TK_ALT_D;
        return TK_NONE;
    }
    term_key_kind ctl = TK_NONE;
    switch (c) {
    case '\t': ctl = TK_TAB; break;
    case '\r': ctl = TK_ENTER; break;
    case '\n': ctl = TK_NEWLINE; break;
    case 0x03: ctl = TK_CTRL_C; break;
    case 0x04: ctl = TK_CTRL_D; break;
    case 0x01: ctl = TK_CTRL_A; break;
    case 0x05: ctl = TK_CTRL_E; break;
    case 0x02: ctl = TK_LEFT; break;
    case 0x06: ctl = TK_RIGHT; break;
    case 0x15: ctl = TK_KILL; break;
    case 0x17: ctl = TK_CTRL_W; break;
    case 0x19: ctl = TK_CTRL_Y; break;
    case 0x1a: ctl = TK_CTRL_Z; break;
    case 0x0c: ctl = TK_REDRAW; break;
    case 0x14: ctl = TK_CTRL_T; break;
    case 0x10: ctl = TK_CTRL_P; break;
    case 0x12: ctl = TK_CTRL_R; break;
    case 0x7f: case 0x08: ctl = TK_BACKSPACE; break;
    default: break;
    }
    if (ctl != TK_NONE || c < 0x20) { ibuf_eat(1); return ctl; }
    uint32_t cp;
    const int l = u8dec(p, ilen, &cp);
    if (l == 0) return TK_MORE_UTF8;
    ibuf_eat(l > 0 ? (size_t)l : 1);
    if (l > 0 && !(cp >= 0x80 && cp <= 0x9f)) { k->cp = cp; return TK_CHAR; }
    return TK_NONE;
}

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

// A message of the editor (a /file error, the paste cut): to the UI's note hook when it has one, else to stderr.
static void ed_note(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void ed_note(const char *fmt, ...) {
    char *t = NULL;
    va_list ap;
    va_start(ap, fmt);
    if (vasprintf(&t, fmt, ap) < 0) die("out of memory");
    va_end(ap);
    char *safe = term_clean(t, strlen(t), 1, 0); // the message quotes a path the user typed or a file name
    free(t);
    if (ui_hooks.note) ui_hooks.note(safe);
    else fputs(safe, stderr);
    free(safe);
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
    if (!*arg) ed_note("usage: /file PATH\n");
    else if (stat(path, &sb)) ed_note("/file: cannot read '%s': %s\n", arg, strerror(errno));
    else if (!S_ISREG(sb.st_mode)) ed_note("/file: '%s' is not a regular file\n", arg);
    else if ((uint64_t)sb.st_size > FILE_MAX_BYTES) {
        char a[24];
        fmt_int(a, sizeof a, (long)sb.st_size);
        ed_note("/file: '%s' is %s bytes; the limit is 1 MiB (1,048,576 bytes). Nothing was inserted\n", arg, a);
    } else if (!(f = fopen(path, "rb"))) ed_note("/file: cannot read '%s': %s\n", arg, strerror(errno));
    else {
        buf = xmalloc((size_t)sb.st_size + 1);
        const size_t got = fread(buf, 1, (size_t)sb.st_size, f);
        int ok = !ferror(f);
        if (!ok) ed_note("/file: cannot read '%s': %s\n", arg, strerror(errno));
        for (size_t i = 0; ok && i < got;) {
            uint32_t cp;
            const int l = u8dec((const unsigned char *)buf + i, got - i, &cp);
            if (l <= 0 || cp == 0) { ed_note("/file: '%s' is not UTF-8 text (binary or invalid bytes). Nothing was inserted\n", arg); ok = 0; break; }
            i += (size_t)l;
        }
        if (ok) {
            const char *base = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
            char sz[32];
            fmt_size(sz, sizeof sz, got);
            char *cbase = term_clean(base, strlen(base), 0, 0); // a file name may hold anything: it is shown, never obeyed
            const size_t ln = strlen(cbase) + 64;
            char *label = xmalloc(ln);
            if (number_files) snprintf(label, ln, "[file #%d %s · %s]", p_next, cbase, sz);
            else snprintf(label, ln, "[file %s · %s]", cbase, sz);
            free(cbase);
            buf[got] = 0;
            idx = add_paste(buf, got, label, number_files);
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
    term_raw_enter();
    ed_draw(&b, cur, pr);
    for (;;) {
        int redraw = 0, act = 0; // act: 1 send, 2 end of input, 3 interrupted
        partial = 0;
        if (term_int) { term_int = 0; if (b.n) { b.n = 0; cur = 0; redraw = 1; } else act = 3; }
        while (ilen && !act) {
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
                if (cut) { cut = 0; if (ui_hooks.note) ui_hooks.note("note: the paste was cut at 4 MiB\n"); else term_wr("\r\nnote: the paste was cut at 4 MiB\r\n", 36); ed_crow = 0; ed_rows = 1; }
                continue;
            }
            term_key k;
            const term_key_kind kind = term_key_decode(&k);
            if (kind == TK_MORE_ESC) { partial = 1; break; }
            if (kind == TK_MORE_UTF8) { partial = 2; break; }
            if (ui_hooks.key && ui_hooks.key(kind, &k, b.n)) continue;
            switch (kind) {
            case TK_UP:
                if (hi > 0) { if (hi == hist_n) iv_set(&draft, &b); hi--; iv_set(&b, &hist[hi]); cur = b.n; redraw = 1; }
                break;
            case TK_DOWN:
                if (hi < hist_n) { hi++; iv_set(&b, hi == hist_n ? &draft : &hist[hi]); cur = b.n; redraw = 1; }
                break;
            case TK_RIGHT: if (cur < b.n) { cur++; redraw = 1; } break;
            case TK_LEFT: if (cur > 0) { cur--; redraw = 1; } break;
            case TK_HOME: case TK_CTRL_HOME: case TK_CTRL_A: cur = 0; redraw = 1; break;
            case TK_END: case TK_CTRL_END: case TK_CTRL_E: cur = b.n; redraw = 1; break;
            case TK_DELETE: if (cur < b.n) { iv_del(&b, cur); redraw = 1; } break;
            case TK_PASTE_BEGIN: inpaste = 1; break;
            case TK_NEWLINE: iv_ins(&b, cur++, (item){'\n', -1, 0}); redraw = 1; break;
            case TK_ENTER: act = 1; break;
            case TK_CTRL_C: if (b.n) { b.n = 0; cur = 0; redraw = 1; } else act = 3; break;
            case TK_CTRL_D: if (!b.n) act = 2; else if (cur < b.n) { iv_del(&b, cur); redraw = 1; } break;
            case TK_KILL: b.n = 0; cur = 0; redraw = 1; break;
            case TK_REDRAW: redraw = 1; break;
            case TK_BACKSPACE: if (cur > 0) { iv_del(&b, --cur); redraw = 1; } break;
            case TK_CHAR: iv_ins(&b, cur++, (item){k.cp, -1, 0}); redraw = 1; break;
            default: break;
            }
        }
        if (act == 1) { // Enter: a /file command inserts the file and goes on composing on a new line, anything else is sent
            char *txt = ed_expand(&b, NULL);
            int cmd5 = b.n >= 2 && b.v[0].paste < 0 && !b.v[0].pst; // a command line starts with a typed '/'; the command is read from the whole expanded line, later characters may be typed or pasted (short or collapsed)
            const int is_file = cmd5 && !strncmp(txt, "/file", 5) && (!txt[5] || txt[5] == ' ' || txt[5] == '\t');
            cur = b.n;
            ed_draw(&b, cur, pr);
            if (!ui_hooks.draw) term_wr("\r\n", 2); // the full-screen UI moves nothing on the screen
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
            free(ed_line_disp);
            ed_line_disp = ed_display(&b);
            result = txt;
            break;
        }
        if (act == 2) { *status = -1; break; }
        if (act == 3) { *status = -2; break; }
        if (term_winch) { if (ui_hooks.winch) ui_hooks.winch(); redraw = 1; }
        if (redraw) ed_draw(&b, cur, pr);
        if (term_int) continue;
        const int w = term_wait(partial == 1 ? 50 : -1);
        if (w < 0) { *status = -1; break; }
        if (w == 0 && partial == 1 && ilen) {
            if (ui_hooks.key && ilen == 1 && ibuf[0] == 0x1b) { const term_key none = {0}; ui_hooks.key(TK_ESC, &none, b.n); } // a lone Escape (the full-screen UI closes its panel with it)
            if (ilen) ibuf_eat(term_partial_len());
        } // a lone ESC, or a sequence that never finished: dropped whole
    }
    term_raw_pause();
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
static sbuf msg_disp;
static int msg_disp_ok;
// Adds the line just read by input_line to the display text of the message (a typed trailing backslash is not part of it).
static void disp_add(int join, int strip_bs) {
    if (!use_editor || !ed_line_disp) { msg_disp_ok = 0; return; }
    size_t n = strlen(ed_line_disp);
    if (strip_bs && n && ed_line_disp[n - 1] == '\\') n--;
    if (join) sb_add(&msg_disp, "\n", 1);
    sb_add(&msg_disp, ed_line_disp, n);
}
static char *read_message(int tty, int *interrupted) {
    int st, bs;
    *interrupted = 0;
    msg_cmd = 0;
    msg_disp.n = 0;
    sb_add(&msg_disp, "", 0);
    msg_disp_ok = 1;
    char *line = input_line(tty, "> ", &st, &bs);
    if (!line) { if (st == -2) *interrupted = 1; return NULL; }
    const int first_slash = line_slash;
    if (!line_fence) disp_add(0, bs && !first_slash);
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
            if (use_editor && ed_line_disp) { if (msg_disp.n) sb_add(&msg_disp, "\n", 1); sb_add(&msg_disp, ed_line_disp, strlen(ed_line_disp)); }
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
        disp_add(1, bs);
        char *joined = xmalloc(n + strlen(next) + 2);
        snprintf(joined, n + strlen(next) + 2, "%s\n%s", line, next);
        free(line);
        free(next);
        line = joined;
        n = strlen(line);
    }
    return line;
}

// ---- the interface of this module to the UIs

void term_use_editor(int on) { use_editor = on; }

// A whole message (see read_message). *is_command: its first character was typed '/' (the editor: only typed text can start a command).
char *term_read_message(int tty, int *interrupted, int *is_command) {
    char *m = read_message(tty, interrupted);
    *is_command = m ? msg_cmd : 0;
    return m;
}

// /reset and /system: the paste numbering starts again at 1 for the new conversation.
void term_paste_new_conversation(void) {
    p_next = 1;
    p_conv++;
}

void term_number_files(int on) { number_files = on; }

// The label ("[pasted #N ...]", "[file #N ...]") of object #n of the current conversation, or NULL.
const char *term_paste_label(long n) {
    const paste_t *found = NULL;
    if (n > 0) for (size_t i = 0; i < npastes; i++) if (pastes[i]->conv == p_conv && pastes[i]->num == n) found = pastes[i];
    return found ? found->label : NULL;
}

// The paste or file object #n of the current conversation, or 0.
int term_paste_find(long n, const char **text, size_t *len) {
    const paste_t *found = NULL;
    if (n > 0) for (size_t i = 0; i < npastes; i++) if (pastes[i]->conv == p_conv && pastes[i]->num == n) found = pastes[i];
    if (!found) return 0;
    *text = found->text;
    *len = found->len;
    return 1;
}

// The raw input queue, for a UI that polls keys during a reply and must hold back a bracketed paste for the editor.
const unsigned char *term_queue(size_t *n) { *n = ilen; return (const unsigned char *)ibuf; }
void term_discard(size_t n) { if (n > ilen) n = ilen; ibuf_eat(n); }
void term_unread(const char *d, size_t n) { // puts bytes in front of the queue
    while (icap < ilen + n + 4096) { icap = icap ? icap * 2 : 8192; ibuf = realloc(ibuf, icap); if (!ibuf) die("out of memory"); }
    memmove(ibuf + n, ibuf, ilen);
    memcpy(ibuf, d, n);
    ilen += n;
}

const char *term_message_display(void) { return use_editor && msg_disp_ok && msg_disp.p ? msg_disp.p : NULL; }

void term_free(void) {
    free(ed_line_disp);
    ed_line_disp = NULL;
    free(msg_disp.p);
    msg_disp = (sbuf){0};
    free(ibuf);
    ibuf = NULL;
    ilen = icap = 0;
    for (size_t i = 0; i < hist_n; i++) free(hist[i].v);
    free(hist);
    hist = NULL;
    hist_n = 0;
    for (size_t i = 0; i < npastes; i++) { free(pastes[i]->text); free(pastes[i]->label); free(pastes[i]); }
    free(pastes);
    pastes = NULL;
    npastes = cpastes = 0;
}
