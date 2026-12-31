#define _GNU_SOURCE
// The terminal, shared by the interactive UI: terminal state and its restore, signals, raw mode and bracketed paste, UTF-8/cell-width helpers,
// and key decoding. No UI of its own: a UI (sluice-agent / sluice-cli's full-screen interface) registers what it needs restored with term_restore_register().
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
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>

volatile sig_atomic_t term_int, term_winch;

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

void term_init(void) {
    if (pipe2(sig_pipe, O_NONBLOCK | O_CLOEXEC)) die_errno("pipe");
    install_handlers();
    atexit(term_restore);
}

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

int term_geometry(int *rows, int *cols) {
    struct winsize ws;
    if (ioctl(1, TIOCGWINSZ, &ws) != 0 || ws.ws_row < 3 || ws.ws_col < 10) return 0;
    *rows = ws.ws_row;
    *cols = ws.ws_col;
    return 1;
}

static char *ibuf;
static size_t ilen, icap;

typedef struct { char *p; size_t n, cap; } sbuf;

static void sb_add(sbuf *s, const char *d, size_t n) {
    if (s->n + n + 1 > s->cap) { s->cap = (s->n + n + 1) * 2; s->p = realloc(s->p, s->cap); if (!s->p) die("out of memory"); }
    memcpy(s->p + s->n, d, n);
    s->n += n;
    s->p[s->n] = 0;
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

int term_u8dec(const unsigned char *p, size_t n, uint32_t *cp) { return u8dec(p, n, cp); }

// A zero-width joiner between two emoji joins them into one cluster: the second adds no cells. Any other code point after a joiner keeps its own width.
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

// Raw mode (no ICANON, ECHO, ICRNL) stays on until term_restore(); ISIG is turned off so Ctrl-C is read as byte 0x03.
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

// Retained no-op stub called by src/chat.c around turns.
void term_idle_busy(int busy) { (void)busy; }

// Waits for input (and for the signal pipe). 1: bytes were added to ibuf; 0: timeout or a signal; -1: end of input.
int term_pending(void) { return ilen > 0; }

int term_wait(int timeout_ms) {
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

// The raw input queue, for a UI that polls keys during a reply and must hold back a bracketed paste.
const unsigned char *term_queue(size_t *n) { *n = ilen; return (const unsigned char *)ibuf; }
void term_discard(size_t n) { if (n > ilen) n = ilen; ibuf_eat(n); }
void term_unread(const char *d, size_t n) { // puts bytes in front of the queue
    while (icap < ilen + n + 4096) { icap = icap ? icap * 2 : 8192; ibuf = realloc(ibuf, icap); if (!ibuf) die("out of memory"); }
    memmove(ibuf + n, ibuf, ilen);
    memcpy(ibuf, d, n);
    ilen += n;
}
