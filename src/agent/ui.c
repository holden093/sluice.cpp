// One thread: the keys are read between the pieces of a reply (the client asks at least every 100 ms whether to stop).
#include "ui.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "client.h"
#include "paths.h"
#include "request.h"
#include "screen.h"
#include "term.h"
#include "yyjson.h"

#define FRAME_MS 30       // between two frames of a streaming reply
#define ESC_MS 80         // a lone Escape is one that nothing follows
#define STATUS_TIMEOUT 2  // of the questions for the header
#define WHEEL 3

typedef struct {
    const ui_config *cfg;
    view v;
    char *input;
    size_t len, cap, cursor;
    char **history;
    size_t n_history;
    long recall;  // the history entry in the box, or -1
    chat_message *talk;
    size_t n_talk, cap_talk;
    char model[200], thinking[32];
    int streaming, stop, quit, browsing, pasting, dirty;
    long thought, reply;  // entries of the reply that is arriving, or -1
    long long drawn_at, escape_at;
} ui;

static long long now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static void note(ui *u, tone t, const char *text) {
    entry *e = view_add(&u->v, ENTRY_NOTE, text, strlen(text));
    if (e) e->tone = t;
    u->dirty = 1;
}

static void draw(ui *u) {
    int height = 24, width = 80;
    term_geometry(&height, &width);
    u->v.input = u->input ? u->input : "";
    u->v.cursor = u->cursor;
    // what the keys do now, the most needed first; "Ctrl+D quit" only where Ctrl+D does quit
    u->v.hint = u->streaming  ? "Ctrl+C stop\nPgUp/PgDn scroll"
                : u->browsing ? "t thinking\nany other key types\nPgUp/PgDn scroll"
                : u->len      ? "Enter send\nAlt+Enter new line\nPgUp/PgDn scroll"
                              : "Ctrl+D quit\nEnter send\nAlt+Enter new line\nEsc t thinking\nPgUp/PgDn scroll";
    size_t len;
    char *frame = view_frame(&u->v, width, height, &len);
    if (frame) term_wr(frame, len);
    free(frame);
    u->dirty = 0;
    u->drawn_at = now_ms();
}

// ---- the input box

static void set_input(ui *u, const char *text) {
    const size_t n = strlen(text);
    if (n + 1 > u->cap) {
        char *p = realloc(u->input, 2 * n + 64);
        if (!p) return;
        u->input = p;
        u->cap = 2 * n + 64;
    }
    memcpy(u->input, text, n + 1);
    u->len = u->cursor = n;
}

static void insert(ui *u, const char *s, size_t n) {
    if (u->len + n + 1 > u->cap) {
        size_t cap = 2 * (u->len + n) + 64;
        char *p = realloc(u->input, cap);
        if (!p) return;
        u->input = p;
        u->cap = cap;
    }
    memmove(u->input + u->cursor + n, u->input + u->cursor, u->len - u->cursor);
    memcpy(u->input + u->cursor, s, n);
    u->len += n;
    u->cursor += n;
    u->input[u->len] = 0;
    u->recall = -1;
}

static void insert_char(ui *u, uint32_t cp) {
    char s[4];
    size_t n = 0;
    if (cp < 0x80) {
        s[n++] = (char)cp;
    } else if (cp < 0x800) {
        s[n++] = (char)(0xc0 | cp >> 6);
        s[n++] = (char)(0x80 | (cp & 0x3f));
    } else if (cp < 0x10000) {
        s[n++] = (char)(0xe0 | cp >> 12);
        s[n++] = (char)(0x80 | (cp >> 6 & 0x3f));
        s[n++] = (char)(0x80 | (cp & 0x3f));
    } else {
        s[n++] = (char)(0xf0 | cp >> 18);
        s[n++] = (char)(0x80 | (cp >> 12 & 0x3f));
        s[n++] = (char)(0x80 | (cp >> 6 & 0x3f));
        s[n++] = (char)(0x80 | (cp & 0x3f));
    }
    insert(u, s, n);
}

static size_t before(const ui *u, size_t at) {
    if (at) at--;
    while (at && ((unsigned char)u->input[at] & 0xc0) == 0x80) at--;
    return at;
}

static size_t after(const ui *u, size_t at) {
    if (at < u->len) at++;
    while (at < u->len && ((unsigned char)u->input[at] & 0xc0) == 0x80) at++;
    return at;
}

static void erase(ui *u, size_t from, size_t to) {
    if (!u->len) return;
    memmove(u->input + from, u->input + to, u->len - to + 1);
    u->len -= to - from;
    u->cursor = from;
    u->recall = -1;
}

static size_t line_start(const ui *u, size_t at) {
    while (at && u->input[at - 1] != '\n') at--;
    return at;
}

static size_t line_end(const ui *u, size_t at) {
    while (at < u->len && u->input[at] != '\n') at++;
    return at;
}

// Up and Down: through the history while the box is empty or shows a part of it, else between the lines of the input.
static void up_down(ui *u, int up) {
    if (!u->len || u->recall >= 0) {
        long next = u->recall < 0 ? (up ? (long)u->n_history - 1 : -1) : u->recall + (up ? -1 : 1);
        if (up && next < 0) return;
        if (next >= (long)u->n_history) next = -1;
        set_input(u, next < 0 ? "" : u->history[next]);
        u->recall = next;
        return;
    }
    const size_t start = line_start(u, u->cursor), column = u->cursor - start;
    size_t to;
    if (up) {
        if (!start) return;
        to = line_start(u, start - 1);
    } else {
        to = line_end(u, u->cursor);
        if (to == u->len) return;
        to++;
    }
    const size_t end = line_end(u, to);
    u->cursor = to + column < end ? to + column : end;
    while (u->cursor > to && ((unsigned char)u->input[u->cursor] & 0xc0) == 0x80) u->cursor--;
}

static void remember(ui *u, const char *text) {
    char **h = realloc(u->history, (u->n_history + 1) * sizeof *h);
    if (!h) return;
    u->history = h;
    if ((h[u->n_history] = strdup(text))) u->n_history++;
}

static void toggle_thinking(ui *u) {
    int closed = 0;
    for (size_t i = 0; i < u->v.n; i++) closed |= u->v.e[i].kind == ENTRY_THOUGHT && !u->v.e[i].open;
    for (size_t i = 0; i < u->v.n; i++)
        if (u->v.e[i].kind == ENTRY_THOUGHT) u->v.e[i].open = closed;
}

// ---- keys

static void stop_reply(ui *u) {
    if (u->streaming) u->stop = 1;
}

static void send_message(ui *u);

static void key(ui *u, term_key_kind k, const term_key *tk) {
    u->dirty = 1;
    if (u->pasting) {  // everything between the paste marks is text
        if (k == TK_PASTE_END)
            u->pasting = 0;
        else if (k == TK_CHAR)
            insert_char(u, tk->cp);
        else if (k == TK_ENTER || (k == TK_NEWLINE && u->pasting == 1))
            insert(u, "\n", 1);
        u->pasting = u->pasting ? (k == TK_ENTER ? 2 : 1) : 0;  // 2: after a CR, whose LF is the same line end
        return;
    }
    if (u->browsing && k == TK_CHAR && tk->cp == 't') {
        toggle_thinking(u);
        return;
    }
    // browsing lasts while one scrolls; anything else goes back to typing
    if (k != TK_PGUP && k != TK_PGDN && k != TK_HOME && k != TK_END && k != TK_NONE) u->browsing = 0;
    const int page = u->v.pane_height > 2 ? u->v.pane_height - 1 : 1;
    switch (k) {
    case TK_CHAR: insert_char(u, tk->cp); break;
    case TK_PASTE_BEGIN: u->pasting = 1; break;
    case TK_NEWLINE: insert(u, "\n", 1); break;
    case TK_ENTER: send_message(u); break;
    case TK_BACKSPACE: erase(u, before(u, u->cursor), u->cursor); break;
    case TK_DELETE: erase(u, u->cursor, after(u, u->cursor)); break;
    case TK_KILL: erase(u, 0, u->len); break;
    case TK_LEFT: u->cursor = before(u, u->cursor); break;
    case TK_RIGHT: u->cursor = after(u, u->cursor); break;
    case TK_UP: up_down(u, 1); break;
    case TK_DOWN: up_down(u, 0); break;
    case TK_HOME:
        if (u->len)
            u->cursor = line_start(u, u->cursor);
        else
            view_scroll(&u->v, -1000000000L);
        break;
    case TK_END:
        if (u->len)
            u->cursor = line_end(u, u->cursor);
        else
            view_scroll(&u->v, 1000000000L);
        break;
    case TK_CTRL_HOME: view_scroll(&u->v, -1000000000L); break;
    case TK_CTRL_END: view_scroll(&u->v, 1000000000L); break;
    case TK_PGUP: view_scroll(&u->v, -page); break;
    case TK_PGDN: view_scroll(&u->v, page); break;
    case TK_CTRL_T: toggle_thinking(u); break;
    case TK_CTRL_C:
        if (u->streaming)
            stop_reply(u);
        else
            erase(u, 0, u->len);
        break;
    case TK_CTRL_D:  // as in a shell: leaves from an empty line, when nothing is running
        if (!u->len && !u->streaming)
            u->quit = 1;
        else
            erase(u, u->cursor, after(u, u->cursor));
        break;
    case TK_MOUSE:
        if (tk->mb == 64)
            view_scroll(&u->v, -WHEEL);
        else if (tk->mb == 65)
            view_scroll(&u->v, WHEEL);
        else if (!tk->mb && !tk->mrel) {
            const long i = view_entry_at(&u->v, tk->my);
            if (i >= 0 && u->v.e[i].kind == ENTRY_THOUGHT) u->v.e[i].open = !u->v.e[i].open;
        }
        break;
    default: break;
    }
}

// Takes what the terminal has sent, waiting at most wait_ms for it. -1 when the input is gone.
static int read_keys(ui *u, int wait_ms) {
    int got = term_pending() ? 1 : term_wait(wait_ms);
    if (got < 0) return -1;
    if (got && term_wait(0) < 0) return -1;
    while (term_pending() && !u->quit) {
        size_t queued;
        const unsigned char *head = term_queue(&queued);
        if (queued >= 2 && head[0] == 0x1b && head[1] == 't') {  // Alt+t: as Ctrl+T (nothing in a paste)
            term_discard(2);
            key(u, TK_CTRL_T, &(term_key){0});
            u->escape_at = 0;
            continue;
        }
        term_key tk;
        const term_key_kind k = term_key_decode(&tk);
        if (k == TK_MORE_ESC || k == TK_MORE_UTF8) {
            if (term_wait(0) > 0) continue;
            if (!u->escape_at) u->escape_at = now_ms();
            if (now_ms() - u->escape_at < ESC_MS) return 0;  // the rest may still come
            size_t n;
            const unsigned char *q = term_queue(&n);
            if (n == 1 && q[0] == 0x1b) {  // the Escape key
                u->browsing = !u->browsing;
                u->dirty = 1;
            }
            term_discard(term_partial_len());
        } else {
            key(u, k, &tk);
        }
        u->escape_at = 0;
    }
    return 0;
}

// Between two pieces of a reply, and while waiting for the server.
static int pump(void *user) {
    ui *u = user;
    if (read_keys(u, 0)) u->quit = u->stop = 1;
    if (term_int) {
        term_int = 0;
        u->stop = 1;
    }
    if (term_winch) {
        term_winch = 0;
        u->dirty = 1;
    }
    if (u->dirty && now_ms() - u->drawn_at >= FRAME_MS) draw(u);
    return u->stop;
}

// ---- the reply

static void on_reasoning(void *user, const char *text, size_t len) {
    ui *u = user;
    if (u->thought < 0 && view_add(&u->v, ENTRY_THOUGHT, "", 0)) u->thought = (long)u->v.n - 1;
    if (u->thought >= 0) {
        entry_append(&u->v.e[u->thought], text, len);
        u->v.e[u->thought].tokens++;
    }
    u->dirty = 1;
}

static void on_content(void *user, const char *text, size_t len) {
    ui *u = user;
    if (u->reply < 0 && view_add(&u->v, ENTRY_REPLY, "", 0)) u->reply = (long)u->v.n - 1;
    if (u->reply >= 0) entry_append(&u->v.e[u->reply], text, len);
    u->dirty = 1;
}

static void on_tool_call(void *user, int index, const char *id, const char *name, const char *arguments) {
    (void)index, (void)id, (void)arguments;
    if (!name) return;
    char line[200];
    snprintf(line, sizeof line, "The model asked for the tool %.80s. Nothing runs tools yet.", name);
    note(user, TONE_WARN, line);
}

// ---- what the header shows

// the JSON of one of the server's pages, or NULL; why gets the reason if the server cannot be reached
static yyjson_doc *ask(ui *u, const char *path, char *why, size_t n) {
    char *body = NULL;
    size_t len = 0;
    const int timeout = u->cfg->timeout_s < STATUS_TIMEOUT ? u->cfg->timeout_s : STATUS_TIMEOUT;
    const int status = agent_get(u->cfg->ep, u->cfg->api_key, path, timeout, &body, &len, why, n);
    yyjson_doc *d = status == 200 && body ? yyjson_read(body, len, 0) : NULL;
    free(body);
    return d;
}

static void refresh(ui *u) {
    char why[700] = "";
    yyjson_doc *d = ask(u, "/v1/sluice/status", why, sizeof why);
    yyjson_val *root = yyjson_doc_get_root(d), *context = yyjson_obj_get(root, "context"), *speed = yyjson_obj_get(root, "speed");
    yyjson_val *used = yyjson_obj_get(context, "used"), *limit = yyjson_obj_get(context, "limit");
    yyjson_val *last = yyjson_obj_get(speed, "generation_last");
    u->v.context_used = yyjson_is_int(used) ? yyjson_get_sint(used) : -1;
    u->v.context_limit = yyjson_is_int(limit) ? yyjson_get_sint(limit) : -1;
    u->v.speed = yyjson_is_num(last) ? yyjson_get_num(last) : -1;
    const settings *st = u->cfg->st;
    const char *level = st->v[PK_THINK].set && st->v[PK_THINK].num == 0 ? "off"
                        : st->v[PK_EFFORT].str ? st->v[PK_EFFORT].str
                                               : yyjson_get_str(yyjson_obj_get(yyjson_obj_get(root, "thinking"), "default"));
    snprintf(u->thinking, sizeof u->thinking, "%s", level ? level : "");
    u->v.thinking = *u->thinking ? u->thinking : NULL;
    yyjson_doc_free(d);
    u->dirty = 1;
}

static void greet(ui *u) {
    char why[700] = "";
    yyjson_doc *d = ask(u, "/v1/models", why, sizeof why);
    const char *id = yyjson_get_str(yyjson_obj_get(yyjson_arr_get(yyjson_obj_get(yyjson_doc_get_root(d), "data"), 0), "id"));
    if (id) {
        snprintf(u->model, sizeof u->model, "%s", id);
        u->v.model = u->model;
    }
    yyjson_doc_free(d);
    if (*why)
        note(u, TONE_ERR, why);
    else
        refresh(u);
}

// ---- a turn

static int keep(ui *u, const char *role, const char *content, size_t len) {
    if (u->n_talk == u->cap_talk) {
        size_t cap = u->cap_talk ? 2 * u->cap_talk : 16;
        chat_message *t = realloc(u->talk, cap * sizeof *t);
        if (!t) return -1;
        u->talk = t;
        u->cap_talk = cap;
    }
    char *copy = strndup(content, len);
    if (!copy) return -1;
    u->talk[u->n_talk++] = (chat_message){role, copy};
    return 0;
}

static void forget_last(ui *u) {
    if (u->n_talk) free((char *)u->talk[--u->n_talk].content);
}

static void send_message(ui *u) {
    if (u->streaming) return;  // the text stays in the box until the reply is over
    if (!u->len || strspn(u->input, " \t\n") == u->len) return;
    if (u->input[0] == '/' && !strchr(u->input, '\n')) {
        if (!strcmp(u->input, "/quit")) {
            u->quit = 1;
        } else if (!strncmp(u->input, "/theme", 6) && (!u->input[6] || u->input[6] == ' ')) {
            const char *name = u->input + 6 + strspn(u->input + 6, " ");
            if (theme_known(name))
                u->v.look = look_detect(name, u->cfg->ascii);
            else
                note(u, TONE_WARN, "/theme takes dark, light or auto");
        } else {
            note(u, TONE_WARN, "unknown command (/quit leaves, /theme changes the colours)");
        }
        set_input(u, "");
        return;
    }
    if (keep(u, "user", u->input, u->len)) return;
    remember(u, u->input);
    view_add(&u->v, ENTRY_USER, u->input, u->len);
    set_input(u, "");
    u->recall = -1;
    u->v.follow = 1;  // sending shows the end of the conversation

    char *body = agent_chat_json(u->cfg->st, u->cfg->model, u->talk, u->n_talk, u->cfg->max_tokens);
    if (!body) {
        note(u, TONE_ERR, "The message is not valid text, or memory is short.");
        forget_last(u);
        return;
    }
    u->streaming = 1;
    u->stop = 0;
    u->thought = u->reply = -1;
    draw(u);
    const agent_handlers h = {.user = u, .reasoning = on_reasoning, .content = on_content, .tool_call = on_tool_call, .stop = pump};
    agent_result res;
    agent_chat(u->cfg->ep, u->cfg->api_key, body, strlen(body), u->cfg->timeout_s, &h, &res);
    free(body);
    u->streaming = 0;
    u->stop = 0;

    // what the model said is part of the conversation; a turn without an answer is not
    const entry *r = u->reply >= 0 ? &u->v.e[u->reply] : NULL;
    if (!r || !r->len || keep(u, "assistant", r->text, r->len)) forget_last(u);
    if (res.status == AG_CANCELLED)
        note(u, TONE_WARN, "(stopped)");
    else if (res.status != AG_OK)
        note(u, TONE_ERR, res.error);
    else if (!strcmp(res.finish, "length"))
        note(u, TONE_WARN, "(cut at the token limit)");
    if (!u->quit) refresh(u);
}

// Takes the alternate screen. The way back must be armed before: a signal may come at any moment from here on.
static void enter_screen(void) {
    term_wr("\x1b[?1049h\x1b[2J", 12);
    if (getenv("SLUICE_TEST_AGENT_KILL_ON_ENTER")) raise(SIGTERM);  // for the test of just that
}

int ui_run(const ui_config *cfg) {
    ui u = {.cfg = cfg, .recall = -1, .thought = -1, .reply = -1};
    view_init(&u.v);
    u.v.project = agent_project();
    u.v.rules = cfg->rules;
    u.v.remote = cfg->ep->remote;
    u.v.rules_error = cfg->rules_error;
    u.v.look = look_detect(cfg->theme, cfg->ascii);
    if (cfg->rules_error) {
        char why[600];
        snprintf(why, sizeof why, "AGENTS.md: %s. Its allowlist is not used.", cfg->rules_error);
        note(&u, TONE_ERR, why);
    }

    term_init();
    const int slot = term_restore_register();
    // leave the alternate screen however the program ends: mouse reports off, cursor shown
    static const char leave[] = "\x1b[?2026l\x1b[?1000l\x1b[?1006l\x1b[0m\x1b[?25h\x1b[?1049l";
    term_restore_set(slot, leave, sizeof leave - 1);
    term_capture_stderr();
    term_raw_enter();
    term_restore_arm(slot);
    enter_screen();
    if (cfg->mouse) term_wr("\x1b[?1000h\x1b[?1006h", 16);

    draw(&u);
    greet(&u);
    while (!u.quit) {
        if (u.dirty) draw(&u);
        if (read_keys(&u, u.escape_at ? ESC_MS : 1000)) break;
        if (term_int) {
            term_int = 0;
            erase(&u, 0, u.len);
            u.dirty = 1;
        }
        if (term_winch) {
            term_winch = 0;
            u.dirty = 1;
        }
        term_stderr_trim();
    }
    term_restore();

    while (u.n_talk) forget_last(&u);
    free(u.talk);
    for (size_t i = 0; i < u.n_history; i++) free(u.history[i]);
    free(u.history);
    free(u.input);
    view_free(&u.v);
    return 0;
}
