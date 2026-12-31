// One thread: the keys are read between the pieces of a reply (the client asks at least every 100 ms whether to stop).
#include "ui.h"

#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include "client.h"
#include "compact.h"
#include "complete.h"
#include "history.h"
#include "paths.h"
#include "request.h"
#include "run.h"
#include "screen.h"
#include "session.h"
#include "status.h"
#include "term.h"
#include "toolrun.h"
#include "yyjson.h"

#define FRAME_MS 30       // between two frames of a streaming reply
#define ESC_MS 80         // a lone Escape is one that nothing follows
#define STATUS_TIMEOUT 2  // of the questions for the header
#define WHEEL 3
#define MAX_CALLS 64              // in one reply
#define MAX_ARGUMENTS (1u << 20)  // of one call, in bytes
#define MAX_NOTE 500              // of a reason typed for the model, in bytes
#define UNDO_MAX 100              // bounded input undo snapshots
#define KILL_MAX 16               // bounded kill-ring entries

typedef struct {
    char *text;
    size_t len, cursor;
} undo_snap;

typedef struct {
    char *text;
    size_t len, cap;
} textbuf;

typedef struct {
    const ui_config *cfg;
    view v;
    char *input;
    size_t len, cap, cursor;
    undo_snap undo_stack[UNDO_MAX];
    size_t n_undo;
    int undo_typing;  // coalesces consecutive non-whitespace typing into one undo step
    char *kill_ring[KILL_MAX];
    size_t n_kill;
    int last_was_kill;
    ac_list ac;       // inline autocomplete popup (/command or @file)
    int ac_dismissed; // Esc dismissed popup until next edit or cursor change
    input_history hist;
    int hist_said;  // the file of the input history cannot be written, and the user was told
    long asked;  // the entry of the card that asked for the call at hand, or -1
    long recall;  // the history entry in the box, or -1
    struct {      // Ctrl+R
        int on;
        char query[160];
        size_t len;
        long match;   // the entry in the box, or -1
        char *draft;  // what was in the box before
    } hs;
    session *sess;                 // the file of this conversation, or NULL
    size_t n_saved, seen_changes;  // messages of the conversation, and changes of the edit log, that are in the file
    long context;                  // the context of the model in tokens as its server lists it, or 0
    int offered;                   // /compact was offered and the conversation has not been made shorter since
    int compact_stuck;             // an automatic compaction failed: none is tried until a request goes through or a compaction succeeds
    int full_said;                 // the server's reason for a too long conversation has been shown since then
    size_t anchor_n;               // the first anchor_n messages were anchor_tokens by the server's usage; 0: none
    long long anchor_tokens;
    textbuf sum;                   // the summary that is arriving
    status_poll *poll;             // the server's status, asked for without waiting
    long long last_active_ms;      // of the last key or reply
    double speeds[STATUS_HISTORY]; // the speeds of the last answers as the server said them, oldest first
    size_t n_speeds;
    double last_speed_gen, last_speed_prompt, local_speed_live;
    long long last_cached_tokens, last_prompt_tokens, stream_first_ms, stream_chunks;
    char state_text[48], thinking_default[40];
    int drawer;                    // the status drawer is open
    int drag_down, drag_moved;
    char toast[96];
    long long toast_until_ms;
    long long quiet_ms;            // without a key or a reply for this long, the status is asked for less often
    int save_said;                 // the file cannot be written, and the user was told
    struct {
        char *path;
        char action[12];
        size_t added, removed;
        time_t when;
        int undone;
    } *old;  // the changes that earlier sessions made, as /changes shows them
    size_t n_old;
    chat_message *talk;
    size_t n_talk, cap_talk;
    chat_image *pending_images;
    size_t n_pending_images;
    char model[200], thinking[32];
    int streaming, stop, quit, browsing, pasting, dirty;
    long thought, reply;  // entries of the reply that is arriving, or -1
    char *tools;          // the declarations sent with every request
    struct {
        char *id, *name, *arguments;
        size_t len;
    } calls[MAX_CALLS];  // the tools the arriving reply asks for, by their index
    int asked_for;       // the calls it asks for beyond MAX_CALLS
    char extra[300];     // and their names
    int big;             // the number (from 1) of a call with too many arguments, or 0
    int over;            // no call of that reply runs
    edit_session *edits;
    tool_grants grants;
    char *undone;  // what the model is to be told before the next message, one note for each undo, by newlines
    // an approval card that waits
    struct {
        int open, noting, answered;
        ask_kind kind;
        tool_answer answer;
        long long shown_at;
        long card;     // its entry, or -1
        char *draft;   // what was in the input box before the reason was typed
    } gate;
    char *modal;  // the text of the viewer, or NULL
    int searching;  // the viewer takes the text to search for
    char find[120];
    struct {
        time_t when;
        char how[96];  // how it ended, and whether it was allowed or approved
        char *line;
    } *ran;  // the commands of this session
    size_t n_ran;
    char modal_title[400];
    main_term mt;
    int restore_slot;
    long long drawn_at, escape_at, spin_start_ms;
    char note_text[MAX_NOTE + 8];  // the reason typed for a no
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

// ---- the session file

static void session_lost(ui *u) {
    if (u->save_said) return;
    u->save_said = 1;
    note(u, TONE_ERR, "The session file cannot be written any more: this conversation is no longer saved.");
}

static void log_event(ui *u, const char *json) {
    if (u->sess && session_log(u->sess, json)) session_lost(u);
}

// the messages of the conversation that are not yet in the file, in order
static void save_pending(ui *u) {
    for (; u->n_saved < u->n_talk; u->n_saved++)
        if (u->sess && session_log_message(u->sess, &u->talk[u->n_saved])) session_lost(u);
}

typedef struct {
    yyjson_mut_doc *d;
    yyjson_mut_val *o;
} event;

static event ev_begin(const char *t) {
    event e = {.d = yyjson_mut_doc_new(NULL)};
    if (!e.d) return e;
    e.o = yyjson_mut_obj(e.d);
    yyjson_mut_doc_set_root(e.d, e.o);
    yyjson_mut_obj_add_str(e.d, e.o, "t", t);
    return e;
}

// at most `most` bytes of a text, cut at a character
static void ev_str(event *e, const char *key, const char *text, size_t most) {
    size_t n = strlen(text);
    if (n > most) {
        n = most;
        while (n && ((unsigned char)text[n] & 0xc0) == 0x80) n--;
    }
    if (e->d) yyjson_mut_obj_add_strncpy(e->d, e->o, key, text, n);
}

static void ev_end(ui *u, event *e) {
    char *line = e->d ? yyjson_mut_write(e->d, 0, NULL) : NULL;  // not written when the text is not UTF-8
    if (line) log_event(u, line);
    free(line);
    yyjson_mut_doc_free(e->d);
}

static void log_approval(ui *u, ask_kind kind, const char *target, tool_answer a) {
    static const char *const kinds[] = {"edit", "read", "undo", "command", "system", "elevated"};
    static const char *const answers[] = {"yes", "no", "cancelled", "folder", "without"};
    event e = ev_begin("approval");
    ev_str(&e, "kind", kinds[kind], 20);
    ev_str(&e, "target", target ? target : "", 2000);
    ev_str(&e, "answer", answers[a], 20);
    if (e.d) yyjson_mut_obj_add_sint(e.d, e.o, "time", (long long)time(NULL));
    ev_end(u, &e);
}

static void log_new_changes(ui *u) {
    const size_t n = u->edits ? edit_n_changes(u->edits) : 0;
    for (; u->seen_changes < n; u->seen_changes++) {
        const edit_change *c = edit_change_at(u->edits, u->seen_changes);
        event e = ev_begin("change");
        ev_str(&e, "path", c->path, 4000);
        ev_str(&e, "action", c->action, 20);
        if (e.d) {
            yyjson_mut_obj_add_sint(e.d, e.o, "added", (long long)c->added);
            yyjson_mut_obj_add_sint(e.d, e.o, "removed", (long long)c->removed);
            yyjson_mut_obj_add_sint(e.d, e.o, "time", (long long)c->when);
        }
        ev_end(u, &e);
    }
}

static void log_command(ui *u, time_t when, const char *how, const char *line) {
    event e = ev_begin("ran");
    ev_str(&e, "how", how, 200);
    ev_str(&e, "line", line, 4000);
    if (e.d) yyjson_mut_obj_add_sint(e.d, e.o, "time", (long long)when);
    ev_end(u, &e);
}

static void human_bytes(long long bytes, char *out, size_t n) {
    static const char *const unit[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double v = (double)bytes;
    int i = 0;
    while (v >= 1024 && i < 4) v /= 1024, i++;
    if (i == 0)
        snprintf(out, n, "%lld B", bytes);
    else
        snprintf(out, n, "%.1f %s", v, unit[i]);
}

static char *clean_text(const char *s) { return term_clean(s, strlen(s), 0, 0); }

static long context_limit(const ui *u);
static size_t context_used(const ui *u);

static void append_compact_note(const ui *u, long long used, long long limit, char *t, size_t cap, size_t *at) {
    const int compact_at = u->cfg->auto_compact_at > 0 ? u->cfg->auto_compact_at : u->cfg->compact_at;
    if (compact_at <= 0 || limit <= 0) return;
    const long long reserve = compact_reserve(limit, u->cfg->max_tokens);
    long long trigger = limit * compact_at / 100 - reserve;
    if (trigger < 1) trigger = 1;
    const long long left = trigger - used;
    char trig_b[24], left_b[24];
    compact_format_tokens((size_t)trigger, trig_b, sizeof trig_b);
    compact_format_tokens((size_t)(left > 0 ? left : 0), left_b, sizeof left_b);
    if (*at < cap)
        *at += (size_t)snprintf(t + *at, cap - *at, ", %scompact at %d%% (%s), %s",
                                u->cfg->auto_compact_at > 0 ? "auto-" : "", compact_at, trig_b,
                                left <= 0 ? "due next turn" : left_b);
    if (left > 0 && *at < cap) *at += (size_t)snprintf(t + *at, cap - *at, " left");
}

// The lines of the status drawer: what the server said, in words, and what it did not say left out.
static char *drawer_text(const ui *u) {
    const status_data *d = u->poll ? status_poll_data(u->poll) : NULL;
    const size_t cap = 4096;
    char *t = malloc(cap);
    if (!t) return NULL;
    size_t at = 0;
#define ADD(...) at += at < cap ? (size_t)snprintf(t + at, cap - at, __VA_ARGS__) : 0
    ADD("Status (Ctrl+K or Esc closes)\n");
    if (!d || (!d->answered && !d->unavailable)) {
        ADD("Waiting for the first answer of the server.\n");
    } else if (d->unavailable) {
        ADD("The server did not answer the last request for its status. It is asked again.\n");
    } else if (!d->extension) {
        ADD("This server does not offer the sluice status (/v1/sluice/status): the header shows only what its model list says.\n");
        if (u->model[0]) {
            char *m = clean_text(u->model);
            ADD("model     %.120s\n", m ? m : "");
            free(m);
        }
        const long lim = context_limit(u);
        if (lim > 0) {
            const long long used = (long long)context_used(u);
            ADD("context   %lld of %lld tokens (%lld%%", used, (long long)lim, used * 100 / lim);
            append_compact_note(u, used, lim, t, cap, &at);
            ADD(")\n");
        }
        if ((u->streaming && u->local_speed_live >= 0) || u->last_speed_gen >= 0 || u->last_speed_prompt >= 0) {
            ADD("speed    ");
            const char *sep = " ";
            if (u->streaming && u->local_speed_live >= 0) ADD("%snow %.1f", sep, u->local_speed_live), sep = ", ";
            if (u->last_speed_gen >= 0) ADD("%sdecode %.1f", sep, u->last_speed_gen), sep = ", ";
            if (u->last_speed_prompt >= 0) ADD("%sencode %.1f", sep, u->last_speed_prompt);
            ADD(" tok/s\n");
        }
        if (u->last_cached_tokens >= 0 && u->last_prompt_tokens > 0)
            ADD("cache     %lld of %lld prompt tokens cached (%lld%%)\n", u->last_cached_tokens, u->last_prompt_tokens,
                u->last_cached_tokens * 100 / u->last_prompt_tokens);
    } else {
        char *state = clean_text(d->state), *file = clean_text(d->model_file), *quant = clean_text(d->quantization);
        char *phase = clean_text(d->cache_phase), *reasons = clean_text(d->throttle_reasons);
        char a[32], b[32];
        if (*d->state) {
            ADD("state     %.40s", state ? state : "");
            if (d->queue_waiting >= 0) ADD(", queue %lld waiting", d->queue_waiting);
            ADD("\n");
        }
        if (*d->model_file) ADD("model     %.120s%s%.40s%s\n", file ? file : "", *d->quantization ? " (" : "", quant ? quant : "", *d->quantization ? ")" : "");
        if (d->ctx_used >= 0 && d->ctx_limit > 0) {
            ADD("context   %lld of %lld tokens (%lld%%", d->ctx_used, d->ctx_limit, d->ctx_used * 100 / d->ctx_limit);
            append_compact_note(u, d->ctx_used, d->ctx_limit, t, cap, &at);
            ADD(")\n");
        }
        if (d->speed_live >= 0 || d->speed_last >= 0 || d->speed_prompt >= 0) {
            ADD("speed    ");
            const char *sep = " ";
            if (d->speed_live >= 0) ADD("%snow %.1f", sep, d->speed_live), sep = ", ";
            if (d->speed_last >= 0) ADD("%slast %.1f", sep, d->speed_last), sep = ", ";
            if (d->speed_prompt >= 0) ADD("%sprompt %.1f", sep, d->speed_prompt);
            ADD(" tok/s\n");
        }
        if (u->n_speeds) {
            ADD("answers  ");
            for (size_t i = 0; i < u->n_speeds; i++) ADD("%s%.1f", i ? ", " : " ", u->speeds[i]);
            ADD(" tok/s, the oldest first\n");
        }
        if (d->cache_size >= 0 || d->hit_rate >= 0 || *d->cache_phase) {
            ADD("cache    ");
            const char *sep = " ";
            if (d->cache_size >= 0) {
                human_bytes(d->cache_size, a, sizeof a);
                ADD("%s%s", sep, a);
                if (d->cache_target >= 0) human_bytes(d->cache_target, b, sizeof b), ADD(" of %s", b);
                sep = ", ";
            }
            if (d->hit_rate >= 0) ADD("%shit %.1f%%", sep, d->hit_rate), sep = ", ";
            if (*d->cache_phase) ADD("%s%.30s", sep, phase ? phase : "");
            ADD("\n");
        }
        if (d->mem_available >= 0 || d->mem_limit >= 0) {
            ADD("memory   ");
            if (d->mem_available >= 0) human_bytes(d->mem_available, a, sizeof a), ADD(" %s available", a);
            if (d->mem_limit >= 0) human_bytes(d->mem_limit, b, sizeof b), ADD("%slimit %s", d->mem_available >= 0 ? ", " : " ", b);
            ADD("\n");
        }
        if (d->gpu_clock >= 0 || d->gpu_throttled >= 0) {
            ADD("gpu      ");
            if (d->gpu_clock >= 0) ADD(" %lld MHz", d->gpu_clock);
            if (d->gpu_throttled >= 0)
                ADD("%sthrottled %s%s%.40s%s", d->gpu_clock >= 0 ? ", " : " ", d->gpu_throttled ? "yes" : "no",
                    d->gpu_throttled && *d->throttle_reasons ? " (" : "", d->gpu_throttled && reasons ? reasons : "",
                    d->gpu_throttled && *d->throttle_reasons ? ")" : "");
            ADD("\n");
        }
        if (d->draft_max > 0 && d->drafted >= 0 && d->accepted >= 0)
            ADD("drafting %lld of %lld guesses right (up to %lld ahead)\n", d->accepted, d->drafted, d->draft_max);
        free(state), free(file), free(quant), free(phase), free(reasons);
    }
#undef ADD
    return t;
}

static const char leave_alt[] = "\x1b[?2026l\x1b[?1002l\x1b[?1000l\x1b[?1006l\x1b[0m\x1b[?25h\x1b[?1049l";
static const char leave_main[] = "\x1b[?2026l\x1b[?1002l\x1b[?1000l\x1b[?1006l\x1b[0m\x1b[?25h";

static void sync_telemetry(ui *u) {
    const long lim = context_limit(u);
    u->v.local_ctx_limit = lim > 0 ? lim : -1;
    u->v.local_ctx_used = lim > 0 ? (long long)context_used(u) : -1;
    u->v.compact_at = u->cfg->auto_compact_at > 0 ? u->cfg->auto_compact_at : u->cfg->compact_at;
    u->v.compact_auto = u->cfg->auto_compact_at > 0;
    u->v.compact_reserve = lim > 0 ? compact_reserve(lim, u->cfg->max_tokens) : 0;
    u->v.local_speed_gen = u->last_speed_gen;
    u->v.local_speed_live = u->streaming ? u->local_speed_live : -1;
    const status_data *sd = u->poll ? status_poll_data(u->poll) : NULL;
    u->v.speed_prompt = (sd && sd->extension && sd->speed_prompt >= 0) ? sd->speed_prompt : u->last_speed_prompt;
}

static void draw(ui *u) {
    sync_telemetry(u);
    int height = 24, width = 80;
    term_geometry(&height, &width);
    u->v.input = u->input ? u->input : "";
    u->v.cursor = u->cursor;
    // what the keys do now, the most needed first; "Ctrl+D quit" only where Ctrl+D does quit
    char viewer[200];
    snprintf(viewer, sizeof viewer, "%s%.120s%s", u->searching ? "search: " : u->v.modal_missed ? "not found: " : "",
             u->searching || u->v.modal_missed ? u->find : "",
             u->searching ? "\nEnter find\nEsc cancel" : u->v.modal_missed ? "\nq back\n/ search" : "q back\n/ search\nn next\nPgUp/PgDn scroll");
    const int unread = u->gate.open && u->v.watch >= 0 && !u->v.seen;
    char search[260];
    snprintf(search, sizeof search, "history search: %.160s%s\nEnter take it\nCtrl+R older\nEsc cancel", u->hs.query,
             u->hs.len && u->hs.match < 0 ? "  (no match)" : "");
    char footer[512];
    if (u->toast[0] && now_ms() >= u->toast_until_ms) u->toast[0] = 0;
    if (u->ac.kind != AC_NONE && u->ac.n)
        snprintf(footer, sizeof footer, "Tab accept\nEsc dismiss");
    else if (u->toast[0])
        snprintf(footer, sizeof footer, "%s", u->toast);
    else if (u->streaming)
        snprintf(footer, sizeof footer, "Ctrl+C stop");
    else if (u->len)
        snprintf(footer, sizeof footer, "Enter send\nAlt+Enter newline\nTab complete");
    else
        snprintf(footer, sizeof footer, "Ctrl+T think\n/copy\n/help");
    u->v.hint = u->hs.on ? search
                : u->modal && u->v.modal_plain ? viewer
                : unread && now_ms() - u->gate.shown_at >= u->cfg->approval_delay_ms
                    ? "Scroll up to read all of it\nCtrl+C stop"
                : u->gate.noting  ? "Enter send the note\nEsc back"
                : u->gate.open && now_ms() - u->gate.shown_at < u->cfg->approval_delay_ms
                    ? "Keys are ignored for a moment\nCtrl+C stop"
                : u->gate.open ? "Waiting for your answer\nCtrl+C stop"
                : u->browsing ? "t thinking\nany other key types"
                              : footer;
    ac_view_item ac_items[AC_MAX_ITEMS];
    if (!u->modal && !u->gate.open && !u->hs.on && u->ac.kind != AC_NONE && u->ac.n) {
        for (size_t i = 0; i < u->ac.n; i++) {
            ac_items[i].label = u->ac.items[i].label;
            ac_items[i].desc = u->ac.items[i].desc;
        }
        u->v.ac_items = ac_items;
        u->v.ac_n = u->ac.n;
        u->v.ac_sel = u->ac.sel;
    } else {
        u->v.ac_items = NULL;
        u->v.ac_n = 0;
        u->v.ac_sel = 0;
    }
    size_t len;
    const int seen = u->v.seen, missed = u->v.modal_missed;
    char spin[96] = "";
    if (u->streaming && u->reply < 0) {
        static const char *const braille[] = {"\u280b", "\u2819", "\u2839", "\u2838", "\u283c",
                                              "\u2834", "\u2826", "\u2827", "\u2807", "\u280f"};
        static const char *const ascii_sp[] = {"-", "\\", "|", "/"};
        const long long elapsed = u->spin_start_ms > 0 ? now_ms() - u->spin_start_ms : 0;
        const int idx = u->v.look.ascii ? (int)((elapsed / 100) % 4) : (int)((elapsed / 100) % 10);
        const char *sym = u->v.look.ascii ? ascii_sp[idx] : braille[idx];
        const double sec = elapsed > 0 ? (double)elapsed / 1000.0 : 0.0;
        if (u->thought >= 0)
            snprintf(spin, sizeof spin, "%s Thinking%s (%d token%s) %.1fs", sym, glyph(G_DOTS, u->v.look.ascii),
                     u->v.e[u->thought].tokens, u->v.e[u->thought].tokens == 1 ? "" : "s", sec);
        else
            snprintf(spin, sizeof spin, "%s Working%s %.1fs", sym, glyph(G_DOTS, u->v.look.ascii), sec);
        u->v.spinner = spin;
    } else {
        u->v.spinner = NULL;
    }
    u->v.placeholder = (!u->streaming && !u->gate.open && !u->hs.on && !u->len)
                           ? (u->v.look.ascii ? "Ask anything... (/help)" : "Ask anything\u2026 (/help)")
                           : NULL;
    if (u->cfg->main_screen) {
        const int alt_view = u->modal || u->drawer || !u->v.follow;
        if (alt_view) {
            if (!u->mt.in_modal) {
                term_restore_set(u->restore_slot, leave_alt, sizeof leave_alt - 1);
                term_wr("\x1b[?1049h\x1b[2J\x1b[H", 15);
                u->mt.in_modal = 1;
            }
            char *drawer = NULL;
            const char *saved_title = u->v.modal_title, *saved_text = u->v.modal_text, *saved_hint = u->v.hint;
            const int saved_plain = u->v.modal_plain;
            if (!u->modal && u->drawer) {
                drawer = drawer_text(u);
                u->v.modal_title = "Server status";
                u->v.modal_text = drawer ? drawer : "";
                u->v.modal_plain = 1;
                u->v.hint = "Ctrl+K back\nPgUp/PgDn scroll";
            }
            char *frame = view_frame(&u->v, width, height, &len);
            if (frame) term_wr(frame, len);
            free(frame);
            if (!u->modal && u->drawer) {
                u->v.modal_title = saved_title;
                u->v.modal_text = saved_text;
                u->v.modal_plain = saved_plain;
                u->v.hint = saved_hint;
                free(drawer);
            }
        } else {
            if (u->mt.in_modal) {
                term_wr("\x1b[?1049l", 8);
                term_restore_set(u->restore_slot, leave_main, sizeof leave_main - 1);
                u->mt.in_modal = 0;
                if (u->mt.prev_w != width || u->mt.prev_h != height) u->mt.force_full = 1;
            }
            rows curr = {0};
            int cur_row = 0, cur_col = 2, dock_row = 0;
            if (!view_main_lines(&u->v, width, height, &curr, &cur_row, &cur_col, &dock_row)) {
                char *frame = main_term_diff(&u->mt, &curr, width, height, cur_row, cur_col, dock_row, &len);
                if (frame) term_wr(frame, len);
                free(frame);
            }
            rows_free(&curr);
        }
    } else {
        char *drawer = u->drawer ? drawer_text(u) : NULL;
        u->v.drawer = drawer;
        char *frame = view_frame(&u->v, width, height, &len);
        u->v.drawer = NULL;
        free(drawer);
        if (frame) term_wr(frame, len);
        free(frame);
    }
    u->v.spinner = NULL;
    u->v.placeholder = NULL;
    u->v.ac_items = NULL;
    u->v.ac_n = 0;
    u->v.ac_sel = 0;
    u->dirty = seen != u->v.seen || missed != u->v.modal_missed;  // the hint then says something else
    u->drawn_at = now_ms();
    u->v.hint = NULL;  // it may point into this frame's buffer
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
    if (!u->len || from >= to) return;
    memmove(u->input + from, u->input + to, u->len - to + 1);
    u->len -= to - from;
    u->cursor = from;
    u->recall = -1;
}

// ---- undo stack (bounded, pi-inspired)

static void undo_free_all(ui *u) {
    for (size_t i = 0; i < u->n_undo; i++) free(u->undo_stack[i].text);
    u->n_undo = 0;
}

static void undo_push(ui *u) {
    const char *cur = u->input ? u->input : "";
    // Skip duplicate top snapshot.
    if (u->n_undo) {
        const undo_snap *top = &u->undo_stack[u->n_undo - 1];
        if (top->len == u->len && top->cursor == u->cursor && !memcmp(top->text, cur, u->len)) return;
    }
    char *copy = malloc(u->len + 1);
    if (!copy) return;
    memcpy(copy, cur, u->len);
    copy[u->len] = 0;
    if (u->n_undo >= UNDO_MAX) {
        free(u->undo_stack[0].text);
        memmove(u->undo_stack, u->undo_stack + 1, (UNDO_MAX - 1) * sizeof *u->undo_stack);
        u->n_undo--;
    }
    u->undo_stack[u->n_undo++] = (undo_snap){.text = copy, .len = u->len, .cursor = u->cursor};
}

static void undo_pop(ui *u) {
    if (!u->n_undo) return;
    undo_snap s = u->undo_stack[--u->n_undo];
    set_input(u, s.text ? s.text : "");
    u->cursor = s.cursor <= u->len ? s.cursor : u->len;
    u->recall = -1;
    u->undo_typing = 0;
    u->last_was_kill = 0;
    free(s.text);
}

// ---- kill ring (bounded, pi-inspired)

static void kill_free_all(ui *u) {
    for (size_t i = 0; i < u->n_kill; i++) free(u->kill_ring[i]);
    u->n_kill = 0;
}

static void kill_push(ui *u, const char *text, size_t n, int prepend, int accumulate) {
    if (!n) return;
    if (accumulate && u->last_was_kill && u->n_kill) {
        char *old = u->kill_ring[u->n_kill - 1];
        const size_t olen = strlen(old);
        char *merged = malloc(olen + n + 1);
        if (merged) {
            if (prepend) {
                memcpy(merged, text, n);
                memcpy(merged + n, old, olen + 1);
            } else {
                memcpy(merged, old, olen);
                memcpy(merged + olen, text, n);
                merged[olen + n] = 0;
            }
            free(old);
            u->kill_ring[u->n_kill - 1] = merged;
            u->last_was_kill = 1;
            return;
        }
    }
    char *copy = malloc(n + 1);
    if (!copy) return;
    memcpy(copy, text, n);
    copy[n] = 0;
    if (u->n_kill >= KILL_MAX) {
        free(u->kill_ring[0]);
        memmove(u->kill_ring, u->kill_ring + 1, (KILL_MAX - 1) * sizeof *u->kill_ring);
        u->n_kill--;
    }
    u->kill_ring[u->n_kill++] = copy;
    u->last_was_kill = 1;
}

static void kill_erase(ui *u, size_t from, size_t to, int prepend) {
    if (!u->input || from >= to || to > u->len) return;
    undo_push(u);
    u->undo_typing = 0;
    kill_push(u, u->input + from, to - from, prepend, 1);
    erase(u, from, to);
}

static void yank(ui *u) {
    if (!u->n_kill) return;
    const char *top = u->kill_ring[u->n_kill - 1];
    if (!top || !*top) return;
    undo_push(u);
    u->undo_typing = 0;
    u->last_was_kill = 0;
    insert(u, top, strlen(top));
}

// ---- word navigation (UTF-8 aware)

static int char_class(const char *s, size_t n) {
    if (!n) return 0;
    const unsigned char c = (unsigned char)s[0];
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') return 0; // whitespace
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c >= 0x80) return 1; // word
    return 2; // punctuation
}

static size_t word_left(const ui *u, size_t at) {
    if (!u->input || !at) return 0;
    while (at > 0) {
        const size_t p = before(u, at);
        if (char_class(u->input + p, at - p) != 0) break;
        at = p;
    }
    if (!at) return 0;
    const size_t p0 = before(u, at);
    const int cls = char_class(u->input + p0, at - p0);
    at = p0;
    while (at > 0) {
        const size_t p = before(u, at);
        if (char_class(u->input + p, at - p) != cls) break;
        at = p;
    }
    return at;
}

static size_t word_right(const ui *u, size_t at) {
    if (!u->input || at >= u->len) return u->len;
    while (at < u->len) {
        const size_t n = after(u, at);
        if (char_class(u->input + at, n - at) != 0) break;
        at = n;
    }
    if (at >= u->len) return u->len;
    const size_t n0 = after(u, at);
    const int cls = char_class(u->input + at, n0 - at);
    at = n0;
    while (at < u->len) {
        const size_t n = after(u, at);
        if (char_class(u->input + at, n - at) != cls) break;
        at = n;
    }
    return at;
}

// ---- inline autocomplete

static void ac_clear(ui *u) {
    u->ac.kind = AC_NONE;
    u->ac.n = 0;
    u->ac.sel = 0;
}

static void ac_update(ui *u) {
    if (u->ac_dismissed || u->gate.open || u->modal || u->hs.on || u->pasting) {
        ac_clear(u);
        return;
    }
    const size_t prev_sel = u->ac.sel;
    const ac_kind prev_kind = u->ac.kind;
    ac_compute_mode(&u->ac, u->input ? u->input : "", u->len, u->cursor, u->cfg->chat_mode ? NULL : agent_project(),
                    u->cfg->chat_mode);
    if (u->ac.kind == prev_kind && prev_sel < u->ac.n) u->ac.sel = prev_sel;
    else u->ac.sel = 0;
}

static void ac_accept(ui *u) {
    if (u->ac.kind == AC_NONE || !u->ac.n) return;
    const ac_entry *it = &u->ac.items[u->ac.sel < u->ac.n ? u->ac.sel : 0];
    undo_push(u);
    u->undo_typing = 0;
    u->last_was_kill = 0;
    erase(u, u->ac.start, u->ac.end);
    insert(u, it->value, strlen(it->value));
    u->ac_dismissed = 0;
    if (it->is_dir)
        ac_update(u);
    else
        ac_clear(u);
}

static int is_exact_slash_cmd(const char *s, size_t len, int chat_mode) {
    if (!len || s[0] != '/') return 0;
    const size_t w = strcspn(s, " ");
    size_t nc = 0;
    const slash_cmd *cmds = agent_slash_cmds_mode(&nc, chat_mode);
    for (size_t i = 0; i < nc; i++)
        if (strlen(cmds[i].name) == w && !strncmp(cmds[i].name, s, w)) return 1;
    return 0;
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
        long next = u->recall < 0 ? (up ? (long)u->hist.n - 1 : -1) : u->recall + (up ? -1 : 1);
        if (up && next < 0) return;
        if (next >= (long)u->hist.n) next = -1;
        set_input(u, next < 0 ? "" : u->hist.v[next]);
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
    if (history_add(&u->hist, text) && !u->hist_said) {
        u->hist_said = 1;
        note(u, TONE_WARN, "The input history cannot be saved in the state folder; it lasts until you quit.");
    }
}

// ---- Ctrl+R: a search through the earlier inputs, the newest first

static void search_show(ui *u) {
    set_input(u, u->hs.match >= 0 ? u->hist.v[u->hs.match] : u->hs.draft ? u->hs.draft : "");
}

static long search_find(const ui *u, long from) {
    if (!u->hs.len) return -1;
    for (long i = from; i >= 0; i--)
        if (strstr(u->hist.v[i], u->hs.query)) return i;
    return -1;
}

static void search_start(ui *u) {
    u->hs.on = 1;
    u->hs.len = 0;
    *u->hs.query = 0;
    u->hs.match = -1;
    free(u->hs.draft);
    u->hs.draft = strdup(u->input ? u->input : "");
}

// take: leave what was found in the box; else the box gets back what it had
static void search_end(ui *u, int take) {
    if (!take) set_input(u, u->hs.draft ? u->hs.draft : "");
    free(u->hs.draft);
    u->hs.draft = NULL;
    u->hs.on = 0;
    u->recall = -1;
    u->dirty = 1;
}

static void key(ui *u, term_key_kind k, const term_key *tk);

static void search_key(ui *u, term_key_kind k, const term_key *tk) {
    switch (k) {
    case TK_CHAR: {
        char b[8];
        const uint32_t cp = tk->cp;
        size_t n = cp < 0x80 ? (b[0] = (char)cp, 1)
                   : cp < 0x800 ? (b[0] = (char)(0xc0 | cp >> 6), b[1] = (char)(0x80 | (cp & 0x3f)), 2)
                   : cp < 0x10000 ? (b[0] = (char)(0xe0 | cp >> 12), b[1] = (char)(0x80 | ((cp >> 6) & 0x3f)), b[2] = (char)(0x80 | (cp & 0x3f)), 3)
                                  : (b[0] = (char)(0xf0 | cp >> 18), b[1] = (char)(0x80 | ((cp >> 12) & 0x3f)), b[2] = (char)(0x80 | ((cp >> 6) & 0x3f)), b[3] = (char)(0x80 | (cp & 0x3f)), 4);
        if (u->hs.len + n < sizeof u->hs.query) {
            memcpy(u->hs.query + u->hs.len, b, n);
            u->hs.query[u->hs.len += n] = 0;
        }
        u->hs.match = search_find(u, (long)u->hist.n - 1);
        search_show(u);
        break;
    }
    case TK_BACKSPACE:
        while (u->hs.len && ((unsigned char)u->hs.query[u->hs.len - 1] & 0xc0) == 0x80) u->hs.len--;
        if (u->hs.len) u->hs.len--;
        u->hs.query[u->hs.len] = 0;
        u->hs.match = search_find(u, (long)u->hist.n - 1);
        search_show(u);
        break;
    case TK_CTRL_R: {  // the next older one
        const long older = u->hs.match >= 0 ? search_find(u, u->hs.match - 1) : -1;
        if (older >= 0) u->hs.match = older;
        search_show(u);
        break;
    }
    case TK_ENTER: search_end(u, 1); break;
    case TK_CTRL_C: search_end(u, 0); break;
    default:  // any other key takes what was found and does its own work
        search_end(u, 1);
        key(u, k, tk);
        break;
    }
    u->dirty = 1;
}

static int folds(const entry *e) { return e->kind == ENTRY_THOUGHT || e->kind == ENTRY_TOOL; }

// all thoughts and cards: open if one is closed, else closed
static void toggle_thinking(ui *u) {
    int closed = 0;
    for (size_t i = 0; i < u->v.n; i++) closed |= folds(&u->v.e[i]) && !u->v.e[i].open;
    for (size_t i = 0; i < u->v.n; i++)
        if (folds(&u->v.e[i])) u->v.e[i].open = closed;
}

// the lowest card whose line is on the screen
static void toggle_card(ui *u) {
    for (int row = u->v.shown_n - 1; row >= 0; row--) {
        const long i = u->v.shown[row];
        if (i >= 0 && u->v.e[i].kind == ENTRY_TOOL) {
            u->v.e[i].open = !u->v.e[i].open;
            return;
        }
    }
}

// ---- keys

static void stop_reply(ui *u) {
    if (u->streaming) u->stop = 1;
}

static void send_message(ui *u);
static void turn(ui *u);
static void undo(ui *u);
static void send_notes(ui *u);
static void compact_now(ui *u);
static int compact_before_send(ui *u);
static int compact_after_cut(ui *u, const char *detail, int retried, int failed);
static long context_limit(const ui *u);
static void maybe_offer(ui *u);
static void status_tick(ui *u);
static char *drawer_text(const ui *u);

// ---- the viewer

static void close_modal(ui *u) {
    free(u->modal);
    u->modal = NULL;
    u->v.modal_text = u->v.modal_title = u->v.modal_find = NULL;
    u->v.modal_plain = u->v.modal_missed = u->v.modal_seek = 0;
    u->v.modal_hit = -1;
    u->searching = 0;
    *u->find = 0;
    u->dirty = 1;
}

static void open_modal(ui *u, const char *title, char *text) {  // text is taken over
    if (!text) return;
    close_modal(u);
    snprintf(u->modal_title, sizeof u->modal_title, "%s", title);
    u->modal = text;
    u->v.modal_text = text;
    u->v.modal_title = u->modal_title;
    u->v.modal_top = 0;
}

// the keys that move what is shown; 0 if k is none of them
static int scroll_key(ui *u, term_key_kind k, const term_key *tk) {
    const int page = u->v.pane_height > 2 ? u->v.pane_height - 1 : 1;
    long by = 0;
    if (k == TK_PGUP) by = -page;
    else if (k == TK_PGDN) by = page;
    else if (k == TK_HOME || k == TK_CTRL_HOME) by = -1000000000L;
    else if (k == TK_END || k == TK_CTRL_END) by = 1000000000L;
    else if (k == TK_UP) by = -1;
    else if (k == TK_DOWN) by = 1;
    else if (k == TK_MOUSE && (tk->mb == 64 || tk->mb == 65)) by = tk->mb == 64 ? -WHEEL : WHEEL;
    else return 0;
    if (u->modal || (u->cfg->main_screen && u->drawer))
        u->v.modal_top += by;
    else
        view_scroll(&u->v, by);
    return 1;
}

// what /changes and Ctrl+G show
static void show_changes(ui *u) {
    const size_t n = u->edits ? edit_n_changes(u->edits) : 0,
                 size = 120 + (n + u->n_old + u->grants.n) * (PATH_MAX + 120) + u->n_ran * 400;
    char *text = malloc(size);
    if (!text) return;
    size_t at = 0;
    if (!n && !u->n_old) at = (size_t)snprintf(text, size, "No file has been changed in this session.\n");
    for (size_t i = 0; i < u->n_old && at < size; i++) {  // of the sessions before the one that was resumed: no undo for them
        char when[16] = "";
        struct tm tm;
        if (localtime_r(&u->old[i].when, &tm)) strftime(when, sizeof when, "%H:%M:%S", &tm);
        at += (size_t)snprintf(text + at, size - at, " %-8s %s  +%zu -%zu  %s  (earlier session%s)\n",
                               !strcmp(u->old[i].action, "create") ? "created" : "edited", u->old[i].path, u->old[i].added,
                               u->old[i].removed, when, u->old[i].undone ? ", undone" : "");
    }
    for (size_t i = 0; i < n && at < size; i++) {
        const edit_change *c = edit_change_at(u->edits, i);
        char when[16] = "";
        struct tm tm;
        if (localtime_r(&c->when, &tm)) strftime(when, sizeof when, "%H:%M:%S", &tm);
        // a leading space keeps a name from being read as a diff line
        at += (size_t)snprintf(text + at, size - at, " %-8s %s  +%zu -%zu  %s%s\n",
                               !strcmp(c->action, "create") ? "created" : "edited", c->path, c->added, c->removed, when,
                               c->undone ? "  (undone)" : "");
    }
    for (size_t i = 0; i < u->grants.n && at < size; i++) {
        char when[16] = "";
        struct tm tm;
        if (localtime_r(&u->grants.g[i].when, &tm)) strftime(when, sizeof when, "%H:%M:%S", &tm);
        at += (size_t)snprintf(text + at, size - at, " %-8s %s/  hidden folder, read without asking  %s\n", "allowed",
                               u->grants.g[i].folder, when);
    }
    for (size_t i = 0; i < u->n_ran && at < size; i++) {
        char when[16] = "";
        struct tm tm;
        if (localtime_r(&u->ran[i].when, &tm)) strftime(when, sizeof when, "%H:%M:%S", &tm);
        at += (size_t)snprintf(text + at, size - at, " %s  %s  %.*s\n", when, u->ran[i].how,
                               (int)(strcspn(u->ran[i].line, "\n") < 240 ? strcspn(u->ran[i].line, "\n") : 240), u->ran[i].line);
    }
    open_modal(u, "Changes and commands of this session", text);
    u->v.modal_plain = 1;
}

// what /sessions shows: the sessions of this project, the newest last
static void show_sessions(ui *u) {
    session_info *v = NULL;
    size_t n = 0;
    if (session_list(agent_project(), &v, &n)) {
        note(u, TONE_ERR, "The folder of the sessions cannot be read.");
        return;
    }
    const size_t size = 200 + n * 400;
    char *text = malloc(size);
    if (!text) {
        session_list_free(v, n);
        return;
    }
    size_t at = 0;
    if (!n) at = (size_t)snprintf(text, size, "No session of this project has been saved yet.\n");
    for (size_t i = 0; i < n && at < size; i++) {
        char when[32] = "";
        struct tm tm;
        if (localtime_r(&v[i].when, &tm)) strftime(when, sizeof when, "%Y-%m-%d %H:%M", &tm);
        const int here = u->sess && !strcmp(v[i].id, session_id(u->sess));
        at += (size_t)snprintf(text + at, size - at, " %s %s  %s  %d turn%s  %s\n", here ? "*" : " ", v[i].id, when, v[i].turns,
                               v[i].turns == 1 ? "" : "s", v[i].first ? v[i].first : "(no prompt)");
    }
    at += (size_t)snprintf(text + at, size - at, "\n%s --resume ID goes on with one of them (* is this one).\n",
                           u->cfg->app_name && *u->cfg->app_name ? u->cfg->app_name : "sluice-agent");
    session_list_free(v, n);
    open_modal(u, "Sessions of this project", text);
    u->v.modal_plain = 1;
}

// the output of the lowest command card on the screen, else of the last one
static void show_output(ui *u) {
    long at = -1;
    for (int row = u->v.shown_n - 1; row >= 0 && at < 0; row--) {
        const long i = u->v.shown[row];
        if (i >= 0 && u->v.e[i].kind == ENTRY_TOOL && u->v.e[i].output) at = i;
    }
    for (long i = (long)u->v.n - 1; i >= 0 && at < 0; i--)
        if (u->v.e[i].kind == ENTRY_TOOL && u->v.e[i].output) at = i;
    if (at < 0) {
        note(u, TONE_WARN, "no command has been run in this session");
        return;
    }
    const entry *e = &u->v.e[at];
    open_modal(u, e->title ? e->title : "", strdup(e->text ? e->text : ""));
    u->v.modal_plain = 1;
}

static void handle_mouse(ui *u, const term_key *tk, int allow_fold) {
    if (tk->mb == 64 || tk->mb == 65) {
        u->v.sel_on = 0;
        u->drag_down = 0;
        const long by = tk->mb == 64 ? -WHEEL : WHEEL;
        if (u->modal || (u->cfg->main_screen && u->drawer)) {
            u->v.modal_top += by;
            if (u->v.modal_top < 0) u->v.modal_top = 0;
        } else {
            view_scroll(&u->v, by);
        }
        return;
    }
    if ((tk->mb & 35) == 0 && !tk->mrel) {
        u->drag_down = 1;
        u->drag_moved = 0;
        u->v.sel_on = 0;
        u->v.sel_r1 = u->v.sel_r2 = tk->my;
        u->v.sel_c1 = u->v.sel_c2 = tk->mx;
    } else if ((tk->mb & 32) && (tk->mb & 3) == 0 && !tk->mrel) {
        if (u->drag_down) {
            if (tk->my != u->v.sel_r1 || tk->mx != u->v.sel_c1) u->drag_moved = 1, u->v.sel_on = 1;
            u->v.sel_r2 = tk->my;
            u->v.sel_c2 = tk->mx;
        }
    } else if ((tk->mb & 3) == 0 && tk->mrel) {
        if (!u->drag_down) return;
        u->drag_down = 0;
        if (u->drag_moved && u->v.sel_on) {
            size_t tlen = 0;
            char *txt = view_copy_selection(&u->v, u->v.sel_r1, u->v.sel_c1, u->v.sel_r2, u->v.sel_c2, &tlen);
            if (txt && tlen) {
                char *seq = NULL;
                size_t seq_len = 0;
                if (!osc52_encode(txt, tlen, &seq, &seq_len) && seq) {
                    term_wr(seq, seq_len);
                    free(seq);
                    char via[32] = "";
                    if (agent_clipboard_copy(txt, tlen, via, sizeof via) == 0 && via[0])
                        snprintf(u->toast, sizeof u->toast, "copied %zu bytes (%s)", tlen, via);
                    else
                        snprintf(u->toast, sizeof u->toast, "copied %zu bytes (OSC 52 only — install wl-copy/xclip)", tlen);
                    u->toast_until_ms = now_ms() + 2500;
                }
            }
            free(txt);
            u->v.sel_on = 0;
        } else if (allow_fold) {
            const long i = view_entry_at(&u->v, tk->my);
            if (i >= 0 && folds(&u->v.e[i])) u->v.e[i].open = !u->v.e[i].open;
        }
    }
}

// the keys of the viewer that are not scrolling: q closes; in plain text / searches and n goes on
static void viewer_key(ui *u, term_key_kind k, const term_key *tk) {
    if (k == TK_MOUSE) {
        handle_mouse(u, tk, 0);
        return;
    }
    u->v.sel_on = 0;
    u->drag_down = 0;
    if (u->searching) {
        const size_t n = strlen(u->find);
        if (k == TK_CHAR && tk->cp >= 0x20 && tk->cp < 0x7f && n + 1 < sizeof u->find) {
            u->find[n] = (char)tk->cp;
            u->find[n + 1] = 0;
        } else if (k == TK_BACKSPACE && n) {
            u->find[n - 1] = 0;
        } else if (k == TK_ENTER) {
            u->searching = 0;
            u->v.modal_find = u->find;
            u->v.modal_seek = *u->find ? 1 : 0;
        }
        return;
    }
    if (k == TK_CHAR && (tk->cp | 0x20) == 'q') {
        close_modal(u);
    } else if (k == TK_CHAR && tk->cp == '/' && u->v.modal_plain) {
        u->searching = 1;
        *u->find = 0;
        u->v.modal_find = NULL;
        u->v.modal_missed = 0;
        u->v.modal_hit = -1;
    } else if (k == TK_CHAR && tk->cp == 'n' && u->v.modal_find) {
        u->v.modal_seek = 2;
    } else {
        scroll_key(u, k, tk);
    }
}

// ---- the keys of an approval card

static void answer(ui *u, tool_answer a) {
    u->gate.answer = a;
    u->gate.answered = 1;
    close_modal(u);
}

static void end_note(ui *u) {
    u->gate.noting = 0;
    set_input(u, u->gate.draft ? u->gate.draft : "");
    free(u->gate.draft);
    u->gate.draft = NULL;
}

// the reason for a no: one line in the input box
static void note_key(ui *u, term_key_kind k, const term_key *tk) {
    switch (k) {
    case TK_CHAR:
        if (u->len < MAX_NOTE) insert_char(u, tk->cp);
        break;
    case TK_TAB:
        if (u->pasting && u->len < MAX_NOTE) insert(u, " ", 1);
        break;
    case TK_BACKSPACE: erase(u, before(u, u->cursor), u->cursor); break;
    case TK_DELETE: erase(u, u->cursor, after(u, u->cursor)); break;
    case TK_CTRL_W:
    case TK_ALT_BACKSPACE: erase(u, word_left(u, u->cursor), u->cursor); break;
    case TK_ALT_D: erase(u, u->cursor, word_right(u, u->cursor)); break;
    case TK_KILL: erase(u, 0, u->cursor); break;
    case TK_LEFT: u->cursor = before(u, u->cursor); break;
    case TK_RIGHT: u->cursor = after(u, u->cursor); break;
    case TK_CTRL_LEFT:
    case TK_ALT_LEFT:
    case TK_ALT_B: u->cursor = word_left(u, u->cursor); break;
    case TK_CTRL_RIGHT:
    case TK_ALT_RIGHT:
    case TK_ALT_F: u->cursor = word_right(u, u->cursor); break;
    case TK_HOME:
    case TK_CTRL_A: u->cursor = 0; break;
    case TK_END:
    case TK_CTRL_E: u->cursor = u->len; break;
    case TK_ENTER:
        if (u->pasting) {  // a line end inside a paste
            insert(u, " ", 1);
            break;
        }
        snprintf(u->note_text, sizeof u->note_text, "%s", u->input ? u->input : "");
        end_note(u);
        answer(u, ANSWER_NO);
        break;
    case TK_NEWLINE:
        if (u->pasting) insert(u, " ", 1);
        break;
    case TK_PASTE_BEGIN: u->pasting = 1; break;
    case TK_PASTE_END: u->pasting = 0; break;
    default: break;
    }
}

static void gate_key(ui *u, term_key_kind k, const term_key *tk) {
    if (k == TK_CTRL_C) {  // always: it only stops
        if (u->gate.noting) end_note(u);
        u->stop = 1;
        answer(u, ANSWER_CANCELLED);
        return;
    }
    if (u->gate.noting) {
        note_key(u, k, tk);
        return;
    }
    if (scroll_key(u, k, tk)) return;
    // pasted text is never an answer
    if (k == TK_PASTE_BEGIN) u->pasting = 1;
    if (k == TK_PASTE_END) u->pasting = 0;
    if (u->pasting || k != TK_CHAR) return;
    if (now_ms() - u->gate.shown_at < u->cfg->approval_delay_ms) return;
    const uint32_t c = tk->cp | 0x20;  // either case
    if (u->modal) {
        if (c == 'q') close_modal(u);
        return;
    }
    // what cannot be seen as a whole is not approved
    if ((c == 'a' || c == 'w') && u->v.watch >= 0 && !u->v.seen) return;
    if (c == 'a') {
        answer(u, ANSWER_YES);
    } else if (c == 'w' && u->gate.kind == ASK_SYSTEM) {
        answer(u, ANSWER_WITHOUT);
    } else if (c == 'r') {
        answer(u, ANSWER_NO);
    } else if (c == 'f' && u->gate.kind == ASK_READ && u->gate.card >= 0 && u->v.e[u->gate.card].note &&
               *u->v.e[u->gate.card].note) {
        answer(u, ANSWER_FOLDER);
    } else if (c == 'n' && u->gate.kind != ASK_UNDO) {
        u->gate.draft = strdup(u->input ? u->input : "");
        set_input(u, "");
        u->gate.noting = 1;
    } else if (c == 'd' && u->gate.kind == ASK_EDIT && u->gate.card >= 0) {
        const entry *e = &u->v.e[u->gate.card];
        char title[400];
        snprintf(title, sizeof title, "%s", e->title ? e->title : "");
        open_modal(u, title, strdup(e->text ? e->text : ""));
    }
}

static void key(ui *u, term_key_kind k, const term_key *tk) {
    u->dirty = 1;
    u->last_active_ms = now_ms();
    if (k != TK_MOUSE) {
        u->v.sel_on = 0;
        u->drag_down = 0;
    }
    if (u->gate.open) {
        if (!u->gate.answered) gate_key(u, k, tk);
        return;
    }
    if (u->modal) {
        if (k == TK_CTRL_C) close_modal(u), stop_reply(u);
        else viewer_key(u, k, tk);
        return;
    }
    if (u->cfg->main_screen && u->drawer && !u->pasting && !u->hs.on && scroll_key(u, k, tk)) {
        if (u->v.modal_top < 0) u->v.modal_top = 0;
        return;
    }
    if (u->pasting) {  // everything between the paste marks is text (never runs commands or triggers keys)
        if (k == TK_PASTE_END) {
            u->pasting = 0;
            u->undo_typing = 0;
            u->last_was_kill = 0;
            ac_clear(u);
        } else if (k == TK_CHAR) {
            insert_char(u, tk->cp);
        } else if (k == TK_TAB) {
            insert(u, "\t", 1);
        } else if (k == TK_ENTER || (k == TK_NEWLINE && u->pasting == 1)) {
            insert(u, "\n", 1);
        }
        u->pasting = u->pasting ? (k == TK_ENTER ? 2 : 1) : 0;  // 2: after a CR, whose LF is the same line end
        return;
    }
    if (u->hs.on) {
        search_key(u, k, tk);
        return;
    }
    if (u->browsing && k == TK_CHAR && tk->cp == 't') {
        toggle_thinking(u);
        return;
    }
    // browsing lasts while one scrolls; anything else goes back to typing
    if (k != TK_PGUP && k != TK_PGDN && k != TK_HOME && k != TK_END && k != TK_NONE) u->browsing = 0;
    const int page = u->v.pane_height > 2 ? u->v.pane_height - 1 : 1;
    // Inline autocomplete popup navigation when active.
    if (u->ac.kind != AC_NONE && u->ac.n) {
        if (k == TK_TAB) {
            ac_accept(u);
            return;
        }
        if (k == TK_SHIFT_TAB || k == TK_UP) {
            u->ac.sel = u->ac.sel ? u->ac.sel - 1 : u->ac.n - 1;
            return;
        }
        if (k == TK_DOWN) {
            u->ac.sel = (u->ac.sel + 1) % u->ac.n;
            return;
        }
        if (k == TK_ENTER) {
            if (u->ac.kind == AC_FILE || (u->ac.kind == AC_SLASH && !is_exact_slash_cmd(u->input, u->len, u->cfg->chat_mode))) {
                ac_accept(u);
                return;
            }
            ac_clear(u);
            send_message(u);
            return;
        }
    }
    switch (k) {
    case TK_CHAR: {
        const int is_ws = tk->cp == ' ' || tk->cp == '\t';
        if (!u->undo_typing || is_ws) undo_push(u);
        u->undo_typing = !is_ws;
        u->last_was_kill = 0;
        u->ac_dismissed = 0;
        insert_char(u, tk->cp);
        ac_update(u);
        break;
    }
    case TK_TAB:
        u->ac_dismissed = 0;
        ac_update(u);
        if (u->ac.kind != AC_NONE && u->ac.n) ac_accept(u);
        break;
    case TK_PASTE_BEGIN:
        undo_push(u);
        u->undo_typing = 0;
        u->last_was_kill = 0;
        u->ac_dismissed = 0;
        ac_clear(u);
        u->pasting = 1;
        break;
    case TK_NEWLINE:
        undo_push(u);
        u->undo_typing = 0;
        u->last_was_kill = 0;
        u->ac_dismissed = 0;
        insert(u, "\n", 1);
        ac_update(u);
        break;
    case TK_ENTER:
        u->undo_typing = 0;
        u->last_was_kill = 0;
        ac_clear(u);
        if (u->len)
            send_message(u);
        else
            toggle_card(u);
        break;
    case TK_BACKSPACE:
        if (u->cursor > 0) {
            undo_push(u);
            u->undo_typing = 0;
            u->last_was_kill = 0;
            u->ac_dismissed = 0;
            erase(u, before(u, u->cursor), u->cursor);
            ac_update(u);
        }
        break;
    case TK_DELETE:
        if (u->cursor < u->len) {
            undo_push(u);
            u->undo_typing = 0;
            u->last_was_kill = 0;
            u->ac_dismissed = 0;
            erase(u, u->cursor, after(u, u->cursor));
            ac_update(u);
        }
        break;
    case TK_CTRL_W:
    case TK_ALT_BACKSPACE:
        kill_erase(u, word_left(u, u->cursor), u->cursor, 1);
        u->ac_dismissed = 0;
        ac_update(u);
        break;
    case TK_ALT_D:
        kill_erase(u, u->cursor, word_right(u, u->cursor), 0);
        u->ac_dismissed = 0;
        ac_update(u);
        break;
    case TK_KILL:
        kill_erase(u, 0, u->cursor, 1);
        u->ac_dismissed = 0;
        ac_update(u);
        break;
    case TK_CTRL_Y:
        yank(u);
        u->ac_dismissed = 0;
        ac_update(u);
        break;
    case TK_CTRL_Z:
        undo_pop(u);
        ac_clear(u);
        break;
    case TK_LEFT:
        u->undo_typing = 0;
        u->last_was_kill = 0;
        u->ac_dismissed = 0;
        u->cursor = before(u, u->cursor);
        ac_update(u);
        break;
    case TK_RIGHT:
        u->undo_typing = 0;
        u->last_was_kill = 0;
        u->ac_dismissed = 0;
        u->cursor = after(u, u->cursor);
        ac_update(u);
        break;
    case TK_CTRL_LEFT:
    case TK_ALT_LEFT:
    case TK_ALT_B:
        u->undo_typing = 0;
        u->last_was_kill = 0;
        u->ac_dismissed = 0;
        u->cursor = word_left(u, u->cursor);
        ac_update(u);
        break;
    case TK_CTRL_RIGHT:
    case TK_ALT_RIGHT:
    case TK_ALT_F:
        u->undo_typing = 0;
        u->last_was_kill = 0;
        u->ac_dismissed = 0;
        u->cursor = word_right(u, u->cursor);
        ac_update(u);
        break;
    case TK_UP:
        u->undo_typing = 0;
        u->last_was_kill = 0;
        up_down(u, 1);
        ac_clear(u);
        break;
    case TK_DOWN:
        u->undo_typing = 0;
        u->last_was_kill = 0;
        up_down(u, 0);
        ac_clear(u);
        break;
    case TK_CTRL_A:
        u->undo_typing = 0;
        u->last_was_kill = 0;
        u->cursor = line_start(u, u->cursor);
        ac_clear(u);
        break;
    case TK_CTRL_E:
        u->undo_typing = 0;
        u->last_was_kill = 0;
        u->cursor = line_end(u, u->cursor);
        ac_clear(u);
        break;
    case TK_HOME:
        u->undo_typing = 0;
        u->last_was_kill = 0;
        if (u->len)
            u->cursor = line_start(u, u->cursor);
        else
            view_scroll(&u->v, -1000000000L);
        ac_clear(u);
        break;
    case TK_END:
        u->undo_typing = 0;
        u->last_was_kill = 0;
        if (u->len)
            u->cursor = line_end(u, u->cursor);
        else
            view_scroll(&u->v, 1000000000L);
        ac_clear(u);
        break;
    case TK_CTRL_HOME: view_scroll(&u->v, -1000000000L); break;
    case TK_CTRL_END: view_scroll(&u->v, 1000000000L); break;
    case TK_PGUP: view_scroll(&u->v, -page); break;
    case TK_PGDN: view_scroll(&u->v, page); break;
    case TK_CTRL_T: toggle_thinking(u); break;
    case TK_CTRL_R:
        u->undo_typing = 0;
        u->last_was_kill = 0;
        ac_clear(u);
        search_start(u);
        break;
    case TK_CTRL_C:
        if (u->streaming) {
            stop_reply(u);
        } else if (u->len) {
            undo_push(u);
            u->undo_typing = 0;
            u->last_was_kill = 0;
            erase(u, 0, u->len);
            ac_clear(u);
            snprintf(u->toast, sizeof u->toast, "Press Ctrl-C again to exit");
            u->toast_until_ms = now_ms() + 1000;
        } else {
            u->quit = 1;
        }
        break;
    case TK_CTRL_D:  // as in a shell: leaves from an empty line, when nothing is running
        if (!u->len && !u->streaming)
            u->quit = 1;
        else if (u->cursor < u->len) {
            undo_push(u);
            u->undo_typing = 0;
            u->last_was_kill = 0;
            erase(u, u->cursor, after(u, u->cursor));
            ac_update(u);
        }
        break;
    case TK_MOUSE:
        handle_mouse(u, tk, 1);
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
        if (queued >= 2 && head[0] == 0x1b && head[1] == 't' && !u->pasting) {  // Alt+t: as Ctrl+T (never in a paste)
            term_discard(2);
            key(u, TK_CTRL_T, &(term_key){0});
            u->escape_at = 0;
            continue;
        }
        if (head[0] == 0x1f && !u->pasting) {  // Ctrl+_: undo edit in input box (like Ctrl+Z)
            term_discard(1);
            if (!u->gate.open && !u->modal && !u->hs.on) undo_pop(u), ac_clear(u), u->dirty = 1;
            continue;
        }
        if (head[0] == 0x0f && !u->pasting) {  // Ctrl+O: the output of a command
            term_discard(1);
            if (!u->cfg->chat_mode && !u->gate.open) show_output(u), u->dirty = 1;
            continue;
        }
        if (head[0] == 0x0b && !u->pasting) {  // Ctrl+K, which the decoder does not know: the status drawer (not Ctrl+S or Ctrl+Q: flow control)
            term_discard(1);
            if (!u->gate.open && !u->modal) {
                u->drawer = !u->drawer;
                if (u->drawer && u->cfg->main_screen) u->v.modal_top = 0;
            }
            u->last_active_ms = now_ms();
            u->dirty = 1;
            continue;
        }
        if (head[0] == 0x07 && !u->pasting) {  // Ctrl+G, which the decoder does not know: the changes
            term_discard(1);
            if (!u->cfg->chat_mode && !u->gate.open) show_changes(u), u->dirty = 1;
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
                if (u->gate.open) {
                    if (u->gate.noting)
                        end_note(u);
                    else
                        close_modal(u);
                } else if (u->hs.on) {
                    search_end(u, 0);
                } else if (u->drawer) {
                    u->drawer = 0;
                } else if (u->searching) {
                    u->searching = 0;
                } else if (u->modal) {
                    close_modal(u);
                } else if (u->ac.kind != AC_NONE && u->ac.n) {
                    u->ac_dismissed = 1;
                    ac_clear(u);
                } else {
                    u->browsing = !u->browsing;
                }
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
    status_tick(u);
    if (u->streaming && u->reply < 0 && now_ms() - u->drawn_at >= 100) u->dirty = 1;
    if (u->dirty && now_ms() - u->drawn_at >= FRAME_MS) draw(u);
    return u->stop;
}

// ---- the reply

static void note_stream_chunk(ui *u) {
    const long long now = now_ms();
    if (!u->stream_first_ms) u->stream_first_ms = now;
    u->stream_chunks++;
    if (u->stream_chunks >= 3 && now - u->stream_first_ms >= 250)
        u->local_speed_live = (double)u->stream_chunks * 1000.0 / (double)(now - u->stream_first_ms);
}

static void on_reasoning(void *user, const char *text, size_t len) {
    ui *u = user;
    note_stream_chunk(u);
    if (u->thought < 0 && view_add(&u->v, ENTRY_THOUGHT, "", 0)) u->thought = (long)u->v.n - 1;
    if (u->thought >= 0) {
        entry_append(&u->v.e[u->thought], text, len);
        u->v.e[u->thought].tokens++;
    }
    u->dirty = 1;
}

static void on_content(void *user, const char *text, size_t len) {
    ui *u = user;
    note_stream_chunk(u);
    if (u->reply < 0 && view_add(&u->v, ENTRY_REPLY, "", 0)) u->reply = (long)u->v.n - 1;
    if (u->reply >= 0) entry_append(&u->v.e[u->reply], text, len);
    u->dirty = 1;
}

static void on_tool_call(void *user, int index, const char *id, const char *name, const char *arguments) {
    ui *u = user;
    note_stream_chunk(u);
    if (index < 0) return;
    if (index >= MAX_CALLS) {
        u->over = 1;
        if (name) {
            u->asked_for++;
            const size_t at = strlen(u->extra);
            snprintf(u->extra + at, sizeof u->extra - at, "%s%.60s", at ? ", " : "", name);
        }
        return;
    }
    if (id && !u->calls[index].id) u->calls[index].id = strdup(id);
    if (name && !u->calls[index].name) u->calls[index].name = strdup(name);
    const size_t n = arguments ? strlen(arguments) : 0;
    if (!n) return;
    if (u->big == index + 1 || u->calls[index].len + n > MAX_ARGUMENTS) {
        if (!u->big) u->big = index + 1;
        u->over = 1;
        free(u->calls[index].arguments);  // not kept, and not sent back
        u->calls[index].arguments = NULL;
        u->calls[index].len = 0;
        return;
    }
    char *grown = realloc(u->calls[index].arguments, u->calls[index].len + n + 1);
    if (!grown) return;  // the arguments are then no JSON, and the call says so
    memcpy(grown + u->calls[index].len, arguments, n + 1);
    u->calls[index].arguments = grown;
    u->calls[index].len += n;
}

static void drop_calls(ui *u) {
    for (int i = 0; i < MAX_CALLS; i++) {
        free(u->calls[i].id);
        free(u->calls[i].name);
        free(u->calls[i].arguments);
    }
    memset(u->calls, 0, sizeof u->calls);
    u->over = u->big = u->asked_for = 0;
    *u->extra = 0;
}

// why no call of a reply over a limit runs
static void over_text(const ui *u, char *out, size_t size) {
    if (u->big)
        snprintf(out, size, "not run: call %d (%.60s) had over 1 MiB of arguments, so no call of this reply was run", u->big,
                 u->calls[u->big - 1].name ? u->calls[u->big - 1].name : "unnamed");
    else
        snprintf(out, size,
                 "not run: the reply asked for more than 64 tool calls (%d), so none was run. Beyond the 64th, and not listed "
                 "in the conversation: %s", MAX_CALLS + u->asked_for, u->extra);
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

// What the poller has, in the view: the header's items, the level of thinking, the list of speeds.
static void apply_status(ui *u) {
    if (!u->poll) return;
    const status_data *d = status_poll_data(u->poll);
    u->v.status_unavailable = d->unavailable;
    char *state = *d->state ? clean_text(d->state) : NULL;
    snprintf(u->state_text, sizeof u->state_text, "%s", state ? state : "");
    free(state);
    u->v.state = *u->state_text ? u->state_text : NULL;
    u->v.context_used = d->ctx_used;
    u->v.context_limit = d->ctx_limit;
    u->v.speed = d->speed_last;
    u->v.speed_live = d->speed_live;
    u->v.cache_hit = d->hit_rate;
    const settings *st = u->cfg->st;
    char *given = *d->thinking_default ? clean_text(d->thinking_default) : NULL;
    snprintf(u->thinking_default, sizeof u->thinking_default, "%s", given ? given : "");
    free(given);
    const char *level = st->v[PK_THINK].set && st->v[PK_THINK].num == 0 ? "off"
                        : st->v[PK_EFFORT].str ? st->v[PK_EFFORT].str
                                               : *u->thinking_default ? u->thinking_default : NULL;
    snprintf(u->thinking, sizeof u->thinking, "%.31s", level ? level : "");
    u->v.thinking = *u->thinking ? u->thinking : NULL;
    // the speed of each answer, once
    if (d->speed_last >= 0) {
        const double last = u->n_speeds ? u->speeds[u->n_speeds - 1] : -1;
        if (!u->n_speeds || (last > d->speed_last ? last - d->speed_last : d->speed_last - last) > 1e-9) {
            if (u->n_speeds == STATUS_HISTORY) {
                memmove(u->speeds, u->speeds + 1, (STATUS_HISTORY - 1) * sizeof *u->speeds);
                u->n_speeds--;
            }
            u->speeds[u->n_speeds++] = d->speed_last;
        }
    }
    u->dirty = 1;
}

// At the turn of the loop, and between the pieces of a reply: the request in flight moves on, and a new one is made when its time
// has come. A reply that is coming is asked about every second, the rest of the time every 5 seconds, after a minute without a key
// or a reply every 30. Never waits.
static void status_tick(ui *u) {
    if (!u->poll) return;
    const long long now = now_ms();
    const int gap = u->streaming ? STATUS_LIVE_MS : now - u->last_active_ms > u->quiet_ms ? STATUS_QUIET_MS : STATUS_IDLE_MS;
    if (status_poll_step(u->poll, now, gap)) apply_status(u);
}

// after a reply, the status is asked for as soon as the minimum gap allows
static void refresh(ui *u) {
    if (u->poll) status_poll_now(u->poll);
    u->last_active_ms = now_ms();
    u->dirty = 1;  // the end of a turn changes the hint
}

static int safe_model_query(const char *s) {
    if (!s || !*s) return 0;
    for (const char *p = s; *p; p++) {
        const unsigned char c = (unsigned char)*p;
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
              c == ':' || c == '/' || c == '-'))
            return 0;
    }
    return 1;
}

static void greet(ui *u) {
    char why[700] = "";
    yyjson_doc *d = ask(u, "/v1/models", why, sizeof why);
    yyjson_val *data = yyjson_obj_get(yyjson_doc_get_root(d), "data");
    yyjson_val *first = NULL;
    if (u->cfg->model && *u->cfg->model && yyjson_is_arr(data)) {
        size_t i, max;
        yyjson_val *it;
        yyjson_arr_foreach(data, i, max, it) {
            const char *mid = yyjson_get_str(yyjson_obj_get(it, "id"));
            if (mid && !strcmp(mid, u->cfg->model)) {
                first = it;
                break;
            }
        }
    }
    if (!first) first = yyjson_arr_get(data, 0);
    const char *id = yyjson_get_str(yyjson_obj_get(first, "id"));
    if (id) {
        snprintf(u->model, sizeof u->model, "%s", id);
        u->v.model = u->model;
    }
    // the context, for the offer of /compact, under the names that servers use: the first that is a whole number. It is believed
    // in a sane range; else it is ignored, with a note (unless --context-tokens is set, which wins anyway).
    yyjson_val *given = NULL;
    static const char *const sizes[] = {"context_length", "max_model_len", "max_context_length"};
    for (size_t i = 0; i < sizeof sizes / sizeof *sizes && !given; i++) {
        yyjson_val *v = yyjson_obj_get(first, sizes[i]);
        if (yyjson_is_int(v)) given = v;
    }
    if (!given) {
        yyjson_val *v = yyjson_obj_get(yyjson_obj_get(first, "meta"), "n_ctx");
        if (yyjson_is_int(v)) given = v;
    }
    if (given) {
        const long long tokens = yyjson_get_sint(given);
        if (compact_context_ok(tokens)) {
            u->context = (long)tokens;
        } else if (!u->cfg->context_tokens) {
            char line[300];
            if (yyjson_is_uint(given) && tokens < 0)
                snprintf(line, sizeof line, "The context in the model list cannot be used (%d to %d tokens): ignored.", COMPACT_CONTEXT_MIN, COMPACT_CONTEXT_MAX);
            else
                snprintf(line, sizeof line, "The context of %lld tokens in the model list cannot be used (%d to %d): ignored.", tokens, COMPACT_CONTEXT_MIN,
                         COMPACT_CONTEXT_MAX);
            note(u, TONE_WARN, line);
        }
    }
    // llama-server router/loaded entries report --ctx-size in status.args.
    if (!u->context && !u->cfg->context_tokens) {
        yyjson_val *args = yyjson_obj_get(yyjson_obj_get(first, "status"), "args");
        if (yyjson_is_arr(args)) {
            size_t n = yyjson_arr_size(args);
            for (size_t i = 0; i + 1 < n; i++) {
                const char *a = yyjson_get_str(yyjson_arr_get(args, i));
                if (!a || (strcmp(a, "--ctx-size") && strcmp(a, "-c"))) continue;
                const char *val = yyjson_get_str(yyjson_arr_get(args, i + 1));
                if (val && *val) {
                    char *end = NULL;
                    long long tokens = strtoll(val, &end, 10);
                    if (end && end != val && !*end && compact_context_ok(tokens)) {
                        u->context = (long)tokens;
                        break;
                    }
                }
            }
        }
    }
    const char *owned = yyjson_get_str(yyjson_obj_get(first, "owned_by"));
    const int is_llamacpp = owned && !strcmp(owned, "llamacpp");
    yyjson_doc_free(d);
    // Silent fallback to /props only when the server identifies as llama.cpp and /v1/models had no context size.
    if (!*why && !u->context && !u->cfg->context_tokens && is_llamacpp) {
        char ppath[256];
        char pwhy[128] = "";
        if (safe_model_query(u->model))
            snprintf(ppath, sizeof ppath, "/props?model=%s", u->model);
        else
            snprintf(ppath, sizeof ppath, "/props");
        yyjson_doc *pd = ask(u, ppath, pwhy, sizeof pwhy);
        if (pd) {
            yyjson_val *nctx = yyjson_obj_get(yyjson_obj_get(yyjson_doc_get_root(pd), "default_generation_settings"), "n_ctx");
            if (yyjson_is_int(nctx) && compact_context_ok(yyjson_get_sint(nctx))) u->context = (long)yyjson_get_sint(nctx);
            yyjson_doc_free(pd);
        }
    }
    if (*why)
        note(u, TONE_ERR, why);
    else
        refresh(u);
}

// ---- a turn

// ---- the conversation

static void message_free(chat_message *m) {
    for (size_t k = 0; k < m->n_calls; k++) free(m->calls[k].id), free(m->calls[k].name), free(m->calls[k].arguments);
    free(m->calls);
    for (size_t k = 0; k < m->n_images; k++) chat_image_free(&m->images[k]);
    free(m->images);
    free(m->content);
    free(m->reasoning);
    free(m->tool_call_id);
}

static void forget_last(ui *u) {
    if (!u->n_talk) return;
    message_free(&u->talk[--u->n_talk]);
    if (u->anchor_n > u->n_talk) u->anchor_n = 0;
    if (u->n_saved > u->n_talk) {  // it was in the file: the file says it is gone
        u->n_saved = u->n_talk;
        log_event(u, "{\"t\":\"pop\"}");
    }
}

// a new message with a copy of the content; NULL without memory
static chat_message *keep(ui *u, const char *role, const char *content, size_t len) {
    if (u->n_talk == u->cap_talk) {
        size_t cap = u->cap_talk ? 2 * u->cap_talk : 16;
        chat_message *t = realloc(u->talk, cap * sizeof *t);
        if (!t) return NULL;
        u->talk = t;
        u->cap_talk = cap;
    }
    char *copy = strndup(content, len);
    if (!copy) return NULL;
    u->talk[u->n_talk] = (chat_message){.role = role, .content = copy};
    return &u->talk[u->n_talk++];
}

// the reply that has arrived, with its thinking
static chat_message *keep_reply(ui *u) {
    const entry *r = u->reply >= 0 ? &u->v.e[u->reply] : NULL;
    chat_message *m = keep(u, "assistant", r && r->text ? r->text : "", r ? r->len : 0);
    const entry *t = u->thought >= 0 ? &u->v.e[u->thought] : NULL;
    if (m && t && t->len) m->reasoning = strndup(t->text, t->len);
    return m;
}

// ---- the tools of a reply

// Shows a card and waits for the answer. Nothing typed before the card appeared can answer it.
static tool_answer wait_answer(ui *u, long card, ask_kind kind) {
    const char *pause = getenv("SLUICE_TEST_AGENT_PAUSE_BEFORE_CARD_MS");  // for the test of just that
    if (pause) usleep((useconds_t)atoi(pause) * 1000);
    close_modal(u);
    u->gate.open = 1;
    u->gate.kind = kind;
    u->gate.card = card;
    u->gate.answered = u->gate.noting = 0;
    u->gate.answer = ANSWER_CANCELLED;
    u->browsing = u->pasting = 0;
    u->escape_at = 0;
    *u->note_text = 0;
    u->v.follow = 1;
    u->v.watch = kind == ASK_COMMAND || kind == ASK_SYSTEM ? card : -1;
    u->v.seen = 0;
    u->gate.shown_at = now_ms();
    draw(u);
    tcflush(STDIN_FILENO, TCIFLUSH);  // the keys not yet read,
    term_discard((size_t)-1);         // and those read but not yet taken
    u->gate.shown_at = now_ms();
    int hushed = u->cfg->approval_delay_ms > 0;
    while (!u->gate.answered && !u->quit && !u->stop) {
        if (read_keys(u, u->escape_at ? ESC_MS : 50)) u->quit = u->stop = 1;
        if (term_int) {
            term_int = 0;
            u->stop = 1;
        }
        if (term_winch) {
            term_winch = 0;
            u->dirty = 1;
        }
        if (hushed && now_ms() - u->gate.shown_at >= u->cfg->approval_delay_ms) hushed = 0, u->dirty = 1;
        if (u->dirty) draw(u);
    }
    if (u->gate.noting) end_note(u);
    close_modal(u);
    u->gate.open = 0;
    u->v.watch = -1;
    u->pasting = 0;
    u->dirty = 1;
    return u->gate.answered ? u->gate.answer : ANSWER_CANCELLED;
}

static tool_answer ask_user(void *user, const tool_question *q, char *reason, size_t n) {
    ui *u = user;
    const ask_kind kind = q->kind == QUESTION_EDIT      ? ASK_EDIT
                          : q->kind == QUESTION_READ    ? ASK_READ
                          : q->kind == QUESTION_COMMAND ? ASK_COMMAND
                                                        : ASK_SYSTEM;
    const char *second = kind == ASK_READ ? q->folder : q->why;
    // the second question about a call takes the place of the first card
    if (u->asked >= 0) {
        view_settle(&u->v.e[u->asked], "", NULL, 0, 0, 0, -1, "");
        entry *e = &u->v.e[u->asked];
        e->kind = ENTRY_ASK;
        e->ask = kind;
        free(e->title);
        free(e->note);
        e->title = strdup(q->path);
        e->note = strdup(second);
        entry_append(e, q->diff, strlen(q->diff));
    } else {
        if (!view_add_ask(&u->v, kind, q->path, second, q->diff, q->creates, q->hidden, (long)q->added, (long)q->removed))
            return ANSWER_CANCELLED;  // what cannot be shown is not approved
        u->asked = (long)u->v.n - 1;
    }
    u->v.e[u->asked].channels = (q->user_bus ? CHANNEL_USER : 0) | (q->system_bus ? CHANNEL_SYSTEM : 0);
    const tool_answer a = wait_answer(u, u->asked, kind);
    log_approval(u, kind, q->path, a);
    snprintf(reason, n, "%s", u->note_text);
    return a;
}

// the first line of a command, cut for a card
static void short_of(const char *line, char *out, size_t n) {
    size_t len = strcspn(line, "\n");
    const int cut = len > 160 || line[len];
    if (len > 160) {
        len = 160;
        while (len && ((unsigned char)line[len] & 0xc0) == 0x80) len--;
    }
    snprintf(out, n, "%.*s%s", (int)len, line, cut ? "..." : "");
}

static void command_runs(void *user, const char *line) {
    ui *u = user;
    char name[200], title[240];
    short_of(line, name, sizeof name);
    snprintf(title, sizeof title, "Running %s", name);
    if (u->asked >= 0)
        view_settle(&u->v.e[u->asked], title, NULL, 2, 0, 0, -1, "");
    else if (view_add_card(&u->v, title, NULL, 2, 0, 0, -1, "", 0))
        u->asked = (long)u->v.n - 1;
    u->v.follow = 1;
    draw(u);
}

static void remember_command(ui *u, const tool_outcome *o) {
    void *grown = realloc(u->ran, (u->n_ran + 1) * sizeof *u->ran);
    if (!grown) return;
    u->ran = grown;
    char end[40];
    if (o->cancelled)
        snprintf(end, sizeof end, "stopped");
    else if (o->timed_out)
        snprintf(end, sizeof end, "timed out");
    else if (o->exit_code < 0)
        snprintf(end, sizeof end, "signal %d", o->signal);
    else
        snprintf(end, sizeof end, "exit %d", o->exit_code);
    u->ran[u->n_ran].when = time(NULL);
    const char *opened = o->granted_user_bus && o->granted_system_bus ? ", user and system bus"
                         : o->granted_user_bus                          ? ", user bus"
                         : o->granted_system_bus                        ? ", system bus"
                                                                        : "";
    snprintf(u->ran[u->n_ran].how, sizeof u->ran[u->n_ran].how, "%s  %s%s", end, o->approved ? "approved" : "allowlisted", opened);
    if ((u->ran[u->n_ran].line = strdup(o->command))) {
        u->n_ran++;
        log_command(u, u->ran[u->n_ran - 1].when, u->ran[u->n_ran - 1].how, u->ran[u->n_ran - 1].line);
    }
}

// the card of a command: how it ended, how long it took, how much it wrote
static void command_card(ui *u, const tool_outcome *o) {
    char name[200], title[460], end[80];
    short_of(o->command, name, sizeof name);
    const char *dot = glyph(G_DOT, u->v.look.ascii);
    if (o->ran) {
        if (o->cancelled)
            snprintf(end, sizeof end, "stopped");
        else if (o->timed_out)
            snprintf(end, sizeof end, "time limit of %d s", u->cfg->command_seconds);
        else if (o->exit_code < 0)
            snprintf(end, sizeof end, "signal %d", o->signal);
        else
            snprintf(end, sizeof end, "exit %d", o->exit_code);
        snprintf(title, sizeof title, "Ran %s %s %s %s %.2f s %s %zu bytes", name, dot, end, dot, (double)o->ms / 1000, dot,
                 o->bytes);
        remember_command(u, o);
    } else {
        snprintf(title, sizeof title, "Not run: %s", name);
    }
    const char *shown = o->ran ? (o->details && *o->details ? o->details : "(no output)\n") : o->result ? o->result : "";
    const int failed = o->failed != 0;
    if (u->asked >= 0)
        view_settle(&u->v.e[u->asked], title, o->ran ? NULL : o->note, failed, 0, 0, -1, shown);
    else
        view_add_card(&u->v, title, o->ran ? NULL : o->note, failed, 0, 0, -1, shown, strlen(shown));
    const long at = u->asked >= 0 ? u->asked : (long)u->v.n - 1;
    if (at >= 0) u->v.e[at].output = o->ran;
    u->asked = -1;
    u->dirty = 1;
}

// the card of what was done: the approval card, if there was one, becomes it
static void add_card(ui *u, const tool_outcome *o) {
    if (o->elevated) {  // not a result to fold away: the command stays there to be copied
        view_add_ask(&u->v, ASK_ELEVATED, agent_project(), o->why, o->command, 0, 0, 0, 0);
        u->asked = -1;
        u->dirty = 1;
        return;
    }
    if (o->command) {
        command_card(u, o);
        return;
    }
    char title[460];
    if (o->wrote)
        snprintf(title, sizeof title, "%.300s (+%zu / -%zu lines %s /undo to revert)", o->title, o->added, o->removed,
                 glyph(G_DOT, u->v.look.ascii));
    else
        snprintf(title, sizeof title, "%s", o->title);
    const char *shown = o->details ? o->details : o->result ? o->result : "";
    if (u->asked >= 0)
        view_settle(&u->v.e[u->asked], title, o->note, o->failed, o->first, o->last, o->ms, shown);
    else
        view_add_card(&u->v, title, o->note, o->failed, o->first, o->last, o->ms, shown, strlen(shown));
    u->asked = -1;
    u->dirty = 1;
}

// ---- undo

// The model has seen its edit succeed: before the next message it learns that the edit is gone.
static void tell_of_undo(ui *u, const char *path, int removed) {
    const size_t had = u->undone ? strlen(u->undone) : 0, size = had + strlen(path) + 200;
    char *all = realloc(u->undone, size);
    if (!all) return;
    u->undone = all;
    snprintf(all + had, size - had, "[sluice-agent] The user undid a change: %s %s.\n", path,
             removed ? "was removed again (your edit had created it)" : "is back to its earlier content, without your edit");
}

// each note as a user message of its own
static void send_notes(ui *u) {
    for (const char *p = u->undone; p && *p;) {
        const size_t n = strcspn(p, "\n");
        keep(u, "user", p, n);
        p += n + (p[n] == '\n');
    }
    free(u->undone);
    u->undone = NULL;
}

static void undo(ui *u) {
    const edit_change *c = NULL;
    for (size_t i = u->edits ? edit_n_changes(u->edits) : 0; i-- > 0 && !c;)
        if (!edit_change_at(u->edits, i)->undone) c = edit_change_at(u->edits, i);
    if (!c) {
        note(u, TONE_WARN, "nothing to undo in this session");
        return;
    }
    char what[200], when[16] = "", path[PATH_MAX], err[700], title[PATH_MAX + 16];
    struct tm tm;
    if (localtime_r(&c->when, &tm)) strftime(when, sizeof when, "%H:%M:%S", &tm);
    snprintf(what, sizeof what, "%s at %s (+%zu -%zu lines)%s", !strcmp(c->action, "create") ? "created" : "edited", when,
             c->added, c->removed, !strcmp(c->action, "create") ? "; undoing removes the file" : "");
    snprintf(title, sizeof title, "%s", c->path);
    if (!view_add_ask(&u->v, ASK_UNDO, title, what, "", 0, 0, 0, 0)) return;
    const long card = (long)u->v.n - 1;
    u->stop = 0;
    const tool_answer a = wait_answer(u, card, ASK_UNDO);
    u->stop = 0;
    const int rc = a == ANSWER_YES ? edit_undo(u->edits, path, sizeof path, err, sizeof err) : 0;
    if (a == ANSWER_YES && !rc) {
        tell_of_undo(u, title, strstr(what, "removes the file") != NULL);
        event e = ev_begin("undone");
        ev_str(&e, "path", title, 4000);
        ev_end(u, &e);
    }
    char line[PATH_MAX + 32];
    snprintf(line, sizeof line, "%s %s", a != ANSWER_YES ? "Not undone:" : rc ? "Undo" : "Reverted", title);
    view_settle(&u->v.e[card], line, a == ANSWER_YES && *err ? err : NULL, a != ANSWER_YES || rc, 0, 0, -1, "");
    u->dirty = 1;
}

// Keeps the reply with its calls, runs them and keeps one result for each. refuse: why none is run, or NULL.
// 0, or -1 if that could not be kept whole (then nothing of the round stays).
static int run_calls(ui *u, const char *refuse) {
    const size_t start = u->n_talk;
    int n = 0;
    for (int i = 0; i < MAX_CALLS; i++) n += u->calls[i].name || u->calls[i].arguments || u->calls[i].id;
    chat_message *m = keep_reply(u);
    chat_call *calls = m ? calloc((size_t)n, sizeof *calls) : NULL;
    if (!calls) goto short_of_memory;
    m->calls = calls;
    for (int i = 0, k = 0; i < MAX_CALLS; i++) {
        if (!u->calls[i].name && !u->calls[i].arguments && !u->calls[i].id) continue;
        char id[48];
        snprintf(id, sizeof id, "call_%zu_%d", start, i);
        calls[k].id = strdup(u->calls[i].id && *u->calls[i].id ? u->calls[i].id : id);
        calls[k].name = strdup(u->calls[i].name && *u->calls[i].name ? u->calls[i].name : "unnamed");
        calls[k].arguments = strdup(u->calls[i].arguments ? u->calls[i].arguments : "");
        m->n_calls = (size_t)++k;
        if (!calls[k - 1].id || !calls[k - 1].name || !calls[k - 1].arguments) goto short_of_memory;
    }
    save_pending(u);  // the reply with its calls is in the file before the first of them runs
    for (int k = 0; k < n; k++) {
        const chat_call *call = &calls[k];  // m moves when messages are added, its calls do not
        tool_outcome o;
        u->asked = -1;
        const size_t grants = u->grants.n;
        if (refuse)
            tool_skip(call->name, call->arguments, refuse, &o);
        else if (pump(u))
            tool_skip(call->name, call->arguments, "cancelled by the user", &o);
        else {
            draw(u);
            const tool_env env = {.stop = pump, .ask = ask_user, .edits = u->edits, .grants = &u->grants, .user = u,
                                  .allow = u->cfg->allow, .command_seconds = u->cfg->command_seconds, .running = command_runs};
            tool_run(call->name, call->arguments, &env, &o);
        }
        add_card(u, &o);
        log_new_changes(u);
        if (u->grants.n > grants) {
            char line[PATH_MAX + 120];
            const char *gf = u->grants.g[u->grants.n - 1].folder;
            snprintf(line, sizeof line, "The %sfolder %s/ is read without asking until you quit (secret files stay closed).",
                     gf[0] == '/' ? "" : "hidden ", gf);
            note(u, TONE_WARN, line);
        }
        chat_message *r = o.result ? keep(u, "tool", o.result, strlen(o.result)) : NULL;
        if (r && o.n_images && o.images) {
            r->images = o.images;
            r->n_images = o.n_images;
            o.images = NULL;
            o.n_images = 0;
        }
        tool_outcome_free(&o);
        if (!r || !(r->tool_call_id = strdup(call->id))) goto short_of_memory;
        save_pending(u);
    }
    return 0;
short_of_memory:
    while (u->n_talk > start) forget_last(u);
    note(u, TONE_ERR, "Memory is short: the tool calls could not be kept.");
    return -1;
}

static void copy_command(ui *u, const char *arg) {
    while (*arg == ' ' || *arg == '\t') arg++;
    const char *src = NULL;
    size_t slen = 0;
    if (!*arg) {
        for (long i = (long)u->v.n - 1; i >= 0; i--) {
            if (u->v.e[i].kind == ENTRY_REPLY && u->v.e[i].text && u->v.e[i].len) {
                src = u->v.e[i].text;
                slen = u->v.e[i].len;
                break;
            }
        }
        if (!src) {
            note(u, TONE_WARN, "nothing to copy");
            return;
        }
    } else if (!strcmp(arg, "code")) {
        for (long i = (long)u->v.n - 1; i >= 0; i--) {
            if (u->v.e[i].kind == ENTRY_REPLY && u->v.e[i].text && u->v.e[i].len) {
                if (extract_last_code_block(u->v.e[i].text, u->v.e[i].len, &src, &slen)) break;
            }
        }
        if (!src) {
            note(u, TONE_WARN, "no code block to copy");
            return;
        }
    } else {
        char *end = NULL;
        const long idx = strtol(arg, &end, 10);
        if (!end || end == arg || *end || idx < 1 || (size_t)idx > u->v.n) {
            if (end && end != arg && !*end)
                note(u, TONE_WARN, "no such entry to copy (use /copy [N|code])");
            else
                note(u, TONE_WARN, "usage: /copy [N|code]");
            return;
        }
        const entry *e = &u->v.e[idx - 1];
        if (!e->text || !e->len) {
            note(u, TONE_WARN, "nothing to copy in that entry");
            return;
        }
        src = e->text;
        slen = e->len;
    }
    char *seq = NULL;
    size_t seq_len = 0;
    const int rc = osc52_encode(src, slen, &seq, &seq_len);
    if (rc == -1) {
        note(u, TONE_WARN, "nothing to copy");
        return;
    }
    if (rc == -2) {
        note(u, TONE_WARN, "too large to copy (limit 1 MiB)");
        return;
    }
    if (rc) {
        note(u, TONE_ERR, "out of memory while copying");
        return;
    }
    term_wr(seq, seq_len);
    free(seq);
    char via[32] = "";
    char msg[96];
    if (agent_clipboard_copy(src, slen, via, sizeof via) == 0 && via[0])
        snprintf(msg, sizeof msg, "copied %zu bytes (%s)", slen, via);
    else
        snprintf(msg, sizeof msg, "copied %zu bytes (OSC 52 only — install wl-copy/xclip)", slen);
    note(u, TONE_OK, msg);
}

static void show_help(ui *u) {
    char *text = agent_help_text_mode(u->cfg->chat_mode);
    if (!text) return;
    open_modal(u, "Help (q or Esc closes)", text);
    u->v.modal_plain = 1;
}

static void send_message(ui *u) {
    if (u->streaming) return;  // the text stays in the box until the reply is over
    if (!u->len || strspn(u->input, " \t\n") == u->len) return;
    if (u->input[0] == '/' && !strchr(u->input, '\n')) {
        if (!strcmp(u->input, "/quit")) {
            u->quit = 1;
        } else if (!strcmp(u->input, "/help")) {
            show_help(u);
        } else if (!strncmp(u->input, "/copy", 5) && (!u->input[5] || u->input[5] == ' ')) {
            copy_command(u, u->input + 5);
        } else if (!strncmp(u->input, "/theme", 6) && (!u->input[6] || u->input[6] == ' ')) {
            const char *name = u->input + 6 + strspn(u->input + 6, " ");
            if (theme_known(name)) {
                u->v.look = look_detect(name, u->cfg->ascii);
                u->v.look.transparent = 1;
            } else
                note(u, TONE_WARN, "/theme takes dark, light or auto");
        } else if (!strncmp(u->input, "/image", 6) && (!u->input[6] || u->input[6] == ' ')) {
            const char *arg = u->input + 6 + strspn(u->input + 6, " \t");
            if (!*arg) {
                note(u, TONE_WARN, "/image PATH attaches an image file to your next message");
            } else {
                char path_buf[4096], err_buf[512];
                size_t alen = strlen(arg);
                while (alen && (arg[alen - 1] == ' ' || arg[alen - 1] == '\t')) alen--;
                if (alen >= 2 && ((arg[0] == '"' && arg[alen - 1] == '"') || (arg[0] == '\'' && arg[alen - 1] == '\''))) {
                    arg++;
                    alen -= 2;
                }
                if (alen >= sizeof path_buf) alen = sizeof path_buf - 1;
                memcpy(path_buf, arg, alen);
                path_buf[alen] = 0;
                chat_image img = {0};
                if (agent_image_load_file(path_buf, &img, err_buf, sizeof err_buf) != 0) {
                    note(u, TONE_ERR, err_buf);
                } else {
                    chat_image *grown = realloc(u->pending_images, (u->n_pending_images + 1) * sizeof *grown);
                    if (!grown) {
                        chat_image_free(&img);
                        note(u, TONE_ERR, "memory is short");
                    } else {
                        u->pending_images = grown;
                        u->pending_images[u->n_pending_images++] = img;
                        char line[512];
                        snprintf(line, sizeof line, "attached image: %.350s (%zu pending for next message)", path_buf, u->n_pending_images);
                        note(u, TONE_OK, line);
                    }
                }
            }
        } else if (!u->cfg->chat_mode && !strcmp(u->input, "/output")) {
            show_output(u);
        } else if (!u->cfg->chat_mode && !strcmp(u->input, "/changes")) {
            show_changes(u);
        } else if (!strcmp(u->input, "/sessions")) {
            show_sessions(u);
        } else if (!strcmp(u->input, "/compact")) {
            set_input(u, "");
            compact_now(u);
            return;
        } else if (!u->cfg->chat_mode && !strcmp(u->input, "/undo")) {
            set_input(u, "");
            undo(u);
            return;
        } else {
            note(u, TONE_WARN,
                 u->cfg->chat_mode ? "unknown command (/help, /copy, /image, /sessions, /compact, /theme, /quit)"
                                   : "unknown command (/help, /copy, /image, /undo, /changes, /sessions, /compact, /output, /theme, /quit)");
        }
        set_input(u, "");
        return;
    }
    send_notes(u);
    chat_message *um = keep(u, "user", u->input, u->len);
    if (!um) return;
    if (u->n_pending_images) {
        um->images = u->pending_images;
        um->n_images = u->n_pending_images;
        u->pending_images = NULL;
        u->n_pending_images = 0;
    }
    save_pending(u);  // the notes about undone changes, and the message
    remember(u, u->input);
    if (um->n_images) {
        char marker[512];
        int mn = snprintf(marker, sizeof marker, "[attached %zu image%s] ", um->n_images, um->n_images == 1 ? "" : "s");
        size_t total = (mn > 0 ? (size_t)mn : 0) + u->len;
        char *shown = malloc(total + 1);
        if (shown) {
            if (mn > 0) memcpy(shown, marker, (size_t)mn);
            memcpy(shown + (mn > 0 ? (size_t)mn : 0), u->input, u->len + 1);
            view_add(&u->v, ENTRY_USER, shown, total);
            free(shown);
        } else {
            view_add(&u->v, ENTRY_USER, u->input, u->len);
        }
    } else {
        view_add(&u->v, ENTRY_USER, u->input, u->len);
    }
    set_input(u, "");
    u->recall = -1;
    u->v.follow = 1;  // sending shows the end of the conversation
    turn(u);
}

// The server refused the conversation as too long: its reason the first time, then one line; with it, what the user can do.
static void say_full(ui *u, const char *reason) {
    const char *todo = u->cfg->persona ? "Try /compact, a new session (quit and start again), --persona none to free room, or a server with a larger context."
                                       : "Try /compact, a new session (quit and start again), or a server with a larger context.";
    char line[900];
    if (!u->full_said) {
        note(u, TONE_ERR, reason);
        note(u, TONE_WARN, todo);
        u->full_said = 1;
        return;
    }
    snprintf(line, sizeof line, "Still too long for the server, so the message was not answered. %s", todo);
    note(u, TONE_ERR, line);
}

// The replies and tool calls that answer the last message.
static void turn(ui *u) {
    u->streaming = 1;
    u->stop = 0;
    u->spin_start_ms = now_ms();
    // retried: the one retry after a length stop is used. resend: this request is that retry. failed: no further automatic try
    int retried = 0, resend = 0, failed = 0;
    for (int rounds = 0;; rounds++) {
        if (!resend && !failed) {
            const int did = compact_before_send(u);
            if (did == 2) {
                if (!rounds) forget_last(u);
                break;
            }
            failed = did;
        }
        resend = 0;
        char *body = agent_chat_json(u->cfg->st, u->cfg->model, u->cfg->system, u->talk, u->n_talk, u->tools, u->cfg->max_tokens);
        if (!body) {
            note(u, TONE_ERR, "The message is not valid text, or memory is short.");
            if (!rounds) forget_last(u);
            break;
        }
        u->thought = u->reply = -1;
        u->stream_first_ms = 0;
        u->stream_chunks = 0;
        u->local_speed_live = -1;
        drop_calls(u);
        draw(u);
        const agent_handlers h = {.user = u, .reasoning = on_reasoning, .content = on_content, .tool_call = on_tool_call,
                                  .stop = pump};
        agent_result res;
        const size_t sent = u->n_talk;
        agent_chat(u->cfg->ep, u->cfg->api_key, body, strlen(body), u->cfg->timeout_s, &h, &res);
        free(body);
        if (res.speed_gen >= 0) u->last_speed_gen = res.speed_gen;
        if (res.speed_prompt >= 0) u->last_speed_prompt = res.speed_prompt;
        if (res.cached_tokens >= 0) u->last_cached_tokens = res.cached_tokens;
        if (res.prompt_tokens >= 0) u->last_prompt_tokens = res.prompt_tokens;
        const int counted = res.status == AG_OK && res.prompt_tokens >= 0 && res.completion_tokens >= 0 &&
                            res.prompt_tokens <= COMPACT_CONTEXT_MAX && res.completion_tokens <= COMPACT_CONTEXT_MAX;

        int asks = 0;
        for (int i = 0; i < MAX_CALLS; i++) asks |= u->calls[i].name || u->calls[i].arguments || u->calls[i].id;
        // calls are run only from a reply that came to its own end
        if (res.status == AG_OK && asks && (!strcmp(res.finish, "tool_calls") || !strcmp(res.finish, "stop"))) {
            char limit[600] = "";
            if (u->over) {
                over_text(u, limit, sizeof limit);
                note(u, TONE_ERR, u->big ? "A tool call of the reply has over 1 MiB of arguments: none is run."
                                         : "The reply asks for more than 64 tool calls: none is run.");
            }
            const int last = rounds >= u->cfg->tool_rounds;
            if (last)
                snprintf(limit, sizeof limit, "not run: the limit of %d tool rounds for one turn is reached", u->cfg->tool_rounds);
            if (counted) u->anchor_n = sent + 1, u->anchor_tokens = res.prompt_tokens + res.completion_tokens;
            if (run_calls(u, *limit ? limit : NULL)) break;
            if (last) {
                char line[200];
                snprintf(line, sizeof line, "Stopped at the limit of %d tool rounds for one turn. Send a message to go on.",
                         u->cfg->tool_rounds);
                note(u, TONE_WARN, line);
                break;
            }
            if (!u->stop) continue;
            note(u, TONE_WARN, "(stopped)");
            break;
        }

        const int by_limit = res.status == AG_OK && !strcmp(res.finish, "length") &&
                             compact_limit_cut(res.detail, u->cfg->max_tokens, res.prompt_tokens, res.completion_tokens, context_limit(u));
        if (by_limit && compact_after_cut(u, res.detail, retried, failed)) {  // the cut reply is not kept
            retried = resend = 1;
            rounds--;
            continue;
        }

        // what the model said is part of the conversation; a turn without an answer is not
        const int answered = u->reply >= 0 && u->v.e[u->reply].len && keep_reply(u);
        if (answered) save_pending(u);
        if (counted)
            u->anchor_n = answered ? sent + 1 : sent, u->anchor_tokens = res.prompt_tokens + (answered ? res.completion_tokens : 0);
        if (!answered && !rounds) forget_last(u);
        if (res.status == AG_OK) u->compact_stuck = u->full_said = 0;  // the conversation goes through
        if (res.status == AG_CANCELLED)
            note(u, TONE_WARN, "(stopped)");
        else if (res.status != AG_OK && res.context_full)
            say_full(u, res.error);
        else if (res.status != AG_OK)
            note(u, TONE_ERR, res.error);
        else if (!strcmp(res.finish, "length") && !by_limit)
            note(u, TONE_WARN, "(cut at the token limit)");
        break;
    }
    drop_calls(u);
    u->streaming = 0;
    u->stop = 0;
    u->local_speed_live = -1;
    if (!u->quit) {
        refresh(u);
        maybe_offer(u);
    }
}

// ---- /compact

static void sum_text(void *user, const char *text, size_t len) {
    textbuf *b = &((ui *)user)->sum;
    if (b->len + len + 1 > b->cap) {
        const size_t cap = 2 * (b->len + len) + 256;
        char *grown = realloc(b->text, cap);
        if (!grown) return;
        b->text = grown;
        b->cap = cap;
    }
    memcpy(b->text + b->len, text, len);
    b->text[b->len += len] = 0;
}

static void sum_thinking(void *user, const char *text, size_t len) { (void)user, (void)text, (void)len; }

static void sum_call(void *user, int index, const char *id, const char *name, const char *arguments) {
    (void)user, (void)index, (void)id, (void)name, (void)arguments;  // no tools are offered: a call that comes is not run
}

// The conversation becomes the summary, as a message of its own, and the messages from `cut` on. 0, or -1 without memory.
static int apply_compact(ui *u, const char *summary, size_t cut) {
    const size_t kept = u->n_talk - cut, size = strlen(COMPACT_HEAD) + strlen(summary) + 1;
    chat_message *fresh = malloc((kept + 1) * sizeof *fresh);
    char *text = malloc(size);
    if (!fresh || !text) {
        free(fresh);
        free(text);
        return -1;
    }
    snprintf(text, size, "%s%s", COMPACT_HEAD, summary);
    fresh[0] = (chat_message){.role = "user", .content = text};
    memcpy(fresh + 1, u->talk + cut, kept * sizeof *fresh);
    for (size_t i = 0; i < cut; i++) message_free(&u->talk[i]);
    free(u->talk);
    u->talk = fresh;
    u->n_talk = u->cap_talk = kept + 1;
    u->n_saved = u->n_talk;  // the file has all of it: the event of the compaction stands for the summary
    u->offered = 0;
    u->compact_stuck = u->full_said = 0;
    u->anchor_n = 0;  // the usage was of the conversation as it was
    return 0;
}

// the one-line record in the feed, which unfolds to the summary
static void compact_card(ui *u, int automatic, size_t turns, size_t before, size_t after, const char *summary) {
    char b[24], a[24], title[200];
    compact_format_tokens(before, b, sizeof b);
    compact_format_tokens(after, a, sizeof a);
    if (automatic)
        snprintf(title, sizeof title, "Conversation compacted: %s -> %s tokens (automatic, %zu turn%s)", b, a, turns, turns == 1 ? "" : "s");
    else
        snprintf(title, sizeof title, "Compacted %zu turn%s into a summary (%s -> %s tokens)", turns, turns == 1 ? "" : "s", b, a);
    view_add_card(&u->v, title, NULL, 0, 0, 0, -1, summary, strlen(summary));
    u->v.follow = 1;
    u->dirty = 1;
}

static void compact_failed(ui *u, int automatic, const char *why) {
    char line[700];
    snprintf(line, sizeof line, "%s failed: %.500s. The conversation is unchanged.", automatic ? "Automatic compaction" : "/compact", why);
    note(u, TONE_ERR, line);
}

// One request for the summary of the messages before `cut`, and the conversation made of it. 0, 1 if it failed (said on the screen,
// the conversation unchanged), 2 if the user stopped it. The request carries the tools as every request does: the system prompt and
// they stay the start of what the server holds (the first restore point, docs/dev/agent.md, "Compacting").
static int compact_run(ui *u, size_t cut, int automatic) {
    // one request: the older part of the conversation, and the instruction of the prompt file as the last message
    chat_message *older = calloc(cut + 1, sizeof *older);
    if (!older) {
        compact_failed(u, automatic, "memory is short");
        return 1;
    }
    memcpy(older, u->talk, cut * sizeof *older);  // only read
    older[cut] = (chat_message){.role = "user", .content = (char *)u->cfg->compact_instruction};
    char *body = agent_chat_json(u->cfg->st, u->cfg->model, u->cfg->system, older, cut + 1, u->tools, u->cfg->max_tokens);
    free(older);
    if (!body) {
        compact_failed(u, automatic, "the conversation is not valid text, or memory is short");
        return 1;
    }
    free(u->sum.text);
    u->sum = (textbuf){0};
    const int was_streaming = u->streaming;
    u->streaming = 1;
    u->stop = 0;
    u->spin_start_ms = now_ms();
    draw(u);
    const agent_handlers h = {.user = u, .reasoning = sum_thinking, .content = sum_text, .tool_call = sum_call, .stop = pump};
    agent_result res;
    agent_chat(u->cfg->ep, u->cfg->api_key, body, strlen(body), u->cfg->timeout_s, &h, &res);
    free(body);
    u->streaming = was_streaming;
    const int stopped = res.status == AG_CANCELLED || u->stop;
    u->stop = 0;

    const char *summary = u->sum.text ? u->sum.text : "";
    char why[500] = "";
    const size_t before = compact_estimate(u->talk, u->n_talk);
    size_t after = 0;
    if (stopped)
        snprintf(why, sizeof why, "stopped");
    else if (res.status != AG_OK)
        snprintf(why, sizeof why, "%.400s", res.error);
    else if (!strcmp(res.finish, "length"))
        snprintf(why, sizeof why, "the summary was cut at the token limit");
    else if (compact_summary_ok(summary, why, sizeof why))
        ;
    else if (!compact_shrinks(u->talk, u->n_talk, cut, summary))
        snprintf(why, sizeof why, "the summary would not make the conversation shorter");
    else
        after = compact_estimate_after(u->talk, u->n_talk, cut, summary);
    if (*why) {
        compact_failed(u, automatic, why);
        free(u->sum.text);
        u->sum = (textbuf){0};
        return stopped ? 2 : 1;
    }
    const size_t turns = compact_turns(u->talk, cut), kept = u->n_talk - cut;
    save_pending(u);
    event e = ev_begin("compact");
    ev_str(&e, "summary", summary, COMPACT_SUMMARY_MAX);
    if (e.d) {
        yyjson_mut_obj_add_sint(e.d, e.o, "kept", (long long)kept);
        yyjson_mut_obj_add_sint(e.d, e.o, "turns", (long long)turns);
        yyjson_mut_obj_add_sint(e.d, e.o, "before", (long long)before);
        yyjson_mut_obj_add_sint(e.d, e.o, "after", (long long)after);
        yyjson_mut_obj_add_bool(e.d, e.o, "auto", automatic);
    }
    ev_end(u, &e);
    const int short_of_memory = apply_compact(u, summary, cut);
    if (short_of_memory)
        compact_failed(u, automatic, "memory is short");
    else
        compact_card(u, automatic, turns, before, after, summary);
    free(u->sum.text);
    u->sum = (textbuf){0};
    return short_of_memory ? 1 : 0;
}

static void compact_now(ui *u) {
    if (u->streaming) return;
    const int keep = u->cfg->compact_keep;
    const size_t cut = compact_cut(u->talk, u->n_talk, keep);
    if (!cut) {
        char line[200];
        snprintf(line, sizeof line, "Nothing to compact: the conversation has no more than %d turn%s, and they stay as they are.", keep, keep == 1 ? "" : "s");
        note(u, TONE_WARN, line);
        return;
    }
    compact_run(u, cut, 0);
}

// ---- compaction by itself

static long context_limit(const ui *u) { return u->cfg->context_tokens ? u->cfg->context_tokens : u->context; }

// The tokens of the next request: the estimate, or more where the server's usage says so.
static size_t context_used(const ui *u) {
    size_t used = compact_estimate(u->talk, u->n_talk) + (u->cfg->system ? strlen(u->cfg->system) / 4 : 0) +
                  (u->tools ? strlen(u->tools) / 4 : 0);
    if (u->anchor_n && u->anchor_n <= u->n_talk) {
        const size_t known = (size_t)u->anchor_tokens + compact_estimate(u->talk + u->anchor_n, u->n_talk - u->anchor_n);
        if (known > used) used = known;
    }
    return used;
}

// Where an automatic compaction cuts: as /compact does; if that leaves nothing, only the turn in progress is kept. Always at the
// start of a turn, so no call of the turn in progress loses its result.
static size_t auto_cut(const ui *u) {
    const size_t cut = compact_cut(u->talk, u->n_talk, u->cfg->compact_keep);
    return cut ? cut : compact_cut(u->talk, u->n_talk, 1);
}

// Before a request: 0 nothing done or compacted, 1 it failed, 2 stopped.
static int compact_before_send(ui *u) {
    const long limit = context_limit(u);
    if (!u->cfg->auto_compact_at || limit <= 0) return 0;
    if (u->compact_stuck) return 1;  // it failed and nothing since could have changed that: the request is sent as it is
    if (!compact_over_share(context_used(u) + (size_t)compact_reserve(limit, u->cfg->max_tokens), limit, u->cfg->auto_compact_at)) return 0;
    const size_t cut = auto_cut(u);
    const int did = cut ? compact_run(u, cut, 1) : 0;
    if (did == 1) u->compact_stuck = 1;
    return did;
}

// The reply was cut by the context and is not asked for again: why, and what the user can do. head: the start of the line.
static void say_cut_stays(ui *u, const char *head, const char *reason, int can_compact) {
    char line[900];
    snprintf(line, sizeof line, "%s%s, so nothing is asked again. Try %sa new session,%s or a larger context.", head, reason,
             can_compact ? "/compact, " : "", u->cfg->persona ? " --persona none to free room," : "");
    note(u, TONE_WARN, line);
}

// The reply was cut by the context. 1: the conversation was compacted and the request is to be sent again; 0: not, and the user is
// told why. retried: this is already the second try. failed: a compaction of this turn has failed, so none is tried again.
static int compact_after_cut(ui *u, const char *detail, int retried, int failed) {
    char *why = *detail ? clean_text(detail) : NULL;
    char head[420];
    snprintf(head, sizeof head, "(cut at the context limit%s%.300s) ", why ? ": " : "", why ? why : "");
    free(why);
    if (!u->cfg->auto_compact_at) {
        char line[500];
        snprintf(line, sizeof line, "%s/compact makes the conversation shorter.", head);
        note(u, TONE_WARN, line);
        return 0;
    }
    const size_t cut = retried || failed ? 0 : auto_cut(u);
    if (!cut) {
        say_cut_stays(u, head,
                      retried  ? "It was cut again after compacting"
                      : failed ? "Compacting already failed in this turn"
                               : "There is nothing to compact: only this turn is in the conversation",
                      retried || failed);
        return 0;
    }
    char line[500];
    snprintf(line, sizeof line, "%sCompacting the conversation.", head);
    note(u, TONE_WARN, line);
    const int did = compact_run(u, cut, 1);
    if (!did) {
        note(u, TONE_WARN, "Compacted; asking again.");
        return 1;
    }
    if (did == 1) u->compact_stuck = 1;
    say_cut_stays(u, "", did == 2 ? "The compaction was stopped" : "The conversation could not be compacted", 1);
    return 0;
}

// The size of the conversation is a guess (four bytes to a token). Past the share of the context that is set, the user is told
// once; nothing is compacted without the user's command.
static void maybe_offer(ui *u) {
    const long limit = context_limit(u);
    if (u->offered || u->cfg->auto_compact_at || !u->cfg->compact_at || limit <= 0 || !compact_cut(u->talk, u->n_talk, u->cfg->compact_keep)) return;
    const size_t used = compact_estimate(u->talk, u->n_talk) + (u->cfg->system ? strlen(u->cfg->system) / 4 : 0) +
                        (u->tools ? strlen(u->tools) / 4 : 0);
    if (!compact_over_share(used, limit, u->cfg->compact_at)) return;
    char a[24], b[24], line[300];
    compact_format_tokens(used, a, sizeof a);
    compact_format_tokens((size_t)limit, b, sizeof b);
    snprintf(line, sizeof line, "About %s of %s tokens (%zu%%): /compact makes it shorter; nothing is compacted without you.", a, b,
             used * 100 / (size_t)limit);
    note(u, TONE_WARN, line);
    u->offered = 1;
}

// ---- a session taken up again

typedef struct {
    ui *u;
    struct {
        char id[64];
        long entry;
    } open[MAX_CALLS];  // the cards of calls that have no result yet
    size_t n_open;
} restoring;

static void restore_event(void *user, yyjson_val *e) {
    restoring *r = user;
    ui *u = r->u;
    const char *t = yyjson_get_str(yyjson_obj_get(e, "t"));
    if (!strcmp(t, "msg")) {
        const char *role = yyjson_get_str(yyjson_obj_get(e, "role")), *content = yyjson_get_str(yyjson_obj_get(e, "content"));
        const char *lit = !role ? NULL : !strcmp(role, "user") ? "user" : !strcmp(role, "assistant") ? "assistant" : !strcmp(role, "tool") ? "tool" : NULL;
        if (!lit) return;
        if (!content) content = "";
        chat_message *m = keep(u, lit, content, strlen(content));
        if (!m) return;
        const char *reasoning = yyjson_get_str(yyjson_obj_get(e, "reasoning")), *call_id = yyjson_get_str(yyjson_obj_get(e, "tool_call_id"));
        if (reasoning) m->reasoning = strdup(reasoning);
        if (call_id) m->tool_call_id = strdup(call_id);
        yyjson_val *calls = yyjson_obj_get(e, "tool_calls");
        const size_t n = yyjson_arr_size(calls);
        if (n && (m->calls = calloc(n, sizeof *m->calls))) {
            for (size_t i = 0; i < n; i++) {
                yyjson_val *c = yyjson_arr_get(calls, i);
                const char *id = yyjson_get_str(yyjson_obj_get(c, "id")), *name = yyjson_get_str(yyjson_obj_get(c, "name")),
                           *arguments = yyjson_get_str(yyjson_obj_get(c, "arguments"));
                m->calls[i].id = strdup(id ? id : "");
                m->calls[i].name = strdup(name ? name : "");
                m->calls[i].arguments = strdup(arguments ? arguments : "");
                m->n_calls = i + 1;
            }
        }
        // the screen
        if (!strcmp(lit, "user")) {
            if (strncmp(content, "[sluice-agent]", 14)) view_add(&u->v, ENTRY_USER, content, strlen(content));
        } else if (!strcmp(lit, "assistant")) {
            entry *th = reasoning && *reasoning ? view_add(&u->v, ENTRY_THOUGHT, reasoning, strlen(reasoning)) : NULL;
            if (th) th->tokens = (int)(strlen(reasoning) / 4) + 1;
            if (*content) view_add(&u->v, ENTRY_REPLY, content, strlen(content));
            for (size_t i = 0; i < m->n_calls && r->n_open < MAX_CALLS; i++) {
                char args[160], title[260];
                short_of(m->calls[i].arguments, args, sizeof args);
                snprintf(title, sizeof title, "%.60s %s", m->calls[i].name, args);
                if (view_add_card(&u->v, title, NULL, 0, 0, 0, -1, "", 0)) {
                    snprintf(r->open[r->n_open].id, sizeof r->open[0].id, "%s", m->calls[i].id);
                    r->open[r->n_open++].entry = (long)u->v.n - 1;
                }
            }
        } else if (call_id) {
            for (size_t i = 0; i < r->n_open; i++) {
                if (strcmp(r->open[i].id, call_id)) continue;
                entry *card = &u->v.e[r->open[i].entry];
                char *title = strdup(card->title ? card->title : "");
                if (title) view_settle(card, title, NULL, !strncmp(content, "error: ", 7), 0, 0, -1, content);
                free(title);
                r->open[i] = r->open[--r->n_open];
                break;
            }
        }
    } else if (!strcmp(t, "compact")) {  // the conversation up to here was made shorter
        const char *summary = yyjson_get_str(yyjson_obj_get(e, "summary"));
        const long long kept = yyjson_get_sint(yyjson_obj_get(e, "kept"));
        if (summary && kept >= 0 && (size_t)kept <= u->n_talk && !apply_compact(u, summary, u->n_talk - (size_t)kept))
            compact_card(u, yyjson_get_bool(yyjson_obj_get(e, "auto")), (size_t)yyjson_get_sint(yyjson_obj_get(e, "turns")), (size_t)yyjson_get_sint(yyjson_obj_get(e, "before")),
                         (size_t)yyjson_get_sint(yyjson_obj_get(e, "after")), summary);
    } else if (!strcmp(t, "pop")) {
        if (u->n_talk) message_free(&u->talk[--u->n_talk]);
    } else if (!strcmp(t, "ran")) {
        void *grown = realloc(u->ran, (u->n_ran + 1) * sizeof *u->ran);
        const char *how = yyjson_get_str(yyjson_obj_get(e, "how")), *line = yyjson_get_str(yyjson_obj_get(e, "line"));
        if (!grown) return;
        u->ran = grown;
        u->ran[u->n_ran].when = (time_t)yyjson_get_sint(yyjson_obj_get(e, "time"));
        snprintf(u->ran[u->n_ran].how, sizeof u->ran[u->n_ran].how, "%s", how ? how : "");
        if ((u->ran[u->n_ran].line = strdup(line ? line : ""))) u->n_ran++;
    } else if (!strcmp(t, "change")) {
        void *grown = realloc(u->old, (u->n_old + 1) * sizeof *u->old);
        const char *path = yyjson_get_str(yyjson_obj_get(e, "path")), *action = yyjson_get_str(yyjson_obj_get(e, "action"));
        if (!grown || !path) return;
        u->old = grown;
        memset(&u->old[u->n_old], 0, sizeof *u->old);
        snprintf(u->old[u->n_old].action, sizeof u->old[0].action, "%s", action ? action : "edit");
        u->old[u->n_old].added = (size_t)yyjson_get_sint(yyjson_obj_get(e, "added"));
        u->old[u->n_old].removed = (size_t)yyjson_get_sint(yyjson_obj_get(e, "removed"));
        u->old[u->n_old].when = (time_t)yyjson_get_sint(yyjson_obj_get(e, "time"));
        if ((u->old[u->n_old].path = strdup(path))) u->n_old++;
    } else if (!strcmp(t, "undone")) {
        const char *path = yyjson_get_str(yyjson_obj_get(e, "path"));
        for (size_t i = u->n_old; path && i-- > 0;)
            if (!u->old[i].undone && !strcmp(u->old[i].path, path)) {
                u->old[i].undone = 1;
                break;
            }
    }
}

// A reply that asked for calls, and a crash before their results: each call without one gets an answer that says so, so that the
// conversation is whole again.
static void close_calls(ui *u) {
    size_t at = u->n_talk;
    while (at-- > 0) {
        if (!strcmp(u->talk[at].role, "tool")) continue;
        if (strcmp(u->talk[at].role, "assistant") || !u->talk[at].n_calls) return;  // the calls (if any) were answered
        break;
    }
    if (at >= u->n_talk) return;
    const size_t asked = u->talk[at].n_calls;
    for (size_t i = 0; i < asked; i++) {
        const char *id = u->talk[at].calls[i].id;
        int answered = 0;
        for (size_t j = at + 1; j < u->n_talk; j++) answered |= u->talk[j].tool_call_id && !strcmp(u->talk[j].tool_call_id, id);
        if (answered) continue;
        static const char says[] = "error: the session was interrupted before this call finished: it was not run, or its result was lost";
        chat_message *m = keep(u, "tool", says, sizeof says - 1);
        if (m) m->tool_call_id = strdup(id);
    }
}

static void restore(ui *u, const char *id) {
    restoring r = {.u = u};
    char err[400] = "";
    const int n = session_replay(id, agent_project(), restore_event, &r, err, sizeof err);
    if (n < 0) {
        note(u, TONE_ERR, err);
        return;
    }
    if (session_replay_skipped()) {
        char said[300];
        snprintf(said, sizeof said, "Session file %.60s.jsonl: %d line%s could not be read (a crash can cut the last one); skipped.", id,
                 session_replay_skipped(), session_replay_skipped() == 1 ? "" : "s");
        note(u, TONE_WARN, said);
    }
    u->n_saved = u->n_talk;  // all of that is in the file
    close_calls(u);
    char line[400];
    snprintf(line, sizeof line, "Resumed session %s: %zu messages. Earlier changes can't be undone with /undo.", id, u->n_talk);
    note(u, TONE_WARN, line);
    if (u->n_talk && !strcmp(u->talk[u->n_talk - 1].role, "user"))
        note(u, TONE_WARN, "The last message had no answer: it is still part of the conversation.");
    u->v.follow = 1;
}

// Takes the screen (alternate screen by default, main screen with --main-screen).
static void enter_screen(int main_screen) {
    if (!main_screen) term_wr("\x1b[?1049h\x1b[2J", 12);
    if (getenv("SLUICE_TEST_AGENT_KILL_ON_ENTER")) raise(SIGTERM);  // for the test of just that
}

int ui_run(const ui_config *cfg) {
    ui u = {.cfg = cfg,
            .recall = -1,
            .thought = -1,
            .reply = -1,
            .asked = -1,
            .last_speed_gen = -1,
            .last_speed_prompt = -1,
            .local_speed_live = -1,
            .last_cached_tokens = -1,
            .last_prompt_tokens = -1};
    view_init(&u.v);
    main_term_init(&u.mt);
    u.v.rules = cfg->chat_mode ? -1 : cfg->rules;
    u.v.chat_mode = cfg->chat_mode;
    u.v.app_name = cfg->app_name;
    u.v.name = cfg->chat_mode ? "sluice" : cfg->persona ? "Gideon" : "Agent";
    u.v.remote = cfg->ep->remote;
    u.v.rules_error = cfg->chat_mode ? NULL : cfg->rules_error;
    u.v.look = look_detect(cfg->theme, cfg->ascii);
    u.v.look.transparent = 1;
    if (!cfg->chat_mode && cfg->rules_error) {
        char why[600];
        snprintf(why, sizeof why, "AGENTS.md: %s. Its allowlist is not used.", cfg->rules_error);
        note(&u, TONE_ERR, why);
    }

    if (cfg->prompt_note) note(&u, TONE_WARN, cfg->prompt_note);
    for (size_t k = 0; k < cfg->n_images; k++) {
        chat_image img = {0};
        char err_buf[512];
        if (agent_image_load_file(cfg->images[k], &img, err_buf, sizeof err_buf) != 0) {
            note(&u, TONE_ERR, err_buf);
        } else {
            chat_image *grown = realloc(u.pending_images, (u.n_pending_images + 1) * sizeof *grown);
            if (!grown) {
                chat_image_free(&img);
                note(&u, TONE_ERR, "memory is short");
            } else {
                u.pending_images = grown;
                u.pending_images[u.n_pending_images++] = img;
                char line[512];
                snprintf(line, sizeof line, "attached image: %.350s (%zu pending for next message)", cfg->images[k], u.n_pending_images);
                note(&u, TONE_OK, line);
            }
        }
    }

    if (!cfg->chat_mode) {
        if (!(u.tools = agent_tools_json())) note(&u, TONE_ERR, "Memory is short: no tools are offered.");

        char why[700] = "";
        if (!(u.edits = edit_session_open(agent_project(), why, sizeof why))) note(&u, TONE_ERR, why);
        u.v.project = agent_project();  // only now: opening the session sets the project again, and frees the old name

        if ((u.v.net_off = run_network_off())) note(&u, TONE_WARN, "Commands run with " NET_OFF ".");
        u.v.home_read = run_home_listed();
        if (*u.v.home_read) {  // also for the commands that get no card
            char line[2200];
            snprintf(line, sizeof line, "Commands can read in your home: %s", u.v.home_read);
            note(&u, TONE_WARN, line);
        }
    }

    u.sess = cfg->session;
    u.poll = status_poll_new(cfg->ep, cfg->api_key);
    u.last_active_ms = now_ms();
    u.quiet_ms = 60000;
    if (getenv("SLUICE_TEST_AGENT_QUIET_MS") && atol(getenv("SLUICE_TEST_AGENT_QUIET_MS")) > 0) u.quiet_ms = atol(getenv("SLUICE_TEST_AGENT_QUIET_MS"));  // for the tests
    apply_status(&u);
    history_open(&u.hist, agent_project());
    if (cfg->session_error) {
        char line[700];
        snprintf(line, sizeof line, "Session not saved: %s", cfg->session_error);
        note(&u, TONE_WARN, line);
    }
    if (cfg->resume_id) restore(&u, cfg->resume_id);
    save_pending(&u);  // what the restore added (the answers to calls that had none)

    term_init();
    const int slot = term_restore_register();
    u.restore_slot = slot;
    if (cfg->main_screen)
        term_restore_set(slot, leave_main, sizeof leave_main - 1);
    else
        term_restore_set(slot, leave_alt, sizeof leave_alt - 1);
    term_capture_stderr();
    term_raw_enter();
    term_restore_arm(slot);
    enter_screen(cfg->main_screen);
    if (cfg->mouse) term_wr("\x1b[?1000h\x1b[?1002h\x1b[?1006h", 24);

    draw(&u);
    greet(&u);
    while (!u.quit) {
        if (u.dirty) draw(&u);
        if (read_keys(&u, u.escape_at ? ESC_MS : status_poll_busy(u.poll) ? 100 : 1000)) break;
        status_tick(&u);
        if (term_int) {
            term_int = 0;
            if (u.len) {
                undo_push(&u);
                u.undo_typing = 0;
                u.last_was_kill = 0;
                erase(&u, 0, u.len);
                ac_clear(&u);
                snprintf(u.toast, sizeof u.toast, "Press Ctrl-C again to exit");
                u.toast_until_ms = now_ms() + 1000;
            } else {
                u.quit = 1;
            }
            u.dirty = 1;
        }
        if (term_winch) {
            term_winch = 0;
            u.dirty = 1;
        }
        term_stderr_trim();
    }
    if (cfg->main_screen) {
        if (u.mt.in_modal) {
            term_wr("\x1b[?1049l", 8);
            u.mt.in_modal = 0;
        }
        size_t leave_len = 0;
        char *leave_seq = main_term_leave(&u.mt, &leave_len);
        if (leave_seq) term_wr(leave_seq, leave_len);
        free(leave_seq);
    }
    term_restore();

    for (size_t i = 0; i < u.n_pending_images; i++) chat_image_free(&u.pending_images[i]);
    free(u.pending_images);
    while (u.n_talk) message_free(&u.talk[--u.n_talk]);  // the file keeps all of it
    session_close(u.sess);
    for (size_t i = 0; i < u.n_old; i++) free(u.old[i].path);
    free(u.old);
    free(u.hs.draft);
    free(u.sum.text);
    status_poll_free(u.poll);
    history_free(&u.hist);
    free(u.tools);
    free(u.undone);
    for (size_t i = 0; i < u.n_ran; i++) free(u.ran[i].line);
    free(u.ran);
    for (size_t i = 0; i < u.grants.n; i++) free(u.grants.g[i].folder);
    if (u.edits) edit_session_close(u.edits);
    close_modal(&u);
    undo_free_all(&u);
    kill_free_all(&u);
    free(u.talk);
    free(u.input);
    main_term_free(&u.mt);
    view_free(&u.v);
    return 0;
}
