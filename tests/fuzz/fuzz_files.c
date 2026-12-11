// Fuzzes the files that the agent reads back: a saved session (src/agent/session.c), the input history (history.c) and a prompt file
// (prompt.c).
//
// Input: the first byte chooses the file (modulo 4: a session, a history, a prompt file read for its sections [system] and [compact],
// a prompt file read for all three sections), the rest is the content of the file. The first two are written into a state folder of the
// work directory, where the agent would have saved them, and read the way the agent reads them; a session is a session of the project of the
// harness (a folder of the work directory; the text /fuzz/project in a seed is replaced by its path; a session of another project is refused,
// as it should be).
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "history.h"
#include "prompt.h"
#include "session.h"
#include "support.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

#define PLACEHOLDER "/fuzz/project"  // in the seeds: where the project of the harness goes

static char project_dir[PATH_MAX];
#define PROJECT project_dir

static char state[PATH_MAX];  // the agent's state folder: <work>/state/sluice/agent

static void make_path(const char *path) {
    char part[PATH_MAX];
    snprintf(part, sizeof part, "%s", path);
    for (char *p = part + 1; *p; p++)
        if (*p == '/') {
            *p = 0;
            mkdir(part, 0700);
            *p = '/';
        }
    mkdir(part, 0700);
}

static void write_file(const char *path, const uint8_t *p, size_t n) {
    const int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) fz_fail("cannot write into the work directory");
    for (size_t at = 0; at < n;) {
        const ssize_t k = write(fd, p + at, n - at);
        if (k <= 0) fz_fail("cannot write into the work directory");
        at += (size_t)k;
    }
    close(fd);
}

static void on_event(void *user, yyjson_val *event) {
    int *n = user;
    (*n)++;
    // what the screen reads of an event, one field after another
    const char *t = yyjson_get_str(yyjson_obj_get(event, "t")), *role = yyjson_get_str(yyjson_obj_get(event, "role"));
    const char *content = yyjson_get_str(yyjson_obj_get(event, "content"));
    if (!t) fz_fail("an event without a type was handed over");
    if (role && content && strlen(content) > yyjson_get_len(yyjson_obj_get(event, "content"))) fz_fail("a text of an event is longer than it says");
    yyjson_val *calls = yyjson_obj_get(event, "tool_calls");
    size_t i, max;
    yyjson_val *c;
    yyjson_arr_foreach(calls, i, max, c) (void)yyjson_get_str(yyjson_obj_get(c, "arguments"));
}

// the content with the placeholder replaced by the path of the project
static uint8_t *with_project(const uint8_t *p, size_t n, size_t *out_n) {
    const size_t ph = strlen(PLACEHOLDER), pl = strlen(PROJECT);
    uint8_t *out = malloc(n * (pl / ph + 1) + pl + 1), *w = out;
    if (!out) abort();
    for (size_t i = 0; i < n;) {
        if (n - i >= ph && !memcmp(p + i, PLACEHOLDER, ph)) {
            memcpy(w, PROJECT, pl);
            w += pl;
            i += ph;
        } else {
            *w++ = p[i++];
        }
    }
    *out_n = (size_t)(w - out);
    return out;
}

static void session_file(const uint8_t *p0, size_t n0) {
    size_t n;
    uint8_t *p = with_project(p0, n0, &n);
    char dir[PATH_MAX + 40], path[PATH_MAX + 80], err[300], id[SESSION_ID_MAX];
    snprintf(dir, sizeof dir, "%s/sessions", state);
    fz_remove_tree(dir);
    mkdir(dir, 0700);
    snprintf(path, sizeof path, "%s/20260101-000000-0001.jsonl", dir);
    write_file(path, p, n);
    free(p);
    session_info *v;
    size_t count;
    if (!session_list(PROJECT, &v, &count)) {
        for (size_t i = 0; i < count; i++)
            if (strlen(v[i].id) >= sizeof v[i].id || strlen(v[i].model) >= sizeof v[i].model) fz_fail("a text of the session list is not zero-ended");
        if (count) fz_reach("session-listed");
        session_list_free(v, count);
    }
    if (!session_latest(PROJECT, id, sizeof id, err, sizeof err)) fz_reach("session-latest");
    int events = 0;
    const int got = session_replay("20260101-000000-0001", PROJECT, on_event, &events, err, sizeof err);
    if (got >= 0) {
        fz_reach("session-replayed");
        if (got != events) fz_fail("session_replay counted other events than it handed over");
        if (got > 0) fz_reach("session-events");
    } else if (!*err) {
        fz_fail("session_replay failed without a reason");
    }
    session *s = session_reopen("20260101-000000-0001", PROJECT, err, sizeof err);
    if (s) {
        fz_reach("session-reopened");
        session_log(s, "{\"t\":\"msg\",\"role\":\"user\",\"content\":\"more\"}");
        session_close(s);
        events = 0;
        if (session_replay("20260101-000000-0001", PROJECT, on_event, &events, err, sizeof err) < 0) fz_fail("a session that was reopened and added to cannot be replayed");
    }
}

static void history_file(const uint8_t *p, size_t n) {
    input_history h;
    history_open(&h, PROJECT);
    if (!*h.path) fz_fail("no history file name");
    char dir[PATH_MAX + 40];
    snprintf(dir, sizeof dir, "%s/history", state);
    fz_remove_tree(dir);
    mkdir(dir, 0700);
    history_free(&h);
    history_open(&h, PROJECT);  // gets the path again
    write_file(h.path, p, n);
    history_free(&h);
    history_open(&h, PROJECT);
    if (h.n > HISTORY_MAX) fz_fail("the history holds more than HISTORY_MAX inputs");
    for (size_t i = 0; i < h.n; i++) {
        if (!*h.v[i]) fz_fail("the history holds an empty input");
        for (size_t k = i + 1; k < h.n; k++)
            if (!strcmp(h.v[i], h.v[k])) fz_fail("the history holds an input twice");
    }
    if (h.n) fz_reach("history-read");
    history_add(&h, "one more input");
    if (h.n) {  // an entry of the list as the argument: it is added again, so it moves to the end (history_add must copy it before it drops the old one)
        char *saved = strdup(h.v[0]);
        if (!saved) abort();
        history_add(&h, h.v[0]);
        if (strspn(saved, " \t\r\n") != strlen(saved) && (!h.n || strcmp(h.v[h.n - 1], saved)))
            fz_fail("an input that was added again, given as an entry of the list itself, was changed");
        free(saved);
        fz_reach("history-added-again");
    }
    if (h.n > HISTORY_MAX) fz_fail("the history holds more than HISTORY_MAX inputs after an add");
    history_free(&h);
    history_open(&h, PROJECT);
    fz_reach("history-reread");
    history_free(&h);
}

static void prompt_text(int all, const char *text, size_t n) {
    char *system = NULL, *persona = NULL, *compact = NULL, err[300];
    const int rc = all ? agent_prompt_parse_all(text, n, "fuzz.prompt", &system, &persona, &compact, err, sizeof err)
                       : agent_prompt_parse_sections(text, n, "fuzz.prompt", &system, &compact, err, sizeof err);
    if (rc) {
        if (strncmp(err, "fuzz.prompt", 11)) fz_fail("a refused prompt file has an explanation that does not begin with its name");
        fz_reach("prompt-refused");
        return;
    }
    fz_reach("prompt-parsed");
    if (system) {
        char *full = agent_prompt_with_persona(system, 0), *with = agent_prompt_with_persona(system, 1);
        if (!full || !with) fz_fail("agent_prompt_with_persona gave NULL");
        free(full);
        free(with);
    }
    free(system);
    free(persona);
    free(compact);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fz_input();
    static int armed;
    if (!armed++) {
        char xdg[PATH_MAX], err[200];
        snprintf(xdg, sizeof xdg, "%s/state", fz_work_dir());
        setenv("XDG_STATE_HOME", xdg, 1);
        if (agent_state_dir(state, sizeof state, err, sizeof err)) fz_fail(err);
        make_path(state);
        snprintf(project_dir, sizeof project_dir, "%s/project", fz_work_dir());
        mkdir(project_dir, 0700);
        fz_expect("session-listed", 1674);
        fz_expect("session-latest", 1674);
        fz_expect("session-replayed", 1674);
        fz_expect("session-events", 1636);
        fz_expect("session-reopened", 1674);
        fz_expect("history-read", 766);
        fz_expect("history-reread", 2768);
        fz_expect("history-added-again", 2768);
        fz_expect("prompt-parsed", 44);
        fz_expect("prompt-refused", 96);
    }
    if (!size) return 0;
    switch (data[0] & 3) {
    case 0: session_file(data + 1, size - 1); break;
    case 1: history_file(data + 1, size - 1); break;
    default: {
        char *text = fz_copy(data + 1, size - 1);
        prompt_text(data[0] & 1, text, size - 1);
        free(text);
    }
    }
    return 0;
}
