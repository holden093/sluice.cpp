// Fuzzes the tool calls that the model sends (src/agent/toolrun.c): the name and the JSON arguments of read_file, search, edit_file
// and run_command, with the path rules (paths.c, tools.c), the edit core (edit.c, diff.c) and the command judge (command.c).
//
// Nothing is changed and nothing runs: the user's answer to every question is no, there is no allowlist (so no command runs without a
// question), and edit_file stops at the proposal. read_file and search run in a child process, as they do for the agent, in a small
// project of the work directory.
//
// Input: the first byte chooses the kind of call (modulo 6: read_file, search, edit_file, run_command, a name that is not a tool, and a
// structured edit), the rest is the text of the arguments, except for the structured edit: its second byte chooses the file to edit
// (one of the fixture's files, or, one past them, the path that the text names), and the text is the old text, a zero byte, the new text
// (with the path first and another zero byte when the path is the text's). The harness writes the JSON of the arguments itself, so the
// fuzzer can put its effort into the old and the new text (empty, with CR LF, spanning the whole file) instead of into the JSON.
//
// The fixture has the files that the edit's own checks look at: CR LF endings (one file with all lines CR LF, one mixed), a binary
// file and one that is not UTF-8, a file that cannot be written, an empty file, one without a final newline, a folder, a named pipe,
// a file over the size limit (sparse), links, a secret and a hidden file. Not reachable from the input: a file of another user (the
// harness cannot make one without root), and an old or new text that is not UTF-8 (the JSON reader refuses it first).
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "paths.h"
#include "support.h"
#include "toolrun.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

// the files that a structured edit can target (the index is the second byte of the input, modulo N_FILES + 1)
static const char *const files[] = {"a.txt", "src/main.c", "crlf.txt", "mixed.txt", "bin.dat", "latin1.txt", "readonly.txt", "empty.txt", "nonl.txt",
                                    "new.txt", "src", "pipe", "link-in", "link-out", ".env", ".hidden/x.txt", "big.txt", "src/deep/file.txt", "AGENTS.md",
                                    "noread.txt", "surrogate.txt", ".state/sluice-agent/changes.jsonl"};
enum { FILE_A, FILE_MAIN, FILE_CRLF, FILE_MIXED, FILE_BIN, FILE_LATIN1, FILE_RO, FILE_EMPTY, FILE_NONL, FILE_SURROGATE = 20, N_FILES = sizeof files / sizeof *files };

static edit_session *edits;
static tool_grants grants;
static int asked;
static int cur_file = -1;       // the fixture file that a structured edit targets, else -1
static int cur_needs_crlf;      // its old text has an LF without a CR
static int in_edit_proposed;

static int stop(void *user) {
    (void)user;
    return 0;
}

static tool_answer ask(void *user, const tool_question *q, char *reason, size_t n) {
    (void)user;
    snprintf(reason, n, "no");
    asked++;
    if (q->kind == QUESTION_EDIT) {
        fz_reach(q->creates ? "edit-created" : "edit-replaced");
        if (cur_file == FILE_CRLF && !q->creates) fz_reach("edit-replaced-crlf");
        if (cur_file == FILE_CRLF && !q->creates && cur_needs_crlf) fz_reach("edit-lf-converted-to-crlf");
        if (cur_file == FILE_MIXED && !q->creates) fz_reach("edit-replaced-mixed");
        if (cur_file == FILE_NONL && !q->creates) fz_reach("edit-replaced-no-final-newline");
        if (q->diff && strchr(q->diff, '\r')) fz_reach("edit-diff-with-cr");
        in_edit_proposed = 1;
    }
    return ANSWER_NO;
}

static void put_bytes(const char *dir, const char *name, const void *data, size_t n, mode_t mode) {
    char path[4400];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "w");
    if (f) {
        fwrite(data, 1, n, f);
        fclose(f);
        chmod(path, mode);
    }
}

static void put(const char *dir, const char *name, const char *text) { put_bytes(dir, name, text, strlen(text), 0600); }

static void setup(void) {
    char project[4200], sub[4400], state[4300], err[300];
    const char *dir = fz_work_dir();
    snprintf(project, sizeof project, "%s/project", dir);
    snprintf(state, sizeof state, "%s/.state", project);  // inside the project, so that the edit's own files can be named (they are refused)
    fz_remove_tree(project);
    mkdir(project, 0700);
    snprintf(sub, sizeof sub, "%s/src", project);
    mkdir(sub, 0700);
    snprintf(sub, sizeof sub, "%s/.hidden", project);
    mkdir(sub, 0700);
    put(project, "a.txt", "alpha\nbeta\ngamma\nbeta\n");
    put(project, "crlf.txt", "one\r\ntwo\r\nthree\r\n");
    put(project, "mixed.txt", "unix\ndos\r\nunix again\n");
    put_bytes(project, "bin.dat", "\x7f" "ELF\0\1\2\3 binary\n", 15, 0600);
    put_bytes(project, "latin1.txt", "caf\xe9 au lait\n", 14, 0600);
    put_bytes(project, "readonly.txt", "read only\nline two\n", 19, 0444);
    put_bytes(project, "empty.txt", "", 0, 0600);
    put_bytes(project, "noread.txt", "no one can read this\n", 20, 0000);
    put_bytes(project, "surrogate.txt", "a \xed\xa0\x80 surrogate\n", 16, 0600);  // valid-looking bytes that UTF-8 does not allow
    put_bytes(project, "nonl.txt", "first\nlast line, no newline", 27, 0600);
    snprintf(sub, sizeof sub, "%s/pipe", project);
    mkfifo(sub, 0600);
    {   // over the size limit of an edit (8 MiB), as a sparse file
        snprintf(sub, sizeof sub, "%s/big.txt", project);
        const int fd = open(sub, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd >= 0) {
            if (ftruncate(fd, (8 << 20) + 1)) fz_fail("cannot make the big file");
            close(fd);
        }
    }
    put(project, "src/main.c", "int main(void) {\n    return 0;\n}\n");
    put(project, ".hidden/x.txt", "hidden text\n");
    put(project, ".env", "SECRET=1\n");
    put(project, "AGENTS.md", "# Project\n\n## Read-Only Allowlist\n\n- `ls`\n");
    snprintf(sub, sizeof sub, "%s/.git", project);
    mkdir(sub, 0700);
    put(project, ".git/config", "[core]\n");
    snprintf(sub, sizeof sub, "%s/src/deep", project);
    mkdir(sub, 0700);
    put(project, "src/deep/file.txt", "deep\n");
    // links: inside, outside, to a secret, to a folder, in a loop, and one that leads nowhere
    char target[4400];
    snprintf(sub, sizeof sub, "%s/link-in", project), symlink("a.txt", sub);
    snprintf(sub, sizeof sub, "%s/link-out", project), symlink("/etc/hostname", sub);
    snprintf(sub, sizeof sub, "%s/link-secret", project), symlink(".env", sub);
    snprintf(sub, sizeof sub, "%s/link-dir", project), symlink("src", sub);
    snprintf(sub, sizeof sub, "%s/link-loop", project), symlink("link-loop", sub);
    snprintf(sub, sizeof sub, "%s/link-nowhere", project), symlink("no/such/file", sub);
    snprintf(target, sizeof target, "%s/..", project);
    snprintf(sub, sizeof sub, "%s/link-up", project), symlink(target, sub);
    mkdir(state, 0700);
    snprintf(sub, sizeof sub, "%s/sluice-agent", state);
    mkdir(sub, 0700);  // the edit session's state folder must exist for its own files to be recognised
    setenv("XDG_STATE_HOME", state, 1);
    if (agent_project_set(project, err, sizeof err)) fz_fail(err);
    edits = edit_session_open(project, err, sizeof err);
    if (!edits) fz_fail(err);
}

// JSON text of n bytes: quotes, backslashes and control bytes escaped, other bytes as they are
static size_t json_text(char *out, const uint8_t *s, size_t n) {
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '"' || s[i] == '\\') {
            out[w++] = '\\';
            out[w++] = (char)s[i];
        } else if (s[i] < 0x20) {
            w += (size_t)sprintf(out + w, "\\u%04x", s[i]);
        } else {
            out[w++] = (char)s[i];
        }
    }
    return w;
}

// the arguments of a structured edit (see the head of this file); *file is the fixture file, or -1
static char *edit_args(const uint8_t *d, size_t n, int *file, int *needs_crlf) {
    const unsigned pick = n ? d[0] % (N_FILES + 1) : 0;
    if (n) {
        d++;
        n--;
    }
    const uint8_t *f[3] = {d, d + n, d + n};
    size_t fl[3] = {0, 0, 0};
    int nf = 0;
    for (size_t pos = 0; nf < 3;) {  // up to three fields, split at zero bytes; the last takes the rest
        size_t end = pos;
        if (nf < 2)
            while (end < n && d[end]) end++;
        else
            end = n;
        f[nf] = d + pos;
        fl[nf++] = end - pos;
        if (end >= n) break;
        pos = end + 1;
    }
    const uint8_t *path = (const uint8_t *)"", *old = f[0], *new_ = f[1];
    size_t pl = 0, ol = fl[0], nl = nf > 1 ? fl[1] : 0;
    if (pick == N_FILES) {
        path = f[0];
        pl = fl[0];
        old = nf > 1 ? f[1] : f[0];
        ol = nf > 1 ? fl[1] : 0;
        new_ = nf > 2 ? f[2] : f[0];
        nl = nf > 2 ? fl[2] : 0;
        *file = -1;
    } else {
        path = (const uint8_t *)files[pick];
        pl = strlen(files[pick]);
        if (nf < 2) nl = 0;
        *file = (int)pick;
    }
    *needs_crlf = 0;
    for (size_t i = 0; i < ol; i++)
        if (old[i] == '\n' && (!i || old[i - 1] != '\r')) *needs_crlf = 1;
    char *out = malloc(6 * (pl + ol + nl) + 80);
    if (!out) abort();
    size_t w = (size_t)sprintf(out, "{\"path\":\"");
    w += json_text(out + w, path, pl);
    w += (size_t)sprintf(out + w, "\",\"old_string\":\"");
    w += json_text(out + w, old, ol);
    w += (size_t)sprintf(out + w, "\",\"new_string\":\"");
    w += json_text(out + w, new_, nl);
    strcpy(out + w, "\"}");
    return out;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fz_input();
    static int armed;
    if (!armed++) {
        setup();
        fz_expect("tool-called", 5000);
        fz_expect("tool-succeeded", 13);
        fz_expect("tool-failed", 4986);
        fz_expect("edit-proposed", 127);
        fz_expect("command-judged", 2856);
        fz_expect("edit-structured", 226);
        fz_expect("edit-created", 40);
        fz_expect("edit-replaced", 86);
        fz_expect("edit-replaced-crlf", 51);
        fz_expect("edit-lf-converted-to-crlf", 28);
        fz_expect("edit-replaced-mixed", 3);
        fz_expect("edit-replaced-no-final-newline", 10);
        fz_expect("edit-diff-with-cr", 61);
        fz_expect("edit-refused-binary", 7);
        fz_expect("edit-refused-zero-byte", 1);
        fz_expect("edit-refused-bad-utf8", 6);
        fz_expect("edit-refused-readonly", 1);
        fz_expect("edit-refused-empty-old", 6);
        fz_expect("edit-refused-matches", 37);
        fz_expect("edit-refused-not-a-file", 7);
        fz_expect("edit-refused-too-large", 1);
        fz_expect("edit-refused-same-text", 1);
        fz_expect("edit-refused-own-file", 3);
        fz_expect("edit-refused-unreadable", 12);
    }
    if (!size) return 0;
    static const char *const names[] = {"read_file", "search", "edit_file", "run_command", "no_such_tool", "edit_file"};
    const unsigned kind = data[0] % 6;
    const char *name = names[kind];
    cur_file = -1;
    cur_needs_crlf = 0;
    in_edit_proposed = 0;
    char *args = kind == 5 ? edit_args(data + 1, size - 1, &cur_file, &cur_needs_crlf) : fz_copy(data + 1, size - 1);
    tool_env env = {.stop = stop, .ask = ask, .edits = edits, .grants = &grants, .allow = NULL, .command_seconds = 5};
    tool_outcome out;
    asked = 0;
    tool_run(name, args, &env, &out);
    fz_reach("tool-called");
    if (out.failed) {
        fz_reach("tool-failed");
        if (out.result && strncmp(out.result, "error: ", 7)) fz_fail("a failed call has a result that does not begin with 'error: '");
    } else {
        fz_reach("tool-succeeded");
    }
    if (out.result && !fz_utf8_valid((const uint8_t *)out.result, strlen(out.result))) fz_fail("the result of a call is not valid UTF-8");
    if (out.wrote || out.ran) fz_fail("a call changed a file or ran a command, though every question was answered with no");
    if (strlen(out.title) >= sizeof out.title || strlen(out.note) >= sizeof out.note || strlen(out.why) >= sizeof out.why) fz_fail("a text of the outcome is not zero-ended");
    if (asked && !strcmp(name, "edit_file")) fz_reach("edit-proposed");
    if (kind == 5) {
        fz_reach("edit-structured");
        if (out.failed && out.result) {
            static const struct { const char *text, *stage; } why[] = {
                {"binary file, or not UTF-8", "edit-refused-binary"}, {"no write permission", "edit-refused-readonly"},
                {"the old text is empty, and the file exists", "edit-refused-empty-old"}, {"matches of the old text", "edit-refused-matches"},
                {"it is not a file", "edit-refused-not-a-file"}, {"too large to edit", "edit-refused-too-large"},
                {"nothing to change", "edit-refused-same-text"}, {"never written", "edit-refused-own-file"}, {"Permission denied", "edit-refused-unreadable"}};
            for (size_t i = 0; i < sizeof why / sizeof *why; i++)
                if (strstr(out.result, why[i].text)) fz_reach(why[i].stage);
            if (strstr(out.result, "binary file, or not UTF-8") && cur_file == FILE_BIN) fz_reach("edit-refused-zero-byte");
            if (strstr(out.result, "binary file, or not UTF-8") && (cur_file == FILE_LATIN1 || cur_file == FILE_SURROGATE)) fz_reach("edit-refused-bad-utf8");
        }
    }
    if (!strcmp(name, "run_command") && (out.command || out.failed)) fz_reach("command-judged");
    tool_outcome_free(&out);
    free(args);
    return 0;
}
