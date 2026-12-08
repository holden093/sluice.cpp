// The edit core: exact match, line endings, UTF-8, path rules, diff (checked with patch(1)), atomic writes, undo.
// Usage: test_edit <a directory for its files>
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "diff.h"
#include "edit.h"

static int checks, failures;
static char base[512], project[600], state[600], err[1000];
static edit_session *S;

static int check(int ok, const char *what, int line) {
    checks++;
    if (!ok) {
        failures++;
        printf("FAIL line %d: %s (err: %s)\n", line, what, err);
    }
    return ok;
}
#define CHECK(x) check(!!(x), #x, __LINE__)

static const char *in(const char *name) {
    static char p[4][1200];
    static int i;
    i = (i + 1) % 4;
    snprintf(p[i], sizeof p[i], "%s/%s", project, name);
    return p[i];
}

static void put_n(const char *path, const char *text, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(text, 1, n, f) != n || fclose(f)) {
        printf("cannot write %s: %s\n", path, strerror(errno));
        exit(1);
    }
}
static void put(const char *name, const char *text) { put_n(in(name), text, strlen(text)); }

// 1 if the file holds exactly this
static int holds(const char *name, const char *text) {
    static char buf[1 << 16];
    FILE *f = fopen(in(name), "rb");
    if (!f) return 0;
    size_t n = fread(buf, 1, sizeof buf, f);
    fclose(f);
    return n == strlen(text) && !memcmp(buf, text, n);
}

static int exists(const char *name) {
    struct stat st;
    return !lstat(in(name), &st);
}

static int mode_of(const char *name) {
    struct stat st;
    return stat(in(name), &st) ? -1 : (int)(st.st_mode & 07777);
}

// propose and apply
static int edit(const char *path, const char *old, const char *new) {
    edit_proposal p;
    if (edit_propose(S, path, old, new, &p, err, sizeof err)) return -1;
    int rc = edit_apply(S, &p, 0, err, sizeof err);
    edit_proposal_free(&p);
    return rc;
}

static int undo(void) {
    char path[600];
    return edit_undo(S, path, sizeof path, err, sizeof err);
}

// the proposal is refused, and err says why
static void refused(const char *path, const char *old, const char *new, const char *word, int line) {
    edit_proposal p;
    int rc = edit_propose(S, path, old, new, &p, err, sizeof err);
    check(rc == -1 && strstr(err, word), word, line);
    if (!rc) edit_proposal_free(&p);
}
#define REFUSED(path, old, new, word) refused(path, old, new, word, __LINE__)

static int count_entries(const char *dir) {
    char cmd[1400];
    snprintf(cmd, sizeof cmd, "ls -A '%s' | wc -l", dir);
    FILE *f = popen(cmd, "r");
    int n = -1;
    if (f && fscanf(f, "%d", &n) != 1) n = -1;
    if (f) pclose(f);
    return n;
}

static void test_match(void) {
    put("a.txt", "one\ntwo\nthree\ntwo\n");
    CHECK(!edit("a.txt", "one\n", "1\n") && holds("a.txt", "1\ntwo\nthree\ntwo\n"));
    REFUSED("a.txt", "four", "x", "0 matches");
    REFUSED("a.txt", "two", "x", "2 matches");
    put("aaa", "aaa");
    REFUSED("aaa", "aa", "b", "2 matches");  // overlapping places are two places
    REFUSED("a.txt", "", "x", "empty");
    REFUSED("a.txt", "three", "three", "nothing");
    CHECK(holds("a.txt", "1\ntwo\nthree\ntwo\n"));
    CHECK(!edit("a.txt", "three\n", "") && holds("a.txt", "1\ntwo\ntwo\n"));
    CHECK(!edit("a.txt", "1\ntwo\ntwo\n", "") && holds("a.txt", ""));
    REFUSED("missing.txt", "x", "y", "does not exist");
}

static void test_line_endings(void) {
    // a CRLF file: the model writes LF, the file stays CRLF
    put("crlf", "a\r\nb\r\nc\r\n");
    CHECK(!edit("crlf", "a\nb\n", "A\nB\nB2\n") && holds("crlf", "A\r\nB\r\nB2\r\nc\r\n"));
    CHECK(!edit("crlf", "B2\r\nc", "B3\r\nc") && holds("crlf", "A\r\nB\r\nB3\r\nc\r\n"));  // CRLF given as such
    CHECK(!undo() && holds("crlf", "A\r\nB\r\nB2\r\nc\r\n"));
    // mixed endings: bytes as given
    put("mixed", "a\r\nb\nc\r\n");
    REFUSED("mixed", "a\nb", "x", "0 matches");
    CHECK(!edit("mixed", "b\n", "B\n") && holds("mixed", "a\r\nB\nc\r\n"));
    // no final newline stays so
    put("nonl", "x\ny");
    CHECK(!edit("nonl", "y", "z") && holds("nonl", "x\nz"));
    CHECK(!edit("nonl", "x", "w") && holds("nonl", "w\nz"));
    // a byte order mark is not touched
    put("bom", "\xef\xbb\xbf" "k = 1\n");
    CHECK(!edit("bom", "1", "2") && holds("bom", "\xef\xbb\xbf" "k = 2\n"));
}

static void test_utf8(void) {
    put("u", "h\xc3\xa9llo \xe2\x82\xac \xf0\x9f\x99\x82\n");
    REFUSED("u", "\xc3", "x", "UTF-8");          // half a character
    REFUSED("u", "\xa9llo", "x", "UTF-8");
    REFUSED("u", "llo", "\x82", "UTF-8");
    REFUSED("u", "llo", "\xc0\xaf", "UTF-8");    // overlong
    REFUSED("u", "llo", "\xed\xa0\x80", "UTF-8");  // a surrogate
    CHECK(!edit("u", "\xe2\x82\xac", "EUR") && holds("u", "h\xc3\xa9llo EUR \xf0\x9f\x99\x82\n"));
    put_n(in("nul"), "a\0b\n", 4);
    REFUSED("nul", "a", "x", "binary");
    put("latin1", "caf\xe9\n");
    REFUSED("latin1", "caf", "x", "binary");
    put("cut", "ok \xe2\x82");
    REFUSED("cut", "ok", "x", "binary");
    char *big = malloc(EDIT_MAX_BYTES + 2);
    memset(big, 'a', EDIT_MAX_BYTES + 1);
    put_n(in("big"), big, EDIT_MAX_BYTES + 1);
    REFUSED("big", "a", "b", "large");
    free(big);
}

static void test_paths(void) {
    char outside[700];
    snprintf(outside, sizeof outside, "%s/outside.txt", base);
    put_n(outside, "out\n", 4);
    CHECK(!mkdir(in("sub"), 0755) && !mkdir(in("sub/.ssh"), 0755) && !mkdir(in(".git"), 0755) && !mkdir(in(".git/hooks"), 0755));
    put(".env", "KEY=1\n");
    put("real.txt", "real\n");
    CHECK(!symlink("../outside.txt", in("escape")) && !symlink(base, in("updir")) && !symlink("real.txt", in("inlink")) &&
          !symlink(".env", in("plain")) && !symlink("../nowhere", in("dangling")) && !symlink("nowhere2", in("dangling_in")));

    REFUSED("../outside.txt", "out", "x", "outside");
    REFUSED(outside, "out", "x", "outside");
    REFUSED("escape", "out", "x", "outside");
    REFUSED("updir/outside.txt", "out", "x", "outside");
    REFUSED("updir/new.txt", "", "x", "outside");
    REFUSED("../new.txt", "", "x", "outside");
    REFUSED("/etc/new-file-of-the-test", "", "x", "outside");
    REFUSED("dangling", "", "x", "link");
    REFUSED("dangling_in", "", "x", "link");
    REFUSED(".env", "1", "2", "secret");
    REFUSED("plain", "1", "2", "secret");
    REFUSED("sub/.ssh/config", "", "x", "secret");
    REFUSED("sub/server.pem", "", "x", "secret");
    REFUSED("id_rsa", "", "x", "secret");
    REFUSED(".git/hooks/pre-commit", "", "#!/bin/sh\n", ".git");
    REFUSED("sub", "", "x", "not a file");
    REFUSED("sub/", "", "x", "file");
    REFUSED(".", "", "x", "file");
    REFUSED("nodir/new.txt", "", "x", "directory does not exist");
    REFUSED("bad\nname", "", "x", "control");
    CHECK(!mkfifo(in("pipe"), 0600));
    REFUSED("pipe", "a", "b", "not a file");
    put("readonly", "r\n");
    CHECK(!chmod(in("readonly"), 0444));
    REFUSED("readonly", "r", "x", "write");
    CHECK(holds(".env", "KEY=1\n") && !exists("sub/server.pem"));

    // a link inside the project: its target is changed, the link stays
    CHECK(!edit("inlink", "real", "REAL") && holds("real.txt", "REAL\n"));
    struct stat st;
    CHECK(!lstat(in("inlink"), &st) && S_ISLNK(st.st_mode));
    // new files, also by an absolute path inside
    CHECK(!edit("sub/new.txt", "", "n\n") && holds("sub/new.txt", "n\n"));
    CHECK(!edit(in("abs.txt"), "", "a\n") && holds("abs.txt", "a\n"));

    // hidden files need a yes
    edit_proposal p;
    CHECK(!edit_propose(S, ".gitignore", "", "build\n", &p, err, sizeof err) && p.hidden);
    CHECK(edit_apply(S, &p, 0, err, sizeof err) == -1 && strstr(err, "hidden") && !exists(".gitignore"));
    CHECK(!edit_apply(S, &p, 1, err, sizeof err) && holds(".gitignore", "build\n"));
    edit_proposal_free(&p);

    // a directory swapped for a link between reading and writing
    CHECK(!mkdir(in("swap"), 0755));
    put("swap/f", "old\n");
    CHECK(!edit_propose(S, "swap/f", "old", "new", &p, err, sizeof err));
    CHECK(!rename(in("swap"), in("swapped")) && !symlink(base, in("swap")));
    CHECK(edit_apply(S, &p, 0, err, sizeof err) == -1 && holds("swapped/f", "old\n"));
    edit_proposal_free(&p);
}

static void test_write(void) {
    put("m", "x\n");
    CHECK(!chmod(in("m"), 0751));
    CHECK(!edit("m", "x", "y") && mode_of("m") == 0751);
    mode_t was = umask(027);
    CHECK(!edit("fresh", "", "f\n") && mode_of("fresh") == 0640);
    umask(was);

    // changed between reading and writing: content, time alone, removed, appeared
    static const struct timespec old_time[2] = {{1000, 0}, {1000, 0}};
    edit_proposal p;
    put("c", "one\n");
    CHECK(!utimensat(AT_FDCWD, in("c"), old_time, 0));
    CHECK(!edit_propose(S, "c", "one", "two", &p, err, sizeof err));
    put("c", "ONE\n");  // the same size
    CHECK(!utimensat(AT_FDCWD, in("c"), old_time, 0));  // and the same time: only the content tells
    CHECK(edit_apply(S, &p, 0, err, sizeof err) == -1 && strstr(err, "changed") && holds("c", "ONE\n"));
    put("c", "one\n");  // the old content, a new time
    CHECK(edit_apply(S, &p, 0, err, sizeof err) == -1 && strstr(err, "changed") && holds("c", "one\n"));
    CHECK(!utimensat(AT_FDCWD, in("c"), old_time, 0));
    CHECK(!unlink(in("c")));
    CHECK(edit_apply(S, &p, 0, err, sizeof err) == -1 && strstr(err, "changed") && !exists("c"));
    edit_proposal_free(&p);
    CHECK(!edit_propose(S, "appears", "", "mine\n", &p, err, sizeof err));
    put("appears", "theirs\n");
    CHECK(edit_apply(S, &p, 0, err, sizeof err) == -1 && holds("appears", "theirs\n"));
    edit_proposal_free(&p);

    // a write that fails leaves the file and no temporary file
    CHECK(!mkdir(in("locked"), 0755));
    put("locked/f", "keep\n");
    CHECK(!edit_propose(S, "locked/f", "keep", "lose", &p, err, sizeof err));
    CHECK(!chmod(in("locked"), 0555));
    CHECK(edit_apply(S, &p, 0, err, sizeof err) == -1 && holds("locked/f", "keep\n"));
    CHECK(!chmod(in("locked"), 0755) && count_entries(in("locked")) == 1);
    edit_proposal_free(&p);
}

static void test_undo(void) {
    while (!undo()) {}  // what the other tests left, as far as it goes
    edit_session_close(S);
    S = edit_session_open(project, err, sizeof err);
    CHECK(S && !*edit_session_dir(S) && !edit_n_changes(S));
    CHECK(undo() == -1 && strstr(err, "nothing"));

    put("h", "v1\n");
    CHECK(!chmod(in("h"), 0700));
    CHECK(!edit("h", "v1", "v2") && !edit("made", "", "m\n") && !edit("h", "v2", "v3\nmore"));
    CHECK(edit_n_changes(S) == 3);
    const edit_change *c = edit_change_at(S, 2);
    CHECK(c && !strcmp(c->path, "h") && !strcmp(c->action, "edit") && c->added == 2 && c->removed == 1 && c->when && !c->undone);
    c = edit_change_at(S, 1);
    CHECK(c && !strcmp(c->action, "create") && c->added == 1 && c->removed == 0);

    // the snapshots: a private directory under XDG_STATE_HOME
    const char *dir = edit_session_dir(S);
    struct stat st;
    char path[1400], line[2000];
    CHECK(!strncmp(dir, state, strlen(state)) && strstr(dir, "/sluice-agent/") && !stat(dir, &st) && (st.st_mode & 0777) == 0700);
    snprintf(path, sizeof path, "%s/sluice-agent", state);
    CHECK(!stat(path, &st) && (st.st_mode & 0777) == 0700);

    // changed by someone else: no undo, nothing lost; put back, undo works
    put("h", "someone else\n");
    CHECK(undo() == -1 && strstr(err, "changed") && holds("h", "someone else\n"));
    CHECK(!unlink(in("h")));
    CHECK(undo() == -1 && !exists("h"));
    put("h", "v3\nmore\n");
    CHECK(!chmod(in("h"), 0700));  // the file was made anew just above
    CHECK(!undo() && holds("h", "v2\n") && mode_of("h") == 0700 && edit_change_at(S, 2)->undone);
    // a created file is removed again, but not if it has been changed
    put("made", "edited by hand\n");
    CHECK(undo() == -1 && holds("made", "edited by hand\n"));
    put("made", "m\n");
    CHECK(!undo() && !exists("made"));
    CHECK(!undo() && holds("h", "v1\n"));
    CHECK(undo() == -1 && strstr(err, "nothing"));
    CHECK(edit_n_changes(S) == 3);

    // the change log
    snprintf(path, sizeof path, "%s/changes.jsonl", dir);
    FILE *f = fopen(path, "r");
    int lines = 0, undos = 0;
    while (f && fgets(line, sizeof line, f)) {
        lines++;
        undos += strstr(line, "\"action\":\"undo\"") != NULL;
        CHECK(strstr(line, "\"path\":") && strstr(line, "\"added\":") && strstr(line, "\"removed\":") && strstr(line, "\"time\":"));
    }
    if (f) fclose(f);
    CHECK(lines == 6 && undos == 3);

    // the agent's own state is never written, even when it lies in the project
    edit_session_close(S);
    S = edit_session_open(base, err, sizeof err);
    CHECK(S);
    CHECK(!edit("project/h", "v1", "v9"));
    char own[1400];
    snprintf(own, sizeof own, "%s/changes.jsonl", edit_session_dir(S));
    REFUSED(own, "path", "x", "sluice-agent's own");
    edit_session_close(S);
    S = edit_session_open("/nonexistent/folder", err, sizeof err);
    CHECK(!S && strstr(err, "not a directory"));
}

// patch(1) turns the old file into the new one by the diff
static void patched(const char *before, const char *after, int line) {
    size_t added = 0, removed = 0;
    char *d = diff_unified("f", before, strlen(before), after, strlen(after), 0, &added, &removed);
    char *again = diff_unified("f", before, strlen(before), after, strlen(after), 0, &added, &removed);
    put("f", before);
    char cmd[1600], path[700];
    snprintf(path, sizeof path, "%s/d.patch", base);
    if (d) put_n(path, d, strlen(d));
    snprintf(cmd, sizeof cmd, "patch --binary -s -p1 -F0 -d '%s' < '%s'", project, path);
    check(d && again && !strcmp(d, again) && !system(cmd) && holds("f", after), "patch applies the diff", line);
    free(d);
    free(again);
}
#define PATCHED(a, b) patched(a, b, __LINE__)

static void test_diff(void) {
    size_t added, removed;
    const char *a = "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n", *b = "1\n2\n3\n4\nfive\nextra\n6\n7\n8\n9\n10\n";
    char *d = diff_unified("dir/f", a, strlen(a), b, strlen(b), 0, &added, &removed);
    CHECK(d && !strcmp(d, "--- a/dir/f\n+++ b/dir/f\n@@ -2,7 +2,8 @@\n 2\n 3\n 4\n-5\n+five\n+extra\n 6\n 7\n 8\n") &&
          added == 2 && removed == 1);
    free(d);
    d = diff_unified("n", "", 0, "x\ny", 3, 1, &added, &removed);
    CHECK(d && !strcmp(d, "--- /dev/null\n+++ b/n\n@@ -0,0 +1,2 @@\n+x\n+y\n\\ No newline at end of file\n") && added == 2 && !removed);
    free(d);
    PATCHED(a, b);
    PATCHED("a\nb\nc\n", "z\na\nb\nc\n");
    PATCHED("a\nb\nc\n", "a\nb\nc\nz\n");
    PATCHED("a\nb\nc\n", "a\nc\n");
    PATCHED("a\nb\nc", "a\nb\nC");
    PATCHED("a\nb", "a\nb\n");
    PATCHED("a\nb\n", "a\nb");
    PATCHED("a\r\nb\r\n", "a\r\nB\r\nc\r\n");
    PATCHED("x\n", "");
    PATCHED("", "x\n");
    PATCHED("k\nsame1\nsame2\nk\n", "K\nsame1\nsame2\nK\n");
    PATCHED("a\n1\n2\n3\n4\n5\n6\n7\n8\n9\nz\n", "A\n1\n2\n3\n4\n5\n6\n7\n8\n9\nZ\n");
    // large and wholly different: still a correct diff
    char *x = malloc(40000), *y = malloc(40000);
    size_t nx = 0, ny = 0;
    for (int i = 0; i < 3000; i++) {
        nx += (size_t)sprintf(x + nx, "old %d\n", i);
        ny += (size_t)sprintf(y + ny, "new %d\n", i);
    }
    PATCHED(x, y);
    free(x);
    free(y);
}

static int remove_one(const char *path, const struct stat *st, int flag, struct FTW *f) {
    (void)st, (void)flag, (void)f;
    return remove(path);
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    if (mkdir(argv[1], 0755) && errno != EEXIST) return 2;
    char *abs = realpath(argv[1], NULL);
    snprintf(base, sizeof base, "%s/run", abs);
    free(abs);
    nftw(base, remove_one, 16, FTW_DEPTH | FTW_PHYS);
    snprintf(project, sizeof project, "%s/project", base);
    snprintf(state, sizeof state, "%s/state", base);
    umask(022);
    if (mkdir(base, 0755) || mkdir(project, 0755)) return 2;
    setenv("XDG_STATE_HOME", state, 1);
    S = edit_session_open(project, err, sizeof err);
    if (CHECK(S)) {
        test_match();
        test_line_endings();
        test_utf8();
        test_paths();
        test_write();
        test_diff();
        test_undo();
    }
    edit_session_close(S);
    nftw(base, remove_one, 16, FTW_DEPTH | FTW_PHYS);
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
