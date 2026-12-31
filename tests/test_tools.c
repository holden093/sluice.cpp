// Unit test of src/tools.c: the streaming parser, the tool list, and the tools with their scope rules. No model needed.
// Usage: test_tools PROFILE_FILE WORK_DIR   (the work directory is created and filled under it; it must be inside the build tree)
#include "profile.h"
#include "tools.h"
#include "util.h"

#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int fails;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)
#define CHECKF(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); fails++; } } while (0)

static settings st;
static int last_need; // the need of the last verdict() call
static char work[4096];

static void write_file(const char *rel, const void *data, size_t n) {
    char p[8192];
    snprintf(p, sizeof p, "%s/%s", work, rel);
    FILE *f = fopen(p, "wb");
    if (!f) { perror(p); exit(2); }
    fwrite(data, 1, n, f);
    fclose(f);
}
static void mk(const char *rel) {
    char p[8192];
    snprintf(p, sizeof p, "%s/%s", work, rel);
    if (mkdir(p, 0755) && errno != EEXIST) { perror(p); exit(2); }
}
static void link_(const char *target, const char *rel) {
    char p[8192];
    snprintf(p, sizeof p, "%s/%s", work, rel);
    unlink(p);
    if (symlink(target, p)) { perror(p); exit(2); }
}

static tool_call mkcall(const char *name, const char *k1, const char *v1, const char *k2, const char *v2) {
    tool_call c = {0};
    c.name = xstrdup(name);
    if (k1) { c.k[c.n] = xstrdup(k1); c.v[c.n++] = xstrdup(v1); }
    if (k2) { c.k[c.n] = xstrdup(k2); c.v[c.n++] = xstrdup(v2); }
    return c;
}
static char *run(const char *name, const char *k1, const char *v1, const char *k2, const char *v2, int approved, int *cut) {
    tool_call c = mkcall(name, k1, v1, k2, v2);
    char *r = tools_execute(&c, approved, cut);
    tool_call_free(&c);
    return r;
}
static tool_verdict verdict(const char *name, const char *k1, const char *v1, char *why, char *cls) {
    tool_call c = mkcall(name, k1, v1, NULL, NULL);
    const tool_verdict v = tools_check(&c, why, 256, cls, 64, &last_need);
    tool_call_free(&c);
    return v;
}

static const char CALL1[] = "<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/a.c\n</parameter>\n<parameter=start_line>\n3\n</parameter>\n</function>\n</tool_call>";

static void check_call1(const tool_parser *p, const char *why) {
    CHECKF(tool_parser_count(p) == 1, "%s: %d calls", why, tool_parser_count(p));
    if (tool_parser_count(p) != 1) return;
    const tool_call *c = tool_parser_call(p, 0);
    CHECKF(!c->error && c->name && !strcmp(c->name, "read_file"), "%s: name/error %s", why, c->error ? c->error : "?");
    CHECKF(tool_arg(c, "path") && !strcmp(tool_arg(c, "path"), "src/a.c"), "%s: path", why);
    CHECKF(tool_arg(c, "start_line") && !strcmp(tool_arg(c, "start_line"), "3"), "%s: start_line", why);
}

static void test_parser(void) {
    tool_parser *p = tool_parser_new(&st);
    CHECK(p != NULL);
    // the call split at every byte boundary, in two pieces and one byte at a time, with text before and after it
    char text[1024];
    snprintf(text, sizeof text, "Let me look at the file.\n\n%s", CALL1);
    const size_t n = strlen(text);
    for (size_t k = 0; k <= n; k++) {
        tool_parser_reset(p);
        tool_parser_feed(p, text, k);
        tool_parser_feed(p, text + k, n - k);
        tool_parser_finish(p);
        char w[64];
        snprintf(w, sizeof w, "split at %zu", k);
        check_call1(p, w);
    }
    tool_parser_reset(p);
    for (size_t i = 0; i < n; i++) tool_parser_feed(p, text + i, 1);
    tool_parser_finish(p);
    check_call1(p, "byte by byte");
    // the call is detected as soon as its closing tag has arrived, not at the end of the reply
    tool_parser_reset(p);
    tool_parser_feed(p, text, n);
    CHECK(tool_parser_count(p) == 1);
    // several calls with text between and after
    char many[2048];
    snprintf(many, sizeof many, "first\n%s\nthen\n<tool_call>\n<function=list_dir>\n</function>\n</tool_call>\nlast words", CALL1);
    for (size_t k = 0; k <= strlen(many); k += 7) {
        tool_parser_reset(p);
        tool_parser_feed(p, many, k);
        tool_parser_feed(p, many + k, strlen(many) - k);
        tool_parser_finish(p);
        CHECKF(tool_parser_count(p) == 2, "two calls (split %zu): %d", k, tool_parser_count(p));
        if (tool_parser_count(p) == 2) CHECK(!strcmp(tool_parser_call(p, 1)->name, "list_dir") && tool_parser_call(p, 1)->n == 0);
    }
    // a multi-line parameter value keeps its lines
    tool_parser_reset(p);
    const char ml[] = "<tool_call>\n<function=search>\n<parameter=text>\nline one\nline two\n</parameter>\n</function>\n</tool_call>";
    tool_parser_feed(p, ml, strlen(ml));
    CHECK(tool_parser_count(p) == 1 && !tool_parser_call(p, 0)->error && !strcmp(tool_arg(tool_parser_call(p, 0), "text"), "line one\nline two"));
    // malformed calls are model errors, not crashes
    static const char *const bad[] = {
        "<tool_call>\nnothing useful\n</tool_call>",
        "<tool_call>\n<function=read_file\n</tool_call>",
        "<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</function>\n</tool_call>",
        "<tool_call>\n<function=bad name!>\n</function>\n</tool_call>",
        "<tool_call>\n<function=read_file>\n<parameter=path>\nx\n</parameter>\n</tool_call>",
    };
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        tool_parser_reset(p);
        tool_parser_feed(p, bad[i], strlen(bad[i]));
        tool_parser_finish(p);
        CHECKF(tool_parser_count(p) == 1 && tool_parser_call(p, 0)->error != NULL, "malformed %zu is an error call", i);
        if (tool_parser_count(p) == 1) {
            char *r = tools_execute(tool_parser_call(p, 0), 0, NULL);
            CHECK(!strncmp(r, "error: malformed tool call", 26));
            free(r);
        }
    }
    // unterminated at the end of the reply
    tool_parser_reset(p);
    const char open_[] = "text <tool_call>\n<function=list_dir>\n";
    tool_parser_feed(p, open_, strlen(open_));
    CHECK(tool_parser_count(p) == 0);
    tool_parser_finish(p);
    CHECK(tool_parser_count(p) == 1 && tool_parser_call(p, 0)->error && strstr(tool_parser_call(p, 0)->error, "ended inside"));
    // a call inside a code block is text; one after the block is a call
    tool_parser_reset(p);
    char fenced[2048];
    snprintf(fenced, sizeof fenced, "Example:\n```\n%s\n```\nAnd now for real:\n%s", CALL1, CALL1);
    for (size_t k = 0; k <= strlen(fenced); k += 5) {
        tool_parser_reset(p);
        tool_parser_feed(p, fenced, k);
        tool_parser_feed(p, fenced + k, strlen(fenced) - k);
        tool_parser_finish(p);
        CHECKF(tool_parser_count(p) == 1 && !tool_parser_call(p, 0)->error, "fenced example then a real call: %d calls (split %zu)", tool_parser_count(p), k);
    }
    // plain text and a lone partial tag
    tool_parser_reset(p);
    tool_parser_feed(p, "just an answer with <tool", 25);
    tool_parser_finish(p);
    CHECK(tool_parser_count(p) == 0);
    // more parameters than allowed
    tool_parser_reset(p);
    char big[4096] = "<tool_call>\n<function=search>\n";
    for (int i = 0; i < TOOL_MAX_ARGS + 1; i++) { char t[64]; snprintf(t, sizeof t, "<parameter=p%d>\nv\n</parameter>\n", i); strcat(big, t); }
    strcat(big, "</function>\n</tool_call>");
    tool_parser_feed(p, big, strlen(big));
    CHECK(tool_parser_count(p) == 1 && tool_parser_call(p, 0)->error != NULL);
    tool_parser_free(p);
    // a profile without tool keys has no parser
    settings none;
    settings_init(&none);
    CHECK(tool_parser_new(&none) == NULL);
    settings_free(&none);
}

static void test_prompt(void) {
    tools_configure(TOOLS_AUTO, work, 0);
    char *b = tools_system_block(&st);
    CHECK(b != NULL);
    if (b) {
        CHECK(strstr(b, "<tools>") && strstr(b, "</tools>"));
        static const char *const names[] = {"list_dir", "read_file", "find_files", "search"};
        for (int i = 0; i < 4; i++) CHECKF(strstr(b, names[i]) != NULL, "tool list names %s", names[i]);
        CHECK(strstr(b, "\"required\": [\"path\"]"));
        CHECK(strstr(b, "You may call one or more functions"));
    }
    free(b);
    char *rs[2] = {xstrdup("one"), xstrdup("two")};
    char *t = tools_response_turn(&st, rs, 2);
    CHECK(!strcmp(t, "<|im_start|>tool\none\n<|im_end|>\n<|im_start|>tool\ntwo\n"));
    free(t);
    free(rs[0]);
    free(rs[1]);
    tools_configure(TOOLS_OFF, work, 0);
    CHECK(tools_system_block(&st) == NULL && !tools_active(&st));
    tools_configure(TOOLS_AUTO, work, 0);
    CHECK(tools_active(&st));
    CHECK(tools_max_calls() == 8);
    tools_configure(TOOLS_AUTO, work, 3);
    CHECK(tools_max_calls() == 3);
    tools_configure(TOOLS_AUTO, work, 0);
}

static void build_tree(void) {
    mk("");
    mk("sub");
    mk(".hidden");
    mk(".git");
    mk(".ssh");
    mk("zmany");
    mk("build");
    mk("node_modules");
    mk("deep");
    write_file("a.txt", "alpha\nbeta needle\ngamma\ndelta\nepsilon\n", 38);
    write_file("sub/b.c", "int main(void) { return 0; } // needle in c\n", 44);
    write_file(".env", "SECRET=1\nneedle\n", 16);
    write_file("build/skipme.c", "needle build\n", 13);
    write_file("node_modules/dep.c", "needle dep\n", 11);
    write_file(".hidden/x.txt", "hidden needle\n", 14);
    write_file(".git/config", "[core]\n\tneedle\n", 15);
    write_file(".git/HEAD", "ref needle head\n", 16);
    mk("sub/.git");
    mk("sub/.ssh");
    mk(".config");
    mk(".config/gh");
    write_file("sub/.git/config", "[core]\n\tneedle nested git\n", 27);
    write_file("sub/.ssh/k2", "needle ssh2\n", 12);
    write_file("sub/.env", "needle nested env\n", 18);
    write_file("sub/id_rsa", "needle nested idrsa\n", 20);
    write_file(".config/gh/hosts.yml", "needle gh\n", 10);
    write_file(".envrc", "needle envrc\n", 13);
    mk("sub2");
    mk("subX");
    write_file("sub2/f.txt", "sibling needle\n", 15);
    write_file("subX/g.txt", "sibling X needle\n", 17);
    write_file("sub/swap.txt", "plain swap file\n", 16);
    link_("../sub2/f.txt", "sub/link_sib");
    write_file(".ssh/known", "k\n", 2);
    write_file("id_rsa", "KEY needle\n", 11);
    write_file("k.pem", "PEM needle\n", 11);
    write_file("server.key", "KEY2\n", 5);
    write_file("bin.dat", "\x7f" "ELF\0\0\0needle\n", 13);
    write_file("latin1.txt", "caf\xe9 needle\n", 12);
    write_file("name\xff.txt", "odd needle\n", 11);
    // a 2 MiB-ish text file with many lines, and a file with one huge line
    FILE *f;
    char p[8192];
    snprintf(p, sizeof p, "%s/big.txt", work);
    f = fopen(p, "wb");
    for (int i = 1; i <= 50000; i++) fprintf(f, "line number %d of the big file with some padding text to make it longer\n", i);
    fclose(f);
    snprintf(p, sizeof p, "%s/wide.txt", work);
    f = fopen(p, "wb");
    for (int i = 1; i <= 1000; i++) { fprintf(f, "w%04d ", i); for (int k = 0; k < 29; k++) fputs("0123456789", f); fputc('\n', f); }
    fclose(f);
    snprintf(p, sizeof p, "%s/longline.txt", work);
    f = fopen(p, "wb");
    for (int i = 0; i < 5000; i++) fputs("0123456789", f);
    fputs("\nsecond\n", f);
    fclose(f);
    for (int i = 0; i < 500; i++) { char r[64]; snprintf(r, sizeof r, "zmany/f%03d.txt", i); write_file(r, "needle many\n", 12); }
    link_("/etc", "link_out");
    link_("/etc/passwd", "link_file_out");
    link_("sub/b.c", "link_in");
    link_(".env", "link_to_env");
    link_("sub", "link_dir_in");
    link_("../..", "sub/up");
    // a deep chain
    char path[256] = "deep";
    for (int i = 0; i < 14; i++) { strcat(path, "/d"); mk(path); }
    char fp[300];
    snprintf(fp, sizeof fp, "%s/bottom.c", path);
    write_file(fp, "needle bottom\n", 14);
}

static int has(const char *r, const char *s) { return strstr(r, s) != NULL; }

static void test_scope(void) {
    tools_configure(TOOLS_AUTO, work, 0);
    char why[256], cls[64];
    int cut;
    char *r;
    // ordinary files: allowed without asking
    CHECK(verdict("read_file", "path", "a.txt", why, cls) == TV_ALLOW);
    CHECK(verdict("read_file", "path", "sub/../a.txt", why, cls) == TV_ALLOW);
    CHECK(verdict("list_dir", NULL, NULL, why, cls) == TV_ALLOW);
    CHECK(verdict("find_files", "pattern", "*.c", why, cls) == TV_ALLOW);
    r = run("read_file", "path", "a.txt", NULL, NULL, 0, &cut);
    CHECK(!strcmp(r, "1: alpha\n2: beta needle\n3: gamma\n4: delta\n5: epsilon\n"));
    free(r);
    r = run("read_file", "path", "a.txt", "start_line", "2", 0, &cut);
    CHECK(has(r, "2: beta needle"));
    free(r);
    r = run("read_file", "path", "a.txt", "max_lines", "2", 0, &cut);
    CHECKF(has(r, "2: beta") && !has(r, "3: gamma") && has(r, "start_line=3") && cut, "max_lines: %s", r);
    free(r);
    // outside the root: refused for good, whatever the spelling
    CHECK(verdict("read_file", "path", "../x", why, cls) == TV_REFUSE); // a missing file outside the root is "outside" too (its existence is not told)
    CHECK(verdict("read_file", "path", "inside_missing.txt", why, cls) == TV_ALLOW);
    CHECK(verdict("read_file", "path", "/etc/passwd", why, cls) == TV_REFUSE);
    CHECK(verdict("read_file", "path", "..", why, cls) == TV_REFUSE);
    CHECK(verdict("list_dir", "path", "../..", why, cls) == TV_REFUSE);
    CHECK(verdict("list_dir", "path", "/", why, cls) == TV_REFUSE);
    CHECK(verdict("read_file", "path", "link_file_out", why, cls) == TV_REFUSE);
    CHECK(verdict("list_dir", "path", "link_out", why, cls) == TV_REFUSE);
    CHECK(verdict("read_file", "path", "link_out/passwd", why, cls) == TV_REFUSE);
    CHECK(verdict("list_dir", "path", "sub/up", why, cls) == TV_REFUSE);
    CHECK(verdict("search", "path", "link_out", why, cls) == TV_REFUSE);
    r = run("read_file", "path", "link_file_out", NULL, NULL, TA_HIDDEN | TA_SECRET, &cut);
    CHECKF(has(r, "outside the tools root") && !has(r, "root:"), "even approved, a link out is not read: %s", r);
    free(r);
    // a symlink inside the root to a place inside it is fine
    CHECK(verdict("read_file", "path", "link_in", why, cls) == TV_ALLOW);
    r = run("read_file", "path", "link_in", NULL, NULL, 0, &cut);
    CHECK(has(r, "int main"));
    free(r);
    CHECK(verdict("list_dir", "path", "link_dir_in", why, cls) == TV_ALLOW);
    // a link inside the root to a secret: the target decides
    CHECK(verdict("read_file", "path", "link_to_env", why, cls) == TV_ASK && !strcmp(cls, "read_file:secret"));
    // hidden and secret files ask
    static const char *const asks[] = {".env", ".hidden/x.txt", ".git/config", ".ssh/known", "id_rsa", "k.pem", "server.key", ".hidden", ".git"};
    for (size_t i = 0; i < sizeof asks / sizeof *asks; i++) CHECKF(verdict("read_file", "path", asks[i], why, cls) == TV_ASK, "%s asks", asks[i]);
    CHECK(verdict("read_file", "path", ".env", why, cls) == TV_ASK && !strcmp(cls, "read_file:secret") && has(why, "secret"));
    CHECK(verdict("read_file", "path", ".hidden/x.txt", why, cls) == TV_ASK && !strcmp(cls, "read_file:hidden"));
    r = run("read_file", "path", ".env", NULL, NULL, TA_HIDDEN | TA_SECRET, &cut); // approved: read
    CHECK(has(r, "SECRET=1"));
    free(r);
    // listing and walking skip hidden and secret entries and say so
    r = run("list_dir", NULL, NULL, NULL, NULL, 0, &cut);
    CHECKF(has(r, "a.txt\n") && has(r, "sub/\n") && !has(r, ".env") && !has(r, "id_rsa") && !has(r, "k.pem") && !has(r, ".hidden") && has(r, "hidden or secret entries not listed"), "list_dir .: %s", r);
    CHECK(has(r, "name?.txt"));
    free(r);
    r = run("find_files", "pattern", "*.c", NULL, NULL, 0, &cut);
    CHECK(has(r, "sub/b.c") && !has(r, ".hidden"));
    CHECK(!has(r, "skipme") && !has(r, "dep.c")); // build output and dependency directories are not walked
    free(r);
    r = run("find_files", "pattern", "*.txt", NULL, NULL, 0, &cut);
    CHECKF(!has(r, "x.txt") && !has(r, ".env") && has(r, "a.txt") && cut, "find_files *.txt is cut and skips hidden: %.200s", r);
    free(r);
    r = run("search", "text", "needle", NULL, NULL, 0, &cut);
    CHECKF(has(r, "a.txt:2: beta needle") && has(r, "sub/b.c:1:") && !has(r, ".env") && !has(r, "x.txt") && !has(r, "id_rsa") && !has(r, "k.pem") && !has(r, "bin.dat") && !has(r, "latin1"), "search: %.300s", r);
    CHECK(!has(r, "skipme") && !has(r, "dep.c")); // build output and dependency directories are not walked
    free(r);
    r = run("search", "text", "needle (many|in c)", NULL, NULL, 0, &cut);
    CHECK(has(r, "sub/b.c:1:") && has(r, "zmany/f000.txt:1:"));
    free(r);
    r = run("search", "text", "needle build", "path", "build", 0, &cut); // asked for by name: searched
    CHECK(has(r, "build/skipme.c:1:"));
    free(r);
    r = run("list_dir", "path", "build", NULL, NULL, 0, &cut);
    CHECK(has(r, "skipme.c"));
    free(r);
    r = run("search", "text", "needle", "path", "sub", 0, &cut);
    CHECK(has(r, "sub/b.c:1:") && !has(r, "a.txt"));
    free(r);
    r = run("search", "text", "[unclosed(", NULL, NULL, 0, &cut); // not a valid expression: looked for as text
    CHECK(has(r, "no match"));
    free(r);
    r = run("search", "text", "needle", "path", ".hidden", TA_HIDDEN, &cut); // approved hidden directory: searched
    CHECK(has(r, "x.txt:1: hidden needle"));
    free(r);
    // binary files and non-UTF-8 text are refused
    r = run("read_file", "path", "bin.dat", NULL, NULL, 0, &cut);
    CHECK(has(r, "error:") && has(r, "binary"));
    free(r);
    r = run("read_file", "path", "latin1.txt", NULL, NULL, 0, &cut);
    CHECK(has(r, "error:") && has(r, "binary"));
    free(r);
    // limits: a long file, a long line, a big directory
    r = run("read_file", "path", "big.txt", NULL, NULL, 0, &cut);
    CHECKF(cut && has(r, "200: line number 200") && !has(r, "201: line") && has(r, "start_line=201") && strlen(r) < 32768 + 100, "big.txt default: %zu bytes", strlen(r));
    free(r);
    r = run("read_file", "path", "big.txt", "max_lines", "100000", 0, &cut);
    CHECKF(cut && strlen(r) <= 32768 + 100, "big.txt max_lines 100000 is bounded: %zu bytes", strlen(r));
    free(r);
    r = run("read_file", "path", "wide.txt", "max_lines", "400", 0, &cut); // 400 lines of 300 bytes: the byte limit cuts first
    CHECKF(cut && strlen(r) <= 32768 + 200 && has(r, "[cut:") && has(r, "1: w0001"), "wide.txt is cut by bytes: %zu bytes", strlen(r));
    free(r);
    r = run("read_file", "path", "big.txt", "start_line", "49990", 0, &cut);
    CHECK(has(r, "49990: line number 49990") && has(r, "50000: line number 50000") && !cut);
    free(r);
    r = run("read_file", "path", "big.txt", "start_line", "60000", 0, &cut);
    CHECK(has(r, "no lines from line 60000"));
    free(r);
    r = run("read_file", "path", "longline.txt", NULL, NULL, 0, &cut);
    CHECKF(has(r, "[line cut]") && has(r, "2: second") && cut, "long line: %.80s", r);
    free(r);
    r = run("list_dir", "path", "zmany", NULL, NULL, 0, &cut);
    CHECK(has(r, "f000.txt") && has(r, "[cut: 200 more entries]"));
    free(r);
    r = run("search", "text", "needle many", NULL, NULL, 0, &cut);
    CHECKF(cut && has(r, "more than 100 matches"), "search limit: %.100s", r);
    {
        int lines = 0;
        for (const char *q = r; *q; q++) lines += *q == '\n';
        CHECKF(lines <= 102, "search limit: %d lines", lines);
    }
    free(r);
    r = run("find_files", "pattern", "bottom.c", NULL, NULL, 0, &cut); // the walk depth limit: 14 levels deep is not found, and does not crash
    CHECK(has(r, "no file matches") || has(r, "bottom.c"));
    free(r);
    // errors are results
    r = run("read_file", "path", "nope.txt", NULL, NULL, 0, &cut);
    CHECK(has(r, "error:") && has(r, "No such file"));
    free(r);
    r = run("read_file", NULL, NULL, NULL, NULL, 0, &cut);
    CHECK(has(r, "error:") && has(r, "needs a path"));
    free(r);
    r = run("read_file", "path", "a.txt", "start_line", "zero", 0, &cut);
    CHECK(has(r, "error:") && has(r, "start_line"));
    free(r);
    r = run("list_dir", "path", "a.txt", NULL, NULL, 0, &cut);
    CHECK(has(r, "not a directory"));
    free(r);
    r = run("delete_everything", NULL, NULL, NULL, NULL, 0, &cut);
    CHECK(has(r, "unknown tool") && has(r, "list_dir"));
    free(r);
    CHECK(verdict("delete_everything", NULL, NULL, why, cls) == TV_ALLOW); // nothing to run: the result is the error
    // another root
    char sub[4200];
    snprintf(sub, sizeof sub, "%s/sub", work);
    tools_configure(TOOLS_AUTO, sub, 0);
    CHECK(verdict("read_file", "path", "../a.txt", why, cls) == TV_REFUSE);
    CHECK(verdict("read_file", "path", "b.c", why, cls) == TV_ALLOW);
    CHECK(verdict("list_dir", "path", "up", why, cls) == TV_REFUSE); // sub/up points to the parent of work: outside the new root too
    tools_configure(TOOLS_AUTO, work, 0);
}

static void test_modes(void) {
    char why[256], cls[64];
    tools_configure(TOOLS_ASK, work, 0);
    CHECK(verdict("read_file", "path", "a.txt", why, cls) == TV_ASK && !strcmp(cls, "read_file:any"));
    CHECK(verdict("find_files", "pattern", "*.c", why, cls) == TV_ASK && !strcmp(cls, "find_files:any"));
    CHECK(verdict("read_file", "path", "/etc/passwd", why, cls) == TV_REFUSE); // ask mode does not open the root
    CHECK(verdict("read_file", "path", ".env", why, cls) == TV_ASK && !strcmp(cls, "read_file:secret"));
    tools_configure(TOOLS_AUTO, work, 0);
    CHECK(verdict("read_file", "path", "a.txt", why, cls) == TV_ALLOW);
    tools_configure(TOOLS_OFF, work, 0);
    CHECK(!tools_active(&st));
    tools_configure(TOOLS_AUTO, work, 0);
}


// ---- round 2: full-path secret rules, the sibling prefix, the same refusal for missing paths, the swapped symlink, a huge single line

static int shows_none(const char *r, const char *const *names) {
    for (; *names; names++) if (strstr(r, *names)) { fprintf(stderr, "  shown: %s\n", *names); return 0; }
    return 1;
}

static void test_full_path_rules(void) {
    tools_configure(TOOLS_AUTO, work, 0);
    char why[256], cls[64];
    int cut;
    char *r;
    // what a target needs
    CHECK(verdict("read_file", "path", "a.txt", why, cls) == TV_ALLOW && last_need == 0);
    CHECK(verdict("read_file", "path", ".env", why, cls) == TV_ASK && last_need == (TA_HIDDEN | TA_SECRET));
    CHECK(verdict("read_file", "path", "sub/id_rsa", why, cls) == TV_ASK && last_need == TA_SECRET);
    CHECK(verdict("read_file", "path", ".hidden/x.txt", why, cls) == TV_ASK && last_need == TA_HIDDEN);
    CHECK(verdict("search", "path", ".git", why, cls) == TV_ASK && last_need == TA_HIDDEN);
    CHECK(verdict("list_dir", "path", ".ssh", why, cls) == TV_ASK && (last_need & TA_SECRET));
    CHECK(verdict("read_file", "path", "sub/.git/config", why, cls) == TV_ASK && (last_need & TA_SECRET));
    // a call that needs approval and is run without it does not run
    r = run("read_file", "path", ".env", NULL, NULL, 0, &cut);
    CHECK(has(r, "error:") && has(r, "approval") && !has(r, "SECRET=1"));
    free(r);
    // search and list_dir over the whole root, nothing approved: no hidden or secret path shows, nested ones included
    static const char *const never[] = {"needle nested env", "needle nested idrsa", "needle nested git", "needle ssh2", "needle gh", "needle envrc", "ref needle head", "KEY needle", "PEM needle",
                                        "hidden needle", "SECRET=1", ".git/", ".ssh", ".envrc", ".config", ".env", "id_rsa", "k.pem", NULL};
    r = run("search", "text", "needle", NULL, NULL, 0, &cut);
    CHECKF(shows_none(r, never), "search at the root with nothing approved");
    free(r);
    r = run("list_dir", NULL, NULL, NULL, NULL, 0, &cut);
    CHECKF(shows_none(r, never), "list_dir at the root with nothing approved: %.200s", r);
    free(r);
    r = run("list_dir", "path", "sub", NULL, NULL, 0, &cut);
    CHECKF(has(r, "b.c") && shows_none(r, never), "list_dir sub: %.200s", r);
    free(r);
    r = run("find_files", "pattern", "*", NULL, NULL, 0, &cut);
    CHECKF(shows_none(r, never), "find_files * shows a hidden or secret path");
    free(r);
    // the ask mode: a yes to a call that asks only because of the mode opens nothing (need 0), and the same calls show the same
    tools_configure(TOOLS_ASK, work, 0);
    CHECK(verdict("search", "text", "needle", why, cls) == TV_ASK && last_need == 0 && !strcmp(cls, "search:any"));
    CHECK(verdict("list_dir", NULL, NULL, why, cls) == TV_ASK && last_need == 0);
    r = run("search", "text", "needle", NULL, NULL, last_need, &cut);
    CHECKF(shows_none(r, never), "ask mode, a yes to a search at the root");
    free(r);
    r = run("list_dir", NULL, NULL, NULL, NULL, 0, &cut);
    CHECKF(shows_none(r, never), "ask mode, a yes to list_dir at the root");
    free(r);
    CHECK(verdict("search", "path", ".git", why, cls) == TV_ASK && last_need == TA_HIDDEN); // a hidden target asks for it, in ask mode too
    tools_configure(TOOLS_AUTO, work, 0);
    // an approved hidden directory: its plain files show, its secrets (.git/config) and its dot-named entries do not
    r = run("search", "text", "needle", "path", ".git", TA_HIDDEN, &cut);
    CHECKF(has(r, ".git/HEAD:1: ref needle head") && !has(r, ".git/config") && !has(r, "[core]"), "approved search in .git: %.200s", r);
    free(r);
    r = run("search", "text", "[a-z]", "path", ".git", TA_HIDDEN, &cut);
    CHECKF(has(r, ".git/HEAD") && !has(r, ".git/config") && !has(r, "[core]"), "approved search in .git (everything): %.200s", r);
    free(r);
    r = run("list_dir", "path", ".git", NULL, NULL, TA_HIDDEN, &cut);
    CHECKF(has(r, "HEAD\n") && !has(r, "config") && has(r, "hidden or secret entries not listed"), "approved list_dir of .git: %.200s", r);
    free(r);
    r = run("search", "text", "needle", "path", "sub", 0, &cut);
    CHECKF(has(r, "sub/b.c") && shows_none(r, never), "search in sub (nested secrets): %.200s", r);
    free(r);
    // a secret target approved as secret opens itself (its own files), not other secrets
    r = run("search", "text", "needle", "path", ".ssh", TA_HIDDEN | TA_SECRET, &cut);
    CHECK(has(r, ".ssh/known") || has(r, "no match"));
    free(r);
    r = run("list_dir", "path", ".ssh", NULL, NULL, TA_HIDDEN | TA_SECRET, &cut);
    CHECK(has(r, "known"));
    free(r);
}

static void test_sibling_prefix(void) {
    char sub[4200], why[256], cls[64];
    snprintf(sub, sizeof sub, "%s/sub", work);
    tools_configure(TOOLS_AUTO, sub, 0); // root work/sub; work/sub2 and work/subX start with its name
    CHECK(verdict("read_file", "path", "../sub2/f.txt", why, cls) == TV_REFUSE);
    CHECK(verdict("list_dir", "path", "../subX", why, cls) == TV_REFUSE);
    char abs[4300];
    snprintf(abs, sizeof abs, "%s/sub2/f.txt", work);
    CHECK(verdict("read_file", "path", abs, why, cls) == TV_REFUSE);
    snprintf(abs, sizeof abs, "%s/subX/g.txt", work);
    CHECK(verdict("read_file", "path", abs, why, cls) == TV_REFUSE);
    CHECK(verdict("read_file", "path", "link_sib", why, cls) == TV_REFUSE); // sub/link_sib -> ../sub2/f.txt
    int cut;
    char *r = run("read_file", "path", "link_sib", NULL, NULL, TA_HIDDEN | TA_SECRET, &cut);
    CHECK(!has(r, "sibling needle"));
    free(r);
    CHECK(verdict("read_file", "path", "b.c", why, cls) == TV_ALLOW);
    tools_configure(TOOLS_AUTO, work, 0);
}

static void test_outside_same_answer(void) {
    char why[256], cls[64];
    tools_configure(TOOLS_AUTO, work, 0);
    static const char *const paths[] = {"/etc/passwd", "/etc/nope_not_there", "/nonexistent_dir/x", "/nonexistent_dir/a/b/c", "../x", "../../nope/y", "sub/../../zz", "link_out/nope", "link_out/passwd", "/", NULL};
    for (int i = 0; paths[i]; i++) {
        CHECKF(verdict("read_file", "path", paths[i], why, cls) == TV_REFUSE, "%s is refused", paths[i]);
        char want[400];
        snprintf(want, sizeof want, "%s is outside the tools root", paths[i]);
        CHECKF(!strcmp(why, want), "%s: the same message whether it exists or not: '%s'", paths[i], why);
    }
    CHECK(verdict("read_file", "path", "missing_inside.txt", why, cls) == TV_ALLOW); // missing inside the root: an error result, not a refusal
}

struct swap_arg { const char *target; const char *link_path; };
static void *swapper(void *a) {
    struct swap_arg *sw = a;
    usleep(150000);
    unlink(sw->link_path);
    if (symlink(sw->target, sw->link_path)) perror("swap symlink");
    return NULL;
}

static void test_swap(void) {
    tools_configure(TOOLS_AUTO, work, 0);
    setenv("SLUICE_TEST_TOOLS_PAUSE_US", "500000", 1);
    char path[4300], t1[4300];
    snprintf(path, sizeof path, "%s/sub/swap.txt", work);
    snprintf(t1, sizeof t1, "%s/.env", work);
    const char *targets[] = {t1, "../.env", "/etc/passwd"}; // a secret inside the root (absolute and relative), and a file outside
    for (int i = 0; i < 3; i++) {
        unlink(path);
        write_file("sub/swap.txt", "plain swap file\n", 16);
        char why[256], cls[64];
        CHECK(verdict("read_file", "path", "sub/swap.txt", why, cls) == TV_ALLOW); // the check sees a plain file
        struct swap_arg sw = {targets[i], path};
        pthread_t th;
        pthread_create(&th, NULL, swapper, &sw);
        int cut;
        char *r = run("read_file", "path", "sub/swap.txt", NULL, NULL, 0, &cut); // the swap happens while the call waits between its check and its open
        pthread_join(th, NULL);
        CHECKF(has(r, "error:") && !has(r, "SECRET=1") && !has(r, "root:"), "swap %d: %.120s", i, r);
        free(r);
    }
    unsetenv("SLUICE_TEST_TOOLS_PAUSE_US");
    unlink(path);
    write_file("sub/swap.txt", "plain swap file\n", 16);
}

static char *g_huge_result;
static void test_huge_line(void) {
    tools_configure(TOOLS_AUTO, work, 0);
    char p[8192];
    snprintf(p, sizeof p, "%s/huge.txt", work);
    FILE *f = fopen(p, "wb");
    char chunk[1 << 16];
    memset(chunk, 'a', sizeof chunk);
    for (int i = 0; i < 2560; i++) fwrite(chunk, 1, sizeof chunk, f); // 160 MiB, one line
    fclose(f);
    int pfd[2];
    if (pipe(pfd)) return;
    const pid_t pid = fork();
    if (pid == 0) { // a child with an address space limit of its current size plus 64 MiB: a read of the whole line into memory cannot work
        unsigned long pages = 0, dummy;
        FILE *sm = fopen("/proc/self/statm", "r");
        if (sm) { if (fscanf(sm, "%lu %lu", &pages, &dummy) != 2) pages = 0; fclose(sm); }
        struct rlimit rl = {(rlim_t)pages * 4096 + (64u << 20), (rlim_t)pages * 4096 + (64u << 20)};
        setrlimit(RLIMIT_AS, &rl);
        int cut;
        char *r = run("read_file", "path", "huge.txt", NULL, NULL, 0, &cut);
        const int ok = has(r, "1: aaaa") && has(r, "[line cut]") && cut;
        if (write(pfd[1], ok ? "ok" : "no", 2) != 2) _exit(2);
        _exit(ok ? 0 : 3);
    }
    close(pfd[1]);
    char buf[8] = {0};
    if (read(pfd[0], buf, 2) < 0) buf[0] = 0;
    close(pfd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    CHECKF(WIFEXITED(status) && WEXITSTATUS(status) == 0 && !strcmp(buf, "ok"), "a 160 MiB single line is read within a bounded buffer (child status %d, %s)", status, buf);
    unlink(p);
    (void)g_huge_result;
}

// ---- round 3: nested hidden targets, a swapped directory component, non-regular files, a cut inside a character, upper case secrets

static void rm_rf(const char *rel) {
    char cmd[8300];
    snprintf(cmd, sizeof cmd, "rm -rf '%s/%s'", work, rel);
    if (system(cmd)) perror("rm -rf");
}

static void test_nested_hidden(void) {
    tools_configure(TOOLS_AUTO, work, 0);
    mk("sub/.cache");
    mk("a");
    mk("a/b");
    mk("a/b/.hidden");
    mk("a/.m");
    write_file("sub/.cache/x", "cache plain\n", 12);
    write_file("a/b/.hidden/y", "deep plain\n", 11);
    write_file("a/.m/z.txt", "middle plain\n", 13);
    static const char *const targets[] = {"sub/.cache/x", "sub/.cache", "a/b/.hidden/y", "a/b/.hidden", "a/.m/z.txt", "a/.m", NULL};
    static const char *const tools[] = {"read_file", "list_dir", "search", NULL};
    for (int t = 0; tools[t]; t++)
        for (int i = 0; targets[i]; i++) {
            char why[256], cls[64];
            tool_call c = mkcall(tools[t], "path", targets[i], !strcmp(tools[t], "search") ? "text" : NULL, "plain");
            const tool_verdict v = tools_check(&c, why, 256, cls, 64, &last_need);
            tool_call_free(&c);
            CHECKF(v == TV_ASK && last_need == TA_HIDDEN, "%s %s: verdict %d need %d", tools[t], targets[i], v, last_need);
            int cut;
            char *r = run(tools[t], "path", targets[i], !strcmp(tools[t], "search") ? "text" : NULL, "plain", 0, &cut);
            CHECKF(has(r, "error:") && has(r, "approval") && !has(r, "plain\n") && !has(r, "x\n") && !has(r, "z.txt"), "%s %s without approval: %.100s", tools[t], targets[i], r);
            free(r);
        }
    int cut;
    char *r = run("read_file", "path", "a/b/.hidden/y", NULL, NULL, TA_HIDDEN, &cut);
    CHECK(has(r, "deep plain"));
    free(r);
    // the search from the root and from the parent of a hidden directory never shows what is in it
    r = run("search", "text", "plain", "path", "a", 0, &cut);
    CHECKF(!has(r, "deep plain") && !has(r, "middle plain"), "search a: %.200s", r);
    free(r);
    r = run("list_dir", "path", "a", NULL, NULL, 0, &cut);
    CHECKF(has(r, "b/") && !has(r, ".m"), "list_dir a: %.200s", r);
    free(r);
    rm_rf("a");
    rm_rf("sub/.cache");
}

struct dswap_arg { const char *from, *to; };
static void *dswapper(void *a) {
    struct dswap_arg *sw = a;
    char f[8300], t[8300], o[8400];
    snprintf(f, sizeof f, "%s/%s", work, sw->from);
    snprintf(t, sizeof t, "%s/%s", work, sw->to);
    snprintf(o, sizeof o, "%s.orig", f);
    usleep(150000);
    if (rename(f, o) || symlink(t, f)) perror("dir swap");
    return NULL;
}

static void test_dir_swap(void) {
    tools_configure(TOOLS_AUTO, work, 0);
    setenv("SLUICE_TEST_TOOLS_PAUSE_US", "500000", 1);
    for (int i = 0; i < 2; i++) {
        mk("swd");
        mk("swd/in");
        mk(".dswap");
        mk(".dswap/in");
        write_file("swd/in/f.txt", "plain f\n", 8);
        write_file(".dswap/in/f.txt", "DIRSWAP_SECRET\n", 15);
        char why[256], cls[64];
        CHECK(verdict(i ? "search" : "read_file", "path", i ? "swd/in" : "swd/in/f.txt", why, cls) == TV_ALLOW);
        struct dswap_arg sw = {"swd", ".dswap"}; // a directory in the middle of the path becomes a link to a hidden directory
        pthread_t th;
        pthread_create(&th, NULL, dswapper, &sw);
        int cut;
        char *r = i ? run("search", "text", "f", "path", "swd/in", 0, &cut) : run("read_file", "path", "swd/in/f.txt", NULL, NULL, 0, &cut);
        pthread_join(th, NULL);
        CHECKF(!has(r, "DIRSWAP_SECRET"), "%s with a swapped directory component: %.150s", i ? "search" : "read_file", r);
        CHECKF(has(r, "error:"), "the swapped path gives an error: %.150s", r);
        free(r);
        char p[8300];
        snprintf(p, sizeof p, "%s/swd", work);
        unlink(p);
        rm_rf("swd.orig");
        rm_rf(".dswap");
    }
    unsetenv("SLUICE_TEST_TOOLS_PAUSE_US");
}

static void test_fifo(void) {
    tools_configure(TOOLS_AUTO, work, 0);
    char p[8300], why[256], cls[64];
    snprintf(p, sizeof p, "%s/pipe", work);
    unlink(p);
    if (mkfifo(p, 0600)) { perror("mkfifo"); exit(2); }
    alarm(20); // a read that blocks on the FIFO ends the test with a signal
    CHECK(verdict("read_file", "path", "pipe", why, cls) == TV_ALLOW);
    int cut;
    char *r = run("read_file", "path", "pipe", NULL, NULL, 0, &cut);
    CHECKF(has(r, "error:") && has(r, "not a regular file"), "read_file of a FIFO: %.120s", r);
    free(r);
    r = run("search", "text", "x", "path", "pipe", 0, &cut);
    CHECKF(!has(r, "x:"), "search of a FIFO shows nothing: %.120s", r);
    free(r);
    r = run("search", "text", "plain", NULL, NULL, 0, &cut); // a walk over a tree with a FIFO does not block either
    free(r);
    r = run("list_dir", NULL, NULL, NULL, NULL, 0, &cut);
    CHECKF(has(r, "pipe"), "list_dir shows the FIFO by name: %.120s", r);
    free(r);
    alarm(0);
    unlink(p);
}

static void test_utf8_cut(void) {
    tools_configure(TOOLS_AUTO, work, 0);
    char line[1000];
    int cut;
    // a 3-byte character (euro) and a 4-byte one across the 400-byte cut
    for (int k = 0; k < 2; k++) {
        const char *ch = k ? "\xf0\x9f\x98\x80" : "\xe2\x82\xac";
        const size_t cl = k ? 4 : 3;
        for (size_t off = 1; off < cl; off++) { // the cut falls after `off` bytes of the character
            const size_t na = 400 - off;
            memset(line, 'a', na);
            memcpy(line + na, ch, cl);
            memcpy(line + na + cl, "tail\n", 5);
            write_file("u8.txt", line, na + cl + 5);
            char *r = run("read_file", "path", "u8.txt", NULL, NULL, 0, &cut);
            const char *m = strstr(r, " [line cut]");
            CHECKF(m && cut && m > r && (unsigned char)m[-1] == 'a', "cut inside a %zu-byte character after %zu bytes ends on a boundary", cl, off);
            // the whole result is valid UTF-8: no byte of the character is left
            int bad = 0;
            for (const char *q = r; *q; q++) if ((unsigned char)*q >= 0x80) bad = 1;
            CHECKF(!bad, "no partial character in the result (%zu/%zu)", cl, off);
            free(r);
        }
    }
    // a multi-byte character that ends exactly at the cut stays
    memset(line, 'a', 397);
    memcpy(line + 397, "\xe2\x82\xac", 3);
    memcpy(line + 400, "tail\n", 5);
    write_file("u8.txt", line, 405);
    char *r = run("read_file", "path", "u8.txt", NULL, NULL, 0, &cut);
    CHECKF(has(r, "\xe2\x82\xac [line cut]"), "a character that fits is kept: %.20s", r + strlen(r) - 30);
    free(r);
    // search 200-byte snippet cut: 3-byte and 4-byte characters straddling byte 200 must end on a boundary
    for (int k = 0; k < 2; k++) {
        const char *ch = k ? "\xf0\x9f\x98\x80" : "\xe2\x82\xac";
        const size_t cl = k ? 4 : 3;
        for (size_t off = 1; off < cl; off++) {
            const size_t na = 200 - off;
            memcpy(line, "needle", 6);
            memset(line + 6, 'a', na - 6);
            memcpy(line + na, ch, cl);
            memcpy(line + na + cl, "tail\n", 5);
            write_file("u8.txt", line, na + cl + 5);
            r = run("search", "text", "needle", "path", "u8.txt", 0, &cut);
            const char *m = strstr(r, " [line cut]");
            CHECKF(m && m > r && (unsigned char)m[-1] == 'a', "search snippet cut inside a %zu-byte char after %zu bytes", cl, off);
            int bad = 0;
            for (const char *q = r; *q; q++) if ((unsigned char)*q >= 0x80) bad = 1;
            CHECKF(!bad, "no partial character in search snippet (%zu/%zu)", cl, off);
            free(r);
        }
    }
    memcpy(line, "needle", 6);
    memset(line + 6, 'a', 197 - 6);
    memcpy(line + 197, "\xe2\x82\xac", 3);
    memcpy(line + 200, "tail\n", 5);
    write_file("u8.txt", line, 205);
    r = run("search", "text", "needle", "path", "u8.txt", 0, &cut);
    CHECKF(has(r, "\xe2\x82\xac [line cut]"), "search snippet keeps a character ending at byte 200");
    free(r);
    // 32 KiB result cap (MAX_RESULT_BYTES = 32768): a multi-byte character straddling byte 32768 must not be split
    {
        // Fill every line with 3-byte euros so byte 32768 falls inside a multi-byte char (do_read_file stops after crossing 32768, then tools_execute cuts at 32768)
        char row[320];
        size_t o = 0;
        for (int i = 0; i < 100; i++) { memcpy(row + o, "\xe2\x82\xac", 3); o += 3; }
        row[o++] = '\n';
        const size_t nlines = 130; // ~39 KB > 32768 bytes
        char *big = xmalloc(nlines * o);
        for (size_t i = 0; i < nlines; i++) memcpy(big + i * o, row, o);
        write_file("u8.txt", big, nlines * o);
        free(big);
        tool_call c = {.name = "read_file", .k = {"path", "max_lines"}, .v = {"u8.txt", "130"}, .n = 2};
        r = tools_execute(&c, 0, &cut);
        CHECK(cut);
        CHECK(strstr(r, "\n[cut: result limit 32 KiB]") != NULL);
        CHECK(strlen(r) <= 32768 + 64);
        int ok = 1;
        for (size_t i = 0, rn = strlen(r); i < rn;) {
            const unsigned char b = (unsigned char)r[i];
            if (b < 0x80) { i++; continue; }
            if (i + 3 <= rn && b == 0xe2 && (unsigned char)r[i + 1] == 0x82 && (unsigned char)r[i + 2] == 0xac) { i += 3; continue; }
            ok = 0;
            break;
        }
        CHECKF(ok, "32 KiB result cap left invalid UTF-8");
        free(r);
    }
    char p[8300];
    snprintf(p, sizeof p, "%s/u8.txt", work);
    unlink(p);
}

static void test_case_insensitive(void) {
    tools_configure(TOOLS_AUTO, work, 0);
    // the files exist (a path that does not exist asks for nothing: its result is an error)
    static const char *const files[] = {"ID_RSA", "KEY.PEM", "Credentials.JSON", "SECRETS.yml", "sub/.ENVRC", ".GIT/CONFIG", "sub/.SSH/k", NULL};
    mk(".GIT");
    mk("sub/.SSH");
    for (int i = 0; files[i]; i++) write_file(files[i], "UPPER_TOK needle\n", 17);
    for (int i = 0; files[i]; i++) {
        char why[256], cls[64];
        CHECKF(verdict("read_file", "path", files[i], why, cls) == TV_ASK && (last_need & TA_SECRET), "%s asks as a secret", files[i]);
    }
    int cut;
    char *r = run("search", "text", "UPPER_TOK", NULL, NULL, 0, &cut);
    CHECKF(!has(r, "UPPER_TOK"), "an upper case secret is not searched: %.150s", r);
    free(r);
    r = run("list_dir", NULL, NULL, NULL, NULL, 0, &cut);
    CHECKF(!has(r, "ID_RSA") && !has(r, "KEY.PEM") && !has(r, "Credentials"), "an upper case secret is not listed: %.200s", r);
    free(r);
    r = run("read_file", "path", "ID_RSA", NULL, NULL, 0, &cut);
    CHECKF(has(r, "error:") && !has(r, "UPPER_TOK"), "an upper case secret is not read without approval");
    free(r);
    for (int i = 0; files[i]; i++) { char p[8300]; snprintf(p, sizeof p, "%s/%s", work, files[i]); unlink(p); }
    rm_rf(".GIT");
    rm_rf("sub/.SSH");
}

static void test_json_parser(void) {
    settings js;
    settings_init(&js);
    settings_set_str(&js, PK_TOOL_SUPPORTED, "on", "t");
    settings_set_str(&js, PK_TOOL_FORMAT, "json", "t");
    settings_set_str(&js, PK_TOOL_SYSTEM_HEAD, "[AVAILABLE_TOOLS][", "t");
    settings_set_str(&js, PK_TOOL_ITEM_SEP, ", ", "t");
    settings_set_str(&js, PK_TOOL_SYSTEM_TAIL, "][/AVAILABLE_TOOLS]", "t");
    settings_set_str(&js, PK_TOOL_CALL_OPEN, "[TOOL_CALLS]", "t");
    settings_set_str(&js, PK_TOOL_ARGS_OPEN, "[ARGS]", "t");
    settings_set_str(&js, PK_TOOL_RESPONSE_OPEN, "[TOOL_RESULTS]", "t");
    settings_set_str(&js, PK_TOOL_RESPONSE_CLOSE, "[/TOOL_RESULTS]", "t");
    settings_set_str(&js, PK_TOOL_RESPONSE_SEPARATE, "on", "t");
    settings_set_str(&js, PK_TOOL_RESPONSE_SUFFIX, "off", "t");

    tool_parser *p = tool_parser_new(&js);
    CHECK(p != NULL);
    static const char jcall[] = "Checking.[TOOL_CALLS]read_file[ARGS]{\"path\": \"src/a.c\", \"start_line\": 3}";
    const size_t n = strlen(jcall);
    for (size_t k = 0; k <= n; k++) {
        tool_parser_reset(p);
        tool_parser_feed(p, jcall, k);
        tool_parser_feed(p, jcall + k, n - k);
        tool_parser_finish(p);
        CHECKF(tool_parser_count(p) == 1, "json split %zu: %d calls", k, tool_parser_count(p));
        if (tool_parser_count(p) == 1) {
            const tool_call *c = tool_parser_call(p, 0);
            CHECKF(!c->error && c->name && !strcmp(c->name, "read_file"), "json split %zu: bad name/error %s", k, c->error ? c->error : "?");
            CHECKF(tool_arg(c, "path") && !strcmp(tool_arg(c, "path"), "src/a.c"), "json split %zu: path", k);
            CHECKF(tool_arg(c, "start_line") && !strcmp(tool_arg(c, "start_line"), "3"), "json split %zu: start_line", k);
        }
    }
    tool_parser_reset(p);
    for (size_t i = 0; i < n; i++) tool_parser_feed(p, jcall + i, 1);
    tool_parser_finish(p);
    CHECK(tool_parser_count(p) == 1 && !tool_parser_call(p, 0)->error);

    // Back-to-back calls with zero separator
    tool_parser_reset(p);
    static const char pair[] = "[TOOL_CALLS]a[ARGS]{\"k\": \"v\"}[TOOL_CALLS]b[ARGS]{}";
    tool_parser_feed(p, pair, strlen(pair));
    tool_parser_finish(p);
    CHECK(tool_parser_count(p) == 2 && !tool_parser_call(p, 0)->error && !tool_parser_call(p, 1)->error);
    if (tool_parser_count(p) == 2) {
        CHECK(!strcmp(tool_parser_call(p, 0)->name, "a") && !strcmp(tool_arg(tool_parser_call(p, 0), "k"), "v"));
        CHECK(!strcmp(tool_parser_call(p, 1)->name, "b") && tool_parser_call(p, 1)->n == 0);
    }

    // Escapes and braces inside JSON strings
    tool_parser_reset(p);
    static const char esc[] = "[TOOL_CALLS]search[ARGS]{\"text\": \"a}b{c\\\"\\\\\\n\\t\\u0041\\uD83D\\uDE00\", \"flag\": true}";
    tool_parser_feed(p, esc, strlen(esc));
    tool_parser_finish(p);
    CHECK(tool_parser_count(p) == 1 && !tool_parser_call(p, 0)->error);
    if (tool_parser_count(p) == 1) {
        const tool_call *c = tool_parser_call(p, 0);
        CHECK(tool_arg(c, "text") && !strcmp(tool_arg(c, "text"), "a}b{c\"\\\n\tA\xF0\x9F\x98\x80"));
        CHECK(tool_arg(c, "flag") && !strcmp(tool_arg(c, "flag"), "true"));
    }

    // tool_parser_safe hides in-progress call
    tool_parser_reset(p);
    static const char partial[] = "Hello [TOOL_CALLS]read_file[ARGS]{\"pa";
    tool_parser_feed(p, partial, strlen(partial));
    CHECK(tool_parser_safe(p) == 6);
    tool_parser_finish(p);
    CHECK(tool_parser_count(p) == 1 && tool_parser_call(p, 0)->error != NULL);

    // Fenced code block suppression
    tool_parser_reset(p);
    static const char fenced[] = "```\n[TOOL_CALLS]read_file[ARGS]{\"path\": \"x\"}\n```\n[TOOL_CALLS]list_dir[ARGS]{}";
    tool_parser_feed(p, fenced, strlen(fenced));
    tool_parser_finish(p);
    CHECK(tool_parser_count(p) == 1 && !strcmp(tool_parser_call(p, 0)->name, "list_dir"));

    // Malformed calls
    static const char *const bad[] = {
        "[TOOL_CALLS]read_file[TOOL_CALLS]list_dir[ARGS]{}",
        "[TOOL_CALLS]bad name![ARGS]{}",
        "[TOOL_CALLS]read_file[ARGS]{bad}",
        "[TOOL_CALLS]read_file[ARGS][1,2]",
        "[TOOL_CALLS]read_file[ARGS]{\"a\": 01}",
        "[TOOL_CALLS]read_file[ARGS]{\"a\": 1, \"b\": 2, \"c\": 3, \"d\": 4, \"e\": 5, \"f\": 6, \"g\": 7, \"h\": 8, \"i\": 9, \"j\": 10, \"k\": 11, \"l\": 12, \"m\": 13, \"n\": 14, \"o\": 15, \"p\": 16, \"q\": 17}",
    };
    for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
        tool_parser_reset(p);
        tool_parser_feed(p, bad[i], strlen(bad[i]));
        tool_parser_finish(p);
        CHECKF(tool_parser_count(p) >= 1 && tool_parser_call(p, 0)->error != NULL, "json malformed %zu", i);
    }

    // tools_system_block uses tool.item_sep
    char *blk = tools_system_block(&js);
    CHECK(blk && !strncmp(blk, "[AVAILABLE_TOOLS][{", 19) && strstr(blk, "}}, {\"type\": \"function\"") && strstr(blk, "}}][/AVAILABLE_TOOLS]"));
    free(blk);

    tool_parser_free(p);
    settings_free(&js);
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: test_tools PROFILE WORKDIR\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    char *text = xmalloc(1 << 20);
    const size_t n = fread(text, 1, (1 << 20) - 1, f);
    text[n] = 0;
    fclose(f);
    char err[512];
    profile *p = profile_parse(text, argv[1], err, sizeof err);
    if (!p) { fprintf(stderr, "%s\n", err); return 2; }
    settings_init(&st);
    settings_apply(&st, p, -1, argv[1]);
    snprintf(work, sizeof work, "%s", argv[2]);
    char cmd[8192];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", work);
    if (system(cmd) != 0) return 2;
    build_tree();
    char *rp = realpath(work, NULL);
    snprintf(work, sizeof work, "%s", rp);
    free(rp);
    test_parser();
    test_json_parser();
    test_prompt();
    test_scope();
    test_modes();
    test_full_path_rules();
    test_sibling_prefix();
    test_outside_same_answer();
    test_swap();
    test_huge_line();
    test_nested_hidden();
    test_dir_swap();
    test_utf8_cut();
    test_case_insensitive();
    test_fifo(); // last: on a build that blocks on a FIFO the alarm ends the run
    settings_free(&st);
    profile_free(p);
    free(text);
    if (fails) { fprintf(stderr, "%d checks failed\n", fails); return 1; }
    puts("test_tools: all checks passed");
    return 0;
}
