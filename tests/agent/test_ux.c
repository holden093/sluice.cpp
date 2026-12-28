// Unit tests for Agent UX helpers: slash completion, @file completion (including secret/out-of-root filtering),
// fenced code block extraction, and OSC 52 base64 encoding.
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "complete.h"
#include "paths.h"

static int checks, failures;

static int check(int ok, const char *what, int line) {
    checks++;
    if (!ok) {
        failures++;
        printf("FAIL line %d: %s\n", line, what);
    }
    return ok;
}
#define CHECK(x) check(!!(x), #x, __LINE__)

static int has_label(const ac_list *l, const char *label) {
    for (size_t i = 0; i < l->n; i++)
        if (!strcmp(l->items[i].label, label)) return 1;
    return 0;
}

static void write_file(const char *path, const char *content) {
    FILE *f = fopen(path, "w");
    assert(f != NULL);
    fputs(content, f);
    fclose(f);
}

static void test_slash_completion(void) {
    ac_list l;
    ac_compute(&l, "/", 1, 1, NULL);
    CHECK(l.kind == AC_SLASH && l.n >= 8);
    CHECK(has_label(&l, "/help") && has_label(&l, "/copy") && has_label(&l, "/quit"));

    ac_compute(&l, "/co", 3, 3, NULL);
    CHECK(l.kind == AC_SLASH && l.n == 2);
    CHECK(has_label(&l, "/copy") && has_label(&l, "/compact"));

    ac_compute(&l, "/theme ", 7, 7, NULL);
    CHECK(l.kind == AC_SLASH_ARG && l.n == 3);
    CHECK(has_label(&l, "dark") && has_label(&l, "light") && has_label(&l, "auto"));

    ac_compute(&l, "/theme l", 8, 8, NULL);
    CHECK(l.kind == AC_SLASH_ARG && l.n == 1 && has_label(&l, "light"));

    ac_compute(&l, "/copy ", 6, 6, NULL);
    CHECK(l.kind == AC_SLASH_ARG && l.n == 1 && has_label(&l, "code"));

    ac_compute(&l, "/nothing", 8, 8, NULL);
    CHECK(l.kind == AC_NONE && l.n == 0);

    // Non-leading slash is not a slash command.
    ac_compute(&l, "see /co", 7, 7, NULL);
    CHECK(l.kind == AC_NONE && l.n == 0);
}

static void test_file_completion(const char *work) {
    char root[PATH_MAX], outside[PATH_MAX], p[PATH_MAX + 64];
    snprintf(root, sizeof root, "%s/proj", work);
    snprintf(outside, sizeof outside, "%s/outside", work);
    char rm[PATH_MAX * 2 + 32];
    snprintf(rm, sizeof rm, "rm -rf '%s' '%s'", root, outside);
    assert(system(rm) == 0);

    assert(!mkdir(work, 0755) || access(work, W_OK) == 0);
    assert(!mkdir(root, 0755));
    assert(!mkdir(outside, 0755));
    snprintf(p, sizeof p, "%s/src", root);
    assert(!mkdir(p, 0755));
    snprintf(p, sizeof p, "%s/.git", root);
    assert(!mkdir(p, 0755));
    snprintf(p, sizeof p, "%s/.ssh", root);
    assert(!mkdir(p, 0755));

    snprintf(p, sizeof p, "%s/README.md", root);
    write_file(p, "hi\n");
    snprintf(p, sizeof p, "%s/src/main.c", root);
    write_file(p, "int main(void){return 0;}\n");
    snprintf(p, sizeof p, "%s/src/util.h", root);
    write_file(p, "#pragma once\n");
    snprintf(p, sizeof p, "%s/.env", root);
    write_file(p, "SECRET=123\n");
    snprintf(p, sizeof p, "%s/id_rsa", root);
    write_file(p, "KEY\n");
    snprintf(p, sizeof p, "%s/.git/config", root);
    write_file(p, "[core]\n");
    snprintf(p, sizeof p, "%s/.ssh/id_ed25519", root);
    write_file(p, "PRIV\n");
    snprintf(p, sizeof p, "%s/escape.txt", outside);
    write_file(p, "OUTSIDE\n");

    // Symlink pointing outside project root, and symlink pointing to a secret file.
    char link[PATH_MAX + 64];
    snprintf(link, sizeof link, "%s/link_out.txt", root);
    assert(!symlink(p, link));
    char env_path[PATH_MAX + 64];
    snprintf(env_path, sizeof env_path, "%s/.env", root);
    snprintf(link, sizeof link, "%s/link_env.txt", root);
    assert(!symlink(env_path, link));

    char err[256] = "";
    CHECK(!agent_project_set(root, err, sizeof err));

    ac_list l;
    // Empty @ query lists safe files/dirs, never secrets, .git, or escaping symlinks.
    ac_compute(&l, "@", 1, 1, root);
    CHECK(l.kind == AC_FILE && l.n >= 3);
    CHECK(has_label(&l, "README.md"));
    CHECK(has_label(&l, "src/"));
    CHECK(has_label(&l, "src/main.c"));
    CHECK(!has_label(&l, ".env"));
    CHECK(!has_label(&l, ".git/"));
    CHECK(!has_label(&l, ".git/config"));
    CHECK(!has_label(&l, ".ssh/"));
    CHECK(!has_label(&l, "id_rsa"));
    CHECK(!has_label(&l, "link_out.txt"));
    CHECK(!has_label(&l, "link_env.txt"));

    // Explicit dot prefix still never leaks .git or secret files.
    ac_compute(&l, "check @.", 8, 8, root);
    CHECK(!has_label(&l, ".env"));
    CHECK(!has_label(&l, ".git/"));
    CHECK(!has_label(&l, ".git/config"));
    CHECK(!has_label(&l, ".ssh/id_ed25519"));

    // Path prefix matching.
    ac_compute(&l, "open @src/m", 11, 11, root);
    CHECK(l.kind == AC_FILE && l.n == 1);
    CHECK(has_label(&l, "src/main.c") && !strcmp(l.items[0].value, "@src/main.c"));
    CHECK(l.start == 5 && l.end == 11);

    // Traversal and absolute paths refused.
    ac_compute(&l, "@../outside/escape.txt", 22, 22, root);
    CHECK(l.kind == AC_NONE && l.n == 0);
    ac_compute(&l, "@/etc/passwd", 12, 12, root);
    CHECK(l.kind == AC_NONE && l.n == 0);
    ac_compute(&l, "@src/../README.md", 17, 17, root);
    CHECK(l.kind == AC_NONE && l.n == 0);

    // '@' inside a word (e.g. email address) does not trigger file completion.
    ac_compute(&l, "user@src", 8, 8, root);
    CHECK(l.kind == AC_NONE && l.n == 0);
}

static void test_code_extract(void) {
    const char *s = NULL;
    size_t n = 0;

    const char *none = "no code here\njust prose";
    CHECK(!extract_last_code_block(none, strlen(none), &s, &n));

    const char *one = "intro\n```c\nint a = 1;\nint b = 2;\n```\ndone";
    CHECK(extract_last_code_block(one, strlen(one), &s, &n));
    CHECK(n == strlen("int a = 1;\nint b = 2;") && !memcmp(s, "int a = 1;\nint b = 2;", n));

    const char *two = "```py\nfirst()\n```\ntext\n```sh\necho hi\n```\n";
    CHECK(extract_last_code_block(two, strlen(two), &s, &n));
    CHECK(n == strlen("echo hi") && !memcmp(s, "echo hi", n));

    const char *crlf = "```txt\r\nline1\r\nline2\r\n```\r\n";
    CHECK(extract_last_code_block(crlf, strlen(crlf), &s, &n));
    CHECK(n == strlen("line1\r\nline2") && !memcmp(s, "line1\r\nline2", n));

    const char *open = "```c\nint incomplete = 42;\n";
    CHECK(extract_last_code_block(open, strlen(open), &s, &n));
    CHECK(n == strlen("int incomplete = 42;") && !memcmp(s, "int incomplete = 42;", n));
}

static void test_osc52(void) {
    char *seq = NULL;
    size_t len = 0;

    CHECK(osc52_encode("", 0, &seq, &len) == -1);
    CHECK(osc52_encode("abc", OSC52_MAX_BYTES + 1, &seq, &len) == -2);

    // "hi" -> "aGk="
    CHECK(osc52_encode("hi", 2, &seq, &len) == 0);
    CHECK(len == strlen("\x1b]52;c;aGk=\x07"));
    CHECK(!strcmp(seq, "\x1b]52;c;aGk=\x07"));
    free(seq);

    // "hello\x1b[2J\x07" -> base64 contains no raw ESC or BEL in payload
    const char *evil = "hello\x1b[2J\x07";
    CHECK(osc52_encode(evil, strlen(evil), &seq, &len) == 0);
    CHECK(!strncmp(seq, "\x1b]52;c;", 7) && seq[len - 1] == '\x07');
    for (size_t i = 7; i < len - 1; i++) {
        const unsigned char c = (unsigned char)seq[i];
        CHECK((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' || c == '/' || c == '=');
    }
    free(seq);
}

static void test_help_text(void) {
    char *h = agent_help_text();
    CHECK(h != NULL);
    CHECK(strstr(h, "/copy") && strstr(h, "/help") && strstr(h, "/quit"));
    CHECK(strstr(h, "Ctrl+Z") && strstr(h, "Ctrl+W") && strstr(h, "Tab"));
    CHECK(strstr(h, "--mouse"));
    free(h);
}

int main(int argc, char **argv) {
    const char *work = argc > 1 ? argv[1] : "/tmp/sluice_test_ux";
    test_slash_completion();
    test_file_completion(work);
    test_code_extract();
    test_osc52();
    test_help_text();
    if (failures) {
        fprintf(stderr, "test_ux: %d/%d check(s) FAILED\n", failures, checks);
        return 1;
    }
    printf("test_ux: %d/%d checks passed\n", checks, checks);
    return 0;
}
