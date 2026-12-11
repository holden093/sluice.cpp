// What a grant of a hidden folder covers, as one table. The grant is made as the user makes it (a read answered with F),
// then every path is asked for and must RUN without a question, ASK again, or be REFUSED without a question. No screen.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "paths.h"
#include "toolrun.h"

#define SECRET "secret-content-5528"

static int failures, checks;
static int asked;
static tool_answer reply;

static tool_answer on_ask(void *user, const tool_question *q, char *reason, size_t n) {
    (void)user, (void)q;
    if (n) *reason = 0;
    asked++;
    return reply;
}

static int no_stop(void *user) {
    (void)user;
    return 0;
}

static void put(const char *root, const char *rel, const char *text) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", root, rel);
    for (char *p = path + strlen(root) + 1; (p = strchr(p, '/')); p++) {
        *p = 0;
        mkdir(path, 0700);
        *p = '/';
    }
    FILE *f = fopen(path, "w");
    if (!f) {
        perror(path);
        exit(1);
    }
    fputs(text, f);
    fclose(f);
}

static void link_to(const char *root, const char *rel, const char *target) {
    char path[4096];
    snprintf(path, sizeof path, "%s/%s", root, rel);
    unlink(path);
    if (symlink(target, path)) {
        perror(path);
        exit(1);
    }
}

typedef enum { RUN, ASK, REFUSE } expect;

typedef struct {
    const char *tool;  // "read_file" or "search" (for "inside" or what else the files hold)
    const char *path;  // a leading '@' stands for the project folder
    expect want;
    const char *gives;  // the result holds this (RUN), or says this (REFUSE, if given)
} row;

static void call(const char *tool, const char *root, const char *path, tool_grants *grants, tool_outcome *o) {
    char full[4096], args[4400];
    snprintf(full, sizeof full, "%s%s", *path == '@' ? root : "", *path == '@' ? path + 1 : path);
    snprintf(args, sizeof args, "{\"path\": \"%s\"%s}", full, strcmp(tool, "search") ? "" : ", \"text\": \"inside|ref\"");
    const tool_env env = {.stop = no_stop, .ask = on_ask, .grants = grants};
    tool_run(tool, args, &env, o);
}

static void table(const char *name, const char *root, tool_grants *grants, const row *rows, size_t n) {
    static const char *const words[] = {"RUN", "ASK", "REFUSE"};
    for (size_t i = 0; i < n; i++) {
        const row *r = &rows[i];
        tool_outcome o;
        asked = 0;
        reply = ANSWER_NO;
        const size_t before = grants->n;
        call(r->tool, root, r->path, grants, &o);
        const expect got = asked ? ASK : o.failed ? REFUSE : RUN;
        const char *result = o.result ? o.result : "";
        const int ok = got == r->want && grants->n == before && !strstr(result, SECRET) &&
                       (!r->gives || strstr(result, r->gives));
        checks++;
        if (!ok) failures++;
        printf("%s %-12s %-9s %-26s want %-6s got %-6s %.60s\n", ok ? "ok  " : "FAIL", name, r->tool, r->path, words[r->want],
               words[got], ok ? "" : result);
        tool_outcome_free(&o);
    }
}

// F on a read of this file: it must ask, name no more than its folder, and leave one grant of it
static void grant(const char *root, const char *file, const char *folder, tool_grants *grants) {
    tool_outcome o;
    asked = 0;
    reply = ANSWER_FOLDER;
    call("read_file", root, file, grants, &o);
    checks++;
    if (asked != 1 || o.failed || grants->n != 1 || strcmp(grants->g[0].folder, folder)) {
        failures++;
        printf("FAIL grant by %s: asked %d, folder %s\n", file, asked, grants->n ? grants->g[0].folder : "(none)");
    }
    tool_outcome_free(&o);
}

#define N(a) (sizeof(a) / sizeof *(a))

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    char root[2048], outside[2100], err[600], cmd[4300];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", argv[1]);
    if (system(cmd)) return 1;
    mkdir(argv[1], 0700);
    snprintf(cmd, sizeof cmd, "%s/project", argv[1]);
    mkdir(cmd, 0700);
    char *real = realpath(cmd, NULL);
    if (!real) return 1;
    snprintf(root, sizeof root, "%s", real);
    free(real);
    snprintf(outside, sizeof outside, "%s/../outside.txt", root);
    put(root, "../outside.txt", "inside nothing " SECRET "\n");

    put(root, ".conf/a.txt", "inside a\n");
    put(root, ".conf/sub/c.txt", "inside c\n");
    put(root, ".conf/sub/deep/er/d.txt", "inside d\n");
    put(root, ".conf/key.pem", "inside " SECRET "\n");
    put(root, ".conf/.env", "inside " SECRET "\n");
    put(root, ".conf/.git/x", "ref: inside\n");
    put(root, ".conf/sub/.GIT/x", "ref: inside\n");
    put(root, ".CONF/x", "inside upper\n");
    put(root, ".Conf/x", "inside mixed\n");
    put(root, "a/.conf/x", "inside elsewhere\n");
    put(root, ".conf2/x", "inside longer\n");
    put(root, ".conf.bak/x", "inside backup\n");
    put(root, ".con/x", "inside shorter\n");
    put(root, ".other/x", "inside other\n");
    put(root, "x", "inside plain\n");
    link_to(root, ".conf/to-other", "../.other/x");
    link_to(root, ".conf/to-plain", "../x");
    link_to(root, ".conf/to-outside", outside);
    link_to(root, ".conf/to-secret", "key.pem");
    link_to(root, "into", ".conf/a.txt");
    link_to(root, ".other/into", "../.conf/a.txt");
    link_to(root, "into-folder", ".conf");
    if (agent_project_set(root, err, sizeof err)) {
        printf("%s\n", err);
        return 1;
    }

    static const row of_conf[] = {
        // the folder and what is in it
        {"search", ".conf", RUN, "a.txt:1: inside a"},
        {"read_file", ".conf/a.txt", RUN, "inside a"},
        {"read_file", ".conf/sub/c.txt", RUN, "inside c"},
        {"read_file", ".conf/sub/deep/er/d.txt", RUN, "inside d"},
        {"read_file", "@/.conf/a.txt", RUN, "inside a"},
        {"read_file", "./.conf/a.txt", RUN, "inside a"},
        {"search", ".conf/", RUN, "inside a"},
        {"search", ".conf//sub", RUN, "inside c"},
        {"read_file", ".conf//a.txt", RUN, "inside a"},
        {"read_file", ".conf/./a.txt", RUN, "inside a"},
        {"read_file", ".conf/a.txt/", REFUSE, NULL},  // no folder there
        // names that only look like it
        {"read_file", ".CONF/x", ASK, NULL},
        {"read_file", ".Conf/x", ASK, NULL},
        {"search", ".CONF/", ASK, NULL},
        {"read_file", "a/.conf/x", ASK, NULL},
        {"search", "a/.conf", ASK, NULL},
        {"read_file", "a//.conf//x", ASK, NULL},
        {"read_file", "@/a/.conf/x", ASK, NULL},
        {"read_file", ".conf2/x", ASK, NULL},
        {"read_file", ".conf.bak/x", ASK, NULL},
        {"read_file", ".con/x", ASK, NULL},
        {"read_file", ".other/x", ASK, NULL},
        // up and out. An ordinary file is read without asking, grant or not; so is a search of the project, which never
        // goes into hidden folders
        {"read_file", ".conf/../x", RUN, "inside plain"},
        {"read_file", ".conf/./../x", RUN, "inside plain"},
        {"read_file", ".conf/../.other/x", ASK, NULL},
        {"read_file", ".conf/./../.other/x", ASK, NULL},
        {"read_file", ".conf/../a/.conf/x", ASK, NULL},
        {"read_file", ".conf/../../outside.txt", REFUSE, NULL},
        {"search", ".conf/..", RUN, "x:1: inside plain"},
        {"search", ".conf/../..", REFUSE, NULL},
        // links: what counts is where they lead
        {"read_file", ".conf/to-other", ASK, NULL},
        {"read_file", ".conf/to-plain", RUN, "inside plain"},
        {"read_file", ".conf/to-outside", REFUSE, NULL},
        {"read_file", ".conf/to-secret", REFUSE, "secret files are never read"},
        {"read_file", "into", RUN, "inside a"},  // from elsewhere into the folder: it is a file of the folder
        {"read_file", ".other/into", RUN, "inside a"},
        {"search", "into-folder", RUN, "inside a"},
        // closed inside it all the same
        {"read_file", ".conf/.git/x", REFUSE, NULL},
        {"search", ".conf/.git", REFUSE, NULL},
        {"read_file", ".conf/sub/.GIT/x", REFUSE, NULL},
        {"read_file", ".conf/key.pem", REFUSE, "secret files are never read"},
        {"read_file", ".conf/.env", REFUSE, "secret files are never read"},
        {"search", ".conf/key.pem", REFUSE, "secret files are never read"},
    };
    tool_grants grants = {0};
    grant(root, ".conf/a.txt", ".conf", &grants);
    table(".conf", root, &grants, of_conf, N(of_conf));

    // a grant of a folder further down covers neither its parent nor its neighbours
    static const row of_sub[] = {
        {"read_file", ".conf/sub/c.txt", RUN, "inside c"},
        {"read_file", ".conf/sub/deep/er/d.txt", RUN, "inside d"},
        {"search", ".conf", ASK, NULL},
        {"read_file", ".conf/a.txt", ASK, NULL},
        {"read_file", ".conf/sub/../a.txt", ASK, NULL},
        {"read_file", "into", ASK, NULL},
    };
    tool_grants deep = {0};
    grant(root, ".conf/sub/c.txt", ".conf/sub", &deep);
    table(".conf/sub", root, &deep, of_sub, N(of_sub));

    // the session has ended: nothing is granted
    static const row of_none[] = {
        {"read_file", ".conf/a.txt", ASK, NULL},
        {"search", ".conf", ASK, NULL},
        {"read_file", "into", ASK, NULL},
    };
    tool_grants none = {0};
    table("new session", root, &none, of_none, N(of_none));

    for (size_t i = 0; i < grants.n; i++) free(grants.g[i].folder);
    for (size_t i = 0; i < deep.n; i++) free(deep.g[i].folder);
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
