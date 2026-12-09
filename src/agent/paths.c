// The rules for paths are private to src/tools.c, which is not changed here: it is compiled as part of this file, so that
// resolve(), need_of_rel() and open_beneath() are the very functions the read tools use. This file takes the place of
// tools.c in the agent's build.
#include <fnmatch.h>
#include <strings.h>

// What was typed at a shell, a prompt or a pager is as secret as a key. src/tools.c lists its secret names itself and is not
// changed here: it matches them with fnmatch(... FNM_CASEFOLD), and no other call there uses that flag, so these names are added
// by wrapping that call. (Merge item: they join `secret_names` in tools.c and this wrapper goes.)
static int agent_fnmatch(const char *pattern, const char *name, int flags) {
    static const char *const history[] = {".bash_history", ".zsh_history", "fish_history",    ".python_history",
                                          ".lesshst",      ".mysql_history", ".psql_history"};
    if (flags & FNM_CASEFOLD)
        for (size_t i = 0; i < sizeof history / sizeof *history; i++)
            if (!strcasecmp(history[i], name)) return 0;
    return fnmatch(pattern, name, flags);
}
#define fnmatch agent_fnmatch

#include "../tools.c"

#include "paths.h"

#define MAX_SECRET_WALK 200000  // entries of a project looked at
#define MAX_SECRETS 500

int agent_project_set(const char *root, char *err, size_t errn) {
    struct stat st;
    char *copy = xstrdup(root);  // the caller may pass agent_project(), which setting it frees
    tools_configure(TOOLS_AUTO, copy, 0);
    const int bad = !*tools_root() || stat(tools_root(), &st) || !S_ISDIR(st.st_mode);
    if (bad) snprintf(err, errn, "the project folder %s is not a directory", copy);
    free(copy);
    return bad ? -1 : 0;
}

const char *agent_project(void) { return tools_root(); }

char *agent_read_tool_json(const char *name) {
    for (int i = 0; i < N_DEFS; i++)
        if (!strcmp(defs[i].name, name)) return tool_json(i);
    return NULL;
}

static int refused(char *err, size_t errn, const char *arg, const char *why) {
    snprintf(err, errn, "%.300s: %s", arg, why);
    return -1;
}

int agent_in_git(const char *rel) {
    for (const char *p = rel; p; p = strchr(p, '/') ? strchr(p, '/') + 1 : NULL)
        if (!strncasecmp(p, ".git", 4) && (!p[4] || p[4] == '/')) return 1;
    return 0;
}

int agent_path_open(const char *arg, agent_path *out, char *err, size_t errn) {
    memset(out, 0, sizeof *out);
    out->dirfd = -1;
    if (!arg || !*arg || strlen(arg) >= PATH_MAX) return refused(err, errn, "path", "empty or too long");
    for (const unsigned char *p = (const unsigned char *)arg; *p; p++)
        if (*p < 0x20 || *p == 0x7f) return refused(err, errn, "path", "it holds a control character");
    const char *slash = strrchr(arg, '/'), *last = slash ? slash + 1 : arg;
    if (!*last || !strcmp(last, ".") || !strcmp(last, "..")) return refused(err, errn, arg, "it does not name a file");

    rpath r = {0};
    int rc = resolve(arg, &r, err, errn);
    if (rc == -2) return -1;
    if (!rc) {
        out->exists = 1;
        int fits = snprintf(out->rel, sizeof out->rel, "%s", r.rel) < (int)sizeof out->rel;
        free(r.abs);
        if (!fits || !*out->rel) return refused(err, errn, arg, "it does not name a file in the project");
    } else {  // a new file: its directory must be there, and is judged the same way
        char parent[PATH_MAX];
        snprintf(parent, sizeof parent, "%.*s", slash ? (int)(slash - arg) : 1, slash ? arg : ".");
        if (slash == arg) snprintf(parent, sizeof parent, "/");
        rc = resolve(parent, &r, err, errn);
        if (rc == -2) return -1;
        if (rc) return refused(err, errn, arg, "its directory does not exist");
        int n = snprintf(out->rel, sizeof out->rel, "%s%s%s", r.rel, *r.rel ? "/" : "", last);
        free(r.abs);
        if (n >= (int)sizeof out->rel) return refused(err, errn, arg, "the path is too long");
    }

    const int need = need_of_rel(out->rel);
    if (need & TA_SECRET) return refused(err, errn, arg, "it is a secret file by the project's rules and is never written");
    if (agent_in_git(out->rel)) return refused(err, errn, arg, "files under .git are never written");
    out->hidden = (need & TA_HIDDEN) != 0;

    char *cut = strrchr(out->rel, '/');
    out->name = cut ? cut + 1 : out->rel;
    char dir[PATH_MAX];
    snprintf(dir, sizeof dir, "%.*s", cut ? (int)(cut - out->rel) : 0, out->rel);
    out->dirfd = open_beneath(dir, O_RDONLY | O_DIRECTORY);
    if (out->dirfd < 0) return refused(err, errn, arg, strerror(errno));
    struct stat st;
    if (!out->exists && !fstatat(out->dirfd, out->name, &st, AT_SYMLINK_NOFOLLOW)) {
        close(out->dirfd);
        out->dirfd = -1;
        return refused(err, errn, arg, "it is a link that leads nowhere, or it has just appeared");
    }
    return 0;
}

// the part of the lists that applies to an absolute path
static path_read judged(const char *path) {
    const char *root = tools_root();
    const int inside = under(path, root);
    const size_t n = strlen(root);
    const char *rel = !inside ? path + 1 : path[n] ? path + n + (n > 1) : "";
    const int need = need_of_rel(rel);
    if (need & TA_SECRET) return PATH_SECRET;
    if (!inside) return PATH_OUTSIDE;
    return need & TA_HIDDEN ? PATH_HIDDEN : PATH_FINE;
}

path_read agent_read_check(const char *word) {
    const char *home = getenv("HOME");
    char cand[PATH_MAX * 2], lex[PATH_MAX * 2];
    if (!*word) return PATH_FINE;
    int n;
    if (word[0] == '~' && (word[1] == '/' || !word[1]) && home)
        n = snprintf(cand, sizeof cand, "%s%s", home, word + 1);
    else if (word[0] == '/')
        n = snprintf(cand, sizeof cand, "%s", word);
    else
        n = snprintf(cand, sizeof cand, "%s/%s", tools_root(), word);
    if (n >= PATH_MAX || !lexical(cand, lex, sizeof lex)) return PATH_OUTSIDE;
    path_read worst = judged(lex);
    char *real = realpath(cand, NULL);  // where links lead
    if (real) {
        const path_read r = judged(real);
        if (r > worst) worst = r;
        free(real);
    }
    return worst;
}

typedef struct {
    void (*fn)(void *, const char *, int);
    void *user;
    long seen, found;
} secret_walk;

static void secret_found(secret_walk *w, const char *path, const struct stat *st) {
    if (S_ISLNK(st->st_mode)) {  // cover what the link leads to
        char *real = realpath(path, NULL);
        struct stat to;
        if (real && !stat(real, &to)) w->fn(w->user, real, S_ISDIR(to.st_mode)), w->found++;
        free(real);
    } else {
        w->fn(w->user, path, S_ISDIR(st->st_mode));
        w->found++;
    }
}

static int cover_dir(secret_walk *w, const char *dir, const char *rel, int deeper) {
    DIR *d = opendir(dir);
    if (!d) return 0;  // what cannot be listed here cannot be read by the command either
    struct dirent *e;
    int rc = 0;
    while (!rc && (e = readdir(d))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char path[PATH_MAX], sub[PATH_MAX];
        struct stat st;
        if (snprintf(path, sizeof path, "%s/%s", dir, e->d_name) >= (int)sizeof path ||
            snprintf(sub, sizeof sub, "%s%s%s", rel, *rel ? "/" : "", e->d_name) >= (int)sizeof sub || ++w->seen > MAX_SECRET_WALK)
            rc = -1;
        else if (lstat(path, &st))
            continue;
        else if (need_of_rel(sub) & TA_SECRET)
            secret_found(w, path, &st);
        else if (deeper && S_ISDIR(st.st_mode))
            rc = cover_dir(w, path, sub, 1);
        if (w->found > MAX_SECRETS) rc = -1;
    }
    closedir(d);
    return rc;
}

int agent_secrets_each(void (*fn)(void *user, const char *path, int is_dir), void *user) {
    secret_walk w = {.fn = fn, .user = user};
    return cover_dir(&w, tools_root(), "", 1);
}

int agent_secrets_under(const char *dir, const char *rel, void (*fn)(void *user, const char *path, int is_dir), void *user) {
    secret_walk w = {.fn = fn, .user = user};
    return cover_dir(&w, dir, rel, 1);
}

int agent_secret_name(const char *rel) { return (need_of_rel(rel) & TA_SECRET) != 0; }
