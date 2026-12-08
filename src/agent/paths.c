// The rules for paths are private to src/tools.c, which is not changed here: it is compiled as part of this file, so that
// resolve(), need_of_rel() and open_beneath() are the very functions the read tools use. This file takes the place of
// tools.c in the agent's build.
#include "../tools.c"

#include "paths.h"

int agent_project_set(const char *root, char *err, size_t errn) {
    struct stat st;
    tools_configure(TOOLS_AUTO, root, 0);
    if (!*tools_root() || stat(tools_root(), &st) || !S_ISDIR(st.st_mode)) {
        snprintf(err, errn, "the project folder %s is not a directory", root);
        return -1;
    }
    return 0;
}

const char *agent_project(void) { return tools_root(); }

static int refused(char *err, size_t errn, const char *arg, const char *why) {
    snprintf(err, errn, "%.300s: %s", arg, why);
    return -1;
}

static int has_git_part(const char *rel) {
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
    if (has_git_part(out->rel)) return refused(err, errn, arg, "files under .git are never written");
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
