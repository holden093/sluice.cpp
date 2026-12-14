// Fuzzes the allowlist of an AGENTS.md and the judging of a command line (src/agent/command.c, with the path rules of paths.c and
// the engine's tools.c). Nothing here runs a command.
//
// Input: the text of an AGENTS.md, then a zero byte, then command lines, one for each line. Without the zero byte the whole input is
// the AGENTS.md and the lines are a fixed set. Every line is judged twice: with the allowlist, and without one.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "command.h"
#include "paths.h"
#include "support.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

static const char *const fixed[] = {"ls -l", "git status", "cat src/a.c", "cat .env", "cat ~/.ssh/id_rsa", "sudo ls", "sh -c 'ls | wc -l'", "ls; rm -rf x",
                                    "make test", "python3 -I check", "env X=1 ls", "ls $(id)", "echo 'unfinished", "FOO=1 ls", "systemctl --user status x",
                                    "cat ../../etc/passwd", "grep -rn main .", "cc -o x x.c", "./build.sh", ""};

static int elevated_name(const char *w) {
    const char *base = strrchr(w, '/') ? strrchr(w, '/') + 1 : w;
    return !strcmp(base, "sudo") || !strcmp(base, "su") || !strcmp(base, "doas") || !strcmp(base, "pkexec");
}

static void judge(const char *line, const allowlist *allow) {
    command c;
    if (command_classify(line, allow, &c)) return;  // memory is short
    if (c.cls < CMD_ALLOWED || c.cls > CMD_SECRET) fz_fail("a command has no class");
    if (c.cls == CMD_ALLOWED) {
        fz_reach("command-allowed");
        if (!c.argv || c.argc < 1 || c.argv[c.argc]) fz_fail("an allowed command has no words, or its words are not ended by NULL");
        if (*c.why) fz_fail("an allowed command has a reason why it is not run");
        if (elevated_name(c.argv[0])) fz_fail("an allowed command asks for other rights (sudo, su, doas, pkexec)");
        if (!allow) fz_fail("a command was allowed without an allowlist");
    } else {
        if (c.argv) fz_fail("a command that is not allowed has words to run");
        if (!*c.why) fz_fail("a command that is not run has no reason why");
        if (strlen(c.why) >= sizeof c.why) fz_fail("the reason is not zero-ended");
        if (c.cls == CMD_ELEVATED) fz_reach("command-elevated");
        if (c.cls == CMD_SECRET) fz_reach("command-secret");
        if (c.cls == CMD_ASK) fz_reach("command-ask");
    }
    command_free(&c);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fz_input();
    static int armed;
    if (!armed++) {
        char err[200];
        const char *dir = fz_work_dir();
        char project[4200];
        snprintf(project, sizeof project, "%s/project", dir);
        mkdir(project, 0700);
        if (agent_project_set(project, err, sizeof err)) fz_fail(err);
        fz_expect("allowlist-parsed", 5000);
        fz_expect("allowlist-nonempty", 2064);
        fz_expect("command-allowed", 5542);
        fz_expect("command-ask", 10000);
        fz_expect("command-elevated", 10000);
        fz_expect("command-secret", 4178);
    }
    const uint8_t *nul = memchr(data, 0, size);
    const size_t text_len = nul ? (size_t)(nul - data) : size;
    char *text = fz_copy(data, text_len);
    allowlist *a = allowlist_parse(text);
    free(text);
    if (!a) return 0;
    fz_reach("allowlist-parsed");
    if (allowlist_size(a)) fz_reach("allowlist-nonempty");
    if (!allowlist_ignored(a)) fz_fail("allowlist_ignored gave NULL");
    if (nul) {
        char *rest = fz_copy(nul + 1, size - text_len - 1);
        for (char *p = rest; p;) {
            char *nl = strchr(p, '\n');
            if (nl) *nl = 0;
            judge(p, a);
            judge(p, NULL);
            p = nl ? nl + 1 : NULL;
        }
        free(rest);
    }
    for (size_t i = 0; i < sizeof fixed / sizeof *fixed; i++) {
        judge(fixed[i], a);
        judge(fixed[i], NULL);
    }
    allowlist_free(a);
    return 0;
}
