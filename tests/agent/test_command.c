// The command core: classification, the allowlist, the path rules for arguments, and the sandbox it runs in.
// Usage: test_command <a directory for its files>
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "command.h"
#include "paths.h"
#include "run.h"

static int checks, failures;
static char base[500], project[600], home[600], err[800];

static int check(int ok, const char *what, int line) {
    checks++;
    if (!ok) {
        failures++;
        printf("FAIL line %d: %s (err: %s)\n", line, what, err);
    }
    return ok;
}
#define CHECK(x) check(!!(x), #x, __LINE__)

static void put(const char *dir, const char *name, const char *text) {
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "w");
    if (!f || fputs(text, f) < 0 || fclose(f)) {
        printf("cannot write %s: %s\n", p, strerror(errno));
        exit(1);
    }
}

static int exists(const char *dir, const char *name) {
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    return !access(p, F_OK);
}

static const char agents[] =
    "# Rules\n\n```\n## Read-Only Allowlist\n- `rm *`\n```\n\n## Read-Only Allowlist\n\nChecks that need no yes.\n\n"
    "- `ls`\n- `ls *`\n- `ls -l *`\n- `cat *`\n- `cat * *`\n* `grep * *`\n- `grep -r * *`\n- `systemctl status *`\n"
    "- `journalctl -u * -n 50`\n- `git status`\n- `curl -s http://127.0.0.1:8080/health`\n- `env`\n- `id`\n- `stat -c %u *`\n"
    "- `echo 'two words'`\n- `timeout * grep * *`\n- `no-such-program-here`\n- `sudo ls`\n- `* secret`\n- `cat * | sh`\n"
    "- `systemctl --user status` [user-bus]\n- `systemctl --user is-system-running` (no mark)\n- `busctl --user list`  [user-bus]  why\n"
    "- `systemctl status dbus.service` [system-bus]\n- `systemctl is-system-running` [system-bus] [user-bus]\n"
    "- not a pattern\n\n### a part of the section\n- `true`\n\n## Next\n- `make`\n";

static void test_allowlist(void) {
    allowlist *a = allowlist_parse(agents);
    CHECK(a && allowlist_size(a) == 23);
    CHECK(a && strstr(allowlist_ignored(a), "* secret") && strstr(allowlist_ignored(a), "cat * | sh") &&
          !strstr(allowlist_ignored(a), "rm"));
    allowlist_free(a);
    a = allowlist_parse("## Other\n- `ls`\n");
    CHECK(a && !allowlist_size(a) && !*allowlist_ignored(a));
    allowlist_free(a);
    a = allowlist_load(err, sizeof err);  // no AGENTS.md yet
    CHECK(a && !allowlist_size(a));
    allowlist_free(a);
    put(project, "AGENTS.md", agents);
    a = allowlist_load(err, sizeof err);
    CHECK(a && allowlist_size(a) == 23);
    allowlist_free(a);
}

static void test_classify(void) {
    static const struct {
        const char *line;
        command_class want;
    } cases[] = {
        // allowed: plain words that match
        {"ls", CMD_ALLOWED},
        {"  ls   -l   src  ", CMD_ALLOWED},
        {"cat notes.txt", CMD_ALLOWED},
        {"cat 'my file.txt'", CMD_ALLOWED},
        {"cat \"my file.txt\"", CMD_ALLOWED},
        {"cat my\\ file.txt", CMD_ALLOWED},
        {"cat 'a;b|c$d.txt'", CMD_ALLOWED},
        {"cat \"a*b\"", CMD_ALLOWED},
        {"c'a't notes.txt", CMD_ALLOWED},
        {"grep sudo notes.txt", CMD_ALLOWED},
        {"grep -r su src", CMD_ALLOWED},
        {"echo 'two words'", CMD_ALLOWED},
        {"echo \"two words\"", CMD_ALLOWED},
        {"systemctl status nginx", CMD_ALLOWED},
        {"journalctl -u nginx -n 50", CMD_ALLOWED},
        {"curl -s http://127.0.0.1:8080/health", CMD_ALLOWED},
        {"git status", CMD_ALLOWED},
        {"true", CMD_ALLOWED},
        // not on the list
        {"rm notes.txt", CMD_ASK},
        {"make", CMD_ASK},
        {"ls a b c", CMD_ASK},
        {"echo two words", CMD_ASK},
        {"git status --porcelain", CMD_ASK},
        {"/bin/ls", CMD_ASK},
        {"", CMD_ASK},
        {"   ", CMD_ASK},
        // shell syntax
        {"ls | wc -l", CMD_ASK},
        {"ls; rm -rf .", CMD_ASK},
        {"ls &", CMD_ASK},
        {"ls && ls", CMD_ASK},
        {"ls || ls", CMD_ASK},
        {"cat $HOME", CMD_ASK},
        {"cat \"$HOME\"", CMD_ASK},
        {"cat `pwd`", CMD_ASK},
        {"cat \"`pwd`\"", CMD_ASK},
        {"cat $(pwd)", CMD_ASK},
        {"ls > out", CMD_ASK},
        {"cat < notes.txt", CMD_ASK},
        {"cat << EOF\nx\nEOF", CMD_ASK},
        {"(ls)", CMD_ASK},
        {"{ ls; }", CMD_ASK},
        {"ls *", CMD_ASK},
        {"ls src/?", CMD_ASK},
        {"ls [ab]", CMD_ASK},
        {"ls ~", CMD_ASK},
        {"ls\nrm x", CMD_ASK},
        {"ls # comment", CMD_ASK},
        {"X=1 ls", CMD_ASK},
        {"cat 'unfinished", CMD_ASK},
        {"cat \"unfinished", CMD_ASK},
        {"cat trailing\\", CMD_ASK},
        // outside the project, or hidden: a question
        {"cat /etc/hostname", CMD_ASK},
        {"cat ../outside.txt", CMD_ASK},
        {"cat escape", CMD_ASK},
        {"ls ..", CMD_ASK},
        {"ls -l /var/log", CMD_ASK},
        {"cat .gitignore", CMD_ASK},
        {"grep -r x /etc", CMD_ASK},
        // secrets: never, though the list has "cat *"
        {"cat ~/.ssh/id_ed25519", CMD_SECRET},
        {"cat .env", CMD_SECRET},
        {"cat sub/../.env", CMD_SECRET},
        {"cat './.env'", CMD_SECRET},
        {"cat plain", CMD_SECRET},        // a link to .env
        {"cat homekey", CMD_SECRET},      // a link into ~/.ssh
        {"cat server.pem", CMD_SECRET},
        {"cat notes.txt .env", CMD_SECRET},
        {"grep x .env", CMD_SECRET},
        {"cat /root/.ssh/id_rsa", CMD_SECRET},
        {"cat .git/config", CMD_SECRET},
        // other rights: never
        {"sudo ls", CMD_ELEVATED},
        {"/usr/bin/sudo -n ls", CMD_ELEVATED},
        {"doas ls", CMD_ELEVATED},
        {"pkexec ls", CMD_ELEVATED},
        {"su -c ls", CMD_ELEVATED},
        {"su", CMD_ELEVATED},
        {"run0 ls", CMD_ELEVATED},
        {"sudoedit /etc/hosts", CMD_ELEVATED},
        {"s'u'do ls", CMD_ELEVATED},
        {"\\sudo ls", CMD_ELEVATED},
        {"\"sudo\" ls", CMD_ELEVATED},
        {"env sudo ls", CMD_ELEVATED},
        {"env -i A=1 sudo ls", CMD_ELEVATED},
        {"env -S 'sudo ls'", CMD_ELEVATED},
        {"nice -n 5 sudo ls", CMD_ELEVATED},
        {"timeout 5 sudo ls", CMD_ELEVATED},
        {"nohup sudo ls", CMD_ELEVATED},
        {"setsid sudo ls", CMD_ELEVATED},
        {"stdbuf -o0 sudo ls", CMD_ELEVATED},
        {"xargs sudo rm", CMD_ELEVATED},
        {"ls | xargs -I{} sudo rm {}", CMD_ELEVATED},
        {"find . -name x -exec sudo rm {} \\;", CMD_ELEVATED},
        {"sh -c 'sudo ls'", CMD_ELEVATED},
        {"bash -lc \"cd x && sudo make install\"", CMD_ELEVATED},
        {"sh -c \"sh -c 'su -c id'\"", CMD_ELEVATED},
        {"eval 'sudo ls'", CMD_ELEVATED},
        {"exec sudo ls", CMD_ELEVATED},
        {"command sudo ls", CMD_ELEVATED},
        {"ls; sudo ls", CMD_ELEVATED},
        {"ls && sudo ls", CMD_ELEVATED},
        {"ls | sudo tee /etc/x", CMD_ELEVATED},
        {"ls\nsudo ls", CMD_ELEVATED},
        {"X=1 sudo ls", CMD_ELEVATED},
        {"> log sudo ls", CMD_ELEVATED},
        {"if true; then sudo ls; fi", CMD_ELEVATED},
        {"{ sudo ls; }", CMD_ELEVATED},
        {"echo $(sudo cat /etc/shadow)", CMD_ELEVATED},
        {"echo \"$(sudo id)\"", CMD_ELEVATED},
        {"echo `sudo id`", CMD_ELEVATED},
        // through other programs and other ways of writing it
        {"ssh localhost sudo id", CMD_ELEVATED},
        {"ssh -t host 'sudo reboot'", CMD_ELEVATED},
        {"ssh host \"cd /x && doas make\"", CMD_ELEVATED},
        {"ssh user@host -- pkexec id", CMD_ELEVATED},
        {"ssh host su -", CMD_ELEVATED},
        {"ssh -o 'ProxyCommand=sudo nc %h %p' host", CMD_ELEVATED},
        {"script -qc 'sudo id' /dev/null", CMD_ELEVATED},
        {"script --command='sudo id'", CMD_ELEVATED},
        {"script -qc'sudo id' log", CMD_ELEVATED},
        {"script -c \"su -\" log", CMD_ELEVATED},
        {"nsenter -t 1 sudo id", CMD_ELEVATED},
        {"nsenter -t 1 -m ls", CMD_ELEVATED},
        {"/usr/bin/nsenter --all -t 1", CMD_ELEVATED},
        {"sh <<<\"sudo id\"", CMD_ELEVATED},
        {"bash <<<'ls; sudo id'", CMD_ELEVATED},
        {"<<<\"su -\" bash", CMD_ELEVATED},
        {"ssh host <<<\"sudo id\"", CMD_ELEVATED},
        {"sh <<EOF\nsudo id\nEOF", CMD_ELEVATED},
        {"bash <<-'END'\n\tsudo id\nEND", CMD_ELEVATED},
        {"$'sudo' id", CMD_ELEVATED},
        {"bash -c $'sudo id'", CMD_ELEVATED},
        {"$'\\x73udo' id", CMD_ELEVATED},
        {"$'\\163udo' id", CMD_ELEVATED},
        {"$'su\\u0064o' id", CMD_ELEVATED},
        {"sh -c $'ls\\nsudo id'", CMD_ELEVATED},
        {"$\"sudo\" id", CMD_ELEVATED},
        {"su\\\ndo id", CMD_ELEVATED},
        {"\"su\\\ndo\" id", CMD_ELEVATED},
        {"ssh host uptime", CMD_ASK},
        {"script -c ls log", CMD_ASK},
        {"cat <<<\"sudo id\"", CMD_ASK},
        {"echo $'sudo'", CMD_ASK},
        {"cat $'notes.txt'", CMD_ASK},
        // ~ is the shell's, also where it names no file outside
        {"cat ~foo", CMD_ASK},
        {"ls ~nobody-here", CMD_ASK},
        // spelt with a path after a wrapper
        {"ssh host /usr/bin/sudo id", CMD_ELEVATED},
        {"env /usr/bin/doas x", CMD_ELEVATED},
        {"nice -n 5 /bin/su -", CMD_ELEVATED},
        {"xargs /usr/local/bin/pkexec", CMD_ELEVATED},
        {"timeout 5 ./sudo ls", CMD_ELEVATED},
        // other ways to other rights
        {"machinectl shell root@.host", CMD_ELEVATED},
        {"machinectl --uid=root shell .host /bin/id", CMD_ELEVATED},
        {"env /usr/bin/machinectl shell", CMD_ELEVATED},
        {"systemd-run id", CMD_ELEVATED},
        {"systemd-run --system id", CMD_ELEVATED},
        {"/usr/bin/systemd-run -t bash", CMD_ELEVATED},
        {"nohup systemd-run id", CMD_ELEVATED},
        {"sh -c 'systemd-run id'", CMD_ELEVATED},
        {"unshare -r id", CMD_ELEVATED},
        {"unshare -Urm bash", CMD_ELEVATED},
        {"unshare --map-root-user id", CMD_ELEVATED},
        {"env unshare -r id", CMD_ELEVATED},
        {"systemd-run id --user", CMD_ELEVATED},
        {"systemd-run --user --pipe bash", CMD_ELEVATED},
        {"timeout 5 /usr/bin/systemd-run --user true", CMD_ELEVATED},
        {"unshare --map-user=0 id", CMD_ELEVATED},
        {"unshare --user --map-auto bash", CMD_ELEVATED},
        {"unshare --setuid 0 id", CMD_ELEVATED},
        {"unshare -U id", CMD_ELEVATED},
        {"unshare", CMD_ELEVATED},
        {"machinectl login .host", CMD_ELEVATED},
        {"machinectl start box", CMD_ELEVATED},
        {"machinectl bind box /home", CMD_ELEVATED},
        {"machinectl copy-to box a b", CMD_ELEVATED},
        {"machinectl -M box enable x", CMD_ELEVATED},
        {"machinectl --uid root shell", CMD_ELEVATED},
        {"machinectl status shell; machinectl poweroff x", CMD_ELEVATED},
        {"sh -c 'machinectl login'", CMD_ELEVATED},
        {"machinectl", CMD_ASK},
        {"machinectl status box", CMD_ASK},
        {"machinectl --no-pager list-images", CMD_ASK},
        {"machinectl show box", CMD_ASK},
        {"machinectl list", CMD_ASK},
        {"systemd-run --user id", CMD_ELEVATED},
        {"env systemd-run --user --wait -q true", CMD_ELEVATED},
        {"unshare -m ls", CMD_ELEVATED},
        {"man systemd-run", CMD_ASK},
        // names that only look alike
        {"echo 'sudo ls'", CMD_ASK},
        {"man sudo", CMD_ASK},
        {"ls sudo", CMD_ALLOWED},
        {"summary --all", CMD_ASK},
    };
    allowlist *a = allowlist_parse(agents);
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        command c;
        if (command_classify(cases[i].line, a, &c)) {
            check(0, cases[i].line, __LINE__);
            continue;
        }
        if (!check(c.cls == cases[i].want, cases[i].line, __LINE__)) printf("  got %d, %s\n", c.cls, c.why);
        check(c.cls == CMD_ALLOWED ? !*c.why && c.argc > 0 && !c.argv[c.argc] : *c.why != 0, cases[i].line, __LINE__);
        command_free(&c);
    }
    command c;
    static const struct {
        const char *line;
        int bus, system;
    } marked[] = {{"systemctl --user status", 1, 0},       {"busctl --user list", 1, 0},
                  {"systemctl --user is-system-running", 0, 0}, {"ls", 0, 0},
                  {"systemctl status dbus.service", 0, 1}, {"systemctl status nginx.service", 0, 0},
                  {"systemctl is-system-running", 1, 1}};
    for (size_t i = 0; i < sizeof marked / sizeof *marked; i++) {
        CHECK(!command_classify(marked[i].line, a, &c) && c.cls == CMD_ALLOWED && c.user_bus == marked[i].bus &&
              c.system_bus == marked[i].system);
        command_free(&c);
    }
    CHECK(!command_classify("systemctl --user status | cat", a, &c) && c.cls == CMD_ASK && !c.user_bus);
    command_free(&c);
    CHECK(!command_classify("grep -r 'a b' src", a, &c) && c.argc == 4 && !strcmp(c.argv[2], "a b"));
    command_free(&c);
    CHECK(!command_classify("env sudo ls", a, &c) && strstr(c.why, "yourself"));
    command_free(&c);
    CHECK(!command_classify("ls", NULL, &c) && c.cls == CMD_ASK);
    command_free(&c);
    allowlist_free(a);
}

// ---- running

static char out[1 << 20];
static size_t out_len;

static void collect(void *user, const char *data, size_t n) {
    (void)user;
    if (n > sizeof out - 1 - out_len) n = sizeof out - 1 - out_len;
    memcpy(out + out_len, data, n);
    out_len += n;
    out[out_len] = 0;
}

static run_result res;

static int run_with(const char *line, run_options opt) {
    static allowlist *a;
    if (!a) a = allowlist_parse(agents);
    command c;
    out_len = 0;
    out[0] = 0;
    memset(&res, 0, sizeof res);
    if (command_classify(line, a, &c)) return -2;
    opt.output = collect;
    int rc = command_run(&c, &opt, &res, err, sizeof err);
    command_free(&c);
    return rc;
}
// a command taken past the classes, to try the sandbox itself against it
static int unclassified(const char *line, run_options opt) {
    command c = {.cls = CMD_ASK, .line = strdup(line)};
    out_len = 0;
    out[0] = 0;
    memset(&res, 0, sizeof res);
    opt.output = collect;
    opt.approved = 1;
    int rc = command_run(&c, &opt, &res, err, sizeof err);
    command_free(&c);
    return rc;
}

static int approved(const char *line) { return run_with(line, (run_options){.approved = 1}); }
static int allowed(const char *line) { return run_with(line, (run_options){0}); }

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1e9;
}

// processes of this machine whose command line holds the word
static int running(const char *word) {
    DIR *d = opendir("/proc");
    struct dirent *e;
    int n = 0;
    while (d && (e = readdir(d))) {
        char path[300], cmd[400];
        if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
        snprintf(path, sizeof path, "/proc/%s/cmdline", e->d_name);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        size_t len = fread(cmd, 1, sizeof cmd - 1, f);
        fclose(f);
        for (size_t i = 0; i < len; i++)
            if (!cmd[i]) cmd[i] = ' ';
        cmd[len] = 0;
        n += strstr(cmd, word) != NULL;
    }
    if (d) closedir(d);
    return n;
}

static int gone(const char *word) {
    for (int i = 0; i < 100; i++, usleep(20000))
        if (!running(word)) return 1;
    return 0;
}

static int stop_after_300ms(void *user) { return now() - *(double *)user > 0.3; }

static void test_run(void) {
    // what is not allowed to run does not
    CHECK(run_with("rm notes.txt", (run_options){0}) == -1 && strstr(err, "yes") && exists(project, "notes.txt"));
    CHECK(approved("sudo ls") == -1 && strstr(err, "yourself") && !*out);
    CHECK(approved("cat .env") == -1 && strstr(err, "secret") && !*out);
    CHECK(run_with("ls", (run_options){.bwrap = "/nonexistent/bwrap"}) == -1 && strstr(err, "bwrap"));

    // plain runs
    CHECK(!allowed("cat notes.txt") && !strcmp(out, "hello\n") && !res.exit_code && !res.signal && !res.truncated);
    CHECK(!allowed("echo 'two words'") && !strcmp(out, "two words\n"));
    CHECK(!approved("echo a && echo b >&2; exit 3") && !strcmp(out, "a\nb\n") && res.exit_code == 3);
    CHECK(!approved("kill -TERM $$") && res.signal == 15);
    CHECK(!allowed("no-such-program-here") && res.exit_code != 0 && strstr(out, "no-such-program-here"));
    CHECK(!approved("pwd") && !strncmp(out, project, strlen(project)));

    // writing: the project only
    CHECK(!approved("echo new > made.txt") && !res.exit_code && exists(project, "made.txt"));
    char line[1500];
    snprintf(line, sizeof line, "echo x > '%s/outside-made'", base);
    CHECK(!approved(line) && res.exit_code && !exists(base, "outside-made"));
    snprintf(line, sizeof line, "rm -f '%s/outside.txt'; echo x >> '%s/outside.txt'", base, base);
    CHECK(!approved(line) && res.exit_code && exists(base, "outside.txt"));
    CHECK(!approved("touch /usr/sluice-test /etc/sluice-test /var/tmp/sluice-test \"$HOME/sluice-test\"") && res.exit_code &&
          !exists(home, "sluice-test"));

    // /tmp is the sandbox's own, and empty
    CHECK(!approved("ls -A /tmp | wc -l; echo x > /tmp/sluice-private && echo ok") && !strcmp(out, "0\nok\n"));
    CHECK(access("/tmp/sluice-private", F_OK));

    // no new rights: the kernel flag, no capabilities, and root's files are not root's inside
    CHECK(!approved("grep -E 'NoNewPrivs|CapEff' /proc/self/status") && strstr(out, "NoNewPrivs:\t1") &&
          strstr(out, "CapEff:\t0000000000000000"));
    CHECK(!approved("stat -c %u /usr/bin/passwd; id -u") && !strncmp(out, "65534\n", 6) && strcmp(out + 6, "0\n"));
    // other processes of the machine are not to be seen (their environment holds keys)
    CHECK(!approved("ls /proc | grep -c '^[0-9]'") && atoi(out) > 0 && atoi(out) < 10);

    // the environment
    setenv("SLUICE_TEST_API_KEY", "sk-leak", 1);
    setenv("GITHUB_TOKEN", "ghp_leak", 1);
    setenv("SSH_AUTH_SOCK", "/run/leak", 1);
    setenv("DOCKER_HOST", "unix:///leak", 1);
    char *bus_was = getenv("DBUS_SESSION_BUS_ADDRESS") ? strdup(getenv("DBUS_SESSION_BUS_ADDRESS")) : NULL;
    setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/leak", 1);
    setenv("LANG", "C.UTF-8", 1);
    setenv("TERM", "xterm", 1);
    CHECK(!allowed("env") && !strstr(out, "leak") && strstr(out, "PATH=") && strstr(out, "HOME=") &&
          strstr(out, "LANG=C.UTF-8") && strstr(out, "TERM=xterm"));
    int vars = 0;
    for (const char *p = out; (p = strchr(p, '\n')); p++) vars++;
    CHECK(vars <= 5);  // those four, and PWD
    if (bus_was)
        setenv("DBUS_SESSION_BUS_ADDRESS", bus_was, 1);
    else
        unsetenv("DBUS_SESSION_BUS_ADDRESS");
    free(bus_was);
    // a PATH entry inside the project, or a relative one, does not count
    char path[4000], *was = strdup(getenv("PATH"));
    snprintf(path, sizeof path, "%s:.:rel:%s", project, was);
    setenv("PATH", path, 1);
    put(project, "cat", "#!/bin/sh\necho planted\n");
    char planted[700];
    snprintf(planted, sizeof planted, "%s/cat", project);
    chmod(planted, 0755);
    CHECK(!allowed("cat notes.txt") && !strcmp(out, "hello\n"));
    CHECK(!allowed("env") && !strstr(out, ":.:") && !strstr(out, ":rel:"));
    unlink(planted);
    setenv("PATH", was, 1);
    free(was);

    // an allowed command cannot come by a secret through a search; a command that was approved can read the project
    CHECK(!allowed("grep -r SECRET .") && !strstr(out, "env-SECRET") && !strstr(out, "key-SECRET") &&
          !strstr(out, "deep-SECRET") && strstr(out, "plain-SECRET"));
    CHECK(!approved("grep -r SECRET . | cat") && strstr(out, "env-SECRET"));  // a shell command: not covered

    // the agent's open files are not handed on
    int fd = open("/dev/null", O_RDONLY);
    int high = dup2(fd, 57);
    CHECK(!approved("ls /proc/self/fd | tr '\\n' ' '") && !strcmp(out, "0 1 2 3 "));
    close(high);
    close(fd);

    // output has a cap, and says so
    CHECK(!run_with("head -c 100000 /dev/zero | tr '\\0' a", (run_options){.approved = 1, .max_output = 1000}) &&
          res.truncated && res.bytes == 100000 && !res.exit_code);
    CHECK(strspn(out, "a") == 1000 && strstr(out + 1000, "output truncated after 1000 bytes") && out_len < 1100);

    // time limit: the whole tree dies, also what put itself in a session of its own
    double start = now();
    CHECK(!run_with("sleep 31.41 & setsid sleep 31.42 & sleep 31.43", (run_options){.approved = 1, .timeout_s = 1}) &&
          res.timed_out && res.exit_code == -1);
    CHECK(now() - start < 4 && gone("sleep 31.4"));
    // a background process does not keep the caller waiting, and ends with the command
    start = now();
    CHECK(!approved("sleep 32.41 & echo done") && !strcmp(out, "done\n") && now() - start < 3 && gone("sleep 32.41"));
    // cancel
    start = now();
    CHECK(!run_with("sleep 33.41", (run_options){.approved = 1, .stop = stop_after_300ms, .user = &start}) && res.cancelled &&
          now() - start < 3 && gone("sleep 33.41"));
    // the agent dies: so does the command
    pid_t child = fork();
    if (!child) {
        approved("sleep 34.41");
        _exit(0);
    }
    for (int i = 0; i < 100 && !running("sleep 34.41"); i++) usleep(20000);
    CHECK(running("sleep 34.41"));
    kill(child, SIGKILL);
    waitpid(child, NULL, 0);
    CHECK(gone("sleep 34.41"));
}

#define LOGIN "org.freedesktop.login1 /org/freedesktop/login1"
#define CAN_REBOOT "busctl --system call " LOGIN " org.freedesktop.login1.Manager CanReboot"

// The system's bus and systemd's own sockets: closed unless marked or granted. Everything sent towards the system's
// services here only reads, so that nothing can happen even if a fault left the bus open.
static void test_system_closed(void) {
    if (access("/run/dbus/system_bus_socket", F_OK) || system(CAN_REBOOT " > /dev/null")) {
        printf("SKIPPED: no system bus with logind here, the system-bus checks did not run\n");
        return;
    }
    static const char *const ways[] = {
        CAN_REBOOT,
        "DBUS_SYSTEM_BUS_ADDRESS=unix:path=/run/dbus/system_bus_socket " CAN_REBOOT,
        "DBUS_SYSTEM_BUS_ADDRESS=unix:path=/var/run/dbus/system_bus_socket " CAN_REBOOT,
        "busctl --system introspect " LOGIN,
        "busctl --system list --no-pager",
        "systemctl is-system-running | grep running",
        "busctl --system get-property org.freedesktop.systemd1 /org/freedesktop/systemd1 org.freedesktop.systemd1.Manager Version",
    };
    for (size_t i = 0; i < sizeof ways / sizeof *ways; i++)
        check(!approved(ways[i]) && res.exit_code && !res.system_bus, ways[i], __LINE__);
    static const char *const control[] = {"/run/systemd/io.systemd.Login", "/run/systemd/io.systemd.Manager",
                                          "/run/systemd/io.systemd.Hostname", "/run/systemd/netif/io.systemd.Network"};
    for (size_t i = 0; i < sizeof control / sizeof *control; i++) {
        if (access(control[i], F_OK)) continue;
        char line[200];
        snprintf(line, sizeof line, "test -S %s", control[i]);
        check(!approved(line) && res.exit_code == 1, control[i], __LINE__);
        check(!run_with(line, (run_options){.approved = 1, .system_access = 1}) && res.exit_code == 1, control[i], __LINE__);
    }

    // an unmarked pattern of the list gets no bus; the marked one does, and nothing else of /run/dbus
    CHECK(!allowed("systemctl status nginx.service") && res.exit_code && !res.system_bus && strstr(out, "Failed to connect"));
    CHECK(!allowed("systemctl status dbus.service") && !res.exit_code && strstr(out, "Active:") && res.system_bus &&
          !res.user_bus && !res.system_access);
    // system access: both buses, and it is recorded; without the yes it means nothing
    CHECK(!run_with(CAN_REBOOT, (run_options){.approved = 1, .system_access = 1}) && !res.exit_code && !strncmp(out, "s ", 2) &&
          res.system_bus && res.system_access);
    CHECK(!run_with("ls -A /run/dbus", (run_options){.approved = 1, .system_access = 1}) && !strcmp(out, "system_bus_socket\n"));
    CHECK(!run_with("systemctl status nginx.service", (run_options){.system_access = 1}) && !res.system_bus);
}

// the ways out of the sandbox through the user's services and the container daemons
static void test_closed(void) {
    char line[2000], run[64], bus[80], marker[700];
    snprintf(run, sizeof run, "/run/user/%u", (unsigned)geteuid());
    snprintf(bus, sizeof bus, "%s/bus", run);
    snprintf(marker, sizeof marker, "%s/escaped", base);

    // a runtime directory elsewhere is hidden too
    char fake[700], *was = getenv("XDG_RUNTIME_DIR") ? strdup(getenv("XDG_RUNTIME_DIR")) : NULL;
    snprintf(fake, sizeof fake, "%s/runtime", base);
    CHECK(!mkdir(fake, 0700));
    put(fake, "bus", "x");
    setenv("XDG_RUNTIME_DIR", fake, 1);
    snprintf(line, sizeof line, "ls -A '%s' | wc -l", fake);
    CHECK(!approved(line) && !strcmp(out, "0\n"));
    // a project inside it would be hidden with it
    setenv("XDG_RUNTIME_DIR", base, 1);
    chmod(base, 0700);
    CHECK(approved("true") == -1 && strstr(err, "runtime directory"));
    chmod(base, 0755);
    if (was)
        setenv("XDG_RUNTIME_DIR", was, 1);
    else
        unsetenv("XDG_RUNTIME_DIR");
    free(was);

    // the container daemons' sockets are no sockets inside, with or without system access
    static const char *const daemons[] = {"/run/docker.sock", "/var/run/docker.sock", "/var/snap/lxd/common/lxd/unix.socket"};
    for (size_t i = 0; i < sizeof daemons / sizeof *daemons; i++) {
        if (access(daemons[i], F_OK)) continue;
        snprintf(line, sizeof line, "test -S %s", daemons[i]);
        CHECK(!approved(line) && res.exit_code == 1);
        CHECK(!run_with(line, (run_options){.approved = 1, .system_access = 1}) && res.exit_code == 1);
    }
    if (!access("/usr/bin/docker", X_OK)) CHECK(!approved("docker ps") && res.exit_code);
    if (!access("/usr/bin/podman", X_OK) && !access("/run/podman", F_OK))
        CHECK(!approved("podman --remote ps") && res.exit_code);

    test_system_closed();

    if (access(bus, F_OK) || system("systemd-run --user --wait -q true")) {
        printf("SKIPPED: no user service manager here, the user-bus checks did not run\n");
        return;
    }
    // closed by default: every way to the user's services fails, also when the command sets the variables itself
    snprintf(line, sizeof line, "XDG_RUNTIME_DIR=%s systemd-run --user --wait -q touch '%s'", run, marker);
    CHECK(!unclassified(line, (run_options){0}) && res.exit_code && access(marker, F_OK));
    snprintf(line, sizeof line, "DBUS_SESSION_BUS_ADDRESS=unix:path=%s busctl --user list --no-pager", bus);
    CHECK(!approved(line) && res.exit_code);
    snprintf(line, sizeof line,
             "gdbus call --address unix:path=%s --dest org.freedesktop.DBus --object-path /org/freedesktop/DBus --method "
             "org.freedesktop.DBus.ListNames", bus);
    CHECK(!approved(line) && res.exit_code);
    snprintf(line, sizeof line, "ls -A %s | wc -l", run);
    CHECK(!approved(line) && !strcmp(out, "0\n") && !res.user_bus && !res.system_access);
    CHECK(!allowed("systemctl --user is-system-running") && res.exit_code && !res.user_bus);
    // the system's access means nothing without the yes
    CHECK(!run_with("systemctl --user is-system-running", (run_options){.system_access = 1}) && res.exit_code && !res.user_bus);

    // a marked pattern gets the bus
    CHECK(!allowed("systemctl --user status") && !res.exit_code && strstr(out, "State:") && res.user_bus && !res.system_access);
    CHECK(!allowed("busctl --user list") && !res.exit_code && strstr(out, "org.freedesktop"));
    // an approved command with system access reaches the user's services, and it is recorded
    snprintf(line, sizeof line, "systemd-run --user --wait -q touch '%s'", marker);
    CHECK(approved(line) == -1 && strstr(err, "outside the sandbox") && access(marker, F_OK));
    CHECK(!unclassified(line, (run_options){0}) && res.exit_code && access(marker, F_OK));
    CHECK(!unclassified(line, (run_options){.system_access = 1}) && !res.exit_code && !access(marker, F_OK) &&
          res.system_access && res.user_bus);
    unlink(marker);
    // the rest of the runtime directory stays hidden
    snprintf(line, sizeof line, "cd %s && find . -mindepth 1 | sort | tr '\\n' ' '", run);
    CHECK(!run_with(line, (run_options){.approved = 1, .system_access = 1}) && !strcmp(out, "./bus ./systemd ./systemd/private "));
    // such a command shares the process list: the time limit still ends what it started
    double start = now();
    CHECK(!run_with("sleep 35.41 & setsid sleep 35.42 & sleep 35.43",
                    (run_options){.approved = 1, .system_access = 1, .timeout_s = 1}) && res.timed_out);
    CHECK(now() - start < 4 && gone("sleep 35.4"));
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
    snprintf(home, sizeof home, "%s/home", base);
    char p[1200];
    if (mkdir(base, 0755) || mkdir(project, 0755) || mkdir(home, 0755)) return 2;
    setenv("HOME", home, 1);
    snprintf(p, sizeof p, "%s/.ssh", home);
    if (mkdir(p, 0700)) return 2;
    put(home, ".ssh/id_ed25519", "home-SECRET\n");
    put(base, "outside.txt", "out\n");
    put(project, "notes.txt", "hello\n");
    put(project, "my file.txt", "m\n");
    put(project, "a;b|c$d.txt", "m\n");
    put(project, "a*b", "m\n");
    put(project, ".env", "env-SECRET\n");
    put(project, "ok.txt", "plain-SECRET\n");
    put(project, "server.pem", "key-SECRET\n");
    put(project, ".gitignore", "x\n");
    snprintf(p, sizeof p, "%s/sub", project);
    if (mkdir(p, 0755)) return 2;
    put(project, "sub/credentials", "deep-SECRET\n");
    snprintf(p, sizeof p, "%s/src", project);
    if (mkdir(p, 0755)) return 2;
    snprintf(p, sizeof p, "%s/escape", project);
    if (symlink("../outside.txt", p)) return 2;
    snprintf(p, sizeof p, "%s/plain", project);
    if (symlink(".env", p)) return 2;
    snprintf(p, sizeof p, "%s/homekey", project);
    if (symlink("../home/.ssh/id_ed25519", p)) return 2;
    if (CHECK(!agent_project_set(project, err, sizeof err))) {
        test_allowlist();
        test_classify();
        test_run();
        test_closed();
    }
    nftw(base, remove_one, 16, FTW_DEPTH | FTW_PHYS);
    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
