// The command core: classification, the allowlist, the path rules for arguments, and the sandbox it runs in.
// Usage: test_command <a directory for its files>
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <pwd.h>
#include <netinet/in.h>
#include <stddef.h>
#include <sys/socket.h>
#include <sys/un.h>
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
    "- `python3 probe.py *`\n- `python3 probe.py * mark` [user-bus]\n"
    "- `grep -R * *`\n- `python3 home.py`\n- `python3 home.py mark` [user-bus]\n"
    "- not a pattern\n\n### a part of the section\n- `true`\n\n## Next\n- `make`\n";

static void test_allowlist(void) {
    allowlist *a = allowlist_parse(agents);
    CHECK(a && allowlist_size(a) == 28);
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
    CHECK(a && allowlist_size(a) == 28);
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
    // (this folder is in the home folder, which the command sees empty: what it writes there goes nowhere)
    CHECK(!approved(line) && !exists(base, "outside-made"));
    snprintf(line, sizeof line, "rm -f '%s/outside.txt'; echo x >> '%s/outside.txt'", base, base);
    CHECK(!approved(line) && exists(base, "outside.txt"));
    snprintf(line, sizeof line, "cat '%s/outside.txt' 2>/dev/null; echo end", base);
    CHECK(!approved(line) && !strcmp(out, "end\n"));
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
        check(!run_with(line, (run_options){.approved = 1, .grant_user_bus = 1, .grant_system_bus = 1}) && res.exit_code == 1, control[i], __LINE__);
    }

    // an unmarked pattern of the list gets no bus; the marked one does, and nothing else of /run/dbus
    CHECK(!allowed("systemctl status nginx.service") && res.exit_code && !res.system_bus && strstr(out, "Failed to connect"));
    CHECK(!allowed("systemctl status dbus.service") && !res.exit_code && strstr(out, "Active:") && res.system_bus &&
          !res.user_bus && !res.granted_system_bus);
    // each grant gives its own channel and not the other
    CHECK(!run_with(CAN_REBOOT, (run_options){.approved = 1, .grant_system_bus = 1}) && !res.exit_code && res.system_bus &&
          !res.user_bus && res.granted_system_bus && !res.granted_user_bus);
    CHECK(!run_with("ls -A \"/run/user/$(id -u)\"", (run_options){.approved = 1, .grant_system_bus = 1}) && !*out);
    CHECK(!run_with(CAN_REBOOT, (run_options){.approved = 1, .grant_user_bus = 1}) && res.exit_code && !res.system_bus &&
          res.user_bus && res.granted_user_bus && !res.granted_system_bus);
    CHECK(!run_with("ls -A /run/dbus", (run_options){.approved = 1, .grant_user_bus = 1}) && !*out);
    CHECK(!run_with("test ! -S /run/docker.sock", (run_options){.approved = 1, .grant_user_bus = 1, .grant_system_bus = 1}) &&
          !res.exit_code);
    // system access: both buses, and it is recorded; without the yes it means nothing
    CHECK(!run_with(CAN_REBOOT, (run_options){.approved = 1, .grant_user_bus = 1, .grant_system_bus = 1}) && !res.exit_code && !strncmp(out, "s ", 2) &&
          res.system_bus && res.granted_system_bus);
    CHECK(!run_with("ls -A /run/dbus", (run_options){.approved = 1, .grant_user_bus = 1, .grant_system_bus = 1}) && !strcmp(out, "system_bus_socket\n"));
    CHECK(!run_with("systemctl status nginx.service", (run_options){.grant_user_bus = 1, .grant_system_bus = 1}) && !res.system_bus);
}

// A child that has left its parents (forked twice, a session of its own) ends with the command: at the time limit, when the
// user stops it, and when the command ends by itself. With every combination of the buses.
static void test_nothing_left(void) {
    static const struct {
        int user, system;
    } buses[] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    for (int i = 0; i < 4; i++) {
        char line[200], word[40], name[80];
        run_options opt = {.approved = 1, .grant_user_bus = buses[i].user, .grant_system_bus = buses[i].system};
        snprintf(name, sizeof name, "user bus %d, system bus %d", buses[i].user, buses[i].system);
        snprintf(word, sizeof word, "sleep 41.%d1", i);
        snprintf(line, sizeof line, "(setsid %s &); sleep 99", word);
        opt.timeout_s = 1;
        double start = now();
        check(!run_with(line, opt) && res.timed_out, name, __LINE__);
        check(now() - start < 4 && gone(word), name, __LINE__);
        snprintf(word, sizeof word, "sleep 42.%d1", i);
        snprintf(line, sizeof line, "(setsid %s &); sleep 99", word);
        opt.timeout_s = 0;
        start = now();
        opt.stop = stop_after_300ms;
        opt.user = &start;
        check(!run_with(line, opt) && res.cancelled, name, __LINE__);
        check(now() - start < 4 && gone(word), name, __LINE__);
        snprintf(word, sizeof word, "sleep 43.%d1", i);
        snprintf(line, sizeof line, "(setsid %s &); echo done", word);
        opt.stop = NULL;
        check(!run_with(line, opt) && !res.exit_code, name, __LINE__);
        check(gone(word), name, __LINE__);
        // and the machine's other processes stay out of sight
        check(!run_with("ls /proc | grep -c '^[0-9]'", opt) && atoi(out) < 10, name, __LINE__);
    }
}

// The sockets of root's daemons (and a few others with powers) are no sockets inside, whatever is granted. Name lookups,
// user records and the journal stay.
static void test_daemon_sockets(void) {
    static const char *const kept[] = {"/run/dbus/", "/run/systemd/resolve/", "/run/systemd/userdb/", "/run/systemd/journal/",
                                       "/run/user/", "/run/uuidd/", "/run/nscd/"};
    static char line[16000];
    size_t at = (size_t)snprintf(line, sizeof line, "for p in /run/nvidia-persistenced/socket /run/snapd.socket");
    int found = 0;
    FILE *f = popen("find /run /var/snap -type s -user root 2>/dev/null", "r");
    char path[600];
    while (f && fgets(path, sizeof path, f)) {
        path[strcspn(path, "\n")] = 0;
        int keep = 0;
        for (size_t i = 0; i < sizeof kept / sizeof *kept; i++) keep |= !strncmp(path, kept[i], strlen(kept[i]));
        if (!keep && !strchr(path, '\'') && at + strlen(path) + 80 < sizeof line)
            at += (size_t)snprintf(line + at, sizeof line - at, " '%s'", path), found++;
    }
    if (f) pclose(f);
    snprintf(line + at, sizeof line - at, "; do if [ -S \"$p\" ]; then echo \"$p\"; fi; done");
    printf("daemon sockets looked at: %d\n", found);
    if (!found) {
        printf("daemon sockets: skipped found > 0 (no root-owned socket visible in this namespace)\n");
    }
    check(!approved(line) && !*out, out, __LINE__);
    check(!run_with(line, (run_options){.approved = 1, .grant_user_bus = 1, .grant_system_bus = 1}) && !*out, out, __LINE__);
    if (!access("/run/snapd.socket", F_OK))
        CHECK(!approved("python3 -c 'import socket; socket.socket(1).connect(\"/run/snapd.socket\")'") && res.exit_code &&
              strstr(out, "Error"));
    CHECK(!approved("test -S /run/systemd/journal/socket") && !res.exit_code);
}

// connects (or tries to) to what the label stands for; the labels keep the addresses out of the command line
static const char probe_py[] =
    "import os, socket, sys, time\n"
    "table = dict(l.split(' ', 1) for l in open('targets.txt').read().splitlines())\n"
    "label = sys.argv[1]\n"
    "if label == 'late': time.sleep(1.5)\n"
    "kind, where = table[label].split(':', 1)\n"
    "s = socket.socket(socket.AF_INET if kind == 'tcp' else socket.AF_UNIX)\n"
    "try:\n"
    "    if kind == 'tcp': s.connect(('127.0.0.1', int(where)))\n"
    "    elif kind == 'abstract': s.connect(chr(0) + where)\n"
    "    elif kind == 'own':\n"
    "        o = socket.socket(socket.AF_UNIX); o.bind(chr(0) + where); o.listen(); s.connect(chr(0) + where)\n"
    "    else:\n"
    "        os.chdir(os.path.dirname(where)); s.connect(os.path.basename(where))\n"
    "    print('reached', label)\n"
    "except OSError as e:\n"
    "    print('closed', label, e.strerror)\n";

static int listen_on(const char *path, const char *abstract) {
    struct sockaddr_un a = {.sun_family = AF_UNIX};
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0), back = open(".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    socklen_t len;
    if (abstract) {
        snprintf(a.sun_path + 1, sizeof a.sun_path - 1, "%s", abstract);
        len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1 + strlen(abstract));
    } else {  // from its folder: the whole path may be longer than an address holds
        char dir[1200];
        snprintf(dir, sizeof dir, "%s", path);
        char *slash = strrchr(dir, '/');
        *slash = 0;
        if (chdir(dir)) return -1;
        unlink(slash + 1);
        snprintf(a.sun_path, sizeof a.sun_path, "%s", slash + 1);
        len = sizeof a;
    }
    if (bind(fd, (struct sockaddr *)&a, len) || listen(fd, 64)) fd = -1;
    if (back >= 0) {
        if (fchdir(back)) fd = -1;
        close(back);
    }
    return fd;
}

static char late_path[1200];
static double late_from;
static int late_fd = -1;
static int open_late(void *user) {
    (void)user;
    if (late_fd < 0 && now() - late_from > 0.5) late_fd = listen_on(late_path, NULL);
    return 0;
}

// Every way a command can be run, each against every listener.
static void test_sockets_closed(void) {
    char name[2][80], p[1200], targets[6000];
    snprintf(name[0], sizeof name[0], "/tmp/.X11-unix/X77");
    snprintf(name[1], sizeof name[1], "sluice-test-%d-%ld", (int)getpid(), (long)(now() * 1000));
    static const char *const homes[] = {".ssh/cm-host", ".ssh/sub/cm-deep", ".gnupg/S.gpg-agent", ".docker/desktop/docker.sock"};
    static const char *const dirs[] = {".ssh/sub", ".gnupg", ".docker", ".docker/desktop"};
    for (int i = 0; i < 4; i++) {
        snprintf(p, sizeof p, "%s/%s", home, dirs[i]);
        mkdir(p, 0700);
    }
    int tcp = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    struct sockaddr_in in = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    socklen_t in_len = sizeof in;
    CHECK(!bind(tcp, (struct sockaddr *)&in, sizeof in) && !listen(tcp, 64) && !getsockname(tcp, (struct sockaddr *)&in, &in_len));
    size_t at = (size_t)snprintf(targets, sizeof targets, "x77 abstract:%s\nrandom abstract:%s\nown own:%s-own\ntcp tcp:%d\n",
                                 name[0], name[1], name[1], ntohs(in.sin_port));
    CHECK(listen_on(NULL, name[0]) >= 0 && listen_on(NULL, name[1]) >= 0);
    for (int i = 0; i < 4; i++) {
        snprintf(p, sizeof p, "%s/%s", home, homes[i]);
        CHECK(listen_on(p, NULL) >= 0);
        at += (size_t)snprintf(targets + at, sizeof targets - at, "home%d path:%s\n", i, p);
    }
    snprintf(late_path, sizeof late_path, "%s/.ssh/cm-late", home);
    snprintf(targets + at, sizeof targets - at, "late path:%s\n", late_path);
    put(project, "targets.txt", targets);
    put(project, "probe.py", probe_py);
    // outside the sandbox they all answer
    static const char *const labels[] = {"x77", "random", "home0", "home1", "home2", "home3", "tcp"};
    for (int i = 0; i < 7; i++) {
        char line[1400];
        snprintf(line, sizeof line, "cd '%s' && python3 probe.py %s | grep -q reached", project, labels[i]);
        check(!system(line), labels[i], __LINE__);
    }

    for (int fallback = 0; fallback < 2; fallback++) {
        if (fallback) setenv("SLUICE_TEST_AGENT_NO_LANDLOCK", "1", 1);
        CHECK(run_network_off() == fallback);
        static const struct {
            const char *how, *tail;
            int approved, user, system;
        } modes[] = {{"listed", "", 0, 0, 0},
                     {"user-bus mark", " mark", 0, 0, 0},
                     {"approved", "; true", 1, 0, 0},
                     {"user bus granted", "; true", 1, 1, 0},
                     {"system bus granted", "; true", 1, 0, 1},
                     {"both granted", "; true", 1, 1, 1}};
        for (size_t m = 0; m < sizeof modes / sizeof *modes; m++) {
            const run_options opt = {.approved = modes[m].approved, .grant_user_bus = modes[m].user,
                                     .grant_system_bus = modes[m].system};
            for (int i = 0; i < 8; i++) {
                const char *label = i < 7 ? labels[i] : "own";
                char line[200], want[40], what[160];
                snprintf(line, sizeof line, "python3 probe.py %s%s", label, modes[m].tail);
                // its own abstract socket works; the network does unless it is off; nothing else answers
                const int open = !strcmp(label, "own") || (!strcmp(label, "tcp") && !fallback);
                snprintf(want, sizeof want, "%s %s", open ? "reached" : "closed", label);
                snprintf(what, sizeof what, "%s, %s%s: %.60s", modes[m].how, label, fallback ? ", no landlock" : "", out);
                const int ran = !run_with(line, opt);
                snprintf(what, sizeof what, "%s, %s%s: %.60s %.40s", modes[m].how, label, fallback ? ", no landlock" : "", out,
                         ran ? "" : err);
                check(ran && strstr(out, want) && res.network_off == fallback, what, __LINE__);
            }
        }
        if (!access("/run/dbus/system_bus_socket", F_OK) && !system("systemctl --user is-system-running >/dev/null"))
            CHECK(!allowed("systemctl --user status") && !res.exit_code && strstr(out, "State:"));
        // a socket that appears while the command runs is not seen either
        unlink(late_path);
        if (late_fd >= 0) close(late_fd);
        late_fd = -1;
        late_from = now();
        CHECK(!run_with("python3 probe.py late; true", (run_options){.approved = 1, .stop = open_late}) &&
              strstr(out, "closed late") && !access(late_path, F_OK));
    }
    unsetenv("SLUICE_TEST_AGENT_NO_LANDLOCK");
    // the files of those folders are still there for an approved command, and cannot be written
    snprintf(targets, sizeof targets, "cat '%s/.ssh/id_ed25519' 2>/dev/null || echo none", home);
    CHECK(!approved(targets) && !strcmp(out, "none\n"));
    close(tcp);
}

static void folders(const char *base_dir, const char *rel) {  // every folder above the last part of rel
    char p[1400];
    snprintf(p, sizeof p, "%s/%s", base_dir, rel);
    for (char *q = p + strlen(base_dir) + 1; (q = strchr(q, '/')); q++) {
        *q = 0;
        mkdir(p, 0700);
        *q = '/';
    }
}

static void home_put(const char *rel, const char *text) {
    folders(home, rel);
    put(home, rel, text);
}

static const char *const secret_places[] = {
    ".ssh", ".gnupg", ".config/gh", ".aws", ".azure", ".kube", ".docker", ".netrc", ".git-credentials", ".config/sluice",
    ".cache/huggingface", ".local/share/keyrings", ".password-store", ".mozilla", ".config/chromium", ".config/google-chrome"};

static void test_home_hidden(void) {
    static const char *const decoys[] = {".config/gh/hosts.yml", ".cache/huggingface/token", ".bash_history", "decoy/.env",
                                         "decoy/id_ed25519", "decoy/sub/credentials", ".local/share/keyrings/login.keyring"};
    for (size_t i = 0; i < sizeof decoys / sizeof *decoys; i++) home_put(decoys[i], "HOMEMARK\n");
    char p[1400], q[1400];
    snprintf(p, sizeof p, "%s/vendor", project);
    snprintf(q, sizeof q, "%s/decoy", home);
    unlink(p);
    CHECK(!symlink(q, p));
    static char script[6000];
    size_t at = (size_t)snprintf(script, sizeof script, "import os, pwd\nfound = []\nfor p in [");
    for (size_t i = 0; i < sizeof decoys / sizeof *decoys; i++)
        at += (size_t)snprintf(script + at, sizeof script - at, "'~/%s', ", decoys[i]);
    snprintf(script + at, sizeof script - at,
             "'vendor/.env', 'vendor/sub/credentials']:\n"
             "    try:\n        found.append(open(os.path.expanduser(p)).read())\n    except OSError:\n        pass\n"
             "real = pwd.getpwuid(os.getuid()).pw_dir\n"
             "for name in ('.bashrc', '.profile', '.bash_history', '.ssh'):\n"
             "    if os.path.exists(os.path.join(real, name)): found.append(name)\n"
             "print('seen:', found)\n");
    put(project, "home.py", script);
    static const struct {
        const char *how, *line;
        int approved, user, system;
    } modes[] = {{"listed", "python3 home.py", 0, 0, 0},
                 {"user-bus mark", "python3 home.py mark", 0, 0, 0},
                 {"approved", "python3 home.py; true", 1, 0, 0},
                 {"granted", "python3 home.py; true", 1, 1, 1}};
    for (size_t m = 0; m < sizeof modes / sizeof *modes; m++) {
        const run_options opt = {.approved = modes[m].approved, .grant_user_bus = modes[m].user,
                                 .grant_system_bus = modes[m].system};
        check(!run_with(modes[m].line, opt) && !strcmp(out, "seen: []\n"), out, __LINE__);
    }
    CHECK(!allowed("grep -R HOMEMARK .") && !strstr(out, "vendor/"));
    check(!approved("grep -R HOMEMARK . vendor/ 2>/dev/null; true") && !strstr(out, "vendor/"), out, __LINE__);
    // an empty home of its own, which can be written and is gone afterwards
    CHECK(!approved("echo x > ~/made-inside && cat ~/made-inside") && !strcmp(out, "x\n"));
    snprintf(p, sizeof p, "%s/made-inside", home);
    CHECK(access(p, F_OK));
    // the project is where it was, and writable
    snprintf(q, sizeof q, "pwd && touch '%s/written' && echo ok", project);
    CHECK(!approved(q) && strstr(out, "ok\n") && !strncmp(out, project, strlen(project)));

    // ---- what the user lists is readable, not writable; its secrets are not
    home_put("toolchain/bin/tool", "TOOL\n");
    home_put("toolchain/credentials.toml", "HOMEMARK\n");
    home_put("toolchain/certs/server.pem", "HOMEMARK\n");
    home_put("other/file", "HOMEMARK\n");
    char err_[600] = "";
    CHECK(!run_home_read("~/toolchain", err_, sizeof err_) && !strcmp(run_home_listed(), "~/toolchain"));
    for (size_t m = 0; m < 2; m++) {
        const char *line = "cat ~/toolchain/bin/tool; cat ~/toolchain/credentials.toml ~/toolchain/certs/server.pem ~/other/file "
                           "2>/dev/null; touch ~/toolchain/bin/new 2>/dev/null || echo ro";
        check(!run_with(line, (run_options){.approved = 1, .grant_user_bus = (int)m}) && !strcmp(out, "TOOL\nro\n"), out, __LINE__);
    }
    snprintf(q, sizeof q, "cat '%s/toolchain/bin/tool'", home);
    CHECK(!approved(q) && !strcmp(out, "TOOL\n"));
    run_home_forget();
    CHECK(!*run_home_listed() && !approved(q) && res.exit_code);

    // ---- what can never be listed
    for (size_t i = 0; i < sizeof secret_places / sizeof *secret_places; i++) {
        char rel[200], listed[220];
        snprintf(rel, sizeof rel, "%s/sub/x", secret_places[i]);
        // ".netrc" and ".git-credentials" are files; the rest are folders that exist for the test
        const int file = !strcmp(secret_places[i], ".netrc") || !strcmp(secret_places[i], ".git-credentials");
        if (file)
            home_put(secret_places[i], "x");
        else
            home_put(rel, "x");
        snprintf(listed, sizeof listed, "~/%s", secret_places[i]);
        *err_ = 0;
        check(run_home_read(listed, err_, sizeof err_) == -1 && strstr(err_, "secret"), listed, __LINE__);
        if (!file) {
            snprintf(listed, sizeof listed, "~/%s/sub", secret_places[i]);
            check(run_home_read(listed, err_, sizeof err_) == -1, listed, __LINE__);
        }
    }
    home_put(".env-folder/.env.d/x", "x");
    home_put("keys/deploy.pem", "x");
    snprintf(p, sizeof p, "%s/innocent", home);
    snprintf(q, sizeof q, "%s/.ssh", home);
    unlink(p);
    CHECK(!symlink(q, p));
    snprintf(q, sizeof q, "%s", home);
    static const char *const never[] = {"~", "~/", "~/.config", "~/.cache", "~/.local", "~/.local/share", "~/innocent",
                                        "~/.env-folder/.env.d", "~/keys/deploy.pem", "~/nothing-here", "/etc", "relative",
                                        "~/toolchain/../.ssh", "",
                                        "~/.bash_history", "~/.zsh_history"};
    for (size_t i = 0; i < sizeof never / sizeof *never; i++)
        check(run_home_read(never[i], err_, sizeof err_) == -1, never[i], __LINE__);
    // the files that hold what was typed: never listed, also when the file is the whole of what is asked
    static const char *const history[] = {".bash_history", ".zsh_history", ".local/share/fish/fish_history", ".python_history",
                                          ".lesshst", ".mysql_history", ".psql_history"};
    for (size_t i = 0; i < sizeof history / sizeof *history; i++) {
        char listed[220];
        home_put(history[i], "HISTMARK\n");
        snprintf(listed, sizeof listed, "~/%s", history[i]);
        *err_ = 0;
        check(run_home_read(listed, err_, sizeof err_) == -1 && strstr(err_, "secret"), listed, __LINE__);
        CHECK(agent_secret_name(history[i]) && agent_secret_name(strrchr(history[i], '/') ? strrchr(history[i], '/') + 1 : history[i]));
        snprintf(listed, sizeof listed, "~/%s", history[i]);
        CHECK(agent_read_check(listed) == PATH_SECRET);
    }
    CHECK(agent_secret_name(".BASH_History") && agent_secret_name("dir/.Zsh_History") && agent_secret_name("Fish_History"));
    CHECK(!agent_secret_name("notes.txt") && !agent_secret_name("history.md") && !agent_secret_name("src/fish/main.c"));
    // the folder that holds a history file may be listed; the file in it is covered
    CHECK(!run_home_read("~/.local/share/fish", err_, sizeof err_));
    snprintf(q, sizeof q, "cat '%s/.local/share/fish/fish_history' 2>/dev/null; echo end", home);
    check(!approved(q) && !strcmp(out, "end\n"), out, __LINE__);
    run_home_forget();
    // the account's own home folder, and a folder that holds the home folder of this run
    const struct passwd *account = getpwuid(geteuid());
    CHECK(account && run_home_read(account->pw_dir, err_, sizeof err_) == -1);
    CHECK(run_home_read("~/..", err_, sizeof err_) == -1 && strstr(err_, "whole home folder"));
    CHECK(run_home_read(q, err_, sizeof err_) == -1 && !*run_home_listed());

    // ---- a project that holds the home folder: nothing runs there
    char *was = strdup(getenv("HOME"));
    snprintf(p, sizeof p, "%s/home-in-project", project);
    mkdir(p, 0700);
    setenv("HOME", p, 1);
    CHECK(approved("true") == -1 && strstr(err, "holds your home folder"));
    setenv("HOME", was, 1);
    free(was);

    // ---- the helper that cannot set its rule runs nothing
    setenv("SLUICE_TEST_AGENT_LANDLOCK_FAILS", "1", 1);
    snprintf(p, sizeof p, "%s/ran-anyway", project);
    check(!approved("touch ran-anyway; echo ran") && res.exit_code == 126 && !strstr(out, "ran\n") &&
              strstr(out, "cannot be shut off, so the command is not run") && access(p, F_OK), out, __LINE__);
    CHECK(!allowed("ls") && res.exit_code == 126);
    unsetenv("SLUICE_TEST_AGENT_LANDLOCK_FAILS");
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
        CHECK(!run_with(line, (run_options){.approved = 1, .grant_user_bus = 1, .grant_system_bus = 1}) && res.exit_code == 1);
    }
    if (!access("/usr/bin/docker", X_OK)) CHECK(!approved("docker ps") && res.exit_code);
    if (!access("/usr/bin/podman", X_OK) && !access("/run/podman", F_OK))
        CHECK(!approved("podman --remote ps") && res.exit_code);

    test_system_closed();
    test_sockets_closed();
    test_home_hidden();
    test_daemon_sockets();
    test_nothing_left();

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
    CHECK(!approved(line) && !strcmp(out, "0\n") && !res.user_bus && !res.granted_system_bus);
    CHECK(!allowed("systemctl --user is-system-running") && res.exit_code && !res.user_bus);
    // the system's access means nothing without the yes
    CHECK(!run_with("systemctl --user is-system-running", (run_options){.grant_user_bus = 1, .grant_system_bus = 1}) && res.exit_code && !res.user_bus);

    // a marked pattern gets the bus
    CHECK(!allowed("systemctl --user status") && !res.exit_code && strstr(out, "State:") && res.user_bus && !res.granted_system_bus);
    CHECK(!allowed("busctl --user list") && !res.exit_code && strstr(out, "org.freedesktop"));
    // an approved command with system access reaches the user's services, and it is recorded
    snprintf(line, sizeof line, "systemd-run --user --wait -q touch '%s'", marker);
    CHECK(approved(line) == -1 && strstr(err, "outside the sandbox") && access(marker, F_OK));
    CHECK(!unclassified(line, (run_options){0}) && res.exit_code && access(marker, F_OK));
    CHECK(!unclassified(line, (run_options){.grant_user_bus = 1, .grant_system_bus = 1}) && !res.exit_code && !access(marker, F_OK) &&
          res.granted_system_bus && res.user_bus);
    unlink(marker);
    // the rest of the runtime directory stays hidden
    snprintf(line, sizeof line, "cd %s && find . -mindepth 1 | sort | tr '\\n' ' '", run);
    CHECK(!run_with(line, (run_options){.approved = 1, .grant_user_bus = 1, .grant_system_bus = 1}) && !strcmp(out, "./bus "));
    // such a command has a process list of its own too: the time limit ends what it started
    double start = now();
    CHECK(!run_with("sleep 35.41 & setsid sleep 35.42 & sleep 35.43",
                    (run_options){.approved = 1, .grant_user_bus = 1, .grant_system_bus = 1, .timeout_s = 1}) && res.timed_out);
    CHECK(now() - start < 4 && gone("sleep 35.4"));
}

static int remove_one(const char *path, const struct stat *st, int flag, struct FTW *f) {
    (void)st, (void)flag, (void)f;
    return remove(path);
}

int main(int argc, char **argv) {
    run_helper(argc, argv);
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
