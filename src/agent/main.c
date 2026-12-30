// sluice-agent: the chat screen (ui.c), or with --once one prompt and one streamed reply. docs/dev/agent.md.
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "client.h"
#include "command.h"
#include "cpu_check.h"
#include "paths.h"
#include "prompt.h"
#include "compact.h"
#include "run.h"
#include "session.h"
#include "screen.h"
#include "toolrun.h"
#include "request.h"
#include "task.h"
#include "term.h"
#include "ui.h"

enum { EXIT_DONE = 0, EXIT_SERVER = 1, EXIT_USAGE = 2, EXIT_CONNECTION = 3, EXIT_CUT = 4, EXIT_INTERRUPTED = 130 };

#define MAX_CALLS 64
#define MAX_ARGUMENT_BYTES (1 << 20)  // of one call
#define MAX_KEY_BYTES 511

static const char usage[] =
    "Quick start:\n"
    "  sluice-download qwen4-xe2-q4-d8\n"
    "  sluice-server qwen4-xe2-q4-d8 --unix\n"
    "  sluice-agent\n"
    "\n"
    "usage: sluice-agent [options]                  chat on the full screen (needs a terminal)\n"
    "       sluice-agent -p PROMPT [options]        send PROMPT and write the reply to standard output\n"
    "       sluice-agent --task TEXT|@FILE [options]  do a task without a terminal: the tool loop, plain transcript\n"
    "Talks to a sluice server (or another OpenAI-style server).\n"
    "  -C, --project DIR     the project folder (default: the current one)\n"
    "  -p, --once PROMPT     send one prompt and write the reply to standard output\n"
    "  -u, --url URL         http://HOST[:PORT], :PORT, or unix:/path; default $XDG_RUNTIME_DIR/sluice/server.sock\n"
    "      --port N          shorthand for --url http://127.0.0.1:N\n"
    "  -m, --model NAME      the model to ask for (default sluice)\n"
    "  -n, --max-tokens N    the longest reply\n"
    "  -r, --resume [ID]     go on with the latest session of this project, or with the session ID (see /sessions)\n"
    "      --mouse           capture mouse wheel, clicks, and drag-to-copy (default on fixed screen)\n"
    "      --no-mouse        disable mouse capture (default with --main-screen)\n"
    "      --main-screen     render on the main screen with native scrollback (keeps conversation on exit)\n"
    "      --theme NAME      dark, light or auto (default: SLUICE_AGENT_THEME, else dark)\n"
    "      --ascii           ASCII characters only on the screen (automatic without a UTF-8 locale)\n"
    "      --tool-rounds N   the most rounds of tool calls in one turn (default: SLUICE_AGENT_TOOL_ROUNDS, else 20)\n"
    "      --approval-delay MS  how long a new approval card ignores the keys (default: SLUICE_AGENT_APPROVAL_DELAY, else 600)\n"
    "      --command-timeout S  the time limit of a command (default: SLUICE_AGENT_COMMAND_TIMEOUT, else 120)\n"
    "      --home-read PATH  let commands read this part of your home folder (repeatable; also SLUICE_AGENT_HOME_READ=A:B)\n"
    "      --allow-remote    permit an address outside this machine and the local network (not encrypted)\n"
    "      --api-key-file FILE  the server's API key, from the first line of FILE (TCP only)\n"
    "      --compact-keep N  turns that /compact keeps as they are (default: SLUICE_AGENT_COMPACT_KEEP, else 2)\n"
    "      --compact-at PERCENT  offer /compact at this share of the context, 0 never (default: SLUICE_AGENT_COMPACT_AT, else 75)\n"
    "      --auto-compact-at PERCENT  compact by itself before a request at this share of the context, 0 never\n"
    "                        (default: SLUICE_AGENT_AUTO_COMPACT_AT, else 80); --compact-at applies only with 0\n"
    "      --context-tokens N  the context in tokens, 256 to 16000000, if the server does not say (default: SLUICE_AGENT_CONTEXT_TOKENS)\n"
    "      --persona NAME    gideon (default: SLUICE_AGENT_PERSONA, else gideon) or none: a plain assistant, the safety rules stay\n"
    "      --settings FILE   per-model settings (the format of sluice's profiles)\n"
    "      --prompt FILE     the system prompt (default: MODEL.prompt, else default.prompt, else the built-in one)\n"
    "      --timeout SECONDS give up after this long without a byte from the server (default 600)\n"
    "      --record FILE     with --task: write the run record (JSON) to FILE, a place outside the project\n"
    "      --task-time-limit S  with --task: end the run after S seconds\n"
    "  -h, --help            this text\n"
    "  -V, --version         print the version and exit\n"
    "With --task nothing that needs approval is approved: an edit and a command outside the allowlist are refused.\n"
    "Exit status: 0 done; 1 the server reported an error, or the output failed; 2 wrong use; 3 no server, or the reply\n"
    "was lost; 4 the reply was cut short; 5 --task reached the limit of tool rounds; 6 --task reached its time limit;\n"
    "7 this CPU lacks instructions that the program was built with; 130 cancelled with Ctrl-C.\n";

static volatile sig_atomic_t interrupted;

static void on_signal(int sig) {
    (void)sig;
    interrupted = 1;
}

typedef struct {
    char *name, *arguments;
    size_t len;
} call;

typedef struct {
    int tty;          // standard output is a terminal: the server's text is made safe for it
    int write_failed;
    int at_line_start;
    size_t thought;   // characters of thinking not yet reported
    const char *over;  // the reply is beyond a limit: it is dropped, and said so
    call calls[MAX_CALLS];
} output;

static void put(output *o, const char *s, size_t n) {
    if (!n || o->write_failed) return;
    if (fwrite(s, 1, n, stdout) != n || fflush(stdout)) o->write_failed = 1;
    o->at_line_start = s[n - 1] == '\n';
}

// text from the server
static void put_text(output *o, const char *s, size_t n, int multiline) {
    if (!o->tty) {
        put(o, s, n);
        return;
    }
    char *safe = term_clean(s, n, multiline, 0);
    put(o, safe, strlen(safe));
    free(safe);
}

static void put_line_start(output *o) {
    if (!o->at_line_start) put(o, "\n", 1);
}

// the thinking is folded into one line
static void fold(output *o) {
    if (!o->thought) return;
    char line[64];
    int n = snprintf(line, sizeof line, "[thinking, folded: %zu characters]\n", o->thought);
    o->thought = 0;
    put_line_start(o);
    put(o, line, (size_t)n);
}

static void on_reasoning(void *user, const char *text, size_t len) {
    output *o = user;
    for (size_t i = 0; i < len; i++) o->thought += ((unsigned char)text[i] & 0xc0) != 0x80;
}

static void on_content(void *user, const char *text, size_t len) {
    output *o = user;
    fold(o);
    put_text(o, text, len, 1);
}

static void on_tool_call(void *user, int index, const char *id, const char *name, const char *arguments) {
    (void)id;
    output *o = user;
    if (o->over) return;
    if (index < 0 || index >= MAX_CALLS) {
        o->over = "the reply has more than 64 tool calls (or a call without a usable number)";
        return;
    }
    call *c = &o->calls[index];
    if (name && !c->name && !(c->name = strdup(name))) o->over = "out of memory for a tool call";
    size_t n = strlen(arguments);
    if (!n) return;
    if (n > MAX_ARGUMENT_BYTES - c->len) {
        o->over = "a tool call's arguments are longer than 1 MiB";
        return;
    }
    char *grown = realloc(c->arguments, c->len + n);
    if (!grown) {
        o->over = "out of memory for a tool call's arguments";
        return;
    }
    c->arguments = grown;
    memcpy(c->arguments + c->len, arguments, n);
    c->len += n;
}

static int on_stop(void *user) {
    const output *o = user;
    return interrupted || o->write_failed || o->over;
}

// the calls the model asked for: --once offers no tools and runs none
static void put_calls(output *o) {
    for (int i = 0; i < MAX_CALLS; i++) {
        const call *c = &o->calls[i];
        if (!c->name) continue;
        put_line_start(o);
        put(o, "[tool call: ", 12);
        put_text(o, c->name, strlen(c->name), 0);
        put(o, " ", 1);
        put_text(o, c->arguments ? c->arguments : "", c->len, 0);
        put(o, "]\n", 2);
    }
}

// a message that holds the server's words
static void complain(const char *message) {
    char *safe = term_clean(message, strlen(message), 0, 0);
    fprintf(stderr, "sluice-agent: %s\n", safe);
    free(safe);
}

static int wrong(const char *message, const char *what) {
    fprintf(stderr, "sluice-agent: %s%s\n(sluice-agent --help lists the options)\n", message, what);
    return EXIT_USAGE;
}

static int number(const char *s, long max, long *out) {
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v < 1 || v > max) return -1;
    *out = v;
    return 0;
}

// The first line; the key is never printed. 0, -1 if there is none that can be used, -2 if it is too long.
static int read_key(const char *path, char key[MAX_KEY_BYTES + 3]) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int ok = fgets(key, MAX_KEY_BYTES + 3, f) != NULL;
    fclose(f);
    if (!ok) return -1;
    key[strcspn(key, "\r\n")] = 0;
    if (strlen(key) > MAX_KEY_BYTES) return -2;
    for (const char *p = key; *p; p++)
        if ((unsigned char)*p <= ' ' || *p == 0x7f) return -1;
    return *key ? 0 : -1;
}

int main(int argc, char **argv) {
    cpu_check("sluice-agent", CPU_NEEDED);  // first: everything after it may use instructions that this CPU lacks
    run_helper(argc, argv);  // inside a command's sandbox, where the program is started once more
    const char *prompt = NULL, *url = NULL, *key_file = NULL, *model = "sluice", *settings_file = NULL, *prompt_file = NULL, *resume = NULL, *persona_name = getenv("SLUICE_AGENT_PERSONA");
    long max_tokens = 0, timeout = 600, tool_rounds = TOOL_ROUNDS_DEFAULT, delay = APPROVAL_DELAY_MS;
    long compact_keep = 2, compact_at = 75, auto_at = 80, context_tokens = 0;
    const char *delay_text = getenv("SLUICE_AGENT_APPROVAL_DELAY");
    long seconds = RUN_TIMEOUT_S;
    const char *seconds_env = getenv("SLUICE_AGENT_COMMAND_TIMEOUT");
    if (delay_text && !*delay_text) delay_text = NULL;
    const char *rounds_env = getenv("SLUICE_AGENT_TOOL_ROUNDS"), *keep_env = getenv("SLUICE_AGENT_COMPACT_KEEP"),
               *at_env = getenv("SLUICE_AGENT_COMPACT_AT"), *context_env = getenv("SLUICE_AGENT_CONTEXT_TOKENS"),
               *auto_env = getenv("SLUICE_AGENT_AUTO_COMPACT_AT");
    int allow_remote = 0, mouse = -1, main_screen = 0, ascii = 0;
    const char *theme = getenv("SLUICE_AGENT_THEME");
    if (!theme || !*theme) theme = "dark";
    const char *project = ".", *task_arg = NULL, *record = NULL, *runner_approve = NULL;
    char port_url[64] = "";
    long task_time = 0;
    int home_flag = 0;  // --home-read was given
    for (int i = 1; i < argc; i++) {
        const char *k = argv[i];
        if (!strcmp(k, "--help") || !strcmp(k, "-h")) {
            fputs(usage, stdout);
            return EXIT_DONE;
        }
        if (!strcmp(k, "--version") || !strcmp(k, "-V")) {
            puts("sluice-agent " SLUICE_VERSION);
            return EXIT_DONE;
        }
        if (!strcmp(k, "--allow-remote")) {
            allow_remote = 1;
            continue;
        }
        if (!strcmp(k, "--home-read")) {  // may be given more than once
            if (++i == argc) return wrong("a value is missing after ", k);
            char why[600];
            home_flag = 1;
            if (run_home_read(argv[i], why, sizeof why)) return wrong(why, "");
            continue;
        }
        if (!strcmp(k, "--resume") || !strcmp(k, "-r")) {  // with an id if one follows
            resume = i + 1 < argc && argv[i + 1][0] != '-' ? argv[++i] : "";
            continue;
        }
        if (!strcmp(k, "--port")) {
            if (++i == argc) return wrong("a value is missing after ", k);
            long pn = 0;
            if (number(argv[i], 65535, &pn)) return wrong("not a usable port for ", k);
            snprintf(port_url, sizeof port_url, "http://127.0.0.1:%ld", pn);
            url = port_url;
            continue;
        }
        if (!strcmp(k, "--compact-keep") || !strcmp(k, "--compact-at") || !strcmp(k, "--context-tokens")) {
            const int keep = !strcmp(k, "--compact-keep"), at = !strcmp(k, "--compact-at");
            if (++i == argc) return wrong("a value is missing after ", k);
            if (at && !strcmp(argv[i], "0")) {  // 0 is allowed here: never offer
                compact_at = 0;
                at_env = NULL;
                continue;
            }
            if (number(argv[i], keep ? COMPACT_KEEP_MAX : at ? 99 : COMPACT_CONTEXT_MAX, keep ? &compact_keep : at ? &compact_at : &context_tokens) ||
                (!keep && !at && !compact_context_ok(context_tokens)))
                return wrong("not a usable number for ", k);
            if (keep) keep_env = NULL;
            else if (at) at_env = NULL;
            else context_env = NULL;
            continue;
        }
        if (!strcmp(k, "--auto-compact-at")) {
            if (++i == argc) return wrong("a value is missing after ", k);
            auto_at = 0;  // "0" is allowed: never
            if (strcmp(argv[i], "0") && number(argv[i], 99, &auto_at)) return wrong("not a usable number for ", k);
            auto_env = NULL;
            continue;
        }
        if (!strcmp(k, "--ascii")) {
            ascii = 1;
            continue;
        }
        if (!strcmp(k, "--mouse")) {
            mouse = 1;
            continue;
        }
        if (!strcmp(k, "--no-mouse")) {
            mouse = 0;
            continue;
        }
        if (!strcmp(k, "--main-screen")) {
            main_screen = 1;
            continue;
        }
        const char **text = (!strcmp(k, "--once") || !strcmp(k, "-p"))    ? &prompt
                            : (!strcmp(k, "--url") || !strcmp(k, "-u"))    ? &url
                            : !strcmp(k, "--api-key-file")                 ? &key_file
                            : (!strcmp(k, "--model") || !strcmp(k, "-m"))  ? &model
                            : !strcmp(k, "--settings")                     ? &settings_file
                            : !strcmp(k, "--prompt")                       ? &prompt_file
                            : !strcmp(k, "--persona")                      ? &persona_name
                            : (!strcmp(k, "--project") || !strcmp(k, "-C")) ? &project
                            : !strcmp(k, "--theme")                        ? &theme
                            : !strcmp(k, "--approval-delay")               ? &delay_text
                            : !strcmp(k, "--task")                         ? &task_arg
                            : !strcmp(k, "--record")                       ? &record
                            : !strcmp(k, "--runner-approve")               ? &runner_approve  // for the evaluation runner only: not in --help
                                                                           : NULL;
        long *count = (!strcmp(k, "--max-tokens") || !strcmp(k, "-n")) ? &max_tokens
                      : !strcmp(k, "--timeout")                        ? &timeout
                      : !strcmp(k, "--tool-rounds")                    ? &tool_rounds
                      : !strcmp(k, "--command-timeout")                ? &seconds
                      : !strcmp(k, "--task-time-limit")                ? &task_time
                                                                       : NULL;
        if (!text && !count) return wrong("unknown option ", k);
        if (++i == argc) return wrong("a value is missing after ", k);
        if (text) *text = argv[i];
        if (count && number(argv[i], count == &timeout || count == &task_time ? 86400 : count == &tool_rounds ? TOOL_ROUNDS_MAX
                                                       : count == &seconds   ? COMMAND_SECONDS_MAX
                                                                             : 1000000000, count))
            return wrong("not a usable number for ", k);
        if (count == &tool_rounds) rounds_env = NULL;  // the option wins
        if (count == &seconds) seconds_env = NULL;
    }
    if (seconds_env && *seconds_env && number(seconds_env, COMMAND_SECONDS_MAX, &seconds))
        return wrong("not a usable number in SLUICE_AGENT_COMMAND_TIMEOUT: ", seconds_env);
    if (rounds_env && *rounds_env && number(rounds_env, TOOL_ROUNDS_MAX, &tool_rounds))
        return wrong("not a usable number in SLUICE_AGENT_TOOL_ROUNDS: ", rounds_env);
    if (delay_text) {  // 0 is allowed, unlike the other numbers
        if (!strcmp(delay_text, "0"))
            delay = 0;
        else if (number(delay_text, APPROVAL_DELAY_MAX, &delay))
            return wrong("the approval delay is 0 to 10000 milliseconds, not ", delay_text);
    }
    const char *home_env = getenv("SLUICE_AGENT_HOME_READ");
    for (const char *p = home_env ? home_env : ""; *p;) {
        const size_t len = strcspn(p, ":");
        char one[4096], why[600];
        if (len && len < sizeof one) {
            memcpy(one, p, len);
            one[len] = 0;
            if (run_home_read(one, why, sizeof why)) return wrong(why, " (from SLUICE_AGENT_HOME_READ)");
        }
        p += len + (p[len] == ':');
    }
    if (keep_env && *keep_env && number(keep_env, COMPACT_KEEP_MAX, &compact_keep))
        return wrong("not a usable number in SLUICE_AGENT_COMPACT_KEEP: ", keep_env);
    if (at_env && *at_env && strcmp(at_env, "0") && number(at_env, 99, &compact_at))
        return wrong("not a usable number in SLUICE_AGENT_COMPACT_AT: ", at_env);
    if (at_env && !strcmp(at_env, "0")) compact_at = 0;
    if (auto_env && *auto_env) {
        if (!strcmp(auto_env, "0"))
            auto_at = 0;
        else if (number(auto_env, 99, &auto_at))
            return wrong("not a usable number in SLUICE_AGENT_AUTO_COMPACT_AT: ", auto_env);
    }
    if (context_env && *context_env && (number(context_env, COMPACT_CONTEXT_MAX, &context_tokens) || !compact_context_ok(context_tokens)))
        return wrong("not a usable number in SLUICE_AGENT_CONTEXT_TOKENS: ", context_env);
    int persona = 1;
    if (persona_name && !strcmp(persona_name, "none")) {
        persona = 0;
    } else if (persona_name && strcmp(persona_name, "gideon")) {
        return wrong(persona_name == getenv("SLUICE_AGENT_PERSONA") ? "SLUICE_AGENT_PERSONA is gideon or none, not " : "--persona is gideon or none, not ", persona_name);
    }
    if (resume && prompt) return wrong("--resume goes with the chat screen, not with --once", "");
    if (task_arg && (prompt || resume)) return wrong("--task cannot go with --once or --resume", "");
    if (!task_arg && (record || task_time || runner_approve)) return wrong("--record, --task-time-limit and the unattended approval go with --task", "");
    task_policy policy = TASK_NEVER;
    if (runner_approve) {
        if (!strcmp(runner_approve, "edits")) policy = TASK_EDITS;
        else if (!strcmp(runner_approve, "all")) policy = TASK_ALL;
        else if (strcmp(runner_approve, "never")) return wrong("the approval is never, edits or all, not ", runner_approve);
    }
    // an unattended run keeps its home folder out of reach: what --home-read or SLUICE_AGENT_HOME_READ lists would be read by approved commands
    if (policy != TASK_NEVER && (home_flag || (getenv("SLUICE_AGENT_HOME_READ") && *getenv("SLUICE_AGENT_HOME_READ"))))
        return wrong("the unattended approval does not go with --home-read or SLUICE_AGENT_HOME_READ: a run of tasks sees nothing of your home folder", "");
    if (!theme_known(theme)) return wrong("the theme must be dark, light or auto, not ", theme);
    if (!prompt && !task_arg) {
        const char *term = getenv("TERM");
        if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) {
            fputs(usage, stderr);
            return EXIT_USAGE;
        }
        if (!term || !*term || !strcmp(term, "dumb"))
            return wrong("this terminal cannot show the chat screen (TERM is not set or is dumb): use --once", "");
    }

    endpoint ep;
    char err[600], key[MAX_KEY_BYTES + 3];
    if (endpoint_parse(&ep, url, err, sizeof err)) return wrong(err, "");
    if (ep.remote && !allow_remote)
        return wrong("this is a remote address (not this machine or the local network). The prompt would leave your "
                     "network unencrypted; add --allow-remote if you want that: ", url);
    int bad_key = key_file ? read_key(key_file, key) : 0;
    if (bad_key)
        return wrong(bad_key == -2 ? "the API key is longer than 511 bytes, in " : "cannot read an API key from ", key_file);
    settings st = {0};
    if (settings_file && agent_settings_load(settings_file, &st, err, sizeof err)) return wrong(err, "");
    // the chat screen always sends a prompt; --once only one that is named (it offers no tools to talk about)
    char *system = NULL, prompt_note[400] = "";
    if ((!prompt || prompt_file) && agent_prompt_load(model, prompt_file, &system, prompt_note, sizeof prompt_note, err, sizeof err)) {
        settings_free(&st);
        return wrong(err, "");
    }
    if (system) {  // the safety rules, and after them the persona
        char *whole = agent_prompt_with_persona(system, persona);
        free(system);
        if (!(system = whole)) {
            settings_free(&st);
            return wrong("memory is short", "");
        }
    }
    signal(SIGPIPE, SIG_IGN);
    if (task_arg) {
        char *text = NULL;
        if (task_arg[0] == '@') {  // the task's own file, read from where the program was started, not from the project
            FILE *f = fopen(task_arg + 1, "r");
            text = f ? calloc(1, MAX_ARGUMENT_BYTES + 1) : NULL;
            const size_t got = text ? fread(text, 1, MAX_ARGUMENT_BYTES, f) : 0;
            if (f) fclose(f);
            if (!text || !got) {
                free(text);
                free(system);
                settings_free(&st);
                return wrong("cannot read a task from ", task_arg + 1);
            }
        } else if (!(text = strdup(task_arg)) || !*text) {
            free(text);
            free(system);
            settings_free(&st);
            return wrong("the task is empty", "");
        }
        if (agent_project_set(project, err, sizeof err) || (policy != TASK_NEVER && task_runner_copy_check(agent_project(), err, sizeof err)) ||
            (record && task_record_path_check(record, agent_project(), err, sizeof err))) {
            free(text);
            free(system);
            settings_free(&st);
            return wrong(err, "");
        }
        *err = 0;
        allowlist *rules = allowlist_load(err, sizeof err);
        if (!rules) {
            free(text);
            free(system);
            settings_free(&st);
            return wrong(err, "");
        }
        if (ep.remote) fprintf(stderr, "[REMOTE %s:%d] The connection is not encrypted.\n", ep.host, ep.port);
        const task_config tc = {.ep = &ep, .api_key = key_file ? key : NULL, .model = model, .st = &st, .max_tokens = max_tokens, .timeout_s = (int)timeout,
                                .system = system, .task = text, .tool_rounds = (int)tool_rounds, .command_seconds = (int)seconds,
                                .time_limit_s = (int)task_time, .allow = rules, .policy = policy, .record_path = record};
        const int code = task_run(&tc);
        allowlist_free(rules);
        free(text);
        free(system);
        settings_free(&st);
        return code;
    }
    if (!prompt) {
        if (agent_project_set(project, err, sizeof err)) {
            free(system);
            settings_free(&st);
            return wrong(err, "");
        }
        char path[4200];
        snprintf(path, sizeof path, "%s/AGENTS.md", agent_project());
        struct stat sb;
        const int there = !lstat(path, &sb);
        // the conversation is saved as it goes; --resume takes an earlier one up again
        session *sess = NULL;
        char resume_id[SESSION_ID_MAX] = "", session_error[600] = "";
        if (resume) {
            if (*resume) {
                snprintf(resume_id, sizeof resume_id, "%s", resume);
            } else if (session_latest(agent_project(), resume_id, sizeof resume_id, err, sizeof err)) {
                free(system);
                settings_free(&st);
                return wrong(err, "");
            }
            if (!(sess = session_reopen(resume_id, agent_project(), err, sizeof err))) {
                free(system);
                settings_free(&st);
                return wrong(err, "");
            }
        } else if (!(sess = session_new(agent_project(), model, agent_prompt_source(), session_error, sizeof session_error))) {
            if (!*session_error) snprintf(session_error, sizeof session_error, "no reason given");
        }
        *err = 0;
        allowlist *rules = allowlist_load(err, sizeof err);
        if (mouse < 0) mouse = !main_screen;
    const ui_config cfg = {.ep = &ep, .api_key = key_file ? key : NULL, .model = model, .st = &st, .max_tokens = max_tokens,
                               .timeout_s = (int)timeout, .mouse = mouse, .main_screen = main_screen,
                               .rules = rules && there ? (int)allowlist_size(rules) : -1,
                               .rules_error = rules ? NULL : strncmp(err, "AGENTS.md: ", 11) ? err : err + 11,
                               .theme = theme,
                               .ascii = ascii,
                               .tool_rounds = (int)tool_rounds,
                               .approval_delay_ms = (int)delay,
                               .allow = rules,
                               .command_seconds = (int)seconds,
                               .system = system,
                               .persona = persona,
                               .compact_keep = (int)compact_keep,
                               .compact_at = (int)compact_at,
                               .auto_compact_at = (int)auto_at,
                               .context_tokens = context_tokens,
                               .compact_instruction = agent_prompt_compact(),
                               .session = sess,
                               .session_error = *session_error ? session_error : NULL,
                               .resume_id = *resume_id ? resume_id : NULL,
                               .prompt_note = *prompt_note ? prompt_note : NULL};
        const int rc = ui_run(&cfg);
        allowlist_free(rules);
        settings_free(&st);
        free(system);
        return rc ? EXIT_SERVER : EXIT_DONE;
    }
    const chat_message ask = {.role = "user", .content = (char *)prompt};  // only read
    char *body = agent_chat_json(&st, model, system, &ask, 1, NULL, max_tokens);
    settings_free(&st);
    free(system);
    if (!body) return wrong("the prompt or the model name is not valid UTF-8", "");
    if (ep.remote) fprintf(stderr, "[REMOTE %s:%d] The connection is not encrypted.\n", ep.host, ep.port);

    struct sigaction sa = {.sa_handler = on_signal};
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    output out = {.tty = isatty(STDOUT_FILENO), .at_line_start = 1};
    const agent_handlers h = {.user = &out, .reasoning = on_reasoning, .content = on_content, .tool_call = on_tool_call,
                              .stop = on_stop};
    agent_result res;
    agent_chat(&ep, key_file ? key : NULL, body, strlen(body), (int)timeout, &h, &res);
    free(body);

    fold(&out);
    if (res.status == AG_OK && !out.over) put_calls(&out);
    put_line_start(&out);
    for (int i = 0; i < MAX_CALLS; i++) {
        free(out.calls[i].name);
        free(out.calls[i].arguments);
    }

    if (out.write_failed) {
        complain("cannot write to the output");
        return EXIT_SERVER;
    }
    if (out.over) {
        complain(out.over);
        return EXIT_SERVER;
    }
    if (res.status == AG_CANCELLED) {
        complain("cancelled");
        return EXIT_INTERRUPTED;
    }
    if (res.status != AG_OK) {
        complain(res.error);
        return res.status == AG_SERVER ? EXIT_SERVER : EXIT_CONNECTION;
    }
    if (!strcmp(res.finish, "length") || !strcmp(res.finish, "cancelled")) {
        complain(*res.finish == 'l' ? "the reply was cut at the token limit" : "the server cancelled the reply");
        return EXIT_CUT;
    }
    return EXIT_DONE;
}
