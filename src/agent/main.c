// sluice-agent: the chat screen (ui.c), or with --once one prompt and one streamed reply. docs/dev/agent.md.
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "autostart.h"
#include "catalog.h"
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

static const char *prog_name = "sluice-agent";

static const char usage[] =
    "Quick start:\n"
    "  sluice-download qwen4-xe2-q3l-d8\n"
    "  sluice-agent                                   # auto-starts sluice-server if none is running\n"
    "\n"
    "usage: sluice-agent [MODEL] [options]          chat on the full screen (needs a terminal)\n"
    "       sluice-agent -p PROMPT [options]        send PROMPT and write the reply to standard output\n"
    "       sluice-agent --task TEXT|@FILE [options]  do a task without a terminal: the tool loop, plain transcript\n"
    "Connects to --url, an already running $XDG_RUNTIME_DIR/sluice/server.sock, or auto-starts a private sluice-server\n"
    "using config.json and stops it on exit.\n"
    "  -C, --project DIR     the project folder (default: the current one)\n"
    "      --chat            plain chat mode: no tools, no persona, default non-thinking preset (same as sluice-cli)\n"
    "  -p, --once PROMPT     send one prompt and write the reply to standard output\n"
    "  -u, --url URL         http://HOST[:PORT], :PORT, or unix:/path; disables auto-start\n"
    "      --port N          shorthand for --url http://127.0.0.1:N (disables auto-start)\n"
    "      --config FILE     config.json for auto-started server (default: $SLUICE_CONFIG_FILE, then ~/.config/sluice/config.json)\n"
    "      --no-config       ignore config.json when auto-starting\n"
    "  -m, --model NAME      model to ask for (or catalog name / .sluice path when auto-starting)\n"
    "      --image FILE      attach an image file to the first prompt (repeatable)\n"
    "  -P, --preset NAME     preset for auto-started server\n"
    "  -c, --ctx-size N      context size in tokens (forwarded to auto-started server)\n"
    "  -b, --batch-size N    prompt batch size (forwarded)\n"
    "  -t, --threads N       CPU pool threads (forwarded)\n"
    "      --cpus LIST|all   CPUs for the worker pool (forwarded)\n"
    "      --no-pin          do not pin worker threads (forwarded)\n"
    "      --cpu             decode on the CPU (forwarded)\n"
    "      --gpu             decode on the GPU (forwarded)\n"
    "      --cache-mib N     MiB of the routed expert cache (forwarded)\n"
    "      --draft-max N     speculative decoding draft length (forwarded)\n"
    "      --draft-model FILE  companion GGUF draft head (forwarded)\n"
    "      --ngram-table FILE  Qwen4 n-gram table file (forwarded)\n"
    "      --temp F          default temperature (forwarded)\n"
    "      --top-p F         default top-p (forwarded)\n"
    "      --top-k N         default top-k (forwarded)\n"
    "      --min-p F         default min-p (forwarded)\n"
    "      --presence-penalty F  default presence penalty (forwarded)\n"
    "      --think on|off    default thinking mode (forwarded)\n"
    "      --effort LEVEL    default reasoning effort (forwarded)\n"
    "      --lora PATH[:SCALE]  apply a GGUF LoRA adapter (repeatable; forwarded)\n"
    "      --steer FILE      activation steering vector (forwarded)\n"
    "      --steer-scale F   default steering strength (forwarded)\n"
    "      --steer-mode M    steering mode: add or project (forwarded)\n"
    "      --steer-layers A-B  steering layer range (forwarded)\n"
    "      --mem-target-gib N  memory governor target GiB (forwarded)\n"
    "      --idle-release S  expert cache idle release seconds (forwarded)\n"
    "      --idle-floor-mib N  cache floor while idle-released (forwarded)\n"
    "      --grow-background on|off  background cache growth (forwarded)\n"
    "      --preload-hot on|off  hot-list cache preload (forwarded)\n"
    "      --restore-points-mib N  MiB for conversation restore points (forwarded)\n"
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

static const char cli_usage[] =
    "Quick start:\n"
    "  sluice-download qwen4-xe2-q3l-d8\n"
    "  sluice-cli                                     # uses config.json; auto-starts sluice-server if needed\n"
    "\n"
    "usage: sluice-cli [MODEL] [options]            plain chat on the full screen (needs a terminal)\n"
    "       sluice-cli -p PROMPT [options]          send PROMPT and write the reply to standard output\n"
    "Connects to --url, an already running $XDG_RUNTIME_DIR/sluice/server.sock, or auto-starts a private sluice-server\n"
    "using config.json and stops it on exit. Runs with no tools, no persona, and the non-thinking preset by default.\n"
    "  -p, --once PROMPT     send one prompt and write the reply to standard output\n"
    "  -u, --url URL         http://HOST[:PORT], :PORT, or unix:/path; disables auto-start\n"
    "      --config FILE     config.json for model defaults and auto-start (default: $SLUICE_CONFIG_FILE, then ~/.config/sluice/config.json)\n"
    "      --no-config       ignore config.json\n"
    "  -m, --model NAME      model to ask for (or catalog name / .sluice path when auto-starting)\n"
    "      --image FILE      attach an image file to the first prompt (repeatable)\n"
    "  -P, --preset NAME     preset name from config.json (default: non-thinking)\n"
    "  -c, --ctx-size N      context size in tokens (forwarded to auto-started server)\n"
    "  -b, --batch-size N    prompt batch size (forwarded)\n"
    "  -t, --threads N       CPU pool threads (forwarded)\n"
    "      --cpus LIST|all   CPUs for the worker pool (forwarded)\n"
    "      --no-pin          do not pin worker threads (forwarded)\n"
    "      --cpu             decode on the CPU (forwarded)\n"
    "      --gpu             decode on the GPU (forwarded)\n"
    "      --cache-mib N     MiB of the routed expert cache (forwarded)\n"
    "      --draft-max N     speculative decoding draft length (forwarded)\n"
    "      --draft-model FILE  companion GGUF draft head (forwarded)\n"
    "      --ngram-table FILE  Qwen4 n-gram table file (forwarded)\n"
    "      --temp F          default temperature (forwarded and sent with requests)\n"
    "      --top-p F         default top-p (forwarded and sent with requests)\n"
    "      --top-k N         default top-k (forwarded and sent with requests)\n"
    "      --min-p F         default min-p (forwarded and sent with requests)\n"
    "      --presence-penalty F  default presence penalty (forwarded and sent with requests)\n"
    "      --think on|off    default thinking mode (forwarded and sent with requests)\n"
    "      --effort LEVEL    default reasoning effort (forwarded and sent with requests)\n"
    "      --lora PATH[:SCALE]  apply a GGUF LoRA adapter (repeatable; forwarded)\n"
    "      --steer FILE      activation steering vector (forwarded)\n"
    "      --steer-scale F   default steering strength (forwarded)\n"
    "      --steer-mode M    steering mode: add or project (forwarded)\n"
    "      --steer-layers A-B  steering layer range (forwarded)\n"
    "      --mem-target-gib N  memory governor target GiB (forwarded)\n"
    "      --idle-release S  expert cache idle release seconds (forwarded)\n"
    "      --idle-floor-mib N  cache floor while idle-released (forwarded)\n"
    "      --grow-background on|off  background cache growth (forwarded)\n"
    "      --preload-hot on|off  hot-list cache preload (forwarded)\n"
    "      --restore-points-mib N  MiB for conversation restore points (forwarded)\n"
    "  -n, --max-tokens N    the longest reply\n"
    "  -r, --resume [ID]     go on with the latest saved chat, or with session ID (see /sessions)\n"
    "      --mouse           capture mouse wheel, clicks, and drag-to-copy (default on fixed screen)\n"
    "      --no-mouse        disable mouse capture (default with --main-screen)\n"
    "      --main-screen     render on the main screen with native scrollback (keeps conversation on exit)\n"
    "      --theme NAME      dark, light or auto (default: SLUICE_AGENT_THEME, else dark)\n"
    "      --ascii           ASCII characters only on the screen (automatic without a UTF-8 locale)\n"
    "      --allow-remote    permit an address outside this machine and the local network (not encrypted)\n"
    "      --compact-keep N  turns that /compact keeps as they are (default: 2)\n"
    "      --compact-at PERCENT  offer /compact at this share of the context, 0 never (default: 75)\n"
    "      --auto-compact-at PERCENT  compact automatically at this share of the context, 0 never (default: 80)\n"
    "      --context-tokens N  the context in tokens, 256 to 16000000, if the server does not say\n"
    "      --settings FILE   per-model settings file (profile format)\n"
    "      --prompt FILE     optional system prompt file (none sent by default)\n"
    "      --timeout SECONDS give up after this long without a byte from the server (default: 600)\n"
    "  -h, --help            this text\n"
    "  -V, --version         print the version and exit\n"
    "Exit status: 0 done; 1 the server reported an error, or the output failed; 2 wrong use; 3 no server, or the reply\n"
    "was lost; 4 the reply was cut short; 7 this CPU lacks instructions that the program was built with; 130 cancelled.\n";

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
    fprintf(stderr, "%s: %s\n", prog_name, safe);
    free(safe);
}

static int wrong(const char *message, const char *what) {
    fprintf(stderr, "%s: %s%s\n(%s --help lists the options)\n", prog_name, message, what, prog_name);
    return EXIT_USAGE;
}

static void set_num_setting(settings *st, int key, double val, const char *src) {
    st->v[key].set = 1;
    st->v[key].num = val;
    snprintf(st->v[key].src, sizeof st->v[key].src, "%s", src);
}

static void set_str_setting(settings *st, int key, const char *val, const char *src) {
    char *dup = strdup(val);
    if (!dup) return;
    free(st->v[key].str);
    st->v[key].str = dup;
    st->v[key].set = 1;
    snprintf(st->v[key].src, sizeof st->v[key].src, "%s", src);
}

static void apply_dl_sampling(settings *st, const dl_settings *ds, const char *src) {
    if (ds->has_temp) set_num_setting(st, PK_TEMP, ds->temp, src);
    if (ds->has_top_p) set_num_setting(st, PK_TOP_P, ds->top_p, src);
    if (ds->has_top_k) set_num_setting(st, PK_TOP_K, (double)ds->top_k, src);
    if (ds->has_min_p) set_num_setting(st, PK_MIN_P, ds->min_p, src);
    if (ds->has_presence_penalty) set_num_setting(st, PK_PRESENCE, ds->presence_penalty, src);
    if (ds->has_think) set_num_setting(st, PK_THINK, ds->think ? 1.0 : 0.0, src);
    if (ds->has_effort && ds->effort) set_str_setting(st, PK_EFFORT, ds->effort, src);
}

static int parse_real_opt(const char *flag, const char *s, int has_lo, double lo, int has_hi, double hi, double *out) {
    char *end = NULL;
    errno = 0;
    const double x = strtod(s, &end);
    if (errno || end == s || *end || (has_lo && x < lo) || (has_hi && x > hi) || x != x) {
        (void)flag;
        return -1;
    }
    *out = x;
    return 0;
}

static int apply_chat_settings(settings *st, const agent_engine_flags *ef, const char *settings_file, char *err, size_t errn) {
    memset(st, 0, sizeof *st);
    const char *eff_preset = ef->preset ? ef->preset : "non-thinking";
    int got_preset = 0;
    if (!ef->no_config) {
        char cfg_path[PATH_MAX], cfg_err[512] = "";
        int is_explicit = 0;
        if (dl_config_resolve_path(ef->config_path, cfg_path, sizeof cfg_path, &is_explicit, cfg_err, sizeof cfg_err) == 0) {
            dl_catalog cat;
            memset(&cat, 0, sizeof cat);
            if (dl_catalog_load(cfg_path, &cat, cfg_err, sizeof cfg_err) == 0) {
                const char *eff_model = (ef->model_explicit && ef->model && *ef->model) ? ef->model : cat.default_model;
                const dl_entry *e = eff_model ? dl_catalog_find(&cat, eff_model) : NULL;
                if (e) {
                    apply_dl_sampling(st, &e->settings, "config.json");
                    const dl_preset *p = dl_preset_find(e, eff_preset);
                    if (p) {
                        apply_dl_sampling(st, &p->settings, "config.json preset");
                        got_preset = 1;
                    }
                }
                dl_catalog_free(&cat);
            }
        }
    }
    if (!got_preset && !strcmp(eff_preset, "non-thinking")) {
        set_num_setting(st, PK_THINK, 0.0, "default non-thinking preset");
        set_num_setting(st, PK_TEMP, 0.7, "default non-thinking preset");
        set_num_setting(st, PK_TOP_P, 0.8, "default non-thinking preset");
        set_num_setting(st, PK_TOP_K, 20.0, "default non-thinking preset");
        set_num_setting(st, PK_MIN_P, 0.0, "default non-thinking preset");
        set_num_setting(st, PK_PRESENCE, 1.5, "default non-thinking preset");
    }
    if (settings_file) {
        settings prof = {0};
        if (agent_settings_load(settings_file, &prof, err, errn)) {
            settings_free(st);
            return -1;
        }
        for (int i = 0; i < PK_N; i++) {
            if (!prof.v[i].set) continue;
            if (prof.v[i].str) set_str_setting(st, i, prof.v[i].str, prof.v[i].src);
            else set_num_setting(st, i, prof.v[i].num, prof.v[i].src);
        }
        settings_free(&prof);
    }
    double val = 0.0;
    if (ef->temp) {
        if (parse_real_opt("--temp", ef->temp, 1, 0.0, 0, 0.0, &val)) {
            snprintf(err, errn, "not a usable number for --temp: %s", ef->temp);
            settings_free(st);
            return -1;
        }
        set_num_setting(st, PK_TEMP, val, "--temp");
    }
    if (ef->top_p) {
        if (parse_real_opt("--top-p", ef->top_p, 1, 0.0, 1, 1.0, &val)) {
            snprintf(err, errn, "not a usable number for --top-p: %s", ef->top_p);
            settings_free(st);
            return -1;
        }
        set_num_setting(st, PK_TOP_P, val, "--top-p");
    }
    if (ef->top_k) {
        char *end = NULL;
        errno = 0;
        long k = strtol(ef->top_k, &end, 10);
        if (errno || end == ef->top_k || *end || k < 0 || k > 1000000) {
            snprintf(err, errn, "not a usable number for --top-k: %s", ef->top_k);
            settings_free(st);
            return -1;
        }
        set_num_setting(st, PK_TOP_K, (double)k, "--top-k");
    }
    if (ef->min_p) {
        if (parse_real_opt("--min-p", ef->min_p, 1, 0.0, 1, 1.0, &val)) {
            snprintf(err, errn, "not a usable number for --min-p: %s", ef->min_p);
            settings_free(st);
            return -1;
        }
        set_num_setting(st, PK_MIN_P, val, "--min-p");
    }
    if (ef->presence_penalty) {
        if (parse_real_opt("--presence-penalty", ef->presence_penalty, 0, 0.0, 0, 0.0, &val)) {
            snprintf(err, errn, "not a usable number for --presence-penalty: %s", ef->presence_penalty);
            settings_free(st);
            return -1;
        }
        set_num_setting(st, PK_PRESENCE, val, "--presence-penalty");
    }
    if (ef->think) set_num_setting(st, PK_THINK, !strcmp(ef->think, "on") ? 1.0 : 0.0, "--think");
    if (ef->effort) set_str_setting(st, PK_EFFORT, ef->effort, "--effort");
    return 0;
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
    const char *base = argc > 0 && argv[0] ? argv[0] : "sluice-agent";
    const char *slash = strrchr(base, '/');
    if (slash) base = slash + 1;
    const int is_cli = !strcmp(base, "sluice-cli");
    int chat_mode = is_cli;
    prog_name = is_cli ? "sluice-cli" : "sluice-agent";
    const char *active_usage = is_cli ? cli_usage : usage;

    cpu_check(prog_name, CPU_NEEDED);  // first: everything after it may use instructions that this CPU lacks
    run_helper(argc, argv);  // inside a command's sandbox, where the program is started once more
    const char *prompt = NULL, *url = NULL, *key_file = NULL, *model = "sluice", *settings_file = NULL, *prompt_file = NULL, *resume = NULL;
    const char *persona_name = is_cli ? NULL : getenv("SLUICE_AGENT_PERSONA");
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
    int model_flag = 0;
    const char *positional_model = NULL;
    const char **images = NULL;
    size_t n_images = 0;
    agent_engine_flags ef = {0};
    for (int i = 1; i < argc; i++) {
        const char *k = argv[i];
        if (!strcmp(k, "--help") || !strcmp(k, "-h")) {
            fputs(active_usage, stdout);
            agent_engine_flags_free(&ef);
            return EXIT_DONE;
        }
        if (!strcmp(k, "--version") || !strcmp(k, "-V")) {
            printf("%s %s\n", prog_name, SLUICE_VERSION);
            agent_engine_flags_free(&ef);
            return EXIT_DONE;
        }
        if (!strcmp(k, "--chat")) {
            chat_mode = 1;
            continue;
        }
        if (is_cli && (!strcmp(k, "--task") || !strcmp(k, "--tool-rounds") || !strcmp(k, "--approval-delay") ||
                       !strcmp(k, "--command-timeout") || !strcmp(k, "--home-read") || !strcmp(k, "--persona") ||
                       !strcmp(k, "--record") || !strcmp(k, "--task-time-limit") || !strcmp(k, "-C") ||
                       !strcmp(k, "--project") || !strcmp(k, "--port") || !strcmp(k, "--api-key-file") ||
                       !strcmp(k, "--runner-approve"))) {
            agent_engine_flags_free(&ef);
            return wrong("option is not available in sluice-cli: ", k);
        }
        if (!strcmp(k, "--allow-remote")) {
            allow_remote = 1;
            continue;
        }
        if (!strcmp(k, "--no-config")) {
            ef.no_config = 1;
            continue;
        }
        if (!strcmp(k, "--no-pin")) {
            ef.no_pin = 1;
            continue;
        }
        if (!strcmp(k, "--cpu")) {
            ef.cpu = 1;
            ef.gpu = 0;
            continue;
        }
        if (!strcmp(k, "--gpu")) {
            ef.gpu = 1;
            ef.cpu = 0;
            continue;
        }
        if (!strcmp(k, "--lora")) {
            if (++i == argc) { free(images); agent_engine_flags_free(&ef); return wrong("a value is missing after ", k); }
            const char **nl = realloc(ef.lora, (ef.n_lora + 1) * sizeof *nl);
            if (!nl) { free(images); agent_engine_flags_free(&ef); return wrong("memory is short", ""); }
            ef.lora = nl;
            ef.lora[ef.n_lora++] = argv[i];
            continue;
        }
        if (!strcmp(k, "--image")) {
            if (++i == argc) { free(images); agent_engine_flags_free(&ef); return wrong("a value is missing after ", k); }
            const char **ni = realloc(images, (n_images + 1) * sizeof *ni);
            if (!ni) { free(images); agent_engine_flags_free(&ef); return wrong("memory is short", ""); }
            images = ni;
            images[n_images++] = argv[i];
            continue;
        }
        if (!strcmp(k, "--home-read")) {  // may be given more than once
            if (++i == argc) { agent_engine_flags_free(&ef); return wrong("a value is missing after ", k); }
            char why[600];
            home_flag = 1;
            if (run_home_read(argv[i], why, sizeof why)) { agent_engine_flags_free(&ef); return wrong(why, ""); }
            continue;
        }
        if (!strcmp(k, "--resume") || !strcmp(k, "-r")) {  // with an id if one follows
            resume = i + 1 < argc && argv[i + 1][0] != '-' ? argv[++i] : "";
            continue;
        }
        if (!strcmp(k, "--port")) {
            if (++i == argc) { agent_engine_flags_free(&ef); return wrong("a value is missing after ", k); }
            long pn = 0;
            if (number(argv[i], 65535, &pn)) { agent_engine_flags_free(&ef); return wrong("not a usable port for ", k); }
            snprintf(port_url, sizeof port_url, "http://127.0.0.1:%ld", pn);
            url = port_url;
            continue;
        }
        if (!strcmp(k, "--compact-keep") || !strcmp(k, "--compact-at") || !strcmp(k, "--context-tokens")) {
            const int keep = !strcmp(k, "--compact-keep"), at = !strcmp(k, "--compact-at");
            if (++i == argc) { agent_engine_flags_free(&ef); return wrong("a value is missing after ", k); }
            if (at && !strcmp(argv[i], "0")) {  // 0 is allowed here: never offer
                compact_at = 0;
                at_env = NULL;
                continue;
            }
            if (number(argv[i], keep ? COMPACT_KEEP_MAX : at ? 99 : COMPACT_CONTEXT_MAX, keep ? &compact_keep : at ? &compact_at : &context_tokens) ||
                (!keep && !at && !compact_context_ok(context_tokens))) {
                agent_engine_flags_free(&ef);
                return wrong("not a usable number for ", k);
            }
            if (keep) keep_env = NULL;
            else if (at) at_env = NULL;
            else context_env = NULL;
            continue;
        }
        if (!strcmp(k, "--auto-compact-at")) {
            if (++i == argc) { agent_engine_flags_free(&ef); return wrong("a value is missing after ", k); }
            auto_at = 0;  // "0" is allowed: never
            if (strcmp(argv[i], "0") && number(argv[i], 99, &auto_at)) {
                agent_engine_flags_free(&ef);
                return wrong("not a usable number for ", k);
            }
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
        if (k[0] != '-') {
            if (positional_model) { agent_engine_flags_free(&ef); return wrong("unexpected extra argument ", k); }
            if (model_flag) { agent_engine_flags_free(&ef); return wrong("cannot give both a positional model and --model/-m: ", k); }
            positional_model = k;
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
                            : !strcmp(k, "--config")                       ? &ef.config_path
                            : (!strcmp(k, "--ctx-size") || !strcmp(k, "-c")) ? &ef.ctx_size
                            : (!strcmp(k, "--batch-size") || !strcmp(k, "-b")) ? &ef.batch_size
                            : (!strcmp(k, "--threads") || !strcmp(k, "-t")) ? &ef.threads
                            : !strcmp(k, "--cpus")                         ? &ef.cpus
                            : !strcmp(k, "--cache-mib")                    ? &ef.cache_mib
                            : !strcmp(k, "--draft-max")                    ? &ef.draft_max
                            : !strcmp(k, "--draft-model")                  ? &ef.draft_model
                            : !strcmp(k, "--ngram-table")                  ? &ef.ngram_table
                            : (!strcmp(k, "--preset") || !strcmp(k, "-P")) ? &ef.preset
                            : !strcmp(k, "--temp")                         ? &ef.temp
                            : !strcmp(k, "--top-p")                        ? &ef.top_p
                            : !strcmp(k, "--top-k")                        ? &ef.top_k
                            : !strcmp(k, "--min-p")                        ? &ef.min_p
                            : !strcmp(k, "--presence-penalty")             ? &ef.presence_penalty
                            : !strcmp(k, "--think")                        ? &ef.think
                            : !strcmp(k, "--effort")                       ? &ef.effort
                            : !strcmp(k, "--steer")                        ? &ef.steer
                            : !strcmp(k, "--steer-scale")                  ? &ef.steer_scale
                            : !strcmp(k, "--steer-mode")                   ? &ef.steer_mode
                            : !strcmp(k, "--steer-layers")                 ? &ef.steer_layers
                            : !strcmp(k, "--mem-target-gib")               ? &ef.mem_target_gib
                            : !strcmp(k, "--idle-release")                 ? &ef.idle_release
                            : !strcmp(k, "--idle-floor-mib")               ? &ef.idle_floor_mib
                            : !strcmp(k, "--grow-background")              ? &ef.grow_background
                            : !strcmp(k, "--preload-hot")                  ? &ef.preload_hot
                            : !strcmp(k, "--restore-points-mib")           ? &ef.restore_points_mib
                                                                           : NULL;
        long *count = (!strcmp(k, "--max-tokens") || !strcmp(k, "-n")) ? &max_tokens
                      : !strcmp(k, "--timeout")                        ? &timeout
                      : !strcmp(k, "--tool-rounds")                    ? &tool_rounds
                      : !strcmp(k, "--command-timeout")                ? &seconds
                      : !strcmp(k, "--task-time-limit")                ? &task_time
                                                                       : NULL;
        if (!text && !count) { agent_engine_flags_free(&ef); return wrong("unknown option ", k); }
        if (++i == argc) { agent_engine_flags_free(&ef); return wrong("a value is missing after ", k); }
        if (text) {
            if (text == &model) {
                if (positional_model) { agent_engine_flags_free(&ef); return wrong("cannot give both a positional model and --model/-m: ", argv[i]); }
                model_flag = 1;
                ef.model = argv[i];
                ef.model_explicit = 1;
            }
            *text = argv[i];
        }
        if (count && number(argv[i], count == &timeout || count == &task_time ? 86400 : count == &tool_rounds ? TOOL_ROUNDS_MAX
                                                       : count == &seconds   ? COMMAND_SECONDS_MAX
                                                                             : 1000000000, count)) {
            agent_engine_flags_free(&ef);
            return wrong("not a usable number for ", k);
        }
        if (count == &tool_rounds) rounds_env = NULL;  // the option wins
        if (count == &seconds) seconds_env = NULL;
    }
    if (positional_model) {
        ef.model = positional_model;
        ef.model_explicit = 1;
    }
    if (ef.config_path && ef.no_config) {
        agent_engine_flags_free(&ef);
        return wrong("--config and --no-config exclude each other", "");
    }
    if (ef.think && strcmp(ef.think, "on") && strcmp(ef.think, "off")) {
        const char *bad = ef.think;
        agent_engine_flags_free(&ef);
        return wrong("--think takes on or off, not ", bad);
    }
    if (ef.grow_background && strcmp(ef.grow_background, "on") && strcmp(ef.grow_background, "off")) {
        const char *bad = ef.grow_background;
        agent_engine_flags_free(&ef);
        return wrong("--grow-background takes on or off, not ", bad);
    }
    if (ef.preload_hot && strcmp(ef.preload_hot, "on") && strcmp(ef.preload_hot, "off")) {
        const char *bad = ef.preload_hot;
        agent_engine_flags_free(&ef);
        return wrong("--preload-hot takes on or off, not ", bad);
    }
    if (ef.effort && !*ef.effort) {
        agent_engine_flags_free(&ef);
        return wrong("--effort requires a non-empty level name", "");
    }
    if (seconds_env && *seconds_env && number(seconds_env, COMMAND_SECONDS_MAX, &seconds)) {
        agent_engine_flags_free(&ef);
        return wrong("not a usable number in SLUICE_AGENT_COMMAND_TIMEOUT: ", seconds_env);
    }
    if (rounds_env && *rounds_env && number(rounds_env, TOOL_ROUNDS_MAX, &tool_rounds)) {
        agent_engine_flags_free(&ef);
        return wrong("not a usable number in SLUICE_AGENT_TOOL_ROUNDS: ", rounds_env);
    }
    if (delay_text) {  // 0 is allowed, unlike the other numbers
        if (!strcmp(delay_text, "0"))
            delay = 0;
        else if (number(delay_text, APPROVAL_DELAY_MAX, &delay)) {
            agent_engine_flags_free(&ef);
            return wrong("the approval delay is 0 to 10000 milliseconds, not ", delay_text);
        }
    }
    const char *home_env = getenv("SLUICE_AGENT_HOME_READ");
    for (const char *p = chat_mode ? "" : (home_env ? home_env : ""); *p;) {
        const size_t len = strcspn(p, ":");
        char one[4096], why[600];
        if (len && len < sizeof one) {
            memcpy(one, p, len);
            one[len] = 0;
            if (run_home_read(one, why, sizeof why)) {
                agent_engine_flags_free(&ef);
                return wrong(why, " (from SLUICE_AGENT_HOME_READ)");
            }
        }
        p += len + (p[len] == ':');
    }
    if (keep_env && *keep_env && number(keep_env, COMPACT_KEEP_MAX, &compact_keep)) {
        agent_engine_flags_free(&ef);
        return wrong("not a usable number in SLUICE_AGENT_COMPACT_KEEP: ", keep_env);
    }
    if (at_env && *at_env && strcmp(at_env, "0") && number(at_env, 99, &compact_at)) {
        agent_engine_flags_free(&ef);
        return wrong("not a usable number in SLUICE_AGENT_COMPACT_AT: ", at_env);
    }
    if (at_env && !strcmp(at_env, "0")) compact_at = 0;
    if (auto_env && *auto_env) {
        if (!strcmp(auto_env, "0"))
            auto_at = 0;
        else if (number(auto_env, 99, &auto_at)) {
            agent_engine_flags_free(&ef);
            return wrong("not a usable number in SLUICE_AGENT_AUTO_COMPACT_AT: ", auto_env);
        }
    }
    if (context_env && *context_env && (number(context_env, COMPACT_CONTEXT_MAX, &context_tokens) || !compact_context_ok(context_tokens))) {
        agent_engine_flags_free(&ef);
        return wrong("not a usable number in SLUICE_AGENT_CONTEXT_TOKENS: ", context_env);
    }
    int persona = chat_mode ? 0 : 1;
    if (!chat_mode) {
        if (persona_name && !strcmp(persona_name, "none")) {
            persona = 0;
        } else if (persona_name && strcmp(persona_name, "gideon")) {
            agent_engine_flags_free(&ef);
            return wrong(persona_name == getenv("SLUICE_AGENT_PERSONA") ? "SLUICE_AGENT_PERSONA is gideon or none, not " : "--persona is gideon or none, not ", persona_name);
        }
    }
    if (chat_mode && !ef.preset) ef.default_preset = "non-thinking";
    if (resume && prompt) { agent_engine_flags_free(&ef); return wrong("--resume goes with the chat screen, not with --once", ""); }
    if (task_arg && (prompt || resume)) { agent_engine_flags_free(&ef); return wrong("--task cannot go with --once or --resume", ""); }
    if (task_arg && chat_mode) { free(images); agent_engine_flags_free(&ef); return wrong("--task cannot go with --chat", ""); }
    if (task_arg && n_images) { free(images); agent_engine_flags_free(&ef); return wrong("--image cannot go with --task", ""); }
    if (!task_arg && (record || task_time || runner_approve)) { agent_engine_flags_free(&ef); return wrong("--record, --task-time-limit and the unattended approval go with --task", ""); }
    task_policy policy = TASK_NEVER;
    if (runner_approve) {
        if (!strcmp(runner_approve, "edits")) policy = TASK_EDITS;
        else if (!strcmp(runner_approve, "all")) policy = TASK_ALL;
        else if (strcmp(runner_approve, "never")) { agent_engine_flags_free(&ef); return wrong("the approval is never, edits or all, not ", runner_approve); }
    }
    // an unattended run keeps its home folder out of reach: what --home-read or SLUICE_AGENT_HOME_READ lists would be read by approved commands
    if (policy != TASK_NEVER && (home_flag || (getenv("SLUICE_AGENT_HOME_READ") && *getenv("SLUICE_AGENT_HOME_READ")))) {
        agent_engine_flags_free(&ef);
        return wrong("the unattended approval does not go with --home-read or SLUICE_AGENT_HOME_READ: a run of tasks sees nothing of your home folder", "");
    }
    if (!theme_known(theme)) { agent_engine_flags_free(&ef); return wrong("the theme must be dark, light or auto, not ", theme); }
    if (!prompt && !task_arg) {
        const char *term = getenv("TERM");
        if (!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO)) {
            agent_engine_flags_free(&ef);
            fputs(active_usage, stderr);
            return EXIT_USAGE;
        }
        if (!term || !*term || !strcmp(term, "dumb")) {
            agent_engine_flags_free(&ef);
            return wrong("this terminal cannot show the chat screen (TERM is not set or is dumb): use --once", "");
        }
    }

    endpoint ep;
    agent_server srv = {0};
    char err[2560], key[MAX_KEY_BYTES + 3];
    if (url && *url) {
        if (endpoint_parse(&ep, url, err, sizeof err)) {
            agent_engine_flags_free(&ef);
            return wrong(err, "");
        }
        if (ep.remote && !allow_remote) {
            agent_engine_flags_free(&ef);
            return wrong("this is a remote address (not this machine or the local network). The prompt would leave your "
                         "network unencrypted; add --allow-remote if you want that: ", url);
        }
    }
    int bad_key = key_file ? read_key(key_file, key) : 0;
    if (bad_key) {
        agent_engine_flags_free(&ef);
        return wrong(bad_key == -2 ? "the API key is longer than 511 bytes, in " : "cannot read an API key from ", key_file);
    }
    settings st = {0};
    if (chat_mode) {
        if (apply_chat_settings(&st, &ef, settings_file, err, sizeof err)) {
            agent_engine_flags_free(&ef);
            return wrong(err, "");
        }
    } else if (settings_file && agent_settings_load(settings_file, &st, err, sizeof err)) {
        agent_engine_flags_free(&ef);
        return wrong(err, "");
    }
    // the coding chat screen always sends a prompt; chat mode and --once send only one explicitly given via --prompt
    char *system = NULL, prompt_note[400] = "";
    if (((!prompt && !chat_mode) || prompt_file) && agent_prompt_load(model, prompt_file, &system, prompt_note, sizeof prompt_note, err, sizeof err)) {
        settings_free(&st);
        agent_engine_flags_free(&ef);
        return wrong(err, "");
    }
    if (system) {  // the safety rules, and after them the persona
        char *whole = agent_prompt_with_persona(system, persona);
        free(system);
        if (!(system = whole)) {
            settings_free(&st);
            agent_engine_flags_free(&ef);
            return wrong("memory is short", "");
        }
    }
    // Validate task paths / prompt UTF-8 before auto-starting a server.
    char *once_body = NULL;
    char *task_text = NULL;
    allowlist *task_rules = NULL;
    if (task_arg) {
        if (task_arg[0] == '@') {  // the task's own file, read from where the program was started, not from the project
            FILE *f = fopen(task_arg + 1, "r");
            task_text = f ? calloc(1, MAX_ARGUMENT_BYTES + 1) : NULL;
            const size_t got = task_text ? fread(task_text, 1, MAX_ARGUMENT_BYTES, f) : 0;
            if (f) fclose(f);
            if (!task_text || !got) {
                free(task_text);
                free(system);
                settings_free(&st);
                agent_engine_flags_free(&ef);
                return wrong("cannot read a task from ", task_arg + 1);
            }
        } else if (!(task_text = strdup(task_arg)) || !*task_text) {
            free(task_text);
            free(system);
            settings_free(&st);
            agent_engine_flags_free(&ef);
            return wrong("the task is empty", "");
        }
        if (agent_project_set(project, err, sizeof err) || (policy != TASK_NEVER && task_runner_copy_check(agent_project(), err, sizeof err)) ||
            (record && task_record_path_check(record, agent_project(), err, sizeof err))) {
            free(task_text);
            free(system);
            settings_free(&st);
            agent_engine_flags_free(&ef);
            return wrong(err, "");
        }
        *err = 0;
        task_rules = allowlist_load(err, sizeof err);
        if (!task_rules) {
            free(task_text);
            free(system);
            settings_free(&st);
            agent_engine_flags_free(&ef);
            return wrong(err, "");
        }
    } else if (prompt) {
        chat_image *loaded_imgs = n_images ? calloc(n_images, sizeof *loaded_imgs) : NULL;
        if (n_images && !loaded_imgs) {
            free(images);
            free(system);
            settings_free(&st);
            agent_engine_flags_free(&ef);
            return wrong("memory is short", "");
        }
        for (size_t k = 0; k < n_images; k++) {
            if (agent_image_load_file(images[k], &loaded_imgs[k], err, sizeof err) != 0) {
                for (size_t j = 0; j < k; j++) chat_image_free(&loaded_imgs[j]);
                free(loaded_imgs);
                free(images);
                free(system);
                settings_free(&st);
                agent_engine_flags_free(&ef);
                return wrong(err, "");
            }
        }
        const chat_message ask = {.role = "user", .content = (char *)prompt, .images = loaded_imgs, .n_images = n_images};  // only read
        once_body = agent_chat_json(&st, model, system, &ask, 1, NULL, max_tokens);
        for (size_t k = 0; k < n_images; k++) chat_image_free(&loaded_imgs[k]);
        free(loaded_imgs);
        if (!once_body) {
            free(images);
            free(system);
            settings_free(&st);
            agent_engine_flags_free(&ef);
            return wrong("the prompt or the model name is not valid UTF-8", "");
        }
    }

    signal(SIGPIPE, SIG_IGN);
    if (!(url && *url)) {
        const int arc = agent_server_ensure(&srv, NULL, &ef, &interrupted, err, sizeof err);
        if (arc != 0) {
            allowlist_free(task_rules);
            free(task_text);
            free(once_body);
            free(system);
            settings_free(&st);
            agent_engine_flags_free(&ef);
            if (arc == -2) {
                complain("cancelled");
                return EXIT_INTERRUPTED;
            }
            complain(err);
            return EXIT_CONNECTION;
        }
        ep = srv.ep;
    }
    agent_engine_flags_free(&ef);

    if (task_arg) {
        if (ep.remote) fprintf(stderr, "[REMOTE %s:%d] The connection is not encrypted.\n", ep.host, ep.port);
        const task_config tc = {.ep = &ep, .api_key = key_file ? key : NULL, .model = model, .st = &st, .max_tokens = max_tokens, .timeout_s = (int)timeout,
                                .system = system, .task = task_text, .tool_rounds = (int)tool_rounds, .command_seconds = (int)seconds,
                                .time_limit_s = (int)task_time, .allow = task_rules, .policy = policy, .record_path = record};
        const int code = task_run(&tc);
        agent_server_stop(&srv);
        allowlist_free(task_rules);
        free(task_text);
        free(system);
        settings_free(&st);
        return code;
    }
    if (!prompt) {
        if (agent_project_set(project, err, sizeof err)) {
            agent_server_stop(&srv);
            free(system);
            settings_free(&st);
            return wrong(err, "");
        }
        int there = 0;
        allowlist *rules = NULL;
        if (!chat_mode) {
            char path[4200];
            snprintf(path, sizeof path, "%s/AGENTS.md", agent_project());
            struct stat sb;
            there = !lstat(path, &sb);
        }
        // the conversation is saved as it goes; --resume takes an earlier one up again
        session *sess = NULL;
        char resume_id[SESSION_ID_MAX] = "", session_error[600] = "";
        if (resume) {
            if (*resume) {
                snprintf(resume_id, sizeof resume_id, "%s", resume);
            } else if (session_latest(agent_project(), resume_id, sizeof resume_id, err, sizeof err)) {
                agent_server_stop(&srv);
                free(system);
                settings_free(&st);
                return wrong(err, "");
            }
            if (!(sess = session_reopen(resume_id, agent_project(), err, sizeof err))) {
                agent_server_stop(&srv);
                free(system);
                settings_free(&st);
                return wrong(err, "");
            }
        } else if (!(sess = session_new(agent_project(), model, chat_mode ? "none" : agent_prompt_source(), session_error, sizeof session_error))) {
            if (!*session_error) snprintf(session_error, sizeof session_error, "no reason given");
        }
        *err = 0;
        if (!chat_mode) rules = allowlist_load(err, sizeof err);
        if (mouse < 0) mouse = !main_screen;
        const ui_config cfg = {.ep = &ep, .api_key = key_file ? key : NULL, .model = model, .st = &st, .max_tokens = max_tokens,
                               .timeout_s = (int)timeout, .mouse = mouse, .main_screen = main_screen,
                               .rules = !chat_mode && rules && there ? (int)allowlist_size(rules) : -1,
                               .rules_error = chat_mode || rules ? NULL : strncmp(err, "AGENTS.md: ", 11) ? err : err + 11,
                               .theme = theme,
                               .ascii = ascii,
                               .tool_rounds = (int)tool_rounds,
                               .approval_delay_ms = (int)delay,
                               .allow = rules,
                               .command_seconds = (int)seconds,
                               .system = system,
                               .persona = persona,
                               .chat_mode = chat_mode,
                               .app_name = is_cli ? "sluice-cli" : chat_mode ? "sluice" : "sluice-agent",
                               .compact_keep = (int)compact_keep,
                               .compact_at = (int)compact_at,
                               .auto_compact_at = (int)auto_at,
                               .context_tokens = context_tokens,
                               .compact_instruction = agent_prompt_compact(),
                               .session = sess,
                               .session_error = *session_error ? session_error : NULL,
                               .resume_id = *resume_id ? resume_id : NULL,
                               .prompt_note = *prompt_note ? prompt_note : NULL,
                               .images = images,
                               .n_images = n_images};
        const int rc = ui_run(&cfg);
        agent_server_stop(&srv);
        allowlist_free(rules);
        free(images);
        settings_free(&st);
        free(system);
        return rc ? EXIT_SERVER : EXIT_DONE;
    }
    free(images);
    settings_free(&st);
    free(system);
    if (ep.remote) fprintf(stderr, "[REMOTE %s:%d] The connection is not encrypted.\n", ep.host, ep.port);

    struct sigaction sa = {.sa_handler = on_signal};
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    output out = {.tty = isatty(STDOUT_FILENO), .at_line_start = 1};
    const agent_handlers h = {.user = &out, .reasoning = on_reasoning, .content = on_content, .tool_call = on_tool_call,
                              .stop = on_stop};
    agent_result res;
    agent_chat(&ep, key_file ? key : NULL, once_body, strlen(once_body), (int)timeout, &h, &res);
    free(once_body);
    agent_server_stop(&srv);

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
