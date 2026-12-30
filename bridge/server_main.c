// sluice-server: the HTTP API of docs/dev/server-api.md (src/server/) with the real engine (bridge/engine_real.c). One model, one conversation slot.
// The model, the config file, the profile and its presets are resolved as the command line resolves them (src/engine_open.c). Operator page: docs/runbook/server.md.
#define _GNU_SOURCE
#include "api.h"
#include "catalog.h"
#include "cpu_check.h"
#include "engine_real.h"
#include "steer.h"
#include "util.h"

#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char usage_text[] =
    "Quick start:\n"
    "  sluice-download qwen4-ud-iq4xs\n"
    "  sluice-server qwen4-ud-iq4xs --unix\n"
    "  sluice-agent\n"
    "\n"
    "usage: sluice-server [MODEL|CATALOG_NAME] [options]\n"
    "\n"
    "Serves the model over HTTP (OpenAI and Anthropic requests). One model, one conversation slot.\n"
    "\n"
    "model and settings (as for sluice):\n"
    "  -m, --model FILE            the GGUF model or catalog name; without it the config file's `model`\n"
    "      --config FILE           the config file (default ~/.config/sluice/config)\n"
    "      --no-config             ignore the config file\n"
    "  -P, --preset NAME           a preset of the model's profile\n"
    "  -c, --ctx-size N            context size in tokens (default 32768)\n"
    "  -b, --batch-size N          prompt batch size (default 2048)\n"
    "  -t, --threads N             threads of the CPU pool\n"
    "      --cpus LIST|all         CPUs for the worker pool (e.g. 0-3,6,8-9 or all physical cores; config key cpus)\n"
    "      --no-pin                do not pin worker threads to specific CPUs\n"
    "      --cpu                   decode on the CPU\n"
    "      --gpu                   decode on the GPU (the default, where the build has one)\n"
    "      --ngram-table FILE      Qwen4: the n-gram table file (auto-detected when omitted)\n"
    "      --steer FILE            activation steering vector (GGUF control vector or raw SLVS f32)\n"
    "      --steer-scale F         default steering strength (default 0: strict no-op)\n"
    "      --steer-mode M          add or project (default add)\n"
    "      --steer-layers A-B      0-indexed inclusive layer range (default: all layers in file)\n"
    "      --lora PATH[:SCALE]     apply a GGUF LoRA adapter at run time (repeatable; default scale 1.0)\n"
    "      --cache-mib N           MiB of the routed expert cache; the restore points come out of it\n"
    "      --draft-max N           speculative decoding with the model's draft head (0: off)\n"
    "      --draft-model FILE      companion GGUF file holding the MTP draft head\n"
    "      --restore-points-mib N  MiB for the restore points of the conversation (default 512; 0: none)\n"
    "\n"
    "memory, as sluice --tui (docs/runbook/server.md):\n"
    "      --mem-target-gib N      keep the process near N GiB: the expert cache follows the memory (0: a fixed cache)\n"
    "      --idle-release SECONDS  give the expert cache back after this long without a request (default 300; 0: never)\n"
    "      --idle-floor-mib N      what the cache keeps while it is given back (default: the smallest it can be)\n"
    "      --grow-background on|off  start with a small cache and grow it in the background (GPU; default on)\n"
    "      --preload-hot on|off    fill the cache from the model's hot list while no request waits (GPU)\n"
    "\n"
    "where to listen (default 127.0.0.1 port 8080):\n"
    "  -a, --host ADDR             numeric address\n"
    "  -p, --port N                port; 0 lets the system choose\n"
    "  -u, --unix [PATH|auto]      a Unix socket (bare or auto: $XDG_RUNTIME_DIR/sluice/server.sock); alone, no TCP\n"
    "      --api-key-file FILE     the first line of FILE is the key that TCP requests must send\n"
    "      --allow-open-bind       listen beyond this machine without a key\n"
    "\n"
    "limits:\n"
    "      --queue N               requests that may wait behind the running one (0 to 64, default 4)\n"
    "      --max-prompt-bytes N    cap of the prompt text of a request (default 4 MiB)\n"
    "      --max-prompt-tokens N   cap of the prompt tokens of a request\n"
    "  -h, --help                  this text\n"
    "  -V, --version               print the version and exit\n";

static volatile sig_atomic_t stop;

static void on_signal(int sig) { (void)sig; stop = 1; }

static long long number(const char *flag, const char *v, long long lo, long long hi) {
    char *end;
    errno = 0;
    const long long n = strtoll(v, &end, 10);
    if (errno || end == v || *end || n < lo || n > hi) die("%s takes a whole number from %lld to %lld, not '%s'", flag, lo, hi, v);
    return n;
}

// a number from 0 to 1048576, as the command line takes it
static double fraction(const char *flag, const char *v) {
    char *end;
    const double x = strtod(v, &end);
    if (end == v || *end || !(x >= 0) || x > 1048576) die("%s takes a number from 0 to 1048576, not '%s'", flag, v);
    return x;
}

static int on_off(const char *flag, const char *v) {
    if (strcmp(v, "on") && strcmp(v, "off")) die("%s takes on or off, not '%s'", flag, v);
    return v[1] == 'n';
}

// The first line of the file. The key is never printed.
static const char *read_key(const char *path) {
    static char key[4096];
    FILE *f = fopen(path, "r");
    if (!f) die_errno("open %s", path);
    if (!fgets(key, sizeof key, f)) key[0] = 0;
    fclose(f);
    key[strcspn(key, "\r\n")] = 0;
    if (!key[0]) die("--api-key-file: the first line of %s is empty", path);
    return key;
}

// Copy directory prefix of path (including trailing '/'), or "./" when path has no '/'.
static void dir_of(const char *path, char *out, size_t cap) {
    const char *slash = strrchr(path, '/');
    if (!slash) {
        snprintf(out, cap, "./");
        return;
    }
    const size_t len = (size_t)(slash - path + 1);
    if (len >= cap) {
        out[0] = '\0';
        return;
    }
    memcpy(out, path, len);
    out[len] = '\0';
}

// Compute expected part-2 path for a "-00001-of-00002.gguf" split file; returns 1 if path matches that pattern.
static int split_part2_path(const char *path, char *out, size_t cap) {
    static const char p1[] = "-00001-of-00002.gguf";
    static const char p2[] = "-00002-of-00002.gguf";
    const size_t n = strlen(path);
    const size_t ln = sizeof p1 - 1;
    if (n <= ln || strcmp(path + n - ln, p1) != 0) return 0;
    if (n >= cap) return 0;
    memcpy(out, path, n - ln);
    memcpy(out + n - ln, p2, ln + 1);
    return 1;
}

static void resolve_model_and_table(engine_real_options *opt) {
    static char resolved_model[4096];
    static char resolved_table[4096];
    if (opt->open.model && access(opt->open.model, F_OK) != 0 && dl_valid_segment(opt->open.model)) {
        char cat_path[4096];
        char cat_err[512];
        dl_catalog cat = {0};
        if (dl_catalog_default_path(cat_path, sizeof cat_path) == 0 && dl_catalog_load(cat_path, &cat, cat_err, sizeof cat_err) == 0) {
            const dl_entry *e = dl_catalog_find(&cat, opt->open.model);
            if (e && e->kind && !strcmp(e->kind, "model")) {
                char c1[4096], c2[4096];
                snprintf(c1, sizeof c1, "models/%s/%s", e->model, e->filename);
                snprintf(c2, sizeof c2, "models/%s", e->filename);
                const char *hit = access(c1, F_OK) == 0 ? c1 : (access(c2, F_OK) == 0 ? c2 : NULL);
                if (!hit) {
                    const char *name = opt->open.model;
                    fprintf(stderr, "sluice-server: catalog model '%s' was not found at %s or %s (download with: sluice-download %s)\n",
                            name, c1, c2, name);
                    dl_catalog_free(&cat);
                    exit(1);
                }
                snprintf(resolved_model, sizeof resolved_model, "%s", hit);
                fprintf(stderr, "note: resolved catalog model '%s' -> %s\n", opt->open.model, resolved_model);
                opt->open.model = resolved_model;
                if (e->table && !opt->open.ngram_table) {
                    char part2[4096];
                    const int has_part2 = split_part2_path(resolved_model, part2, sizeof part2) && access(part2, F_OK) == 0;
                    const dl_entry *te = dl_catalog_find(&cat, e->table);
                    if (te && !has_part2) {
                        char mdir[4096], t1[4096], t2[4096], t3[4096];
                        dir_of(resolved_model, mdir, sizeof mdir);
                        snprintf(t1, sizeof t1, "%s%s", mdir, te->filename);
                        snprintf(t2, sizeof t2, "models/%s/%s", te->model, te->filename);
                        snprintf(t3, sizeof t3, "models/%s", te->filename);
                        const char *thit = access(t1, F_OK) == 0 ? t1 : (access(t2, F_OK) == 0 ? t2 : (access(t3, F_OK) == 0 ? t3 : NULL));
                        if (thit) {
                            snprintf(resolved_table, sizeof resolved_table, "%s", thit);
                            opt->open.ngram_table = resolved_table;
                            fprintf(stderr, "note: auto-selected n-gram table %s\n", resolved_table);
                        }
                    }
                }
            }
            dl_catalog_free(&cat);
        }
    }
    // Auto-detect sibling n-gram table for Qwen4 split files when part 2 is missing.
    if (opt->open.model && !opt->open.ngram_table) {
        char part2[4096];
        if (split_part2_path(opt->open.model, part2, sizeof part2) && access(part2, F_OK) != 0) {
            static const char *const tables[] = {
                "Qwen4-35B-A3B-ngram-BF16.gguf",
                "Qwen4-35B-A3B-engram-BF16-unsloth.gguf",
                "Qwen4-35B-A3B-ngram-Q8_0.gguf",
            };
            char mdir[4096];
            dir_of(opt->open.model, mdir, sizeof mdir);
            if (mdir[0]) {
                for (size_t j = 0; j < sizeof tables / sizeof tables[0]; j++) {
                    char cand[4096];
                    if (snprintf(cand, sizeof cand, "%s%s", mdir, tables[j]) < (int)sizeof cand && access(cand, F_OK) == 0) {
                        snprintf(resolved_table, sizeof resolved_table, "%s", cand);
                        opt->open.ngram_table = resolved_table;
                        fprintf(stderr, "note: auto-selected n-gram table %s\n", resolved_table);
                        break;
                    }
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    cpu_check("sluice-server", CPU_NEEDED); // first: everything after it may use instructions that this CPU lacks
    srv_config cfg;
    srv_config_defaults(&cfg);
    engine_real_options opt = {.log = stderr};
    opt.open.device_from_config = 1;
    opt.open.interactive = 1;
    int queue = 4, tcp_given = 0, unix_auto = 0;
    const char *positional_model = NULL;
    const char **lora_args = NULL;
    int n_lora_args = 0;
    long long max_prompt_bytes = 0, max_prompt_tokens = 0;
    for (int i = 1; i < argc; i++) {
        const char *k = argv[i];
        if (!strcmp(k, "--help") || !strcmp(k, "-h")) { fputs(usage_text, stdout); return 0; }
        if (!strcmp(k, "--version") || !strcmp(k, "-V")) { puts("sluice-server " SLUICE_VERSION); return 0; }
        if (!strcmp(k, "--no-config")) { opt.open.no_config = 1; continue; }
        if (!strcmp(k, "--cpu")) { opt.open.gpu = 0; opt.open.device_from_config = 0; continue; }
        if (!strcmp(k, "--gpu")) { opt.open.gpu = 1; opt.open.device_from_config = 0; continue; }
        if (!strcmp(k, "--no-pin")) { opt.open.no_pin = 1; continue; }
        if (!strcmp(k, "--allow-open-bind")) { cfg.allow_open_bind = 1; continue; }
        if (!strcmp(k, "--unix") || !strcmp(k, "-u")) {
            if (i + 1 >= argc || argv[i + 1][0] == '-') {
                unix_auto = 1;
                continue;
            }
            if (!strcmp(argv[i + 1], "auto")) {
                i++;
                unix_auto = 1;
                continue;
            }
            cfg.unix_path = argv[++i];
            unix_auto = 0;
            continue;
        }
        if (k[0] != '-') {
            if (positional_model) die("unexpected extra argument '%s' (only one model may be given; --help)", k);
            if (opt.open.model) die("cannot give both '%s' and --model/-m (--help)", k);
            positional_model = k;
            continue;
        }
        if (i + 1 >= argc) die("%s is not an option, or it needs a value (--help)", k);
        const char *v = argv[++i];
        if (!strcmp(k, "-m") || !strcmp(k, "--model")) {
            if (positional_model) die("cannot give both '%s' and --model/-m (--help)", positional_model);
            opt.open.model = v;
        }
        else if (!strcmp(k, "--config")) opt.open.config_path = v;
        else if (!strcmp(k, "-P") || !strcmp(k, "--preset")) opt.open.preset = v;
        else if (!strcmp(k, "-c") || !strcmp(k, "--ctx-size")) opt.open.n_ctx = (int)number(k, v, 1, INT_MAX);
        else if (!strcmp(k, "-b") || !strcmp(k, "--batch-size")) opt.open.n_ubatch = (int)number(k, v, 1, INT_MAX);
        else if (!strcmp(k, "-t") || !strcmp(k, "--threads")) opt.open.n_threads = (int)number(k, v, 1, INT_MAX);
        else if (!strcmp(k, "--cpus")) opt.open.cpus = v;
        else if (!strcmp(k, "--ngram-table")) opt.open.ngram_table = v;
        else if (!strcmp(k, "--steer")) { opt.open.steer_path = v; opt.open.steer_given |= STEER_GIVEN_PATH; }
        else if (!strcmp(k, "--steer-scale")) {
            char *end;
            const double sc = strtod(v, &end);
            if (end == v || *end || !(sc >= -100.0 && sc <= 100.0)) die("%s takes a number from -100 to 100, not '%s'", k, v);
            opt.open.steer_scale = (float)sc;
            opt.open.steer_given |= STEER_GIVEN_SCALE;
        }
        else if (!strcmp(k, "--steer-mode")) { opt.open.steer_mode = v; opt.open.steer_given |= STEER_GIVEN_MODE; }
        else if (!strcmp(k, "--steer-layers")) { opt.open.steer_layers = v; opt.open.steer_given |= STEER_GIVEN_LAYERS; }
        else if (!strcmp(k, "--lora")) {
            const char **nl = realloc(lora_args, (size_t)(n_lora_args + 1) * sizeof *nl);
            if (!nl) die("out of memory");
            lora_args = nl;
            lora_args[n_lora_args++] = v;
            opt.open.lora_args = lora_args;
            opt.open.n_lora_args = n_lora_args;
        }
        else if (!strcmp(k, "--cache-mib")) { opt.open.flag[PK_CACHE_MIB] = (double)number(k, v, 0, 1 << 30); opt.open.given |= 1u << PK_CACHE_MIB; }
        else if (!strcmp(k, "--draft-max")) { opt.open.flag[PK_DRAFT_MAX] = (double)number(k, v, 0, INT_MAX); opt.open.given |= 1u << PK_DRAFT_MAX; }
        else if (!strcmp(k, "--draft-model")) opt.open.draft_model = v;
        else if (!strcmp(k, "--restore-points-mib")) { const long long n = number(k, v, 0, 1 << 30); opt.open.restore_points_mib = n ? (int)n : -1; }
        else if (!strcmp(k, "--mem-target-gib")) { opt.open.mem_target_gib = fraction(k, v); opt.open.gov_given |= 1u << CK_MEM_TARGET_GIB; }
        else if (!strcmp(k, "--idle-release")) { opt.open.idle_release = fraction(k, v); opt.open.gov_given |= 1u << CK_IDLE_RELEASE; }
        else if (!strcmp(k, "--idle-floor-mib")) { opt.open.idle_floor_mib = (int)number(k, v, 0, 1 << 30); opt.open.gov_given |= 1u << CK_IDLE_FLOOR_MIB; }
        else if (!strcmp(k, "--grow-background")) { opt.open.grow_bg = on_off(k, v); opt.open.gov_given |= 1u << CK_GROW_BACKGROUND; }
        else if (!strcmp(k, "--preload-hot")) { opt.open.preload_hot = on_off(k, v); opt.open.gov_given |= 1u << CK_PRELOAD_HOT; }
        else if (!strcmp(k, "--host") || !strcmp(k, "-a")) { cfg.host = v; tcp_given = 1; }
        else if (!strcmp(k, "--port") || !strcmp(k, "-p")) { cfg.port = (int)number(k, v, 0, 65535); tcp_given = 1; }
        else if (!strcmp(k, "--api-key-file")) cfg.api_key = read_key(v);
        else if (!strcmp(k, "--queue")) queue = (int)number(k, v, 0, API_MAX_QUEUE);
        else if (!strcmp(k, "--max-prompt-bytes")) max_prompt_bytes = number(k, v, 0, LLONG_MAX);
        else if (!strcmp(k, "--max-prompt-tokens")) max_prompt_tokens = number(k, v, 0, LLONG_MAX);
        else die("unknown option %s (--help)", k);
    }
    if (positional_model) opt.open.model = positional_model;
    static char auto_sock[108];
    if (unix_auto) {
        if (srv_default_unix_path(auto_sock, sizeof auto_sock) != 0)
            die("XDG_RUNTIME_DIR is not set or socket path is too long: give --unix PATH instead of bare --unix");
        cfg.unix_path = auto_sock;
    }
    if (cfg.unix_path && !tcp_given) cfg.host = NULL;
    resolve_model_and_table(&opt);
    // test hooks (docs/dev/testing.md): a scripted reply, a slow turn, reuse refused
    opt.test_reply_file = getenv("SLUICE_TEST_SERVER_REPLY");
    if (getenv("SLUICE_TEST_SERVER_DELAY_MS")) opt.test_delay_ms = atoi(getenv("SLUICE_TEST_SERVER_DELAY_MS"));
    if (getenv("SLUICE_TEST_SERVER_NO_REUSE")) opt.test_refuse_reuse = atoi(getenv("SLUICE_TEST_SERVER_NO_REUSE"));
    setvbuf(stderr, NULL, _IOLBF, 0);
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    if (cfg.unix_path && (!*cfg.unix_path || strlen(cfg.unix_path) >= 108))
        die("the socket path '%s' is empty or too long (at most 107 bytes)", cfg.unix_path);
    char err[2048] = "cannot create the server";
    engine *e = engine_real_create(&opt, err, sizeof err);
    free(lora_args);
    if (!e) die("%s", err);
    api *a = api_create(e, queue);
    if (!a) {
        engine_destroy(e);
        die("cannot create the server");
    }
    api_set_limits(a, max_prompt_bytes, max_prompt_tokens);
    cfg.handler = api_handle;
    cfg.user = a;
    cfg.observe = api_observe;
    srv *s = srv_create(&cfg, err, sizeof err);
    if (!s) {
        engine_destroy(e);
        api_destroy(a);
        die("%s", err);
    }
    srv_watch(s, engine_fd(e));
    if (cfg.unix_path) fprintf(stderr, "sluice-server: listening on %s\n", cfg.unix_path);
    if (cfg.host) fprintf(stderr, "sluice-server: listening on %s port %d\n", cfg.host, srv_tcp_port(s));
    printf("listening %d\n", cfg.host ? srv_tcp_port(s) : 0);
    fflush(stdout);
    int rc = 0;
    while (!stop) {
        const int wait = api_wait_ms(a);
        if (srv_poll(s, wait < 0 || wait > 100 ? 100 : wait) != 0) { rc = 1; break; } // a limit so that a signal that arrives just before poll() is seen
        api_pump(a);
    }
    srv_destroy(s);
    engine_destroy(e);
    api_destroy(a);
    return rc;
}
