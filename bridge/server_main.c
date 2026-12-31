// sluice-server: the HTTP API of docs/dev/server-api.md (src/server/) with the real engine (bridge/engine_real.c). One model, one conversation slot.
// The model, config.json, the profile and its presets are resolved through src/engine_open.c. Operator page: docs/runbook/server.md.
#define _GNU_SOURCE
#include "api.h"
#include "catalog.h"
#include "cpu_check.h"
#include "engine_real.h"
#include "steer.h"
#include "util.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char usage_text[] =
    "Quick start:\n"
    "  sluice-download qwen4-xe2-q3l-d8\n"
    "  sluice-server              # uses default_model and server defaults from config.json\n"
    "  sluice-agent\n"
    "\n"
    "usage: sluice-server [MODEL|CATALOG_NAME] [options]\n"
    "\n"
    "Serves the model over HTTP (OpenAI and Anthropic requests). One model, one conversation slot.\n"
    "With no arguments, sluice-server loads default_model and server settings from config.json.\n"
    "\n"
    "model and settings:\n"
    "  -m, --model FILE            the .sluice model or catalog name; without it config.json's default_model\n"
    "      --config FILE           the config.json file (default: $SLUICE_CONFIG_FILE, then ~/.config/sluice/config.json)\n"
    "      --no-config             ignore config.json\n"
    "  -P, --preset NAME           a preset of the model's profile or config.json\n"
    "  -c, --ctx-size N            context size in tokens (default 32768)\n"
    "  -b, --batch-size N          prompt batch size (default 2048)\n"
    "  -t, --threads N             threads of the CPU pool\n"
    "      --cpus LIST|all         CPUs for the worker pool (e.g. 0-3,6,8-9 or all physical cores; config key cpus)\n"
    "      --no-pin                do not pin worker threads to specific CPUs\n"
    "      --cpu                   decode on the CPU\n"
    "      --gpu                   decode on the GPU (the default, where the build has one)\n"
    "      --ngram-table FILE      Qwen4: the n-gram table file (auto-detected when omitted)\n"
    "      --mmproj FILE           vision projector GGUF file (enables multimodal image input)\n"
    "      --vision-device D       vision encoder device: auto, npu, or cpu (default auto)\n"
    "      --vision-cache-dir DIR  optional directory for cached compiled vision graphs\n"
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
    "generation defaults (requests may override per call):\n"
    "      --temp F                temperature, 0 for greedy (default: profile / config.json)\n"
    "      --top-p F               nucleus sampling threshold 0 to 1\n"
    "      --top-k N               top-k sampling limit (0: off)\n"
    "      --min-p F               drop tokens below F times the best token's probability (0: off)\n"
    "      --presence-penalty F    subtract F from logits of recent distinct generated tokens\n"
    "      --think on|off          default thinking mode\n"
    "      --effort LEVEL          default reasoning effort level (or off)\n"
    "\n"
    "memory (docs/runbook/server.md):\n"
    "      --mem-target-gib N      keep the process near N GiB: the expert cache follows the memory (0: a fixed cache)\n"
    "      --idle-release SECONDS  give the expert cache back after this long without a request (default 300; 0: never)\n"
    "      --idle-floor-mib N      what the cache keeps while it is given back (default: the smallest it can be)\n"
    "      --grow-background on|off  start with a small cache and grow it in the background (GPU; default on)\n"
    "      --preload-hot on|off    fill the cache from the model's hot list while no request waits (GPU)\n"
    "\n"
    "where to listen (default from config.json, else Unix socket when XDG_RUNTIME_DIR is set, else 127.0.0.1:8080):\n"
    "  -a, --host ADDR             numeric address\n"
    "  -p, --port N                port; 0 lets the system choose\n"
    "  -u, --unix [PATH|auto]      a Unix socket (bare or auto: $XDG_RUNTIME_DIR/sluice/server.sock); alone, no TCP\n"
    "      --api-key-file FILE     the first line of FILE is the key that TCP requests must send\n"
    "      --allow-open-bind       listen beyond this machine without a key\n"
    "      --no-web                disable the embedded web console (GET / and /web/*)\n"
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

static double fraction(const char *flag, const char *v) {
    char *end;
    const double x = strtod(v, &end);
    if (end == v || *end || !(x >= 0) || x > 1048576) die("%s takes a number from 0 to 1048576, not '%s'", flag, v);
    return x;
}

static double real_range(const char *flag, const char *v, int has_lo, double lo, int has_hi, double hi) {
    char *end;
    errno = 0;
    const double x = strtod(v, &end);
    if (errno || end == v || *end || !isfinite(x) || (has_lo && x < lo) || (has_hi && x > hi)) {
        if (has_lo && has_hi) die("%s takes a number from %g to %g, not '%s'", flag, lo, hi, v);
        if (has_lo) die("%s takes a number >= %g, not '%s'", flag, lo, v);
        die("%s takes a finite number, not '%s'", flag, v);
    }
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

int main(int argc, char **argv) {
    cpu_check("sluice-server", CPU_NEEDED); // first: everything after it may use instructions that this CPU lacks
    srv_config cfg;
    srv_config_defaults(&cfg);
    engine_real_options opt = {.log = stderr};
    opt.open.device_from_config = 1;
    opt.open.interactive = 1;
    int queue = 4, queue_given = 0;
    int host_given = 0, port_given = 0, unix_given = 0, unix_auto = 0;
    int max_prompt_bytes_given = 0, max_prompt_tokens_given = 0;
    int no_web = 0, web_enabled = 1;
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
        if (!strcmp(k, "--no-pin")) { opt.open.no_pin = 1; opt.open.no_pin_given = 1; continue; }
        if (!strcmp(k, "--allow-open-bind")) { cfg.allow_open_bind = 1; continue; }
        if (!strcmp(k, "--no-web")) { no_web = 1; web_enabled = 0; continue; }
        if (!strcmp(k, "--unix") || !strcmp(k, "-u")) {
            unix_given = 1;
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
        else if (!strcmp(k, "--mmproj")) opt.open.mmproj_path = v;
        else if (!strcmp(k, "--vision-device")) {
            if (strcmp(v, "auto") && strcmp(v, "npu") && strcmp(v, "cpu"))
                die("--vision-device takes auto, npu, or cpu, not '%s'", v);
            opt.open.vision_device = v;
        }
        else if (!strcmp(k, "--vision-cache-dir")) opt.open.vision_cache_dir = v;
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
        else if (!strcmp(k, "--temp")) { opt.open.flag[PK_TEMP] = real_range(k, v, 1, 0.0, 0, 0.0); opt.open.given |= 1u << PK_TEMP; }
        else if (!strcmp(k, "--top-p")) { opt.open.flag[PK_TOP_P] = real_range(k, v, 1, 0.0, 1, 1.0); opt.open.given |= 1u << PK_TOP_P; }
        else if (!strcmp(k, "--top-k")) { opt.open.flag[PK_TOP_K] = (double)number(k, v, 0, INT_MAX); opt.open.given |= 1u << PK_TOP_K; }
        else if (!strcmp(k, "--min-p")) { opt.open.flag[PK_MIN_P] = real_range(k, v, 1, 0.0, 1, 1.0); opt.open.given |= 1u << PK_MIN_P; }
        else if (!strcmp(k, "--presence-penalty")) { opt.open.flag[PK_PRESENCE] = real_range(k, v, 0, 0.0, 0, 0.0); opt.open.given |= 1u << PK_PRESENCE; }
        else if (!strcmp(k, "--think")) { opt.open.flag[PK_THINK] = (double)on_off(k, v); opt.open.given |= 1u << PK_THINK; }
        else if (!strcmp(k, "--effort")) {
            if (!*v) die("--effort requires a non-empty level name");
            opt.open.effort = v;
            opt.open.effort_given = 1;
        }
        else if (!strcmp(k, "--mem-target-gib")) { opt.open.mem_target_gib = fraction(k, v); opt.open.gov_given |= 1u << CK_MEM_TARGET_GIB; }
        else if (!strcmp(k, "--idle-release")) { opt.open.idle_release = fraction(k, v); opt.open.gov_given |= 1u << CK_IDLE_RELEASE; }
        else if (!strcmp(k, "--idle-floor-mib")) { opt.open.idle_floor_mib = (int)number(k, v, 0, 1 << 30); opt.open.gov_given |= 1u << CK_IDLE_FLOOR_MIB; }
        else if (!strcmp(k, "--grow-background")) { opt.open.grow_bg = on_off(k, v); opt.open.gov_given |= 1u << CK_GROW_BACKGROUND; }
        else if (!strcmp(k, "--preload-hot")) { opt.open.preload_hot = on_off(k, v); opt.open.gov_given |= 1u << CK_PRELOAD_HOT; }
        else if (!strcmp(k, "--host") || !strcmp(k, "-a")) { cfg.host = v; host_given = 1; }
        else if (!strcmp(k, "--port") || !strcmp(k, "-p")) { cfg.port = (int)number(k, v, 0, 65535); port_given = 1; }
        else if (!strcmp(k, "--api-key-file")) cfg.api_key = read_key(v);
        else if (!strcmp(k, "--queue")) { queue = (int)number(k, v, 0, API_MAX_QUEUE); queue_given = 1; }
        else if (!strcmp(k, "--max-prompt-bytes")) { max_prompt_bytes = number(k, v, 0, LLONG_MAX); max_prompt_bytes_given = 1; }
        else if (!strcmp(k, "--max-prompt-tokens")) { max_prompt_tokens = number(k, v, 0, LLONG_MAX); max_prompt_tokens_given = 1; }
        else die("unknown option %s (--help)", k);
    }
    if (positional_model) opt.open.model = positional_model;
    if (opt.open.config_path && opt.open.no_config) die("--config and --no-config exclude each other");

    static char cfg_host[256];
    static char cfg_unix[108];
    static char auto_sock[108];
    int has_cat = 0;
    int cfg_unix_enabled = 0;
    int cfg_unix_has_path = 0;
    if (!opt.open.no_config) {
        char cfg_used[4096], cfg_err[2048];
        int is_explicit = 0;
        if (dl_config_resolve_path(opt.open.config_path, cfg_used, sizeof cfg_used, &is_explicit, cfg_err, sizeof cfg_err) == 0) {
            dl_catalog cat = {0};
            if (dl_catalog_load(cfg_used, &cat, cfg_err, sizeof cfg_err) != 0) die("%s", cfg_err);
            has_cat = 1;
            const dl_server_cfg *sc = &cat.server;
            if (!host_given && sc->has_host && sc->host) {
                if (snprintf(cfg_host, sizeof cfg_host, "%s", sc->host) >= (int)sizeof cfg_host)
                    die("server.host '%s' is too long (at most %zu bytes)", sc->host, sizeof cfg_host - 1);
                cfg.host = cfg_host;
            }
            if (!port_given && sc->has_port) cfg.port = sc->port;
            if (!queue_given && sc->has_queue) queue = sc->queue;
            if (!max_prompt_bytes_given && sc->has_max_prompt_bytes) max_prompt_bytes = (long long)sc->max_prompt_bytes;
            if (!max_prompt_tokens_given && sc->has_max_prompt_tokens) max_prompt_tokens = sc->max_prompt_tokens;
            if (!no_web && sc->has_web) web_enabled = sc->web ? 1 : 0;
            if (sc->has_unix && sc->unix_enabled) {
                cfg_unix_enabled = 1;
                if (sc->unix_path && sc->unix_path[0]) {
                    if (snprintf(cfg_unix, sizeof cfg_unix, "%s", sc->unix_path) >= (int)sizeof cfg_unix)
                        die("the socket path '%s' is empty or too long (at most %zu bytes)", sc->unix_path, sizeof cfg_unix - 1);
                    cfg_unix_has_path = 1;
                }
            }
            dl_catalog_free(&cat);
        } else if (is_explicit) {
            die("%s", cfg_err);
        }
    }

    const int tcp_given = host_given || port_given;
    if (unix_given) {
        if (unix_auto) {
            if (srv_default_unix_path(auto_sock, sizeof auto_sock) != 0)
                die("XDG_RUNTIME_DIR is not set or socket path is too long: give --unix PATH instead of bare --unix");
            cfg.unix_path = auto_sock;
        }
        if (!tcp_given) cfg.host = NULL;
    } else if (!tcp_given && has_cat && cfg_unix_enabled) {
        if (cfg_unix_has_path) {
            cfg.unix_path = cfg_unix;
            cfg.host = NULL;
        } else if (srv_default_unix_path(auto_sock, sizeof auto_sock) == 0) {
            cfg.unix_path = auto_sock;
            cfg.host = NULL;
        } else {
            fprintf(stderr, "note: XDG_RUNTIME_DIR is not set; falling back to %s:%d\n", cfg.host ? cfg.host : "127.0.0.1", cfg.port);
        }
    }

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
    api_set_web(a, web_enabled);
    cfg.web_enabled = web_enabled;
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
