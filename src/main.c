#define _GNU_SOURCE
#include "arch.h"
#include "chat.h"
#include "gguf.h"
#include "governor.h"
#include <time.h>
#include "gpu.h"
#include "draft_ctl.h"
#include "model.h"
#include "profile.h"
#include "prompt_cache.h"
#include "repl.h"
#include "sampler.h"
#include "tokenizer.h"
#include "tools.h"
#include "term.h"
#include "tui.h"
#include "util.h"

#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <string.h>
#include <sys/resource.h>

// Interactive sessions give the expert cache back after this long without input (the first prompt after is cold: the regrow, then SSD reads).
#define IDLE_RELEASE_DEFAULT_S 300
#define GPU_DEFAULT_THREADS 4 // E5.10: when the GPU backend decodes the pool is cpu0-3, the 4 P-cores (E5.8: as fast as 8 threads, the E-cores stay free); the pool pins worker i to cpu i
#define CPU_DEFAULT_THREADS 8 // --cpu: all 8 cores (4 P + 4 E)

// About 66 MiB per checkpoint, so about 15 checkpoints.
#define PROMPT_CACHE_BUDGET_MIB 1024
#define PROMPT_CACHE_INTERVAL 128

typedef struct {
    const char *preset, *system;
    const char *model, *prompt, *prompt_file, *tokens_file, *dump_tokens, *dump_logits, *dump_layers, *dump_experts, *prompt_cache_path, *counts_path, *dump_mtp, *dump_attn, *dump_kv;
    const char *ngram_table; // --ngram-table or the config key: the n-gram table from a file of its own
    int draft_cost, tools_mode, tools_max_calls; const char *tools_root; int interactive, i_given, tui, tui_mouse, status_off, n_given, chat, n_predict, n_ctx, n_ubatch, n_threads, top_k, think, stats, ignore_eos, warm_tokens, fill_context, draft_max, dump_attn_from, gpu;
    size_t cache_mib, preload_mib;
    double mem_target_gib; // --mem-target-gib: -1 not given (the governor is on by default in --tui and -i: auto_mem_target), 0 off
    double idle_release;  // --idle-release SECONDS: -1 not given (the default: IDLE_RELEASE_DEFAULT_S in --tui and -i, off in a one-shot run), 0 off
    int preload_hot;      // --preload-hot on|off: -1 not given (on in --tui and -i on the GPU when the model has a hot list), 1 fill the cache from the hot list while the UI waits, 0 do not
    int grow_bg;          // --grow-background on|off: -1 not given (on in --tui and -i), 1 start with a small expert cache and grow it in the background, 0 load it at its full size
    size_t gov_start_mib; // the default governor starts the cache at this size (the preset's --cache-mib) and grows it; 0: at its most
    size_t idle_floor_mib; // --idle-floor-mib: the cache's size while released (0: the smallest it can be)
    float temp, top_p, min_p, presence, draft_p_min;
    unsigned given; // bit PK_x: the flag was on the command line, so it wins over every profile layer
    unsigned mgiven; // bit CK_x: the machine flag (-m, -P, -c, -b, -t, --cpu/--gpu, --mem-target-gib, --tools, --tools-max-calls, --tui-mouse, --status) was on the command line, so it wins over the config file
    const char *config_path;
    int no_config;
    const cfgvals *cfg; // the config file's values for this model (NULL without a config file)
    uint64_t seed;
} args;

// Test and log switches, read once (E5 fix: they were read with getenv at every release, regrow and preload end).
static int gov_log_on(void) {
    static int on = -1;
    if (on < 0) on = getenv("SLUICE_GOV_LOG") != NULL;
    return on;
}
static int idle_log_on(void) {
    static int on = -1;
    if (on < 0) on = getenv("SLUICE_TEST_IDLE_LOG") != NULL;
    return on;
}

static void usage(void) {
    fprintf(stderr,
        "usage: sluice -m model.gguf (-p TEXT | -f FILE | --tokens FILE) [options]\n"
        "  --config FILE       read settings from FILE instead of ~/.config/sluice/config; --no-config ignores that file. The file sets defaults the flags override (docs/runbook/settings.md)\n"
        "                      (-m may be left out when the file has a 'model' key)\n"
        "  --tools off|ask|auto  the model may call read-only tools (list_dir, read_file, find_files, search) in --tui: ask = every call is approved, auto = inside the root without\n"
        "                      asking, hidden and secret files ask; off = no tools. Default: auto (docs/runbook/running.md)\n"
        "  --tools-root DIR    the directory the tools may read (default: the working directory); --tools-max-calls N  calls per user turn (default 8)\n"
        "  --tui-mouse on|off  mouse wheel and clicks in --tui (default on; off leaves the terminal's own text selection alone)\n"
        "  --tui               the full-screen interface on the alternate screen (docs/runbook/running.md): the interactive interface; needs a terminal and a usable TERM\n"
        "  --system TEXT       with --tui: the system prompt (/system changes it)\n"
        "  --chat              wrap the prompt in the chat template\n"
        "  --cpu               decode on the CPU only (default: the integrated GPU, see --gpu)\n"
        "  --gpu               decode on the integrated GPU, the default; experts still stream from NVMe\n"
        "  -n N                tokens to generate (default 128)\n"
        "  -c N                context size (default 32768)\n"
        "  -b N                prompt batch size (default 2048)\n"
        "  -t N                threads (default 4 on the GPU, the 4 P-cores; 8 with --cpu or without a GPU backend)\n"
        "  --cache-mib N       expert cache in MiB (default: the preset's, else the profile's 8192)\n"
        "  -P, --preset NAME   settings of a preset of the model's profile and the source of each value; the flags below override\n"
        "                      the preset. The presets come from the model's profile; an unknown name lists them (docs/runbook/settings.md)\n"        "  --temp F            temperature, 0 for greedy (default: the model's profile and GGUF)\n"
        "  --top-k N           (default: the model's profile and GGUF)\n"
        "  --top-p F           (default: the model's profile and GGUF)\n"
        "  --min-p F           drop tokens below F times the best token's probability, 0 is off (default: the profile)\n"
        "  --presence-penalty F  subtract F from the logit of each of the last 64 generated tokens, once per distinct token (default: the profile)\n"
        "  --think on|off      with --chat: leave the thinking block open (on) or closed and empty (off) (default: the profile)\n"
        "  --seed N            (default 1)\n"
        "  --ignore-eos        keep generating past end of turn, for benchmarks\n"
        "  --stats             print memory and per-stage timing to stderr\n"
        "  --draft-max N       draft up to N tokens per step with the MTP head (default: the profile, 0 = off; at most 62)\n"
        "  --draft-p-min F     stop a draft below this top probability (default 0, as in llama.cpp)\n"
        "  --draft-cost on|off the depth of each drafting step comes from a cost model (measured verify\n"
        "                      times and the head's probabilities; --draft-max is its upper bound);\n"
        "                      default off: always draft --draft-max tokens (config key draft_cost)\n"
        "  --dump-mtp FILE     for each generated token, write 3 draft steps of logits and h (raw F32)\n"
        "  --mem-target-gib F  keep the whole process near this size, shrinking the expert\n"
        "                      cache as context grows or the system runs short of memory.\n"
        "                      Replaces --cache-mib. On by default in interactive runs (the\n"
        "                      GPU, without --cache-mib): up to 24 GiB, 75%% of RAM and of the\n"
        "                      cgroup memory.max at most. 0 = off\n"
        "  --idle-release S    --tui and -i: after S seconds without input and no turn running, give the\n"
        "                      expert cache back (the GPU imports too); it comes back at the next key.\n"
        "                      0 = never (default 300). The first prompt after a release is cold\n"
        "  --idle-floor-mib N  the cache's size while released (default: the smallest it can be)\n"
        "  --preload-hot on|off\n"
        "                      interactive runs (GPU): while the prompt waits for input, fill the\n"
        "                      free slots of the expert cache with the most used experts of the\n"
        "                      model's hot list (profiles/<arch>.hotlist), never during a turn\n"
        "                      (default on when the list exists)\n"
        "  --grow-background on|off\n"
        "                      --tui (GPU): start with a small expert cache (the idle floor) and\n"
        "                      grow it to its size in the background (default on)\n"
        "  --ngram-table FILE  models with an n-gram table: read the table from FILE instead of the model's\n"
        "                      own part file (config key ngram_table)\n"
        "  --prompt-cache FILE reuse the common prefix with the previous run, saved in FILE\n"
        "  --expert-counts FILE\n"
        "                      remember expert use between runs (default FILE.counts\n"
        "                      beside --prompt-cache)\n"
        "  --preload-mib N     before the first decode, load this much of the most used experts\n"
        "  --warm-tokens N     before timing, decode N tokens (the prompt, then greedy\n"
        "                      output) and reset the state, keeping the expert cache warm\n"
        "  --bench-fill-context N\n"
        "                      timing only: after the prompt, fill the KV cache to N cells\n"
        "                      with copies. Output is meaningless, so none is printed\n"
        "  --dump-tokens FILE  write prompt token ids, one per line, and exit\n"
        "  --tokens FILE       read prompt token ids, one per line, instead of text\n"
        "  --dump-logits FILE  write the logits of every decode step (raw F32)\n"
        "  --dump-layers FILE  write each layer's output (raw F32)\n"
        "  --dump-experts FILE write routed expert ids (raw I32)\n"
        "  --dump-attn FILE    write each attention scan's queries and results, for debugging\n"
        "  --dump-attn-from N  only scans at position N or later\n"
        "  --dump-kv FILE      write the attention layers' KV cells at the end of the run\n");
    exit(2);
}

static args parse_args(int argc, char **argv) {
    args a = {.idle_release = -1, .grow_bg = -1, .preload_hot = -1, .mem_target_gib = -1, .tui_mouse = 1, .n_predict = 128, .n_ctx = 32768, .n_ubatch = 2048, .n_threads = -1, .gpu = 1, .draft_p_min = 0.0f, .seed = 1};
    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
#define VAL() (i + 1 < argc ? argv[++i] : (usage(), (char *)NULL))
        if (!strcmp(s, "-m")) { a.model = VAL(); a.mgiven |= 1u << CK_MODEL; }
        else if (!strcmp(s, "--config")) a.config_path = VAL();
        else if (!strcmp(s, "--no-config")) a.no_config = 1;
        else if (!strcmp(s, "-p")) a.prompt = VAL();
        else if (!strcmp(s, "-f")) a.prompt_file = VAL();
        else if (!strcmp(s, "--tokens")) a.tokens_file = VAL();
        else if (!strcmp(s, "--chat")) a.chat = 1;
        else if (!strcmp(s, "-i") || !strcmp(s, "--interactive")) a.interactive = a.i_given = 1;
        else if (!strcmp(s, "--tui")) a.interactive = a.tui = 1;
        else if (!strcmp(s, "--tools")) { const char *v = VAL(); if (!strcmp(v, "off")) a.tools_mode = 1; else if (!strcmp(v, "ask")) a.tools_mode = 2; else if (!strcmp(v, "auto")) a.tools_mode = 3; else die("--tools takes off, ask or auto"); a.mgiven |= 1u << CK_TOOLS; }
        else if (!strcmp(s, "--tools-root")) a.tools_root = VAL();
        else if (!strcmp(s, "--tools-max-calls")) { a.tools_max_calls = atoi(VAL()); a.mgiven |= 1u << CK_TOOLS_MAX_CALLS; }
        else if (!strcmp(s, "--tui-mouse")) { const char *v = VAL(); if (!strcmp(v, "on")) a.tui_mouse = 1; else if (!strcmp(v, "off")) a.tui_mouse = 0; else die("--tui-mouse takes on or off"); a.mgiven |= 1u << CK_TUI_MOUSE; }
        else if (!strcmp(s, "--system")) a.system = VAL();
        else if (!strcmp(s, "--status")) {
            const char *v = VAL();
            if (!strcmp(v, "on")) a.status_off = 0;
            else if (!strcmp(v, "off")) a.status_off = 1;
            else die("--status takes on or off, not '%s'", v);
            a.mgiven |= 1u << CK_STATUS;
        }
        else if (!strcmp(s, "-n")) { a.n_predict = atoi(VAL()); a.n_given = 1; }
        else if (!strcmp(s, "-c")) { a.n_ctx = atoi(VAL()); a.mgiven |= 1u << CK_CTX; }
        else if (!strcmp(s, "-b")) { a.n_ubatch = atoi(VAL()); a.mgiven |= 1u << CK_BATCH; }
        else if (!strcmp(s, "-t")) { a.n_threads = atoi(VAL()); a.mgiven |= 1u << CK_THREADS; }
        else if (!strcmp(s, "--cache-mib")) { a.cache_mib = (size_t)atoll(VAL()); a.given |= 1u << PK_CACHE_MIB; }
        else if (!strcmp(s, "--preset") || !strcmp(s, "-P")) { a.preset = VAL(); a.mgiven |= 1u << CK_PRESET; }
        else if (!strcmp(s, "--temp")) { a.temp = (float)atof(VAL()); a.given |= 1u << PK_TEMP; }
        else if (!strcmp(s, "--top-k")) { a.top_k = atoi(VAL()); a.given |= 1u << PK_TOP_K; }
        else if (!strcmp(s, "--top-p")) { a.top_p = (float)atof(VAL()); a.given |= 1u << PK_TOP_P; }
        else if (!strcmp(s, "--min-p")) { a.min_p = (float)atof(VAL()); a.given |= 1u << PK_MIN_P; }
        else if (!strcmp(s, "--presence-penalty")) { a.presence = (float)atof(VAL()); a.given |= 1u << PK_PRESENCE; }
        else if (!strcmp(s, "--think")) {
            const char *v = VAL();
            if (!strcmp(v, "on")) a.think = 1;
            else if (!strcmp(v, "off")) a.think = 0;
            else die("--think takes on or off, not '%s'", v);
            a.given |= 1u << PK_THINK;
        }
        else if (!strcmp(s, "--seed")) a.seed = (uint64_t)atoll(VAL());
        else if (!strcmp(s, "--ignore-eos")) a.ignore_eos = 1;
        else if (!strcmp(s, "--stats")) a.stats = 1;
        else if (!strcmp(s, "--draft-max")) { a.draft_max = atoi(VAL()); a.given |= 1u << PK_DRAFT_MAX; }
        else if (!strcmp(s, "--draft-p-min")) a.draft_p_min = (float)atof(VAL());
        else if (!strcmp(s, "--draft-cost")) {
            const char *v = VAL();
            if (!strcmp(v, "on")) a.draft_cost = 1; else if (!strcmp(v, "off")) a.draft_cost = 0; else die("--draft-cost takes on or off, not '%s'", v);
            a.mgiven |= 1u << CK_DRAFT_COST;
        }
        else if (!strcmp(s, "--dump-mtp")) a.dump_mtp = VAL();
        else if (!strcmp(s, "--mem-target-gib")) { a.mem_target_gib = atof(VAL()); a.mgiven |= 1u << CK_MEM_TARGET_GIB; }
        else if (!strcmp(s, "--idle-release")) {
            const char *v = VAL();
            char *end;
            a.idle_release = strtod(v, &end);
            if (end == v || *end || !(a.idle_release >= 0) || a.idle_release > 1048576) die("--idle-release wants a number of seconds, 0 (never) to 1048576, not '%s'", v);
            a.mgiven |= 1u << CK_IDLE_RELEASE;
        } else if (!strcmp(s, "--grow-background")) {
            const char *v = VAL();
            if (!strcmp(v, "on")) a.grow_bg = 1; else if (!strcmp(v, "off")) a.grow_bg = 0; else die("--grow-background takes on or off, not '%s'", v);
            a.mgiven |= 1u << CK_GROW_BACKGROUND;
        } else if (!strcmp(s, "--preload-hot")) {
            const char *v = VAL();
            if (!strcmp(v, "on")) a.preload_hot = 1; else if (!strcmp(v, "off")) a.preload_hot = 0; else die("--preload-hot takes on or off, not '%s'", v);
            a.mgiven |= 1u << CK_PRELOAD_HOT;
        } else if (!strcmp(s, "--idle-floor-mib")) {
            const char *v = VAL();
            char *end;
            const long long mib = strtoll(v, &end, 10);
            if (end == v || *end || mib < 0 || mib > (1 << 30)) die("--idle-floor-mib wants a whole number of MiB, 0 to %d, not '%s'", 1 << 30, v);
            a.idle_floor_mib = (size_t)mib;
            a.mgiven |= 1u << CK_IDLE_FLOOR_MIB;
        }
        else if (!strcmp(s, "--ngram-table")) { a.ngram_table = VAL(); a.mgiven |= 1u << CK_NGRAM_TABLE; }
        else if (!strcmp(s, "--prompt-cache")) a.prompt_cache_path = VAL();
        else if (!strcmp(s, "--expert-counts")) a.counts_path = VAL();
        else if (!strcmp(s, "--preload-mib")) a.preload_mib = (size_t)atoll(VAL());
        else if (!strcmp(s, "--warm-tokens")) a.warm_tokens = atoi(VAL());
        else if (!strcmp(s, "--bench-fill-context")) a.fill_context = atoi(VAL());
        else if (!strcmp(s, "--dump-tokens")) a.dump_tokens = VAL();
        else if (!strcmp(s, "--dump-logits")) a.dump_logits = VAL();
        else if (!strcmp(s, "--dump-layers")) a.dump_layers = VAL();
        else if (!strcmp(s, "--dump-experts")) a.dump_experts = VAL();
        else if (!strcmp(s, "--dump-attn")) a.dump_attn = VAL();
        else if (!strcmp(s, "--dump-attn-from")) a.dump_attn_from = atoi(VAL());
        else if (!strcmp(s, "--dump-kv")) a.dump_kv = VAL();
        else if (!strcmp(s, "--gpu")) { a.gpu = 1; a.mgiven |= 1u << CK_DEVICE; }
        else if (!strcmp(s, "--cpu")) { a.gpu = 0; a.mgiven |= 1u << CK_DEVICE; }
        else usage();
#undef VAL
    }
    if (a.i_given && !getenv("SLUICE_TEST_REPL"))
        die("-i is not a user option any more. For a conversation use --tui; for one answer use -p TEXT or -f FILE (add --chat for the chat template)");
    if (a.i_given && a.tui) die("-i and --tui are two different interfaces: use one of them (-i the line interface, --tui the full-screen one)");
    if (a.config_path && a.no_config) die("--config and --no-config exclude each other");
    if (!a.interactive && !a.prompt && !a.prompt_file && !a.tokens_file) usage();
    if (a.interactive && (a.prompt || a.prompt_file || a.tokens_file || a.chat || a.dump_tokens || a.dump_logits || a.dump_layers || a.dump_experts || a.dump_attn || a.dump_kv || a.dump_mtp ||
                          a.prompt_cache_path || a.counts_path || a.preload_mib || a.warm_tokens || a.fill_context))
        die("-p/-f/--tokens/--chat run once; --tui is interactive: use one or the other (--dump-*, --prompt-cache, --expert-counts, --preload-mib, --warm-tokens and --bench-fill-context are for one-shot runs)");
    if (!a.interactive && (a.tools_mode || a.tools_root || a.tools_max_calls)) die("--tools, --tools-root and --tools-max-calls need --tui");
    if (!a.interactive && a.system) die("--system needs --tui");
    if (!a.interactive && a.status_off) die("--status has no effect here: --tui ignores it and a one-shot run has no status bar");
    if (a.fill_context && (a.dump_logits || a.dump_layers || a.dump_experts))
        die("--bench-fill-context makes results meaningless, so it cannot be used with --dump-*");
    if (a.prompt_cache_path && (a.warm_tokens || a.fill_context))
        die("--prompt-cache cannot be used with --warm-tokens or --bench-fill-context");
    if (a.preload_mib && !a.counts_path && !a.prompt_cache_path) die("--preload-mib needs --expert-counts or --prompt-cache");
    return a;
}

// The config file's machine keys, for the ones no flag gave. The settings keys (temp ... think) and the preset go through resolve_settings.
// The governor's target when neither --mem-target-gib nor a cache size was given (E5.5): in --tui and -i on the GPU the cache follows the memory the system has free, up to
// about 24 GiB for the whole process (75% of RAM on a smaller machine). A --cache-mib on the command line or in the config file (the user chose a size) keeps the fixed cache, and
// --mem-target-gib 0 turns the governor off.
static double auto_mem_target(const args *a, const cfgvals *cv) {
#ifdef SLUICE_SYCL
    if (!a->interactive || !a->gpu || (a->given & (1u << PK_CACHE_MIB)) || cv->v[PK_CACHE_MIB].set) return 0;
    FILE *f = fopen("/proc/meminfo", "r");
    unsigned long long kb = 0;
    char line[256];
    while (f && fgets(line, sizeof line, f))
        if (sscanf(line, "MemTotal: %llu", &kb) == 1) break;
    if (f) fclose(f);
    double total = (double)kb / (1 << 20);
    const size_t cg = gov_cgroup_limit(); // a memory.max of the process's cgroup (a systemd scope) is the memory it has
    if (cg != SIZE_MAX && (double)cg / (1 << 30) < total) total = (double)cg / (1 << 30);
    const double gib = total * 0.75;
    return kb ? (gib < 24 ? gib : 24) : 0;
#else
    (void)a; (void)cv;
    return 0;
#endif
}

static void apply_config(args *a, const cfgvals *cv) {
#define FREE(k) (cv->v[k].set && !(a->mgiven & (1u << (k))))
    if (FREE(CK_CTX)) a->n_ctx = (int)cv->v[CK_CTX].num;
    if (FREE(CK_BATCH)) a->n_ubatch = (int)cv->v[CK_BATCH].num;
    if (FREE(CK_THREADS)) a->n_threads = (int)cv->v[CK_THREADS].num;
    if (FREE(CK_DEVICE)) a->gpu = !strcmp(cv->v[CK_DEVICE].str, "gpu");
    if (FREE(CK_MEM_TARGET_GIB)) a->mem_target_gib = cv->v[CK_MEM_TARGET_GIB].num;
    if (FREE(CK_IDLE_RELEASE)) a->idle_release = cv->v[CK_IDLE_RELEASE].num;
    if (FREE(CK_IDLE_FLOOR_MIB)) a->idle_floor_mib = (size_t)cv->v[CK_IDLE_FLOOR_MIB].num;
    if (FREE(CK_GROW_BACKGROUND)) a->grow_bg = cv->v[CK_GROW_BACKGROUND].num != 0;
    if (FREE(CK_PRELOAD_HOT)) a->preload_hot = cv->v[CK_PRELOAD_HOT].num != 0;
    if (FREE(CK_TUI_MOUSE)) a->tui_mouse = cv->v[CK_TUI_MOUSE].num != 0;
    if (FREE(CK_NGRAM_TABLE)) a->ngram_table = cv->v[CK_NGRAM_TABLE].str;
    if (FREE(CK_DRAFT_COST)) a->draft_cost = cv->v[CK_DRAFT_COST].num != 0;
    if (a->interactive) { // these keys mean something only in -i and --tui; a one-shot run ignores them (its flags are an error there)
        const int tk = a->tui ? CK_TOOLS : CK_TOOLS_I;
        if (cv->v[tk].set && !(a->mgiven & (1u << CK_TOOLS))) a->tools_mode = !strcmp(cv->v[tk].str, "off") ? 1 : !strcmp(cv->v[tk].str, "ask") ? 2 : 3;
        if (FREE(CK_TOOLS_MAX_CALLS)) a->tools_max_calls = (int)cv->v[CK_TOOLS_MAX_CALLS].num;
        if (FREE(CK_STATUS)) a->status_off = cv->v[CK_STATUS].num == 0;
    }
#undef FREE
}

// The preset to show: the one chosen with -P (or /preset), else the one the config file names.
static const char *shown_preset(const args *a) { return a->preset ? a->preset : a->cfg && a->cfg->v[CK_PRESET].set ? a->cfg->v[CK_PRESET].str : NULL; }

// Layers 1-3, the config file and the preset from the model's profile files, then the flags (the last word). Fills the profile-driven fields of a.
static void resolve_settings(args *a, const gguf *g, settings *st) {
    char err[2048];
    if (profile_resolve_default(g, a->preset, a->cfg, st, err, sizeof err)) die("%s", err);
    static const struct { int key; const char *flag; } flags[] = {{PK_TEMP, "--temp"}, {PK_TOP_K, "--top-k"}, {PK_TOP_P, "--top-p"}, {PK_MIN_P, "--min-p"},
        {PK_PRESENCE, "--presence-penalty"}, {PK_DRAFT_MAX, "--draft-max"}, {PK_CACHE_MIB, "--cache-mib"}, {PK_THINK, "--think"}};
    const double flag_value[PK_N_NUM] = {[PK_TEMP] = a->temp, [PK_TOP_K] = a->top_k, [PK_TOP_P] = a->top_p, [PK_MIN_P] = a->min_p, [PK_PRESENCE] = a->presence,
                                         [PK_DRAFT_MAX] = a->draft_max, [PK_CACHE_MIB] = (double)a->cache_mib, [PK_THINK] = a->think};
    for (size_t i = 0; i < sizeof flags / sizeof *flags; i++) {
        char src[64];
        snprintf(src, sizeof src, "flag %s", flags[i].flag);
        if (a->given & (1u << flags[i].key)) settings_set_num(st, flags[i].key, flag_value[flags[i].key], src);
    }
    a->temp = (float)st->v[PK_TEMP].num;
    a->top_k = (int)st->v[PK_TOP_K].num;
    a->top_p = (float)st->v[PK_TOP_P].num;
    a->min_p = (float)st->v[PK_MIN_P].num;
    a->presence = (float)st->v[PK_PRESENCE].num;
    a->draft_max = (int)st->v[PK_DRAFT_MAX].num;
    a->cache_mib = (size_t)st->v[PK_CACHE_MIB].num;
    a->think = st->v[PK_THINK].num != 0;
    if (a->draft_max > MODEL_MAX_DRAFT) die("--draft-max %d is above the limit of %d: verify batches are at most 63 rows (the current token plus up to 62 drafts); drafting more is not supported", a->draft_max, MODEL_MAX_DRAFT);
    if (shown_preset(a)) {
        fprintf(stderr, "sluice: preset %s, effective settings and where each comes from:\n", shown_preset(a));
        settings_print(st, stderr);
    }
}

static char *read_text(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) die_errno("open %s", path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = xmalloc((size_t)n + 1);
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) die_errno("read %s", path);
    fclose(f);
    buf[n] = 0;
    *len = (size_t)n;
    return buf;
}

static int *read_token_ids(const char *path, int *n) {
    FILE *f = fopen(path, "r");
    if (!f) die_errno("open %s", path);
    int cap = 1024, count = 0;
    int *ids = xmalloc((size_t)cap * sizeof(int));
    while (fscanf(f, "%d", &ids[count]) == 1) {
        if (++count == cap) {
            cap *= 2;
            ids = realloc(ids, (size_t)cap * sizeof(int));
            if (!ids) die("out of memory");
        }
    }
    fclose(f);
    *n = count;
    return ids;
}

typedef struct {
    model_timers t;
    expert_stats e;
    ple_stats ple; // the n-gram table reader (qwen4exp), zero otherwise
    double sampling, wall;
} snapshot;

static snapshot take_snapshot(const model *m, double sampling) {
    return (snapshot){model_get_timers(m), model_expert_stats(m), model_ple_stats(m), sampling, now_sec()};
}

typedef struct {
    governor g;
    model *m;
    double last;
    size_t applied, min_cache, max_cache; // the budget in force (gov_filter), and the limits
    size_t min_budget, max_rss; // max_rss: peak process memory, RSS plus cache pieces
    gov_return ret;
    unsigned long calls, ticks; // calls of mem_tick_fn, and the ones that read the system (at most every 0.25 s)
    double tick_s;              // time spent in those
    double call_s;              // time spent in the calls that returned at once (not 0.25 s since the last reading)
} mem_tick;

static size_t process_rss(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) die_errno("open /proc/self/statm");
    unsigned long long total, resident;
    if (fscanf(f, "%llu %llu", &total, &resident) != 2) die("cannot parse /proc/self/statm");
    fclose(f);
    return (size_t)resident * 4096;
}

// What the governor would allow the cache now (it reads the process and the system and updates its state; it sets nothing). rss_p and live_p: the reading.
static size_t mem_budget_now(mem_tick *t, double now, size_t extra_non_cache, gov_reading *rp, size_t *rss_p, size_t *live_p) {
    gov_reading r = {.now = now};
    const size_t rss = process_rss(), cache = model_cache_resident(t->m);
    // Cache pieces outside RSS (the round-7 malloc_shared pieces; none now: locked anonymous pieces are in RSS, like the
    // host build's) are added to it, and their frees count as returning.
    size_t live_bytes;
    uint64_t freed_bytes;
    model_cache_outside_rss(t->m, &live_bytes, &freed_bytes);
    static int jitter_mib = -1; // test hook SLUICE_TEST_GOV_JITTER_MIB=N (read once): the process memory moves by up to N MiB from reading to reading, as it does with the KV and the activations
    if (jitter_mib < 0) jitter_mib = getenv("SLUICE_TEST_GOV_JITTER_MIB") ? atoi(getenv("SLUICE_TEST_GOV_JITTER_MIB")) : 0;
    static unsigned n_read;
    r.non_cache = gov_non_cache(rss, live_bytes, cache) + extra_non_cache + (jitter_mib ? (size_t)((n_read++ * 37u) % (unsigned)jitter_mib) << 20 : 0);
    r.returning = gov_returning(&t->ret, now, freed_bytes);
    r.cache = cache;
    gov_read_system(&r);
    const size_t budget = gov_update(&t->g, &r);
    *rp = r;
    *rss_p = rss;
    *live_p = live_bytes;
    return budget;
}

static void mem_tick_fn(void *arg) {
    mem_tick *t = arg;
    if (model_cache_released(t->m)) return; // idle release: the governor does not grow (or shrink) a cache that is given back
    const double now = now_sec();
    t->calls++;
    if (now - t->last < 0.25) {
        t->call_s += now_sec() - now;
        return;
    }
    t->last = now;
    t->ticks++;
    gov_reading r;
    size_t rss, live_bytes;
    const size_t budget = mem_budget_now(t, now, 0, &r, &rss, &live_bytes);
    t->applied = gov_filter(t->applied, budget, t->min_cache, t->max_cache);
    model_set_cache_budget(t->m, t->applied);
    if (gov_log_on()) { // one line per tick (at most every 0.25 s), wall-clock stamped, for pressure runs
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        fprintf(stderr, "gov t=%ld.%03ld process_mib=%zu budget_mib=%zu shrinks=%d returning_mib=%zu avail_mib=%zu psi=%.2f\n", (long)ts.tv_sec,
                ts.tv_nsec / 1000000, (rss + live_bytes) >> 20, budget >> 20, t->g.shrinks, r.returning >> 20,
                r.mem_available == SIZE_MAX ? (size_t)0 : r.mem_available >> 20, r.psi_full_avg10);
    }
    if (budget < t->min_budget) t->min_budget = budget;
    if (rss + live_bytes > t->max_rss) t->max_rss = rss + live_bytes;
    t->tick_s += now_sec() - now;
}

static void print_stage_line(const char *name, double prompt, double gen, double prompt_total, double gen_total, int n_gen) {
    fprintf(stderr, "  %-14s %9.3f %5.1f%% %9.3f %5.1f%% %9.2f\n", name, prompt, prompt_total > 0 ? 100 * prompt / prompt_total : 0,
            gen, gen_total > 0 ? 100 * gen / gen_total : 0, n_gen ? 1000 * gen / n_gen : 0);
}

static void print_phase_io(const char *name, const expert_stats *from, const expert_stats *to) {
    const uint64_t h = to->hits - from->hits, n = h + to->misses - from->misses;
    fprintf(stderr, "%-11s hit rate %.1f%%, %.2f GiB read, %.2f s of I/O\n", name, n ? 100.0 * (double)h / (double)n : 0.0,
            (double)(to->bytes_read - from->bytes_read) / (1 << 30), to->io_seconds - from->io_seconds);
}

static void print_stats(const model *m, double t_start, double t_load, const snapshot *s0, const snapshot *s1, const snapshot *s2, int n_prompt, int n_gen) {
    const expert_stats s = s2->e;
    const double t_prompt = s1->wall - s0->wall, t_gen = s2->wall - s1->wall;
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    const uint64_t total = s.hits + s.misses;
    fprintf(stderr, "\nload        %.2f s\n", t_load);
    fprintf(stderr, "first token %.2f s after start\n", s1->wall - t_start);
    fprintf(stderr, "prompt      %d tokens in %.2f s (%.2f tok/s)\n", n_prompt, t_prompt, t_prompt > 0 ? n_prompt / t_prompt : 0);
    fprintf(stderr, "generation  %d tokens in %.2f s (%.2f tok/s)\n", n_gen, t_gen, t_gen > 0 ? n_gen / t_gen : 0);
    fprintf(stderr, "resident    %.2f GiB fixed tensors and state\n", (double)model_resident_bytes(m) / (1 << 30));
    fprintf(stderr, "cache       %.2f GiB of %.2f GiB used\n", (double)s.used_bytes / (1 << 30), (double)s.pool_bytes / (1 << 30));
    fprintf(stderr, "experts     hit rate %.1f%% (%llu hits, %llu misses, %llu evictions)\n",
            total ? 100.0 * (double)s.hits / (double)total : 0.0, (unsigned long long)s.hits, (unsigned long long)s.misses, (unsigned long long)s.evictions);
    fprintf(stderr, "nvme reads  %.2f GiB in %.2f s (%.2f GB/s)\n", (double)s.bytes_read / (1 << 30), s.io_seconds,
            s.io_seconds > 0 ? (double)s.bytes_read / s.io_seconds / 1e9 : 0);
    fprintf(stderr, "prefetch    %llu experts, %.2f GiB, %.2f s, %llu used, %.2f s waited\n", (unsigned long long)s.prefetched,
            (double)s.prefetch_bytes / (1 << 30), s.prefetch_seconds, (unsigned long long)s.prefetch_used, s.prefetch_wait_seconds);
    {   // the pools of the cache: a pool at its most holds every expert of its layers (the odd-sized layers do, E5.5)
        fprintf(stderr, "pools      ");
        for (int i = 0; i < model_n_pools(m); i++) {
            int sl, mx;
            model_pool_slots(m, i, &sl, &mx);
            fprintf(stderr, " %d: %d of %d slots%s, quota in %llu batches;", i, sl, mx, sl >= mx ? " (all)" : "", (unsigned long long)model_pool_quota_batches(m, i));
        }
        fputc('\n', stderr);
    }
    print_phase_io("prompt", &s0->e, &s1->e);
    print_phase_io("generation", &s1->e, &s2->e);

    const model_timers *a = &s0->t, *b = &s1->t, *c = &s2->t;
    fprintf(stderr, "  %-14s %9s %6s %9s %6s %9s\n", "stage", "prompt s", "", "gen s", "", "gen ms/tok");
#define STAGE(name, field) \
    do { \
        print_stage_line(name, b->field - a->field, c->field - b->field, t_prompt, t_gen, n_gen); \
        sum_p += b->field - a->field; \
        sum_g += c->field - b->field; \
    } while (0)
    double sum_p = 0, sum_g = 0;
    STAGE("embed", embed);
    STAGE("routing", routing);
    STAGE("experts", experts);
    STAGE("shared", shared);
    STAGE("deltanet", deltanet);
    STAGE("attention", attention);
    STAGE("lm_head", lm_head);
    STAGE("io", io);
    STAGE("gpu", gpu);
#undef STAGE
    sum_p += b->mtp - a->mtp;
    sum_g += c->mtp - b->mtp;
    const double samp_p = s1->sampling - s0->sampling, samp_g = s2->sampling - s1->sampling;
    print_stage_line("sampling", samp_p, samp_g, t_prompt, t_gen, n_gen);
    print_stage_line("other", t_prompt - sum_p - samp_p, t_gen - sum_g - samp_g, t_prompt, t_gen, n_gen);
    print_stage_line("mtp head", b->mtp - a->mtp, c->mtp - b->mtp, t_prompt, t_gen, n_gen);
    print_stage_line("(indexer)", b->idx - a->idx, c->idx - b->idx, t_prompt, t_gen, n_gen);
    print_stage_line("(n-gram reads)", b->ple - a->ple, c->ple - b->ple, t_prompt, t_gen, n_gen);
    print_stage_line("(gdn update)", b->deltanet_update - a->deltanet_update, c->deltanet_update - b->deltanet_update, t_prompt, t_gen, n_gen);
    print_stage_line("(attn scan)", b->attention_scan - a->attention_scan, c->attention_scan - b->attention_scan, t_prompt, t_gen, n_gen);
    print_stage_line("(pool wake)", b->pool_wake - a->pool_wake, c->pool_wake - b->pool_wake, t_prompt, t_gen, n_gen);
    print_stage_line("(pool wait)", b->pool_wait - a->pool_wait, c->pool_wait - b->pool_wait, t_prompt, t_gen, n_gen);
    if (s2->ple.rows) { // qwen4exp: the n-gram table, rows asked, distinct, from the cache, preads and bytes (4 KiB aligned) per phase
        const ple_stats *p0 = &s0->ple, *p1 = &s1->ple, *p2 = &s2->ple;
        fprintf(stderr, "n-gram      prompt %llu rows (%llu distinct, %llu cached), %llu reads, %.1f MiB; generation %llu rows (%llu distinct, %llu cached), %llu reads, %.2f MiB, %.1f reads and %.1f KiB per token\n",
                (unsigned long long)(p1->rows - p0->rows), (unsigned long long)(p1->unique - p0->unique), (unsigned long long)(p1->cache_hits - p0->cache_hits), (unsigned long long)(p1->reads - p0->reads), (double)(p1->bytes - p0->bytes) / (1 << 20),
                (unsigned long long)(p2->rows - p1->rows), (unsigned long long)(p2->unique - p1->unique), (unsigned long long)(p2->cache_hits - p1->cache_hits), (unsigned long long)(p2->reads - p1->reads), (double)(p2->bytes - p1->bytes) / (1 << 20),
                n_gen ? (double)(p2->reads - p1->reads) / n_gen : 0, n_gen ? (double)(p2->bytes - p1->bytes) / 1024.0 / n_gen : 0);
    }
    const double wall_p = b->pool_wall - a->pool_wall, wall_g = c->pool_wall - b->pool_wall;
    const int th = model_n_threads(m);
    fprintf(stderr, "pool        prompt %llu runs, workers busy %.1f%%; generation %llu runs, workers busy %.1f%%\n",
            (unsigned long long)(b->pool_runs - a->pool_runs), wall_p > 0 ? 100 * (b->pool_busy - a->pool_busy) / (wall_p * th) : 0,
            (unsigned long long)(c->pool_runs - b->pool_runs), wall_g > 0 ? 100 * (c->pool_busy - b->pool_busy) / (wall_g * th) : 0);
    fprintf(stderr, "peak rss    %.2f GiB\n", (double)ru.ru_maxrss / (1 << 20));
}

// Loads the model and, with --mem-target-gib, starts the memory governor. Shared by the one-shot run and -i.
static model *open_model(const args *a, const gguf *g, mem_tick *mt) {
    model_params mp = {.n_ctx = a->n_ctx, .n_ubatch = a->n_ubatch, .expert_cache_bytes = a->cache_mib << 20, .n_threads = a->n_threads, .mtp = a->draft_max > 0 || a->dump_mtp, .draft_max = a->draft_max, .gpu = a->gpu, .dump_attn = a->dump_attn != NULL,
                      .fixed_cache = a->mem_target_gib <= 0,
                      // --tui and -i: start with the idle floor (at least one layer's experts) and grow in the background (run_interactive begins the regrow)
                      .start_cache_bytes = a->interactive && a->gpu && a->grow_bg != 0 ? (a->idle_floor_mib ? a->idle_floor_mib << 20 : 1) : 0};
    model *m = model_load(a->model, g, &mp);
    *mt = (mem_tick){.m = m};
    if (a->mem_target_gib > 0) {
        size_t min_cache, max_cache;
        model_cache_limits(m, &min_cache, &max_cache);
        // never below the idle release's floor (--idle-floor-mib): the cache the user asked to keep is not shrunk by the governor either
        gov_init(&mt->g, (size_t)(a->mem_target_gib * (double)(1 << 30)), gov_min_cache(min_cache, a->idle_floor_mib << 20, max_cache), max_cache);
        if (gov_log_on()) fprintf(stderr, "gov target_mib=%zu min_mib=%zu max_mib=%zu\n", (size_t)(a->mem_target_gib * 1024), mt->g.min_cache >> 20, max_cache >> 20);
        if (a->gov_start_mib) gov_set_start(&mt->g, a->gov_start_mib << 20, now_sec());
        mt->min_budget = max_cache;
        mt->min_cache = gov_min_cache(min_cache, a->idle_floor_mib << 20, max_cache);
        mt->max_cache = max_cache;
        mem_tick_fn(mt);
        model_set_tick(m, mem_tick_fn, mt);
    }
    return m;
}

typedef struct {
    const args *a;
    const gguf *g;
} preset_ctx;

static int change_preset(void *ctx, const char *name, settings *out, char *err, size_t errsz) {
    const preset_ctx *p = ctx;
    settings probe;
    if (profile_resolve_default(p->g, name, p->a->cfg, &probe, err, errsz)) return -1; // an unknown preset is a message, not the end of the session
    settings_free(&probe);
    args b = *p->a;
    b.preset = name;
    resolve_settings(&b, p->g, out);
    return 0;
}

typedef struct {
    model *m;
    size_t floor_bytes;
    mem_tick *mt; // the governor, or NULL
} idle_ctx;

// After the idle time (no input, no turn running, so the GPU is idle): the expert cache is given back. The first key of the next input starts the regrow, which
// overlaps the typing; model_decode_rows waits for it before the prompt is processed.
static void idle_release_cb(void *arg) {
    idle_ctx *c = arg;
    const size_t back = model_release_cache(c->m, c->floor_bytes);
    if (gov_log_on() || idle_log_on()) fprintf(stderr, "idle: released %.0f MiB of the expert cache\n", back == (size_t)-1 ? 0.0 : (double)back / (1 << 20));
    if (idle_log_on()) { // E5.1's report of the released state (a /stats typed now would start the regrow: its first key is input)
        char rep[2048];
        model_mem_report(c->m, NULL, 0, rep, sizeof rep);
        fputs(rep, stderr);
    }
}

static void idle_regrow_cb(void *arg) {
    idle_ctx *c = arg;
    model_regrow_start(c->m); // the size comes from regrow_cap (the governor's budget) when there is a governor
}

// With the governor: what it allows at a regrow (given what the system has free), not blindly the size before the release; and when the regrow is complete the
// governor's no-pressure wait starts again (no immediate 1.05x jump). The size before the release is the governor's own (the limit it held when the cache was given
// back: ec_idle_release remembers the current limit).
static size_t gov_regrow_cap(void *arg) {
    idle_ctx *c = arg;
    gov_reading r;
    size_t rss, live;
    // test only: another process took this much while the session was idle (the governor's reading of the process memory grows by it, so its own room rule
    // gives the budget)
    static int extra_mib = -2; // read once
    if (extra_mib == -2) extra_mib = getenv("SLUICE_TEST_GOV_EXTRA_MIB") ? atoi(getenv("SLUICE_TEST_GOV_EXTRA_MIB")) : 0;
    return mem_budget_now(c->mt, now_sec(), (size_t)extra_mib << 20, &r, &rss, &live);
}

static void gov_regrow_done(void *arg) {
    idle_ctx *c = arg;
    const double now = now_sec();
    gov_restart_wait(&c->mt->g, now);
    if (idle_log_on()) fprintf(stderr, "idle: the governor's no-pressure wait restarted (last pressure %.0f s ago)\n", now - c->mt->g.last_pressure);
}

// Test hook SLUICE_TEST_DIE_AFTER_MS=N (read once): a thread calls die() N ms after the model is loaded, wherever the main thread is (the exit with the cache growing).
static void *die_after_main(void *arg) {
    usleep((useconds_t)(size_t)arg * 1000);
    die("test hook SLUICE_TEST_DIE_AFTER_MS");
    return NULL;
}

// The hot-list preload of an interactive run (E5.6): the list of profiles/<arch>.hotlist (SLUICE_TEST_HOTLIST=FILE for the tests) is loaded when the model is on the GPU and the setting
// allows it; the UI's idle loop then fills the cache's free slots a chunk at a time (term_bg_set), never during a turn. SLUICE_TEST_PRELOAD_SYNC makes the start wait until it is done
// (the tests look at the filled cache before the first prompt).
static int preload_bg_step(void *arg) {
    if (term_busy()) die("the hot-list preload ran during a turn"); // term.c calls it between turns only: a self-check
    return model_preload_step((model *)arg, 24);
}

static void setup_preload(const args *a, model *m) {
#ifndef SLUICE_SYCL
    (void)a; (void)m; // the GPU build's cache pieces are resident at once; a host cache would read the list at start for nothing
    return;
#endif
    if (!a->interactive || !a->gpu || a->preload_hot == 0) return;
    char path[4096], err[256], name[128];
    const char *test = getenv("SLUICE_TEST_HOTLIST");
    if (test && *test) snprintf(path, sizeof path, "%s", test);
    else {
        snprintf(name, sizeof name, "%s.hotlist", model_arch_name(m));
        if (profile_find_file(name, path, sizeof path)) {
            if (a->preload_hot == 1) fprintf(stderr, "warning: --preload-hot: no hot list %s next to the profiles\n", name);
            return;
        }
    }
    if (model_hot_list_load(m, path, err, sizeof err)) {
        fprintf(stderr, "warning: hot list ignored: %s\n", err);
        return;
    }
    model_preload_start(m);
    if (getenv("SLUICE_TEST_PRELOAD_SYNC")) {
        model_regrow_cache(m); // the cache at its size first (the start small's growth), then the whole list
        while (model_preload_step(m, 24)) {}
        return;
    }
    term_bg_set(preload_bg_step, m);
}

static int run_interactive(args *a, const gguf *g, tokenizer *tk, settings *st) {
    if (a->mem_target_gib > 0) a->cache_mib = (size_t)(a->mem_target_gib * 1024);
    if (!a->n_given) a->n_predict = INT_MAX; // a reply ends at a stop token, Ctrl-C or a full context
    // Ctrl-C and window resizes are for the main thread: blocked while the pool, reader and allocator threads are created, which inherit the mask.
    sigset_t sigs, old_sigs;
    sigemptyset(&sigs);
    sigaddset(&sigs, SIGINT);
    sigaddset(&sigs, SIGWINCH);
    pthread_sigmask(SIG_BLOCK, &sigs, &old_sigs);
    mem_tick mt;
    model *m = open_model(a, g, &mt);
    FILE *f_trace = NULL; // test hook SLUICE_TEST_TRACE_EXPERTS=FILE: the routed expert ids of the whole session (with SLUICE_TEST_TRACE_MARKS: one marker per decode)
    if (getenv("SLUICE_TEST_TRACE_EXPERTS")) {
        if (!(f_trace = fopen(getenv("SLUICE_TEST_TRACE_EXPERTS"), "wb"))) die_errno("open %s", getenv("SLUICE_TEST_TRACE_EXPERTS"));
        model_set_debug(m, NULL, f_trace);
    }
    if (getenv("SLUICE_TEST_DIE_AFTER_MS")) {
        pthread_t td;
        pthread_create(&td, NULL, die_after_main, (void *)(size_t)atoi(getenv("SLUICE_TEST_DIE_AFTER_MS")));
        pthread_detach(td);
    }
    pthread_sigmask(SIG_SETMASK, &old_sigs, NULL);
    const int nv = model_n_vocab(m);
    float *logits = xaligned((size_t)nv * 4);
    sampler_scored *sbuf = xmalloc((size_t)nv * sizeof *sbuf);
    sampler smp;
    sampler_init(&smp, a->temp, a->top_k, a->top_p, a->seed);
    sampler_set_min_p(&smp, a->min_p);
    sampler_set_presence(&smp, a->presence);
    idle_ctx ic = {.m = m, .floor_bytes = a->idle_floor_mib << 20, .mt = a->mem_target_gib > 0 ? &mt : NULL};
    const double idle_s = a->idle_release >= 0 ? a->idle_release : IDLE_RELEASE_DEFAULT_S;
    if (idle_s > 0) term_idle_set(idle_s, idle_release_cb, idle_regrow_cb, &ic);
    if (a->mem_target_gib > 0) model_set_regrow_hooks(m, gov_regrow_cap, gov_regrow_done, &ic);
    setup_preload(a, m);
    // The cache started small: its growth to the full size (or the governor's budget) runs in the background while the prompt is typed; the first forward waits for it.
    // (SLUICE_TEST_GROW_HOLD, read here once: the tests leave it small until the first key, like after an idle release.)
    if (model_cache_released(m) && !getenv("SLUICE_TEST_GROW_HOLD")) model_regrow_start(m);
    preset_ctx pc = {a, g};
    repl_cfg c = {.m = m, .tk = tk, .smp = &smp, .sbuf = sbuf, .logits = logits, .st = st, .preset = shown_preset(a), .system = a->system, .n_ctx = a->n_ctx, .n_ubatch = a->n_ubatch,
                  .n_predict = a->n_predict, .draft_max = a->draft_max, .cache_mib = a->cache_mib, .draft_p_min = a->draft_p_min, .draft_cost = a->draft_cost, .ignore_eos = a->ignore_eos, .stats = a->stats,
                  .status = !a->status_off, .set_preset = change_preset, .set_preset_ctx = &pc};
    if (a->tui) tui_run(&c, a->tui_mouse);
    else repl_run(&c);
    sampler_free(&smp);
    settings_free(st);
    free(sbuf);
    free(logits);
    model_free(m);
    if (f_trace) fclose(f_trace);
    tokenizer_free(tk);
    gguf_close((gguf *)g);
    return 0;
}

int main(int argc, char **argv) {
    args a = parse_args(argc, argv);
    // The config file: a parse error stops here, before anything else is opened. Its top level may name the model.
    profile *cfg_file = NULL;
    char *model_copy = NULL; // the config's model path, in a.model
    char cfg_used[4096], cfg_err[2048];
    if (!a.no_config) {
        const int rc = config_load(a.config_path, cfg_used, sizeof cfg_used, &cfg_file, cfg_err, sizeof cfg_err);
        if (rc < 0) die("%s", cfg_err);
        if (rc == 0) fprintf(stderr, "sluice: config %s\n", cfg_used);
    }
    cfgvals cv;
    memset(&cv, 0, sizeof cv);
    if (cfg_file) {
        config_effective(cfg_file, NULL, 0, &cv);
        if (!a.model && cv.v[CK_MODEL].set) a.model = model_copy = xstrdup(cv.v[CK_MODEL].str);
    }
    if (!a.model) usage();
    if (a.tui && tui_refuse()) return 1; // before the model file is opened

    double t0 = now_sec();
    gguf *first = gguf_open_first(a.model); // the metadata says which model this is, before its other files are chosen
    if (cfg_file) { // the [model NAME] sections apply once the GGUF says which model this is
        char names[3][512];
        const int n_names = profile_model_names(first, names);
        cfgvals_free(&cv);
        config_effective(cfg_file, (const char(*)[512])names, n_names, &cv);
        apply_config(&a, &cv);
        a.cfg = &cv;
    }
    const arch_desc *arch = NULL;
    if (a.ngram_table) {
        char why[256];
        arch = arch_from_gguf(first, why, sizeof why);
        if (arch && !arch->ngram_table) { // a config line meant for another model must not stop this one
            if (a.mgiven & (1u << CK_NGRAM_TABLE)) die("--ngram-table: the model %s has no n-gram table", a.model);
            fprintf(stderr, "sluice: ngram_table %s ignored: the model has no n-gram table\n", a.ngram_table);
            a.ngram_table = NULL;
        }
    }
    gguf_close(first);
    gguf *g = gguf_open_with(a.model, a.ngram_table);
    if (g->table) {
        fprintf(stderr, "sluice: n-gram table %s\n", g->table);
        if (arch && arch->n_tables && !ple_table_known(g->table, arch->tables, arch->n_tables))
            fprintf(stderr, "sluice: warning: the n-gram table %s is none of the supported tables (docs/models/supported-files.md): if it belongs to another model, the output is wrong\n", g->table);
    }
    if (a.n_threads < 0) a.n_threads = a.gpu && gpu_backend_present() ? GPU_DEFAULT_THREADS : CPU_DEFAULT_THREADS; // not given by -t or the config key `threads`: 4 only when the GPU backend decodes (not with --cpu, not in a CPU-only build)
    const int auto_gov = a.mem_target_gib < 0;
    if (auto_gov) a.mem_target_gib = auto_mem_target(&a, &cv);
    settings st;
    resolve_settings(&a, g, &st);
    if (!auto_gov && a.mem_target_gib > 0) { // an explicit target stays inside the cgroup it runs in: 75% of its limit, as the default target does
        const size_t cap = gov_cgroup_target_cap();
        if (cap != SIZE_MAX && a.mem_target_gib * (double)(1 << 30) > (double)cap) {
            fprintf(stderr, "warning: --mem-target-gib %g is above 75%% of this cgroup's memory limit (%.1f GiB of %.1f GiB): using %.1f GiB\n", a.mem_target_gib, (double)cap / (1 << 30),
                    (double)gov_cgroup_limit() / (1 << 30), (double)cap / (1 << 30));
            a.mem_target_gib = (double)cap / (1 << 30);
        }
    }
    if (auto_gov && a.mem_target_gib > 0) a.gov_start_mib = a.cache_mib; // the preset's size (8192): the default governor starts there and grows with the free memory
    tools_configure(a.tools_mode == 2 ? TOOLS_ASK : a.tools_mode == 3 || (a.tools_mode == 0 && a.tui) ? TOOLS_AUTO : TOOLS_OFF, a.tools_root, a.tools_max_calls);
    tokenizer *tk = tokenizer_create(g);
    tokenizer_add_render_list(tk, st.v[PK_RENDER_TOKENS].str); // control tokens the profile wants printed (Qwen4's <think> and <tool_call> tags)
    if (st.v[PK_STOP_TOKENS].str) {
        char *names = xstrdup(st.v[PK_STOP_TOKENS].str);
        for (char *save, *tok = strtok_r(names, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
            while (*tok == ' ') tok++;
            for (char *e = tok + strlen(tok); e > tok && e[-1] == ' ';) *--e = 0;
            if (*tok) tokenizer_add_stop(tk, tok);
        }
        free(names);
    }

    if (a.interactive) {
        const int rc = run_interactive(&a, g, tk, &st);
        profile_free(cfg_file);
        cfgvals_free(&cv);
        free(model_copy);
        return rc;
    }

    int *ids, n_ids;
    if (a.tokens_file) {
        ids = read_token_ids(a.tokens_file, &n_ids);
    } else {
        size_t len;
        char *text;
        if (a.prompt_file) text = read_text(a.prompt_file, &len);
        else { text = xstrdup(a.prompt); len = strlen(text); }
        if (a.chat) { // the same rendering as a turn of --tui (chat_render_prompt: the system turn with the effort line where the profile has one, the thinking switch)
            char cerr[256];
            char *w = chat_render_prompt(&st, NULL, NULL, 1, text, cerr, sizeof cerr);
            if (!w) die("--chat: %s", cerr);
            free(text);
            text = w;
            len = strlen(w);
        }
        ids = tokenizer_encode(tk, text, len, &n_ids);
        free(text);
    }

    if (a.dump_tokens) {
        FILE *f = fopen(a.dump_tokens, "w");
        if (!f) die_errno("open %s", a.dump_tokens);
        for (int i = 0; i < n_ids; i++) fprintf(f, "%d\n", ids[i]);
        fclose(f);
        return 0;
    }
    if (n_ids == 0) die("empty prompt");
    const int n_start = a.fill_context > n_ids ? a.fill_context : n_ids;
    if (n_start > a.n_ctx) die("prompt of %d tokens exceeds context %d", n_start, a.n_ctx);
    if (a.warm_tokens > a.n_ctx) die("--warm-tokens %d exceeds context %d", a.warm_tokens, a.n_ctx);

    if (a.mem_target_gib > 0) a.cache_mib = (size_t)(a.mem_target_gib * 1024);
    mem_tick mt;
    model *m = open_model(&a, g, &mt);
    double t_load = now_sec() - t0;

    const uint64_t identity = gguf_identity(g);
    char counts_default[4096];
    const char *counts_path = a.counts_path;
    if (!counts_path && a.prompt_cache_path) {
        snprintf(counts_default, sizeof counts_default, "%s.counts", a.prompt_cache_path);
        counts_path = counts_default;
    }
    size_t preloaded = 0;
    double t_preload = 0;
    if (counts_path) {
        // Only a hint, so a bad file costs speed, never a run.
        const char *err = model_counts_load(m, counts_path, identity);
        if (err) fprintf(stderr, "warning: ignoring expert counts %s: %s\n", counts_path, err);
        if (a.preload_mib) {
            const double tp = now_sec();
            preloaded = model_preload(m, a.preload_mib << 20);
            t_preload = now_sec() - tp;
        }
    }

    const int nv = model_n_vocab(m);
    float *logits = xaligned((size_t)nv * 4);
    sampler_scored *sbuf = xmalloc((size_t)nv * sizeof *sbuf);
    sampler smp;
    sampler_init(&smp, a.temp, a.top_k, a.top_p, a.seed);
    sampler_set_min_p(&smp, a.min_p);
    sampler_set_presence(&smp, a.presence);

    FILE *f_experts_warm = NULL; // test hook SLUICE_TEST_TRACE_WARM (E5.9): with --dump-experts, the warm-up decodes are in the dump too (tools/spec_pred.py replays the warm cache)
    if (a.warm_tokens > 0 && a.dump_experts && getenv("SLUICE_TEST_TRACE_WARM")) {
        if (!(f_experts_warm = fopen(a.dump_experts, "wb"))) die_errno("open %s", a.dump_experts);
        model_set_debug(m, NULL, f_experts_warm);
    }
    if (a.warm_tokens > 0) {
        const int n_warm_prompt = a.warm_tokens < n_ids ? a.warm_tokens : n_ids;
        for (int i = 0; i < n_warm_prompt; i += a.n_ubatch) {
            const int n = n_warm_prompt - i < a.n_ubatch ? n_warm_prompt - i : a.n_ubatch;
            model_decode(m, ids + i, n, logits);
        }
        sampler greedy;
        sampler_init(&greedy, 0, 0, 0, 1);
        for (int i = n_warm_prompt; i < a.warm_tokens; i++) {
            int tok = sampler_sample(&greedy, logits, nv, sbuf);
            model_decode(m, &tok, 1, logits);
        }
        model_reset(m);
    }

    FILE *f_logits = NULL, *f_layers = NULL, *f_experts = f_experts_warm;
    if (a.dump_logits && !(f_logits = fopen(a.dump_logits, "wb"))) die_errno("open %s", a.dump_logits);
    if (a.dump_layers && !(f_layers = fopen(a.dump_layers, "wb"))) die_errno("open %s", a.dump_layers);
    if (a.dump_experts && !f_experts && !(f_experts = fopen(a.dump_experts, "wb"))) die_errno("open %s", a.dump_experts);
    model_set_debug(m, f_layers, f_experts);
    FILE *f_attn = NULL;
    if (a.dump_attn && !(f_attn = fopen(a.dump_attn, "wb"))) die_errno("open %s", a.dump_attn);
    model_set_attn_dump(m, f_attn, a.dump_attn_from);

    prompt_cache *pc = NULL;
    if (a.prompt_cache_path) {
        pc = pc_create(m, (size_t)PROMPT_CACHE_BUDGET_MIB << 20, PROMPT_CACHE_INTERVAL);
        const char *err = pc_load(pc, a.prompt_cache_path, identity);
        if (err) die("prompt cache %s refused: %s. Delete it to start over", a.prompt_cache_path, err);
    }

    {
        char why[300];
        if (model_gpu_prompt_refusal(m, n_ids, why, sizeof why)) die("%s", why);
    }
    const snapshot s0 = take_snapshot(m, 0);
    int n_reused = 0;
    if (pc) {
        n_reused = pc_decode_prompt(pc, ids, n_ids, a.n_ubatch, logits);
    } else {
        for (int i = 0; i < n_ids; i += a.n_ubatch) {
            int n = n_ids - i < a.n_ubatch ? n_ids - i : a.n_ubatch;
            model_decode(m, ids + i, n, logits);
        }
    }
    if (a.fill_context) model_bench_fill_context(m, n_start);
    model_trim_scratch(m);
    const snapshot s1 = take_snapshot(m, 0);
    if (f_logits) fwrite(logits, 4, (size_t)nv, f_logits);

    double t_sampling = 0;
    int n_gen = 0;
    char piece[512];
    uint64_t n_drafted = 0, n_accepted = 0, n_rounds = 0;
    char *draft_stats_text = NULL;
    if (a.draft_max > 0) {
        const int D = model_h_width(m);
        const int n_max = a.draft_max;
        float *dlogits = xaligned((size_t)nv * 4);
        float *dh = xaligned((size_t)D * 4);
        float *rows = xaligned((size_t)(n_max + 2) * (size_t)D * 4);
        int *batch = xmalloc((size_t)(n_max + 1) * sizeof(int));
        draft_ctl *dc = draft_ctl_new(n_max, a.draft_cost);
        // Test switches (tests/test_q4_draft_tiny.sh): SLUICE_TEST_DRAFT_ORACLE=FILE (the greedy tokens of a run without drafting, one id a line) replaces a draft by the token that run
        // has there with the probability SLUICE_TEST_DRAFT_RATE (default 0.7, a fixed generator), so that drafts are accepted in part and the rollback of partly accepted batches is
        // exercised on a model whose head is random; SLUICE_TEST_DUMP_GEN=FILE writes the id of every emitted token. The verify rules below are not touched by either.
        int *oracle = NULL, n_oracle = 0;
        double oracle_rate = getenv("SLUICE_TEST_DRAFT_RATE") ? atof(getenv("SLUICE_TEST_DRAFT_RATE")) : 0.7;
        uint64_t oracle_rng = 88172645463325252ull;
        if (getenv("SLUICE_TEST_DRAFT_ORACLE")) {
            FILE *fo = fopen(getenv("SLUICE_TEST_DRAFT_ORACLE"), "r");
            if (!fo) die_errno("open %s", getenv("SLUICE_TEST_DRAFT_ORACLE"));
            oracle = xmalloc((size_t)(a.n_predict + 1) * sizeof(int));
            while (n_oracle < a.n_predict && fscanf(fo, "%d", &oracle[n_oracle]) == 1) n_oracle++;
            fclose(fo);
        }
        FILE *dump_gen = getenv("SLUICE_TEST_DUMP_GEN") ? fopen(getenv("SLUICE_TEST_DUMP_GEN"), "w") : NULL;
        int done = 0;
        double ts = now_sec();
        int tok = sampler_sample(&smp, logits, nv, sbuf);
        t_sampling += now_sec() - ts;
        while (!done) {
            // Same order as the no-draft loop below: the token is sampled for position n_past, and a full context stops before it is printed.
            if (n_gen >= a.n_predict) break;
            if (model_n_past(m) >= a.n_ctx) {
                fprintf(stderr, "\ncontext full at %d tokens: generation stopped\n", a.n_ctx);
                break;
            }
            if (!a.ignore_eos && tokenizer_is_eog(tk, tok)) break;
            if (!a.fill_context) {
                size_t w = tokenizer_decode(tk, tok, piece, sizeof piece);
                fwrite(piece, 1, w, stdout);
                fflush(stdout);
            }
            n_gen++;
            if (dump_gen) fprintf(dump_gen, "%d\n", tok);
            sampler_accept(&smp, tok); // the presence penalty sees what was emitted, never a rejected draft
            if (n_gen >= a.n_predict) break;

            // Draft from the head, starting at the token that is about to be decoded. The cost model says how deep (draft_ctl.h); --draft-max bounds it.
            const int cap = draft_ctl_begin(dc);
            int room = a.n_ctx - model_n_past(m) - 1, want = a.n_predict - n_gen - 1;
            int limit = cap < room ? cap : room;
            if (want < limit) limit = want;
            if (limit < 0) limit = 0;
            int n_draft = 0;
            batch[0] = tok;
            memcpy(dh, model_mtp_pending_h(m), (size_t)D * 4);
            while (n_draft < limit) {
                const double th = now_sec();
                model_mtp_step(m, batch[n_draft], dh, dlogits, dh);
                draft_ctl_head_time(dc, now_sec() - th);
                float top_p_value;
                int d = sampler_draft(dlogits, nv, &top_p_value);
                if (top_p_value < a.draft_p_min) break;
                if (oracle) {
                    const int at = n_gen - 1 + n_draft + 1; // the index of the token this draft stands for in the run without drafting
                    oracle_rng ^= oracle_rng << 13; oracle_rng ^= oracle_rng >> 7; oracle_rng ^= oracle_rng << 17;
                    if (at < n_oracle && (double)(oracle_rng >> 11) / 9007199254740992.0 < oracle_rate) { d = oracle[at]; top_p_value = (float)oracle_rate; }
                }
                const int sr = draft_ctl_step(dc, n_draft + 1, top_p_value);
                if (sr == DRAFT_DROP) break;
                batch[++n_draft] = d;
                if (sr == DRAFT_KEEP_STOP) break;
            }
            model_mtp_rewind(m);
            n_drafted += (uint64_t)n_draft;
            n_rounds++;

            // Verify. Rows are sampled in order, stopping at the first difference.
            const double tv = now_sec();
            model_decode_rows(m, batch, n_draft + 1, n_draft + 1, n_draft);
            const double t_verify = now_sec() - tv;
            const uint64_t acc_before = n_accepted;
            memcpy(rows, model_mtp_pending_h(m), (size_t)D * 4);
            int r = 0, next = 0;
            for (;; r++) {
                model_row_logits(m, r, logits);
                memcpy(rows + (size_t)(r + 1) * (size_t)D, model_row_h(m, r), (size_t)D * 4);
                if (f_logits) fwrite(logits, 4, (size_t)nv, f_logits);
                ts = now_sec();
                next = sampler_sample(&smp, logits, nv, sbuf);
                t_sampling += now_sec() - ts;
                if (r == n_draft || next != batch[r + 1]) break;
                n_accepted++;
                // An accepted draft is the next output.
                if (!a.ignore_eos && tokenizer_is_eog(tk, next)) { done = 1; }
                if (!done && !a.fill_context) {
                    size_t w = tokenizer_decode(tk, next, piece, sizeof piece);
                    fwrite(piece, 1, w, stdout);
                    fflush(stdout);
                }
                if (!done) { n_gen++; if (dump_gen) fprintf(dump_gen, "%d\n", next); sampler_accept(&smp, next); }
                if (done) break;
            }
            if (r < n_draft) model_rollback(m, n_draft - r);
            const double tc = now_sec();
            model_mtp_catchup(m, batch, rows, r + 1, rows + (size_t)(r + 1) * (size_t)D);
            draft_ctl_head_time(dc, (now_sec() - tc) / (double)(r + 1));
            draft_ctl_end(dc, n_draft, (int)(n_accepted - acc_before), t_verify);
            if (pc) pc_after_token(pc);
            tok = next;
        }
        if (a.stats) { char buf[2048]; draft_ctl_format(dc, buf, sizeof buf); draft_stats_text = xstrdup(buf); }
        draft_ctl_free(dc);
        if (dump_gen) fclose(dump_gen);
        free(oracle);
        free(dlogits);
        free(dh);
        free(rows);
        free(batch);
    }
    FILE *f_mtp = NULL;
    if (a.dump_mtp && !(f_mtp = fopen(a.dump_mtp, "wb"))) die_errno("open %s", a.dump_mtp);
    float *mtp_logits = NULL, *mtp_h = NULL;
    if (f_mtp) {
        mtp_logits = xaligned((size_t)nv * 4);
        mtp_h = xaligned((size_t)model_h_width(m) * 4);
    }
    // Test switch: SLUICE_TEST_FORCE_TOKENS=FILE (one id a line) continues with those tokens instead of the sampled ones, so that the logits of every position are
    // computed from the same inputs as a recorded run's (no drafting; the reference comparison of tests/test_q4_forward.sh).
    const char *force_path = getenv("SLUICE_TEST_FORCE_TOKENS");
    FILE *force = NULL;
    if (force_path && !(force = fopen(force_path, "r"))) die_errno("open %s", force_path);
    FILE *dump_gen_plain = a.draft_max == 0 && getenv("SLUICE_TEST_DUMP_GEN") ? fopen(getenv("SLUICE_TEST_DUMP_GEN"), "w") : NULL; // test only: the id of every emitted token
    for (; a.draft_max == 0 && n_gen < a.n_predict; n_gen++) {
        if (model_n_past(m) >= a.n_ctx) {
            fprintf(stderr, "\ncontext full at %d tokens: generation stopped\n", a.n_ctx);
            break;
        }
        const double ts = now_sec();
        int tok = sampler_sample(&smp, logits, nv, sbuf);
        t_sampling += now_sec() - ts;
        if (force && (fscanf(force, "%d", &tok) != 1 || tok < 0 || tok >= nv)) die("%s: no token id for generated token %d", force_path, n_gen);
        if (!a.ignore_eos && tokenizer_is_eog(tk, tok)) break;
        sampler_accept(&smp, tok);
        if (dump_gen_plain) fprintf(dump_gen_plain, "%d\n", tok);
        if (!a.fill_context) {
            size_t w = tokenizer_decode(tk, tok, piece, sizeof piece);
            fwrite(piece, 1, w, stdout);
            fflush(stdout);
        }
        if (f_mtp) {
            // Three draft steps from here, each logits then h, for the reference comparison.
            memcpy(mtp_h, model_mtp_pending_h(m), (size_t)model_h_width(m) * 4);
            int step_tok = tok;
            for (int step = 0; step < 3; step++) {
                model_mtp_step(m, step_tok, mtp_h, mtp_logits, mtp_h);
                fwrite(mtp_logits, 4, (size_t)nv, f_mtp);
                fwrite(mtp_h, 4, (size_t)model_h_width(m), f_mtp);
                step_tok = sampler_sample(&(sampler){.temp = 0}, mtp_logits, nv, sbuf);
            }
            model_mtp_rewind(m);
        }
        model_decode(m, &tok, 1, logits);
        if (pc) pc_after_token(pc);
        if (f_logits) fwrite(logits, 4, (size_t)nv, f_logits);
    }
    const snapshot s2 = take_snapshot(m, t_sampling);
    if (dump_gen_plain) fclose(dump_gen_plain);
    if (f_mtp) fclose(f_mtp);
    free(mtp_logits);
    free(mtp_h);
    if (!a.fill_context) putchar('\n');

    if (a.stats) {
        if (a.draft_max > 0)
            fprintf(stderr, "draft       %llu drafted, %llu accepted, %llu rounds (%.1f%% acceptance), %d head experts used\n", (unsigned long long)n_drafted,
                    (unsigned long long)n_accepted, (unsigned long long)n_rounds, n_drafted ? 100.0 * (double)n_accepted / (double)n_drafted : 0.0, model_mtp_experts_used(m));
        if (draft_stats_text) fputs(draft_stats_text, stderr);
        fprintf(stderr, "settings    context %d, batch %d, threads %d, %s\n", a.n_ctx, a.n_ubatch, a.n_threads, a.gpu ? "gpu" : "cpu");
        print_stats(m, t0, t_load, &s0, &s1, &s2, n_ids, n_gen);
        {
            char memr[2048];
            model_mem_report(m, pc ? "prompt-cache checkpoints" : NULL, pc ? pc_mem_bytes(pc) : 0, memr, sizeof memr);
            fputs(memr, stderr);
        }
        if (a.mem_target_gib > 0)
            fprintf(stderr, "governor    target %.1f GiB, cache now %.2f GiB, lowest %.2f GiB, %d shrinks, %d grows, highest process memory seen %.2f GiB\n",
                    a.mem_target_gib, (double)mt.g.budget / (1 << 30), (double)mt.min_budget / (1 << 30), mt.g.shrinks, mt.g.grows, (double)mt.max_rss / (1 << 30));
        if (a.mem_target_gib > 0)
            fprintf(stderr, "governor    %lu calls (%.1f ms in all), %lu ticks read the system (%.1f ms in all, %.2f ms each), %d resizes of the cache\n", mt.calls, 1000 * mt.call_s, mt.ticks, 1000 * mt.tick_s, mt.ticks ? 1000 * mt.tick_s / (double)mt.ticks : 0.0, model_cache_resizes(m));
        if (counts_path) fprintf(stderr, "preload     %.2f GiB in %.2f s\n", (double)preloaded / (1 << 30), t_preload);
    }
    if (counts_path) model_counts_save(m, counts_path, identity);
    if (pc) {
        pc_checkpoint(pc);
        const double ts = now_sec();
        const uint64_t written = pc_save(pc, a.prompt_cache_path, identity);
        if (a.stats) fprintf(stderr, "prompt cache reused %d of %d tokens, wrote %.2f GiB in %.2f s, %d checkpoints\n", n_reused, n_ids,
                             (double)written / (1 << 30), now_sec() - ts, pc_n_checkpoints(pc));
        pc_free(pc);
    }

    if (f_logits) fclose(f_logits);
    if (f_layers) fclose(f_layers);
    if (f_experts) fclose(f_experts);
    if (f_attn) fclose(f_attn);
    if (a.dump_kv) {
        FILE *f = fopen(a.dump_kv, "wb");
        if (!f) die_errno("open %s", a.dump_kv);
        model_dump_kv(m, f);
        fclose(f);
    }
    free(ids);
    sampler_free(&smp);
    settings_free(&st);
    free(sbuf);
    free(logits);
    model_free(m);
    tokenizer_free(tk);
    gguf_close(g);
    profile_free(cfg_file);
    cfgvals_free(&cv);
    free(model_copy);
    return 0;
}
