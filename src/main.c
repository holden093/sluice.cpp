#define _GNU_SOURCE
#include "arch.h"
#include "catalog.h"
#include "chat.h"
#include "cpu_check.h"
#include "draft_ctl.h"
#include "engine_open.h"
#include "gguf.h"
#include "governor.h"
#include "gpu.h"
#include "lora.h"
#include "mem_gov.h"
#include "mmproj.h"
#include "model.h"
#include "profile.h"
#include "prompt_cache.h"
#include "sampler.h"
#include "steer.h"
#include "tokenizer.h"
#include "util.h"

#include <limits.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

// About 66 MiB per checkpoint, so about 15 checkpoints.
#define PROMPT_CACHE_BUDGET_MIB 1024
#define PROMPT_CACHE_INTERVAL 128

typedef struct {
    const char *preset, *effort;
    int effort_given;
    const char *model, *prompt, *prompt_file, *tokens_file, *dump_tokens, *dump_logits, *dump_layers, *dump_experts, *prompt_cache_path, *counts_path, *dump_mtp, *dump_attn, *dump_kv;
    const char *ngram_table;
    const char *mmproj, *vision_device, *vision_cache_dir;
    const char **images;
    int n_images;
    const char *cpus;
    int cpu_list[POOL_MAX_CPUS], n_cpus, no_pin, no_pin_given;
    lora_spec *lora_specs;
    int n_lora_specs;
    int lora_from_cli;
    const char *draft_model;
    int draft_cost, draft_cost_given;
    int chat, n_predict, n_ctx, n_ubatch, n_threads, top_k, think, stats, ignore_eos, warm_tokens, fill_context, draft_max, dump_attn_from, gpu;
    int ctx_given, batch_given, threads_given, cpus_given, device_given, draft_model_given, ngram_table_given;
    int mmproj_given, vision_device_given, vision_cache_dir_given;
    size_t cache_mib, preload_mib;
    double mem_target_gib; // -1: not given (off for one-shot runs)
    int mem_target_given;
    size_t idle_floor_mib;
    int idle_floor_given;
    float temp, top_p, min_p, presence, draft_p_min;
    unsigned given; // bit PK_x: explicit CLI flag wins over every profile and config.json layer
    const char *config_path;
    int no_config;
    uint64_t seed;
    unsigned steer_given; // STEER_GIVEN_* bits
    const char *steer_path, *steer_mode, *steer_layers;
    float steer_scale;
} args;

static void usage(void) {
    fprintf(stderr,
        "sluice is an internal benchmark and test binary (not installed).\n"
        "For normal use, run the shipped programs: sluice-server, sluice-agent, sluice-cli, and sluice-download.\n"
        "\n"
        "usage: sluice -m MODEL|CATALOG_NAME (-p TEXT | -f FILE | --tokens FILE) [options]\n"
        "  --config FILE       read settings from FILE instead of ~/.config/sluice/config.json; --no-config ignores config.json\n"
        "                      (-m may be left out when config.json sets default_model)\n"
        "  --chat              wrap the prompt in the chat template\n"
        "  --cpu               decode on the CPU only (default: the integrated GPU, see --gpu)\n"
        "  --gpu               decode on the integrated GPU, the default; experts still stream from NVMe\n"
        "  -n N                tokens to generate (default 128)\n"
        "  -c N                context size (default 32768)\n"
        "  -b N                prompt batch size (default 2048)\n"
        "  -t N                threads (default: discovered P-cores on the GPU, 4 on Lunar Lake; all physical cores with --cpu or without a GPU backend)\n"
        "  --cpus LIST|all     CPUs for the worker pool (e.g. 0-3,6,8-9 or all physical cores; default: discovered P-cores first)\n"
        "  --no-pin            do not pin worker threads to specific CPUs\n"
        "  --cache-mib N       expert cache in MiB (default: the preset's, else the profile's 8192)\n"
        "  -P, --preset NAME   settings of a preset of the model's profile or config.json; flags below override the preset\n"
        "  --temp F            temperature, 0 for greedy (default: profile / config.json)\n"
        "  --top-k N           (default: profile / config.json)\n"
        "  --top-p F           (default: profile / config.json)\n"
        "  --min-p F           drop tokens below F times the best token's probability, 0 is off\n"
        "  --presence-penalty F  subtract F from the logit of each of the last 64 generated tokens, once per distinct token\n"
        "  --think on|off      with --chat: leave the thinking block open (on) or closed and empty (off)\n"
        "  --effort LEVEL      with --chat: reasoning effort level (or off)\n"
        "  --seed N            (default 1)\n"
        "  --ignore-eos        keep generating past end of turn, for benchmarks\n"
        "  --stats             print memory and per-stage timing to stderr\n"
        "  --draft-max N       draft up to N tokens per step with the MTP head (default: the profile, 0 = off; at most 62)\n"
        "  --draft-model FILE  companion GGUF file holding the MTP draft head\n"
        "  --draft-p-min F     stop a draft below this top probability (default 0, as in llama.cpp)\n"
        "  --draft-cost on|off use the cost model for draft depth (--draft-max is its upper bound; default off)\n"
        "  --dump-mtp FILE     for each generated token, write 3 draft steps of logits and h (raw F32)\n"
        "  --mem-target-gib F  keep the whole process near this size, shrinking the expert cache as needed (0 = off)\n"
        "  --idle-floor-mib N  lower bound for the expert cache under memory governor pressure\n"
        "  --ngram-table FILE  models with an n-gram table: read the table from FILE instead of the model's own part file\n"
        "  --mmproj FILE       vision projector GGUF file (enables --image)\n"
        "  --vision-device D   vision encoder device: auto, npu, or cpu (default auto)\n"
        "  --vision-cache-dir DIR  optional directory for cached compiled vision graphs\n"
        "  --image FILE        input image file to encode and prepend to prompt (repeatable)\n"
        "  --steer FILE        activation steering vector (GGUF control vector or raw SLVS f32)\n"
        "  --steer-scale F     steering strength (default 0: strict no-op)\n"
        "  --steer-mode M      add or project (default add)\n"
        "  --steer-layers A-B  0-indexed inclusive layer range (default: all layers in file)\n"
        "  --lora PATH[:SCALE] apply a GGUF LoRA adapter at run time (repeatable; default scale 1.0)\n"
        "  --prompt-cache FILE reuse the common prefix with the previous run, saved in FILE\n"
        "  --expert-counts FILE  remember expert use between runs (default FILE.counts beside --prompt-cache)\n"
        "  --preload-mib N     before the first decode, load this much of the most used experts\n"
        "  --warm-tokens N     before timing, decode N tokens and reset the state, keeping the expert cache warm\n"
        "  --bench-fill-context N  timing only: after the prompt, fill the KV cache to N cells with copies\n"
        "  --dump-tokens FILE  write prompt token ids, one per line, and exit\n"
        "  --tokens FILE       read prompt token ids, one per line, instead of text\n"
        "  --dump-logits FILE  write the logits of every decode step (raw F32)\n"
        "  --dump-layers FILE  write each layer's output (raw F32)\n"
        "  --dump-experts FILE write routed expert ids (raw I32)\n"
        "  --dump-attn FILE    write each attention scan's queries and results, for debugging\n"
        "  --dump-attn-from N  only scans at position N or later\n"
        "  --dump-kv FILE      write the attention layers' KV cells at the end of the run\n"
        "  --version           print the version and exit\n");
    exit(2);
}

static args parse_args(int argc, char **argv) {
    args a = {.mem_target_gib = -1, .n_predict = 128, .n_ctx = 32768, .n_ubatch = 2048, .n_threads = -1, .gpu = 1, .draft_p_min = 0.0f, .seed = 1};
    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
#define VAL() (i + 1 < argc ? argv[++i] : (usage(), (char *)NULL))
        if (!strcmp(s, "-m")) a.model = VAL();
        else if (!strcmp(s, "--config")) a.config_path = VAL();
        else if (!strcmp(s, "--no-config")) a.no_config = 1;
        else if (!strcmp(s, "-p")) a.prompt = VAL();
        else if (!strcmp(s, "-f")) a.prompt_file = VAL();
        else if (!strcmp(s, "--tokens")) a.tokens_file = VAL();
        else if (!strcmp(s, "--chat")) a.chat = 1;
        else if (!strcmp(s, "-n")) a.n_predict = atoi(VAL());
        else if (!strcmp(s, "-c")) { a.n_ctx = atoi(VAL()); a.ctx_given = 1; }
        else if (!strcmp(s, "-b")) { a.n_ubatch = atoi(VAL()); a.batch_given = 1; }
        else if (!strcmp(s, "-t")) { a.n_threads = atoi(VAL()); a.threads_given = 1; }
        else if (!strcmp(s, "--cpus")) { a.cpus = VAL(); a.cpus_given = 1; }
        else if (!strcmp(s, "--no-pin")) { a.no_pin = 1; a.no_pin_given = 1; }
        else if (!strcmp(s, "--cache-mib")) { a.cache_mib = (size_t)atoll(VAL()); a.given |= 1u << PK_CACHE_MIB; }
        else if (!strcmp(s, "--preset") || !strcmp(s, "-P")) a.preset = VAL();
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
        else if (!strcmp(s, "--effort")) {
            const char *v = VAL();
            if (!*v) die("--effort requires a non-empty level name");
            a.effort = v;
            a.effort_given = 1;
        }
        else if (!strcmp(s, "--seed")) a.seed = (uint64_t)atoll(VAL());
        else if (!strcmp(s, "--ignore-eos")) a.ignore_eos = 1;
        else if (!strcmp(s, "--stats")) a.stats = 1;
        else if (!strcmp(s, "--draft-max")) { a.draft_max = atoi(VAL()); a.given |= 1u << PK_DRAFT_MAX; }
        else if (!strcmp(s, "--draft-model")) { a.draft_model = VAL(); a.draft_model_given = 1; }
        else if (!strcmp(s, "--draft-p-min")) a.draft_p_min = (float)atof(VAL());
        else if (!strcmp(s, "--draft-cost")) {
            const char *v = VAL();
            if (!strcmp(v, "on")) a.draft_cost = 1; else if (!strcmp(v, "off")) a.draft_cost = 0; else die("--draft-cost takes on or off, not '%s'", v);
            a.draft_cost_given = 1;
        }
        else if (!strcmp(s, "--dump-mtp")) a.dump_mtp = VAL();
        else if (!strcmp(s, "--mem-target-gib")) { a.mem_target_gib = atof(VAL()); a.mem_target_given = 1; }
        else if (!strcmp(s, "--idle-floor-mib")) {
            const char *v = VAL();
            char *end;
            const long long mib = strtoll(v, &end, 10);
            if (end == v || *end || mib < 0 || mib > (1 << 30)) die("--idle-floor-mib wants a whole number of MiB, 0 to %d, not '%s'", 1 << 30, v);
            a.idle_floor_mib = (size_t)mib;
            a.idle_floor_given = 1;
        }
        else if (!strcmp(s, "--ngram-table")) { a.ngram_table = VAL(); a.ngram_table_given = 1; }
        else if (!strcmp(s, "--mmproj")) { a.mmproj = VAL(); a.mmproj_given = 1; }
        else if (!strcmp(s, "--vision-device")) {
            const char *v = VAL();
            if (strcmp(v, "auto") && strcmp(v, "npu") && strcmp(v, "cpu"))
                die("--vision-device takes auto, npu, or cpu, not '%s'", v);
            a.vision_device = v;
            a.vision_device_given = 1;
        }
        else if (!strcmp(s, "--vision-cache-dir")) { a.vision_cache_dir = VAL(); a.vision_cache_dir_given = 1; }
        else if (!strcmp(s, "--image")) {
            const char *v = VAL();
            const char **ni = realloc(a.images, (size_t)(a.n_images + 1) * sizeof *ni);
            if (!ni) die("out of memory");
            a.images = ni;
            a.images[a.n_images++] = v;
        }
        else if (!strcmp(s, "--steer")) { a.steer_path = VAL(); a.steer_given |= STEER_GIVEN_PATH; }
        else if (!strcmp(s, "--steer-scale")) {
            const char *v = VAL();
            char *end;
            const double sc = strtod(v, &end);
            if (end == v || *end || !(sc >= -100.0 && sc <= 100.0)) die("--steer-scale takes a number from -100 to 100, not '%s'", v);
            a.steer_scale = (float)sc;
            a.steer_given |= STEER_GIVEN_SCALE;
        }
        else if (!strcmp(s, "--steer-mode")) { a.steer_mode = VAL(); a.steer_given |= STEER_GIVEN_MODE; }
        else if (!strcmp(s, "--steer-layers")) { a.steer_layers = VAL(); a.steer_given |= STEER_GIVEN_LAYERS; }
        else if (!strcmp(s, "--lora")) {
            const char *v = VAL();
            lora_spec sp = {0};
            char lerr[512];
            if (lora_parse_spec(v, &sp, lerr, sizeof lerr) != 0) die("--lora: %s", lerr);
            lora_spec *nl = realloc(a.lora_specs, (size_t)(a.n_lora_specs + 1) * sizeof *nl);
            if (!nl) die("out of memory");
            a.lora_specs = nl;
            a.lora_specs[a.n_lora_specs++] = sp;
            a.lora_from_cli = 1;
        }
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
        else if (!strcmp(s, "--gpu")) { a.gpu = 1; a.device_given = 1; }
        else if (!strcmp(s, "--cpu")) { a.gpu = 0; a.device_given = 1; }
        else if (!strcmp(s, "--version")) { puts("sluice " SLUICE_VERSION); exit(0); }
        else usage();
#undef VAL
    }
    if (a.config_path && a.no_config) die("--config and --no-config exclude each other");
    if (!a.prompt && !a.prompt_file && !a.tokens_file) usage();
    if (a.fill_context && (a.dump_logits || a.dump_layers || a.dump_experts))
        die("--bench-fill-context makes results meaningless, so it cannot be used with --dump-*");
    if (a.prompt_cache_path && (a.warm_tokens || a.fill_context))
        die("--prompt-cache cannot be used with --warm-tokens or --bench-fill-context");
    if (a.preload_mib && !a.counts_path && !a.prompt_cache_path) die("--preload-mib needs --expert-counts or --prompt-cache");
    if (a.n_images > 0 && a.tokens_file) die("--image cannot be used with --tokens");
    if (a.n_images > 0 && a.fill_context) die("--image cannot be used with --bench-fill-context");
    if (a.n_images > 0 && a.prompt_cache_path) die("--image cannot be used with --prompt-cache");
    return a;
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
    ple_stats ple;
    double sampling, wall;
} snapshot;

static snapshot take_snapshot(const model *m, double sampling) {
    return (snapshot){model_get_timers(m), model_expert_stats(m), model_ple_stats(m), sampling, now_sec()};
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
    {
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
    print_stage_line("(n-gram wait)", b->ple_wait - a->ple_wait, c->ple_wait - b->ple_wait, t_prompt, t_gen, n_gen);
    print_stage_line("(gdn update)", b->deltanet_update - a->deltanet_update, c->deltanet_update - b->deltanet_update, t_prompt, t_gen, n_gen);
    print_stage_line("(attn scan)", b->attention_scan - a->attention_scan, c->attention_scan - b->attention_scan, t_prompt, t_gen, n_gen);
    print_stage_line("(pool wake)", b->pool_wake - a->pool_wake, c->pool_wake - b->pool_wake, t_prompt, t_gen, n_gen);
    print_stage_line("(pool wait)", b->pool_wait - a->pool_wait, c->pool_wait - b->pool_wait, t_prompt, t_gen, n_gen);
    if (s2->ple.rows) {
        const ple_stats *p0 = &s0->ple, *p1 = &s1->ple, *p2 = &s2->ple;
        fprintf(stderr, "n-gram      prompt %llu rows (%llu distinct, %llu cached), %llu reads, %.1f MiB; generation %llu rows (%llu distinct, %llu cached), %llu reads, %.2f MiB, %.1f reads and %.1f KiB per token\n",
                (unsigned long long)(p1->rows - p0->rows), (unsigned long long)(p1->unique - p0->unique), (unsigned long long)(p1->cache_hits - p0->cache_hits), (unsigned long long)(p1->reads - p0->reads), (double)(p1->bytes - p0->bytes) / (1 << 20),
                (unsigned long long)(p2->rows - p1->rows), (unsigned long long)(p2->unique - p1->unique), (unsigned long long)(p2->cache_hits - p1->cache_hits), (unsigned long long)(p2->reads - p1->reads), (double)(p2->bytes - p1->bytes) / (1 << 20),
                n_gen ? (double)(p2->reads - p1->reads) / n_gen : 0, n_gen ? (double)(p2->bytes - p1->bytes) / 1024.0 / n_gen : 0);
        fprintf(stderr, "n-gram      prompt read-ahead: %llu batches from the read-ahead, %llu dropped\n", (unsigned long long)(b->ple_ahead_used - a->ple_ahead_used),
                (unsigned long long)(b->ple_ahead_dropped - a->ple_ahead_dropped));
    }
    const double wall_p = b->pool_wall - a->pool_wall, wall_g = c->pool_wall - b->pool_wall;
    const int th = model_n_threads(m);
    fprintf(stderr, "pool        prompt %llu runs, workers busy %.1f%%; generation %llu runs, workers busy %.1f%%\n",
            (unsigned long long)(b->pool_runs - a->pool_runs), wall_p > 0 ? 100 * (b->pool_busy - a->pool_busy) / (wall_p * th) : 0,
            (unsigned long long)(c->pool_runs - b->pool_runs), wall_g > 0 ? 100 * (c->pool_busy - b->pool_busy) / (wall_g * th) : 0);
    fprintf(stderr, "peak rss    %.2f GiB\n", (double)ru.ru_maxrss / (1 << 20));
}

// test hook SLUICE_TEST_MODEL_PARAMS=FILE: every field of the parameters that the command line gives model_load (tests/test_cli_params.py).
static void test_write_params(const model_params *p) {
    const char *path = getenv("SLUICE_TEST_MODEL_PARAMS");
    if (!path) return;
    _Static_assert(sizeof(model_params) == 88, "a field of model_params changed: write it here and check it in tests/test_cli_params.py");
    FILE *f = fopen(path, "w");
    if (!f) die_errno("open %s", path);
    fprintf(f, "n_ctx %d\nn_ubatch %d\nexpert_cache_bytes %zu\nn_threads %d\nmtp %d\ndraft_max %d\ndraft_model %d\ngpu %d\ndump_attn %d\narch_override %d\nstart_cache_bytes %zu\nfixed_cache %d\ncpus_set %d\nn_cpus %d\nno_pin %d\n", p->n_ctx, p->n_ubatch,
            p->expert_cache_bytes, p->n_threads, p->mtp, p->draft_max, p->draft_model != NULL, p->gpu, p->dump_attn, p->arch_override != NULL, p->start_cache_bytes, p->fixed_cache, p->cpus != NULL, p->n_cpus, p->no_pin);
    fclose(f);
}

static void print_full(int reach, const char *why) {
    if (why[0]) fprintf(stderr, "\ngeneration stopped at %d tokens of context: %s\n", reach, why);
    else fprintf(stderr, "\ncontext full at %d tokens: generation stopped\n", reach);
}

static model *open_model(const args *a, const gguf *g, mem_gov *mt) {
    model_params mp = {.n_ctx = a->n_ctx, .n_ubatch = a->n_ubatch, .expert_cache_bytes = a->cache_mib << 20, .n_threads = a->n_threads,
                       .mtp = a->draft_max > 0 || a->dump_mtp, .draft_max = a->draft_max, .draft_model = a->draft_model, .gpu = a->gpu,
                       .dump_attn = a->dump_attn != NULL, .fixed_cache = a->mem_target_gib <= 0, .start_cache_bytes = 0,
                       .cpus = a->cpu_list, .n_cpus = a->n_cpus, .no_pin = a->no_pin};
    test_write_params(&mp);
    {
        char cbuf[512];
        pool_format_cpulist(a->cpu_list, a->n_cpus, cbuf, sizeof cbuf);
        fprintf(stderr, "sluice: cpus %s (%s)\n", cbuf, a->no_pin ? "unpinned" : "pinned");
    }
    model *m = model_load(a->model, g, &mp);
    if (a->steer_path && *a->steer_path) {
        int smode = STEER_ADD, l0 = -1, l1 = -1;
        if (steer_parse_mode(a->steer_mode ? a->steer_mode : "add", &smode) < 0)
            die("--steer-mode takes add or project, not '%s'", a->steer_mode ? a->steer_mode : "");
        if (a->steer_layers && *a->steer_layers && steer_parse_layers(a->steer_layers, &l0, &l1) < 0)
            die("--steer-layers takes A-B or A (0-indexed inclusive), not '%s'", a->steer_layers);
        char serr[512];
        if (model_set_steer(m, a->steer_path, a->steer_scale, smode, l0, l1, serr, sizeof serr) < 0)
            die("steering: %s", serr);
        fprintf(stderr, "sluice: steering %s (mode %s, scale %.4g%s%s)\n", a->steer_path, smode == STEER_PROJECT ? "project" : "add", (double)a->steer_scale,
                a->steer_layers && *a->steer_layers ? ", layers " : "", a->steer_layers && *a->steer_layers ? a->steer_layers : "");
    }
    if (a->n_lora_specs > 0) {
        char lerr[512];
        lora_set *ls = lora_load(g, a->lora_specs, a->n_lora_specs, lerr, sizeof lerr);
        if (!ls) die("%s", lerr);
        char lsum[256];
        lora_summary(ls, lsum, sizeof lsum);
        fprintf(stderr, "sluice: lora %s\n", lsum);
        model_set_lora(m, ls);
    }
    *mt = (mem_gov){.m = m};
    if (a->mem_target_gib > 0) mem_gov_start(mt, m, a->mem_target_gib, a->idle_floor_mib << 20, 0);
    return m;
}

int main(int argc, char **argv) {
    cpu_check("sluice", CPU_NEEDED);
    args a = parse_args(argc, argv);

    dl_catalog cat = {0};
    int has_cat = 0;
    char cfg_used[4096], cfg_err[2048];
    if (!a.no_config) {
        int is_explicit = 0;
        if (dl_config_resolve_path(a.config_path, cfg_used, sizeof cfg_used, &is_explicit, cfg_err, sizeof cfg_err) == 0) {
            if (dl_catalog_load(cfg_used, &cat, cfg_err, sizeof cfg_err) != 0) die("%s", cfg_err);
            has_cat = 1;
            fprintf(stderr, "sluice: config %s\n", cfg_used);
        } else if (is_explicit) {
            die("%s", cfg_err);
        }
    }

    const char *req_model = a.model;
    int from_default = 0;
    if (!req_model && has_cat && cat.default_model && *cat.default_model) {
        req_model = cat.default_model;
        from_default = 1;
    }
    if (!req_model) usage();

    const dl_entry *entry = NULL;
    char *model_copy = NULL;
    if (has_cat) {
        const dl_entry *by_name = dl_catalog_find(&cat, req_model);
        if (by_name && by_name->kind && !strcmp(by_name->kind, "model")) {
            char c0[4096], c1[4096], c2[4096];
            const char *hit = NULL;
            if (dl_resolve_entry_path(&cat, by_name, NULL, c0, sizeof c0) == 0 && access(c0, F_OK) == 0) {
                hit = c0;
            } else if (!by_name->path && by_name->model && by_name->filename) {
                snprintf(c1, sizeof c1, "models/%s/%s", by_name->model, by_name->filename);
                snprintf(c2, sizeof c2, "models/%s", by_name->filename);
                hit = access(c1, F_OK) == 0 ? c1 : (access(c2, F_OK) == 0 ? c2 : NULL);
            }
            if (!hit) die("catalog model '%s' was not found (download with: sluice-download %s)", req_model, req_model);
            model_copy = xstrdup(hit);
            a.model = model_copy;
            entry = by_name;
            fprintf(stderr, "note: resolved catalog model '%s' -> %s\n", req_model, model_copy);
        } else if (from_default && access(req_model, F_OK) != 0) {
            die("default_model '%s' in config.json was not found", req_model);
        } else if (access(req_model, F_OK) == 0) {
            a.model = req_model;
            entry = dl_catalog_find_by_path(&cat, req_model);
        } else {
            a.model = req_model;
        }
    } else {
        a.model = req_model;
    }

    const dl_server_cfg *srv = has_cat ? &cat.server : NULL;
    const dl_settings *es = entry ? &entry->settings : NULL;
    if (!a.ctx_given && es && es->has_ctx_size) a.n_ctx = es->ctx_size;
    if (!a.batch_given && es && es->has_batch_size) a.n_ubatch = es->batch_size;
    if (!a.threads_given) {
        if (es && es->has_threads) a.n_threads = es->threads;
        else if (srv && srv->has_threads) a.n_threads = srv->threads;
    }
    if (!a.device_given) {
        if (es && es->has_device && es->device) a.gpu = !strcmp(es->device, "gpu");
        else if (srv && srv->device) a.gpu = !strcmp(srv->device, "gpu");
    }
    if (!a.cpus_given) {
        if (es && es->has_cpus && es->cpus) a.cpus = es->cpus;
        else if (srv && srv->cpus) a.cpus = srv->cpus;
    }
    if (!a.no_pin_given) {
        if (es && es->has_no_pin) a.no_pin = es->no_pin;
        else if (srv && srv->has_no_pin) a.no_pin = srv->no_pin;
    }
    if (!a.draft_model_given && es && es->has_draft_model) a.draft_model = es->draft_model;
    if (!a.draft_cost_given && es && es->has_draft_cost) a.draft_cost = es->draft_cost != 0.0;
    if (!a.ngram_table_given && es && es->has_ngram_table) a.ngram_table = es->ngram_table;
    if (!a.mmproj_given && es && es->has_mmproj) a.mmproj = es->mmproj;
    if (!a.vision_device_given && es && es->has_vision_device) a.vision_device = es->vision_device;
    if (!a.vision_cache_dir_given && es && es->has_vision_cache_dir) a.vision_cache_dir = es->vision_cache_dir;
    if (a.n_images > 0 && (!a.mmproj || !*a.mmproj))
        die("--image requires --mmproj FILE (or mmproj in config.json)");
    if (!a.mem_target_given) {
        if (es && es->has_mem_target_gib) a.mem_target_gib = es->mem_target_gib;
        else if (srv && srv->has_mem_target_gib) a.mem_target_gib = srv->mem_target_gib;
    }
    if (!a.idle_floor_given) {
        if (es && es->has_idle_floor_mib) a.idle_floor_mib = (size_t)es->idle_floor_mib;
        else if (srv && srv->has_idle_floor_mib) a.idle_floor_mib = (size_t)srv->idle_floor_mib;
    }
    if (!(a.steer_given & STEER_GIVEN_PATH) && es && es->has_steer) a.steer_path = es->steer;
    if (!(a.steer_given & STEER_GIVEN_SCALE) && es && es->has_steer_scale) a.steer_scale = (float)es->steer_scale;
    if (!(a.steer_given & STEER_GIVEN_MODE) && es && es->has_steer_mode) a.steer_mode = es->steer_mode;
    if (!(a.steer_given & STEER_GIVEN_LAYERS) && es && es->has_steer_layers) a.steer_layers = es->steer_layers;
    if (!a.lora_from_cli && es && es->has_lora && es->nlora > 0) {
        a.lora_specs = xcalloc(es->nlora, sizeof *a.lora_specs);
        a.n_lora_specs = (int)es->nlora;
        for (size_t i = 0; i < es->nlora; i++) {
            char lerr[512];
            if (lora_parse_spec(es->lora[i], &a.lora_specs[i], lerr, sizeof lerr) != 0)
                die("config.json lora: %s", lerr);
        }
    }

    double t0 = now_sec();
    mmproj *mp_vis = NULL;
    char mmproj_exp[4096], vcache_exp[4096];
    if (a.mmproj && *a.mmproj && (a.n_images > 0 || a.mmproj_given)) {
        const char *mm_path = a.mmproj;
        if (dl_expand_tilde(mm_path, mmproj_exp, sizeof mmproj_exp) == 0) mm_path = mmproj_exp;
        const char *vd = a.vision_device ? a.vision_device : "auto";
        const char *vc = a.vision_cache_dir;
        if (vc && dl_expand_tilde(vc, vcache_exp, sizeof vcache_exp) == 0) vc = vcache_exp;
        mmproj_opts mopts = mmproj_opts_default();
        if (!strcmp(vd, "auto")) mopts.device = MMPROJ_DEV_AUTO;
        else if (!strcmp(vd, "npu")) mopts.device = MMPROJ_DEV_NPU;
        else mopts.device = MMPROJ_DEV_CPU;
        mopts.cache_dir = vc;
        // CRITICAL: initialize Level Zero for NPU BEFORE SYCL probes/creates GPU context.
        if (mopts.device != MMPROJ_DEV_CPU) mmproj_npu_preinit();
        char merr[512];
        mp_vis = mmproj_load(mm_path, &mopts, merr, sizeof merr);
        if (!mp_vis) die("mmproj %s: %s", mm_path, merr);
        mmproj_set_log(mp_vis, stderr);
        fprintf(stderr, "sluice: mmproj %s (device %s)\n", mm_path, mmproj_device_name(mp_vis));
    }
    gguf *first = gguf_open_first(a.model);
    gguf *g = engine_open_gguf(first, a.model, &a.ngram_table, a.ngram_table_given);
    {
        char cpu_err[256];
        if (engine_resolve_cpus(a.cpus, a.gpu && gpu_backend_present(), a.n_threads, a.cpu_list, POOL_MAX_CPUS, &a.n_cpus, cpu_err, sizeof cpu_err))
            die("--cpus: %s", cpu_err);
        a.n_threads = a.n_cpus;
    }
    const int auto_gov = a.mem_target_gib < 0;
    if (auto_gov) a.mem_target_gib = 0;
    else if (a.mem_target_gib > 0) a.mem_target_gib = mem_gov_cap_target(a.mem_target_gib);

    engine_open_opts oo = {
        .preset = a.preset,
        .given = a.given,
        .flag = {
            [PK_TEMP] = a.temp, [PK_TOP_K] = a.top_k, [PK_TOP_P] = a.top_p, [PK_MIN_P] = a.min_p,
            [PK_PRESENCE] = a.presence, [PK_DRAFT_MAX] = a.draft_max, [PK_CACHE_MIB] = (double)a.cache_mib, [PK_THINK] = a.think,
        },
        .effort = a.effort,
        .effort_given = a.effort_given,
    };
    settings st;
    const char *resolved_preset = NULL;
    char serr[2048];
    if (engine_resolve_settings(g, entry, &oo, a.preset, &st, &resolved_preset, serr, sizeof serr))
        die("%s", serr);

    a.temp = (float)st.v[PK_TEMP].num;
    a.top_k = (int)st.v[PK_TOP_K].num;
    a.top_p = (float)st.v[PK_TOP_P].num;
    a.min_p = (float)st.v[PK_MIN_P].num;
    a.presence = (float)st.v[PK_PRESENCE].num;
    a.draft_max = (int)st.v[PK_DRAFT_MAX].num;
    if (a.draft_max > 0 && !(a.given & (1u << PK_DRAFT_MAX)) && !a.draft_model && !model_file_can_draft(g)) {
        fprintf(stderr, "note: this model file has no MTP head: running without drafting\n");
        a.draft_max = 0;
    }
    if (a.n_images > 0 && a.draft_max > 0) {
        fprintf(stderr, "note: disabling MTP drafting for multimodal --image prompt\n");
        a.draft_max = 0;
    }
    a.cache_mib = (size_t)st.v[PK_CACHE_MIB].num;
    a.think = st.v[PK_THINK].num != 0;
    if (a.draft_max > MODEL_MAX_DRAFT)
        die("--draft-max %d is above the limit of %d: verify batches are at most 63 rows (the current token plus up to 62 drafts); drafting more is not supported", a.draft_max, MODEL_MAX_DRAFT);
    if (resolved_preset) {
        fprintf(stderr, "sluice: preset %s, effective settings and where each comes from:\n", resolved_preset);
        settings_print(&st, stderr);
    }

    tokenizer *tk = engine_tokenizer_new(g, &st);

    int *ids = NULL, n_ids = 0;
    int *mrope_pos3 = NULL;
    mmproj_img_emb *img_embs = NULL;
    int *img_owner = NULL;      // per token in ids: -1 for text, else index into img_embs
    int img_pad_tok = -1;
    if (a.tokens_file) {
        ids = read_token_ids(a.tokens_file, &n_ids);
    } else {
        size_t len;
        char *text;
        if (a.prompt_file) text = read_text(a.prompt_file, &len);
        else { text = xstrdup(a.prompt); len = strlen(text); }
        if (a.n_images > 0) {
            const char *vs = st.v[PK_VISION_START].str;
            const char *ve = st.v[PK_VISION_END].str;
            const char *ip = st.v[PK_IMAGE_PAD].str;
            if (!vs || !ve || !ip)
                die("model profile has no chat.vision_start / chat.vision_end / chat.image_pad keys");
            const int tv = tokenizer_lookup(tk, vs), te = tokenizer_lookup(tk, ve);
            img_pad_tok = tokenizer_lookup(tk, ip);
            if (tv < 0 || te < 0 || img_pad_tok < 0)
                die("tokenizer is missing vision special tokens (%s=%d, %s=%d, %s=%d)", vs, tv, ve, te, ip, img_pad_tok);
            size_t ph_one = strlen(vs) + strlen(ip) + strlen(ve);
            size_t ph_len = ph_one * (size_t)a.n_images;
            char *pref = xmalloc(ph_len + len + 1);
            size_t off = 0;
            for (int k = 0; k < a.n_images; k++) {
                memcpy(pref + off, vs, strlen(vs)); off += strlen(vs);
                memcpy(pref + off, ip, strlen(ip)); off += strlen(ip);
                memcpy(pref + off, ve, strlen(ve)); off += strlen(ve);
            }
            memcpy(pref + off, text, len + 1);
            free(text);
            text = pref;
            len = off + len;
        }
        if (a.chat) {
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

    if (a.n_images > 0) {
        if (!mp_vis) die("internal: mmproj not loaded");
        img_embs = xcalloc((size_t)a.n_images, sizeof *img_embs);
        for (int k = 0; k < a.n_images; k++) {
            char merr[512];
            if (mmproj_encode_file(mp_vis, a.images[k], &img_embs[k], merr, sizeof merr) != 0)
                die("encode image %s: %s", a.images[k], merr);
            fprintf(stderr, "sluice: image[%d] %s: grid=%dx%d tokens=%d embd=%d dev=%s (pre=%.1fms enc=%.1fms merge=%.1fms total=%.1fms)\n",
                    k, a.images[k], img_embs[k].grid_h, img_embs[k].grid_w, img_embs[k].n_tokens,
                    img_embs[k].n_embd, img_embs[k].dev_used, img_embs[k].preproc_ms,
                    img_embs[k].encode_ms, img_embs[k].merge_ms,
                    img_embs[k].preproc_ms + img_embs[k].encode_ms + img_embs[k].merge_ms);
        }
        int total_n = 0, seen_img = 0;
        for (int i = 0; i < n_ids; i++) {
            if (ids[i] == img_pad_tok) {
                if (seen_img >= a.n_images) die("prompt has more image placeholders than --image arguments");
                total_n += img_embs[seen_img++].n_tokens;
            } else {
                total_n++;
            }
        }
        if (seen_img != a.n_images)
            die("expected %d image placeholder token(s) (id %d), found %d", a.n_images, img_pad_tok, seen_img);
        int *exp_ids = xmalloc((size_t)total_n * sizeof(int));
        mrope_pos3 = xmalloc((size_t)total_n * 3 * sizeof(int));
        img_owner = xmalloc((size_t)total_n * sizeof(int));
        int w = 0, rp = 0, cur_img = 0;
        for (int i = 0; i < n_ids; i++) {
            if (ids[i] == img_pad_tok) {
                const mmproj_img_emb *e = &img_embs[cur_img];
                for (int r = 0; r < e->grid_h; r++) {
                    for (int c = 0; c < e->grid_w; c++) {
                        exp_ids[w] = img_pad_tok;
                        mrope_pos3[(size_t)w * 3 + 0] = rp;
                        mrope_pos3[(size_t)w * 3 + 1] = rp + r;
                        mrope_pos3[(size_t)w * 3 + 2] = rp + c;
                        img_owner[w] = cur_img;
                        w++;
                    }
                }
                rp += e->grid_h > e->grid_w ? e->grid_h : e->grid_w;
                cur_img++;
            } else {
                exp_ids[w] = ids[i];
                mrope_pos3[(size_t)w * 3 + 0] = rp;
                mrope_pos3[(size_t)w * 3 + 1] = rp;
                mrope_pos3[(size_t)w * 3 + 2] = rp;
                img_owner[w] = -1;
                w++;
                rp++;
            }
        }
        free(ids);
        ids = exp_ids;
        n_ids = total_n;
    }

    if (a.dump_tokens) {
        FILE *f = fopen(a.dump_tokens, "w");
        if (!f) die_errno("open %s", a.dump_tokens);
        for (int i = 0; i < n_ids; i++) fprintf(f, "%d\n", ids[i]);
        fclose(f);
        free(ids);
        free(mrope_pos3);
        free(img_owner);
        if (img_embs) {
            for (int k = 0; k < a.n_images; k++) mmproj_img_emb_free(&img_embs[k]);
            free(img_embs);
        }
        mmproj_free(mp_vis);
        free(a.images);
        tokenizer_free(tk);
        settings_free(&st);
        gguf_close(g);
        if (has_cat) dl_catalog_free(&cat);
        free(model_copy);
        lora_free_specs(a.lora_specs, a.n_lora_specs);
        return 0;
    }
    if (n_ids == 0) die("empty prompt");
    const int n_start = a.fill_context > n_ids ? a.fill_context : n_ids;
    if (n_start > a.n_ctx) die("prompt of %d tokens exceeds context %d", n_start, a.n_ctx);
    if (a.warm_tokens > a.n_ctx) die("--warm-tokens %d exceeds context %d", a.warm_tokens, a.n_ctx);

    if (a.mem_target_gib > 0) a.cache_mib = (size_t)(a.mem_target_gib * 1024);
    mem_gov mt;
    model *m = open_model(&a, g, &mt);
    double t_load = now_sec() - t0;

    const uint64_t identity = lora_identity_mix(gguf_identity(g), model_lora(m));
    char counts_default[4096];
    const char *counts_path = a.counts_path;
    if (!counts_path && a.prompt_cache_path) {
        snprintf(counts_default, sizeof counts_default, "%s.counts", a.prompt_cache_path);
        counts_path = counts_default;
    }
    size_t preloaded = 0;
    double t_preload = 0;
    if (counts_path) {
        const char *err = model_counts_load(m, counts_path, identity);
        if (err) fprintf(stderr, "warning: ignoring expert counts %s: %s\n", counts_path, err);
        if (a.preload_mib) {
            const double tp = now_sec();
            preloaded = model_preload(m, a.preload_mib << 20);
            t_preload = now_sec() - tp;
        }
    }

    char reach_why[300];
    const int reach = model_context_reach(m, reach_why, sizeof reach_why);
    if (a.warm_tokens > 0 && reach_why[0] && a.warm_tokens > reach) die("--warm-tokens %d: %s", a.warm_tokens, reach_why);

    const int nv = model_n_vocab(m);
    float *logits = xaligned((size_t)nv * 4);
    sampler_scored *sbuf = xmalloc((size_t)nv * sizeof *sbuf);
    sampler smp;
    sampler_init(&smp, a.temp, a.top_k, a.top_p, a.seed);
    sampler_set_min_p(&smp, a.min_p);
    sampler_set_presence(&smp, a.presence);

    FILE *f_experts_warm = NULL;
    if (a.warm_tokens > 0 && a.dump_experts && getenv("SLUICE_TEST_TRACE_WARM")) {
        if (!(f_experts_warm = fopen(a.dump_experts, "wb"))) die_errno("open %s", a.dump_experts);
        model_set_debug(m, NULL, f_experts_warm);
    }
    if (a.warm_tokens > 0) {
        const int n_warm_prompt = a.warm_tokens < n_ids ? a.warm_tokens : n_ids;
        for (int i = 0; i < n_warm_prompt; i += a.n_ubatch) {
            const int n = n_warm_prompt - i < a.n_ubatch ? n_warm_prompt - i : a.n_ubatch;
            const int left = n_warm_prompt - i - n;
            if (left > 0) model_decode_hint(m, ids + i + n, left < a.n_ubatch ? left : a.n_ubatch);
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
        const char *iv = getenv("SLUICE_TEST_PCACHE_INTERVAL");
        pc = pc_create(m, (size_t)PROMPT_CACHE_BUDGET_MIB << 20, iv && atoi(iv) > 0 ? atoi(iv) : PROMPT_CACHE_INTERVAL);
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
    } else if (a.n_images > 0) {
        for (int k = 0; k < a.n_images; k++) {
            if (img_embs[k].n_embd != model_n_embd(m))
                die("mmproj image[%d] embedding dim %d does not match model n_embd %d",
                    k, img_embs[k].n_embd, model_n_embd(m));
        }
        int *img_imported = xcalloc((size_t)a.n_images, sizeof(int));
        int *img_row_pos = xcalloc((size_t)a.n_images, sizeof(int));
        for (int i = 0; i < n_ids; ) {
            int max_n = n_ids - i < a.n_ubatch ? n_ids - i : a.n_ubatch;
            int active_img = -1;
            int n = 0;
            for (; n < max_n; n++) {
                int own = img_owner[i + n];
                if (own >= 0) {
                    if (active_img < 0) active_img = own;
                    else if (own != active_img) break;
                }
            }
            const int is_last = (i + n == n_ids);
            if (active_img >= 0) {
                mmproj_img_emb *e = &img_embs[active_img];
                if (!img_imported[active_img] && a.gpu && e->is_mmap && e->mmap_bytes > 0) {
                    img_imported[active_img] = model_gpu_import_region(m, e->data, e->mmap_bytes);
                    fprintf(stderr, "sluice: vision zero-copy GPU import image[%d] %s (%.2f MiB, mmap=%d)\n",
                            active_img, img_imported[active_img] ? "active" : "skipped",
                            (double)e->mmap_bytes / (1024.0 * 1024.0), e->is_mmap);
                }
                model_ext_emb ext = {
                    .data = e->data,
                    .mmap_bytes = e->mmap_bytes,
                    .is_mmap = e->is_mmap,
                    .n_rows = e->n_tokens,
                    .row_offset = img_row_pos[active_img],
                    .img_tok = img_pad_tok,
                };
                int count_in_batch = 0;
                for (int t = 0; t < n; t++) if (img_owner[i + t] == active_img) count_in_batch++;
                model_decode_rows_emb(m, ids + i, &ext, mrope_pos3 + (size_t)i * 3, n, 1, 0);
                img_row_pos[active_img] += count_in_batch;
                if (img_row_pos[active_img] == e->n_tokens) {
                    // Release GPU import strictly BEFORE munmap in mmproj_img_emb_free().
                    if (img_imported[active_img]) {
                        model_gpu_release_region(m, e->data);
                        img_imported[active_img] = 0;
                    }
                    mmproj_img_emb_free(e);
                }
            } else {
                model_decode_rows_emb(m, ids + i, NULL, mrope_pos3 + (size_t)i * 3, n, 1, 0);
            }
            if (is_last) model_row_logits(m, 0, logits);
            i += n;
        }
        for (int k = 0; k < a.n_images; k++) {
            if (img_imported[k]) model_gpu_release_region(m, img_embs[k].data);
            mmproj_img_emb_free(&img_embs[k]);
        }
        free(img_imported);
        free(img_row_pos);
        free(img_embs);
        img_embs = NULL;
    } else {
        for (int i = 0; i < n_ids; i += a.n_ubatch) {
            int n = n_ids - i < a.n_ubatch ? n_ids - i : a.n_ubatch;
            const int left = n_ids - i - n;
            if (left > 0) model_decode_hint(m, ids + i + n, left < a.n_ubatch ? left : a.n_ubatch);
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
            if (n_gen >= a.n_predict) break;
            if (model_n_past(m) >= reach) {
                print_full(reach, reach_why);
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
            sampler_accept(&smp, tok);
            if (n_gen >= a.n_predict) break;

            const int cap = draft_ctl_begin(dc);
            int room = reach - model_n_past(m) - 1, want = a.n_predict - n_gen - 1;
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
                    const int at = n_gen - 1 + n_draft + 1;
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
    const char *force_path = getenv("SLUICE_TEST_FORCE_TOKENS");
    FILE *force = NULL;
    if (force_path && !(force = fopen(force_path, "r"))) die_errno("open %s", force_path);
    FILE *dump_gen_plain = a.draft_max == 0 && getenv("SLUICE_TEST_DUMP_GEN") ? fopen(getenv("SLUICE_TEST_DUMP_GEN"), "w") : NULL;
    for (; a.draft_max == 0 && n_gen < a.n_predict; n_gen++) {
        if (model_n_past(m) >= reach) {
            print_full(reach, reach_why);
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
    if (force) fclose(force);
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

    free(draft_stats_text);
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
    free(mrope_pos3);
    free(img_owner);
    if (img_embs) {
        for (int k = 0; k < a.n_images; k++) mmproj_img_emb_free(&img_embs[k]);
        free(img_embs);
    }
    mmproj_free(mp_vis);
    free(a.images);
    sampler_free(&smp);
    settings_free(&st);
    free(sbuf);
    free(logits);
    model_free(m);
    lora_free_specs(a.lora_specs, a.n_lora_specs);
    tokenizer_free(tk);
    gguf_close(g);
    if (has_cat) dl_catalog_free(&cat);
    free(model_copy);
    return 0;
}
