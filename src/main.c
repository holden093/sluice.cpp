#define _GNU_SOURCE
#include "gguf.h"
#include "model.h"
#include "tokenizer.h"
#include "util.h"

#include <math.h>
#include <string.h>
#include <sys/resource.h>

typedef struct {
    const char *model, *prompt, *prompt_file, *tokens_file, *dump_tokens, *dump_logits, *dump_layers, *dump_experts;
    int chat, n_predict, n_ctx, n_ubatch, n_threads, top_k, stats, ignore_eos;
    size_t cache_mib;
    float temp, top_p;
    uint64_t seed;
} args;

static void usage(void) {
    fprintf(stderr,
        "usage: engine -m model.gguf (-p TEXT | -f FILE | --tokens FILE) [options]\n"
        "  --chat              wrap the prompt in the chat template\n"
        "  -n N                tokens to generate (default 128)\n"
        "  -c N                context size (default 32768)\n"
        "  -b N                prompt batch size (default 512)\n"
        "  -t N                threads (default 8)\n"
        "  --cache-mib N       expert cache in MiB (default 6144)\n"
        "  --temp F            temperature, 0 for greedy (default 0.6)\n"
        "  --top-k N           (default 20)\n"
        "  --top-p F           (default 0.95)\n"
        "  --seed N            (default 1)\n"
        "  --ignore-eos        keep generating past end of turn, for benchmarks\n"
        "  --stats             print memory and timing to stderr\n"
        "  --dump-tokens FILE  write prompt token ids, one per line, and exit\n"
        "  --tokens FILE       read prompt token ids, one per line, instead of text\n"
        "  --dump-logits FILE  write the logits of every decode step (raw F32)\n"
        "  --dump-layers FILE  write each layer's output (raw F32)\n"
        "  --dump-experts FILE write routed expert ids (raw I32)\n");
    exit(2);
}

static args parse_args(int argc, char **argv) {
    args a = {.n_predict = 128, .n_ctx = 32768, .n_ubatch = 512, .n_threads = 8, .top_k = 20,
              .cache_mib = 6144, .temp = 0.6f, .top_p = 0.95f, .seed = 1};
    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
#define VAL() (i + 1 < argc ? argv[++i] : (usage(), (char *)NULL))
        if (!strcmp(s, "-m")) a.model = VAL();
        else if (!strcmp(s, "-p")) a.prompt = VAL();
        else if (!strcmp(s, "-f")) a.prompt_file = VAL();
        else if (!strcmp(s, "--tokens")) a.tokens_file = VAL();
        else if (!strcmp(s, "--chat")) a.chat = 1;
        else if (!strcmp(s, "-n")) a.n_predict = atoi(VAL());
        else if (!strcmp(s, "-c")) a.n_ctx = atoi(VAL());
        else if (!strcmp(s, "-b")) a.n_ubatch = atoi(VAL());
        else if (!strcmp(s, "-t")) a.n_threads = atoi(VAL());
        else if (!strcmp(s, "--cache-mib")) a.cache_mib = (size_t)atoll(VAL());
        else if (!strcmp(s, "--temp")) a.temp = (float)atof(VAL());
        else if (!strcmp(s, "--top-k")) a.top_k = atoi(VAL());
        else if (!strcmp(s, "--top-p")) a.top_p = (float)atof(VAL());
        else if (!strcmp(s, "--seed")) a.seed = (uint64_t)atoll(VAL());
        else if (!strcmp(s, "--ignore-eos")) a.ignore_eos = 1;
        else if (!strcmp(s, "--stats")) a.stats = 1;
        else if (!strcmp(s, "--dump-tokens")) a.dump_tokens = VAL();
        else if (!strcmp(s, "--dump-logits")) a.dump_logits = VAL();
        else if (!strcmp(s, "--dump-layers")) a.dump_layers = VAL();
        else if (!strcmp(s, "--dump-experts")) a.dump_experts = VAL();
        else usage();
#undef VAL
    }
    if (!a.model || (!a.prompt && !a.prompt_file && !a.tokens_file)) usage();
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

static uint64_t rng_state;
static double rng_uniform(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return (double)(x >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct { float v; int id; } scored;
static int cmp_scored(const void *a, const void *b) {
    float x = ((const scored *)a)->v, y = ((const scored *)b)->v;
    return (y > x) - (y < x);
}

static int sample(const float *logits, int n, const args *a, scored *buf) {
    if (a->temp <= 0) {
        int best = 0;
        for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
    for (int i = 0; i < n; i++) buf[i] = (scored){logits[i] / a->temp, i};
    qsort(buf, (size_t)n, sizeof *buf, cmp_scored);
    int k = a->top_k > 0 && a->top_k < n ? a->top_k : n;
    double sum = 0;
    const float m = buf[0].v;
    for (int i = 0; i < k; i++) { buf[i].v = expf(buf[i].v - m); sum += buf[i].v; }
    double cum = 0;
    int keep = k;
    for (int i = 0; i < k; i++) {
        cum += buf[i].v / sum;
        if (cum >= a->top_p) { keep = i + 1; break; }
    }
    sum = 0;
    for (int i = 0; i < keep; i++) sum += buf[i].v;
    double r = rng_uniform() * sum;
    for (int i = 0; i < keep; i++) {
        r -= buf[i].v;
        if (r <= 0) return buf[i].id;
    }
    return buf[keep - 1].id;
}

static void print_stats(const model *m, double t_load, double t_prompt, int n_prompt, double t_gen, int n_gen, expert_stats at_gen) {
    expert_stats s = model_expert_stats(m);
    uint64_t gh = s.hits - at_gen.hits, gm = s.misses - at_gen.misses;
    uint64_t gtotal = gh + gm;
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    uint64_t total = s.hits + s.misses;
    fprintf(stderr, "\nload        %.2f s\n", t_load);
    fprintf(stderr, "prompt      %d tokens in %.2f s (%.2f tok/s)\n", n_prompt, t_prompt, t_prompt > 0 ? n_prompt / t_prompt : 0);
    fprintf(stderr, "generation  %d tokens in %.2f s (%.2f tok/s)\n", n_gen, t_gen, t_gen > 0 ? n_gen / t_gen : 0);
    fprintf(stderr, "resident    %.2f GiB fixed tensors and state\n", (double)model_resident_bytes(m) / (1 << 30));
    fprintf(stderr, "cache       %.2f GiB of %.2f GiB used\n", (double)s.used_bytes / (1 << 30), (double)s.pool_bytes / (1 << 30));
    fprintf(stderr, "experts     hit rate %.1f%% (%llu hits, %llu misses, %llu evictions)\n",
            total ? 100.0 * (double)s.hits / (double)total : 0.0, (unsigned long long)s.hits, (unsigned long long)s.misses, (unsigned long long)s.evictions);
    fprintf(stderr, "nvme reads  %.2f GiB in %.2f s (%.2f GB/s)\n", (double)s.bytes_read / (1 << 30), s.io_seconds,
            s.io_seconds > 0 ? (double)s.bytes_read / s.io_seconds / 1e9 : 0);
    fprintf(stderr, "generation  hit rate %.1f%%, %.2f GiB read, %.2f s of I/O\n",
            gtotal ? 100.0 * (double)gh / (double)gtotal : 0.0, (double)(s.bytes_read - at_gen.bytes_read) / (1 << 30), s.io_seconds - at_gen.io_seconds);
    fprintf(stderr, "peak rss    %.2f GiB\n", (double)ru.ru_maxrss / (1 << 20));
}

int main(int argc, char **argv) {
    args a = parse_args(argc, argv);
    rng_state = a.seed * 0x9E3779B97F4A7C15ull + 1;

    double t0 = now_sec();
    gguf *g = gguf_open(a.model);
    tokenizer *tk = tokenizer_create(g);

    int *ids, n_ids;
    if (a.tokens_file) {
        ids = read_token_ids(a.tokens_file, &n_ids);
    } else {
        size_t len;
        char *text;
        if (a.prompt_file) text = read_text(a.prompt_file, &len);
        else { text = xstrdup(a.prompt); len = strlen(text); }
        if (a.chat) {
            static const char pre[] = "<|im_start|>user\n";
            static const char post[] = "<|im_end|>\n<|im_start|>assistant\n<think>\n";
            size_t total = sizeof pre - 1 + len + sizeof post - 1;
            char *w = xmalloc(total + 1);
            snprintf(w, total + 1, "%s%s%s", pre, text, post);
            free(text);
            text = w;
            len = total;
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
    if (n_ids + a.n_predict > a.n_ctx) die("prompt (%d) + n_predict (%d) exceeds context %d", n_ids, a.n_predict, a.n_ctx);

    model_params mp = {.n_ctx = a.n_ctx, .n_ubatch = a.n_ubatch, .expert_cache_bytes = a.cache_mib << 20, .n_threads = a.n_threads};
    model *m = model_load(a.model, g, &mp);
    double t_load = now_sec() - t0;

    FILE *f_logits = NULL, *f_layers = NULL, *f_experts = NULL;
    if (a.dump_logits && !(f_logits = fopen(a.dump_logits, "wb"))) die_errno("open %s", a.dump_logits);
    if (a.dump_layers && !(f_layers = fopen(a.dump_layers, "wb"))) die_errno("open %s", a.dump_layers);
    if (a.dump_experts && !(f_experts = fopen(a.dump_experts, "wb"))) die_errno("open %s", a.dump_experts);
    model_set_debug(m, f_layers, f_experts);

    const int nv = model_n_vocab(m);
    float *logits = xaligned((size_t)nv * 4);
    scored *sbuf = xmalloc((size_t)nv * sizeof *sbuf);

    double t1 = now_sec();
    for (int i = 0; i < n_ids; i += a.n_ubatch) {
        int n = n_ids - i < a.n_ubatch ? n_ids - i : a.n_ubatch;
        model_decode(m, ids + i, n, logits);
    }
    double t_prompt = now_sec() - t1;
    if (f_logits) fwrite(logits, 4, (size_t)nv, f_logits);

    double t2 = now_sec();
    const expert_stats at_gen = model_expert_stats(m);
    int n_gen = 0;
    char piece[512];
    for (; n_gen < a.n_predict; n_gen++) {
        int tok = sample(logits, nv, &a, sbuf);
        if (!a.ignore_eos && tokenizer_is_eog(tk, tok)) break;
        size_t w = tokenizer_decode(tk, tok, piece, sizeof piece);
        fwrite(piece, 1, w, stdout);
        fflush(stdout);
        model_decode(m, &tok, 1, logits);
        if (f_logits) fwrite(logits, 4, (size_t)nv, f_logits);
    }
    double t_gen = now_sec() - t2;
    putchar('\n');

    if (a.stats) print_stats(m, t_load, t_prompt, n_ids, t_gen, n_gen, at_gen);

    if (f_logits) fclose(f_logits);
    if (f_layers) fclose(f_layers);
    if (f_experts) fclose(f_experts);
    free(ids);
    free(sbuf);
    free(logits);
    model_free(m);
    tokenizer_free(tk);
    gguf_close(g);
    return 0;
}
