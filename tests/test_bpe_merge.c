// The merge of one word of the tokenizer (src/tokenizer.c, bpe_word), against the plain scan that it replaced.
//
// bpe_word used to scan all the adjacent pairs of the word for the lowest rank (the leftmost of equal ranks), merge that pair, and
// scan again: O(m^2) for a word of m bytes (finding 10 of docs/roadmap/epic-evidence/F1/a/). It now keeps the pairs in a queue.
// The scan is kept here, as the reference, and the two must give the same tokens for every word, token by token.
//
//   test_bpe_merge [--speed] [FILE...]
//
// Without --speed: the differential test. The words are: every prefix of runs of one letter and of a few repeated pieces; many random
// words over a small alphabet (so that merges happen, including ties of equal ranks); the words that the pre-tokenizers cut from the
// files that are named on the command line (and from the files of SLUICE_BPE_TEXT, a list of paths separated by colons: a wikitext
// file for instance); and the files cut into pieces of 1500 bytes with no pre-tokenizer at all. It runs on the two synthetic
// vocabularies of the fuzz target (qwen35 and qwen4, the second one with ignore_merges), and on the vocabulary of SLUICE_FUZZ_VOCAB
// when it is set.
// With --speed: a word of 65536 bytes (one letter, and the three letters "the" repeated) must be encoded in less time than SLUICE_BPE_LIMIT_S
// seconds (default 3; the scan took 23 to 30 s), on each vocabulary. SLUICE_BPE_BIG=N bytes also times a word of N bytes (not a test; the number is printed).
#ifndef TOKENIZER_SRC
#define TOKENIZER_SRC "../src/tokenizer.c"
#endif
#include TOKENIZER_SRC  // the static functions of the tokenizer are the subject (-DTOKENIZER_SRC=... -DBPE_SPEED_ONLY: the speed test on another version)

#include "fuzz/fuzz_tokenizer.c"  // the synthetic vocabularies, the harness checks and init()

#include <time.h>

#ifndef BPE_SPEED_ONLY
// ---- the scan that bpe_word replaced (the code of commit 4018bde, with the same arguments but the context) ----
static void bpe_word_scan(const tokenizer *t, const char *word, size_t len, int_vec *out, char *enc, uint32_t *sym, char *keybuf) {
    size_t elen = 0;
    int nsym = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t b = (uint8_t)word[i];
        sym[nsym++] = (uint32_t)elen;
        memcpy(enc + elen, t->byte_to_cp[b], t->byte_to_cp_len[b]);
        elen += t->byte_to_cp_len[b];
    }
    sym[nsym] = (uint32_t)elen;
    if (t->pre->ignore_merges) {
        const int whole = table_get(&t->tokens, enc, elen);
        if (whole >= 0) {
            vec_push(out, whole);
            return;
        }
    }
    for (;;) {
        int best = -1;
        int32_t best_rank = INT32_MAX;
        for (int i = 0; i + 1 < nsym; i++) {
            uint32_t a0 = sym[i], a1 = sym[i + 1], b1 = sym[i + 2];
            size_t la = a1 - a0, lb = b1 - a1;
            memcpy(keybuf, enc + a0, la);
            keybuf[la] = ' ';
            memcpy(keybuf + la + 1, enc + a1, lb);
            int32_t r = table_get(&t->merges, keybuf, la + 1 + lb);
            if (r >= 0 && r < best_rank) { best_rank = r; best = i; }
        }
        if (best < 0) break;
        memmove(&sym[best + 1], &sym[best + 2], (size_t)(nsym - best - 1) * sizeof(uint32_t));
        nsym--;
    }
    for (int i = 0; i < nsym; i++) {
        int id = table_get(&t->tokens, enc + sym[i], sym[i + 1] - sym[i]);
        if (id >= 0) {
            vec_push(out, id);
            continue;
        }
        for (uint32_t p = sym[i]; p < sym[i + 1];) {
            size_t adv;
            pretok_utf8_next(enc + p, sym[i + 1] - p, &adv);
            id = table_get(&t->tokens, enc + p, adv);
            if (id >= 0) vec_push(out, id);
            p += (uint32_t)adv;
        }
    }
}


// ---- vocabularies with random merges: a merge can grow a symbol on either side, so the pairs to the left of a merge change too; four of them
// have merge results that are not tokens (and one has a character with no token), so that the byte fallback of bpe_word runs ----
// drop: 0 every merge result is a token; 1 every third merge result is not (the merged piece falls back to its characters); 2 every other one;
// 3 as 1, and the byte token of the letter c is missing too (a character with no token at all is skipped)
static void synth_random(bytes *img, uint32_t seed, int nmerge, int drop) {
    vocab v;
    memset(&v, 0, sizeof v);
    for (int b = 0; b < 256; b++) {
        char c[3] = {0};
        byte_chars(b, c);
        if (!(drop == 3 && b == 'c')) vocab_add(&v, c, 1);
    }
    char *pool[600];
    int npool = 0;
    for (const uint8_t *l = (const uint8_t *)"abc \xe4"; *l; l++) { char c[3] = {0}; byte_chars(*l, c); pool[npool++] = strdup(c); }  // a letter, a space, a byte of 2 characters
    uint64_t r = 0x9E3779B97F4A7C15ull ^ ((uint64_t)seed << 32 | seed);
    for (int m = 0; m < nmerge && npool < 590; m++) {
        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
        const char *x = pool[(r >> 8) % (uint64_t)npool], *y = pool[(r >> 40) % (uint64_t)npool];
        char pair[200], joined[200];
        if (strlen(x) + strlen(y) > 40) continue;
        snprintf(pair, sizeof pair, "%s %s", x, y);
        int known = 0;
        for (int k = 0; k < v.n_merge; k++) known |= !strcmp(v.merge[k], pair);
        if (known) continue;
        snprintf(joined, sizeof joined, "%s%s", x, y);
        v.merge[v.n_merge++] = strdup(pair);
        if (!((drop == 1 || drop == 3) && m % 3 == 0) && !(drop == 2 && m % 2 == 0)) vocab_add(&v, joined, 1);
        pool[npool++] = strdup(joined);
    }
    for (int i = 0; i < npool; i++) free(pool[i]);
    vocab_add(&v, "<|im_end|>", 3);
    put_u32(img, 0x46554747u);
    put_u32(img, 3);
    put_u64(img, 0);
    put_u64(img, 9);
    kv_string(img, "general.architecture", "qwen35moe");
    kv_string(img, "tokenizer.ggml.model", "gpt2");
    kv_string(img, "tokenizer.ggml.pre", "qwen35");
    put_str(img, "tokenizer.ggml.tokens", 21); put_u32(img, 9); put_u32(img, 8); put_u64(img, (uint64_t)v.n);
    for (int i = 0; i < v.n; i++) put_str(img, v.tok[i], strlen(v.tok[i]));
    {  // the types must start 4-aligned (finding 1 of F1-a), as in synth_vocab
        const size_t after_pad = 8 + 11 + 4 + 8, head = 8 + 25 + 4 + 4 + 8;
        size_t pad = 0;
        while ((img->n + after_pad + pad + head) % 4) pad++;
        char fill[4] = "xxx";
        put_str(img, "general.pad", 11); put_u32(img, 8); put_str(img, fill, pad);
    }
    put_str(img, "tokenizer.ggml.token_type", 25); put_u32(img, 9); put_u32(img, 5); put_u64(img, (uint64_t)v.n);
    for (int i = 0; i < v.n; i++) put_u32(img, (uint32_t)v.type[i]);
    put_str(img, "tokenizer.ggml.merges", 21); put_u32(img, 9); put_u32(img, 8); put_u64(img, (uint64_t)v.n_merge);
    for (int i = 0; i < v.n_merge; i++) put_str(img, v.merge[i], strlen(v.merge[i]));
    kv_u32(img, "tokenizer.ggml.eos_token_id", (uint32_t)vocab_find(&v, "<|im_end|>"));
    kv_u32(img, "general.alignment", 32);
    for (int i = 0; i < v.n; i++) free(v.tok[i]);
    for (int i = 0; i < v.n_merge; i++) free(v.merge[i]);
}

static loaded all_v[12];
static int n_all;

static void load_all(void) {
    init();
    for (int i = 0; i < n_vocabs; i++) all_v[n_all++] = vocabs[i];
    for (uint32_t seed = 1; seed <= 8; seed++) {
        bytes img = {0};
        synth_random(&img, seed, 120 * (int)(seed > 4 ? seed - 4 : seed), seed > 4 ? (int)seed - 4 : 0);
        char path[64];
        const int fd = fz_memfd(img.p, img.n, path, sizeof path);
        if (fd < 0) fz_fail("cannot make a memory file");
        open_tokenizer(path, "", &all_v[n_all++]);
        close(fd);
        free(img.p);
    }
}

typedef struct {
    word_ctx fast;
    int_vec a, b;
    char *senc, *skey;
    uint32_t *ssym;
    size_t words, merged_words;
} duel;

static void duel_open(duel *d, const tokenizer *t, size_t max_text) {
    memset(d, 0, sizeof *d);
    d->fast.t = t;
    d->fast.out = &d->a;
    d->fast.enc = malloc(max_text * 6 + 8);
    d->fast.sym = malloc((max_text * 3 + 2) * sizeof(uint32_t));
    d->fast.keybuf = malloc(max_text * 6 + 8);
    d->senc = malloc(max_text * 6 + 8);
    d->ssym = malloc((max_text * 3 + 2) * sizeof(uint32_t));
    d->skey = malloc(max_text * 6 + 8);
    if (!d->fast.enc || !d->fast.sym || !d->fast.keybuf || !d->senc || !d->ssym || !d->skey) abort();
}

static void duel_close(duel *d) {
    free(d->fast.enc); free(d->fast.sym); free(d->fast.keybuf); free(d->fast.link); free(d->fast.heap);
    free(d->senc); free(d->ssym); free(d->skey); free(d->a.data); free(d->b.data);
}

static void duel_word(void *ud, const char *word, size_t len) {
    duel *d = ud;
    d->a.n = d->b.n = 0;
    bpe_word(&d->fast, word, len);
    bpe_word_scan(d->fast.t, word, len, &d->b, d->senc, d->ssym, d->skey);
    d->words++;
    if (d->a.n != d->b.n || (d->a.n && memcmp(d->a.data, d->b.data, (size_t)d->a.n * sizeof(int)))) {
        fprintf(stderr, "the queue and the scan differ on a word of %zu bytes: %d tokens against %d\n  word: ", len, d->a.n, d->b.n);
        for (size_t i = 0; i < len && i < 80; i++) fputc(word[i] >= 32 && word[i] < 127 ? word[i] : '?', stderr);
        fputc('\n', stderr);
        for (int i = 0; i < d->a.n && i < d->b.n; i++)
            if (d->a.data[i] != d->b.data[i]) { fprintf(stderr, "  first difference at token %d: %d against %d\n", i, d->a.data[i], d->b.data[i]); break; }
        exit(1);
    }
    if (d->a.n < (int)len) d->merged_words++;
}

// a word given whole (no pre-tokenizer)
static void duel_whole(duel *d, const char *s, size_t n) { duel_word(d, s, n); }
// a text, cut by the pre-tokenizer of the vocabulary
static void duel_text(duel *d, const tokenizer *t, const char *s, size_t n) { t->pre->split(s, n, duel_word, d); }

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 16);
}

static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    size_t cap = 1 << 16, len = 0;
    char *b = malloc(cap);
    for (size_t r; b && (r = fread(b + len, 1, cap - len, f)) > 0;) {
        len += r;
        if (len == cap) { cap *= 2; b = realloc(b, cap); }
    }
    fclose(f);
    if (!b) abort();
    *n = len;
    return b;
}

#endif  // BPE_SPEED_ONLY

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

#ifndef BPE_SPEED_ONLY
static int differential(int nfiles, char **files) {
    size_t total_words = 0, merged = 0, total_bytes = 0;
    for (int v = 0; v < n_all; v++) {
        const tokenizer *t = all_v[v].t;
        // the pieces that make runs: one letter, and the pieces of the synthetic vocabulary (so that ties and long chains of merges happen)
        static const char *const pieces[] = {"a", "e", "t", "the", "and", "ab", "abc", "ing", "tion", " the", "\xe4\xbd\xa0", "\xe5\xa5\xbd", "he", "\n", "  "};
        duel d;
        duel_open(&d, t, 4096);
        for (size_t p = 0; p < sizeof pieces / sizeof *pieces; p++) {
            char buf[2048];
            for (int rep = 1; rep <= 300; rep++) {
                size_t n = 0;
                for (int k = 0; k < rep && n + 8 < sizeof buf; k++) { size_t l = strlen(pieces[p]); memcpy(buf + n, pieces[p], l); n += l; }
                duel_whole(&d, buf, n);
            }
        }
        // random words over a small alphabet
        static const char *const alpha[] = {"a", "b", "c", "e", "h", "i", "n", "o", "t", "d", " ", "th", "he", "in", "er", "\xe4\xbd\xa0", "\xff", "'s", "1", "\n", "\xe4", "\xe4", " ", "a", "b", "c"};
        for (int w = 0; w < 30000; w++) {
            char buf[1024];
            size_t n = 0, want = 1 + rnd() % (w % 50 == 0 ? 600 : 40);
            while (n < want && n + 4 < sizeof buf) { const char *a = alpha[rnd() % (sizeof alpha / sizeof *alpha)]; size_t l = strlen(a); memcpy(buf + n, a, l); n += l; }
            duel_whole(&d, buf, n);
            if (w % 3 == 0) duel_text(&d, t, buf, n);
        }
        for (int w = 0; w < 2000; w++) {  // arbitrary bytes
            char buf[300];
            size_t n = 1 + rnd() % sizeof buf;
            for (size_t i = 0; i < n; i++) buf[i] = (char)rnd();
            duel_whole(&d, buf, n);
            duel_text(&d, t, buf, n);
        }
        // real text: the words of the pre-tokenizer, and 1500-byte pieces with none
        for (int f = 0; f < nfiles; f++) {
            size_t n;
            char *txt = slurp(files[f], &n);
            if (!txt) { fprintf(stderr, "cannot read %s\n", files[f]); return 1; }
            total_bytes += n;
            if (n > (size_t)1 << 22) n = (size_t)1 << 22;
            duel dd;
            duel_open(&dd, t, 1 << 22);
            duel_text(&dd, t, txt, n);
            total_words += dd.words; merged += dd.merged_words;
            duel_close(&dd);
            for (size_t at = 0; at < n && at < ((size_t)1 << 20); at += 1500) duel_whole(&d, txt + at, n - at < 1500 ? n - at : 1500);
            free(txt);
        }
        printf("vocabulary %d (%s): %zu words equal (%zu of them merged)\n", v, t->pre->name, d.words, d.merged_words);
        total_words += d.words; merged += d.merged_words;
        duel_close(&d);
    }
    printf("differential: %zu words, %zu with merges, %zu bytes of files; all tokens equal\n", total_words, merged, total_bytes);
    if (!merged) { fprintf(stderr, "no word was merged: the test does not test the merge\n"); return 1; }
    return 0;
}

#endif

static int speed(void) {
    const char *lim = getenv("SLUICE_BPE_LIMIT_S");
    const double limit = lim ? atof(lim) : 3.0;
    const char *big = getenv("SLUICE_BPE_BIG");
    const size_t nbig = big ? (size_t)atoll(big) : 0;
    int bad = 0;
    for (int v = 0; v < n_all; v++) {
        for (int kind = 0; kind < 2; kind++) {
            const size_t n = 65536;
            char *s = malloc(n + 1);
            for (size_t i = 0; i < n; i++) s[i] = kind ? "the"[i % 3] : 'a';
            const double t0 = now_s();
            int cnt = 0;
            int *ids = tokenizer_encode(all_v[v].t, s, n, &cnt);
            const double dt = now_s() - t0;
            printf("%s, %s x %zu bytes: %.3f s, %d tokens\n", all_v[v].t->pre->name, kind ? "\"the\"" : "\"a\"", n, dt, cnt);
            if (dt > limit) { fprintf(stderr, "too slow: %.3f s is over the limit of %.1f s (the merge is quadratic again?)\n", dt, limit); bad = 1; }
            free(ids);
            free(s);
        }
        if (nbig) {
            char *s = malloc(nbig);
            memset(s, 'a', nbig);
            const double t0 = now_s();
            int cnt = 0;
            int *ids = tokenizer_encode(all_v[v].t, s, nbig, &cnt);
            printf("%s, \"a\" x %zu bytes: %.3f s, %d tokens\n", all_v[v].t->pre->name, nbig, now_s() - t0, cnt);
            free(ids);
            free(s);
        }
    }
    return bad;
}

int main(int argc, char **argv) {
    load_all();
    int do_speed = 0, first = 1;
    if (argc > 1 && !strcmp(argv[1], "--speed")) { do_speed = 1; first = 2; }
    if (do_speed) return speed();
    const char *extra = getenv("SLUICE_BPE_TEXT");
    char **files = malloc((size_t)(argc + 64) * sizeof *files);
    int nf = 0;
    for (int i = first; i < argc; i++) files[nf++] = argv[i];
    if (extra) {
        char *copy = strdup(extra);
        for (char *save, *p = strtok_r(copy, ":", &save); p && nf < argc + 60; p = strtok_r(NULL, ":", &save)) files[nf++] = p;
    }
#ifdef BPE_SPEED_ONLY
    (void)nf; return speed();
#else
    const int rc = differential(nf, files);
    free(files);
    return rc;
#endif
}
