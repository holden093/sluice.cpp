// Profile parser (valid files, every error with its line number) and layer resolution on a fake GGUF key set. No model needed.
// Usage: test_profile WORKDIR   (a scratch directory this test fills with profile files)
#define _GNU_SOURCE
#include "profile.h"
#include "util.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

static void write_file(const char *dir, const char *name, const char *text) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "w");
    assert(f);
    fputs(text, f);
    fclose(f);
}

static void expect_error(const char *text, const char *want) {
    char err[512];
    profile *p = profile_parse(text, "t.profile", err, sizeof err);
    if (p || !strstr(err, want)) {
        fprintf(stderr, "text:\n%s\nwanted error containing '%s', got %s '%s'\n", text, want, p ? "success" : "error", p ? "" : err);
        assert(0);
    }
}

// A fake GGUF: only the key/value table, as gguf_find_kv reads it.
static uint8_t blob[8192];
static size_t blob_n;
static gguf_kv kvs[16];
static gguf fake = {.kv = kvs};
static const uint8_t *put(const void *p, size_t n) {
    memcpy(blob + blob_n, p, n);
    blob_n += n;
    return blob + blob_n - n;
}
static void add_str(const char *key, const char *val) {
    uint64_t n = strlen(val);
    const uint8_t *d = put(&n, 8);
    put(val, n);
    kvs[fake.n_kv++] = (gguf_kv){key, 8, 0, 0, d};
}
static void add_f32(const char *key, float v) { kvs[fake.n_kv++] = (gguf_kv){key, 6, 0, 0, put(&v, 4)}; }
static void add_u32(const char *key, uint32_t v) { kvs[fake.n_kv++] = (gguf_kv){key, 4, 0, 0, put(&v, 4)}; }

#define NUM(st, k) ((st).v[k].num)
#define SRC(st, k) ((st).v[k].src)

int main(int argc, char **argv) {
    assert(argc == 2);
    const char *work = argv[1];
    mkdir(work, 0755);
    char err[1024];

    // ---- parser: a valid file
    const char *good =
        "# a comment\n"
        "temp = 1.0   \n"
        "top_k=20\n"
        "\n"
        "chat.user_prefix = <|im_start|>user\\n\n"
        "chat.think_off = <think>\\n\\n</think>\\n\\n\n"
        "chat.think_close = </end-think>\n"
        "stop_tokens = <|im_end|>, <|endoftext|>\n"
        "think = on\n"
        "[preset a]\n"
        "temp = 0.6  # trailing text is part of the value only for string keys\n"
        "[preset b]\n"
        "think = off\n"
        "presence_penalty = 1.5\n";
    // A trailing comment on a number is an error: comments are whole lines.
    profile *p = profile_parse(good, "good.profile", err, sizeof err);
    assert(!p && strstr(err, "good.profile:11:") && strstr(err, "not a number"));
    char *fixed = xstrdup(good);
    char *hash = strstr(fixed, "  # trailing");
    *hash = 0;
    char *good2;
    {
        char *rest = strchr(hash + 1, '\n');
        size_t n = strlen(fixed) + strlen(rest) + 2;
        good2 = xmalloc(n);
        snprintf(good2, n, "%s%s", fixed, rest);
    }
    p = profile_parse(good2, "good.profile", err, sizeof err);
    if (!p) fprintf(stderr, "%s\n", err);
    assert(p);
    assert(profile_n_presets(p) == 2);
    assert(!strcmp(profile_preset_name(p, 0), "a") && !strcmp(profile_preset_name(p, 1), "b"));
    assert(profile_find_preset(p, "b") == 1 && profile_find_preset(p, "zz") == -1);
    settings st;
    settings_init(&st);
    assert(NUM(st, PK_TEMP) == 1.0 && NUM(st, PK_TOP_K) == 0 && NUM(st, PK_THINK) == 1 && NUM(st, PK_CACHE_MIB) == 6144);
    assert(!strcmp(SRC(st, PK_TEMP), "built-in fallback"));
    settings_apply(&st, p, -1, "good.profile");
    assert(NUM(st, PK_TEMP) == 1.0 && NUM(st, PK_TOP_K) == 20);
    assert(!strcmp(SRC(st, PK_TOP_K), "good.profile [default]"));
    assert(!strcmp(st.v[PK_USER_PREFIX].str, "<|im_start|>user\n"));
    assert(!strcmp(st.v[PK_THINK_OFF].str, "<think>\n\n</think>\n\n"));
    assert(!strcmp(st.v[PK_THINK_CLOSE].str, "</end-think>"));
    assert(!strcmp(st.v[PK_STOP_TOKENS].str, "<|im_end|>, <|endoftext|>"));
    settings_apply(&st, p, 1, "good.profile");
    assert(NUM(st, PK_THINK) == 0 && NUM(st, PK_PRESENCE) == 1.5 && NUM(st, PK_TEMP) == 1.0);
    assert(!strcmp(SRC(st, PK_PRESENCE), "good.profile [preset b]"));
    settings_set_num(&st, PK_TEMP, 0.25, "flag --temp");
    assert(NUM(st, PK_TEMP) == 0.25 && !strcmp(SRC(st, PK_TEMP), "flag --temp"));
    settings_free(&st);
    profile_free(p);
    free(fixed);
    free(good2);

    // ---- parser: every error, with its line number
    expect_error("temp 0.5\n", "t.profile:1: expected 'key = value'");
    expect_error("# c\n\nbogus = 1\n", "t.profile:3: unknown key 'bogus'");
    expect_error("temp = abc\n", "t.profile:1: temp: 'abc' is not a number");
    expect_error("temp =\n", "t.profile:1: temp: empty value");
    expect_error("= 1\n", "t.profile:1: empty key");
    expect_error("temp = 1\ntemp = 2\n", "t.profile:2: duplicate key 'temp'");
    expect_error("[preset ]\n", "t.profile:1: preset name missing");
    expect_error("[preset x\n", "t.profile:1: section header without ']'");
    expect_error("[other]\n", "t.profile:1: unknown section '[other]'");
    expect_error("[preset a]\n[preset a]\n", "t.profile:2: duplicate preset 'a'");
    expect_error("think = maybe\n", "t.profile:1: think: 'maybe' must be on or off");
    expect_error("chat.user_prefix = a\\qb\n", "t.profile:1: chat.user_prefix: unknown escape '\\q'");
    expect_error("[preset a]\nchat.user_prefix = x\n", "t.profile:2: chat.user_prefix is not allowed in a preset");
    expect_error("[preset a]\ntemp = 1\ntemp = 2\n", "t.profile:3: duplicate key 'temp'");
    expect_error("temp = 1\n\n\n\nbad line\n", "t.profile:5: expected 'key = value'");
    expect_error("top_k = 2.5\n", "t.profile:1: top_k: '2.5' must be a whole number");
    expect_error("temp = nan\n", "t.profile:1: temp: 'nan' is not a number");

    // ---- layers on a fake GGUF
    char d1[1024], d2[1024], sub[1100];
    snprintf(d1, sizeof d1, "%s/dir1", work);
    snprintf(d2, sizeof d2, "%s/empty", work);
    snprintf(sub, sizeof sub, "%s/fakearch", d1);
    mkdir(d1, 0755);
    mkdir(d2, 0755);
    mkdir(sub, 0755);
    write_file(d1, "fakearch.profile",
        "temp = 1.0\ntop_k = 20\ntop_p = 0.95\nmin_p = 0\ndraft_max = 0\nthink = on\n"
        "chat.user_prefix = U\\n\nstop_tokens = <a>\n"
        "[preset p]\ntemp = 0.3\ntop_p = 0.9\ndraft_max = 1\ncache_mib = 8192\n"
        "[preset q]\ntemp = 0.7\n");
    write_file(sub, "Fake-1B.profile", "top_k = 30\ndraft_max = 2\n[preset p]\ntop_p = 0.85\n");
    write_file(sub, "Fake-1B-tuned.profile", "top_k = 31\n");
    add_str("general.architecture", "fakearch");
    add_str("general.basename", "Fake-1B");
    add_str("general.size_label", "1B");
    add_f32("general.sampling.temp", 0.5f);
    add_u32("general.sampling.top_k", 40);
    const char *dirs[2] = {d2, d1}; // the first dir has no profile: the search goes on

    // no preset: profile < GGUF < per-model profile
    assert(profile_resolve(&fake, dirs, 2, NULL, &st, err, sizeof err) == 0);
    assert(NUM(st, PK_TEMP) == (double)0.5f && strstr(SRC(st, PK_TEMP), "gguf general.sampling.temp"));
    assert(NUM(st, PK_TOP_K) == 30 && strstr(SRC(st, PK_TOP_K), "Fake-1B.profile [default]"));
    assert(NUM(st, PK_TOP_P) == (double)0.95 && strstr(SRC(st, PK_TOP_P), "fakearch.profile [default]") && !strstr(SRC(st, PK_TOP_P), "Fake-1B"));
    // the per-model plain value beats the architecture's plain one
    assert(NUM(st, PK_DRAFT_MAX) == 2 && strstr(SRC(st, PK_DRAFT_MAX), "Fake-1B.profile [default]") && NUM(st, PK_CACHE_MIB) == 6144 && !strcmp(SRC(st, PK_CACHE_MIB), "built-in fallback"));
    assert(!strcmp(st.v[PK_USER_PREFIX].str, "U\n") && !strcmp(st.v[PK_STOP_TOKENS].str, "<a>"));
    settings_free(&st);

    // a preset beats the GGUF and the per-model defaults; the per-model file's section of the same name beats the profile's
    assert(profile_resolve(&fake, dirs, 2, "p", &st, err, sizeof err) == 0);
    assert(NUM(st, PK_TEMP) == 0.3 && strstr(SRC(st, PK_TEMP), "fakearch.profile [preset p]"));
    assert(NUM(st, PK_TOP_P) == 0.85 && strstr(SRC(st, PK_TOP_P), "Fake-1B.profile [preset p]"));
    assert(NUM(st, PK_TOP_K) == 30 && strstr(SRC(st, PK_TOP_K), "Fake-1B.profile [default]"));
    // the chosen preset beats every plain value, the per-model plain draft_max = 2 included: a per-model file changes a preset only through its own [preset] section
    assert(NUM(st, PK_DRAFT_MAX) == 1 && strstr(SRC(st, PK_DRAFT_MAX), "fakearch.profile [preset p]") && NUM(st, PK_CACHE_MIB) == 8192);
    settings_free(&st);
    assert(profile_resolve(&fake, dirs, 2, "q", &st, err, sizeof err) == 0);
    assert(NUM(st, PK_TEMP) == 0.7 && NUM(st, PK_TOP_P) == (double)0.95);
    settings_free(&st);

    // unknown preset: an error listing the available ones
    assert(profile_resolve(&fake, dirs, 2, "nope", &st, err, sizeof err) == -1);
    assert(strstr(err, "unknown preset 'nope'") && strstr(err, "available: p, q"));

    // the per-model name: basename-finetune is tried first
    add_str("general.finetune", "tuned");
    assert(profile_resolve(&fake, dirs, 2, NULL, &st, err, sizeof err) == 0);
    assert(NUM(st, PK_TOP_K) == 31 && strstr(SRC(st, PK_TOP_K), "Fake-1B-tuned.profile"));
    settings_free(&st);
    fake.n_kv--;

    // size_label is the last name tried
    write_file(sub, "1B.profile", "top_k = 11\n");
    char path[1300];
    snprintf(path, sizeof path, "%s/Fake-1B.profile", sub);
    assert(remove(path) == 0);
    assert(profile_resolve(&fake, dirs, 2, NULL, &st, err, sizeof err) == 0);
    assert(NUM(st, PK_TOP_K) == 11 && strstr(SRC(st, PK_TOP_K), "1B.profile"));
    settings_free(&st);
    // a per-model file that fails to parse is an error with its line
    write_file(sub, "1B.profile", "top_k = 11\nwat = 1\n");
    assert(profile_resolve(&fake, dirs, 2, NULL, &st, err, sizeof err) == -1);
    assert(strstr(err, "1B.profile:2: unknown key 'wat'"));
    // a per-model section for a preset the architecture profile does not define is an error
    write_file(sub, "1B.profile", "[preset zz]\ntemp = 1\n");
    assert(profile_resolve(&fake, dirs, 2, NULL, &st, err, sizeof err) == -1);
    assert(strstr(err, "preset 'zz'") && strstr(err, "1B.profile"));

    // no architecture profile: an error naming the architecture and the places looked at
    const char *only_empty[1] = {d2};
    assert(profile_resolve(&fake, only_empty, 1, NULL, &st, err, sizeof err) == -1);
    assert(strstr(err, "no profile for architecture 'fakearch'") && strstr(err, d2));
    // a GGUF with no architecture
    gguf none = {.kv = kvs, .n_kv = 0};
    assert(profile_resolve(&none, dirs, 2, NULL, &st, err, sizeof err) == -1);
    assert(strstr(err, "general.architecture"));

    // the GGUF layer alone: min_p and a wrongly typed key
    settings s2;
    settings_init(&s2);
    add_f32("general.sampling.min_p", 0.05f);
    settings_apply_gguf(&s2, &fake);
    assert(NUM(s2, PK_MIN_P) == (double)0.05f && strstr(SRC(s2, PK_MIN_P), "gguf general.sampling.min_p"));
    assert(NUM(s2, PK_TOP_K) == 40 && NUM(s2, PK_TEMP) == (double)0.5f);
    settings_free(&s2);
    printf("profile: ok\n");
    return 0;
}
