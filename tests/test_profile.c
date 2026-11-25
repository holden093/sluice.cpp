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
    assert(profile_resolve(&fake, dirs, 2, NULL, NULL, &st, err, sizeof err) == 0);
    assert(NUM(st, PK_TEMP) == (double)0.5f && strstr(SRC(st, PK_TEMP), "gguf general.sampling.temp"));
    assert(NUM(st, PK_TOP_K) == 30 && strstr(SRC(st, PK_TOP_K), "Fake-1B.profile [default]"));
    assert(NUM(st, PK_TOP_P) == (double)0.95 && strstr(SRC(st, PK_TOP_P), "fakearch.profile [default]") && !strstr(SRC(st, PK_TOP_P), "Fake-1B"));
    // the per-model plain value beats the architecture's plain one
    assert(NUM(st, PK_DRAFT_MAX) == 2 && strstr(SRC(st, PK_DRAFT_MAX), "Fake-1B.profile [default]") && NUM(st, PK_CACHE_MIB) == 6144 && !strcmp(SRC(st, PK_CACHE_MIB), "built-in fallback"));
    assert(!strcmp(st.v[PK_USER_PREFIX].str, "U\n") && !strcmp(st.v[PK_STOP_TOKENS].str, "<a>"));
    settings_free(&st);

    // a preset beats the GGUF and the per-model defaults; the per-model file's section of the same name beats the profile's
    assert(profile_resolve(&fake, dirs, 2, "p", NULL, &st, err, sizeof err) == 0);
    assert(NUM(st, PK_TEMP) == 0.3 && strstr(SRC(st, PK_TEMP), "fakearch.profile [preset p]"));
    assert(NUM(st, PK_TOP_P) == 0.85 && strstr(SRC(st, PK_TOP_P), "Fake-1B.profile [preset p]"));
    assert(NUM(st, PK_TOP_K) == 30 && strstr(SRC(st, PK_TOP_K), "Fake-1B.profile [default]"));
    // the chosen preset beats every plain value, the per-model plain draft_max = 2 included: a per-model file changes a preset only through its own [preset] section
    assert(NUM(st, PK_DRAFT_MAX) == 1 && strstr(SRC(st, PK_DRAFT_MAX), "fakearch.profile [preset p]") && NUM(st, PK_CACHE_MIB) == 8192);
    settings_free(&st);
    assert(profile_resolve(&fake, dirs, 2, "q", NULL, &st, err, sizeof err) == 0);
    assert(NUM(st, PK_TEMP) == 0.7 && NUM(st, PK_TOP_P) == (double)0.95);
    settings_free(&st);

    // unknown preset: an error listing the available ones
    assert(profile_resolve(&fake, dirs, 2, "nope", NULL, &st, err, sizeof err) == -1);
    assert(strstr(err, "unknown preset 'nope'") && strstr(err, "available: p, q"));

    // the per-model name: basename-finetune is tried first
    add_str("general.finetune", "tuned");
    assert(profile_resolve(&fake, dirs, 2, NULL, NULL, &st, err, sizeof err) == 0);
    assert(NUM(st, PK_TOP_K) == 31 && strstr(SRC(st, PK_TOP_K), "Fake-1B-tuned.profile"));
    settings_free(&st);
    fake.n_kv--;

    // size_label is the last name tried
    write_file(sub, "1B.profile", "top_k = 11\n");
    char path[1300];
    snprintf(path, sizeof path, "%s/Fake-1B.profile", sub);
    assert(remove(path) == 0);
    assert(profile_resolve(&fake, dirs, 2, NULL, NULL, &st, err, sizeof err) == 0);
    assert(NUM(st, PK_TOP_K) == 11 && strstr(SRC(st, PK_TOP_K), "1B.profile"));
    settings_free(&st);
    // a per-model file that fails to parse is an error with its line
    write_file(sub, "1B.profile", "top_k = 11\nwat = 1\n");
    assert(profile_resolve(&fake, dirs, 2, NULL, NULL, &st, err, sizeof err) == -1);
    assert(strstr(err, "1B.profile:2: unknown key 'wat'"));
    // a per-model section for a preset the architecture profile does not define is an error
    write_file(sub, "1B.profile", "[preset zz]\ntemp = 1\n");
    assert(profile_resolve(&fake, dirs, 2, NULL, NULL, &st, err, sizeof err) == -1);
    assert(strstr(err, "preset 'zz'") && strstr(err, "1B.profile"));

    // no architecture profile: an error naming the architecture and the places looked at
    const char *only_empty[1] = {d2};
    assert(profile_resolve(&fake, only_empty, 1, NULL, NULL, &st, err, sizeof err) == -1);
    assert(strstr(err, "no profile for architecture 'fakearch'") && strstr(err, d2));
    // a GGUF with no architecture
    gguf none = {.kv = kvs, .n_kv = 0};
    assert(profile_resolve(&none, dirs, 2, NULL, NULL, &st, err, sizeof err) == -1);
    assert(strstr(err, "general.architecture"));


    // ---- the config file: same syntax, its own keys, [model NAME] sections
    static const char *cfg_good =
        "# my settings\n"
        "model = ~/models/x.gguf\n"
        "preset = coder\n"
        "temp = 0.4\n"
        "presence_penalty = 0.5\n"
        "cache_mib = 4096\n"
        "ctx = 8192\n"
        "device = cpu\n"
        "tools = ask\n"
        "tools_max_calls = 3\n"
        "tui_mouse = off\n"
        "mem_target_gib = 12.5\n"
        "[model Fake-1B]\n"
        "temp = 0.9\n"
        "ctx = 4096\n"
        "[model 1B]\n"
        "temp = 0.1\n"
        "top_k = 7\n"
        "ctx = 2048\n"
        "[model Other]\n"
        "temp = 0.01\n";
    profile *cf = config_parse(cfg_good, "cfg", err, sizeof err);
    if (!cf) fprintf(stderr, "%s\n", err);
    assert(cf);
    char names[3][512];
    cfgvals cv;
    // top level only (no model names): the line of each value is its source
    config_effective(cf, NULL, 0, &cv);
    assert(cv.v[CK_TEMP].set && cv.v[CK_TEMP].num == 0.4 && !strcmp(cv.v[CK_TEMP].src, "config cfg:4"));
    assert(!strcmp(cv.v[CK_PRESET].str, "coder") && cv.v[CK_PRESENCE].num == 0.5 && cv.v[CK_CACHE_MIB].num == 4096 && cv.v[CK_CTX].num == 8192);
    assert(!strcmp(cv.v[CK_DEVICE].str, "cpu") && !strcmp(cv.v[CK_TOOLS].str, "ask") && cv.v[CK_TOOLS_MAX_CALLS].num == 3 && cv.v[CK_TUI_MOUSE].set && cv.v[CK_TUI_MOUSE].num == 0);
    assert(cv.v[CK_MEM_TARGET_GIB].num == 12.5 && !cv.v[CK_TOP_K].set && !cv.v[CK_STATUS].set && !cv.v[CK_BATCH].set);
    const char *home = getenv("HOME");
    char want_model[1100];
    snprintf(want_model, sizeof want_model, "%s/models/x.gguf", home ? home : "~");
    assert(!strcmp(cv.v[CK_MODEL].str, want_model));
    cfgvals_free(&cv);
    // the fake GGUF is Fake-1B / 1B: both sections match, the more specific one (basename) wins where both set a key
    snprintf(names[0], 512, "Fake-1B");
    snprintf(names[1], 512, "1B");
    config_effective(cf, (const char(*)[512])names, 2, &cv);
    assert(cv.v[CK_TEMP].num == 0.9 && !strcmp(cv.v[CK_TEMP].src, "config cfg:14"));
    assert(cv.v[CK_TOP_K].num == 7 && !strcmp(cv.v[CK_TOP_K].src, "config cfg:18") && cv.v[CK_CTX].num == 4096 && cv.v[CK_CACHE_MIB].num == 4096);
    cfgvals_free(&cv);
    snprintf(names[0], 512, "Nothing");
    config_effective(cf, (const char(*)[512])names, 1, &cv);
    assert(cv.v[CK_TEMP].num == 0.4); // no section matches: the top level stays
    cfgvals_free(&cv);
    profile_free(cf);
    {
        gguf probe = {.kv = kvs, .n_kv = 0};
        add_str("general.basename", "Fake-1B");
        add_str("general.finetune", "tuned");
        add_str("general.size_label", "1B");
        probe.n_kv = fake.n_kv;
        char nm[3][512];
        assert(profile_model_names(&probe, nm) == 3 && !strcmp(nm[0], "Fake-1B-tuned") && !strcmp(nm[1], "Fake-1B") && !strcmp(nm[2], "1B"));
        fake.n_kv -= 3;
    }

    // every error carries FILE:LINE; a typo is an error, not ignored
    char e2[512];
#define CFG_ERR(text, want) do { profile *q = config_parse(text, "c.conf", e2, sizeof e2); if (q || !strstr(e2, want)) { fprintf(stderr, "config text:\n%s\nwanted '%s', got '%s'\n", text, want, q ? "success" : e2); assert(0); } } while (0)
    CFG_ERR("tmep = 1\n", "c.conf:1: unknown key 'tmep'");
    CFG_ERR("\n\ntemp = 1\ntemp = 2\n", "c.conf:4: duplicate key 'temp'");
    CFG_ERR("temp = hot\n", "c.conf:1: temp: 'hot' is not a number");
    CFG_ERR("device = tpu\n", "c.conf:1: device: 'tpu' must be one of gpu|cpu");
    CFG_ERR("tools = yes\n", "tools: 'yes' must be one of off|ask|auto");
    CFG_ERR("tools_i = maybe\n", "tools_i: 'maybe' must be one of off|ask|auto");
    CFG_ERR("ctx = 0\n", "c.conf:1: ctx: '0' must be at least 1");
    CFG_ERR("threads = 2.5\n", "threads: '2.5' must be a whole number");
    CFG_ERR("mem_target_gib = -1\n", "mem_target_gib: '-1' must not be negative");
    CFG_ERR("status = auto\n", "status: 'auto' must be on or off");
    CFG_ERR("[preset a]\n", "c.conf:1: unknown section '[preset a]'");
    CFG_ERR("[model ]\n", "c.conf:1: model name missing");
    CFG_ERR("[model A]\n[model A]\n", "c.conf:2: duplicate model 'A'");
    CFG_ERR("[model A]\nmodel = x.gguf\n", "c.conf:2: model is not allowed in a [model] section");
    CFG_ERR("[model A]\ntemp = 1\ntemp = 2\n", "c.conf:3: duplicate key 'temp'");
    CFG_ERR("chat.user_prefix = x\n", "unknown key 'chat.user_prefix'"); // profile keys are not config keys
    CFG_ERR("presence = 1\n", "unknown key 'presence'"); // the name is the flag's: presence_penalty
    // range checks: the same limits for every whole number (they become int), file and line named
    CFG_ERR("ctx = 3e9\n", "c.conf:1: ctx: '3e9' must be at most 2147483647");
    CFG_ERR("ctx = 1e12\n", "ctx: '1e12' must be at most");
    CFG_ERR("batch = 2147483648\n", "batch: '2147483648' must be at most 2147483647");
    CFG_ERR("threads = 99999999999\n", "threads: '99999999999' must be at most");
    CFG_ERR("tools_max_calls = 0\n", "tools_max_calls: '0' must be at least 1");
    CFG_ERR("tools_max_calls = 5000000000\n", "tools_max_calls: '5000000000' must be at most");
    CFG_ERR("top_k = 1e10\n", "top_k: '1e10' must be at most 2147483647");
    CFG_ERR("cache_mib = 1e12\n", "cache_mib: '1e12' must be at most 1073741824");
    CFG_ERR("mem_target_gib = 1e9\n", "mem_target_gib: '1e9' must be at most 1048576");
    CFG_ERR("draft_max = 63\n", "draft_max: '63' must be at most 62");
    CFG_ERR("[model A]\nctx = 3e9\n", "c.conf:2: ctx: '3e9' must be at most");
    // per-run options, test switches and --tools-root are refused with the reason, not "unknown"
    CFG_ERR("tokens = 5\n", "c.conf:1: 'tokens' is a per-run option; give it on the command line");
    CFG_ERR("p = hi\n", "'p' is a per-run option");
    CFG_ERR("n = 5\n", "'n' is a per-run option");
    CFG_ERR("seed = 5\n", "'seed' is a per-run option");
    CFG_ERR("dump_logits = f\n", "'dump_logits' is a per-run option");
    CFG_ERR("prompt_cache = f\n", "'prompt_cache' is a per-run option");
    CFG_ERR("warm_tokens = 3\n", "'warm_tokens' is a per-run option");
    CFG_ERR("system = hi\n", "'system' is a per-run option");
    CFG_ERR("stats = on\n", "'stats' is a per-run option");
    CFG_ERR("ignore_eos = on\n", "'ignore_eos' is a test or benchmark switch");
    CFG_ERR("bench_fill_context = 5\n", "'bench_fill_context' is a test or benchmark switch");
    CFG_ERR("tools_root = /\n", "'tools_root' is a per-run option (it widens what the model may read)");
    CFG_ERR("[model A]\ntokens = 5\n", "c.conf:2: 'tokens' is a per-run option");
#undef CFG_ERR
    // an empty file and one of only comments are fine
    {
        profile *q = config_parse("\n# nothing\n", "c.conf", e2, sizeof e2);
        assert(q);
        profile_free(q);
    }

    // config_load: an explicit missing file is an error, a missing default file is silent, XDG_CONFIG_HOME picks the default, a parse error names FILE:LINE
    {
        char dir[1100], cpath[1200], used[1300];
        snprintf(dir, sizeof dir, "%s/xdg", work);
        mkdir(dir, 0755);
        snprintf(cpath, sizeof cpath, "%s/sluice", dir);
        mkdir(cpath, 0755);
        profile *q = NULL;
        setenv("XDG_CONFIG_HOME", dir, 1);
        char old[1300];
        snprintf(old, sizeof old, "%s/sluice/config", dir);
        remove(old); // left by an earlier run
        assert(config_load(NULL, used, sizeof used, &q, e2, sizeof e2) == 1 && !q); // nothing there: silent
        write_file(cpath, "config", "temp = 0.3\n");
        assert(config_load(NULL, used, sizeof used, &q, e2, sizeof e2) == 0 && q);
        snprintf(cpath, sizeof cpath, "%s/sluice/config", dir);
        assert(!strcmp(used, cpath));
        profile_free(q);
        q = NULL;
        snprintf(cpath, sizeof cpath, "%s/none", dir);
        assert(config_load(cpath, used, sizeof used, &q, e2, sizeof e2) == -1 && strstr(e2, "cannot read config file") && strstr(e2, "none") && !q);
        write_file(dir, "bad", "temp = 1\nwat = 2\n");
        snprintf(cpath, sizeof cpath, "%s/bad", dir);
        assert(config_load(cpath, used, sizeof used, &q, e2, sizeof e2) == -1 && strstr(e2, "bad:2: unknown key 'wat'"));
        unsetenv("XDG_CONFIG_HOME");
    }

    // layers: the config sits above the plain values (profile, GGUF, per-model) and below a chosen preset; its source is "config FILE:LINE"
    {
        write_file(sub, "Fake-1B.profile", "top_k = 30\ndraft_max = 2\n[preset p]\ntop_p = 0.85\n");
        profile *c2 = config_parse("temp = 0.45\ntop_k = 9\ndraft_max = 5\ntop_p = 0.5\n", "my.conf", e2, sizeof e2);
        assert(c2);
        cfgvals cc;
        config_effective(c2, NULL, 0, &cc);
        // no preset: the config beats the architecture profile, the GGUF (temp 0.5, top_k 40) and the per-model profile (top_k 30, draft_max 2)
        assert(profile_resolve(&fake, dirs, 2, NULL, &cc, &st, err, sizeof err) == 0);
        assert(NUM(st, PK_TEMP) == 0.45 && !strcmp(SRC(st, PK_TEMP), "config my.conf:1"));
        assert(NUM(st, PK_TOP_K) == 9 && !strcmp(SRC(st, PK_TOP_K), "config my.conf:2"));
        assert(NUM(st, PK_DRAFT_MAX) == 5 && !strcmp(SRC(st, PK_DRAFT_MAX), "config my.conf:3"));
        assert(NUM(st, PK_MIN_P) == 0 && strstr(SRC(st, PK_MIN_P), "fakearch.profile [default]")); // a key the config does not name keeps the lower layers
        settings_free(&st);
        // preset p: it sets temp, top_p, draft_max, cache_mib and beats the config there; top_k (not in the preset) stays the config's
        assert(profile_resolve(&fake, dirs, 2, "p", &cc, &st, err, sizeof err) == 0);
        assert(NUM(st, PK_TEMP) == 0.3 && strstr(SRC(st, PK_TEMP), "[preset p]"));
        assert(NUM(st, PK_TOP_P) == 0.85 && strstr(SRC(st, PK_TOP_P), "Fake-1B.profile [preset p]"));
        assert(NUM(st, PK_DRAFT_MAX) == 1 && strstr(SRC(st, PK_DRAFT_MAX), "[preset p]"));
        assert(NUM(st, PK_TOP_K) == 9 && !strcmp(SRC(st, PK_TOP_K), "config my.conf:2"));
        settings_free(&st);
        // preset q sets only temp: the config's top_p, top_k, draft_max stay
        assert(profile_resolve(&fake, dirs, 2, "q", &cc, &st, err, sizeof err) == 0);
        assert(NUM(st, PK_TEMP) == 0.7 && NUM(st, PK_TOP_P) == 0.5 && NUM(st, PK_TOP_K) == 9 && NUM(st, PK_DRAFT_MAX) == 5);
        settings_free(&st);
        cfgvals_free(&cc);
        profile_free(c2);

        // the preset the config names is a default below the config's own values; a preset chosen at run time is above the config
        profile *c3 = config_parse("preset = p\ntemp = 0.45\n[model Fake-1B]\ncache_mib = 5000\n", "my.conf", e2, sizeof e2);
        assert(c3);
        snprintf(names[0], 512, "Fake-1B");
        config_effective(c3, (const char(*)[512])names, 1, &cc);
        assert(profile_resolve(&fake, dirs, 2, NULL, &cc, &st, err, sizeof err) == 0);
        assert(NUM(st, PK_TEMP) == 0.45 && !strcmp(SRC(st, PK_TEMP), "config my.conf:2")); // the config's temp beats preset p's 0.3
        assert(NUM(st, PK_CACHE_MIB) == 5000 && !strcmp(SRC(st, PK_CACHE_MIB), "config my.conf:4")); // and so does a [model] value over preset p's 8192
        assert(NUM(st, PK_TOP_P) == 0.85 && strstr(SRC(st, PK_TOP_P), "Fake-1B.profile [preset p]")); // keys the config does not set come from the named preset
        assert(NUM(st, PK_DRAFT_MAX) == 1 && strstr(SRC(st, PK_DRAFT_MAX), "[preset p]")); // the preset beats the plain per-model draft_max
        settings_free(&st);
        // -P q: above the config where q sets a key (temp), the config's own value elsewhere; p's values are gone but q does not set top_p, so p (the config's preset) still shows there
        assert(profile_resolve(&fake, dirs, 2, "q", &cc, &st, err, sizeof err) == 0);
        assert(NUM(st, PK_TEMP) == 0.7 && strstr(SRC(st, PK_TEMP), "[preset q]") && NUM(st, PK_CACHE_MIB) == 5000 && NUM(st, PK_TOP_P) == 0.85);
        settings_free(&st);
        // -P p (the same preset): now it is chosen, so it beats the config's temp
        assert(profile_resolve(&fake, dirs, 2, "p", &cc, &st, err, sizeof err) == 0);
        assert(NUM(st, PK_TEMP) == 0.3 && strstr(SRC(st, PK_TEMP), "[preset p]") && NUM(st, PK_CACHE_MIB) == 8192);
        settings_free(&st);
        cfgvals_free(&cc);
        profile_free(c3);
        // a preset the config names that the profile does not have: an error naming the config line
        profile *c4 = config_parse("temp = 1\npreset = nope\n", "my.conf", e2, sizeof e2);
        assert(c4);
        config_effective(c4, NULL, 0, &cc);
        assert(profile_resolve(&fake, dirs, 2, NULL, &cc, &st, err, sizeof err) == -1);
        assert(strstr(err, "config my.conf:2: unknown preset 'nope'") && strstr(err, "available: p, q"));
        cfgvals_free(&cc);
        profile_free(c4);
    }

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
