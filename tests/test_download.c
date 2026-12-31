// Unit tests for sluice-download: SHA-256 NIST vectors, config.json parser + refusals,
// tilde/path helpers, local-only & direct URL fetch, resume, tamper, fallback.
#define _POSIX_C_SOURCE 200809L

#include "catalog.h"
#include "fetch.h"
#include "sha256.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void sha256_str(const char *s, char hex[DL_SHA256_HEX_SIZE]) {
    dl_sha256_ctx ctx;
    uint8_t digest[DL_SHA256_DIGEST_SIZE];
    dl_sha256_init(&ctx);
    dl_sha256_update(&ctx, s, strlen(s));
    dl_sha256_final(&ctx, digest);
    dl_sha256_to_hex(digest, hex);
}

static void write_file_bytes(const char *path, const void *data, size_t len) {
    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    if (len > 0) {
        assert(fwrite(data, 1, len, fp) == len);
    }
    assert(fclose(fp) == 0);
}

static int file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0;
}

static void expect_load_fail(const char *path, const char *json, const char *label) {
    dl_catalog cat;
    char err[512];
    write_file_bytes(path, json, strlen(json));
    int rc = dl_catalog_load(path, &cat, err, sizeof(err));
    if (rc == 0) {
        fprintf(stderr, "FAIL: expected load failure for '%s'\n", label);
        dl_catalog_free(&cat);
        abort();
    }
}

static void test_sha256_vectors(void) {
    char hex[DL_SHA256_HEX_SIZE];

    // NIST FIPS 180-4 vectors
    sha256_str("", hex);
    assert(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);

    sha256_str("abc", hex);
    assert(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);

    sha256_str("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", hex);
    assert(strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0);

    // Multi-block streaming split across block boundaries (1,000,000 'a' bytes).
    dl_sha256_ctx ctx;
    uint8_t digest[DL_SHA256_DIGEST_SIZE];
    dl_sha256_init(&ctx);
    char chunk[1000];
    memset(chunk, 'a', sizeof(chunk));
    for (int i = 0; i < 1000; i++) {
        dl_sha256_update(&ctx, chunk, sizeof(chunk));
    }
    dl_sha256_final(&ctx, digest);
    dl_sha256_to_hex(digest, hex);
    assert(strcmp(hex, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0") == 0);

    assert(dl_sha256_is_valid_hex(hex) == 1);
    assert(dl_sha256_is_valid_hex("xyz") == 0);
    assert(dl_sha256_is_valid_hex("0123") == 0);
    printf("sha256 NIST vectors: ok\n");
}

static void test_catalog_real_and_refusals(const char *work, const char *real_catalog) {
    dl_catalog cat;
    char err[512];

    assert(dl_catalog_load(real_catalog, &cat, err, sizeof(err)) == 0);
    assert(cat.version == 1);
    assert(cat.default_model != NULL && strcmp(cat.default_model, "qwen4-xe2-q3l-d8") == 0);
    assert(cat.models_dir != NULL && strcmp(cat.models_dir, "models") == 0);
    assert(cat.server.has_unix && cat.server.unix_enabled == 1 && cat.server.unix_path == NULL);
    assert(cat.server.has_host && strcmp(cat.server.host, "127.0.0.1") == 0);
    assert(cat.server.has_port && cat.server.port == 8080);
    assert(cat.server.has_idle_release && fabs(cat.server.idle_release - 300.0) < 1e-9);
    assert(cat.server.has_grow_background && cat.server.grow_background == 1);
    assert(cat.server.has_preload_hot && cat.server.preload_hot == 1);
    assert(cat.server.has_queue && cat.server.queue == 4);
    assert(cat.count == 4u);

    const dl_entry *e = dl_catalog_find(&cat, "qwen4-xe2-q3l-d8");
    assert(e != NULL);
    assert(strcmp(e->model, "qwen4-35b-a3b") == 0);
    assert(strcmp(e->profile, "qwen4exp") == 0);
    assert(strcmp(e->runs_on, "gpu-cpu") == 0);
    assert(strcmp(e->filename, "Qwen4-35B-A3B-XE2-Q3_L-D8.sluice") == 0);
    assert(strcmp(e->repo, "holden093/Qwen4-35B-A3B-XE2") == 0);
    assert(strcmp(e->revision, "main") == 0);
    assert(e->has_size && e->size == 18026283776ULL && e->has_sha256);
    assert(e->table != NULL && strcmp(e->table, "qwen4-ple-bf16") == 0);
    assert(e->mmproj != NULL && strcmp(e->mmproj, "qwen4-mmproj-bf16") == 0);
    assert(e->settings.has_ctx_size && e->settings.ctx_size == 32768);
    assert(e->settings.has_batch_size && e->settings.batch_size == 2048);
    assert(e->settings.has_cache_mib && e->settings.cache_mib == 8192);
    assert(e->settings.has_draft_max && e->settings.draft_max == 1);
    assert(e->settings.has_think && e->settings.think == 1);
    assert(e->settings.has_effort && strcmp(e->settings.effort, "high") == 0);
    assert(e->settings.has_temp && fabs(e->settings.temp - 1.0) < 1e-9);
    assert(e->settings.has_top_p && fabs(e->settings.top_p - 0.95) < 1e-9);
    assert(e->settings.has_top_k && e->settings.top_k == 20);
    assert(e->settings.has_min_p && fabs(e->settings.min_p - 0.0) < 1e-9);
    assert(e->settings.has_presence_penalty && fabs(e->settings.presence_penalty - 0.0) < 1e-9);
    assert(e->npresets == 2u);
    const dl_preset *thinking = dl_preset_find(e, "thinking");
    assert(thinking != NULL && thinking->settings.has_think && thinking->settings.think == 1);
    assert(thinking->settings.has_effort && strcmp(thinking->settings.effort, "high") == 0);
    assert(thinking->settings.has_temp && fabs(thinking->settings.temp - 1.0) < 1e-9);
    assert(thinking->settings.has_top_p && fabs(thinking->settings.top_p - 0.95) < 1e-9);
    const dl_preset *non_thinking = dl_preset_find(e, "non-thinking");
    assert(non_thinking != NULL && non_thinking->settings.has_think && non_thinking->settings.think == 0);
    assert(non_thinking->settings.has_temp && fabs(non_thinking->settings.temp - 0.7) < 1e-9);
    assert(non_thinking->settings.has_top_p && fabs(non_thinking->settings.top_p - 0.8) < 1e-9);
    assert(non_thinking->settings.has_presence_penalty && fabs(non_thinking->settings.presence_penalty - 1.5) < 1e-9);
    assert(dl_preset_find(e, "missing") == NULL);

    const dl_entry *q4 = dl_catalog_find(&cat, "qwen4-xe2-q4-d8");
    assert(q4 != NULL && strcmp(q4->filename, "Qwen4-35B-A3B-XE2-Q4-D8.sluice") == 0);
    assert(q4->has_size && q4->size == 21767602944ULL && q4->has_sha256);
    assert(q4->table != NULL && strcmp(q4->table, "qwen4-ple-bf16") == 0);
    assert(q4->mmproj != NULL && strcmp(q4->mmproj, "qwen4-mmproj-bf16") == 0);
    assert(dl_preset_find(q4, "thinking") != NULL && dl_preset_find(q4, "non-thinking") != NULL);
    assert(dl_catalog_find(&cat, "qwen4-xe2-q3m-d4") == NULL);
    const dl_entry *tbl = dl_catalog_find(&cat, "qwen4-ple-bf16");
    assert(tbl != NULL && tbl->kind != NULL && strcmp(tbl->kind, "table") == 0);
    assert(tbl->size == 40960921600ULL);
    assert(tbl->table == NULL && tbl->mmproj == NULL && tbl->npresets == 0u);
    assert(tbl->profile != NULL && strcmp(tbl->profile, "qwen4exp") == 0);
    const dl_entry *mm = dl_catalog_find(&cat, "qwen4-mmproj-bf16");
    assert(mm != NULL && mm->kind != NULL && strcmp(mm->kind, "mmproj") == 0);
    assert(mm->filename != NULL && strcmp(mm->filename, "Qwen4-35B-A3B-mmproj-BF16.gguf") == 0);
    assert(mm->has_size && mm->size == 902821920ULL && mm->has_sha256);
    assert(mm->table == NULL && mm->mmproj == NULL && mm->npresets == 0u);
    assert(mm->profile != NULL && strcmp(mm->profile, "qwen4exp") == 0);
    dl_catalog_free(&cat);

    char bad_path[1024];
    snprintf(bad_path, sizeof(bad_path), "%s/bad_config.json", work);

    // Non-object root, bad JSON, legacy INI catalog, missing/bad version.
    expect_load_fail(bad_path, "[]", "array root");
    expect_load_fail(bad_path, "{broken", "syntax error");
    expect_load_fail(bad_path, "[entry legacy]\nmodel = a\n", "legacy ini format");
    expect_load_fail(bad_path, "{}", "missing version");
    expect_load_fail(bad_path, "{\"version\": 2}", "version 2");
    expect_load_fail(bad_path, "{\"version\": \"1\"}", "string version");
    expect_load_fail(bad_path, "{\"version\": 1, \"extra\": true}", "unknown root key");
    expect_load_fail(bad_path, "{\"version\": 1, \"version\": 1}", "duplicate root key");

    // Server validation failures.
    expect_load_fail(bad_path, "{\"version\": 1, \"server\": {\"bogus\": 1}}", "unknown server key");
    expect_load_fail(bad_path, "{\"version\": 1, \"server\": {\"port\": 0}}", "port 0");
    expect_load_fail(bad_path, "{\"version\": 1, \"server\": {\"port\": 70000}}", "port too large");
    expect_load_fail(bad_path, "{\"version\": 1, \"server\": {\"unix\": 123}}", "unix wrong type");
    expect_load_fail(bad_path, "{\"version\": 1, \"server\": {\"queue\": true}}", "bool for int");

    // Entry validation failures.
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"evil\":{\"model\":\"../escape\",\"filename\":\"a.sluice\","
        "\"repo\":\"o/r\",\"revision\":\"r1\",\"remote_path\":\"a.sluice\",\"size\":3,"
        "\"sha256\":\"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\"}}}",
        "model traversal");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"evil\":{\"model\":\"safe\",\"filename\":\"sub/escape.sluice\","
        "\"repo\":\"o/r\",\"revision\":\"r1\",\"remote_path\":\"a.sluice\",\"size\":3,"
        "\"sha256\":\"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\"}}}",
        "filename slash");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"evil\":{\"model\":\"safe\",\"filename\":\"a.sluice\","
        "\"repo\":\"o/r\",\"revision\":\"r1\",\"remote_path\":\"../secret\",\"size\":3,"
        "\"sha256\":\"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\"}}}",
        "remote_path traversal");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"evil\":{\"model\":\"safe\",\"filename\":\"a.sluice\","
        "\"repo\":\"o/r\",\"revision\":\"r1\",\"remote_path\":\"a.sluice\",\"size\":3,"
        "\"sha256\":\"not-a-sha\"}}}",
        "bad sha256");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"evil\":{\"model\":\"safe\",\"filename\":\"a.sluice\","
        "\"url\":\"ftp://example.com/a.sluice\",\"size\":3,"
        "\"sha256\":\"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\"}}}",
        "bad url scheme");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"evil\":{\"model\":\"safe\",\"filename\":\"a.sluice\","
        "\"url\":\"file://evilhost/a.sluice\",\"size\":3,"
        "\"sha256\":\"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\"}}}",
        "file:// non-empty host");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"evil\":{\"model\":\"safe\",\"filename\":\"a.sluice\","
        "\"url\":\"https://example.com/a.sluice\",\"repo\":\"o/r\",\"revision\":\"r1\","
        "\"remote_path\":\"a.sluice\",\"size\":3,"
        "\"sha256\":\"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\"}}}",
        "both url and repo");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"evil\":{\"model\":\"safe\",\"filename\":\"a.sluice\","
        "\"url\":\"https://example.com/a.sluice\"}}}",
        "downloadable url missing size/sha256");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"a\":{\"model\":\"safe\",\"filename\":\"a.sluice\","
        "\"repo\":\"o/r\",\"revision\":\"r1\",\"remote_path\":\"a.sluice\",\"size\":3,"
        "\"sha256\":\"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\","
        "\"table\":\"nonexistent\"}}}",
        "missing table ref");
    expect_load_fail(bad_path,
        "{\"version\":1,\"default_model\":\"nope\",\"models\":{\"a\":{\"path\":\"/tmp/x.sluice\"}}}",
        "missing default_model");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"a\":{\"path\":\"/tmp/x.sluice\",\"unknown_entry_key\":1}}}",
        "unknown entry key");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"a\":{\"path\":\"/tmp/x.sluice\",\"settings\":{\"bad_key\":1}}}}",
        "unknown settings key");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"a\":{\"path\":\"/tmp/x.sluice\",\"presets\":{\"p\":{\"bad\":1}}}}}",
        "unknown preset key");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"a\":{\"path\":\"/tmp/x.sluice\",\"settings\":{\"lora\":[123]}}}}",
        "lora non-string item");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"a\":{\"path\":\"/tmp/x.sluice\",\"sha256\":\"bad\"}}}",
        "local entry invalid optional sha256");

    // Family validation failures: unknown key, missing files, invalid mmproj ref, duplicate across families & models.
    expect_load_fail(bad_path,
        "{\"version\":1,\"families\":{\"f\":{\"bogus\":1,\"files\":{}}}}",
        "unknown family key");
    expect_load_fail(bad_path,
        "{\"version\":1,\"families\":{\"f\":{\"profile\":\"p\"}}}",
        "family missing files");
    expect_load_fail(bad_path,
        "{\"version\":1,\"families\":{\"f\":{\"files\":[]}}}",
        "family files not object");
    expect_load_fail(bad_path,
        "{\"version\":1,\"families\":{\"../bad\":{\"files\":{}}}}",
        "invalid family name");
    expect_load_fail(bad_path,
        "{\"version\":1,\"families\":{\"f\":{\"mmproj\":\"sub/mm\",\"files\":{\"a\":{\"path\":\"/tmp/a.sluice\"}}}}}",
        "family invalid mmproj segment");
    expect_load_fail(bad_path,
        "{\"version\":1,\"families\":{\"f\":{\"mmproj\":\"missing-mm\",\"files\":{\"a\":{\"path\":\"/tmp/a.sluice\"}}}}}",
        "family unknown mmproj ref");
    expect_load_fail(bad_path,
        "{\"version\":1,\"families\":{\"f\":{\"mmproj\":\"fam-mm\",\"files\":{\"fam-mm\":{\"kind\":\"mmproj\",\"path\":\"/tmp/mm.gguf\"},\"a\":{\"path\":\"/tmp/a.sluice\",\"mmproj\":\"missing-file-mm\"}}}}}",
        "family entry broken mmproj override");
    expect_load_fail(bad_path,
        "{\"version\":1,\"families\":{\"f\":{\"files\":{\"self-mm\":{\"kind\":\"mmproj\",\"path\":\"/tmp/mm.gguf\",\"mmproj\":\"self-mm\"}}}}}",
        "entry self mmproj ref");
    expect_load_fail(bad_path,
        "{\"version\":1,\"families\":{\"f\":{\"presets\":{\"../bad\":{\"think\":true}},\"files\":{\"a\":{\"path\":\"/tmp/a.sluice\"}}}}}",
        "family invalid preset name");
    expect_load_fail(bad_path,
        "{\"version\":1,\"models\":{\"a\":{\"path\":\"/tmp/x.sluice\",\"settings\":{\"vision_device\":\"gpu\"}}}}",
        "invalid vision_device value");
    expect_load_fail(bad_path,
        "{\"version\":1,\"families\":{\"f\":{\"files\":{\"dup\":{\"path\":\"/tmp/a.sluice\"}}}},\"models\":{\"dup\":{\"path\":\"/tmp/b.sluice\"}}}",
        "duplicate entry across families and models");

    // Family inheritance & per-file partial override (settings + presets + mmproj + model name).
    const char *fam_json =
        "{"
        "  \"version\": 1,"
        "  \"families\": {"
        "    \"fam1\": {"
        "      \"profile\": \"qwen4exp\","
        "      \"runs_on\": \"gpu-cpu\","
        "      \"table\": \"fam-tbl\","
        "      \"mmproj\": \"fam-mm\","
        "      \"settings\": { \"cache_mib\": 8192, \"temp\": 1.0, \"top_k\": 20, \"vision_device\": \"auto\" },"
        "      \"presets\": {"
        "        \"thinking\": { \"think\": true, \"temp\": 1.0, \"top_p\": 0.95 },"
        "        \"non-thinking\": { \"think\": false, \"temp\": 0.7 }"
        "      },"
        "      \"files\": {"
        "        \"fam-m1\": {"
        "          \"path\": \"/tmp/m1.sluice\","
        "          \"settings\": { \"cache_mib\": 4096 },"
        "          \"presets\": { \"thinking\": { \"temp\": 0.9 }, \"custom\": { \"top_k\": 5 } }"
        "        },"
        "        \"fam-m2\": {"
        "          \"filename\": \"m2.sluice\","
        "          \"url\": \"https://example.com/m2.sluice\","
        "          \"size\": 3,"
        "          \"sha256\": \"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\","
        "          \"mmproj\": \"fam-mm2\","
        "          \"settings\": { \"vision_device\": \"cpu\" }"
        "        },"
        "        \"fam-m3\": {"
        "          \"model\": \"explicit-model\","
        "          \"filename\": \"m3.sluice\","
        "          \"url\": \"https://example.com/m3.sluice\","
        "          \"size\": 3,"
        "          \"sha256\": \"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\","
        "          \"mmproj\": \"other-mm\""
        "        },"
        "        \"fam-tbl\": { \"kind\": \"table\", \"path\": \"/tmp/tbl.gguf\" },"
        "        \"fam-mm\":  { \"kind\": \"mmproj\", \"path\": \"/tmp/mm.gguf\" },"
        "        \"fam-mm2\": { \"kind\": \"mmproj\", \"path\": \"/tmp/mm2.gguf\" }"
        "      }"
        "    },"
        "    \"fam2\": {"
        "      \"files\": {"
        "        \"other-mm\": { \"kind\": \"mmproj\", \"path\": \"/tmp/other-mm.gguf\" }"
        "      }"
        "    }"
        "  }"
        "}";
    write_file_bytes(bad_path, fam_json, strlen(fam_json));
    assert(dl_catalog_load(bad_path, &cat, err, sizeof(err)) == 0);
    const dl_entry *fm1 = dl_catalog_find(&cat, "fam-m1");
    assert(fm1 != NULL && strcmp(fm1->table, "fam-tbl") == 0 && strcmp(fm1->mmproj, "fam-mm") == 0);
    assert(fm1->settings.has_cache_mib && fm1->settings.cache_mib == 4096);
    assert(fm1->settings.has_temp && fabs(fm1->settings.temp - 1.0) < 1e-9);
    assert(fm1->settings.has_top_k && fm1->settings.top_k == 20);
    assert(fm1->settings.has_vision_device && strcmp(fm1->settings.vision_device, "auto") == 0);
    const dl_preset *fmt = dl_preset_find(fm1, "thinking");
    assert(fmt != NULL && fmt->settings.has_think && fmt->settings.think == 1);
    assert(fmt->settings.has_temp && fabs(fmt->settings.temp - 0.9) < 1e-9);
    assert(fmt->settings.has_top_p && fabs(fmt->settings.top_p - 0.95) < 1e-9);
    assert(dl_preset_find(fm1, "non-thinking") != NULL);
    assert(dl_preset_find(fm1, "custom") != NULL);
    const dl_entry *fm2 = dl_catalog_find(&cat, "fam-m2");
    assert(fm2 != NULL && fm2->model != NULL && strcmp(fm2->model, "fam1") == 0);
    assert(fm2->mmproj != NULL && strcmp(fm2->mmproj, "fam-mm2") == 0);
    assert(fm2->settings.has_vision_device && strcmp(fm2->settings.vision_device, "cpu") == 0);
    const dl_entry *fm3 = dl_catalog_find(&cat, "fam-m3");
    assert(fm3 != NULL && fm3->model != NULL && strcmp(fm3->model, "explicit-model") == 0);
    assert(fm3->mmproj != NULL && strcmp(fm3->mmproj, "other-mm") == 0);
    const dl_entry *fmm = dl_catalog_find(&cat, "fam-mm");
    assert(fmm != NULL && strcmp(fmm->kind, "mmproj") == 0 && fmm->mmproj == NULL && fmm->table == NULL && fmm->npresets == 0u);
    dl_catalog_free(&cat);

    // Valid custom config with unix string path, lora string & array, local-only entry, and ~ expansion.
    const char *custom_json =
        "{"
        "  \"version\": 1,"
        "  \"models_dir\": \"~/my-models\","
        "  \"server\": { \"unix\": \"/tmp/custom-sluice.sock\", \"port\": 9090 },"
        "  \"models\": {"
        "    \"local-a\": {"
        "      \"path\": \"~/weights/a.sluice\","
        "      \"settings\": { \"lora\": \"~/lora/one.gguf\", \"preset\": \"fast\" },"
        "      \"presets\": { \"fast\": { \"lora\": [\"l1.gguf\", \"l2.gguf\"], \"think\": false } }"
        "    }"
        "  }"
        "}";
    write_file_bytes(bad_path, custom_json, strlen(custom_json));
    assert(dl_catalog_load(bad_path, &cat, err, sizeof(err)) == 0);
    assert(cat.server.has_unix && cat.server.unix_enabled == 1);
    assert(cat.server.unix_path != NULL && strcmp(cat.server.unix_path, "/tmp/custom-sluice.sock") == 0);
    const dl_entry *la = dl_catalog_find(&cat, "local-a");
    assert(la != NULL && !la->has_size && !la->has_sha256);
    assert(la->settings.has_lora && la->settings.nlora == 1u && strcmp(la->settings.lora[0], "~/lora/one.gguf") == 0);
    const dl_preset *fp = dl_preset_find(la, "fast");
    assert(fp != NULL && fp->settings.has_lora && fp->settings.nlora == 2u);
    assert(strcmp(fp->settings.lora[0], "l1.gguf") == 0 && strcmp(fp->settings.lora[1], "l2.gguf") == 0);

    // Tilde expansion + find_by_path.
    const char *orig_home = getenv("HOME");
    char *saved_home = orig_home ? strdup(orig_home) : NULL;
    char fake_home[512];
    snprintf(fake_home, sizeof(fake_home), "%s/fakehome", work);
    mkdir(fake_home, 0755);
    assert(setenv("HOME", fake_home, 1) == 0);

    char resolved[1024], expected_path[1024];
    snprintf(expected_path, sizeof(expected_path), "%s/weights/a.sluice", fake_home);
    assert(dl_resolve_entry_path(&cat, la, NULL, resolved, sizeof(resolved)) == 0);
    assert(strcmp(resolved, expected_path) == 0);
    assert(dl_catalog_find_by_path(&cat, "~/weights/a.sluice") == la);
    assert(dl_catalog_find_by_path(&cat, expected_path) == la);

    // Config path resolution order.
    char xdg_dir[512], xdg_sluice[544], xdg_cfg[600];
    snprintf(xdg_dir, sizeof(xdg_dir), "%s/xdg", work);
    snprintf(xdg_sluice, sizeof(xdg_sluice), "%s/sluice", xdg_dir);
    snprintf(xdg_cfg, sizeof(xdg_cfg), "%s/config.json", xdg_sluice);
    mkdir(xdg_dir, 0755);
    mkdir(xdg_sluice, 0755);
    write_file_bytes(xdg_cfg, "{\"version\":1}", 13);

    const char *orig_xdg = getenv("XDG_CONFIG_HOME");
    char *saved_xdg = orig_xdg ? strdup(orig_xdg) : NULL;
    const char *orig_scfg = getenv("SLUICE_CONFIG_FILE");
    char *saved_scfg = orig_scfg ? strdup(orig_scfg) : NULL;

    unsetenv("SLUICE_CONFIG_FILE");
    assert(setenv("XDG_CONFIG_HOME", xdg_dir, 1) == 0);
    int is_exp = -1;
    assert(dl_config_resolve_path(NULL, resolved, sizeof(resolved), &is_exp, err, sizeof(err)) == 0);
    assert(is_exp == 0 && strcmp(resolved, xdg_cfg) == 0);

    // Explicit path overrides XDG.
    assert(dl_config_resolve_path(bad_path, resolved, sizeof(resolved), &is_exp, err, sizeof(err)) == 0);
    assert(is_exp == 1 && strcmp(resolved, bad_path) == 0);

    // Missing explicit SLUICE_CONFIG_FILE fails with is_explicit == 1.
    assert(setenv("SLUICE_CONFIG_FILE", "/nonexistent/sluice/config.json", 1) == 0);
    assert(dl_config_resolve_path(NULL, resolved, sizeof(resolved), &is_exp, err, sizeof(err)) != 0);
    assert(is_exp == 1);

    if (saved_scfg) { setenv("SLUICE_CONFIG_FILE", saved_scfg, 1); free(saved_scfg); } else { unsetenv("SLUICE_CONFIG_FILE"); }
    if (saved_xdg) { setenv("XDG_CONFIG_HOME", saved_xdg, 1); free(saved_xdg); } else { unsetenv("XDG_CONFIG_HOME"); }
    if (saved_home) { setenv("HOME", saved_home, 1); free(saved_home); } else { unsetenv("HOME"); }
    dl_catalog_free(&cat);

    printf("config.json parse + refusals + resolution: ok\n");
}

static void test_fetch_resume_tamper_fallback(const char *work) {
    char mirror1[512], mirror2[512], mirror_bad[512], dst[512], m2_dir[544], mb_dir[544];
    snprintf(mirror1, sizeof(mirror1), "%s/mirror_missing", work);
    snprintf(mirror2, sizeof(mirror2), "%s/mirror_good", work);
    snprintf(mirror_bad, sizeof(mirror_bad), "%s/mirror_bad", work);
    snprintf(dst, sizeof(dst), "%s/dst", work);
    snprintf(m2_dir, sizeof(m2_dir), "%s/demo-model", mirror2);
    snprintf(mb_dir, sizeof(mb_dir), "%s/demo-model", mirror_bad);
    mkdir(mirror1, 0755);
    mkdir(mirror2, 0755);
    mkdir(m2_dir, 0755);
    mkdir(mirror_bad, 0755);
    mkdir(mb_dir, 0755);

    const char *payload = "sluice-download-payload-for-resume-and-sha256-test-0123456789";
    size_t plen = strlen(payload);
    char expected_hex[DL_SHA256_HEX_SIZE];
    sha256_str(payload, expected_hex);

    char src_file[1024], bad_src_file[1024];
    snprintf(src_file, sizeof(src_file), "%s/demo.gguf", m2_dir);
    write_file_bytes(src_file, payload, plen);

    char tampered[256];
    memcpy(tampered, payload, plen);
    tampered[0] = 'X';
    snprintf(bad_src_file, sizeof(bad_src_file), "%s/demo.gguf", mb_dir);
    write_file_bytes(bad_src_file, tampered, plen);

    dl_entry entry;
    memset(&entry, 0, sizeof(entry));
    entry.name = "demo";
    entry.model = "demo-model";
    entry.filename = "demo.gguf";
    entry.repo = "owner/repo";
    entry.revision = "rev1";
    entry.remote_path = "demo.gguf";
    entry.size = (uint64_t)plen;
    entry.has_size = 1;
    memcpy(entry.sha256, expected_hex, sizeof(expected_hex));
    entry.has_sha256 = 1;

    char uri1[600], uri2[600], uri_bad[600];
    snprintf(uri1, sizeof(uri1), "file://%s", mirror1);
    snprintf(uri2, sizeof(uri2), "file://%s", mirror2);
    snprintf(uri_bad, sizeof(uri_bad), "file://%s", mirror_bad);

    char err[640];
    char target[1024], part[1040];
    assert(dl_target_path(dst, &entry, target, sizeof(target)) == 0);
    snprintf(part, sizeof(part), "%s.part", target);

    // 1. Multi-source fallback: first source missing, second succeeds.
    const char *srcs_fb[2] = { uri1, uri2 };
    dl_fetch_opts opts = { dst, srcs_fb, 2u, 0 };
    assert(dl_fetch_entry(&entry, &opts, err, sizeof(err)) == 0);
    assert(file_exists(target));
    assert(!file_exists(part));

    // 2. Idempotent re-run ("already verified").
    assert(dl_fetch_entry(&entry, &opts, err, sizeof(err)) == 0);

    // 3. Resume from partial .part file.
    unlink(target);
    char target_dir[1024];
    snprintf(target_dir, sizeof(target_dir), "%s/demo-model", dst);
    mkdir(target_dir, 0755);
    write_file_bytes(part, payload, 15u);
    const char *srcs_ok[1] = { uri2 };
    dl_fetch_opts opts_ok = { dst, srcs_ok, 1u, 0 };
    assert(dl_fetch_entry(&entry, &opts_ok, err, sizeof(err)) == 0);
    assert(file_exists(target));
    assert(!file_exists(part));

    // 4. Oversized .part is removed and rejected.
    unlink(target);
    char big[256];
    memset(big, 'Z', plen + 10u);
    write_file_bytes(part, big, plen + 10u);
    assert(dl_fetch_entry(&entry, &opts_ok, err, sizeof(err)) != 0);
    assert(!file_exists(part));
    assert(!file_exists(target));

    // 5. Tampered SHA-256 source is rejected and leaves neither .part nor final file.
    const char *srcs_bad[1] = { uri_bad };
    dl_fetch_opts opts_bad = { dst, srcs_bad, 1u, 0 };
    assert(dl_fetch_entry(&entry, &opts_bad, err, sizeof(err)) != 0);
    assert(!file_exists(part));
    assert(!file_exists(target));

    // 6. Wrong size source is rejected.
    char short_file[1024];
    snprintf(short_file, sizeof(short_file), "%s/demo.gguf", mb_dir);
    write_file_bytes(short_file, payload, plen - 5u);
    assert(dl_fetch_entry(&entry, &opts_bad, err, sizeof(err)) != 0);
    assert(!file_exists(target));

    // 7. Symlink at destination .part is refused without modifying or deleting the symlink target.
    char victim[1024];
    snprintf(victim, sizeof(victim), "%s/victim.txt", work);
    const char *sentinel = "KEEP_ME_SAFE";
    write_file_bytes(victim, sentinel, strlen(sentinel));
    unlink(part);
    assert(symlink(victim, part) == 0);
    assert(dl_fetch_entry(&entry, &opts_ok, err, sizeof(err)) != 0);
    struct stat lst;
    assert(lstat(part, &lst) == 0 && S_ISLNK(lst.st_mode));
    assert(file_exists(victim));
    FILE *vf = fopen(victim, "rb");
    assert(vf != NULL);
    char vbuf[32];
    size_t vn = fread(vbuf, 1, sizeof(vbuf), vf);
    fclose(vf);
    assert(vn == strlen(sentinel) && memcmp(vbuf, sentinel, vn) == 0);
    unlink(part);

    // 8. Direct file:/// URL download without opts->sources.
    char direct_url[1100], dst_url[512];
    snprintf(direct_url, sizeof(direct_url), "file://%s", src_file);
    snprintf(dst_url, sizeof(dst_url), "%s/dst_url", work);
    dl_entry url_entry;
    memset(&url_entry, 0, sizeof(url_entry));
    url_entry.name = "direct";
    url_entry.model = "direct-model";
    url_entry.filename = "direct.sluice";
    url_entry.url = direct_url;
    url_entry.size = (uint64_t)plen;
    url_entry.has_size = 1;
    memcpy(url_entry.sha256, expected_hex, sizeof(expected_hex));
    url_entry.has_sha256 = 1;
    dl_fetch_opts opts_empty = { dst_url, NULL, 0u, 0 };
    assert(dl_fetch_entry(&url_entry, &opts_empty, err, sizeof(err)) == 0);
    char url_target[1024];
    assert(dl_target_path(dst_url, &url_entry, url_target, sizeof(url_target)) == 0);
    assert(file_exists(url_target));

    // 9. Local-only entry (no size/sha256 pinned): present succeeds, missing fails.
    dl_entry local_entry;
    memset(&local_entry, 0, sizeof(local_entry));
    local_entry.name = "local";
    local_entry.path = src_file;
    assert(dl_fetch_entry(&local_entry, &opts_empty, err, sizeof(err)) == 0);
    local_entry.path = "/nonexistent/sluice/local.sluice";
    assert(dl_fetch_entry(&local_entry, &opts_empty, err, sizeof(err)) != 0);

    // 10. Entry with explicit path + repo/revision/remote_path (NULL model/filename) fetched from file:// source.
    char repo_dir1[600], repo_dir2[640], repo_dir3[680], repo_dir4[720], repo_file[768], path_dst[600];
    snprintf(repo_dir1, sizeof(repo_dir1), "%s/owner", mirror2);
    snprintf(repo_dir2, sizeof(repo_dir2), "%s/repo", repo_dir1);
    snprintf(repo_dir3, sizeof(repo_dir3), "%s/resolve", repo_dir2);
    snprintf(repo_dir4, sizeof(repo_dir4), "%s/rev1", repo_dir3);
    snprintf(repo_file, sizeof(repo_file), "%s/by_repo.sluice", repo_dir4);
    snprintf(path_dst, sizeof(path_dst), "%s/dst_path_repo/out.sluice", work);
    mkdir(repo_dir1, 0755);
    mkdir(repo_dir2, 0755);
    mkdir(repo_dir3, 0755);
    mkdir(repo_dir4, 0755);
    write_file_bytes(repo_file, payload, plen);
    dl_entry path_repo_entry;
    memset(&path_repo_entry, 0, sizeof(path_repo_entry));
    path_repo_entry.name = "path-repo";
    path_repo_entry.path = path_dst;
    path_repo_entry.repo = "owner/repo";
    path_repo_entry.revision = "rev1";
    path_repo_entry.remote_path = "by_repo.sluice";
    path_repo_entry.size = (uint64_t)plen;
    path_repo_entry.has_size = 1;
    memcpy(path_repo_entry.sha256, expected_hex, sizeof(expected_hex));
    path_repo_entry.has_sha256 = 1;
    assert(dl_fetch_entry(&path_repo_entry, &opts_ok, err, sizeof(err)) == 0);
    assert(file_exists(path_dst));

    printf("fetch/resume/tamper/fallback/url/local/path+repo: ok\n");
}

int main(int argc, char **argv) {
    assert(argc == 3);
    const char *work = argv[1];
    const char *real_catalog = argv[2];

    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s' && mkdir -p '%s'", work, work);
    assert(system(cmd) == 0);

    test_sha256_vectors();
    test_catalog_real_and_refusals(work, real_catalog);
    test_fetch_resume_tamper_fallback(work);

    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", work);
    assert(system(cmd) == 0);
    return 0;
}
