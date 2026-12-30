// Unit tests for sluice-download: SHA-256 NIST vectors, catalog parser + refusals, file:/// fetch, resume, tamper, fallback.
#define _POSIX_C_SOURCE 200809L

#include "catalog.h"
#include "fetch.h"
#include "sha256.h"

#include <assert.h>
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
    assert(cat.count == 4u);
    const dl_entry *e = dl_catalog_find(&cat, "qwen4-xe2-q4-d8");
    assert(e != NULL);
    assert(strcmp(e->filename, "Qwen4-35B-A3B-XE2-Q4-D8.sluice") == 0);
    assert(e->table != NULL && strcmp(e->table, "qwen4-ple-bf16") == 0);
    const dl_entry *q3l = dl_catalog_find(&cat, "qwen4-xe2-q3l-d8");
    assert(q3l != NULL && q3l->table != NULL && strcmp(q3l->table, "qwen4-ple-bf16") == 0);
    const dl_entry *q3m = dl_catalog_find(&cat, "qwen4-xe2-q3m-d4");
    assert(q3m != NULL && q3m->table != NULL && strcmp(q3m->table, "qwen4-ple-bf16") == 0);
    const dl_entry *tbl = dl_catalog_find(&cat, "qwen4-ple-bf16");
    assert(tbl != NULL && tbl->kind != NULL && strcmp(tbl->kind, "table") == 0);
    dl_catalog_free(&cat);

    // Path traversal refusal in model and filename.
    char bad_path[1024];
    snprintf(bad_path, sizeof(bad_path), "%s/bad_model.catalog", work);
    const char *bad_model =
        "[entry evil]\n"
        "model = ../escape\n"
        "filename = a.gguf\n"
        "repo = o/r\n"
        "revision = abc123\n"
        "remote_path = a.gguf\n"
        "size = 3\n"
        "sha256 = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n";
    write_file_bytes(bad_path, bad_model, strlen(bad_model));
    assert(dl_catalog_load(bad_path, &cat, err, sizeof(err)) != 0);

    const char *bad_fname =
        "[entry evil]\n"
        "model = safe\n"
        "filename = sub/escape.gguf\n"
        "repo = o/r\n"
        "revision = abc123\n"
        "remote_path = a.gguf\n"
        "size = 3\n"
        "sha256 = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n";
    write_file_bytes(bad_path, bad_fname, strlen(bad_fname));
    assert(dl_catalog_load(bad_path, &cat, err, sizeof(err)) != 0);

    const char *bad_remote =
        "[entry evil]\n"
        "model = safe\n"
        "filename = a.gguf\n"
        "repo = o/r\n"
        "revision = abc123\n"
        "remote_path = ../secret\n"
        "size = 3\n"
        "sha256 = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n";
    write_file_bytes(bad_path, bad_remote, strlen(bad_remote));
    assert(dl_catalog_load(bad_path, &cat, err, sizeof(err)) != 0);

    const char *bad_sha =
        "[entry evil]\n"
        "model = safe\n"
        "filename = a.gguf\n"
        "repo = o/r\n"
        "revision = abc123\n"
        "remote_path = a.gguf\n"
        "size = 3\n"
        "sha256 = not-a-sha\n";
    write_file_bytes(bad_path, bad_sha, strlen(bad_sha));
    assert(dl_catalog_load(bad_path, &cat, err, sizeof(err)) != 0);

    const char *missing_ref =
        "[entry a]\n"
        "model = safe\n"
        "filename = a.gguf\n"
        "repo = o/r\n"
        "revision = abc123\n"
        "remote_path = a.gguf\n"
        "size = 3\n"
        "sha256 = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n"
        "table = nonexistent\n";
    write_file_bytes(bad_path, missing_ref, strlen(missing_ref));
    assert(dl_catalog_load(bad_path, &cat, err, sizeof(err)) != 0);

    const char *dup_entry =
        "[entry a]\n"
        "model = safe\n"
        "filename = a.gguf\n"
        "repo = o/r\n"
        "revision = abc123\n"
        "remote_path = a.gguf\n"
        "size = 3\n"
        "sha256 = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n"
        "[entry a]\n"
        "model = safe\n"
        "filename = b.gguf\n"
        "repo = o/r\n"
        "revision = abc123\n"
        "remote_path = b.gguf\n"
        "size = 3\n"
        "sha256 = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad\n";
    write_file_bytes(bad_path, dup_entry, strlen(dup_entry));
    assert(dl_catalog_load(bad_path, &cat, err, sizeof(err)) != 0);

    printf("catalog parse + refusals: ok\n");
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
    memcpy(entry.sha256, expected_hex, sizeof(expected_hex));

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

    printf("fetch/resume/tamper/fallback: ok\n");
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
