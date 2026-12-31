// Unit tests for bridge/gpu_sysfs.{h,c} using synthetic DRM sysfs trees.
#define _POSIX_C_SOURCE 200809L
#include "gpu_sysfs.h"

#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static void mkdirs(const char *path) {
    char tmp[512];
    int n = snprintf(tmp, sizeof tmp, "%s", path);
    assert(n > 0 && (size_t)n < sizeof tmp);
    for (char *p = tmp + 1; *p != '\0'; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                perror(tmp);
                abort();
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        perror(tmp);
        abort();
    }
}

static void write_file(const char *dir, const char *name, const char *content) {
    mkdirs(dir);
    char path[768];
    int n = snprintf(path, sizeof path, "%s/%s", dir, name);
    assert(n > 0 && (size_t)n < sizeof path);
    FILE *f = fopen(path, "w");
    assert(f != NULL);
    if (fputs(content, f) == EOF) abort();
    if (fclose(f) != 0) abort();
}

static void sleep_ms(long ms) {
    struct timespec ts = {.tv_sec = ms / 1000, .tv_nsec = (ms % 1000) * 1000000L};
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {}
}

static void assert_unavailable(const gpu_sysfs_sample *s) {
    assert(s->clock_mhz == -1);
    assert(s->throttled == -1);
    assert(s->reasons[0] == '\0');
}

// (a) normal freq0/act_freq (0 MHz RC6 idle and 1850 MHz) + throttle/status=0 + throttle/reasons=none
static void test_normal_freq0(const char *work) {
    char root[512], freq[640], thr[700];
    snprintf(root, sizeof root, "%s/a_normal", work);
    snprintf(freq, sizeof freq, "%s/card1/device/tile0/gt0/freq0", root);
    snprintf(thr, sizeof thr, "%s/throttle", freq);
    write_file(freq, "act_freq", "0\n");
    write_file(freq, "cur_freq", "400\n");
    write_file(thr, "status", "0\n");
    write_file(thr, "reasons", "none\n");
    write_file(thr, "reason_pl1", "0\n");
    write_file(thr, "reason_thermal", "0\n");

    gpu_sysfs_reader r;
    gpu_sysfs_init(&r, root);
    gpu_sysfs_set_min_interval(&r, 0.0);

    gpu_sysfs_sample s;
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 0);
    assert(s.throttled == 0);
    assert(strcmp(s.reasons, "none") == 0);

    write_file(freq, "act_freq", "1850\n");
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 1850);
    assert(s.throttled == 0);
    assert(strcmp(s.reasons, "none") == 0);

    // Reject negative/malformed act_freq and fall back to cur_freq
    write_file(freq, "act_freq", "-5\n");
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 400);

    write_file(freq, "act_freq", "123abc\n");
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 400);

    gpu_sysfs_destroy(&r);
}

// (b) fallback to cur_freq when act_freq absent
static void test_cur_freq_fallback(const char *work) {
    char root[512], freq[640], thr[700];
    snprintf(root, sizeof root, "%s/b_cur_fallback", work);
    snprintf(freq, sizeof freq, "%s/card0/device/tile0/gt0/freq0", root);
    snprintf(thr, sizeof thr, "%s/throttle", freq);
    write_file(freq, "cur_freq", "1300\n");
    write_file(thr, "status", "0\n");

    gpu_sysfs_reader r;
    gpu_sysfs_init(&r, root);
    gpu_sysfs_sample s;
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 1300);
    assert(s.throttled == 0);
    assert(strcmp(s.reasons, "none") == 0);
    gpu_sysfs_destroy(&r);
}

// (c) throttled with status=1 + reason_pl1=1 + reason_thermal=1 (with and without reasons file)
static void test_throttled_reasons(const char *work) {
    char root1[512], freq1[640], thr1[700];
    snprintf(root1, sizeof root1, "%s/c_with_reasons", work);
    snprintf(freq1, sizeof freq1, "%s/card1/device/tile0/gt0/freq0", root1);
    snprintf(thr1, sizeof thr1, "%s/throttle", freq1);
    write_file(freq1, "act_freq", "900\n");
    write_file(thr1, "status", "1\n");
    write_file(thr1, "reasons", "pl1,thermal\n");
    write_file(thr1, "reason_pl1", "1\n");
    write_file(thr1, "reason_thermal", "1\n");

    gpu_sysfs_reader r;
    gpu_sysfs_init(&r, root1);
    gpu_sysfs_sample s;
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 900);
    assert(s.throttled == 1);
    assert(strcmp(s.reasons, "pl1,thermal") == 0);
    gpu_sysfs_destroy(&r);

    // Without reasons file: join active reason_* names
    char root2[512], freq2[640], thr2[700];
    snprintf(root2, sizeof root2, "%s/c_without_reasons", work);
    snprintf(freq2, sizeof freq2, "%s/card1/device/tile0/gt0/freq0", root2);
    snprintf(thr2, sizeof thr2, "%s/throttle", freq2);
    write_file(freq2, "act_freq", "800\n");
    write_file(thr2, "status", "1\n");
    write_file(thr2, "reason_pl1", "1\n");
    write_file(thr2, "reason_pl2", "0\n");
    write_file(thr2, "reason_thermal", "1\n");
    write_file(thr2, "reason_vr_thermalert", "0\n");

    gpu_sysfs_init(&r, root2);
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 800);
    assert(s.throttled == 1);
    assert(strcmp(s.reasons, "pl1,thermal") == 0);
    gpu_sysfs_destroy(&r);

    // Without status file and with reasons="none", infer throttled & reasons from reason_*
    char root3[512], freq3[640], thr3[700];
    snprintf(root3, sizeof root3, "%s/c_no_status", work);
    snprintf(freq3, sizeof freq3, "%s/card1/device/tile0/gt0/freq0", root3);
    snprintf(thr3, sizeof thr3, "%s/throttle", freq3);
    write_file(freq3, "act_freq", "750\n");
    write_file(thr3, "reasons", "none\n");
    write_file(thr3, "reason_prochot", "1\n");

    gpu_sysfs_init(&r, root3);
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 750);
    assert(s.throttled == 1);
    assert(strcmp(s.reasons, "prochot") == 0);
    gpu_sysfs_destroy(&r);
}

// (d) flat throttle_reason_* layout directly under gt0/ (no freq0/ and no throttle/)
static void test_flat_layout(const char *work) {
    char root[512], gt[640];
    snprintf(root, sizeof root, "%s/d_flat", work);
    snprintf(gt, sizeof gt, "%s/card2/device/tile0/gt0", root);
    write_file(gt, "act_freq", "1100\n");
    write_file(gt, "throttle_reason_pl1", "0\n");
    write_file(gt, "throttle_reason_pl4", "1\n");
    write_file(gt, "throttle_reason_ratl", "1\n");

    gpu_sysfs_reader r;
    gpu_sysfs_init(&r, root);
    gpu_sysfs_set_min_interval(&r, 0.0);
    gpu_sysfs_sample s;
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 1100);
    assert(s.throttled == 1);
    assert(strcmp(s.reasons, "pl4,ratl") == 0);

    // Flip all flat reasons to 0
    write_file(gt, "throttle_reason_pl4", "0\n");
    write_file(gt, "throttle_reason_ratl", "0\n");
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.throttled == 0);
    assert(strcmp(s.reasons, "none") == 0);
    gpu_sysfs_destroy(&r);
}

// (e) rate-limiting: cached within interval, fresh after interval expires
static void test_rate_limit(const char *work) {
    char root[512], freq[640], thr[700];
    snprintf(root, sizeof root, "%s/e_ratelimit", work);
    snprintf(freq, sizeof freq, "%s/card1/device/tile0/gt0/freq0", root);
    snprintf(thr, sizeof thr, "%s/throttle", freq);
    write_file(freq, "act_freq", "1000\n");
    write_file(thr, "status", "0\n");

    gpu_sysfs_reader r;
    gpu_sysfs_init(&r, root);
    gpu_sysfs_set_min_interval(&r, 0.25);

    gpu_sysfs_sample s;
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 1000);

    // Mutate immediately -> cached value returned
    write_file(freq, "act_freq", "1950\n");
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 1000);

    // Wait past interval -> fresh value returned
    sleep_ms(300);
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 1950);

    // Interval <= 0 always reads fresh
    gpu_sysfs_set_min_interval(&r, 0.0);
    write_file(freq, "act_freq", "2050\n");
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 2050);

    gpu_sysfs_destroy(&r);
}

// (f) missing/unreadable/empty sysfs root returns 0 with {-1, -1, ""}
static void test_missing_and_empty(const char *work) {
    char missing[512], empty[512], bad[512], bad_freq[640];
    snprintf(missing, sizeof missing, "%s/f_does_not_exist", work);
    snprintf(empty, sizeof empty, "%s/f_empty", work);
    mkdirs(empty);

    gpu_sysfs_reader r;
    gpu_sysfs_sample s;

    gpu_sysfs_init(&r, missing);
    assert(gpu_sysfs_read(&r, &s) == 0);
    assert_unavailable(&s);
    gpu_sysfs_destroy(&r);

    gpu_sysfs_init(&r, empty);
    assert(gpu_sysfs_read(&r, &s) == 0);
    assert_unavailable(&s);
    gpu_sysfs_destroy(&r);

    // Card with only malformed freq files is skipped / unavailable
    snprintf(bad, sizeof bad, "%s/f_malformed", work);
    snprintf(bad_freq, sizeof bad_freq, "%s/card0/device/tile0/gt0/freq0", bad);
    write_file(bad_freq, "act_freq", "not_a_number\n");
    write_file(bad_freq, "cur_freq", "-1\n");

    gpu_sysfs_init(&r, bad);
    assert(gpu_sysfs_read(&r, &s) == 0);
    assert_unavailable(&s);
    gpu_sysfs_destroy(&r);
}

// (g) connector symlinks (card0-DP-1) skipped; ascending numeric sort picks card1 over card10
static void test_connectors_and_sort(const char *work) {
    char root[512], card1_freq[640], card10_freq[640], conn_dir[640];
    char link_path[640], target_dir[640];
    snprintf(root, sizeof root, "%s/g_sort", work);
    snprintf(conn_dir, sizeof conn_dir, "%s/card0-DP-1/device/tile0/gt0/freq0", root);
    write_file(conn_dir, "act_freq", "9999\n");

    snprintf(target_dir, sizeof target_dir, "%s/fake_target", work);
    mkdirs(target_dir);
    snprintf(link_path, sizeof link_path, "%s/card0-HDMI-A-1", root);
    unlink(link_path);
    assert(symlink(target_dir, link_path) == 0);

    // card10 is valid but numerically > card1
    snprintf(card10_freq, sizeof card10_freq, "%s/card10/device/tile0/gt0/freq0", root);
    write_file(card10_freq, "act_freq", "2222\n");

    snprintf(card1_freq, sizeof card1_freq, "%s/card1/device/tile0/gt0/freq0", root);
    write_file(card1_freq, "act_freq", "1111\n");

    gpu_sysfs_reader r;
    gpu_sysfs_init(&r, root);
    gpu_sysfs_sample s;
    assert(gpu_sysfs_read(&r, &s) == 1);
    assert(s.clock_mhz == 1111);
    assert(s.throttled == -1);
    assert(s.reasons[0] == '\0');
    gpu_sysfs_destroy(&r);
}

int main(int argc, char **argv) {
    const char *work = argc > 1 ? argv[1] : "gpu_sysfs_work";
    mkdirs(work);
    test_normal_freq0(work);
    test_cur_freq_fallback(work);
    test_throttled_reasons(work);
    test_flat_layout(work);
    test_rate_limit(work);
    test_missing_and_empty(work);
    test_connectors_and_sort(work);
    puts("gpu_sysfs: ok");
    return 0;
}
