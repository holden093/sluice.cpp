// Intel xe DRM GPU sysfs telemetry reader (pure C11 + POSIX, zero sluicecore dependency).
#define _POSIX_C_SOURCE 200809L
#include "gpu_sysfs.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static const char *const k_reason_names[] = {
    "pl1",
    "pl2",
    "pl4",
    "prochot",
    "ratl",
    "thermal",
    "vr_tdc",
    "vr_thermalert",
};

static const size_t k_num_reasons = sizeof(k_reason_names) / sizeof(k_reason_names[0]);

typedef struct {
    long num;
    char name[64];
} card_entry;

static void sample_reset(gpu_sysfs_sample *s) {
    s->clock_mhz = -1;
    s->throttled = -1;
    s->reasons[0] = '\0';
}

static double mono_sec(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int parse_card_name(const char *name, long *num_out) {
    if (!name || strncmp(name, "card", 4) != 0) return 0;
    const char *p = name + 4;
    if (*p == '\0') return 0;
    for (const char *q = p; *q != '\0'; q++) {
        if (*q < '0' || *q > '9') return 0;
    }
    errno = 0;
    char *end = NULL;
    long v = strtol(p, &end, 10);
    if (errno != 0 || end == p || *end != '\0' || v < 0) return 0;
    *num_out = v;
    return 1;
}

static int cmp_card_entry(const void *a, const void *b) {
    const card_entry *ca = (const card_entry *)a;
    const card_entry *cb = (const card_entry *)b;
    if (ca->num < cb->num) return -1;
    if (ca->num > cb->num) return 1;
    return strcmp(ca->name, cb->name);
}

static int read_trimmed_file(const char *path, char *buf, size_t cap) {
    if (!path || !buf || cap < 2) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    size_t total = 0;
    while (total < cap - 1) {
        ssize_t n = read(fd, buf + total, cap - 1 - total);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        if (n == 0) break;
        total += (size_t)n;
    }
    close(fd);
    buf[total] = '\0';

    size_t end = total;
    while (end > 0 && isspace((unsigned char)buf[end - 1])) end--;
    buf[end] = '\0';

    size_t start = 0;
    while (start < end && isspace((unsigned char)buf[start])) start++;
    if (start > 0) memmove(buf, buf + start, end - start + 1);
    return 0;
}

static int read_mhz_file(const char *path, int64_t *out) {
    char buf[64];
    if (read_trimmed_file(path, buf, sizeof buf) != 0 || buf[0] == '\0') return -1;
    for (const char *p = buf; *p != '\0'; p++) {
        if (*p < '0' || *p > '9') return -1;
    }
    errno = 0;
    char *end = NULL;
    long long v = strtoll(buf, &end, 10);
    if (errno != 0 || end == buf || *end != '\0' || v < 0) return -1;
    *out = (int64_t)v;
    return 0;
}

static int read_flag_file(const char *path, int *out) {
    char buf[32];
    if (read_trimmed_file(path, buf, sizeof buf) != 0) return -1;
    if (buf[0] == '0' && buf[1] == '\0') {
        *out = 0;
        return 0;
    }
    if (buf[0] == '1' && buf[1] == '\0') {
        *out = 1;
        return 0;
    }
    return -1;
}

static int join_path(char *dst, size_t cap, const char *a, const char *b) {
    int n = snprintf(dst, cap, "%s/%s", a, b);
    return (n >= 0 && (size_t)n < cap) ? 0 : -1;
}

static int is_dir(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static int dir_has_freq(const char *freq_dir) {
    char path[768];
    int64_t mhz = -1;
    if (join_path(path, sizeof path, freq_dir, "act_freq") == 0 && read_mhz_file(path, &mhz) == 0)
        return 1;
    if (join_path(path, sizeof path, freq_dir, "cur_freq") == 0 && read_mhz_file(path, &mhz) == 0)
        return 1;
    return 0;
}

static void append_reason(char *dst, size_t cap, const char *name) {
    size_t len = strlen(dst);
    size_t nlen = strlen(name);
    if (len > 0) {
        if (len + 1 + nlen + 1 > cap) return;
        dst[len++] = ',';
    } else {
        if (nlen + 1 > cap) return;
    }
    memcpy(dst + len, name, nlen + 1);
}

static void probe_locked(gpu_sysfs_reader *r) {
    r->probed = 1;
    r->available = 0;
    r->gt_dir[0] = '\0';
    r->has_freq0 = 0;

    DIR *dir = opendir(r->drm_root);
    if (!dir) return;

    card_entry *cards = NULL;
    size_t n_cards = 0, cap_cards = 0;
    struct dirent *de;
    while ((de = readdir(dir)) != NULL) {
        long num = -1;
        if (!parse_card_name(de->d_name, &num)) continue;
        size_t name_len = strlen(de->d_name);
        if (name_len >= sizeof(cards[0].name)) continue;
        if (n_cards == cap_cards) {
            size_t new_cap = cap_cards ? cap_cards * 2 : 8;
            card_entry *tmp = (card_entry *)realloc(cards, new_cap * sizeof(*cards));
            if (!tmp) break;
            cards = tmp;
            cap_cards = new_cap;
        }
        cards[n_cards].num = num;
        memcpy(cards[n_cards].name, de->d_name, name_len + 1);
        n_cards++;
    }
    closedir(dir);

    if (n_cards > 1) qsort(cards, n_cards, sizeof(*cards), cmp_card_entry);

    for (size_t i = 0; i < n_cards; i++) {
        char gt_dir[512];
        char freq0_dir[640];
        int n = snprintf(gt_dir, sizeof gt_dir, "%s/%s/device/tile0/gt0", r->drm_root, cards[i].name);
        if (n < 0 || (size_t)n >= sizeof r->gt_dir) continue;

        if (join_path(freq0_dir, sizeof freq0_dir, gt_dir, "freq0") == 0 && dir_has_freq(freq0_dir)) {
            memcpy(r->gt_dir, gt_dir, (size_t)n + 1);
            r->has_freq0 = 1;
            r->available = 1;
            break;
        }
        if (dir_has_freq(gt_dir)) {
            memcpy(r->gt_dir, gt_dir, (size_t)n + 1);
            r->has_freq0 = 0;
            r->available = 1;
            break;
        }
    }

    free(cards);
}

static void read_sample_locked(const gpu_sysfs_reader *r, gpu_sysfs_sample *out) {
    sample_reset(out);

    char freq_dir[512];
    if (r->has_freq0) {
        if (join_path(freq_dir, sizeof freq_dir, r->gt_dir, "freq0") != 0) return;
    } else {
        int n = snprintf(freq_dir, sizeof freq_dir, "%s", r->gt_dir);
        if (n < 0 || (size_t)n >= sizeof freq_dir) return;
    }

    char path[768];
    int64_t mhz = -1;
    if (join_path(path, sizeof path, freq_dir, "act_freq") == 0 && read_mhz_file(path, &mhz) == 0) {
        out->clock_mhz = mhz;
    } else if (join_path(path, sizeof path, freq_dir, "cur_freq") == 0 && read_mhz_file(path, &mhz) == 0) {
        out->clock_mhz = mhz;
    }

    char throttle_dir[640];
    int has_throttle_dir = (join_path(throttle_dir, sizeof throttle_dir, freq_dir, "throttle") == 0 && is_dir(throttle_dir));

    int status_ok = 0;
    int status_val = -1;
    int reasons_file_ok = 0;
    char reasons_file[sizeof(out->reasons)];
    reasons_file[0] = '\0';
    int any_reason_readable = 0;
    int any_reason_active = 0;
    char active_reasons[sizeof(out->reasons)];
    active_reasons[0] = '\0';

    if (has_throttle_dir) {
        if (join_path(path, sizeof path, throttle_dir, "status") == 0 && read_flag_file(path, &status_val) == 0) {
            status_ok = 1;
        }
        if (join_path(path, sizeof path, throttle_dir, "reasons") == 0 &&
            read_trimmed_file(path, reasons_file, sizeof reasons_file) == 0) {
            reasons_file_ok = 1;
        }
        for (size_t i = 0; i < k_num_reasons; i++) {
            char fname[64];
            int fn = snprintf(fname, sizeof fname, "reason_%s", k_reason_names[i]);
            if (fn < 0 || (size_t)fn >= sizeof fname) continue;
            int rv = -1;
            if (join_path(path, sizeof path, throttle_dir, fname) == 0 && read_flag_file(path, &rv) == 0) {
                any_reason_readable = 1;
                if (rv == 1) {
                    any_reason_active = 1;
                    append_reason(active_reasons, sizeof active_reasons, k_reason_names[i]);
                }
            }
        }
    } else {
        for (size_t i = 0; i < k_num_reasons; i++) {
            char fname[64];
            int fn = snprintf(fname, sizeof fname, "throttle_reason_%s", k_reason_names[i]);
            if (fn < 0 || (size_t)fn >= sizeof fname) continue;
            int rv = -1;
            if (join_path(path, sizeof path, r->gt_dir, fname) == 0 && read_flag_file(path, &rv) == 0) {
                any_reason_readable = 1;
                if (rv == 1) {
                    any_reason_active = 1;
                    append_reason(active_reasons, sizeof active_reasons, k_reason_names[i]);
                }
            }
        }
    }

    if (status_ok) {
        out->throttled = status_val;
    } else if (any_reason_readable) {
        out->throttled = any_reason_active ? 1 : 0;
    }

    if (reasons_file_ok && reasons_file[0] != '\0' && strcmp(reasons_file, "none") != 0) {
        size_t len = strlen(reasons_file);
        if (len >= sizeof out->reasons) len = sizeof(out->reasons) - 1;
        memcpy(out->reasons, reasons_file, len);
        out->reasons[len] = '\0';
    } else if (active_reasons[0] != '\0') {
        size_t len = strlen(active_reasons);
        if (len >= sizeof out->reasons) len = sizeof(out->reasons) - 1;
        memcpy(out->reasons, active_reasons, len);
        out->reasons[len] = '\0';
    } else if (out->throttled == 0) {
        memcpy(out->reasons, "none", 5);
    }
}

void gpu_sysfs_init(gpu_sysfs_reader *r, const char *drm_root) {
    if (!r) return;
    memset(r, 0, sizeof *r);
    const char *root = (drm_root && drm_root[0] != '\0') ? drm_root : "/sys/class/drm";
    size_t len = strlen(root);
    while (len > 1 && root[len - 1] == '/') len--;
    if (len >= sizeof r->drm_root) len = sizeof(r->drm_root) - 1;
    memcpy(r->drm_root, root, len);
    r->drm_root[len] = '\0';
    r->min_interval_sec = 0.5;
    sample_reset(&r->cached);
    pthread_mutex_init(&r->mu, NULL);
}

void gpu_sysfs_set_min_interval(gpu_sysfs_reader *r, double sec) {
    if (!r) return;
    pthread_mutex_lock(&r->mu);
    r->min_interval_sec = sec;
    pthread_mutex_unlock(&r->mu);
}

void gpu_sysfs_destroy(gpu_sysfs_reader *r) {
    if (!r) return;
    pthread_mutex_destroy(&r->mu);
}

int gpu_sysfs_read(gpu_sysfs_reader *r, gpu_sysfs_sample *out) {
    if (!out) return 0;
    sample_reset(out);
    if (!r) return 0;

    pthread_mutex_lock(&r->mu);
    double now = mono_sec();
    if (r->has_cached && r->min_interval_sec > 0.0 && now >= r->last_read_sec &&
        (now - r->last_read_sec) < r->min_interval_sec) {
        *out = r->cached;
        int ok = r->available && (out->clock_mhz >= 0 || out->throttled >= 0);
        pthread_mutex_unlock(&r->mu);
        return ok;
    }

    if (!r->probed) probe_locked(r);

    gpu_sysfs_sample s;
    sample_reset(&s);
    int ok = 0;
    if (r->available) {
        read_sample_locked(r, &s);
        ok = (s.clock_mhz >= 0 || s.throttled >= 0);
    }

    r->cached = s;
    r->last_read_sec = now;
    r->has_cached = 1;
    *out = s;
    pthread_mutex_unlock(&r->mu);
    return ok;
}
