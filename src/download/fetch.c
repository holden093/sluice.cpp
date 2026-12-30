// Atomic download, resume, verification, and source fallback for sluice-download.
#define _POSIX_C_SOURCE 200809L

#include "fetch.h"
#include "sha256.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef SLUICE_HAVE_CURL
#include <curl/curl.h>
#endif

static void set_err(char *err, size_t err_size, const char *msg) {
    if (err && err_size > 0) {
        snprintf(err, err_size, "%s", msg);
    }
}

static void set_errf(char *err, size_t err_size, const char *fmt, ...) {
    if (!err || err_size == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_size, fmt, ap);
    va_end(ap);
}

int dl_has_curl(void) {
#ifdef SLUICE_HAVE_CURL
    return 1;
#else
    return 0;
#endif
}

int dl_target_path(const char *base_dir, const dl_entry *entry, char *out, size_t out_size) {
    if (!base_dir || base_dir[0] == '\0' || !entry) {
        return -1;
    }
    if (!dl_valid_segment(entry->model) || !dl_valid_segment(entry->filename)) {
        return -1;
    }
    size_t blen = strlen(base_dir);
    while (blen > 1u && base_dir[blen - 1u] == '/') {
        blen--;
    }
    int w;
    if (blen == 1u && base_dir[0] == '/') {
        w = snprintf(out, out_size, "/%s/%s", entry->model, entry->filename);
    } else {
        w = snprintf(out, out_size, "%.*s/%s/%s", (int)blen, base_dir, entry->model, entry->filename);
    }
    if (w < 0 || (size_t)w >= out_size) {
        return -1;
    }
    return 0;
}

static int mkdir_p(const char *path) {
    size_t n = strlen(path);
    if (n == 0 || n >= 4096u) {
        return -1;
    }
    char buf[4096];
    memcpy(buf, path, n + 1u);
    for (size_t i = 1u; i < n; i++) {
        if (buf[i] == '/') {
            buf[i] = '\0';
            if (mkdir(buf, 0755) != 0 && errno != EEXIST) {
                return -1;
            }
            buf[i] = '/';
        }
    }
    if (mkdir(buf, 0755) != 0 && errno != EEXIST) {
        return -1;
    }
    struct stat st;
    if (stat(buf, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return -1;
    }
    return 0;
}

static int ensure_parent_dir(const char *filepath) {
    size_t n = strlen(filepath);
    if (n == 0 || n >= 4096u) {
        return -1;
    }
    char dir[4096];
    memcpy(dir, filepath, n + 1u);
    char *slash = strrchr(dir, '/');
    if (!slash) {
        return 0;
    }
    if (slash == dir) {
        return 0;
    }
    *slash = '\0';
    return mkdir_p(dir);
}

int dl_verify_file(const char *path, const dl_entry *entry, char *err, size_t err_size) {
    struct stat st;
    if (stat(path, &st) != 0) {
        if (errno == ENOENT) {
            char msg[512];
            snprintf(msg, sizeof(msg), "%s: missing (%s)", entry->name, path);
            set_err(err, err_size, msg);
            return 1;
        }
        char msg[512];
        snprintf(msg, sizeof(msg), "%s: cannot stat '%s': %s", entry->name, path, strerror(errno));
        set_err(err, err_size, msg);
        return -1;
    }
    if (!S_ISREG(st.st_mode)) {
        char msg[512];
        snprintf(msg, sizeof(msg), "%s: '%s' is not a regular file", entry->name, path);
        set_err(err, err_size, msg);
        return -1;
    }

    const int check_size = entry->has_size || !entry->path || entry->size > 0;
    const int check_sha  = entry->has_sha256 || !entry->path || entry->sha256[0] != '\0';

    if (check_size && (uint64_t)st.st_size != entry->size) {
        char msg[512];
        snprintf(msg, sizeof(msg), "%s: size mismatch for '%s' (got %" PRIu64 ", expected %" PRIu64 ")",
                 entry->name, path, (uint64_t)st.st_size, entry->size);
        set_err(err, err_size, msg);
        return -1;
    }

    if (check_sha) {
        char hex[DL_SHA256_HEX_SIZE];
        uint64_t actual_size = 0;
        if (dl_sha256_file(path, hex, &actual_size) != 0) {
            char msg[512];
            snprintf(msg, sizeof(msg), "%s: cannot hash '%s': %s", entry->name, path, strerror(errno));
            set_err(err, err_size, msg);
            return -1;
        }
        if (check_size && actual_size != entry->size) {
            char msg[512];
            snprintf(msg, sizeof(msg), "%s: size mismatch for '%s' (got %" PRIu64 ", expected %" PRIu64 ")",
                     entry->name, path, actual_size, entry->size);
            set_err(err, err_size, msg);
            return -1;
        }
        if (strcmp(hex, entry->sha256) != 0) {
            char msg[512];
            snprintf(msg, sizeof(msg), "%s: SHA-256 mismatch for '%s' (got %s, expected %s)",
                     entry->name, path, hex, entry->sha256);
            set_err(err, err_size, msg);
            return -1;
        }
    }
    return 0;
}

static int parse_file_uri(const char *uri, char *out, size_t out_size) {
    if (strncmp(uri, "file://", 7) != 0) {
        return -1;
    }
    const char *rest = uri + 7;
    if (strncmp(rest, "localhost/", 10) == 0) {
        rest += 9;
    } else if (rest[0] != '/') {
        return -1; // reject non-local host in file:// URI
    }
    size_t len = strlen(rest);
    while (len > 1u && rest[len - 1u] == '/') {
        len--;
    }
    if (len == 0 || len >= out_size) {
        return -1;
    }
    memcpy(out, rest, len);
    out[len] = '\0';
    return 0;
}

static int copy_from_file(const char *src_path, const char *part_path, uint64_t expected_size, uint64_t resume_from,
                          char *err, size_t err_size) {
    struct stat src_st;
    if (stat(src_path, &src_st) != 0) {
        set_errf(err, err_size, "cannot open source '%s': %s", src_path, strerror(errno));
        return -1;
    }
    if (!S_ISREG(src_st.st_mode)) {
        set_errf(err, err_size, "source '%s' is not a regular file", src_path);
        return -1;
    }
    if ((uint64_t)src_st.st_size != expected_size) {
        set_errf(err, err_size, "source '%s' size mismatch (got %" PRIu64 ", expected %" PRIu64 ")",
                 src_path, (uint64_t)src_st.st_size, expected_size);
        return -1;
    }

    int sfd = open(src_path, O_RDONLY);
    if (sfd < 0) {
        set_errf(err, err_size, "cannot open source '%s': %s", src_path, strerror(errno));
        return -1;
    }
    if (resume_from > 0 && lseek(sfd, (off_t)resume_from, SEEK_SET) < 0) {
        close(sfd);
        set_err(err, err_size, "cannot seek in source file");
        return -1;
    }

    int dfd = open(part_path, O_WRONLY | O_CREAT | O_NOFOLLOW | (resume_from > 0 ? O_APPEND : O_TRUNC), 0644);
    if (dfd < 0) {
        close(sfd);
        set_errf(err, err_size, "cannot open '%s' for writing: %s", part_path, strerror(errno));
        return -1;
    }

    uint8_t buf[65536];
    for (;;) {
        ssize_t r = read(sfd, buf, sizeof(buf));
        if (r == 0) {
            break;
        }
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(sfd);
            close(dfd);
            set_err(err, err_size, "read error from source file");
            return -1;
        }
        size_t off = 0;
        while (off < (size_t)r) {
            ssize_t w = write(dfd, buf + off, (size_t)r - off);
            if (w < 0) {
                if (errno == EINTR) {
                    continue;
                }
                close(sfd);
                close(dfd);
                set_err(err, err_size, "write error to .part file");
                return -1;
            }
            off += (size_t)w;
        }
    }

    close(sfd);
    if (close(dfd) != 0) {
        set_err(err, err_size, "close error on .part file");
        return -1;
    }
    return 0;
}

static int fetch_from_file_uri(const char *uri, const dl_entry *entry, const char *part_path,
                               uint64_t resume_from, char *err, size_t err_size) {
    char root[4096];
    if (parse_file_uri(uri, root, sizeof(root)) != 0) {
        set_err(err, err_size, "invalid file:// source URI");
        return -1;
    }

    char cand[4096];
    const char *sub_fmt[3] = {
        "%s/%s/%s",
        "%s/%s",
        "%s/%s/resolve/%s/%s"
    };
    for (int i = 0; i < 3; i++) {
        int w = -1;
        if (i == 0) {
            if (!entry->model || !entry->filename) {
                continue;
            }
            w = snprintf(cand, sizeof(cand), sub_fmt[i], root, entry->model, entry->filename);
        } else if (i == 1) {
            if (!entry->filename) {
                continue;
            }
            w = snprintf(cand, sizeof(cand), sub_fmt[i], root, entry->filename);
        } else {
            if (!entry->repo || !entry->revision || !entry->remote_path) {
                continue;
            }
            w = snprintf(cand, sizeof(cand), sub_fmt[i], root, entry->repo, entry->revision, entry->remote_path);
        }
        if (w < 0 || (size_t)w >= sizeof(cand)) {
            continue;
        }
        struct stat st;
        if (stat(cand, &st) == 0 && S_ISREG(st.st_mode)) {
            return copy_from_file(cand, part_path, entry->size, resume_from, err, err_size);
        }
    }

    char msg[512];
    snprintf(msg, sizeof(msg), "file not found under source '%s'", uri);
    set_err(err, err_size, msg);
    return -1;
}

static int fetch_from_direct_file_url(const char *url, const dl_entry *entry, const char *part_path,
                                      uint64_t resume_from, char *err, size_t err_size) {
    char src_path[4096];
    if (parse_file_uri(url, src_path, sizeof(src_path)) != 0) {
        set_err(err, err_size, "invalid file:/// URL");
        return -1;
    }
    return copy_from_file(src_path, part_path, entry->size, resume_from, err, err_size);
}

#ifdef SLUICE_HAVE_CURL
typedef struct {
    CURL     *curl;
    FILE     *fp;
    uint64_t  written;
    uint64_t  limit;
    uint64_t  resume_from;
    int       checked_status;
    int       range_ignored;
    int       overflow;
    int       write_err;
} curl_write_state;

static size_t curl_write_cb(char *ptr, size_t size, size_t nmemb, void *userdata) {
    curl_write_state *st = (curl_write_state *)userdata;
    size_t n = size * nmemb;
    if (size != 0 && n / size != nmemb) {
        st->overflow = 1;
        return 0;
    }
    if (n == 0) {
        return 0;
    }
    if (st->resume_from > 0 && !st->checked_status) {
        long code = 0;
        curl_easy_getinfo(st->curl, CURLINFO_RESPONSE_CODE, &code);
        st->checked_status = 1;
        if (code == 200L) {
            // Server ignored Range header and sent full body; abort cleanly so caller retries from 0.
            st->range_ignored = 1;
            return 0;
        }
        if (code != 206L) {
            return 0;
        }
    }
    if (st->written > st->limit || (uint64_t)n > st->limit - st->written) {
        st->overflow = 1;
        return 0;
    }
    size_t w = fwrite(ptr, 1, n, st->fp);
    if (w != n) {
        st->write_err = 1;
        return 0;
    }
    st->written += (uint64_t)w;
    return w;
}

static int fetch_http_url(const char *url, const dl_entry *entry, const char *part_path,
                          uint64_t resume_from, char *err, size_t err_size) {
    CURL *curl = curl_easy_init();
    if (!curl) {
        set_err(err, err_size, "curl_easy_init failed");
        return -1;
    }

    int dfd = open(part_path, O_WRONLY | O_CREAT | O_NOFOLLOW | (resume_from > 0 ? O_APPEND : O_TRUNC), 0644);
    if (dfd < 0) {
        curl_easy_cleanup(curl);
        set_errf(err, err_size, "cannot open '%s' for writing: %s", part_path, strerror(errno));
        return -1;
    }
    FILE *fp = fdopen(dfd, resume_from > 0 ? "ab" : "wb");
    if (!fp) {
        int saved_errno = errno;
        close(dfd);
        curl_easy_cleanup(curl);
        set_errf(err, err_size, "cannot fdopen '%s' for writing: %s", part_path, strerror(saved_errno));
        return -1;
    }

    curl_write_state st;
    st.curl = curl;
    st.fp = fp;
    st.written = resume_from;
    st.limit = entry->size;
    st.resume_from = resume_from;
    st.checked_status = 0;
    st.range_ignored = 0;
    st.overflow = 0;
    st.write_err = 0;

    char curl_err[CURL_ERROR_SIZE];
    curl_err[0] = '\0';

    const int is_https = (strncmp(url, "https://", 8) == 0);
    curl_easy_setopt(curl, CURLOPT_URL, url);
    const char *ca = getenv("CURL_CA_BUNDLE");
    if (!ca || !*ca) ca = getenv("SSL_CERT_FILE");
    if (ca && *ca) curl_easy_setopt(curl, CURLOPT_CAINFO, ca);
#if defined(LIBCURL_VERSION_NUM) && LIBCURL_VERSION_NUM >= 0x075500
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, is_https ? "https" : "http,https");
    curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, is_https ? "https" : "http,https");
#else
    const long proto = is_https ? CURLPROTO_HTTPS : (CURLPROTO_HTTP | CURLPROTO_HTTPS);
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS, proto);
    curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS, proto);
#endif
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 10L);
    curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "sluice-download");
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, curl_err);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &st);
    if (resume_from > 0) {
        curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE, (curl_off_t)resume_from);
    }

    CURLcode res = curl_easy_perform(curl);
    long code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
    curl_easy_cleanup(curl);

    if (fclose(fp) != 0) {
        set_err(err, err_size, "close error on .part file");
        return -1;
    }

    if (st.range_ignored || (resume_from > 0 && res == CURLE_RANGE_ERROR && (code == 200L || code == 0L))) {
        // Server ignored Range and replied 200 OK (newer libcurl returns CURLE_RANGE_ERROR before invoking write_cb);
        // retry cleanly from 0 once (opens with O_TRUNC).
        return fetch_http_url(url, entry, part_path, 0, err, err_size);
    }

    if (res != CURLE_OK) {
        if (st.overflow) {
            unlink(part_path);
            set_err(err, err_size, "remote response exceeded expected file size");
        } else if (st.write_err) {
            set_err(err, err_size, "write error to .part file");
        } else if (curl_err[0] != '\0') {
            set_err(err, err_size, curl_err);
        } else {
            set_err(err, err_size, curl_easy_strerror(res));
        }
        return -1;
    }

    if (resume_from > 0 && code != 206L) {
        if (code == 200L) {
            // Empty or non-chunked 200 response where Range was ignored; restart cleanly from 0 once.
            return fetch_http_url(url, entry, part_path, 0, err, err_size);
        }
        set_errf(err, err_size, "unexpected HTTP status %ld on ranged request", code);
        return -1;
    }
    return 0;
}

static int fetch_from_http_uri(const char *uri, const dl_entry *entry, const char *part_path,
                               uint64_t resume_from, char *err, size_t err_size) {
    size_t ulen = strlen(uri);
    while (ulen > 0 && uri[ulen - 1u] == '/') {
        ulen--;
    }
    char url[4096];
    int uw = snprintf(url, sizeof(url), "%.*s/%s/resolve/%s/%s",
                      (int)ulen, uri, entry->repo, entry->revision, entry->remote_path);
    if (uw < 0 || (size_t)uw >= sizeof(url)) {
        set_err(err, err_size, "constructed URL too long");
        return -1;
    }
    return fetch_http_url(url, entry, part_path, resume_from, err, err_size);
}
#else
static int fetch_http_url(const char *url, const dl_entry *entry, const char *part_path,
                          uint64_t resume_from, char *err, size_t err_size) {
    (void)url;
    (void)entry;
    (void)part_path;
    (void)resume_from;
    set_err(err, err_size, "http/https transport requires libcurl (rebuild with libcurl-dev and -DSLUICE_DOWNLOAD_CURL=ON)");
    return -1;
}

static int fetch_from_http_uri(const char *uri, const dl_entry *entry, const char *part_path,
                               uint64_t resume_from, char *err, size_t err_size) {
    (void)uri;
    (void)entry;
    (void)part_path;
    (void)resume_from;
    set_err(err, err_size, "http/https transport requires libcurl (rebuild with libcurl-dev and -DSLUICE_DOWNLOAD_CURL=ON)");
    return -1;
}
#endif

int dl_fetch_entry(const dl_entry *entry, const dl_fetch_opts *opts, char *err, size_t err_size) {
    char target[4096];
    if (entry->path && entry->path[0] != '\0') {
        if (dl_expand_tilde(entry->path, target, sizeof(target)) != 0) {
            set_err(err, err_size, "invalid target path");
            return -1;
        }
    } else if (dl_target_path(opts->base_dir, entry, target, sizeof(target)) != 0) {
        set_err(err, err_size, "invalid target path");
        return -1;
    }

    const int local_only = (entry->path != NULL && entry->url == NULL && entry->repo == NULL);
    const int check_size = entry->has_size || !entry->path || entry->size > 0;
    const int check_sha  = entry->has_sha256 || !entry->path || entry->sha256[0] != '\0';

    char part[4096];
    int pw = snprintf(part, sizeof(part), "%s.part", target);
    if (pw < 0 || (size_t)pw >= sizeof(part)) {
        set_err(err, err_size, ".part path too long");
        return -1;
    }

    struct stat target_st;
    if (lstat(target, &target_st) == 0) {
        if (!S_ISREG(target_st.st_mode)) {
            set_errf(err, err_size, "%s: '%s' is not a regular file", entry->name, target);
            return -1;
        }
        int vr = dl_verify_file(target, entry, err, err_size);
        if (vr == 0) {
            if (local_only && !check_size && !check_sha) {
                printf("%s: local-only entry present (%s)\n", entry->name, target);
            } else {
                printf("%s: already verified (%s)\n", entry->name, target);
            }
            return 0;
        }
        return -1;
    } else if (errno != ENOENT) {
        char msg[512];
        snprintf(msg, sizeof(msg), "%s: cannot stat '%s': %s", entry->name, target, strerror(errno));
        set_err(err, err_size, msg);
        return -1;
    }

    if (local_only) {
        set_errf(err, err_size, "%s: local-only entry has no download source and was not found (%s)",
                 entry->name, target);
        return -1;
    }

    if (opts->verify_only) {
        char msg[512];
        snprintf(msg, sizeof(msg), "%s: missing (%s)", entry->name, target);
        set_err(err, err_size, msg);
        return -1;
    }

    if (!entry->url && opts->nsources == 0) {
        set_err(err, err_size, "no download sources configured");
        return -1;
    }

    if (ensure_parent_dir(target) != 0) {
        char msg[512];
        snprintf(msg, sizeof(msg), "%s: cannot create directory for '%s': %s", entry->name, target, strerror(errno));
        set_err(err, err_size, msg);
        return -1;
    }

    uint64_t resume_from = 0;
    struct stat part_st;
    if (lstat(part, &part_st) == 0) {
        if (!S_ISREG(part_st.st_mode)) {
            set_errf(err, err_size, "%s: '%s' is not a regular file", entry->name, part);
            return -1;
        }
        uint64_t psize = (uint64_t)part_st.st_size;
        if (psize > entry->size) {
            unlink(part);
            set_errf(err, err_size, "%s: removed oversized partial file '%s' (%" PRIu64 " > %" PRIu64 " bytes)",
                     entry->name, part, psize, entry->size);
            return -1;
        }
        if (psize == entry->size) {
            if (dl_verify_file(part, entry, err, err_size) == 0) {
                if (rename(part, target) != 0) {
                    set_errf(err, err_size, "%s: cannot move '%s' to '%s': %s", entry->name, part, target, strerror(errno));
                    return -1;
                }
                printf("%s: verified (%s)\n", entry->name, target);
                return 0;
            }
            unlink(part);
            return -1;
        }
        resume_from = psize;
        printf("%s: resuming from %" PRIu64 " / %" PRIu64 " bytes\n", entry->name, resume_from, entry->size);
    }

    int fetched = 0;
    char last_err[512];
    last_err[0] = '\0';

    if (entry->url) {
        int rc = -1;
        if (strncmp(entry->url, "file://", 7) == 0) {
            rc = fetch_from_direct_file_url(entry->url, entry, part, resume_from, last_err, sizeof(last_err));
        } else if (strncmp(entry->url, "http://", 7) == 0 || strncmp(entry->url, "https://", 8) == 0) {
            rc = fetch_http_url(entry->url, entry, part, resume_from, last_err, sizeof(last_err));
        } else {
            snprintf(last_err, sizeof(last_err), "unsupported URL scheme: '%s'", entry->url);
        }
        if (rc == 0) {
            fetched = 1;
        }
    } else {
        for (size_t i = 0; i < opts->nsources; i++) {
            const char *uri = opts->sources[i];
            int rc = -1;
            if (strncmp(uri, "file://", 7) == 0) {
                rc = fetch_from_file_uri(uri, entry, part, resume_from, last_err, sizeof(last_err));
            } else if (strncmp(uri, "http://", 7) == 0 || strncmp(uri, "https://", 8) == 0) {
                rc = fetch_from_http_uri(uri, entry, part, resume_from, last_err, sizeof(last_err));
            } else {
                snprintf(last_err, sizeof(last_err), "unsupported source URI scheme: '%s'", uri);
            }
            if (rc == 0) {
                fetched = 1;
                break;
            }
            fprintf(stderr, "warning: %s: source %s failed: %s\n", entry->name, uri, last_err);
            // Re-check .part length before trying next source.
            if (lstat(part, &part_st) == 0) {
                if (!S_ISREG(part_st.st_mode)) {
                    set_errf(err, err_size, "%s: '%s' is not a regular file", entry->name, part);
                    return -1;
                }
                if ((uint64_t)part_st.st_size > entry->size) {
                    unlink(part);
                    set_err(err, err_size, "partial file exceeded expected size");
                    return -1;
                }
                resume_from = (uint64_t)part_st.st_size;
            } else {
                resume_from = 0;
            }
        }
    }

    if (!fetched) {
        if (last_err[0] != '\0') {
            char msg[600];
            snprintf(msg, sizeof(msg), "%s: download failed: %s", entry->name, last_err);
            set_err(err, err_size, msg);
        } else {
            set_err(err, err_size, "download failed from all sources");
        }
        return -1;
    }

    if (dl_verify_file(part, entry, err, err_size) != 0) {
        unlink(part);
        return -1;
    }

    if (rename(part, target) != 0) {
        set_errf(err, err_size, "%s: cannot move '%s' to '%s': %s", entry->name, part, target, strerror(errno));
        return -1;
    }

    printf("%s: verified and saved (%s)\n", entry->name, target);
    return 0;
}
