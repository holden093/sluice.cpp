#include "request.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "agent_util.h"
#include "yyjson.h"

#define MAX_SETTINGS_BYTES 65536
#define MAX_IMAGE_FILE_BYTES (16u * 1024u * 1024u)

const char *agent_detect_image_mime(const uint8_t *buf, size_t n) {
    if (!buf || !n) return NULL;
    if (n >= 3 && buf[0] == 0xff && buf[1] == 0xd8 && buf[2] == 0xff) return "image/jpeg";
    if (n >= 8 && buf[0] == 0x89 && buf[1] == 'P' && buf[2] == 'N' && buf[3] == 'G' &&
        buf[4] == 0x0d && buf[5] == 0x0a && buf[6] == 0x1a && buf[7] == 0x0a)
        return "image/png";
    if (n >= 12 && !memcmp(buf, "RIFF", 4) && !memcmp(buf + 8, "WEBP", 4)) return "image/webp";
    if (n >= 6 && (!memcmp(buf, "GIF87a", 6) || !memcmp(buf, "GIF89a", 6))) return "image/gif";
    if (n >= 2 && buf[0] == 'B' && buf[1] == 'M') return "image/bmp";
    if (n >= 4 && ((buf[0] == 'I' && buf[1] == 'I' && buf[2] == 0x2a && buf[3] == 0x00) ||
                   (buf[0] == 'M' && buf[1] == 'M' && buf[2] == 0x00 && buf[3] == 0x2a) ||
                   (buf[0] == 'I' && buf[1] == 'I' && buf[2] == 0x2b && buf[3] == 0x00) ||
                   (buf[0] == 'M' && buf[1] == 'M' && buf[2] == 0x00 && buf[3] == 0x2b)))
        return "image/tiff";
    return NULL;
}

const char *agent_sniff_image_file(const char *path) {
    if (!path || !*path) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    struct stat st;
    if (fstat(fileno(f), &st) || !S_ISREG(st.st_mode)) {
        fclose(f);
        return NULL;
    }
    uint8_t hdr[16];
    size_t n = fread(hdr, 1, sizeof hdr, f);
    fclose(f);
    return agent_detect_image_mime(hdr, n);
}

static char *b64_encode(const uint8_t *in, size_t n, const char *prefix) {
    size_t plen = strlen(prefix);
    size_t olen = ((n + 2) / 3) * 4;
    char *out = malloc(plen + olen + 1);
    if (!out) return NULL;
    memcpy(out, prefix, plen);
    size_t wrote = agent_b64_encode(in, n, out + plen);
    out[plen + wrote] = 0;
    return out;
}

int agent_image_load_file(const char *path, chat_image *out, char *err, size_t errn) {
    memset(out, 0, sizeof *out);
    if (!path || !*path) {
        snprintf(err, errn, "image path is empty");
        return -1;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, errn, "cannot open image %s: %s", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fileno(f), &st) || !S_ISREG(st.st_mode)) {
        fclose(f);
        snprintf(err, errn, "%s is not a regular file", path);
        return -1;
    }
    if (st.st_size <= 0) {
        fclose(f);
        snprintf(err, errn, "image %s is empty", path);
        return -1;
    }
    if ((uint64_t)st.st_size > MAX_IMAGE_FILE_BYTES) {
        fclose(f);
        snprintf(err, errn, "image %s is too large (limit %u MiB)", path, MAX_IMAGE_FILE_BYTES / (1024u * 1024u));
        return -1;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *buf = malloc(sz);
    if (!buf) {
        fclose(f);
        snprintf(err, errn, "out of memory reading %s", path);
        return -1;
    }
    size_t got = fread(buf, 1, sz, f);
    int bad = ferror(f) || got != sz;
    fclose(f);
    if (bad) {
        free(buf);
        snprintf(err, errn, "cannot read image %s: %s", path, strerror(errno));
        return -1;
    }
    const char *mime = agent_detect_image_mime(buf, sz);
    if (!mime) {
        free(buf);
        snprintf(err, errn, "unsupported image format for %s (supported: JPEG, PNG, WEBP, GIF, BMP, TIFF)", path);
        return -1;
    }
    char prefix[80];
    snprintf(prefix, sizeof prefix, "data:%s;base64,", mime);
    char *url = b64_encode(buf, sz, prefix);
    free(buf);
    if (!url) {
        snprintf(err, errn, "out of memory encoding %s", path);
        return -1;
    }
    out->data_url = url;
    out->label = strdup(path);
    return 0;
}

void chat_image_free(chat_image *img) {
    if (!img) return;
    free(img->data_url);
    free(img->label);
    img->data_url = NULL;
    img->label = NULL;
}

void chat_message_free(chat_message *m) {
    if (!m) return;
    free(m->content);
    free(m->reasoning);
    free(m->tool_call_id);
    for (size_t i = 0; i < m->n_images; i++) chat_image_free(&m->images[i]);
    free(m->images);
    for (size_t i = 0; i < m->n_calls; i++) {
        free(m->calls[i].id);
        free(m->calls[i].name);
        free(m->calls[i].arguments);
    }
    free(m->calls);
    m->content = NULL;
    m->reasoning = NULL;
    m->tool_call_id = NULL;
    m->images = NULL;
    m->n_images = 0;
    m->calls = NULL;
    m->n_calls = 0;
}

int agent_settings_load(const char *path, settings *st, char *err, size_t errn) {
    memset(st, 0, sizeof *st);
    FILE *f = fopen(path, "rb");
    char *text = f ? malloc(MAX_SETTINGS_BYTES + 1) : NULL;
    size_t n = text ? fread(text, 1, MAX_SETTINGS_BYTES + 1, f) : 0;
    int bad = !text || ferror(f) || n > MAX_SETTINGS_BYTES;
    if (bad)
        snprintf(err, errn, "cannot read the settings file %s: %s", path,
                 n > MAX_SETTINGS_BYTES ? "it is too large" : strerror(errno));
    if (f) fclose(f);
    profile *p = NULL;
    if (!bad) {
        text[n] = 0;
        p = profile_parse(text, path, err, errn);
    }
    free(text);
    if (!p) return -1;
    settings_apply(st, p, -1, path);
    profile_free(p);
    return 0;
}

char *agent_chat_json(const settings *st, const char *model, const char *system, const chat_message *messages, size_t n,
                      const char *tools, long max_tokens) {
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    if (!d) return NULL;
    yyjson_mut_val *root = yyjson_mut_obj(d);
    yyjson_mut_doc_set_root(d, root);
    yyjson_mut_obj_add_str(d, root, "model", model);
    yyjson_mut_val *list = yyjson_mut_obj_add_arr(d, root, "messages");
    if (system) {  // the OpenAI form: the first message
        yyjson_mut_val *first = yyjson_mut_arr_add_obj(d, list);
        yyjson_mut_obj_add_str(d, first, "role", "system");
        yyjson_mut_obj_add_str(d, first, "content", system);
    }
    for (size_t i = 0; i < n; i++) {
        yyjson_mut_val *m = yyjson_mut_arr_add_obj(d, list);
        yyjson_mut_obj_add_str(d, m, "role", messages[i].role);
        const chat_message *msg = &messages[i];
        if (msg->n_images && msg->images) {
            yyjson_mut_val *parts = yyjson_mut_obj_add_arr(d, m, "content");
            if (msg->content && *msg->content) {
                yyjson_mut_val *tp = yyjson_mut_arr_add_obj(d, parts);
                yyjson_mut_obj_add_str(d, tp, "type", "text");
                yyjson_mut_obj_add_str(d, tp, "text", msg->content);
            }
            for (size_t k = 0; k < msg->n_images; k++) {
                if (!msg->images[k].data_url) continue;
                yyjson_mut_val *ip = yyjson_mut_arr_add_obj(d, parts);
                yyjson_mut_obj_add_str(d, ip, "type", "image_url");
                yyjson_mut_val *iu = yyjson_mut_obj_add_obj(d, ip, "image_url");
                yyjson_mut_obj_add_str(d, iu, "url", msg->images[k].data_url);
            }
        } else {
            yyjson_mut_obj_add_str(d, m, "content", msg->content);
        }
        if (msg->reasoning) yyjson_mut_obj_add_str(d, m, "reasoning_content", msg->reasoning);
        if (msg->tool_call_id) yyjson_mut_obj_add_str(d, m, "tool_call_id", msg->tool_call_id);
        if (!msg->n_calls) continue;
        yyjson_mut_val *calls = yyjson_mut_obj_add_arr(d, m, "tool_calls");
        for (size_t k = 0; k < msg->n_calls; k++) {
            yyjson_mut_val *call = yyjson_mut_arr_add_obj(d, calls);
            yyjson_mut_obj_add_str(d, call, "id", msg->calls[k].id);
            yyjson_mut_obj_add_str(d, call, "type", "function");
            yyjson_mut_val *f = yyjson_mut_obj_add_obj(d, call, "function");
            yyjson_mut_obj_add_str(d, f, "name", msg->calls[k].name);
            yyjson_mut_obj_add_str(d, f, "arguments", msg->calls[k].arguments);
        }
    }
    yyjson_doc *offered = tools ? yyjson_read(tools, strlen(tools), 0) : NULL;
    if (offered) yyjson_mut_obj_add_val(d, root, "tools", yyjson_val_mut_copy(d, yyjson_doc_get_root(offered)));
    yyjson_mut_obj_add_bool(d, root, "stream", 1);
    yyjson_mut_obj_add_bool(d, yyjson_mut_obj_add_obj(d, root, "stream_options"), "include_usage", 1);
    if (max_tokens > 0) yyjson_mut_obj_add_sint(d, root, "max_tokens", max_tokens);

    static const struct {
        int key, whole;
        const char *name;
    } numbers[] = {{PK_TEMP, 0, "temperature"}, {PK_TOP_P, 0, "top_p"}, {PK_TOP_K, 1, "top_k"}, {PK_MIN_P, 0, "min_p"},
                   {PK_PRESENCE, 0, "presence_penalty"}};
    for (size_t i = 0; i < sizeof numbers / sizeof *numbers; i++) {
        const setting *s = &st->v[numbers[i].key];
        if (!s->set) continue;
        if (numbers[i].whole)
            yyjson_mut_obj_add_sint(d, root, numbers[i].name, (long long)s->num);
        else
            yyjson_mut_obj_add_real(d, root, numbers[i].name, s->num);
    }
    const int off = st->v[PK_THINK].set && st->v[PK_THINK].num == 0;
    if (st->v[PK_THINK].set) yyjson_mut_obj_add_bool(d, root, "enable_thinking", !off);
    if (!off && st->v[PK_EFFORT].str) yyjson_mut_obj_add_str(d, root, "reasoning_effort", st->v[PK_EFFORT].str);

    char *out = yyjson_mut_write(d, 0, NULL);  // fails on text that is not UTF-8
    yyjson_mut_doc_free(d);
    yyjson_doc_free(offered);
    return out;
}

char *agent_request_json(const settings *st, const char *model, const char *prompt, long max_tokens) {
    const chat_message m = {.role = "user", .content = (char *)prompt};  // only read
    return agent_chat_json(st, model, NULL, &m, 1, NULL, max_tokens);
}
