#include "request.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "yyjson.h"

#define MAX_DECODED_IMAGE_BYTES (16u * 1024u * 1024u)

// ---- self-contained SHA-256 (FIPS 180-4) and strict base64 for image parts

static uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

static void sha256_transform(uint32_t st[8], const uint8_t block[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) | (uint32_t)block[i * 4 + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void srv_sha256_hex(const uint8_t *data, size_t len, char out[65]) {
    uint32_t st[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf[64];
    size_t off = 0;
    while (len - off >= 64) {
        sha256_transform(st, data + off);
        off += 64;
    }
    size_t rem = len - off;
    if (rem) memcpy(buf, data + off, rem);
    buf[rem++] = 0x80;
    if (rem > 56) {
        memset(buf + rem, 0, 64 - rem);
        sha256_transform(st, buf);
        rem = 0;
    }
    memset(buf + rem, 0, 56 - rem);
    uint64_t bits = (uint64_t)len * 8u;
    for (int i = 0; i < 8; i++) buf[56 + i] = (uint8_t)(bits >> (56 - i * 8));
    sha256_transform(st, buf);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        out[i * 8 + 0] = hex[(st[i] >> 28) & 15];
        out[i * 8 + 1] = hex[(st[i] >> 24) & 15];
        out[i * 8 + 2] = hex[(st[i] >> 20) & 15];
        out[i * 8 + 3] = hex[(st[i] >> 16) & 15];
        out[i * 8 + 4] = hex[(st[i] >> 12) & 15];
        out[i * 8 + 5] = hex[(st[i] >> 8) & 15];
        out[i * 8 + 6] = hex[(st[i] >> 4) & 15];
        out[i * 8 + 7] = hex[st[i] & 15];
    }
    out[64] = 0;
}

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return (int)(c - 'a' + 26);
    if (c >= '0' && c <= '9') return (int)(c - '0' + 52);
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static int valid_image_media(const char *mt) {
    return mt && (!strcmp(mt, "image/jpeg") || !strcmp(mt, "image/png") || !strcmp(mt, "image/webp") ||
                  !strcmp(mt, "image/gif") || !strcmp(mt, "image/bmp") || !strcmp(mt, "image/tiff") ||
                  !strcmp(mt, "image/x-tiff"));
}

static int sniffable_image_media(const char *mt) {
    return mt && (!strcmp(mt, "application/octet-stream") || !strncmp(mt, "image/", 6));
}

static const char *srv_detect_image_mime(const uint8_t *buf, size_t n) {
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

// every allocation of a request, freed together
typedef struct block {
    struct block *next;
    max_align_t data[];
} block;

typedef struct {
    chat_request pub;  // first: chat_request_free gets the whole object
    yyjson_doc *doc;
    char *tools_json;  // from yyjson, freed with free()
    block *blocks;
    char *err;
    size_t errn;
} parsed;

__attribute__((format(printf, 2, 3))) static int bad(parsed *p, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(p->err, p->errn, fmt, ap);
    va_end(ap);
    return -1;
}

static void *grab(parsed *p, size_t n) {
    block *b = n < SIZE_MAX / 2 ? calloc(1, sizeof *b + n) : NULL;
    if (!b) {
        bad(p, "The server is out of memory.");
        return NULL;
    }
    b->next = p->blocks;
    p->blocks = b;
    return b->data;
}

// the member, with null counting as absent
static yyjson_val *member(yyjson_val *obj, const char *key) {
    yyjson_val *v = yyjson_obj_get(obj, key);
    return yyjson_is_null(v) ? NULL : v;
}

// a string without U+0000, which would cut a C string short
static const char *text_of(yyjson_val *v) {
    const char *s = yyjson_get_str(v);
    return s && strlen(s) == yyjson_get_len(v) ? s : NULL;
}

// strict RFC 4648 base64 decoder allocating into p's arena; rejects invalid chars, bad padding, and empty output
static int decode_image_b64(parsed *p, const char *where, const char *b64, size_t len, const char *media_type,
                            size_t offset, engine_image *out) {
    int known_mt = valid_image_media(media_type);
    if (!known_mt && !sniffable_image_media(media_type))
        return bad(p, "%s: unsupported image media type \"%.40s\" (supported: image/jpeg, image/png, image/webp, image/gif, image/bmp, image/tiff).",
                   where, media_type ? media_type : "");
    if (!len || (len % 4) != 0)
        return bad(p, "%s: image data is not valid base64.", where);
    size_t pad = 0;
    if (b64[len - 1] == '=') pad++;
    if (len >= 2 && b64[len - 2] == '=') pad++;
    size_t decoded_len = (len / 4) * 3 - pad;
    if (!decoded_len)
        return bad(p, "%s: decoded image data is empty.", where);
    if (decoded_len > MAX_DECODED_IMAGE_BYTES)
        return bad(p, "%s: decoded image exceeds the %u MiB limit.", where, MAX_DECODED_IMAGE_BYTES / (1024u * 1024u));
    uint8_t *buf = grab(p, decoded_len);
    if (!buf) return -1;
    size_t o = 0;
    for (size_t k = 0; k < len; k += 4) {
        int c0 = b64_val((unsigned char)b64[k]);
        int c1 = b64_val((unsigned char)b64[k + 1]);
        int p2 = b64[k + 2] == '=', p3 = b64[k + 3] == '=';
        int c2 = p2 ? 0 : b64_val((unsigned char)b64[k + 2]);
        int c3 = p3 ? 0 : b64_val((unsigned char)b64[k + 3]);
        if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0)
            return bad(p, "%s: image data contains invalid base64 characters.", where);
        if ((p2 && !p3) || ((p2 || p3) && k + 4 != len))
            return bad(p, "%s: image data has invalid base64 padding.", where);
        if (p2 && (c1 & 0x0f))
            return bad(p, "%s: image data has non-zero base64 padding bits.", where);
        if (!p2 && p3 && (c2 & 0x03))
            return bad(p, "%s: image data has non-zero base64 padding bits.", where);
        uint32_t v = ((uint32_t)c0 << 18) | ((uint32_t)c1 << 12) | ((uint32_t)c2 << 6) | (uint32_t)c3;
        buf[o++] = (uint8_t)(v >> 16);
        if (!p2) buf[o++] = (uint8_t)(v >> 8);
        if (!p3) buf[o++] = (uint8_t)v;
    }
    const char *sniffed = srv_detect_image_mime(buf, o);
    if (!known_mt && !sniffed)
        return bad(p, "%s: unsupported image media type \"%.40s\" (supported: image/jpeg, image/png, image/webp, image/gif, image/bmp, image/tiff).",
                   where, media_type ? media_type : "");
    const char *final_mt = sniffed ? sniffed : media_type;
    size_t mt_len = strlen(final_mt);
    char *mt_copy = grab(p, mt_len + 1);
    if (!mt_copy) return -1;
    memcpy(mt_copy, final_mt, mt_len + 1);
    out->bytes = buf;
    out->n_bytes = o;
    out->media_type = mt_copy;
    out->offset = offset;
    srv_sha256_hex(buf, o, out->sha256_hex);
    return 0;
}

static int parse_data_url_image(parsed *p, const char *where, const char *url, size_t url_len,
                                size_t offset, engine_image *out) {
    if (!url || !*url)
        return bad(p, "%s: image_url.url must be a non-empty string.", where);
    if (!strncmp(url, "http://", 7) || !strncmp(url, "https://", 8) || strncmp(url, "data:", 5) != 0)
        return bad(p, "%s: only base64 data URLs are supported for image_url (remote URLs are not supported).", where);
    const char *mt_start = url + 5;
    const char *semi = strstr(mt_start, ";base64,");
    if (!semi || semi == mt_start)
        return bad(p, "%s: image_url.url must use the format data:image/<type>;base64,<data>.", where);
    size_t mt_len = (size_t)(semi - mt_start);
    char mt[64];
    if (mt_len >= sizeof mt)
        return bad(p, "%s: unsupported image media type.", where);
    memcpy(mt, mt_start, mt_len);
    mt[mt_len] = 0;
    const char *b64 = semi + 8;
    size_t b64_len = url_len - (size_t)(b64 - url);
    return decode_image_b64(p, where, b64, b64_len, mt, offset, out);
}

// content: a string, or a list of text and image_url parts
static int content_of(parsed *p, yyjson_val *v, size_t i, engine_message *m) {
    char where[48];
    snprintf(where, sizeof where, "messages[%zu].content", i);
    if (yyjson_is_str(v)) {
        m->content = text_of(v);
        return m->content ? 0 : bad(p, "messages[%zu].content holds the character U+0000.", i);
    }
    if (!yyjson_is_arr(v)) return bad(p, "messages[%zu].content must be a string or a list of text parts.", i);
    size_t total = 0, n_imgs = 0, idx, max;
    yyjson_val *part;
    yyjson_arr_foreach(v, idx, max, part) {
        const char *type = text_of(yyjson_obj_get(part, "type"));
        if (!type)
            return bad(p, "messages[%zu].content: every part needs a type string.", i);
        if (!strcmp(type, "text")) {
            if (!text_of(yyjson_obj_get(part, "text")))
                return bad(p, "messages[%zu].content: a \"text\" part needs a text string.", i);
            total += yyjson_get_len(yyjson_obj_get(part, "text"));
        } else if (!strcmp(type, "image_url")) {
            if (strcmp(m->role, "user") && strcmp(m->role, "tool"))
                return bad(p, "messages[%zu].content: images are only supported on user and tool messages.", i);
            yyjson_val *iu = yyjson_obj_get(part, "image_url");
            if (!yyjson_is_obj(iu) || !text_of(yyjson_obj_get(iu, "url")))
                return bad(p, "messages[%zu].content: an \"image_url\" part needs an image_url object with a url string.", i);
            n_imgs++;
        } else {
            return bad(p, "messages[%zu].content: only parts of type \"text\" and \"image_url\" are supported.", i);
        }
    }
    char *all = grab(p, total + 1);
    if (!all) return -1;
    engine_image *imgs = n_imgs ? grab(p, n_imgs * sizeof *imgs) : NULL;
    if (n_imgs && !imgs) return -1;
    size_t at = 0, im = 0;
    yyjson_arr_foreach(v, idx, max, part) {
        const char *type = yyjson_get_str(yyjson_obj_get(part, "type"));
        if (!strcmp(type, "text")) {
            yyjson_val *t = yyjson_obj_get(part, "text");
            memcpy(all + at, yyjson_get_str(t), yyjson_get_len(t));
            at += yyjson_get_len(t);
        } else {
            yyjson_val *u = yyjson_obj_get(yyjson_obj_get(part, "image_url"), "url");
            if (parse_data_url_image(p, where, yyjson_get_str(u), yyjson_get_len(u), at, &imgs[im++]))
                return -1;
        }
    }
    m->content = all;
    m->images = imgs;
    m->n_images = n_imgs;
    return 0;
}

static int tool_calls_of(parsed *p, yyjson_val *v, size_t i, engine_message *m) {
    if (strcmp(m->role, "assistant") || !yyjson_is_arr(v))
        return bad(p, "messages[%zu].tool_calls must be a list, on an assistant message.", i);
    size_t n = yyjson_arr_size(v), idx, max;
    engine_tool_call *calls = grab(p, n * sizeof *calls);
    if (!calls) return -1;
    yyjson_val *call;
    yyjson_arr_foreach(v, idx, max, call) {
        yyjson_val *f = yyjson_obj_get(call, "function"), *type = member(call, "type");
        if (type && (!text_of(type) || strcmp(text_of(type), "function")))
            return bad(p, "messages[%zu].tool_calls[%zu].type must be \"function\".", i, idx);
        calls[idx].id = text_of(yyjson_obj_get(call, "id"));
        calls[idx].name = text_of(yyjson_obj_get(f, "name"));
        calls[idx].arguments = text_of(yyjson_obj_get(f, "arguments"));
        if (!calls[idx].id || !*calls[idx].id || !calls[idx].name || !*calls[idx].name || !calls[idx].arguments)
            return bad(p, "messages[%zu].tool_calls[%zu] needs an id and a function with name and arguments strings.", i, idx);
    }
    m->tool_calls = calls;
    m->n_tool_calls = n;
    return 0;
}

// the id of a call and the message that made it
typedef struct {
    const char *id;
    size_t at;
} made;

static int by_id(const void *a, const void *b) {
    const made *x = a, *y = b;
    int c = strcmp(x->id, y->id);
    return c ? c : x->at < y->at ? -1 : x->at > y->at;
}

// Each tool result must answer a call of an earlier assistant message. Sorted once, so a long history stays quick.
static int results_have_calls(parsed *p, const engine_message *all, size_t n, const char *field) {
    size_t calls = 0, k = 0;
    for (size_t i = 0; i < n; i++) calls += all[i].n_tool_calls;
    made *list = grab(p, calls * sizeof *list);
    if (!list) return -1;
    for (size_t i = 0; i < n; i++)
        for (size_t c = 0; c < all[i].n_tool_calls; c++) list[k++] = (made){all[i].tool_calls[c].id, i};
    qsort(list, calls, sizeof *list, by_id);
    for (size_t i = 0; i < n; i++) {
        if (strcmp(all[i].role, "tool")) continue;
        size_t low = 0, high = calls;  // the first entry with this id has its earliest message
        while (low < high) {
            size_t mid = low + (high - low) / 2;
            if (strcmp(list[mid].id, all[i].tool_call_id) < 0)
                low = mid + 1;
            else
                high = mid;
        }
        if (low == calls || strcmp(list[low].id, all[i].tool_call_id) || list[low].at > i)
            return bad(p, "messages[%zu].%s names no call of an earlier assistant message.", i, field);
    }
    return 0;
}

static int messages_of(parsed *p, yyjson_val *v) {
    size_t n = yyjson_arr_size(v), i, max;
    if (!yyjson_is_arr(v) || !n) return bad(p, "messages must be a list with at least one message.");
    engine_message *all = grab(p, n * sizeof *all);
    if (!all) return -1;
    yyjson_val *msg;
    yyjson_arr_foreach(v, i, max, msg) {
        engine_message *m = &all[i];
        if (!yyjson_is_obj(msg)) return bad(p, "messages[%zu] must be an object.", i);
        m->role = text_of(yyjson_obj_get(msg, "role"));
        if (!m->role || (strcmp(m->role, "system") && strcmp(m->role, "user") && strcmp(m->role, "assistant") &&
                         strcmp(m->role, "tool")))
            return bad(p, "messages[%zu].role must be system, user, assistant or tool.", i);
        yyjson_val *x = member(msg, "tool_calls");
        if (x && tool_calls_of(p, x, i, m)) return -1;
        x = member(msg, "content");
        if (x && content_of(p, x, i, m)) return -1;
        x = member(msg, "reasoning_content");
        if (x && !(m->reasoning = text_of(x))) return bad(p, "messages[%zu].reasoning_content must be a string.", i);
        if (!m->content && !m->n_images && !(!strcmp(m->role, "assistant") && (m->n_tool_calls || m->reasoning)))
            return bad(p, "messages[%zu] has no content.", i);
        if (!strcmp(m->role, "tool") && !(m->tool_call_id = text_of(yyjson_obj_get(msg, "tool_call_id"))))
            return bad(p, "messages[%zu] is a tool result and needs a tool_call_id string.", i);
    }
    p->pub.engine.messages = all;
    p->pub.engine.n_messages = n;
    return results_have_calls(p, all, n, "tool_call_id");
}

// "auto", "none", "required" or one function
static int choice_of(parsed *p, yyjson_val *choice) {
    engine_request *e = &p->pub.engine;
    static const char *const words[] = {"auto", "none", "required"};
    const char *c = choice ? text_of(choice) : "auto";
    for (int i = 0; c && i < 3; i++)
        if (!strcmp(c, words[i])) {
            e->tool_choice = (engine_tool_choice)i;
            return 0;
        }
    const char *type = text_of(yyjson_obj_get(choice, "type"));
    const char *name = text_of(yyjson_obj_get(yyjson_obj_get(choice, "function"), "name"));
    if (!type || strcmp(type, "function") || !name || !*name)
        return bad(p, "tool_choice must be \"auto\", \"none\", \"required\" or name a function.");
    e->tool_choice = ENG_TOOL_NAMED;
    e->tool_name = name;
    return 0;
}

static int by_text(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }

// Two functions with one name would leave a call ambiguous. Sorted, so that a long list stays quick.
static int names_unique(parsed *p, const char **names, size_t n) {
    qsort(names, n, sizeof *names, by_text);
    for (size_t i = 1; i < n; i++)
        if (!strcmp(names[i - 1], names[i])) return bad(p, "tools gives the function \"%.40s\" twice.", names[i]);
    return 0;
}

static int names_differ(parsed *p, yyjson_val *tools) {
    size_t n = yyjson_arr_size(tools), i, max;
    const char **names = grab(p, n * sizeof *names);
    if (!names) return -1;
    yyjson_val *t;
    yyjson_arr_foreach(tools, i, max, t) names[i] = yyjson_get_str(yyjson_obj_get(yyjson_obj_get(t, "function"), "name"));
    return names_unique(p, names, n);
}

static int tools_of(parsed *p, yyjson_val *root) {
    yyjson_val *tools = member(root, "tools"), *choice = member(root, "tool_choice");
    if (choice_of(p, choice)) return -1;
    engine_request *e = &p->pub.engine;
    if (tools && !yyjson_is_arr(tools)) return bad(p, "tools must be a list.");
    int found = 0;
    size_t i, max;
    yyjson_val *t;
    yyjson_arr_foreach(tools, i, max, t) {
        const char *type = text_of(yyjson_obj_get(t, "type"));
        yyjson_val *fn = yyjson_obj_get(t, "function");
        const char *name = text_of(yyjson_obj_get(fn, "name"));
        if (!type || strcmp(type, "function") || !name || !*name)
            return bad(p, "tools[%zu] needs type \"function\" and a function with a name.", i);
        yyjson_val *x = member(fn, "description");
        if (x && !yyjson_is_str(x)) return bad(p, "tools[%zu].function.description must be a string.", i);
        x = member(fn, "parameters");
        if (x && !yyjson_is_obj(x)) return bad(p, "tools[%zu].function.parameters must be a JSON schema object.", i);
        found |= e->tool_name && !strcmp(e->tool_name, name);
    }
    if (tools && names_differ(p, tools)) return -1;
    if (e->tool_choice == ENG_TOOL_REQUIRED && !yyjson_arr_size(tools))
        return bad(p, "tool_choice \"required\" needs tools.");
    if (e->tool_choice == ENG_TOOL_NAMED && !found)
        return bad(p, "tool_choice names the function \"%.40s\", which is not in tools.", e->tool_name);
    if (!yyjson_arr_size(tools) || e->tool_choice == ENG_TOOL_NONE) return 0;
    p->tools_json = yyjson_val_write(tools, 0, NULL);
    if (!p->tools_json) return bad(p, "tools cannot be written back as JSON.");
    p->pub.engine.tools_json = p->tools_json;
    return 0;
}

static int flag_of(parsed *p, yyjson_val *obj, const char *key, int *out) {
    yyjson_val *v = member(obj, key);
    if (!v) return 0;
    if (!yyjson_is_bool(v)) return bad(p, "%s must be true or false.", key);
    *out = yyjson_get_bool(v);
    return 0;
}

static int number_of(parsed *p, yyjson_val *root, const char *key, double low, double high, unsigned bit, double *out) {
    yyjson_val *v = member(root, key);
    if (!v) return 0;
    double x = yyjson_get_num(v);
    if (!yyjson_is_num(v) || !(x >= low && x <= high)) {
        if (high >= 1e300) return bad(p, "%s must be a number of at least %g.", key, low);
        return bad(p, "%s must be a number from %g to %g.", key, low, high);
    }
    *out = x;
    p->pub.engine.set |= bit;
    return 0;
}

static int integer_of(parsed *p, yyjson_val *root, const char *key, int64_t low, int64_t *out, int *given) {
    yyjson_val *v = member(root, key);
    if (given) *given = 0;
    if (!v) return 0;
    // yyjson keeps non-negative integers as unsigned
    if (!yyjson_is_int(v) || (yyjson_is_uint(v) && yyjson_get_uint(v) > INT64_MAX) ||
        (yyjson_is_sint(v) && yyjson_get_sint(v) < low) || (yyjson_is_uint(v) && low > 0 && yyjson_get_uint(v) < (uint64_t)low))
        return bad(p, "%s must be a whole number%s.", key, low == INT64_MIN ? "" : low > 0 ? " above 0" : " of at least 0");
    *out = yyjson_is_uint(v) ? (int64_t)yyjson_get_uint(v) : yyjson_get_sint(v);
    if (given) *given = 1;
    return 0;
}

static int stop_of(parsed *p, yyjson_val *root) {
    yyjson_val *v = member(root, "stop");
    if (!v) return 0;
    size_t n = yyjson_is_arr(v) ? yyjson_arr_size(v) : 1;
    const char **list = grab(p, n * sizeof *list);
    if (!list) return -1;
    for (size_t i = 0; i < n; i++) {
        list[i] = text_of(yyjson_is_arr(v) ? yyjson_arr_get(v, i) : v);
        if (!list[i] || !*list[i]) return bad(p, "stop must be a non-empty string or a list of them.");
    }
    p->pub.engine.stop = list;
    p->pub.engine.n_stop = n;
    return 0;
}

static const char *known_preset(const char *const *presets, const char *name) {
    for (const char *const *k = presets; k && *k; k++)
        if (!strcmp(*k, name)) return *k;
    return NULL;
}

static int no_preset(parsed *p, const char *const *presets, const char *name) {
    char list[160] = "";
    size_t at = 0;
    for (const char *const *k = presets; k && *k && at < sizeof list; k++)
        at += (size_t)snprintf(list + at, sizeof list - at, "%s%s", at ? ", " : "", *k);
    return bad(p, "There is no preset \"%.40s\". The presets are: %s.", name, *list ? list : "none");
}

// Any model name is served by the loaded model. "sluice:NAME" asks for the preset NAME, which must exist: a mistyped one
// would otherwise run with other settings, unnoticed.
static int preset_of_model(parsed *p, const char *const *presets, const char *model) {
    if (!model || strncmp(model, "sluice:", 7)) return 0;
    p->pub.engine.preset = known_preset(presets, model + 7);
    return p->pub.engine.preset ? 0 : no_preset(p, presets, model + 7);
}

static int preset_of(parsed *p, yyjson_val *root, const char *const *presets) {
    yyjson_val *model = member(root, "model"), *field = member(root, "preset");
    if (model && !text_of(model)) return bad(p, "model must be a string.");
    if (preset_of_model(p, presets, text_of(model))) return -1;
    if (!field) return 0;
    const char *name = text_of(field);
    if (!name) return bad(p, "preset must be a string.");
    p->pub.engine.preset = known_preset(presets, name);
    return p->pub.engine.preset ? 0 : no_preset(p, presets, name);
}

static int options_of(parsed *p, yyjson_val *root, const char *const *presets) {
    engine_request *e = &p->pub.engine;
    if (flag_of(p, root, "stream", &p->pub.stream)) return -1;
    yyjson_val *so = member(root, "stream_options");
    if (so && !yyjson_is_obj(so)) return bad(p, "stream_options must be an object.");
    if (so && flag_of(p, so, "include_usage", &p->pub.include_usage)) return -1;

    if (number_of(p, root, "temperature", 0, 1e300, ENG_SET_TEMPERATURE, &e->temperature) ||
        number_of(p, root, "top_p", 0, 1, ENG_SET_TOP_P, &e->top_p) ||
        number_of(p, root, "min_p", 0, 1, ENG_SET_MIN_P, &e->min_p) ||
        number_of(p, root, "presence_penalty", -2, 2, ENG_SET_PRESENCE_PENALTY, &e->presence_penalty) ||
        number_of(p, root, "steer_scale", -100, 100, ENG_SET_STEER_SCALE, &e->steer_scale))
        return -1;
    int given;
    if (integer_of(p, root, "top_k", 0, &e->top_k, &given)) return -1;
    if (given) e->set |= ENG_SET_TOP_K;
    if (integer_of(p, root, "seed", INT64_MIN, &e->seed, &given)) return -1;
    if (given) e->set |= ENG_SET_SEED;
    // the newer name wins
    if (integer_of(p, root, "max_tokens", 1, &e->max_tokens, NULL) ||
        integer_of(p, root, "max_completion_tokens", 1, &e->max_tokens, NULL) || stop_of(p, root))
        return -1;

    yyjson_val *effort = member(root, "reasoning_effort");
    if (effort) {
        e->reasoning_effort = text_of(effort);
        if (!e->reasoning_effort) return bad(p, "reasoning_effort must be a string.");
        if (!strcmp(e->reasoning_effort, "none")) e->reasoning_effort = "off";
    }
    yyjson_val *kwargs = member(root, "chat_template_kwargs");
    if (kwargs && !yyjson_is_obj(kwargs)) return bad(p, "chat_template_kwargs must be an object.");
    // the top-level field wins
    if ((kwargs && flag_of(p, kwargs, "enable_thinking", &e->enable_thinking)) ||
        flag_of(p, root, "enable_thinking", &e->enable_thinking))
        return -1;
    return preset_of(p, root, presets);
}

chat_request *chat_request_parse(const char *body, size_t len, const char *const *presets, char *err, size_t errn) {
    parsed *p = calloc(1, sizeof *p);
    if (!p) {
        snprintf(err, errn, "The server is out of memory.");
        return NULL;
    }
    p->err = err;
    p->errn = errn;
    p->pub.engine.enable_thinking = -1;
    yyjson_read_err why;
    p->doc = yyjson_read_opts((char *)body, len, 0, NULL, &why);  // without INSITU the input is not changed
    yyjson_val *root = yyjson_doc_get_root(p->doc);
    if (!p->doc)
        bad(p, "The body is not valid JSON (%s at byte %zu).", why.msg, why.pos);
    else if (!yyjson_is_obj(root))
        bad(p, "The body must be a JSON object.");
    else if (!messages_of(p, yyjson_obj_get(root, "messages")) && !tools_of(p, root) && !options_of(p, root, presets))
        return &p->pub;
    chat_request_free(&p->pub);
    return NULL;
}

// ---- the Messages API

// All blocks of one type, their field joined with a blank line; NULL if there is none. The blocks have been checked.
static const char *joined(parsed *p, yyjson_val *blocks, const char *type, const char *key, int *failed) {
    size_t total = 0, n = 0, i, max;
    yyjson_val *item;
    yyjson_arr_foreach(blocks, i, max, item)
        if (yyjson_equals_str(yyjson_obj_get(item, "type"), type)) total += yyjson_get_len(yyjson_obj_get(item, key)) + 2, n++;
    if (!n) return NULL;
    char *all = grab(p, total + 1);
    if (!all) {
        *failed = 1;
        return NULL;
    }
    size_t at = 0, done = 0;
    yyjson_arr_foreach(blocks, i, max, item) {
        if (!yyjson_equals_str(yyjson_obj_get(item, "type"), type)) continue;
        if (done++) memcpy(all + at, "\n\n", 2), at += 2;
        yyjson_val *t = yyjson_obj_get(item, key);
        memcpy(all + at, yyjson_get_str(t), yyjson_get_len(t));
        at += yyjson_get_len(t);
    }
    all[at] = 0;
    return all;
}

// Checks that every block is of a type that may appear here and is whole. allowed: names, ended by NULL.
static int blocks_ok(parsed *p, yyjson_val *blocks, const char *where, const char *const *allowed) {
    size_t i, max;
    yyjson_val *item;
    yyjson_arr_foreach(blocks, i, max, item) {
        const char *type = text_of(yyjson_obj_get(item, "type"));
        if (!type) return bad(p, "%s: every content block needs a type.", where);
        const char *const *a = allowed;
        while (*a && strcmp(*a, type)) a++;
        if (!*a) return bad(p, "%s: blocks of type \"%.30s\" are not supported here.", where, type);
        if (!strcmp(type, "text") && !text_of(yyjson_obj_get(item, "text")))
            return bad(p, "%s: a text block needs a text string.", where);
        if (!strcmp(type, "thinking") && !text_of(yyjson_obj_get(item, "thinking")))
            return bad(p, "%s: a thinking block needs a thinking string.", where);
        if (!strcmp(type, "image")) {
            yyjson_val *src = yyjson_obj_get(item, "source");
            if (!yyjson_is_obj(src)) return bad(p, "%s: an image block needs a source object.", where);
            const char *st = text_of(yyjson_obj_get(src, "type"));
            if (!st || strcmp(st, "base64"))
                return bad(p, "%s: only image source type \"base64\" is supported.", where);
            const char *mt = text_of(yyjson_obj_get(src, "media_type"));
            if (!valid_image_media(mt) && !sniffable_image_media(mt))
                return bad(p, "%s: unsupported image media type \"%.40s\".", where, mt ? mt : "");
            yyjson_val *data = yyjson_obj_get(src, "data");
            if (!text_of(data) || !yyjson_get_len(data))
                return bad(p, "%s: a base64 image source needs a non-empty data string.", where);
        }
    }
    return 0;
}

// content or system: a string, or blocks of type "text"
static int plain_text(parsed *p, yyjson_val *v, const char *where, const char **out) {
    static const char *const only_text[] = {"text", NULL};
    if (yyjson_is_str(v)) {
        *out = text_of(v);
        return *out ? 0 : bad(p, "%s holds the character U+0000.", where);
    }
    if (!yyjson_is_arr(v)) return bad(p, "%s must be a string or a list of content blocks.", where);
    if (blocks_ok(p, v, where, only_text)) return -1;
    int failed = 0;
    const char *all = joined(p, v, "text", "text", &failed);
    *out = all ? all : "";
    return failed ? -1 : 0;
}

static int calls_of(parsed *p, yyjson_val *blocks, const char *where, engine_message *m) {
    size_t i, max, n = 0;
    yyjson_val *item;
    yyjson_arr_foreach(blocks, i, max, item) n += yyjson_equals_str(yyjson_obj_get(item, "type"), "tool_use");
    if (!n) return 0;
    engine_tool_call *calls = grab(p, n * sizeof *calls);
    if (!calls) return -1;
    size_t k = 0;
    yyjson_arr_foreach(blocks, i, max, item) {
        if (!yyjson_equals_str(yyjson_obj_get(item, "type"), "tool_use")) continue;
        yyjson_val *input = yyjson_obj_get(item, "input");
        calls[k].id = text_of(yyjson_obj_get(item, "id"));
        calls[k].name = text_of(yyjson_obj_get(item, "name"));
        if (!calls[k].id || !*calls[k].id || !calls[k].name || !*calls[k].name || !yyjson_is_obj(input))
            return bad(p, "%s: a tool_use block needs an id, a name and an input object.", where);
        size_t len;
        char *args = yyjson_val_write(input, 0, &len);
        char *kept = args ? grab(p, len + 1) : NULL;
        if (kept) memcpy(kept, args, len + 1);
        free(args);
        if (!kept) return bad(p, "%s: the tool input cannot be written back as JSON.", where);
        calls[k++].arguments = kept;
    }
    m->tool_calls = calls;
    m->n_tool_calls = n;
    return 0;
}

// Extract text blocks (joined with "\n\n") and base64 image blocks from an already-validated block array.
static int extract_text_and_images(parsed *p, yyjson_val *content, const char *where, const char **out_text,
                                   const engine_image **out_imgs, size_t *out_n_imgs) {
    size_t n_imgs = 0, idx, max;
    yyjson_val *item;
    yyjson_arr_foreach(content, idx, max, item)
        n_imgs += yyjson_equals_str(yyjson_obj_get(item, "type"), "image");
    if (!n_imgs) {
        int failed = 0;
        *out_text = joined(p, content, "text", "text", &failed);
        *out_imgs = NULL;
        *out_n_imgs = 0;
        return failed ? -1 : 0;
    }
    size_t total = 0;
    yyjson_arr_foreach(content, idx, max, item)
        if (yyjson_equals_str(yyjson_obj_get(item, "type"), "text")) total += yyjson_get_len(yyjson_obj_get(item, "text")) + 2;
    char *buf = grab(p, total + 1);
    engine_image *imgs = grab(p, n_imgs * sizeof *imgs);
    if (!buf || !imgs) return -1;
    size_t at = 0, done = 0, im = 0;
    yyjson_arr_foreach(content, idx, max, item) {
        if (yyjson_equals_str(yyjson_obj_get(item, "type"), "text")) {
            if (done++) memcpy(buf + at, "\n\n", 2), at += 2;
            yyjson_val *t = yyjson_obj_get(item, "text");
            memcpy(buf + at, yyjson_get_str(t), yyjson_get_len(t));
            at += yyjson_get_len(t);
        } else if (yyjson_equals_str(yyjson_obj_get(item, "type"), "image")) {
            yyjson_val *src = yyjson_obj_get(item, "source");
            yyjson_val *data = yyjson_obj_get(src, "data");
            const char *mt = yyjson_get_str(yyjson_obj_get(src, "media_type"));
            if (decode_image_b64(p, where, yyjson_get_str(data), yyjson_get_len(data), mt, at, &imgs[im++]))
                return -1;
        }
    }
    buf[at] = 0;
    *out_text = buf;
    *out_imgs = imgs;
    *out_n_imgs = n_imgs;
    return 0;
}

// the tool_result blocks of a user message, each an engine message of its own
static int results_of(parsed *p, yyjson_val *blocks, const char *where, engine_message *out, size_t *n) {
    static const char *const of_tool_result[] = {"text", "image", NULL};
    size_t i, max;
    yyjson_val *item;
    yyjson_arr_foreach(blocks, i, max, item) {
        if (!yyjson_equals_str(yyjson_obj_get(item, "type"), "tool_result")) continue;
        engine_message *m = &out[(*n)++];
        m->role = "tool";
        m->tool_call_id = text_of(yyjson_obj_get(item, "tool_use_id"));
        if (!m->tool_call_id) return bad(p, "%s: a tool_result block needs a tool_use_id string.", where);
        if (flag_of(p, item, "is_error", &m->is_error)) return -1;
        m->content = "";
        yyjson_val *content = member(item, "content");
        if (!content) continue;
        if (yyjson_is_arr(content)) {
            if (blocks_ok(p, content, where, of_tool_result)) return -1;
            const char *text = NULL;
            if (extract_text_and_images(p, content, where, &text, &m->images, &m->n_images)) return -1;
            m->content = text ? text : "";
        } else if (plain_text(p, content, where, &m->content)) {
            return -1;
        }
    }
    return 0;
}

// Messages become the engine's turns: the results of a user message first, each as a "tool" turn, then its text and images.
static int one_message(parsed *p, yyjson_val *msg, size_t i, engine_message *all, size_t *n) {
    static const char *const of_user[] = {"text", "tool_result", "image", NULL};
    static const char *const of_assistant[] = {"text", "tool_use", "thinking", "redacted_thinking", NULL};
    static const char *const of_system[] = {"text", NULL};
    char where[48];
    snprintf(where, sizeof where, "messages.%zu.content", i);
    const char *role = text_of(yyjson_obj_get(msg, "role"));
    if (!role || (strcmp(role, "system") && strcmp(role, "user") && strcmp(role, "assistant")))
        return bad(p, "messages.%zu.role must be \"user\", \"assistant\" or \"system\".", i);
    yyjson_val *content = yyjson_obj_get(msg, "content");
    if (!yyjson_is_arr(content)) {
        all[*n].role = role;
        if (plain_text(p, content, where, &all[*n].content)) return -1;
        (*n)++;
        return 0;
    }
    int assistant = !strcmp(role, "assistant"), user = !strcmp(role, "user");
    if (blocks_ok(p, content, where, assistant ? of_assistant : user ? of_user : of_system)) return -1;
    size_t before = *n;
    if (user && results_of(p, content, where, all, n)) return -1;
    int failed = 0;
    const char *text = NULL;
    const engine_image *imgs = NULL;
    size_t n_imgs = 0;
    if (user) {
        if (extract_text_and_images(p, content, where, &text, &imgs, &n_imgs)) return -1;
    } else {
        text = joined(p, content, "text", "text", &failed);
        if (failed) return -1;
    }
    if (!text && !n_imgs && *n != before) return 0;
    engine_message *m = &all[*n];
    m->role = role;
    m->content = text;
    m->images = imgs;
    m->n_images = n_imgs;
    if (assistant) {
        if (calls_of(p, content, where, m)) return -1;
        m->reasoning = joined(p, content, "thinking", "thinking", &failed);
        if (failed) return -1;
    }
    if (!m->content && !m->n_tool_calls && !m->reasoning) m->content = "";
    (*n)++;
    return 0;
}

static int conversation_of(parsed *p, yyjson_val *root) {
    yyjson_val *v = yyjson_obj_get(root, "messages"), *system = member(root, "system"), *msg, *item;
    size_t count = yyjson_arr_size(v), i, max, k, kmax, n = 0;
    if (!yyjson_is_arr(v) || !count) return bad(p, "messages: a list with at least one message is required.");
    size_t room = count + 1;
    yyjson_arr_foreach(v, i, max, msg) {
        yyjson_val *content = yyjson_obj_get(msg, "content");
        yyjson_arr_foreach(content, k, kmax, item) room += yyjson_equals_str(yyjson_obj_get(item, "type"), "tool_result");
    }
    engine_message *all = grab(p, room * sizeof *all);
    if (!all) return -1;
    if (system) {
        all[0].role = "system";
        if (plain_text(p, system, "system", &all[0].content)) return -1;
        n = 1;
    }
    yyjson_arr_foreach(v, i, max, msg)
        if (one_message(p, msg, i, all, &n)) return -1;
    if (results_have_calls(p, all, n, "tool_use_id")) return -1;

    // a last assistant message is the beginning of the reply
    engine_message *last = &all[n - 1];
    if (!strcmp(last->role, "assistant")) {
        if (last->n_tool_calls)
            return bad(p, "This model does not support assistant message prefill with tool_use blocks: answer them first.");
        if (last->content && *last->content) {
            p->pub.engine.prefill = last->content;
            // the reply has begun with the given text, so nothing can be thought before it
            p->pub.engine.enable_thinking = 0;
            p->pub.engine.reasoning_effort = NULL;
            p->pub.show_thinking = 0;
        }
        if (!--n) return bad(p, "messages: a user message is required before the assistant's.");
    }
    p->pub.engine.messages = all;
    p->pub.engine.n_messages = n;
    return 0;
}

// Anthropic's {name, description, input_schema} into the form the engine gets from the OpenAI front end. An entry with a
// type of its own (web_search_..., bash_..., computer_...) is a tool of Anthropic's, which sluice cannot offer: it is left
// out, and its type is kept for the log.
static int message_tools_of(parsed *p, yyjson_val *tools) {
    size_t n = yyjson_arr_size(tools), i, max, kept = 0, dropped = 0;
    const char **names = grab(p, n * sizeof *names), **types = grab(p, n * sizeof *types);
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    if (!names || !types || !d) {
        yyjson_mut_doc_free(d);
        return bad(p, "The server is out of memory.");
    }
    yyjson_mut_val *list = yyjson_mut_arr(d);
    yyjson_mut_doc_set_root(d, list);
    int rc = 0;
    yyjson_val *t;
    yyjson_arr_foreach(tools, i, max, t) {
        yyjson_val *type = member(t, "type"), *desc = member(t, "description"), *schema = yyjson_obj_get(t, "input_schema");
        const char *name = text_of(yyjson_obj_get(t, "name"));
        if (type && !yyjson_equals_str(type, "custom")) {
            if (!text_of(type)) {
                rc = bad(p, "tools.%zu: type must be a string.", i);
                break;
            }
            types[dropped++] = text_of(type);
            continue;
        }
        names[kept] = name;
        if (!name || !*name)
            rc = bad(p, "tools.%zu: a tool needs a name.", i);
        else if (!yyjson_is_obj(schema))
            rc = bad(p, "tools.%zu: input_schema must be a JSON schema object.", i);
        else if (desc && !yyjson_is_str(desc))
            rc = bad(p, "tools.%zu: description must be a string.", i);
        if (rc) break;
        yyjson_mut_val *tool = yyjson_mut_arr_add_obj(d, list);
        yyjson_mut_obj_add_str(d, tool, "type", "function");
        yyjson_mut_val *fn = yyjson_mut_obj_add_obj(d, tool, "function");
        yyjson_mut_obj_add_str(d, fn, "name", names[kept++]);
        if (desc) yyjson_mut_obj_add_str(d, fn, "description", yyjson_get_str(desc));
        // written and kept as raw JSON: no recursion, however deep the schema
        size_t len;
        char *text = yyjson_val_write(schema, 0, &len);
        if (!text || !yyjson_mut_obj_add_val(d, fn, "parameters", yyjson_mut_rawncpy(d, text, len)))
            rc = bad(p, "tools.%zu: input_schema cannot be written back as JSON.", i);
        free(text);
        if (rc) break;
    }
    p->pub.dropped = types;
    p->pub.n_dropped = dropped;
    if (!rc && kept) {
        p->tools_json = yyjson_mut_write(d, 0, NULL);
        if (!p->tools_json) rc = bad(p, "tools cannot be written back as JSON.");
    }
    yyjson_mut_doc_free(d);
    return rc ? -1 : names_unique(p, names, kept);
}

static int message_choice_of(parsed *p, yyjson_val *root) {
    engine_request *e = &p->pub.engine;
    yyjson_val *tools = member(root, "tools"), *choice = member(root, "tool_choice");
    if (tools && !yyjson_is_arr(tools)) return bad(p, "tools must be a list.");
    if (tools && message_tools_of(p, tools)) return -1;
    const char *type = choice ? text_of(yyjson_obj_get(choice, "type")) : "auto";
    const char *name = text_of(yyjson_obj_get(choice, "name"));
    int one = 0;
    if (choice && flag_of(p, choice, "disable_parallel_tool_use", &one)) return -1;
    if (!type || (strcmp(type, "auto") && strcmp(type, "any") && strcmp(type, "tool") && strcmp(type, "none")) ||
        (!strcmp(type, "tool") && (!name || !*name)))
        return bad(p, "tool_choice must be of type \"auto\", \"any\", \"none\", or \"tool\" with a name.");
    // which entry the choice could mean: a custom tool, one that was left out, or nothing
    size_t i, max;
    yyjson_val *t;
    int found = 0, left_out = 0;
    yyjson_arr_foreach(tools, i, max, t) {
        if (!name || !yyjson_equals_str(yyjson_obj_get(t, "name"), name)) continue;
        yyjson_val *kind = member(t, "type");
        if (!kind || yyjson_equals_str(kind, "custom"))
            found = 1;
        else
            left_out = 1;
    }
    if (!strcmp(type, "any") && !p->tools_json) {
        if (!p->pub.n_dropped) return bad(p, "tool_choice \"any\" needs tools.");
        p->pub.fallback = "any";
        type = "auto";
    } else if (!strcmp(type, "tool") && !found) {
        if (!left_out) return bad(p, "tool_choice names the tool \"%.40s\", which is not in tools.", name);
        p->pub.fallback = name;
        type = "auto";
    }
    if (!strcmp(type, "tool")) {
        e->tool_choice = ENG_TOOL_NAMED;
        e->tool_name = name;
    } else if (!strcmp(type, "any")) {
        e->tool_choice = ENG_TOOL_REQUIRED;
    } else if (!strcmp(type, "auto") && p->tools_json) {
        e->tool_choice = ENG_TOOL_AUTO;
    } else {
        e->tool_choice = ENG_TOOL_NONE;  // no tools, or none wanted: the engine is not shown any
    }
    if (e->tool_choice != ENG_TOOL_NONE) {
        e->tools_json = p->tools_json;
        e->one_tool_call = one;
    }
    return 0;
}

// As Anthropic's API has it, the model thinks only when asked to. The budget picks the level; adaptive leaves the level
// to the server's default.
static int message_thinking_of(parsed *p, yyjson_val *root) {
    engine_request *e = &p->pub.engine;
    yyjson_val *v = member(root, "thinking");
    if (!v) return 0;
    const char *type = text_of(yyjson_obj_get(v, "type"));
    if (!type) return bad(p, "thinking must be an object with a type.");
    if (!strcmp(type, "enabled")) {
        int64_t budget = 0;
        int given;
        if (integer_of(p, v, "budget_tokens", 1, &budget, &given)) return -1;
        if (!given) return bad(p, "thinking.budget_tokens: field required.");
        e->reasoning_effort = budget < 4096 ? "low" : budget < 16384 ? "high" : "xhigh";
    } else if (strcmp(type, "adaptive")) {
        return 0;  // disabled, between_tools or a newer type: off
    }
    e->enable_thinking = 1;
    p->pub.show_thinking = 1;
    return 0;
}

static int stop_sequences_of(parsed *p, yyjson_val *root) {
    yyjson_val *v = member(root, "stop_sequences");
    if (!v) return 0;
    if (!yyjson_is_arr(v)) return bad(p, "stop_sequences must be a list of strings.");
    size_t n = yyjson_arr_size(v);
    const char **list = grab(p, n * sizeof *list);
    if (!list) return -1;
    for (size_t i = 0; i < n; i++) {
        list[i] = text_of(yyjson_arr_get(v, i));
        if (!list[i] || !*list[i]) return bad(p, "stop_sequences must be a list of non-empty strings.");
    }
    p->pub.engine.stop = list;
    p->pub.engine.n_stop = n;
    return 0;
}

// Every other field than those of Anthropic's request reference is left unread, and named so that it can be logged.
// Clients send new fields before servers know them.
static int name_ignored(parsed *p, yyjson_val *root) {
    static const char *const known[] = {
        "model", "max_tokens", "messages", "system", "stream", "temperature", "top_p", "top_k", "stop_sequences",
        "metadata", "thinking", "tools", "tool_choice", "cache_control", "container", "diagnostics", "inference_geo",
        "output_config", "service_tier", "speed", NULL};
    const char **names = grab(p, yyjson_obj_size(root) * sizeof *names);
    if (!names) return -1;
    size_t i, max, n = 0;
    yyjson_val *key, *value;
    yyjson_obj_foreach(root, i, max, key, value) {
        const char *const *k = known;
        while (*k && !yyjson_equals_str(key, *k)) k++;
        if (!*k) names[n++] = yyjson_get_str(key);
    }
    p->pub.ignored = names;
    p->pub.n_ignored = n;
    return 0;
}

static int message_options_of(parsed *p, yyjson_val *root, int counting) {
    engine_request *e = &p->pub.engine;
    p->pub.model = text_of(yyjson_obj_get(root, "model"));
    if (!p->pub.model || !*p->pub.model || strlen(p->pub.model) > 256)
        return bad(p, "model: a string of 1 to 256 bytes is required.");
    if (!counting && !member(root, "max_tokens")) return bad(p, "max_tokens: field required.");
    if (integer_of(p, root, "max_tokens", 1, &e->max_tokens, NULL) || flag_of(p, root, "stream", &p->pub.stream) ||
        stop_sequences_of(p, root))
        return -1;

    // passed to the engine whatever the API version says (2026-10-21 removed them from Anthropic's API)
    if (number_of(p, root, "temperature", 0, 1, ENG_SET_TEMPERATURE, &e->temperature) ||
        number_of(p, root, "top_p", 0, 1, ENG_SET_TOP_P, &e->top_p))
        return -1;
    int given;
    if (integer_of(p, root, "top_k", 0, &e->top_k, &given)) return -1;
    if (given) e->set |= ENG_SET_TOP_K;

    yyjson_val *v = member(root, "metadata");
    if (v && !yyjson_is_obj(v)) return bad(p, "metadata must be an object.");
    return message_thinking_of(p, root) || message_choice_of(p, root) ? -1 : 0;
}

chat_request *messages_request_parse(const char *body, size_t len, const char *const *presets, int counting, char *err,
                                     size_t errn) {
    parsed *p = calloc(1, sizeof *p);
    if (!p) {
        snprintf(err, errn, "The server is out of memory.");
        return NULL;
    }
    p->err = err;
    p->errn = errn;
    p->pub.anthropic = 1;
    p->pub.engine.enable_thinking = 0;
    p->pub.engine.tool_choice = ENG_TOOL_NONE;
    yyjson_read_err why;
    p->doc = yyjson_read_opts((char *)body, len, 0, NULL, &why);
    yyjson_val *root = yyjson_doc_get_root(p->doc);
    if (!p->doc)
        bad(p, "The body is not valid JSON (%s at byte %zu).", why.msg, why.pos);
    else if (!yyjson_is_obj(root))
        bad(p, "The body must be a JSON object.");
    else if (!name_ignored(p, root) && !message_options_of(p, root, counting) && !conversation_of(p, root) &&
             !preset_of_model(p, presets, p->pub.model))
        return &p->pub;
    chat_request_free(&p->pub);
    return NULL;
}

void chat_request_free(chat_request *r) {
    if (!r) return;
    parsed *p = (parsed *)r;
    yyjson_doc_free(p->doc);
    free(p->tools_json);
    while (p->blocks) {
        block *next = p->blocks->next;
        free(p->blocks);
        p->blocks = next;
    }
    free(p);
}
