// Pre-tokenizer registry and the Unicode helpers the splitters share (src/pretok.h).
#include "pretok.h"

#include "arch.h"
#include "tables.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const pretok_desc *const registry[] = {&pretok_qwen35, &pretok_qwen4, &pretok_tekken, &pretok_tekken_num3, NULL};

const pretok_desc *pretok_find(const char *name) {
    for (int i = 0; registry[i]; i++)
        if (!strcmp(registry[i]->name, name)) return registry[i];
    return NULL;
}

void pretok_list(char *buf, size_t cap) {
    size_t n = 0;
    if (cap) buf[0] = 0;
    for (int i = 0; registry[i] && n < cap; i++) n += (size_t)snprintf(buf + n, cap - n, "%s%s", i ? ", " : "", registry[i]->name);
}

const pretok_desc *pretok_select(const gguf *g, const arch_desc *arch, char *err, size_t errsz) {
    const gguf_kv *kv = gguf_find_kv(g, "tokenizer.ggml.pre");
    char *name = NULL;
    if (kv) {
        name = gguf_string(g, "tokenizer.ggml.pre");
        if (!name) {
            snprintf(err, errsz, "tokenizer.ggml.pre is not a string");
            return NULL;
        }
    } else if (arch && arch->default_pretok) {
        name = xstrdup(arch->default_pretok);
    } else {
        snprintf(err, errsz, "model has no tokenizer.ggml.pre and its architecture names no default pre-tokenizer");
        return NULL;
    }
    const pretok_desc *d = pretok_find(name);
    if (!d) {
        char list[128];
        pretok_list(list, sizeof list);
        snprintf(err, errsz, "unsupported pre-tokenizer '%s' (tokenizer.ggml.pre; supported: %s)", name, list);
    }
    free(name);
    return d;
}

uint32_t pretok_cpt_flags(uint32_t cp) {
    int lo = 0, hi = unicode_n_ranges - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if (unicode_ranges[mid].start <= cp) lo = mid;
        else hi = mid - 1;
    }
    uint32_t f = unicode_ranges[lo].flags;
    int a = 0, b = unicode_n_whitespace - 1;
    while (a <= b) {
        int mid = (a + b) / 2;
        if (unicode_whitespace[mid] == cp) { f |= PRETOK_WHITESPACE; break; }
        if (unicode_whitespace[mid] < cp) a = mid + 1;
        else b = mid - 1;
    }
    return f;
}

uint32_t pretok_cpt_lower(uint32_t cp) {
    int a = 0, b = unicode_n_lower - 1;
    while (a <= b) {
        int mid = (a + b) / 2;
        if (unicode_lower[mid].from == cp) return unicode_lower[mid].to;
        if (unicode_lower[mid].from < cp) a = mid + 1;
        else b = mid - 1;
    }
    return cp;
}

uint32_t pretok_utf8_next(const char *s, size_t n, size_t *adv) {
    const uint8_t *u = (const uint8_t *)s;
    if (u[0] < 0x80) { *adv = 1; return u[0]; }
    if ((u[0] & 0xE0) == 0xC0 && n >= 2) { *adv = 2; return ((u[0] & 0x1Fu) << 6) | (u[1] & 0x3Fu); }
    if ((u[0] & 0xF0) == 0xE0 && n >= 3) { *adv = 3; return ((u[0] & 0x0Fu) << 12) | ((u[1] & 0x3Fu) << 6) | (u[2] & 0x3Fu); }
    if ((u[0] & 0xF8) == 0xF0 && n >= 4) {
        *adv = 4;
        return ((u[0] & 0x07u) << 18) | ((u[1] & 0x3Fu) << 12) | ((u[2] & 0x3Fu) << 6) | (u[3] & 0x3Fu);
    }
    *adv = 1; // invalid UTF-8: keep the byte, classify it as U+FFFD
    return 0xFFFD;
}
