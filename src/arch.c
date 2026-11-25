// The architecture registry (src/arch.h).
#include "arch.h"

#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const arch_desc *const registry[] = {&arch_qwen35moe, NULL};

const arch_desc *arch_find(const char *name) {
    for (int i = 0; registry[i]; i++)
        if (!strcmp(registry[i]->name, name)) return registry[i];
    return NULL;
}

void arch_list(char *buf, size_t cap) {
    size_t n = 0;
    if (cap) buf[0] = 0;
    for (int i = 0; registry[i] && n < cap; i++) n += (size_t)snprintf(buf + n, cap - n, "%s%s", i ? ", " : "", registry[i]->name);
}

const arch_desc *arch_from_gguf(const gguf *g, char *err, size_t errsz) {
    char *name = gguf_string(g, "general.architecture");
    if (!name) {
        snprintf(err, errsz, gguf_find_kv(g, "general.architecture") ? "general.architecture is not a string" : "model has no architecture key");
        return NULL;
    }
    const arch_desc *d = arch_find(name);
    if (!d) {
        char list[256];
        arch_list(list, sizeof list);
        snprintf(err, errsz, "unsupported model architecture '%s' (supported: %s)", name, list);
    }
    free(name);
    return d;
}

char *arch_key(const arch_desc *d, char *buf, size_t cap, const char *suffix) {
    snprintf(buf, cap, "%s.%s", d->key_prefix, suffix);
    return buf;
}

char *arch_tensor_name(const arch_desc *d, char *buf, size_t cap, int il, arch_tensor t) { return d->tensor_name(buf, cap, il, t); }
