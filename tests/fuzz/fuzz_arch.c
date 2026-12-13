// A stand-in for the architecture registry (src/arch.c) in the fuzz targets. The real descriptors (src/arch_qwen35moe.c, src/arch_qwen4exp.c)
// point to the forward pass, which does not build on a machine without AVX-VNNI-INT8. The tokenizer and the pre-tokenizer read only the three
// fields set here, with the values of the real descriptors:
//   name, key_prefix  src/arch_qwen35moe.c:75-76 "qwen35moe", src/arch_qwen4exp.c:324-325 "qwen4exp"
//   default_pretok    src/arch_qwen35moe.c:78 "qwen35",       src/arch_qwen4exp.c:327 "qwen4"
// arch_find, arch_list and arch_from_gguf do what src/arch.c:12-38 does. Nothing else of arch.h is defined.
#include "arch.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const arch_desc fz_qwen35moe = {.name = "qwen35moe", .key_prefix = "qwen35moe", .default_pretok = "qwen35"};
static const arch_desc fz_qwen4exp = {.name = "qwen4exp", .key_prefix = "qwen4exp", .default_pretok = "qwen4"};
static const arch_desc *const registry[] = {&fz_qwen35moe, &fz_qwen4exp, NULL};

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
