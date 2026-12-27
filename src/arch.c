// The architecture registry (src/arch.h).
#include "arch.h"

#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const arch_desc *const registry[] = {&arch_qwen35moe, &arch_qwen4exp, &arch_nemochonk, NULL};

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

int arch_schedule_check(const arch_step *s, int n, int n_layer, char *err, size_t errsz) {
    if (n < 1 || n > ARCH_MAX_STEPS) {
        snprintf(err, errsz, "the layer schedule has %d entries (1..%d allowed)", n, ARCH_MAX_STEPS);
        return 0;
    }
    int first[ARCH_MAX_STEPS], visits[ARCH_MAX_STEPS] = {0}, owner[ARCH_MAX_STEPS];
    if (n_layer < 1 || n_layer > ARCH_MAX_STEPS) {
        snprintf(err, errsz, "the model has %d layers", n_layer);
        return 0;
    }
    for (int i = 0; i < n_layer; i++) first[i] = -1;
    for (int i = 0; i < ARCH_MAX_STEPS; i++) owner[i] = -1;
    for (int i = 0; i < n; i++) {
        const arch_step *e = &s[i];
        if (e->physical < 0 || e->physical >= n_layer) {
            snprintf(err, errsz, "schedule entry %d visits layer %d, the model has %d layers", i, e->physical, n_layer);
            return 0;
        }
        if (e->kind < 0 || e->kind >= ARCH_KIND_COUNT) {
            snprintf(err, errsz, "schedule entry %d has an unknown layer kind %d", i, e->kind);
            return 0;
        }
        if (e->slot < 0 || e->slot >= ARCH_MAX_STEPS) {
            snprintf(err, errsz, "schedule entry %d has state slot %d", i, e->slot);
            return 0;
        }
        if (e->prev_bank < -1 || e->prev_bank >= n || (e->pass == 0 && e->prev_bank != -1)) {
            snprintf(err, errsz, "schedule entry %d continues from entry %d (pass %d)", i, e->prev_bank, e->pass);
            return 0;
        }
        // A state slot holds the state of one visit (recurrent state or KV cells): two visits on one slot would share it, and no decode computes that
        // correctly. A layer may be visited again only on a slot of its own.
        if (owner[e->slot] >= 0) {
            const int o = owner[e->slot];
            if (s[o].physical == e->physical)
                snprintf(err, errsz, "the layer schedule visits layer %d twice with one state slot (entries %d and %d, slot %d): each visit needs its own slot", e->physical, o, i, e->slot);
            else
                snprintf(err, errsz, "layers %d and %d share state slot %d (entries %d and %d)", s[o].physical, e->physical, e->slot, o, i);
            return 0;
        }
        owner[e->slot] = i;
        if (first[e->physical] < 0) first[e->physical] = i;
        else if (s[first[e->physical]].kind != e->kind) {
            snprintf(err, errsz, "schedule entries %d and %d visit layer %d with a different kind", first[e->physical], i, e->physical);
            return 0;
        }
        if (e->pass != visits[e->physical]++) {
            snprintf(err, errsz, "schedule entry %d is pass %d of layer %d, expected pass %d", i, e->pass, e->physical, visits[e->physical] - 1);
            return 0;
        }
    }
    for (int l = 0; l < n_layer; l++)
        if (first[l] < 0) {
            snprintf(err, errsz, "the layer schedule never visits layer %d", l);
            return 0;
        }
    return 1;
}

int arch_schedule(const arch_desc *d, const arch_params *p, int n_layer, arch_step *out, char *err, size_t errsz) {
    const int n = d->build_schedule(d, p, n_layer, out, err, errsz);
    if (n < 0) return -1;
    return arch_schedule_check(out, n, n_layer, err, errsz) ? n : -1;
}

char *arch_key(const arch_desc *d, char *buf, size_t cap, const char *suffix) {
    snprintf(buf, cap, "%s.%s", d->key_prefix, suffix);
    return buf;
}

char *arch_tensor_name(const arch_desc *d, char *buf, size_t cap, int il, arch_tensor t) { return d->tensor_name(buf, cap, il, t); }
