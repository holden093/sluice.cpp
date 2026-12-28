#define _GNU_SOURCE
#include "prompt_cache.h"
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

#define MAX_CHECKPOINTS 64
#define MAX_CELLS (1 << 18) // the model's context_length

typedef struct {
    model_state *state;
    int pos, slot, dirty;
    uint32_t crc;
} checkpoint;

struct prompt_cache {
    model *m;
    int interval, max_checkpoints, n;
    checkpoint ck[MAX_CHECKPOINTS]; // ascending position
    uint32_t slot_used[MAX_CHECKPOINTS];
    int *disk_tokens; // what the file's valid cells hold
    int n_disk;
};

// The file has fixed offsets, so saving rewrites only what changed. Unwritten
// slots and cells are holes. The header is written last, and invalidated first.
typedef struct {
    char magic[8];
    uint32_t version, n_tokens, n_checkpoints, pad;
    uint64_t identity, cell_bytes, state_bytes;
    int32_t pos[MAX_CHECKPOINTS], slot[MAX_CHECKPOINTS];
    uint32_t ck_crc[MAX_CHECKPOINTS];
    uint32_t tokens_crc, cell_crcs_crc, header_crc, pad2;
} file_header;

static const char MAGIC[8] = "ENGPC01";
enum { FORMAT_VERSION = 1, HEADER_BYTES = 4096 };

static uint64_t off_tokens(void) { return HEADER_BYTES; }
static uint64_t off_cell_crcs(void) { return off_tokens() + MAX_CELLS * sizeof(int); }
static uint64_t off_slots(void) { return off_cell_crcs() + MAX_CELLS * sizeof(uint32_t); }
static uint64_t slot_stride(uint64_t state_bytes) { return (state_bytes + 4095) & ~(uint64_t)4095; }
static uint64_t off_cells(uint64_t state_bytes) { return off_slots() + MAX_CHECKPOINTS * slot_stride(state_bytes); }

prompt_cache *pc_create(model *m, size_t budget_bytes, int interval) {
    prompt_cache *c = xcalloc(1, sizeof *c);
    c->m = m;
    c->interval = interval;
    model_state *probe = model_state_new(m);
    size_t bytes;
    model_state_data(probe, &bytes);
    model_state_free(probe);
    c->max_checkpoints = (int)(budget_bytes / bytes);
    if (c->max_checkpoints < 2) c->max_checkpoints = 2;
    if (c->max_checkpoints > MAX_CHECKPOINTS) c->max_checkpoints = MAX_CHECKPOINTS;
    c->disk_tokens = xmalloc(MAX_CELLS * sizeof(int));
    return c;
}

void pc_free(prompt_cache *c) {
    for (int i = 0; i < c->n; i++) model_state_free(c->ck[i].state);
    free(c->disk_tokens);
    free(c);
}

int pc_n_checkpoints(const prompt_cache *c) { return c->n; }

uint64_t pc_mem_bytes(const prompt_cache *c) {
    uint64_t t = 0;
    for (int i = 0; i < c->n; i++) {
        size_t b;
        model_state_data(c->ck[i].state, &b);
        t += b + (uint64_t)model_n_ctx(c->m) * sizeof(int);
    }
    return t;
}

static void remove_at(prompt_cache *c, int i) {
    c->slot_used[c->ck[i].slot] = 0;
    model_state_free(c->ck[i].state);
    memmove(&c->ck[i], &c->ck[i + 1], (size_t)(c->n - i - 1) * sizeof c->ck[0]);
    c->n--;
}

// Removes the checkpoint whose loss matters least: the smallest gap it would leave,
// relative to its distance from the end, so older history is spaced more widely.
static void evict_one(prompt_cache *c) {
    int best = 0;
    double best_score = 0;
    const int end = c->ck[c->n - 1].pos;
    for (int i = 0; i < c->n - 1; i++) {
        const int before = i ? c->ck[i - 1].pos : 0;
        const double score = (double)(c->ck[i + 1].pos - before) / (double)(end - c->ck[i].pos + 1);
        if (i == 0 || score < best_score) { best = i; best_score = score; }
    }
    remove_at(c, best);
}

void pc_checkpoint(prompt_cache *c) {
    const int pos = model_n_past(c->m);
    if (pos == 0 || (c->n && c->ck[c->n - 1].pos >= pos)) return;
    if (c->n == c->max_checkpoints) evict_one(c);
    int slot = 0;
    while (c->slot_used[slot]) slot++;
    c->slot_used[slot] = 1;
    model_state *s = model_state_new(c->m);
    model_state_save(c->m, s);
    c->ck[c->n++] = (checkpoint){.state = s, .pos = pos, .slot = slot, .dirty = 1};
}

void pc_after_token(prompt_cache *c) {
    if (model_n_past(c->m) % c->interval == 0) pc_checkpoint(c);
}

// The end of the batch that starts at i: at most n_ubatch tokens, cut at the next checkpoint, and before the last token too, so resending this prompt can skip all the rest.
static int pc_cut(const prompt_cache *c, int i, int n, int n_ubatch) {
    int j = i + n_ubatch < n ? i + n_ubatch : n;
    const int next_ck = (i / c->interval + 1) * c->interval;
    if (next_ck < j) j = next_ck;
    if (i < n - 1 && j > n - 1) j = n - 1;
    return j;
}

int pc_decode_prompt(prompt_cache *c, const int *ids, int n, int n_ubatch, float *logits) {
    model *m = c->m;
    int n_hist;
    const int *hist = model_history(m, &n_hist);
    int lcp = 0;
    const int limit = n - 1 < n_hist ? n - 1 : n_hist; // the last token is always decoded, for its logits
    while (lcp < limit && ids[lcp] == hist[lcp]) lcp++;

    while (c->n && c->ck[c->n - 1].pos > lcp) remove_at(c, c->n - 1);
    const int pos_live = model_n_past(m);
    const int pos_ck = c->n ? c->ck[c->n - 1].pos : 0;
    int resume;
    if (pos_live > 0 && pos_live <= lcp && pos_live >= pos_ck) {
        resume = pos_live; // the live state is already further along
    } else if (pos_ck > 0) {
        if (!model_state_load(m, c->ck[c->n - 1].state)) die("prompt cache checkpoint does not match the KV history");
        resume = pos_ck;
    } else {
        model_reset(m);
        resume = 0;
    }

    int i = resume;
    while (i < n) {
        const int j = pc_cut(c, i, n, n_ubatch);
        if (j < n) model_decode_hint(m, ids + j, pc_cut(c, j, n, n_ubatch) - j); // N1: the next batch (the same rule), for the n-gram read-ahead
        model_decode(m, ids + i, j - i, logits);
        i = j;
        if (i < n && (i % c->interval == 0 || i == n - 1)) pc_checkpoint(c);
    }
    pc_checkpoint(c);
    return resume;
}

//
// File
//

static int read_at(int fd, void *buf, size_t n, uint64_t off) {
    char *p = buf;
    while (n) {
        ssize_t r = pread(fd, p, n, (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return 0;
        p += r;
        off += (uint64_t)r;
        n -= (size_t)r;
    }
    return 1;
}

static void write_at(int fd, const void *buf, size_t n, uint64_t off) {
    const char *p = buf;
    while (n) {
        ssize_t r = pwrite(fd, p, n, (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) die_errno("write prompt cache");
        p += r;
        off += (uint64_t)r;
        n -= (size_t)r;
    }
}

static const char *load_body(prompt_cache *c, int fd, const file_header *h) {
    model *m = c->m;
    const int n_ctx = model_n_ctx(m);
    const int n_keep = (int)h->n_tokens < n_ctx ? (int)h->n_tokens : n_ctx; // a smaller context keeps a prefix

    int *tokens = xmalloc((size_t)h->n_tokens * sizeof(int) + 1);
    uint32_t *cell_crcs = xmalloc((size_t)h->n_tokens * sizeof(uint32_t) + 1);
    uint8_t *cell = xaligned(h->cell_bytes);
    const char *err = NULL;
    if (!read_at(fd, tokens, h->n_tokens * sizeof(int), off_tokens()) ||
        !read_at(fd, cell_crcs, h->n_tokens * sizeof(uint32_t), off_cell_crcs())) err = "file is truncated";
    else if (crc32c(tokens, h->n_tokens * sizeof(int)) != h->tokens_crc) err = "token history is corrupt";
    else if (crc32c(cell_crcs, h->n_tokens * sizeof(uint32_t)) != h->cell_crcs_crc) err = "cell checksums are corrupt";

    const uint64_t base = off_cells(h->state_bytes);
    for (int r = 0; !err && r < (int)h->n_tokens; r++) {
        if (!read_at(fd, cell, h->cell_bytes, base + (uint64_t)r * h->cell_bytes)) err = "file is truncated";
        else if (crc32c(cell, h->cell_bytes) != cell_crcs[r]) err = "KV cell is corrupt";
        else if (r < n_keep) model_kv_cell_write(m, r, cell);
    }

    if (!err) {
        model_set_history(m, tokens, n_keep);
        for (uint32_t i = 0; !err && i < h->n_checkpoints; i++) {
            if (h->pos[i] > n_keep) continue;
            model_state *s = model_state_new(m);
            size_t bytes;
            void *data = model_state_data(s, &bytes);
            if (!read_at(fd, data, bytes, off_slots() + (uint64_t)h->slot[i] * slot_stride(h->state_bytes))) err = "file is truncated";
            else if (crc32c(data, bytes) != h->ck_crc[i]) err = "checkpoint is corrupt";
            if (err) { model_state_free(s); break; }
            model_state_set_position(m, s, h->pos[i]);
            c->slot_used[h->slot[i]] = 1;
            c->ck[c->n++] = (checkpoint){.state = s, .pos = h->pos[i], .slot = h->slot[i], .crc = h->ck_crc[i]};
        }
        while (!err && c->n > c->max_checkpoints) evict_one(c);
    }
    if (!err) {
        memcpy(c->disk_tokens, tokens, (size_t)n_keep * sizeof(int));
        c->n_disk = n_keep;
    } else {
        while (c->n) remove_at(c, c->n - 1);
        model_set_history(m, NULL, 0);
    }
    free(tokens);
    free(cell_crcs);
    free(cell);
    return err;
}

static uint64_t effective_identity(const model *m, uint64_t identity) {
    const uint64_t sf = model_steer_fingerprint_u64(m);
    if (!sf) return identity;
    const uint64_t h = identity ^ (sf + 0x9e3779b97f4a7c15ULL + (identity << 6) + (identity >> 2));
    return h ? h : 1;
}

const char *pc_load(prompt_cache *c, const char *path, uint64_t identity) {
    identity = effective_identity(c->m, identity);
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (errno == ENOENT) return NULL;
        return strerror(errno);
    }
    file_header h;
    const char *err = NULL;
    if (!read_at(fd, &h, sizeof h, 0)) err = "file is too short";
    else if (memcmp(h.magic, MAGIC, sizeof MAGIC)) err = "not a complete prompt cache file";
    else if (h.version != FORMAT_VERSION) err = "made by another sluice version";
    else if (h.identity != identity) err = "made for another model file";
    else if (crc32c(&h, offsetof(file_header, header_crc)) != h.header_crc) err = "header is corrupt";
    else if (h.n_tokens > MAX_CELLS || h.n_checkpoints > MAX_CHECKPOINTS) err = "header is corrupt";
    else {
        model_state *probe = model_state_new(c->m);
        size_t bytes;
        model_state_data(probe, &bytes);
        model_state_free(probe);
        if (h.cell_bytes != model_kv_cell_bytes(c->m) || h.state_bytes != bytes) err = "state sizes do not match this model";
    }
    for (uint32_t i = 0; !err && i < h.n_checkpoints; i++)
        if (h.pos[i] <= 0 || (uint32_t)h.pos[i] > h.n_tokens || h.slot[i] < 0 || h.slot[i] >= MAX_CHECKPOINTS) err = "header is corrupt";
    if (!err) err = load_body(c, fd, &h);
    close(fd);
    return err;
}

uint64_t pc_save(prompt_cache *c, const char *path, uint64_t identity) {
    model *m = c->m;
    identity = effective_identity(m, identity);
    int n_hist;
    const int *hist = model_history(m, &n_hist);
    const uint64_t cell_bytes = model_kv_cell_bytes(m);
    size_t state_bytes = 0;
    if (c->n) {
        model_state_data(c->ck[0].state, &state_bytes);
    } else {
        model_state *probe = model_state_new(m);
        model_state_data(probe, &state_bytes);
        model_state_free(probe);
    }

    int fd = open(path, O_RDWR | O_CREAT, 0644);
    if (fd < 0) die_errno("open %s", path);
    uint64_t written = 0;

    file_header h;
    memset(&h, 0, sizeof h);
    write_at(fd, &h, sizeof h, 0); // a failed save must not look complete
    if (fsync(fd)) die_errno("fsync %s", path);

    int same = 0;
    const int limit = c->n_disk < n_hist ? c->n_disk : n_hist;
    while (same < limit && c->disk_tokens[same] == hist[same]) same++;

    // Earlier cell checksums stay valid, so only the changed range is rewritten.
    uint32_t *cell_crcs = xmalloc((size_t)n_hist * sizeof(uint32_t) + 1);
    if (same && !read_at(fd, cell_crcs, (size_t)same * sizeof(uint32_t), off_cell_crcs())) die("prompt cache file changed while in use");
    uint8_t *cell = xaligned(cell_bytes);
    const uint64_t base = off_cells(state_bytes);
    for (int r = same; r < n_hist; r++) {
        model_kv_cell_read(m, r, cell);
        cell_crcs[r] = crc32c(cell, cell_bytes);
        write_at(fd, cell, cell_bytes, base + (uint64_t)r * cell_bytes);
        written += cell_bytes;
    }
    if (n_hist > same) {
        write_at(fd, hist + same, (size_t)(n_hist - same) * sizeof(int), off_tokens() + (uint64_t)same * sizeof(int));
        write_at(fd, cell_crcs + same, (size_t)(n_hist - same) * sizeof(uint32_t), off_cell_crcs() + (uint64_t)same * sizeof(uint32_t));
        written += (uint64_t)(n_hist - same) * (sizeof(int) + sizeof(uint32_t));
    }
    for (int i = 0; i < c->n; i++) {
        checkpoint *k = &c->ck[i];
        if (!k->dirty) continue;
        size_t bytes;
        const void *data = model_state_data(k->state, &bytes);
        k->crc = crc32c(data, bytes);
        write_at(fd, data, bytes, off_slots() + (uint64_t)k->slot * slot_stride(bytes));
        k->dirty = 0;
        written += bytes;
    }

    memcpy(h.magic, MAGIC, sizeof MAGIC);
    h.version = FORMAT_VERSION;
    h.n_tokens = (uint32_t)n_hist;
    h.n_checkpoints = (uint32_t)c->n;
    h.identity = identity;
    h.cell_bytes = cell_bytes;
    h.state_bytes = state_bytes;
    for (int i = 0; i < c->n; i++) {
        h.pos[i] = c->ck[i].pos;
        h.slot[i] = c->ck[i].slot;
        h.ck_crc[i] = c->ck[i].crc;
    }
    h.tokens_crc = crc32c(hist, (size_t)n_hist * sizeof(int));
    h.cell_crcs_crc = crc32c(cell_crcs, (size_t)n_hist * sizeof(uint32_t));
    h.header_crc = crc32c(&h, offsetof(file_header, header_crc));
    if (fsync(fd)) die_errno("fsync %s", path); // data first, so a complete header means complete data
    write_at(fd, &h, sizeof h, 0);
    if (fsync(fd)) die_errno("fsync %s", path);
    close(fd);

    memcpy(c->disk_tokens, hist, (size_t)n_hist * sizeof(int));
    c->n_disk = n_hist;
    free(cell_crcs);
    free(cell);
    return written;
}
