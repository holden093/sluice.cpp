// The n-gram (PLE) table of qwen4exp: the hash from a token and its two predecessors to rows of the table, and the reader of those rows. The table is one tensor
// (BF16, 160,003,584 rows of 256 bytes) in a separate table file or part 2; a token needs 16 rows scattered over it, so the reader is made for random 4 KiB reads: its own
// file descriptor opened O_DIRECT (no mmap, nothing in the page cache), reads aligned to 4 KiB, rows deduplicated within a batch, a small row cache, and the
// reads spread over the thread pool.
#pragma once
#include "pool.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int ngram;                  // n-gram size: contexts of 2 .. ngram tokens
    int heads;                  // heads per n-gram
    int n_heads;                // (ngram - 1) * heads: rows per token
    int eos;                    // token id that cuts a context
    uint64_t mult[8];           // one multiplier per context position
    uint64_t off[16], vocab[16]; // per head: first row, number of rows
} ple_hash_params;

// The rows of one token: out[n_heads]. prev[0] is the token one position back, prev[1] two back, ... (ngram - 1 of them); a negative id is a position before the
// start of the sequence. As the reference does: a missing predecessor reads as EOS, an EOS predecessor cuts the context (everything older reads as EOS too),
// the token's own EOS cuts nothing; for each n = 2..ngram, mixed = (ctx[0] * mult[0]) ^ (ctx[1] * mult[1]) ^ ... in unsigned 64 bits, and head g of that n-gram
// (head index (n - 2) * heads + g) has the row mixed % vocab + off.
void ple_hash_rows(const ple_hash_params *p, int tok, const int *prev, int64_t *out);

typedef struct {
    uint64_t rows;       // rows asked for (with repeats)
    uint64_t unique;     // distinct rows of the batches
    uint64_t cache_hits; // distinct rows served by the row cache
    uint64_t reads;      // preads issued
    uint64_t bytes;      // bytes those reads asked for (4 KiB aligned)
    double seconds;      // wall time inside ple_reader_get
} ple_stats;

typedef struct ple_reader ple_reader;

// Opens the file of part 2. tensor_off: where the table starts in it; rows of row_bytes each, n_rows of them; the file must hold them all. cache_rows: entries of
// the direct-mapped row cache (0: none). n_threads: the most reads in flight (the pool's threads). direct: ask for O_DIRECT (when the file system refuses it the reader
// falls back to a plain descriptor; ple_reader_direct says which). Dies when the file cannot be opened.
ple_reader *ple_reader_open(const char *path, uint64_t tensor_off, size_t row_bytes, uint64_t n_rows, int n_threads, int cache_rows, int direct);
void ple_reader_close(ple_reader *r);
int ple_reader_direct(const ple_reader *r);
// Reads n rows (row numbers in rows[], repeats allowed) into out [n][row_bytes]. 0 on success; -1 with the reason in err (a row outside the table, a short read, an
// I/O error): out is then not complete.
int ple_reader_get(ple_reader *r, pool *p, const int64_t *rows, int n, uint8_t *out, char *err, size_t errsz);
ple_stats ple_reader_stats(const ple_reader *r);
