// Self-contained FIPS 180-4 SHA-256 implementation for sluice-download.
#ifndef SLUICE_DOWNLOAD_SHA256_H
#define SLUICE_DOWNLOAD_SHA256_H

#include <stddef.h>
#include <stdint.h>

#define DL_SHA256_DIGEST_SIZE 32
#define DL_SHA256_HEX_SIZE    65

typedef struct {
    uint32_t state[8];
    uint64_t bitcount;
    uint8_t  buf[64];
    size_t   buf_len;
} dl_sha256_ctx;

void dl_sha256_init(dl_sha256_ctx *ctx);
void dl_sha256_update(dl_sha256_ctx *ctx, const void *data, size_t len);
void dl_sha256_final(dl_sha256_ctx *ctx, uint8_t digest[DL_SHA256_DIGEST_SIZE]);

void dl_sha256_to_hex(const uint8_t digest[DL_SHA256_DIGEST_SIZE], char hex[DL_SHA256_HEX_SIZE]);
int  dl_sha256_file(const char *path, char hex[DL_SHA256_HEX_SIZE], uint64_t *size_out);
int  dl_sha256_is_valid_hex(const char *s);

#endif
