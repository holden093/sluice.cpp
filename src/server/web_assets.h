#ifndef SLUICE_SERVER_WEB_ASSETS_H
#define SLUICE_SERVER_WEB_ASSETS_H

#include <stddef.h>

typedef struct {
    const char *path;
    const char *content_type;
    const unsigned char *data;
    size_t len;
} web_asset;

const web_asset *web_asset_find(const char *path);

#endif
