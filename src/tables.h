#pragma once
#include <stdint.h>

extern const uint32_t iq3s_grid[512];
extern const int8_t kvalues_iq4nl[16];
// The low-bit IQ types: grid entries are 8 (IQ2, IQ1) or 4 (IQ3_XXS) values as bytes; ksigns_iq2xs maps 7 stored sign bits to 8.
extern const uint8_t ksigns_iq2xs[128];
extern const uint64_t iq2xxs_grid[256], iq2xs_grid[512], iq2s_grid[1024], iq1s_grid[2048];
extern const uint32_t iq3xxs_grid[256];

struct unicode_range { uint32_t start; uint16_t flags; };
struct unicode_pair { uint32_t from, to; };

enum { UFLAG_NUMBER = 0x2, UFLAG_LETTER = 0x4, UFLAG_ACCENT = 0x10, UFLAG_LOWER = 0x200, UFLAG_UPPER = 0x400, UFLAG_TITLE = 0x1000 };

extern const int unicode_n_ranges;
extern const struct unicode_range unicode_ranges[];
extern const int unicode_n_whitespace;
extern const uint32_t unicode_whitespace[];
extern const int unicode_n_lower;
extern const struct unicode_pair unicode_lower[];
