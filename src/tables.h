#pragma once
#include <stdint.h>

extern const uint32_t iq3s_grid[512];
extern const int8_t kvalues_iq4nl[16];

struct unicode_range { uint32_t start; uint16_t flags; };
struct unicode_pair { uint32_t from, to; };

enum { UFLAG_NUMBER = 0x2, UFLAG_LETTER = 0x4, UFLAG_ACCENT = 0x10 };

extern const int unicode_n_ranges;
extern const struct unicode_range unicode_ranges[];
extern const int unicode_n_whitespace;
extern const uint32_t unicode_whitespace[];
extern const int unicode_n_lower;
extern const struct unicode_pair unicode_lower[];
