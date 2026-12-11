// A unified line diff of one change, with three lines of context.
#ifndef SLUICE_AGENT_DIFF_H
#define SLUICE_AGENT_DIFF_H

#include <stddef.h>

// before and after: the whole file; creates: there was no file. Lines keep their CR. The same input gives the same output.
// malloc'd, NULL without memory. added and removed get the numbers of lines.
char *diff_unified(const char *path, const char *before, size_t before_len, const char *after, size_t after_len, int creates,
                   size_t *added, size_t *removed);

#endif
