// Slash command registry, autocomplete (@file and /command), fenced code extraction, and OSC 52 clipboard encoding.
#ifndef SLUICE_AGENT_COMPLETE_H
#define SLUICE_AGENT_COMPLETE_H

#include <stddef.h>

#define AC_MAX_ITEMS 64
#define AC_MAX_LABEL 256
#define AC_MAX_DESC 96
#define OSC52_MAX_BYTES (1u << 20)

typedef struct {
    const char *name;  // includes leading '/', e.g. "/copy"
    const char *usage; // e.g. "/copy [N|code]"
    const char *desc;  // one-line description
} slash_cmd;

// Single source of truth for slash commands (used by autocomplete, /help, and unknown command notice).
const slash_cmd *agent_slash_cmds(size_t *n);
const slash_cmd *agent_slash_cmds_mode(size_t *n, int chat_mode);
// Format the /help viewer text (malloc'd; caller frees).
char *agent_help_text(void);
char *agent_help_text_mode(int chat_mode);

typedef enum {
    AC_NONE = 0,
    AC_SLASH,     // /command completion at start of input
    AC_SLASH_ARG, // argument completion for /theme or /copy
    AC_FILE,      // @file project-relative completion
} ac_kind;

typedef struct {
    char label[AC_MAX_LABEL]; // displayed text (e.g. "/copy", "src/agent/ui.c")
    char value[AC_MAX_LABEL]; // replacement text inserted for the active token
    char desc[AC_MAX_DESC];   // short hint shown beside label
    int is_dir;               // 1 for directories (trailing '/' kept, popup stays open)
} ac_entry;

typedef struct {
    ac_kind kind;
    size_t start, end; // byte span [start, end) in input to replace with entry.value
    ac_entry items[AC_MAX_ITEMS];
    size_t n;
    size_t sel;
} ac_list;

// Compute autocomplete matches for `input[0..len)` with cursor at byte offset `cursor`.
// Uses `root` for @file completion (if NULL, @file returns AC_NONE).
// Never leaks secret files, .git entries, out-of-root symlinks, or '..' traversals.
void ac_compute(ac_list *out, const char *input, size_t len, size_t cursor, const char *root);
void ac_compute_mode(ac_list *out, const char *input, size_t len, size_t cursor, const char *root, int chat_mode);

// Extract the last fenced code block (```...```) from `text[0..len)`.
// Returns 1 and sets *out_start/*out_len (slice inside `text`) if found with non-empty content, else 0.
int extract_last_code_block(const char *text, size_t len, const char **out_start, size_t *out_len);

// Encode `data[0..len)` as an OSC 52 clipboard escape sequence: "\x1b]52;c;<base64>\x07".
// Returns 0 on success (*out malloc'd, caller frees), -1 if empty, -2 if > OSC52_MAX_BYTES, -3 on OOM.
int osc52_encode(const char *data, size_t len, char **out, size_t *out_len);

// Copy `data[0..len)` to the native system clipboard via wl-copy, xclip, xsel,
// or distrobox-host-exec when running inside a container.
// Skipped when SLUICE_AGENT_NO_SYS_CLIPBOARD=1.
// Returns 0 on success (writing a short helper label such as "wl-copy" or "host wl-copy"
// to `via[0..via_n)` when non-NULL), or -1 if skipped, unavailable, or failed.
int agent_clipboard_copy(const char *data, size_t len, char *via, size_t via_n);

#endif
