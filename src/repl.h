#pragma once
#include "model.h"
#include "profile.h"
#include "sampler.h"
#include "tokenizer.h"

// The interactive mode (-i): a loop of conversation turns in one process, and the status bar on the terminal's last line.
// main.c loads the model and fills this in; repl_run returns when the user quits (/quit, Ctrl-D, a second Ctrl-C at the prompt).
typedef struct {
    model *m;
    tokenizer *tk;
    sampler *smp;
    sampler_scored *sbuf;
    float *logits;
    settings *st;          // the settings in force; /preset and /think change it
    const char *preset;    // the preset name, or NULL
    const char *system;    // the system prompt, or NULL
    int n_ctx, n_ubatch, n_predict;
    int draft_max;         // as loaded: drafting and the cache keep what was loaded
    size_t cache_mib;      // as loaded
    double draft_p_min;
    int draft_cost;        // --draft-cost on: the depth of each drafting step comes from the cost model (draft_max is the bound); 0: always draft_max
    int ignore_eos, stats; // stats: one line per turn on stderr
    int status;            // 0 = --status off, 1 = the bar when stdout is a terminal
    // Re-resolves the settings for a preset (flags on the command line still win) into *out. Returns 0, or -1 with a message in err.
    int (*set_preset)(void *ctx, const char *name, settings *out, char *err, size_t errsz);
    void *set_preset_ctx;
} repl_cfg;

int repl_run(repl_cfg *c);
