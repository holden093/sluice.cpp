// Fuzzes the profile parser and the config-file parser (src/profile.c). The first byte chooses the format (even: a profile,
// odd: a config file); the rest is the text. A text that parses is then used: presets looked up and applied, settings printed.
// A refusal is a NULL result with a message: no die() is expected here, so there is no jump back, and leak detection stays on.
#include "profile.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "support.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

static FILE *devnull(void) {
    FILE *f = fopen("/dev/null", "w");
    if (!f) fz_fail("cannot open /dev/null");
    return f;
}

static void use_profile(profile *p) {
    const int n = profile_n_presets(p);
    settings st;
    settings_init(&st);
    settings_apply(&st, p, -1, "fuzz");
    for (int i = 0; i < n; i++) {
        const char *name = profile_preset_name(p, i);
        // the parser refuses a duplicate section, so a name finds its own index
        if (!name || profile_find_preset(p, name) != i) fz_fail("a preset name does not find its own index");
        char src[600];
        snprintf(src, sizeof src, "fuzz [%s]", name);
        settings_apply(&st, p, i, src);
        fz_reach("preset-applied");
        (void)settings_effort(&st);
        (void)settings_effort_valid(&st, name);
    }
    // a name that the input does not have is not found (the input may well have this one: the fuzzer copies strings that the code compares)
    int has = 0;
    for (int i = 0; i < n; i++) has |= !strcmp(profile_preset_name(p, i), "no such preset");
    if ((profile_find_preset(p, "no such preset") >= 0) != has) fz_fail("an absent preset was found, or a present one was not");
    FILE *f = devnull();
    settings_print(&st, f);
    fclose(f);
    settings_free(&st);
}

static void use_config(profile *c) {
    static char names[3][512];
    const int n = profile_n_presets(c);
    // model names: the sections of the file itself (a hit), and names that are not in it (a miss)
    for (int round = 0; round < 3; round++) {
        int nn = 0;
        if (round == 0) {
            for (int i = 0; i < n && nn < 3; i++) snprintf(names[nn++], sizeof names[0], "%s", profile_preset_name(c, i));
        } else if (round == 1) {
            snprintf(names[nn++], sizeof names[0], "%s", "no-such-model");
            snprintf(names[nn++], sizeof names[0], "%s", "x");
        }
        cfgvals cv;
        config_effective(c, (const char (*)[512])names, nn, &cv);
        settings st;
        settings_init(&st);
        settings_apply_cfg(&st, &cv);
        if (cv.v[CK_MODEL].set || cv.v[CK_TEMP].set || cv.v[CK_PRESET].set) fz_reach("config-applied");
        FILE *f = devnull();
        settings_print(&st, f);
        fclose(f);
        settings_free(&st);
        cfgvals_free(&cv);
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fz_input();
    static int armed;
    if (!armed++) {
        fz_expect("profile-parsed", 1438);
        fz_expect("config-parsed", 1031);
        fz_expect("preset-applied", 2630);
        fz_expect("config-applied", 1409);
    }
    if (size < 1) return 0;
    const int config = data[0] & 1;
    char *text = fz_copy(data + 1, size - 1);
    char err[1024];
    err[0] = 0;
    profile *p = config ? config_parse(text, "fuzz", err, sizeof err) : profile_parse(text, "fuzz", err, sizeof err);
    if (!p) {
        if (!err[0]) fz_fail("a parse was refused without a message");
    } else {
        fz_reach(config ? "config-parsed" : "profile-parsed");
        if (config) use_config(p);
        else use_profile(p);
        profile_free(p);
    }
    for (int k = 0; k < PK_N; k++)
        if (!profile_key_name(k)) fz_fail("a key has no name");
    free(text);
    return 0;
}
