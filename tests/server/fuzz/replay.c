// Runs a fuzz target once over every file of the given directories, without a fuzzing engine. The first directory (the
// corpus) must hold at least one file; the others (reproducers of fixed bugs) may be empty or absent.
#define _GNU_SOURCE
#include <dirent.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

static int run(const char *path) {
    FILE *f = fopen(path, "rb");
    struct stat st;
    if (!f || stat(path, &st) || st.st_size > 1 << 20) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(1);
    }
    uint8_t *data = malloc(st.st_size ? (size_t)st.st_size : 1);
    if (!data || fread(data, 1, (size_t)st.st_size, f) != (size_t)st.st_size) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(1);
    }
    fclose(f);
    printf("%s\n", path);
    fflush(stdout);  // the last name printed is the input that fails
    LLVMFuzzerTestOneInput(data, (size_t)st.st_size);
    free(data);
    return 1;
}

int main(int argc, char **argv) {
    int total = 0;
    for (int i = 1; i < argc; i++) {
        struct dirent **names;
        int n = scandir(argv[i], &names, NULL, alphasort), here = 0;
        for (int k = 0; k < n; k++) {
            char path[4096];
            if (names[k]->d_name[0] != '.') {
                snprintf(path, sizeof path, "%s/%s", argv[i], names[k]->d_name);
                here += run(path);
            }
            free(names[k]);
        }
        if (n >= 0) free(names);
        if (i == 1 && !here) {
            fprintf(stderr, "no inputs in %s\n", argv[i]);
            return 1;
        }
        total += here;
    }
    printf("%d inputs\n", total);
    return total ? 0 : 1;
}
