// model_load refuses a draft_max above MODEL_MAX_DRAFT itself, before any large allocation (main.c checks too, but a caller that bypasses it must not be able to
// ask for 60+ GiB of locked rollback snapshots). Usage: test_draft_limit model.gguf
#define _GNU_SOURCE
#include "gguf.h"
#include "model.h"
#include "util.h"

#include <assert.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc != 2) die("usage: test_draft_limit model.gguf");
    const int bad[3] = {MODEL_MAX_DRAFT + 1, 64, 1000};
    for (int i = 0; i < 3; i++) {
        int fds[2];
        assert(pipe(fds) == 0);
        fflush(stdout); // the child must not flush the parent's buffer when die() exits
        const pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0) {
            dup2(fds[1], 2);
            close(fds[0]);
            gguf *g = gguf_open(argv[1]);
            model_params p = {.n_ctx = 64, .n_ubatch = 16, .expert_cache_bytes = (size_t)1024 << 20, .n_threads = 2, .mtp = 1, .draft_max = bad[i], .gpu = 1};
            model_load(argv[1], g, &p);
            _exit(0); // loaded: the check is missing
        }
        close(fds[1]);
        char buf[512] = {0};
        ssize_t n = 0, r;
        while (n < (ssize_t)sizeof buf - 1 && (r = read(fds[0], buf + n, sizeof buf - 1 - (size_t)n)) > 0) n += r; // die() writes in pieces
        int st = 0;
        waitpid(pid, &st, 0);
        char want[64];
        snprintf(want, sizeof want, "above the limit of %d", MODEL_MAX_DRAFT);
        const int ok = n > 0 && WIFEXITED(st) && WEXITSTATUS(st) == 1 && strstr(buf, want);
        printf("model_load draft_max %d: %s (exit %d)\n", bad[i], ok ? "refused: PASS" : "NOT refused: FAIL", WIFEXITED(st) ? WEXITSTATUS(st) : -1);
        if (!ok) { printf("child stderr: %s\n", buf); return 1; }
        close(fds[0]);
    }
    return 0;
}
