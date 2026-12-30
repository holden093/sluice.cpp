// The GPU launch guard (src/sycl/sycl_guard.cpp): a launch with a pointer that is null, outside every device allocation or too short stops the process with one line naming the kernel,
// the argument and the layer, and nothing is launched. Each case runs in its own process (the guard ends it): the parent never touches SYCL, it execs itself with the case's name and reads the
// child's stderr. Skips (77) without a Level Zero GPU.
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>

#include "../src/sycl/kernels_xe2.h"
#include "../src/sycl/sycl_guard.h"
#include "../src/sycl/sycl_kernels.h"
#include "../src/sycl/sycl_mem.h"

namespace {

constexpr int N = 1024, ROWS = 64; // ROWS norms of N values: 256 KiB
constexpr size_t BYTES = (size_t)N * ROWS * 4;

sk_rms norm(const float *x, float *y) {
    sk_rms p = {};
    p.x = x; p.y = y; p.n = N; p.inner = 1; p.x_outer = N; p.y_outer = N; p.rows = ROWS; p.eps = 1e-6f;
    return p;
}

float *shared(size_t bytes) {
    float *p = static_cast<float *>(sy_alloc_shared(bytes));
    if (!p) { fprintf(stderr, "no shared memory\n"); exit(2); }
    memset(p, 0, bytes);
    return p;
}

void run(const float *x, float *y) {
    const sk_rms p = norm(x, y);
    sk_rmsnorm(&p);
    sk_wait();
}

int child(const std::string &what) {
    if (!sy_available()) return 77;
    sk_layer = 7;
    float *x = shared(BYTES);
    if (what == "ok") {
        run(x, shared(BYTES));
        // one buffer imported as two adjacent regions: the launch crosses from the first into the second
        char *m = static_cast<char *>(mmap(nullptr, BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (m == MAP_FAILED) return 2;
        memset(m, 0, BYTES);
        if (!sy_import_region(m, BYTES / 2) || !sy_import_region(m + BYTES / 2, BYTES / 2)) return 2;
        run(x, reinterpret_cast<float *>(m));
        sy_release_region(m);
        sy_release_region(m + BYTES / 2);
        return 0;
    }
    if (what == "chunk-ok" || what == "chunk-over") {
        // single 128 MiB region imported as 2x64 MiB chunks
        const size_t MB64 = (size_t)64 << 20;
        const size_t MB128 = (size_t)128 << 20;
        char *m = static_cast<char *>(mmap(nullptr, MB128, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
        if (m == MAP_FAILED) return 2;
        if (sy_import_region(m, MB128) != 2) { munmap(m, MB128); return 2; }
        const size_t off = (what == "chunk-ok" ? MB64 : MB128) - BYTES / 2;
        run(x, reinterpret_cast<float *>(m + off));
        sy_release_region(m);
        munmap(m, MB128);
        return 0;
    }
    if (what == "null") run(x, nullptr);
    if (what == "short") run(x, shared(4096));
    if (what == "host") run(x, static_cast<float *>(aligned_alloc(4096, BYTES)));
    if (what == "table-xe2" || what == "table-few") { // one tile of one member whose expert has no weights
        const void **table = reinterpret_cast<const void **>(shared(64));
        uint32_t *tiles = reinterpret_cast<uint32_t *>(shared(64)), *idx = reinterpret_cast<uint32_t *>(shared(64));
        tiles[2] = 1;
        int8_t *q = reinterpret_cast<int8_t *>(shared(4096));
        float *d = shared(4096), *y = shared(4096);
        const uint32_t xe2_q4 = 102; // T_XE2_Q4
        if (what == "table-xe2") sk_xe2_mm_experts(xe2_q4, table, tiles, 1, idx, idx, q, d, y, 256, 16, 16);
        else sk_mm_experts(xe2_q4, table, tiles, 1, idx, idx, 0, nullptr, q, d, y, 256, 16, 16);
        sk_wait();
    }
    if (what == "mm-w" || what == "mm-x" || what == "mm-y") { // bad w/x/y pointer on sk_mm BF16 own path (kills mutant M2)
        unsetenv("SLUICE_BF16_OWN");
        const uint32_t bf16 = 30; // T_BF16
        const int n_in = 256, n_rows = 64, n = 64;
        const size_t rb = (size_t)n_in * 2;
        void *w = what == "mm-w" ? nullptr : shared(rb * n_rows);
        float *xm = what == "mm-x" ? nullptr : shared((size_t)n * n_in * 4);
        float *y = what == "mm-y" ? nullptr : shared((size_t)n * n_rows * 4);
        sk_mm(bf16, w, rb, xm, nullptr, nullptr, y, n_in, n_rows, n);
        sk_wait();
    }
    fprintf(stderr, "test_sycl_guard: case %s was launched\n", what.c_str());
    return 3;
}

// The child's exit status and stderr.
int spawn(const char *self, const char *what, std::string *err) {
    int fd[2];
    if (pipe(fd)) { perror("pipe"); exit(2); }
    const pid_t pid = fork();
    if (pid < 0) { perror("fork"); exit(2); }
    if (pid == 0) {
        dup2(fd[1], 2);
        close(fd[0]);
        close(fd[1]);
        execl(self, self, what, static_cast<char *>(nullptr));
        _exit(127);
    }
    close(fd[1]);
    char buf[512];
    for (ssize_t n; (n = read(fd[0], buf, sizeof buf)) > 0;) err->append(buf, static_cast<size_t>(n));
    close(fd[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

} // namespace

int main(int argc, char **argv) {
    if (argc > 1) return child(argv[1]);
    static const struct { const char *what, *kernel, *arg, *why; } cases[] = {
        {"ok", nullptr, nullptr, nullptr},
        {"chunk-ok", nullptr, nullptr, nullptr},
        {"chunk-over", "sk_rmsnorm", "'y'", "is longer than its allocation"},
        {"null", "sk_rmsnorm", "'y'", "is null"},
        {"short", "sk_rmsnorm", "'y'", "is longer than its allocation"},
        {"host", "sk_rmsnorm", "'y'", "is in no device allocation"},
        {"table-xe2", "sk_xe2_mm_experts", "'table'", "is null"},
        {"table-few", "sk_mm_experts", "'table'", "is null"},
        {"mm-w", "sk_mm", "'w'", "is null"},
        {"mm-x", "sk_mm", "'x'", "is null"},
        {"mm-y", "sk_mm", "'y'", "is null"},
    };
    int bad = 0;
    for (const auto &c : cases) {
        std::string err;
        const int rc = spawn("/proc/self/exe", c.what, &err);
        if (rc == 77) { printf("test_sycl_guard: no Level Zero GPU: skipped\n"); return 77; }
        bool ok;
        if (!c.kernel) ok = rc == 0;
        else
            ok = rc == 1 && err.find(std::string("GPU launch guard: kernel ") + c.kernel + " (layer 7): argument " + c.arg) != std::string::npos && err.find(c.why) != std::string::npos &&
                 err.find("not launched") != std::string::npos;
        printf("%-10s rc=%d %s\n", c.what, rc, ok ? "ok" : "FAIL");
        if (!ok) { printf("%s", err.c_str()); bad++; }
    }
    printf("test_sycl_guard: %s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
}
