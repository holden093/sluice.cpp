// The CPU check of cpu_check.h. It has to run on the very CPU that it refuses, so this file is compiled with -march=x86-64
// (cmake/cpu_check.cmake) and calls no other function of the tree: those are compiled for the CPU that the kernels need.
#include "cpu_check.h"

#include <cpuid.h>
#include <stdio.h>
#include <unistd.h>

#if defined __SSE3__ || defined __AVX__
#error "src/cpu_check.c must be compiled for any x86-64 CPU (-march=x86-64, cmake/cpu_check.cmake)"
#endif

unsigned cpu_features(const cpu_regs *r) {
    const uint32_t ebx7 = r->max_leaf >= 7 ? r->leaf7_ebx : 0;
    const uint32_t eax7_1 = r->max_leaf >= 7 && r->leaf7_eax >= 1 ? r->leaf7_1_eax : 0;
    const uint32_t edx7_1 = r->max_leaf >= 7 && r->leaf7_eax >= 1 ? r->leaf7_1_edx : 0;
    unsigned have = 0;
    if ((r->leaf1_ecx & 1u << 27) && (r->xcr0 & 6) == 6) have |= CPU_AVX_STATE;  // OSXSAVE; XCR0: the SSE and the AVX state
    if (ebx7 & 1u << 5) have |= CPU_AVX2;
    if (r->leaf1_ecx & 1u << 12) have |= CPU_FMA;
    if (r->leaf1_ecx & 1u << 29) have |= CPU_F16C;
    if (edx7_1 & 1u << 4) have |= CPU_AVXVNNIINT8;
    if (eax7_1 & 1u << 4) have |= CPU_AVXVNNI;
    return have;
}

static const struct {
    unsigned bit;
    const char *name;
} names[] = {
    {CPU_AVX_STATE, "AVX registers saved by the operating system"},
    {CPU_AVX2, "AVX2"},
    {CPU_FMA, "FMA"},
    {CPU_F16C, "F16C"},
    {CPU_AVXVNNIINT8, "AVX-VNNI-INT8"},
    {CPU_AVXVNNI, "AVX-VNNI"},
};

// The names of `bits`, separated by ", ", the last one by `last`. 200 bytes hold all of them.
static void list(char out[200], unsigned bits, const char *last) {
    int n = 0;
    out[0] = 0;
    for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
        if (!(bits & names[i].bit)) continue;
        bits &= ~names[i].bit;
        n += snprintf(out + n, 200 - (size_t)n, "%s%s", !n ? "" : bits ? ", " : last, names[i].name);
    }
}

int cpu_missing_message(char *out, size_t size, const char *program, unsigned needed, unsigned present) {
    const unsigned missing = needed & ~present;
    if (size) out[0] = 0;
    if (!missing) return 0;
    const unsigned sets = needed & ~(unsigned)CPU_AVX_STATE;  // the saved registers are not an instruction set
    char needs[200], lacks[200];
    list(needs, sets ? sets : needed, " and ");
    list(lacks, missing, ", ");
    return snprintf(out, size, "error: %s needs a CPU with %s; missing here: %s\n", program, needs, lacks);
}

unsigned cpu_present(void) {
#ifdef SLUICE_TEST_CPU_HAVE  // the test twins of cmake/cpu_check.cmake: a made-up CPU
    return SLUICE_TEST_CPU_HAVE;
#else
    cpu_regs r = {.max_leaf = __get_cpuid_max(0, NULL)};
    unsigned a, b, c, d;
    if (r.max_leaf >= 1) {
        __cpuid(1, a, b, c, d);
        r.leaf1_ecx = c;
    }
    if (r.max_leaf >= 7) {
        __cpuid_count(7, 0, a, b, c, d);
        r.leaf7_eax = a;
        r.leaf7_ebx = b;
        if (r.leaf7_eax >= 1) {
            __cpuid_count(7, 1, a, b, c, d);
            r.leaf7_1_eax = a;
            r.leaf7_1_edx = d;
        }
    }
    // xgetbv is itself an illegal instruction without OSXSAVE. By hand: the compiler's intrinsic needs -mxsave.
    if (r.leaf1_ecx & 1u << 27) __asm__ volatile("xgetbv" : "=a"(r.xcr0), "=d"(d) : "c"(0));
    return cpu_features(&r);
#endif
}

void cpu_check(const char *program, unsigned needed) {
    char line[500];
    if (!cpu_missing_message(line, sizeof line, program, needed, cpu_present())) return;
    dprintf(STDERR_FILENO, "%s", line);
    _exit(CPU_CHECK_STATUS);
}
