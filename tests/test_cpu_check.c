// The CPU check of the programs (src/cpu_check.c): made-up registers to features, features to the message, a made-up cpuid
// instruction under the reading of the CPU (which leaf, subleaf and register each feature comes from), and in a full build what this
// test itself was compiled for against this CPU. No model. Every case runs; the exit status is 1 when one of them failed.
#include "cpu_check.h"

#include <cpuid.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define BASE (CPU_AVX_STATE | CPU_AVX2 | CPU_FMA | CPU_F16C)
#define ALL_INT8 (BASE | CPU_AVXVNNIINT8)
#define ALL_VNNI (BASE | CPU_AVXVNNI)
#define ALL (BASE | CPU_AVXVNNIINT8 | CPU_AVXVNNI)

static int failed, cases;

static void features(const char *what, cpu_regs r, unsigned want) {
    const unsigned got = cpu_features(&r);
    cases++;
    if (got == want) return;
    failed++;
    printf("FAIL: registers, %s: features %#x, not %#x\n", what, got, want);
}

static void message(const char *what, unsigned needed, unsigned present, const char *want) {
    char got[400];
    memset(got, 'x', sizeof got);
    const int n = cpu_missing_message(got, sizeof got, "sluice", needed, present);
    cases++;
    if (n == (int)strlen(want) && !strcmp(got, want)) return;
    failed++;
    printf("FAIL: message, %s: %d '%.*s', not '%s'\n", what, n, (int)sizeof got, got, want);
}

#define NEEDS "error: sluice needs a CPU with AVX2, FMA, F16C and AVX-VNNI-INT8; missing here: "
#define NEEDS_VNNI "error: sluice needs a CPU with AVX2, FMA, F16C and AVX-VNNI; missing here: "

// ---- the reading of the CPU on a made-up cpuid

enum { EAX, EBX, ECX, EDX };

static struct {
    uint32_t max_leaf, leaf1[4], leaf7_0[4], leaf7_1[4];
    int forbidden;  // reads of a leaf or subleaf that this CPU does not have, or that the check has no business with
} fake;

// subleaf -1: the caller named none
static void fake_cpuid(uint32_t leaf, long subleaf, uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    static const uint32_t none[4];
    const uint32_t *r = none;
    if (leaf <= fake.max_leaf) {
        if (leaf == 1) r = fake.leaf1;
        else if (leaf == 7 && subleaf == 0) r = fake.leaf7_0;
        else if (leaf == 7 && subleaf == 1 && fake.leaf7_0[EAX] >= 1) r = fake.leaf7_1;
    }
    fake.forbidden += r == none;
    *a = r[EAX];
    *b = r[EBX];
    *c = r[ECX];
    *d = r[EDX];
}

static uint32_t fake_max(uint32_t ext) {
    fake.forbidden += ext != 0;
    return fake.max_leaf;
}

// This CPU, read before the macros below: xgetbv stays the real instruction, so the expected AVX state is the real one.
static int real_osxsave(void) {
    uint32_t a, b, c, d;
    __cpuid(1, a, b, c, d);
    return c >> 27 & 1;
}

static int real_avx_state(void) {
    uint32_t lo, hi;
    if (!real_osxsave()) return 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (lo & 6) == 6;
}

// A second copy of src/cpu_check.c, with other names and on the made-up cpuid; <cpuid.h> has an include guard, so the copy's own
// include of it does not bring the real macros back. The rest of this file tests the linked object. In a full build this test has the
// high -march, which the #error of src/cpu_check.c refuses. That is right for the object of the programs and does not matter for this copy.
#undef __SSE3__
#undef __AVX__
#undef __cpuid
#undef __cpuid_count
#define __cpuid(leaf, a, b, c, d) fake_cpuid(leaf, -1, &(a), &(b), &(c), &(d))
#define __cpuid_count(leaf, subleaf, a, b, c, d) fake_cpuid(leaf, subleaf, &(a), &(b), &(c), &(d))
#define __get_cpuid_max(ext, sig) fake_max(ext)
#define cpu_features copy_features
#define cpu_missing_message copy_missing_message
#define cpu_present copy_present
#define cpu_check copy_check
unsigned copy_features(const cpu_regs *r);
int copy_missing_message(char *out, size_t size, const char *program, unsigned needed, unsigned present);
unsigned copy_present(void);
void copy_check(const char *program, unsigned needed);
#include "cpu_check.c"
#undef cpu_features
#undef cpu_missing_message
#undef cpu_present
#undef cpu_check

// The made-up CPU `fake`, in which `want` are the features (the AVX state as if the system saved it).
static void reading(const char *what, const char *name, unsigned want) {
    if (!real_osxsave()) fake.leaf1[ECX] &= ~(1u << 27);  // else the reading would run xgetbv, which faults here
    if (!real_avx_state()) want &= ~(unsigned)CPU_AVX_STATE;
    fake.forbidden = 0;
    const unsigned got = copy_present();
    cases++;
    if (got == want && !fake.forbidden) return;
    failed++;
    printf("FAIL: reading, %s%s: features %#x, not %#x; forbidden reads: %d\n", what, name, got, want, fake.forbidden);
}

static void readings(void) {
    // the right place of each feature, as the CPU's manual has it
    const struct {
        const char *name;
        unsigned feature;
        uint32_t *reg;
        int bit;
    } place[] = {
        {"OSXSAVE", CPU_AVX_STATE, &fake.leaf1[ECX], 27},
        {"FMA", CPU_FMA, &fake.leaf1[ECX], 12},
        {"F16C", CPU_F16C, &fake.leaf1[ECX], 29},
        {"AVX2", CPU_AVX2, &fake.leaf7_0[EBX], 5},
        {"AVX-VNNI-INT8", CPU_AVXVNNIINT8, &fake.leaf7_1[EDX], 4},
        {"AVX-VNNI", CPU_AVXVNNI, &fake.leaf7_1[EAX], 4},
    };
    for (size_t i = 0; i < sizeof place / sizeof *place; i++) {
        memset(&fake, 0xff, sizeof fake);
        fake.max_leaf = 7;
        *place[i].reg &= ~(1u << place[i].bit);
        reading("every bit but that of ", place[i].name, ALL & ~place[i].feature);
        memset(&fake, 0, sizeof fake);
        fake.max_leaf = 7;
        fake.leaf7_0[EAX] = 1;
        *place[i].reg |= 1u << place[i].bit;
        reading("only the bit of ", place[i].name, place[i].feature);
    }
    memset(&fake, 0xff, sizeof fake);
    fake.max_leaf = 6;
    reading("the largest leaf is 6", "", CPU_AVX_STATE | CPU_FMA | CPU_F16C);
    memset(&fake, 0xff, sizeof fake);
    fake.max_leaf = 7;
    fake.leaf7_0[EAX] = 0;
    reading("leaf 7 has only subleaf 0", "", BASE);
}

int main(void) {
    // the bits as the CPU's manual numbers them, not the names of src/cpu_check.c
    const uint32_t osxsave = 1u << 27, fma = 1u << 12, f16c = 1u << 29, avx2 = 1u << 5, vnni = 1u << 4, avx_vnni = 1u << 4;
    const cpu_regs full = {.max_leaf = 7, .leaf1_ecx = osxsave | fma | f16c, .leaf7_eax = 1, .leaf7_ebx = avx2, .leaf7_1_eax = avx_vnni, .leaf7_1_edx = vnni, .xcr0 = 6};
    cpu_regs r;
    features("all present", full, ALL);
    r = (cpu_regs){.max_leaf = 0x24, .leaf1_ecx = ~0u, .leaf7_eax = 2, .leaf7_ebx = ~0u, .leaf7_1_eax = ~0u, .leaf7_1_edx = ~0u, .xcr0 = ~0u};
    features("every bit set", r, ALL);
    features("every bit clear", (cpu_regs){0}, 0);
    r = full; r.leaf1_ecx &= ~osxsave;
    features("OSXSAVE off, the XCR0 bits set", r, ALL & ~CPU_AVX_STATE);
    r = full; r.xcr0 = 2;
    features("XCR0 with bit 1 alone", r, ALL & ~CPU_AVX_STATE);
    r = full; r.xcr0 = 4;
    features("XCR0 with bit 2 alone", r, ALL & ~CPU_AVX_STATE);
    r = full; r.leaf7_ebx = ~avx2;
    features("no AVX2", r, ALL & ~CPU_AVX2);
    r = full; r.leaf1_ecx = ~fma;
    features("no FMA", r, ALL & ~CPU_FMA);
    r = full; r.leaf1_ecx = ~f16c;
    features("no F16C", r, ALL & ~CPU_F16C);
    r = full; r.leaf7_1_edx = ~vnni;
    features("no AVX-VNNI-INT8", r, ALL & ~CPU_AVXVNNIINT8);
    r = full; r.leaf7_1_eax = ~avx_vnni;
    features("no AVX-VNNI", r, ALL & ~CPU_AVXVNNI);
    r = full; r.max_leaf = 6;
    features("the largest leaf is 6", r, CPU_AVX_STATE | CPU_FMA | CPU_F16C);
    r = full; r.leaf7_eax = 0;
    features("leaf 7 has only subleaf 0", r, BASE);

    message("all present (int8)", ALL_INT8, ALL_INT8, "");
    message("no AVX state", ALL_INT8, ALL_INT8 & ~CPU_AVX_STATE, NEEDS "AVX registers saved by the operating system\n");
    message("no AVX2", ALL_INT8, ALL_INT8 & ~CPU_AVX2, NEEDS "AVX2\n");
    message("no FMA", ALL_INT8, ALL_INT8 & ~CPU_FMA, NEEDS "FMA\n");
    message("no F16C", ALL_INT8, ALL_INT8 & ~CPU_F16C, NEEDS "F16C\n");
    message("no AVX-VNNI-INT8", ALL_INT8, ALL_INT8 & ~CPU_AVXVNNIINT8, NEEDS "AVX-VNNI-INT8\n");
    message("two missing (int8)", ALL_INT8, ALL_INT8 & ~(CPU_AVX2 | CPU_AVXVNNIINT8), NEEDS "AVX2, AVX-VNNI-INT8\n");
    message("all missing (int8)", ALL_INT8, 0, NEEDS "AVX registers saved by the operating system, AVX2, FMA, F16C, AVX-VNNI-INT8\n");
    message("all present (vnni)", ALL_VNNI, ALL_VNNI, "");
    message("no AVX-VNNI", ALL_VNNI, ALL_VNNI & ~CPU_AVXVNNI, NEEDS_VNNI "AVX-VNNI\n");
    message("two missing (vnni)", ALL_VNNI, ALL_VNNI & ~(CPU_AVX2 | CPU_AVXVNNI), NEEDS_VNNI "AVX2, AVX-VNNI\n");
    message("all missing (vnni)", ALL_VNNI, 0, NEEDS_VNNI "AVX registers saved by the operating system, AVX2, FMA, F16C, AVX-VNNI\n");
    message("two needed", CPU_AVX2 | CPU_FMA, CPU_AVX2, "error: sluice needs a CPU with AVX2 and FMA; missing here: FMA\n");
    message("one needed", CPU_F16C, 0, "error: sluice needs a CPU with F16C; missing here: F16C\n");
    message("a missing feature that is not needed", CPU_AVX2, CPU_AVX2, "");
    for (unsigned present = 0; present <= ALL; present++) message("nothing needed", 0, present, "");

    readings();

#ifdef TEST_FULL_BUILD
#if defined(__AVXVNNIINT8__)
#define EXPECTED_NEEDED ALL_INT8
#elif defined(__AVXVNNI__)
#define EXPECTED_NEEDED ALL_VNNI
#else
#error "a full build must define __AVXVNNIINT8__ or __AVXVNNI__"
#endif
    cases += 2;
    if ((unsigned)CPU_NEEDED != EXPECTED_NEEDED) {
        failed++;
        printf("FAIL: a full build is compiled for %#x by the header, not %#x\n", (unsigned)CPU_NEEDED, (unsigned)EXPECTED_NEEDED);
    }
    const unsigned here = cpu_present();
    if ((here & EXPECTED_NEEDED) != EXPECTED_NEEDED) {
        failed++;
        printf("FAIL: this CPU has the features %#x, not %#x (a full build runs on such a CPU, or under the emulator)\n", here, (unsigned)EXPECTED_NEEDED);
    }
#endif
    printf("%s: %d of %d cases failed\n", failed ? "FAIL" : "ok", failed, cases);
    return failed != 0;
}
