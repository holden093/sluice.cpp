// The check at the start of sluice, sluice-server and sluice-agent: does this CPU have what the program was compiled for?
// docs/dev/build.md, "The CPU check at the start".
#ifndef SLUICE_CPU_CHECK_H
#define SLUICE_CPU_CHECK_H

#include <stddef.h>
#include <stdint.h>

enum {
    CPU_AVX_STATE = 1,    // the operating system saves the AVX registers
    CPU_AVX2 = 2,
    CPU_FMA = 4,
    CPU_F16C = 8,
    CPU_AVXVNNIINT8 = 16,
    CPU_AVXVNNI = 32
};

// What the file that includes this header is compiled for, from the compiler's own macros: all five in a full build
// (AVX-VNNI-INT8 when compiled for it, else AVX-VNNI when compiled for that), none in a core-only build, which sets no -march.
enum {
    CPU_NEEDED = 0
#ifdef __AVX__
        | CPU_AVX_STATE
#endif
#ifdef __AVX2__
        | CPU_AVX2
#endif
#ifdef __FMA__
        | CPU_FMA
#endif
#ifdef __F16C__
        | CPU_F16C
#endif
#if defined(__AVXVNNIINT8__)
        | CPU_AVXVNNIINT8
#elif defined(__AVXVNNI__)
        | CPU_AVXVNNI
#endif
};

#define CPU_CHECK_STATUS 7  // the exit status when something is missing

// The raw values of CPUID and of the register XCR0. A leaf that the CPU does not have, and XCR0 without OSXSAVE, are 0.
typedef struct {
    uint32_t max_leaf;    // the largest basic leaf
    uint32_t leaf1_ecx;
    uint32_t leaf7_eax;   // subleaf 0: the largest subleaf of leaf 7
    uint32_t leaf7_ebx;   // subleaf 0
    uint32_t leaf7_1_eax; // subleaf 1 (bit 4: AVX-VNNI)
    uint32_t leaf7_1_edx; // subleaf 1 (bit 4: AVX-VNNI-INT8)
    uint32_t xcr0;        // the low half
} cpu_regs;

unsigned cpu_features(const cpu_regs *r);

// The line for the user (with its newline) in `out`; returns its length, or 0 and an empty text when nothing is missing.
int cpu_missing_message(char *out, size_t size, const char *program, unsigned needed, unsigned present);

unsigned cpu_present(void);  // the features of this CPU

// The first statement of main: cpu_check("sluice", CPU_NEEDED). Returns when nothing is missing, else writes the line to the
// error output and ends the program with CPU_CHECK_STATUS.
void cpu_check(const char *program, unsigned needed);

#endif
