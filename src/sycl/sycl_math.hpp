#pragma once
// Shared device-math, quantization, tiling, and address-space helpers for src/sycl/.
//
// Device math rules (CMakeLists.txt): division and sqrt are IEEE-exact (-fp-model=precise,
// -foffload-fp32-prec-div, -foffload-fp32-prec-sqrt). exp_poly is a bit-exact port of ggml's
// AVX2 polynomial (src/quant.c v_exp); exp_acc is sluice's GPU expf stand-in (within 1 ulp of
// glibc expf); exp_fast matches exp_acc bit-for-bit for normal results and falls back otherwise.
// sycl::native::exp and rsqrt are never used.
#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace sycl_math {

// ---- bit cast & rounding ---------------------------------------------------------------------------------------------------
inline float bits_f(uint32_t u) { return sycl::bit_cast<float>(u); }

// BF16 rounding matching the CPU's quant_input (ggml_compute_fp32_to_bf16).
inline float bf_round(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    const uint32_t h = (u & 0x7fffffffu) > 0x7f800000u ? (u >> 16) | 64u : (u + (0x7fffu + ((u >> 16) & 1u))) >> 16;
    return sycl::bit_cast<float>(h << 16);
}

// ---- exp & activation ports ------------------------------------------------------------------------------------------------
inline float exp_acc(float x) {
    if (x > 88.72283935546875f) return bits_f(0x7f800000u);
    if (x < -103.97207641601562f) return 0.0f;
    const float n = sycl::rint(x * 1.4426950408889634f);
    float r = sycl::fma(n, -0.693145751953125f, x);
    r = sycl::fma(n, -1.4286067653302226e-06f, r);
    float p = 1.9841270e-4f;
    p = sycl::fma(p, r, 1.3888889e-3f);
    p = sycl::fma(p, r, 8.3333333e-3f);
    p = sycl::fma(p, r, 4.1666667e-2f);
    p = sycl::fma(p, r, 1.6666667e-1f);
    p = sycl::fma(p, r, 0.5f);
    p = sycl::fma(p, r, 1.0f);
    p = sycl::fma(p, r, 1.0f);
    const int ni = static_cast<int>(n);
    return sycl::ldexp(sycl::ldexp(p, ni / 2), ni - ni / 2);
}

// Bit-identical to exp_acc where the result is a normal float (n >= -125: p is in [0.7, 1.5], so adding n to its exponent
// field is exact scaling); the rare rest falls back to exp_acc.
inline float exp_fast(float x) {
    if (!(x > -86.0f)) return exp_acc(x);
    const float n = sycl::rint(x * 1.4426950408889634f);
    float r = sycl::fma(n, -0.693145751953125f, x);
    r = sycl::fma(n, -1.4286067653302226e-06f, r);
    float p = 1.9841270e-4f;
    p = sycl::fma(p, r, 1.3888889e-3f);
    p = sycl::fma(p, r, 8.3333333e-3f);
    p = sycl::fma(p, r, 4.1666667e-2f);
    p = sycl::fma(p, r, 1.6666667e-1f);
    p = sycl::fma(p, r, 0.5f);
    p = sycl::fma(p, r, 1.0f);
    p = sycl::fma(p, r, 1.0f);
    return sycl::bit_cast<float>(sycl::bit_cast<int>(p) + (static_cast<int>(n) << 23));
}

inline float exp_poly(float x) {
    const float z = sycl::fma(x, bits_f(0x3fb8aa3bu), bits_f(0x4b400000u));
    const float n = z - bits_f(0x4b400000u);
    const float b = sycl::fma(-n, bits_f(0x35bfbe8eu), sycl::fma(-n, bits_f(0x3f317200u), x));
    const uint32_t e = sycl::bit_cast<uint32_t>(z) << 23;
    const float k = bits_f(e + 0x3f800000u);
    const float u = b * b;
    const float j = sycl::fma(sycl::fma(sycl::fma(bits_f(0x3c072010u), b, bits_f(0x3d2b9f17u)), u,
                                        sycl::fma(bits_f(0x3e2aaf33u), b, bits_f(0x3efffedbu))), u,
                              bits_f(0x3f7ffff6u) * b);
    if (!(sycl::fabs(n) > 126.0f)) return sycl::fma(j, k, k);
    const uint32_t g = n <= 0.0f ? 0x82000000u : 0u;
    const float s1 = bits_f(g + 0x7f000000u), s2 = bits_f(e - g);
    if (sycl::fabs(n) > 192.0f) return s1 * s1;
    return sycl::fma(s2, j, s2) * s1;
}

inline float silu_poly(float x) { return x / (1.0f + exp_poly(-x)); }
inline float sigmoid_acc(float x) { return 1.0f / (1.0f + exp_acc(-x)); }

// ---- compensated float sums ------------------------------------------------------------------------------------------------
struct FF { float hi, lo; };

template <bool COMP = true>
inline FF ff_add_f(FF a, float v) {
    const float s = a.hi + v;
    if constexpr (!COMP) return {s, 0.0f};
    const float bb = s - a.hi;
    return {s, a.lo + ((a.hi - (s - bb)) + (v - bb))};
}

template <bool COMP = true>
inline FF ff_merge(FF a, FF b) {
    const float s = a.hi + b.hi;
    if constexpr (!COMP) return {s, 0.0f};
    const float bb = s - a.hi;
    const float e = (a.hi - (s - bb)) + (b.hi - bb);
    const float t = e + (a.lo + b.lo);
    const float h = s + t;
    return {h, t - (h - s)};
}

inline float ff_val(FF a) { return a.hi + a.lo; }

template <bool COMP = true>
inline FF sg_sum(sycl::sub_group sg, FF a) {
    for (int m = 8; m >= 1; m >>= 1) {
        const FF b = {sycl::permute_group_by_xor(sg, a.hi, m), sycl::permute_group_by_xor(sg, a.lo, m)};
        a = ff_merge<COMP>(a, b);
    }
    return a;
}

// ---- quantization of 32 values held in a sub-group (as sk_quant_q8_0) -----------------------------------------------------
inline void quant32_sg(sycl::sub_group sg, uint32_t lane, float v0, float v1, int8_t *qb, float *d) {
    const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
    const float mul = amax != 0.0f ? 127.0f / amax : 0.0f;
    const float a0 = sycl::rint(v0 * mul), a1 = sycl::rint(v1 * mul);
    qb[lane] = static_cast<int8_t>(sycl::clamp(a0, -128.0f, 127.0f));
    qb[lane + 16] = static_cast<int8_t>(sycl::clamp(a1, -128.0f, 127.0f));
    if (lane == 0) *d = static_cast<float>(static_cast<sycl::half>(amax / 127.0f));
}

// ---- tiling & vectorized store helpers -------------------------------------------------------------------------------------
struct TileDesc { uint32_t group, m0, count; };

template <uint32_t TILE>
inline TileDesc tile_of(const uint32_t *tiles, uint32_t n, uint32_t g) {
    if (tiles) return {tiles[4 * g], tiles[4 * g + 1], tiles[4 * g + 2]};
    const uint32_t m0 = g * TILE;
    return {0, m0, n - m0 < TILE ? n - m0 : TILE};
}

template <class WI>
__attribute__((always_inline)) inline void store8(float *yp, WI &wa, uint32_t row_first, uint32_t n_rows) {
    if (row_first + 8 <= n_rows && (reinterpret_cast<uintptr_t>(yp) & 15u) == 0) {
        sycl::float8 v;
        for (int e = 0; e < 8; e++) v[e] = static_cast<float>(wa[e]);
        *reinterpret_cast<sycl::float8 *>(yp) = v;
    } else {
        for (int e = 0; e < 8; e++)
            if (row_first + e < n_rows) yp[e] = static_cast<float>(wa[e]);
    }
}

// ---- address-space casts & attention layout/split helpers ------------------------------------------------------------------
template <class T>
inline auto GP(const T *p) { return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p); }

template <class T>
inline auto LP(T *p) { return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p); }

constexpr size_t al(size_t b) { return (b + 63) / 64 * 64; }

inline int splits(int len, int nsmax) { return sycl::max(1, sycl::min(nsmax, len / 512)); }

template <int NSMAX_CAP>
inline int nsplit_max(int max_len) { return max_len / 512 < 1 ? 1 : (max_len / 512 > NSMAX_CAP ? NSMAX_CAP : max_len / 512); }

} // namespace sycl_math
