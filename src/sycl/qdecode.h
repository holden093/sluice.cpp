// Q4.12k-a: format-generic block decoders for the expert types. One call decodes one sub-block of 32 weights of one 256-weight block to int8 values plus the
// scales an int8 dpas kernel needs. Header only; usable in SYCL device code and in host C++ (no host-only calls, no exceptions, no dynamic memory, no recursion,
// fixed-size arrays; also valid C; the host test is compiled with -ffp-contract=off as a precaution. Contraction cannot change a bit of qd_value: d (fp16, 11 bits)
// x isc (<= 6 bits) x |q| (<= 6 bits) is exact in a float, so an FMA of the products with the min term rounds once, like the separate operations (icpx
// -fp-model=precise does contract it into an FMA; 5,120,000 values and the whole test are unchanged by it); the grid tables are passed in as pointers, so a device kernel gives it its own copy in device memory, a host test gives it src/tables.c).
//
// CONTRACT (every type; blk = the 256-weight block as stored in the GGUF file, s = the sub-block 0..7, weights 32*s .. 32*s+31 in row order):
//
//   qd_decode(type, blk, s, tables, &o)   fills qd_sub o:
//     o.q[i]      i = 0..31, int8, the integer weight (the grid value with its sign, or the 4-bit value, or 8 * (grid + delta) for IQ1_*)
//     o.isc[h]    h = 0..1: the integer scale of the weights 16*h .. 16*h + 15 (both halves are equal for Q4_K, IQ3_S, IQ3_XXS, IQ2_XXS, IQ1_S; they differ
//                 for IQ2_XS, IQ2_S, IQ1_M, whose scale covers 16 weights). 1 or more for every type except Q4_K, whose 6-bit scale can be 0 (0..63).
//     o.dscale    the block's float scale including the power of two the type's formula multiplies in (all exact in float)
//     o.imin      Q4_K only: the 6-bit integer min (0 for every other type)
//     o.dmin      Q4_K only: the block's float min scale (0 for every other type)
//
//   The decoded weight is, in float, with the SAME operations and rounding as ggml's dequantize_row_<type> (bit for bit; test_qdecode, qdecode_check):
//       w[i] = ((o.dscale * (float)o.isc[i >> 4]) * (float)o.q[i]) - (o.dmin * (float)o.imin)        (qd_value; the min term only matters for Q4_K, where
//                                                                                                     it is subtracted exactly as ggml does)
//   For the other types o.dmin = 0 and o.imin = 0, so the subtraction is of +0 and changes nothing (x - 0 = x exactly).
//
// THE DOT PRODUCT FORM (what an int8 dpas 8x16x32 kernel computes; activations a[i] int8 of one 32-activation sub-block, sa their float scale).
//   One dpas output element is the int32 sum of K = 32 products q[k] * a[k], added into ONE accumulator: it cannot tell the two 16-weight halves apart. The
//   float scale of half h is c_h = o.dscale * (float)o.isc[h] (exact in float). Folding c_h or isc[h] into the int8 weights does not fit int8 (IQ2_XS: 43 * 31 = 1333;
//   IQ1_M: 9 * 15 = 135), so qd_split16(type) tells which of two schemes a type needs:
//     equal halves (isc[0] == isc[1] always: Q4_K, IQ3_S, IQ3_XXS, IQ2_XXS, IQ1_S):    Q = dpas(q, a)                          ONE dpas per sub-block
//             sum_i w[i] a[i] sa = sa * ( c_0 * Q  -  (o.dmin * o.imin) * A )
//     a scale per 16 weights (IQ2_XS, IQ2_S, IQ1_M; isc[0] != isc[1] in most blocks):
//             Q_0 = dpas(q, a_lo), Q_1 = dpas(q, a_hi)                                                                          TWO dpas per sub-block
//             sum_i w[i] a[i] sa = sa * ( c_0 * Q_0 + c_1 * Q_1 )
//             a_lo = a with the weights 16..31 zeroed, a_hi = a with 0..15 zeroed (qd_dpas_sub): the SAME weight tile with two activation tiles (the masked tiles
//             are made once per activation tile, so every weight row shares them). Cost against the equal-halves types: twice the XMX work and two float
//             multiply-adds in the epilogue instead of one; the weights' decode, their loads and the activation preparation are the same. (The
//             alternative Q_1 = dpas(q, a) - Q_0 costs the same.) Q_0 and Q_1 are exact int32s (|Q_h| <= 16 * 127 * 128 < 2^24), so they convert to float exactly.
//   A = sum over all 32 of a[i] (int32; the "activation-sum trick" for Q4_K's min; the kernel gets it from the quantized activations' bsums, one per 16 or 32
//   values, or one extra accumulation; it costs nothing per weight row; only Q4_K has a min).
//   EXACTNESS. For the seven types without a min, the decoded float weight is exactly the real number c_h * q[i] (every product is exact in float), so the dot form
//   is, as a real number, EXACTLY the sum of ggml's float weights times the activations: the two differ only by the float rounding of the kernel's own sums. For
//   Q4_K the decoded float has one more rounding, the final subtraction d1*q - m1 (qd_value does the same as ggml); the dot form is the exact value of the format
//   and differs from the dot of ggml's floats by at most 2^-24 * sum |w[i] a[i]|. tests/qdecode_exact.h models the dpas accumulation (int32 sums of the masked
//   activations, then the float scale) in exact 128-bit arithmetic and tests both statements against ggml's floats (test_qdecode, qdecode_check).
//
// EXACTNESS, TYPE BY TYPE (why the integer scheme stays bit-exact after the float scale). ggml's value is db * grid * sign (db float). Grids and 4-bit
// values are small integers and the signs are exact, so q = +-grid is exact in int8. The scale db is d * (0.5 + n) * 0.25 and the like: (0.5f + n) is exact, and
// a multiplication by a power of two commutes with float rounding (no float denormals can occur: fp16 d >= 2^-24), so db = fl(dscale * (2n + 1)) with dscale
// = d * 2^-3 (exact). The types:
//   Q4_K     q = 0..15 (unsigned nibble, fits int8), isc = 6-bit scale, dscale = d, imin = 6-bit min, dmin = dmin (fp16). w = d1*q - m1, d1 = d*sc, m1 = dmin*m.
//   IQ3_S    grid values 1, 3, ..., 15 (odd), q = +-grid (sign bit per weight, 1 bit), isc = 2n + 1 (n = 4-bit scale), dscale = d. ggml: d * (1 + 2n).
//   IQ3_XXS  grid values 4, 12, 20, 28, 36, 44, 52, 62 (|q| <= 62), q = +-grid (7 stored sign bits per 8 weights, the eighth the parity: ksigns_iq2xs), isc = 2n + 1, dscale = d * 0.25.
//   IQ2_XXS  grid values 8, 25, 43 (|q| <= 43), q = +-grid (ksigns_iq2xs), isc = 2n + 1 (n from the top 4 bits of the sign word), dscale = d * 0.125.
//   IQ2_XS   same grid values, 9-bit grid index, 7-bit sign index, isc = 2n + 1 per 16 weights, dscale = d * 0.125.
//   IQ2_S    same grid values, 10-bit grid index, explicit sign bytes, isc = 2n + 1 per 16 weights, dscale = d * 0.125.
//   IQ1_S    grid values -1, 0, 1 and ggml adds delta = +-0.125 (one sign bit per 32 weights): the value g + delta is NOT an integer, so q = 8*g + (+-1)
//            (|q| <= 9), isc = 2n + 1 (3-bit n), dscale = d * 0.125 (the factor 1/8 moved into the scale: fl(dl * (g + delta)) = fl((dl/8) * (8g +- 1))).
//   IQ1_M    as IQ1_S with a delta sign bit per 8 weights and isc per 16 weights; the block has no d: its fp16 d is assembled from the top nibbles of the four
//            scale words. dscale = d * 0.125.
// Requirement on the block: d (and dmin) finite fp16 (a NaN or Inf d gives a NaN or Inf decode, as in ggml, but its bits are not pinned).
// The grids are as in ggml (src/tables.c, generated by tools/gen_tables.py); the 8-byte grid entries are read as uint64 and split with shifts, so the code
// does not depend on the host or device endianness.
#pragma once
#include <stdint.h>

#define QD_FN static inline
#define QD_BLOCK 256

// Type ids are ggml's.
enum { QD_Q4_K = 12, QD_IQ1_S = 19, QD_IQ2_XXS = 16, QD_IQ2_XS = 17, QD_IQ3_XXS = 18, QD_IQ3_S = 21, QD_IQ2_S = 22, QD_IQ1_M = 29, QD_MXFP4 = 39 };

typedef struct qd_sub {
    int8_t q[32];
    int16_t isc[2];
    int16_t imin;
    float dscale;
    float dmin;
} qd_sub;

// Grid tables (ggml's): grid entries are 8 bytes (IQ2_*, IQ1_*, uint64) or 4 bytes (IQ3_*, uint32); ksigns_iq2xs maps 7 stored sign bits to 8.
typedef struct qd_tables {
    const uint8_t *ksigns;    // 128
    const uint64_t *iq2xxs;   // 256
    const uint64_t *iq2xs;    // 512
    const uint64_t *iq2s;     // 1024
    const uint64_t *iq1s;     // 2048
    const uint32_t *iq3xxs;   // 256
    const uint32_t *iq3s;     // 512
} qd_tables;

// Bytes of one 256-weight block (ggml's block_<type> sizes).
QD_FN int qd_block_bytes(int type) {
    switch (type) {
        case QD_Q4_K: return 144;
        case QD_IQ3_S: return 110;
        case QD_IQ3_XXS: return 98;
        case QD_IQ2_S: return 82;
        case QD_IQ2_XS: return 74;
        case QD_IQ2_XXS: return 66;
        case QD_IQ1_M: return 56;
        case QD_IQ1_S: return 50;
        case QD_MXFP4: return 136;
        default: return 0;
    }
}

QD_FN uint32_t qd_rd16(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8); }
QD_FN uint32_t qd_rd32(const uint8_t *p) { return qd_rd16(p) | (qd_rd16(p + 2) << 16); }

// fp16 -> float, exact for every input (subnormals, Inf, NaN), no float hardware conversion needed.
QD_FN float qd_f16(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u, m = h & 1023u, u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 1024u)) { m <<= 1; sh++; }
            m &= 1023u;
            u = s | ((uint32_t)(113 - sh) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

// The decoded float weight i (0..31) of a sub-block: ggml's value, bit for bit.
QD_FN float qd_value(const qd_sub *o, int i) {
    const float sc = o->dscale * (float)o->isc[i >> 4];
    return sc * (float)o->q[i] - o->dmin * (float)o->imin;
}

// 8 bytes of a grid entry (byte j), and the signed byte.
QD_FN int qd_g8(uint64_t g, int j) { return (int)((g >> (8 * j)) & 255u); }
QD_FN int qd_g4(uint32_t g, int j) { return (int)((g >> (8 * j)) & 255u); }

QD_FN void qd_zero_min(qd_sub *o) { o->imin = 0; o->dmin = 0.0f; }

// Q4_K: block = d (2) dmin (2) scales (12) qs (128).
QD_FN void qd_decode_q4_k(const uint8_t *b, int s, const qd_tables *t, qd_sub *o) {
    (void)t;
    const uint8_t *sc = b + 4, *qs = b + 16;
    int d, m;
    if (s < 4) {
        d = sc[s] & 63;
        m = sc[s + 4] & 63;
    } else {
        d = (sc[s + 4] & 0xF) | ((sc[s - 4] >> 6) << 4);
        m = (sc[s + 4] >> 4) | ((sc[s] >> 6) << 4);
    }
    const int sh = 4 * (s & 1);
    for (int l = 0; l < 32; l++) o->q[l] = (int8_t)((qs[32 * (s >> 1) + l] >> sh) & 15);
    o->isc[0] = o->isc[1] = (int16_t)d;
    o->imin = (int16_t)m;
    o->dscale = qd_f16(qd_rd16(b));
    o->dmin = qd_f16(qd_rd16(b + 2));
}

// IQ3_S: d (2) qs (64) qh (8) signs (32) scales (4).
QD_FN void qd_decode_iq3_s(const uint8_t *b, int s, const qd_tables *t, qd_sub *o) {
    const uint8_t *qs = b + 2 + 8 * s, *qh = b + 66, *sg = b + 74 + 4 * s, *sc = b + 106;
    const int n = (sc[s >> 1] >> (4 * (s & 1))) & 15;
    for (int l = 0; l < 4; l++) {
        const uint32_t g1 = t->iq3s[qs[2 * l] | (((int)qh[s] << (8 - 2 * l)) & 256)];
        const uint32_t g2 = t->iq3s[qs[2 * l + 1] | (((int)qh[s] << (7 - 2 * l)) & 256)];
        for (int j = 0; j < 4; j++) {
            const int v1 = qd_g4(g1, j), v2 = qd_g4(g2, j);
            o->q[8 * l + j] = (int8_t)((sg[l] >> j) & 1 ? -v1 : v1);
            o->q[8 * l + 4 + j] = (int8_t)((sg[l] >> (j + 4)) & 1 ? -v2 : v2);
        }
    }
    o->isc[0] = o->isc[1] = (int16_t)(1 + 2 * n);
    o->dscale = qd_f16(qd_rd16(b));
    qd_zero_min(o);
}

// IQ3_XXS: d (2) qs (96: 64 grid indices, then 8 words of 4 x 7 sign bits and a 4-bit scale).
QD_FN void qd_decode_iq3_xxs(const uint8_t *b, int s, const qd_tables *t, qd_sub *o) {
    const uint8_t *qs = b + 2 + 8 * s;
    const uint32_t aux = qd_rd32(b + 2 + 64 + 4 * s);
    for (int l = 0; l < 4; l++) {
        const int sg = t->ksigns[(aux >> (7 * l)) & 127u];
        const uint32_t g1 = t->iq3xxs[qs[2 * l]], g2 = t->iq3xxs[qs[2 * l + 1]];
        for (int j = 0; j < 4; j++) {
            const int v1 = qd_g4(g1, j), v2 = qd_g4(g2, j);
            o->q[8 * l + j] = (int8_t)((sg >> j) & 1 ? -v1 : v1);
            o->q[8 * l + 4 + j] = (int8_t)((sg >> (j + 4)) & 1 ? -v2 : v2);
        }
    }
    o->isc[0] = o->isc[1] = (int16_t)(2 * (int)(aux >> 28) + 1);
    o->dscale = qd_f16(qd_rd16(b)) * 0.25f;
    qd_zero_min(o);
}

// One group of 8 weights of an IQ2 type: grid entry g, sign byte sg.
QD_FN void qd_iq2_group(uint64_t g, int sg, int8_t *q) {
    for (int j = 0; j < 8; j++) {
        const int v = qd_g8(g, j);
        q[j] = (int8_t)((sg >> j) & 1 ? -v : v);
    }
}

// IQ2_XXS: d (2) qs (32 words of 16 bits: per sub-block 4 grid indices (bytes), then 4 x 7 sign bits and a 4-bit scale).
QD_FN void qd_decode_iq2_xxs(const uint8_t *b, int s, const qd_tables *t, qd_sub *o) {
    const uint8_t *p = b + 2 + 8 * s;
    const uint32_t a0 = qd_rd32(p), a1 = qd_rd32(p + 4);
    for (int l = 0; l < 4; l++) qd_iq2_group(t->iq2xxs[(a0 >> (8 * l)) & 255u], t->ksigns[(a1 >> (7 * l)) & 127u], o->q + 8 * l);
    o->isc[0] = o->isc[1] = (int16_t)(2 * (int)(a1 >> 28) + 1);
    o->dscale = qd_f16(qd_rd16(b)) * 0.125f;
    qd_zero_min(o);
}

// IQ2_XS: d (2) qs (32 words: 9-bit grid index, 7-bit sign index) scales (8: two nibbles).
QD_FN void qd_decode_iq2_xs(const uint8_t *b, int s, const qd_tables *t, qd_sub *o) {
    for (int l = 0; l < 4; l++) {
        const uint32_t v = qd_rd16(b + 2 + 2 * (4 * s + l));
        qd_iq2_group(t->iq2xs[v & 511u], t->ksigns[v >> 9], o->q + 8 * l);
    }
    const int sc = b[66 + s];
    o->isc[0] = (int16_t)(2 * (sc & 15) + 1);
    o->isc[1] = (int16_t)(2 * (sc >> 4) + 1);
    o->dscale = qd_f16(qd_rd16(b)) * 0.125f;
    qd_zero_min(o);
}

// IQ2_S: d (2) qs (32 grid index low bytes) signs (32 bytes) qh (8) scales (8).
QD_FN void qd_decode_iq2_s(const uint8_t *b, int s, const qd_tables *t, qd_sub *o) {
    const uint8_t *qs = b + 2 + 4 * s, *sg = b + 34 + 4 * s, *qh = b + 66;
    for (int l = 0; l < 4; l++) qd_iq2_group(t->iq2s[qs[l] | (((int)qh[s] << (8 - 2 * l)) & 0x300)], sg[l], o->q + 8 * l);
    const int sc = b[74 + s];
    o->isc[0] = (int16_t)(2 * (sc & 15) + 1);
    o->isc[1] = (int16_t)(2 * (sc >> 4) + 1);
    o->dscale = qd_f16(qd_rd16(b)) * 0.125f;
    qd_zero_min(o);
}

// 8 weights of an IQ1 type: grid entry g (signed bytes -1, 0, 1), delta sign neg: q = 8*g +- 1.
QD_FN void qd_iq1_group(uint64_t g, int neg, int8_t *q) {
    for (int j = 0; j < 8; j++) {
        const int v = (int)(int8_t)(uint8_t)qd_g8(g, j);
        q[j] = (int8_t)(8 * v + (neg ? -1 : 1));
    }
}

// IQ1_S: d (2) qs (32) qh (8 words: 3 index high bits per 8 weights, a 3-bit scale, the delta sign).
QD_FN void qd_decode_iq1_s(const uint8_t *b, int s, const qd_tables *t, qd_sub *o) {
    const uint8_t *qs = b + 2 + 4 * s;
    const uint32_t qh = qd_rd16(b + 34 + 2 * s);
    for (int l = 0; l < 4; l++) qd_iq1_group(t->iq1s[qs[l] | (((qh >> (3 * l)) & 7u) << 8)], (qh & 0x8000u) != 0, o->q + 8 * l);
    o->isc[0] = o->isc[1] = (int16_t)(2 * (int)((qh >> 12) & 7u) + 1);
    o->dscale = qd_f16(qd_rd16(b)) * 0.125f;
    qd_zero_min(o);
}

// IQ1_M: qs (32) qh (16) scales (8 = 4 words: four 3-bit scales each, and in the top nibbles the fp16 d).
QD_FN void qd_decode_iq1_m(const uint8_t *b, int s, const qd_tables *t, qd_sub *o) {
    const uint8_t *qs = b + 4 * s, *qh = b + 32 + 2 * s, *sc8 = b + 48;
    const uint32_t w0 = qd_rd16(sc8), w1 = qd_rd16(sc8 + 2), w2 = qd_rd16(sc8 + 4), w3 = qd_rd16(sc8 + 6);
    const uint32_t dh = (w0 >> 12) | ((w1 >> 8) & 0x00f0u) | ((w2 >> 4) & 0x0f00u) | (w3 & 0xf000u);
    const uint32_t sw = qd_rd16(sc8 + 2 * (s >> 1));
    const uint32_t i0 = qs[0] | (((uint32_t)qh[0] << 8) & 0x700u), i1 = qs[1] | (((uint32_t)qh[0] << 4) & 0x700u);
    const uint32_t i2 = qs[2] | (((uint32_t)qh[1] << 8) & 0x700u), i3 = qs[3] | (((uint32_t)qh[1] << 4) & 0x700u);
    qd_iq1_group(t->iq1s[i0], (qh[0] & 0x08) != 0, o->q);
    qd_iq1_group(t->iq1s[i1], (qh[0] & 0x80) != 0, o->q + 8);
    qd_iq1_group(t->iq1s[i2], (qh[1] & 0x08) != 0, o->q + 16);
    qd_iq1_group(t->iq1s[i3], (qh[1] & 0x80) != 0, o->q + 24);
    o->isc[0] = (int16_t)(2 * (int)((sw >> (6 * (s & 1))) & 7u) + 1);
    o->isc[1] = (int16_t)(2 * (int)((sw >> (6 * (s & 1) + 3)) & 7u) + 1);
    o->dscale = qd_f16(dh) * 0.125f;
    qd_zero_min(o);
}

// E8M0 scale divided by 2 (bit-identical to ggml_e8m0_to_fp32_half; E2M1 integer LUT values are doubled).
QD_FN float qd_e8m0_half(uint8_t x) {
    const uint32_t bits = x < 2 ? (0x00200000u << x) : ((uint32_t)(x - 1u) << 23);
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

// E2M1 nibble -> doubled signed value {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}.
// Inline 32-bit nibble LUT (no device-global constant array, avoiding global_base injection across kernels.cpp).
QD_FN int8_t qd_mxfp4_val(uint32_t n) {
    const int32_t v = (int32_t)((0xc8643210u >> ((n & 7u) * 4u)) & 0xfu);
    return (int8_t)((n & 8u) ? -v : v);
}

// MXFP4: 8 consecutive 17-byte blocks (e (1) + qs[16] split-half nibbles) per 256-weight super-block.
QD_FN void qd_decode_mxfp4(const uint8_t *b, int s, const qd_tables *t, qd_sub *o) {
    (void)t;
    const uint8_t *mb = b + 17 * s;
    for (int j = 0; j < 16; j++) {
        o->q[j] = qd_mxfp4_val(mb[1 + j] & 0x0fu);
        o->q[j + 16] = qd_mxfp4_val(mb[1 + j] >> 4);
    }
    o->isc[0] = o->isc[1] = 1;
    o->dscale = qd_e8m0_half(mb[0]);
    qd_zero_min(o);
}

QD_FN void qd_decode(int type, const uint8_t *b, int s, const qd_tables *t, qd_sub *o) {
    switch (type) {
        case QD_Q4_K: qd_decode_q4_k(b, s, t, o); break;
        case QD_IQ3_S: qd_decode_iq3_s(b, s, t, o); break;
        case QD_IQ3_XXS: qd_decode_iq3_xxs(b, s, t, o); break;
        case QD_IQ2_XXS: qd_decode_iq2_xxs(b, s, t, o); break;
        case QD_IQ2_XS: qd_decode_iq2_xs(b, s, t, o); break;
        case QD_IQ2_S: qd_decode_iq2_s(b, s, t, o); break;
        case QD_IQ1_S: qd_decode_iq1_s(b, s, t, o); break;
        case QD_IQ1_M: qd_decode_iq1_m(b, s, t, o); break;
        case QD_MXFP4: qd_decode_mxfp4(b, s, t, o); break;
        default: for (int i = 0; i < 32; i++) o->q[i] = 0; o->isc[0] = o->isc[1] = 1; o->imin = 0; o->dscale = o->dmin = 0.0f; break;
    }
}

// The bytes of v negated (two's complement) where the bit of `bits` (0..15, bit j for byte j) is set. m holds 0xFF in the chosen bytes; the addition of 1 is done on the low 7 bits of each
// byte, with the top bit restored by xor, so no byte carries into the next.
QD_FN uint32_t qd_neg_bytes(uint32_t v, uint32_t bits) {
    const uint32_t one = (bits * 0x00204081u) & 0x01010101u, m = one * 0xFFu, a = v ^ m;
    return ((a & 0x7f7f7f7fu) + one) ^ (a & 0x80808080u);
}

// Q4.12k-b2-b: the 32 weights of one sub-block of IQ2_S, IQ2_XS and IQ2_XXS as 8 words (4 int8 a word, in order) and the sub-block's scales, without the int8 array of qd_decode: the grid entry of
// 8 weights is two words already, and its signs are applied 4 bytes at a time. Returns 0 (and writes nothing) for another type. Bit for bit qd_decode's values (test_qdecode).
QD_FN int qd_decode_words_iq2(int type, const uint8_t *b, int s, const qd_tables *t, uint32_t *w, int16_t *isc, float *dscale) {
    uint64_t g[4];
    uint32_t sg[4];
    if (type == QD_IQ2_S) {
        const uint8_t *qs = b + 2 + 4 * s, *signs = b + 34 + 4 * s;
        const uint32_t qh = b[66 + s], sc = b[74 + s];
        for (int l = 0; l < 4; l++) {
            g[l] = t->iq2s[qs[l] | ((qh << (8 - 2 * l)) & 0x300u)];
            sg[l] = signs[l];
        }
        isc[0] = (int16_t)(2 * (sc & 15u) + 1);
        isc[1] = (int16_t)(2 * (sc >> 4) + 1);
    } else if (type == QD_IQ2_XS) {
        const uint32_t sc = b[66 + s];
        for (int l = 0; l < 4; l++) {
            const uint32_t v = qd_rd16(b + 2 + 2 * (4 * s + l));
            g[l] = t->iq2xs[v & 511u];
            sg[l] = t->ksigns[v >> 9];
        }
        isc[0] = (int16_t)(2 * (sc & 15u) + 1);
        isc[1] = (int16_t)(2 * (sc >> 4) + 1);
    } else if (type == QD_IQ2_XXS) {
        const uint8_t *p = b + 2 + 8 * s;
        const uint32_t a0 = qd_rd32(p), a1 = qd_rd32(p + 4);
        for (int l = 0; l < 4; l++) {
            g[l] = t->iq2xxs[(a0 >> (8 * l)) & 255u];
            sg[l] = t->ksigns[(a1 >> (7 * l)) & 127u];
        }
        isc[0] = isc[1] = (int16_t)(2 * (int)(a1 >> 28) + 1);
    } else {
        return 0;
    }
    for (int l = 0; l < 4; l++) {
        w[2 * l] = qd_neg_bytes((uint32_t)g[l], sg[l] & 15u);
        w[2 * l + 1] = qd_neg_bytes((uint32_t)(g[l] >> 32), sg[l] >> 4);
    }
    *dscale = qd_f16(qd_rd16(b)) * 0.125f;
    return 1;
}

// 1 for the types whose scale covers 16 weights (the halves of a sub-block can differ): they need two dpas per sub-block (see THE DOT PRODUCT FORM).
QD_FN int qd_split16(int type) { return type == QD_IQ2_XS || type == QD_IQ2_S || type == QD_IQ1_M; }

// Host model of one int8 dpas output element: the int32 sum of the 32 products q[k] * a[k] (the accumulation order does not matter in integers; |sum| <= 32 * 128 * 127).
QD_FN int32_t qd_dpas32(const int8_t *q, const int8_t *a) {
    int32_t acc = 0;
    for (int k = 0; k < 32; k++) acc += (int32_t)q[k] * (int32_t)a[k];
    return acc;
}

// The integer part of the dot form of one sub-block: Q[0], Q[1] such that sum_i w[i] a[i] = c_0 * Q[0] + c_1 * Q[1] - (dmin * imin) * A, c_h = dscale * isc[h].
// qd_split16 types: Q[0] = dpas(q, a_lo), Q[1] = dpas(q, a_hi) (two dpas); the others: Q[0] = dpas(q, a), Q[1] = 0 and c_1 is not used (one dpas), c_0 = c_1.
QD_FN void qd_dpas_sub(int type, const qd_sub *o, const int8_t *a, int32_t *Q) {
    if (qd_split16(type)) {
        for (int h = 0; h < 2; h++) {
            int8_t am[32];
            for (int i = 0; i < 32; i++) am[i] = (i >> 4) == h ? a[i] : (int8_t)0;
            Q[h] = qd_dpas32(o->q, am);
        }
    } else {
        Q[0] = qd_dpas32(o->q, a);
        Q[1] = 0;
    }
}

// The dot form in double (host reference for the tests; never in device code): sum_i w[i] a[i] from the dpas sums and the scales, the min through the activation sum.
QD_FN double qd_dot32_ref(int type, const qd_sub *o, const int8_t *a) {
    int32_t Q[2];
    int asum = 0;
    qd_dpas_sub(type, o, a, Q);
    for (int i = 0; i < 32; i++) asum += a[i];
    return (double)(o->dscale * (float)o->isc[0]) * Q[0] + (double)(o->dscale * (float)o->isc[1]) * Q[1] - (double)(o->dmin * (float)o->imin) * asum;
}
