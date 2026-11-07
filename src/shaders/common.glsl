// Shared by the engine's GPU shaders (src/gpu.c). Every buffer is reached through a 64-bit
// device address, so weights, cache slots, KV and activations can live in any imported
// allocation. Math follows src/model.c and src/quant.c: see the notes in each shader.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require

layout(buffer_reference, std430, buffer_reference_align = 1) buffer Bytes { uint8_t b[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer Shorts { uint16_t s[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Floats { float f[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Uints { uint u[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Addrs { uint64_t a[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Vec4s { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Uvec4s { uvec4 v[]; };

float half_of(uint v) { return unpackHalf2x16(v & 0xffffu).x; }
int s8(uint v) { return int(v << 24) >> 24; } // low byte, signed

// Round to nearest even, as _cvtss_sh and _mm256_cvtps_ph do. packHalf2x16 leaves the
// rounding to the implementation.
uint f16_rte(float f) {
    const uint x = floatBitsToUint(f);
    const uint sign = (x >> 16) & 0x8000u;
    const uint ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return sign | (ax > 0x7f800000u ? 0x7e00u : 0x7c00u);
    if (ax >= 0x477ff000u) return sign | 0x7c00u;
    if (ax < 0x38800000u) return sign | uint(roundEven(abs(f) * 16777216.0)); // subnormal
    uint h = (((ax >> 23) - 112u) << 10) | ((ax >> 13) & 0x3ffu);
    const uint rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0)) h++;
    return sign | h;
}

// a / b, corrected by one step so it matches IEEE division in nearly all cases. Plain
// division in Vulkan may be 2.5 ulp off.
float div_rn(float a, float b) {
    precise float q = a / b;
    precise float r = fma(-q, b, a);
    return q + r / b;
}

// a / b rounded exactly as IEEE float division, for quantization scales, where one ulp
// changes the result. Integer long division of the mantissas, rounded to nearest even by
// hand, so it depends on neither the GPU's division nor its fma. Normal operands and
// results only, which is all quantization divides; anything else falls back to a / b.
float div_exact(float a, float b) {
    const uint ua = floatBitsToUint(a), ub = floatBitsToUint(b);
    const int ea = int((ua >> 23) & 255u), eb = int((ub >> 23) & 255u);
    if (ea == 0 || ea == 255 || eb == 0 || eb == 255) return a / b;
    const uint64_t ma = uint64_t((ua & 0x7fffffu) | 0x800000u), mb = uint64_t((ub & 0x7fffffu) | 0x800000u);
    const uint64_t num = ma << 40;
    const uint64_t q = num / mb;
    const bool sticky = num - q * mb != 0ul;
    // ma / mb is in (1/2, 2), so q is in (2^39, 2^41).
    int e = ea - eb + 127;
    uint shift = 17u;
    if (q < (1ul << 40)) {
        shift = 16u;
        e -= 1;
    }
    uint64_t mant = q >> shift;
    const uint64_t rest = q & ((1ul << shift) - 1ul), half_ulp = 1ul << (shift - 1u);
    if (rest > half_ulp || (rest == half_ulp && (sticky || (mant & 1ul) != 0ul))) mant++;
    if (mant == (1ul << 24)) {
        mant >>= 1;
        e++;
    }
    if (e <= 0 || e >= 255) return a / b;
    return uintBitsToFloat(((ua ^ ub) & 0x80000000u) | (uint(e) << 23) | uint(mant & 0x7ffffful));
}

float sqrt_rn(float x) {
    precise float s = sqrt(x);
    precise float r = fma(-s, s, x);
    return s + div_rn(r, 2.0 * s);
}

// ggml's AVX2 exp polynomial, as v_exp in src/quant.c, lane for lane. Used where the engine
// uses it: vec_silu and vec_softmax.
float exp_poly(float x) {
    precise float z = fma(x, uintBitsToFloat(0x3fb8aa3bu), uintBitsToFloat(0x4b400000u));
    precise float n = z - uintBitsToFloat(0x4b400000u);
    precise float b = fma(-n, uintBitsToFloat(0x35bfbe8eu), fma(-n, uintBitsToFloat(0x3f317200u), x));
    const uint e = floatBitsToUint(z) << 23;
    const float k = uintBitsToFloat(e + floatBitsToUint(1.0));
    precise float u = b * b;
    precise float j = fma(fma(fma(uintBitsToFloat(0x3c072010u), b, uintBitsToFloat(0x3d2b9f17u)), u,
                              fma(uintBitsToFloat(0x3e2aaf33u), b, uintBitsToFloat(0x3efffedbu))),
                          u, uintBitsToFloat(0x3f7ffff6u) * b);
    if (!(abs(n) > 126.0)) {
        precise float r = fma(j, k, k);
        return r;
    }
    const uint g = n <= 0.0 ? 0x82000000u : 0u;
    const float s1 = uintBitsToFloat(g + 0x7f000000u);
    const float s2 = uintBitsToFloat(e - g);
    if (abs(n) > 192.0) return s1 * s1;
    precise float r = fma(s2, j, s2) * s1;
    return r;
}

// Close to libm expf, within about one ulp. Used where the engine uses expf: the attention
// softmax, sigmoid, softplus and the DeltaNet decay.
float exp_acc(float x) {
    if (x > 88.72283935546875) return uintBitsToFloat(0x7f800000u);
    if (x < -103.97207641601562) return 0.0;
    precise float n = roundEven(x * 1.4426950408889634);
    precise float r = fma(n, -0.693145751953125, x);
    r = fma(n, -1.4286067653302226e-06, r);
    precise float p = 1.9841270e-4;
    p = fma(p, r, 1.3888889e-3);
    p = fma(p, r, 8.3333333e-3);
    p = fma(p, r, 4.1666667e-2);
    p = fma(p, r, 1.6666667e-1);
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);
    const int ni = int(n);
    // Two steps keep 2^ni in range when ni is near either end.
    return ldexp(ldexp(p, ni / 2), ni - ni / 2);
}

float silu_poly(float x) { return div_rn(x, 1.0 + exp_poly(-x)); }
float sigmoid_acc(float x) { return div_rn(1.0, 1.0 + exp_acc(-x)); }
