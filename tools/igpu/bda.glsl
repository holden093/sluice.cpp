// Shared declarations of the GPU-only trial shaders (tools/igpu_gpu.c). Every buffer is
// reached through a 64-bit device address, so weights, cache slots and activations can sit
// in any imported allocation.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_8bit_storage : require

layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer Bytes { uint8_t b[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Floats { float f[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Uints { uint u[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Addrs { uint64_t a[]; };

float f16_at(Bytes p, uint o) { return unpackHalf2x16(uint(p.b[o]) | (uint(p.b[o + 1]) << 8)).x; }
