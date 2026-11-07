// Shared layout of the attention scan shaders. Offsets are in elements of the
// binding they index. See tools/igpu_attn.c for the buffers.
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

layout(std430, set = 0, binding = 0) readonly buffer KvVec { f16vec4 kv4[]; };
layout(std430, set = 0, binding = 1) readonly buffer KvOne { float16_t kv1[]; };
layout(std430, set = 0, binding = 2) buffer Scratch { float f[]; };

layout(push_constant) uniform Push {
    uint kv;     // keys for score, in kv4. Values of this KV head for mix, in kv1
    uint q;      // queries [8][dim]
    uint s;      // scores [n_kv][8]
    uint in_;    // reduce input
    uint out_;   // reduce or mix output
    uint top;    // max [8] for softmax, or sum [8] for mix
    uint n_kv;   // cells
    uint dim;    // head_dim
    uint scale;  // float bits of 1 / sqrt(dim)
    uint count;  // reduce: elements per group. mix: cells per chunk
    uint n_ctx;  // mix: cells per slice in the KV
    uint op;     // reduce: 0 max, 1 sum
    uint total;  // reduce: elements in all
    uint stride; // reduce: floats between one element and the next
};
