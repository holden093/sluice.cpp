// Attention scan of attn_full in src/model.c, split into stages so that one scan spreads
// over many groups. Group z is a scan: token t0 + z / kv_heads and KV head z % kv_heads,
// whose 8 query heads scan cells 0 .. pos0 + t of the KV together. Each scan has scan_floats
// of scratch at scr + z * scan_floats:
//   s [max_kv][8]   scores, then their exp
//   cmax, csum [R][8]  per 256 cells
//   top [16]        max for each query head, then 1 / sum
//   part [R][8][dim]   mix partials per 256 cells
// max_kv is the longest scan of the dispatch, and R = ceil(max_kv / 256).
layout(push_constant) uniform P {
    uint64_t kv_k, kv_v, q, scr, out_;
    uint n_ctx, pos0, t0, heads, kv_heads, dim, scan_floats, max_kv, op;
} p;

#define CELLS 256

uint scan_t() { return p.t0 + gl_WorkGroupID.z / p.kv_heads; }
uint scan_kh() { return gl_WorkGroupID.z % p.kv_heads; }
uint scan_n() { return p.pos0 + scan_t() + 1; }
uint groups_of(uint n) { return (n + CELLS - 1) / CELLS; }
uint64_t scratch() { return p.scr + uint64_t(gl_WorkGroupID.z) * uint64_t(p.scan_floats) * 4; }
uint off_cmax() { return p.max_kv * 8; }
uint off_csum() { return off_cmax() + groups_of(p.max_kv) * 8; }
uint off_top() { return off_csum() + groups_of(p.max_kv) * 8; }
uint off_part() { return off_top() + 16; }
// First query head of the scan, in [t][heads][dim] rows of q and out.
uint head_row() { return scan_t() * p.heads + scan_kh() * 8; }
