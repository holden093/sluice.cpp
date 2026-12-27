#!/usr/bin/env python3
"""Generate a deterministic tiny synthetic NemoChonk GGUF pair (trunk + companion MTP)
plus token lists, imatrix corpus, and llama-quantize type-mix files.

Pure Python 3 stdlib only (no numpy or torch required).
Usage: python3 tools/tiny/make_nc_tiny.py OUT_DIR
"""
import array
import json
import math
import os
import random
import struct
import sys

SEED = 20261227
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

# GGUF metadata value types
V_UINT32 = 4
V_INT32 = 5
V_FLOAT32 = 6
V_BOOL = 7
V_STRING = 8
V_ARRAY = 9

# GGML tensor types
T_F32 = 0
T_BF16 = 30

# Tiny NemoChonk dimensions
N_VOCAB = 512
N_EMBD = 512
N_LAYER = 5
N_STREAM = 3
N_HEAD = 16
HEAD_DIM = 256
SSM_CONV = 4
SSM_STATE = 128
SSM_GROUP = 4
SSM_V_HEAD = 64
SSM_INNER = SSM_GROUP * SSM_V_HEAD  # 256
SSM_R = 3
IDX_HEADS = 4
IDX_DIM = 128
IDX_TOP_K = 16
RMS_EPS = 1e-5
LN_EPS = 1e-6
MOE_LATENT = 768
N_EXPERT = 32
N_EXPERT_USED = 10
N_EXPERT_SHARED = 1
EXP_WEIGHT_SCALE = 3.16
N_FF_DENSE = 1024
N_FF_EXP = 512
N_CTX = 4096

# Trunk block schedule: M-, M, *E, ME, *E; companion MTP block 5: *E
TRUNK_BLOCKS = ["M-", "M", "*E", "ME", "*E"]
MTP_BLOCK = "*E"


def f32_to_bf16_u16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    exp = (u >> 23) & 0xFF
    if exp == 0xFF:
        if u & 0x7FFFFF:
            return ((u >> 16) | 0x0040) & 0xFFFF
        return (u >> 16) & 0xFFFF
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16) & 0xFFFF


def align_up(n: int, a: int = GGUF_ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv(key: str, vtype: int, val) -> bytes:
    out = bytearray(pack_str(key))
    out += struct.pack("<I", vtype)
    if vtype == V_UINT32:
        out += struct.pack("<I", val)
    elif vtype == V_INT32:
        out += struct.pack("<i", val)
    elif vtype == V_FLOAT32:
        out += struct.pack("<f", val)
    elif vtype == V_BOOL:
        out += struct.pack("<B", 1 if val else 0)
    elif vtype == V_STRING:
        out += pack_str(val)
    elif vtype == V_ARRAY:
        etype, items = val
        out += struct.pack("<IQ", etype, len(items))
        if etype == V_UINT32:
            out += struct.pack(f"<{len(items)}I", *items)
        elif etype == V_INT32:
            out += struct.pack(f"<{len(items)}i", *items)
        elif etype == V_FLOAT32:
            out += struct.pack(f"<{len(items)}f", *items)
        elif etype == V_STRING:
            for s in items:
                out += pack_str(s)
        else:
            raise ValueError(f"unsupported array elem type {etype}")
    else:
        raise ValueError(f"unsupported kv type {vtype}")
    return bytes(out)


class WeightPool:
    """Fast deterministic pool of Gaussian BF16 weights keyed by std."""

    def __init__(self, seed: int, pool_len: int = 1 << 18):
        self.rng = random.Random(seed)
        self.pool_len = pool_len
        self._pools = {}

    def _get_pool(self, std: float):
        key = round(std, 8)
        if key not in self._pools:
            arr = array.array("H", [0]) * self.pool_len
            gauss = self.rng.gauss
            for i in range(self.pool_len):
                arr[i] = f32_to_bf16_u16(gauss(0.0, std))
            pos = arr.tobytes()
            # Sign-flipped copy (flip bit 15 on BF16) for extra variety
            neg = array.array("H", [v ^ 0x8000 for v in arr]).tobytes()
            self._pools[key] = (pos, neg)
        return self._pools[key]

    def bf16_bytes(self, n: int, std: float) -> bytes:
        pos, neg = self._get_pool(std)
        pl = self.pool_len
        out = bytearray()
        rem = n
        while rem > 0:
            chunk = min(rem, pl // 2)
            off = self.rng.randrange(0, pl - chunk)
            src = neg if (self.rng.getrandbits(1)) else pos
            out += src[off * 2 : (off + chunk) * 2]
            rem -= chunk
        return bytes(out)


def f32_vec(rng: random.Random, n: int, mean: float = 0.0, std: float = 1.0) -> bytes:
    return struct.pack(f"<{n}f", *[rng.gauss(mean, std) for _ in range(n)])


def f32_list(vals) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def write_gguf(path: str, kvs: list, tensors: list):
    """Write a GGUF v3 file. tensors: list of (name, dims_tuple, ggml_type, raw_bytes)."""
    header = bytearray(GGUF_MAGIC)
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    for k, vt, v in kvs:
        header += pack_kv(k, vt, v)

    offsets = []
    cur = 0
    for name, dims, ttype, data in tensors:
        n_elem = 1
        for d in dims:
            n_elem *= d
        esize = 4 if ttype == T_F32 else 2
        assert len(data) == n_elem * esize, f"{name}: got {len(data)} bytes, expected {n_elem * esize}"
        offsets.append(cur)
        cur = align_up(cur + len(data), GGUF_ALIGN)

    for (name, dims, ttype, _), off in zip(tensors, offsets):
        header += pack_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", ttype, off)

    pad = align_up(len(header), GGUF_ALIGN) - len(header)
    header += b"\x00" * pad

    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header)
        written = 0
        for (_, _, _, data), off in zip(tensors, offsets):
            if off > written:
                f.write(b"\x00" * (off - written))
                written = off
            f.write(data)
            written += len(data)
        if cur > written:
            f.write(b"\x00" * (cur - written))
    os.replace(tmp, path)


def build_vocab_kvs():
    tokens = ["<unk>", "<s>", "</s>"]
    ttypes = [3, 3, 3]
    for i in range(3, 32):
        tokens.append(f"<ctrl_{i}>")
        ttypes.append(3)
    for c in range(32, 127):
        tokens.append(chr(c))
        ttypes.append(1)
    for i in range(127, N_VOCAB):
        tokens.append(f"t{i}")
        ttypes.append(1)
    assert len(tokens) == N_VOCAB
    return [
        ("tokenizer.ggml.model", V_STRING, "gpt2"),
        ("tokenizer.ggml.pre", V_STRING, "tekken-num3"),
        ("tokenizer.ggml.tokens", V_ARRAY, (V_STRING, tokens)),
        ("tokenizer.ggml.token_type", V_ARRAY, (V_INT32, ttypes)),
        ("tokenizer.ggml.merges", V_ARRAY, (V_STRING, [])),
        ("tokenizer.ggml.bos_token_id", V_UINT32, 1),
        ("tokenizer.ggml.eos_token_id", V_UINT32, 2),
        ("tokenizer.ggml.add_bos_token", V_BOOL, True),
        ("tokenizer.ggml.add_eos_token", V_BOOL, False),
    ]


def build_common_kvs(blocks: list, has_mtp: bool):
    n_head_kv = [0 if "M" in b else 1 for b in blocks]
    n_ff = [N_FF_DENSE if "-" in b else 0 for b in blocks]
    n_ff_exp = [N_FF_EXP if "E" in b else 0 for b in blocks]
    kvs = [
        ("general.architecture", V_STRING, "nemochonk"),
        ("general.name", V_STRING, "nc-tiny-mtp" if has_mtp else "nc-tiny"),
        ("general.file_type", V_UINT32, 32),  # MOSTLY_BF16
        ("nemochonk.context_length", V_UINT32, N_CTX),
        ("nemochonk.embedding_length", V_UINT32, N_EMBD),
        ("nemochonk.block_count", V_UINT32, len(blocks)),
        ("nemochonk.attention.head_count", V_UINT32, N_HEAD),
        ("nemochonk.attention.head_count_kv", V_ARRAY, (V_UINT32, n_head_kv)),
        ("nemochonk.attention.key_length", V_UINT32, HEAD_DIM),
        ("nemochonk.attention.value_length", V_UINT32, HEAD_DIM),
        ("nemochonk.feed_forward_length", V_ARRAY, (V_UINT32, n_ff)),
        ("nemochonk.expert_feed_forward_length", V_ARRAY, (V_UINT32, n_ff_exp)),
        ("nemochonk.expert_count", V_UINT32, N_EXPERT),
        ("nemochonk.expert_used_count", V_UINT32, N_EXPERT_USED),
        ("nemochonk.expert_shared_count", V_UINT32, N_EXPERT_SHARED),
        ("nemochonk.expert_weights_scale", V_FLOAT32, EXP_WEIGHT_SCALE),
        ("nemochonk.expert_weights_norm", V_BOOL, True),
        ("nemochonk.expert_gating_func", V_UINT32, 2),  # SIGMOID
        ("nemochonk.router_bias_space", V_STRING, "score"),
        ("nemochonk.moe_latent_size", V_UINT32, MOE_LATENT),
        ("nemochonk.hyper_connection.count", V_UINT32, N_STREAM),
        ("nemochonk.attention.layer_norm_rms_epsilon", V_FLOAT32, RMS_EPS),
        ("nemochonk.attention.layer_norm_epsilon", V_FLOAT32, LN_EPS),
        ("nemochonk.attention.indexer.head_count", V_UINT32, IDX_HEADS),
        ("nemochonk.attention.indexer.key_length", V_UINT32, IDX_DIM),
        ("nemochonk.attention.indexer.top_k", V_UINT32, IDX_TOP_K),
        ("nemochonk.ssm.conv_kernel", V_UINT32, SSM_CONV),
        ("nemochonk.ssm.inner_size", V_UINT32, SSM_INNER),
        ("nemochonk.ssm.state_size", V_UINT32, SSM_STATE),
        ("nemochonk.ssm.time_step_rank", V_UINT32, SSM_GROUP),
        ("nemochonk.ssm.group_count", V_UINT32, SSM_GROUP),
    ]
    if has_mtp:
        kvs.append(("nemochonk.nextn_predict_layers", V_UINT32, 1))
    kvs.extend(build_vocab_kvs())
    return kvs


def add_mqa_dsa(tensors: list, il: int, rng: random.Random, pool: WeightPool):
    p = f"blk.{il}."
    q_std = 1.0 / math.sqrt(N_EMBD)
    tensors.append((p + "attn_q.weight", (N_EMBD, HEAD_DIM * N_HEAD), T_BF16, pool.bf16_bytes(N_EMBD * HEAD_DIM * N_HEAD, q_std)))
    tensors.append((p + "attn_k.weight", (N_EMBD, HEAD_DIM), T_BF16, pool.bf16_bytes(N_EMBD * HEAD_DIM, q_std)))
    tensors.append((p + "attn_v.weight", (N_EMBD, HEAD_DIM), T_BF16, pool.bf16_bytes(N_EMBD * HEAD_DIM, q_std)))
    tensors.append((p + "attn_output.weight", (HEAD_DIM * N_HEAD, N_EMBD), T_BF16, pool.bf16_bytes(HEAD_DIM * N_HEAD * N_EMBD, 1.0 / math.sqrt(HEAD_DIM * N_HEAD))))

    tensors.append((p + "indexer.q_norm.weight", (N_EMBD,), T_F32, f32_vec(rng, N_EMBD, 1.0, 0.1)))
    tensors.append((p + "indexer.q_norm.bias", (N_EMBD,), T_F32, f32_vec(rng, N_EMBD, 0.0, 0.1)))
    tensors.append((p + "indexer.k_norm.weight", (IDX_DIM,), T_F32, f32_vec(rng, IDX_DIM, 1.0, 0.1)))
    tensors.append((p + "indexer.k_norm.bias", (IDX_DIM,), T_F32, f32_vec(rng, IDX_DIM, 0.0, 0.1)))
    tensors.append((p + "indexer.attn_q_b.weight", (N_EMBD, IDX_DIM * IDX_HEADS), T_BF16, pool.bf16_bytes(N_EMBD * IDX_DIM * IDX_HEADS, q_std)))
    tensors.append((p + "indexer.attn_k.weight", (N_EMBD, IDX_DIM), T_BF16, pool.bf16_bytes(N_EMBD * IDX_DIM, q_std)))
    tensors.append((p + "indexer.proj.weight", (N_EMBD, IDX_HEADS), T_F32, f32_vec(rng, N_EMBD * IDX_HEADS, 0.0, q_std)))


def add_moe(tensors: list, il: int, rng: random.Random, pool: WeightPool, draft: bool):
    p = f"blk.{il}."
    if not draft:
        # positive sigmoid-like stream read weights
        tensors.append((p + "hc_moe_read.weight", (N_STREAM,), T_F32, f32_list([0.35 + rng.uniform(-0.15, 0.15) for _ in range(N_STREAM)])))
    tensors.append((p + "ffn_pre_exp_norm.weight", (N_EMBD,), T_F32, f32_vec(rng, N_EMBD, 1.0, 0.1)))
    tensors.append((p + "ffn_gate_inp.weight", (N_EMBD, N_EXPERT), T_F32, f32_vec(rng, N_EMBD * N_EXPERT, 0.0, 2.0 / math.sqrt(N_EMBD))))
    tensors.append((p + "exp_probs_b.bias", (N_EXPERT,), T_F32, f32_vec(rng, N_EXPERT, 0.0, 0.25)))
    tensors.append((p + "ffn_latent_down.weight", (N_EMBD, MOE_LATENT), T_BF16, pool.bf16_bytes(N_EMBD * MOE_LATENT, 1.0 / math.sqrt(N_EMBD))))
    tensors.append((p + "ffn_latent_up.weight", (MOE_LATENT, N_EMBD), T_BF16, pool.bf16_bytes(MOE_LATENT * N_EMBD, 1.0 / math.sqrt(MOE_LATENT))))
    tensors.append((p + "ffn_routed_norm.weight", (MOE_LATENT,), T_F32, f32_vec(rng, MOE_LATENT, 1.0, 0.1)))
    # Routed experts: keep modest scale so non-gated relu_sqr stays well below tanh clamp saturation
    tensors.append((p + "ffn_up_exps.weight", (MOE_LATENT, N_FF_EXP, N_EXPERT), T_BF16, pool.bf16_bytes(MOE_LATENT * N_FF_EXP * N_EXPERT, 0.8 / math.sqrt(MOE_LATENT))))
    tensors.append((p + "ffn_down_exps.weight", (N_FF_EXP, MOE_LATENT, N_EXPERT), T_BF16, pool.bf16_bytes(N_FF_EXP * MOE_LATENT * N_EXPERT, 0.6 / math.sqrt(N_FF_EXP))))
    tensors.append((p + "ffn_up_shexp.weight", (N_EMBD, N_FF_EXP), T_BF16, pool.bf16_bytes(N_EMBD * N_FF_EXP, 0.8 / math.sqrt(N_EMBD))))
    tensors.append((p + "ffn_down_shexp.weight", (N_FF_EXP, N_EMBD), T_BF16, pool.bf16_bytes(N_FF_EXP * N_EMBD, 0.6 / math.sqrt(N_FF_EXP))))


def make_mix_matrix(il: int, is_ffn: bool, rng: random.Random) -> bytes:
    # ggml tensor shape [3, 3] (ne0=3 in-dim, ne1=3 out-dim), stored row-major over ne0 per ne1 row
    if il == 4:
        if not is_ffn:
            mat = [
                0.92, 0.07, 0.04,
                -0.03, 0.95, 0.06,
                -0.05, -0.02, 0.93,
            ]
        else:
            mat = [
                0.91, -0.04, 0.05,
                0.08, 0.94, -0.03,
                0.02, 0.07, 0.96,
            ]
    else:
        d0 = 0.90 + rng.uniform(0.0, 0.09)
        d1 = 0.90 + rng.uniform(0.0, 0.09)
        d2 = 0.90 + rng.uniform(0.0, 0.09)
        mat = [
            d0, 0.0, 0.0,
            0.0, d1, 0.0,
            0.0, 0.0, d2,
        ]
    return f32_list(mat)


def main():
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} OUT_DIR", file=sys.stderr)
        sys.exit(2)
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)

    rng = random.Random(SEED)
    pool = WeightPool(SEED + 1)

    # Shared token_embd and output bytes between trunk and companion MTP
    tok_embd_bytes = pool.bf16_bytes(N_EMBD * N_VOCAB, 0.8)
    output_bytes = pool.bf16_bytes(N_EMBD * N_VOCAB, 0.4)

    # --- Trunk GGUF ---
    trunk = [
        ("token_embd.weight", (N_EMBD, N_VOCAB), T_BF16, tok_embd_bytes),
        ("output.weight", (N_EMBD, N_VOCAB), T_BF16, output_bytes),
        ("output_norm.weight", (N_EMBD,), T_F32, f32_vec(rng, N_EMBD, 1.0, 0.1)),
        ("hc_head_read.weight", (N_STREAM,), T_F32, f32_list([0.45, 0.30, 0.25])),
    ]
    for il, block in enumerate(TRUNK_BLOCKS):
        p = f"blk.{il}."
        trunk.append((p + "attn_norm.weight", (N_EMBD,), T_F32, f32_vec(rng, N_EMBD, 1.0, 0.1)))
        trunk.append((p + "hc_attn_read.weight", (N_STREAM,), T_F32, f32_list([0.30 + rng.uniform(-0.12, 0.12) for _ in range(N_STREAM)])))
        trunk.append((p + "hc_attn_write.weight", (N_STREAM,), T_F32, f32_list([0.50 + rng.uniform(-0.20, 0.20) for _ in range(N_STREAM)])))
        trunk.append((p + "hc_attn_mix.weight", (N_STREAM, N_STREAM), T_F32, make_mix_matrix(il, False, rng)))

        if "M" in block:
            h = SSM_GROUP
            d = SSM_STATE * h   # 512
            v = SSM_INNER       # 256
            r = SSM_R           # 3
            k = SSM_CONV        # 4
            s_in = 1.0 / math.sqrt(N_EMBD)
            trunk.append((p + "attn_q.weight", (N_EMBD, d), T_BF16, pool.bf16_bytes(N_EMBD * d, s_in)))
            trunk.append((p + "attn_k.weight", (N_EMBD, d * r), T_BF16, pool.bf16_bytes(N_EMBD * d * r, s_in)))
            trunk.append((p + "attn_v.weight", (N_EMBD, v * r), T_BF16, pool.bf16_bytes(N_EMBD * v * r, s_in)))
            trunk.append((p + "attn_output.weight", (v, N_EMBD), T_BF16, pool.bf16_bytes(v * N_EMBD, 1.0 / math.sqrt(v))))
            trunk.append((p + "attn_gate.weight", (N_EMBD, v), T_BF16, pool.bf16_bytes(N_EMBD * v, s_in)))
            trunk.append((p + "ssm_conv1d.weight", (k, d + r * (d + v)), T_F32, f32_vec(rng, k * (d + r * (d + v)), 0.0, 0.3)))
            trunk.append((p + "ssm_alpha.weight", (N_EMBD, h), T_F32, f32_vec(rng, N_EMBD * h, 0.0, s_in)))
            trunk.append((p + "ssm_beta.weight", (N_EMBD, h * r), T_F32, f32_vec(rng, N_EMBD * h * r, 0.0, s_in)))
            # Negative decay multiplier: -exp(U(-2, 1))
            ssm_a = [-math.exp(rng.uniform(-2.0, 1.0)) for _ in range(h)]
            trunk.append((p + "ssm_a.weight", (h,), T_F32, f32_list(ssm_a)))
            trunk.append((p + "ssm_dt.bias", (h,), T_F32, f32_list([rng.gauss(0.0, 0.5) for _ in range(h)])))
            trunk.append((p + "ssm_norm.weight", (v,), T_F32, f32_vec(rng, v, 1.0, 0.1)))
        else:
            add_mqa_dsa(trunk, il, rng, pool)

        if "-" in block or "E" in block:
            trunk.append((p + "ffn_norm.weight", (N_EMBD,), T_F32, f32_vec(rng, N_EMBD, 1.0, 0.1)))
            trunk.append((p + "hc_ffn_read.weight", (N_STREAM,), T_F32, f32_list([0.30 + rng.uniform(-0.12, 0.12) for _ in range(N_STREAM)])))
            trunk.append((p + "hc_ffn_write.weight", (N_STREAM,), T_F32, f32_list([0.50 + rng.uniform(-0.20, 0.20) for _ in range(N_STREAM)])))
            trunk.append((p + "hc_ffn_mix.weight", (N_STREAM, N_STREAM), T_F32, make_mix_matrix(il, True, rng)))
            if "-" in block:
                trunk.append((p + "ffn_up.weight", (N_EMBD, N_FF_DENSE), T_BF16, pool.bf16_bytes(N_EMBD * N_FF_DENSE, 0.8 / math.sqrt(N_EMBD))))
                trunk.append((p + "ffn_down.weight", (N_FF_DENSE, N_EMBD), T_BF16, pool.bf16_bytes(N_FF_DENSE * N_EMBD, 0.6 / math.sqrt(N_FF_DENSE))))
            else:
                add_moe(trunk, il, rng, pool, draft=False)

    trunk_path = os.path.join(out_dir, "nc_tiny-bf16.gguf")
    write_gguf(trunk_path, build_common_kvs(TRUNK_BLOCKS, has_mtp=False), trunk)

    # --- Companion MTP GGUF (1 block at blk.5) ---
    mtp_blocks = TRUNK_BLOCKS + [MTP_BLOCK]
    il_mtp = len(TRUNK_BLOCKS)
    pm = f"blk.{il_mtp}."
    mtp = [
        ("token_embd.weight", (N_EMBD, N_VOCAB), T_BF16, tok_embd_bytes),
        ("output.weight", (N_EMBD, N_VOCAB), T_BF16, output_bytes),
        (pm + "nextn.eh_proj.weight", (2 * N_EMBD, N_EMBD), T_BF16, pool.bf16_bytes(2 * N_EMBD * N_EMBD, 1.0 / math.sqrt(2 * N_EMBD))),
        (pm + "nextn.enorm.weight", (N_EMBD,), T_F32, f32_vec(rng, N_EMBD, 1.0, 0.1)),
        (pm + "nextn.hnorm.weight", (N_EMBD,), T_F32, f32_vec(rng, N_EMBD, 1.0, 0.1)),
        (pm + "nextn.shared_head_norm.weight", (N_EMBD,), T_F32, f32_vec(rng, N_EMBD, 1.0, 0.1)),
        (pm + "attn_norm.weight", (N_EMBD,), T_F32, f32_vec(rng, N_EMBD, 1.0, 0.1)),
    ]
    add_mqa_dsa(mtp, il_mtp, rng, pool)
    mtp.append((pm + "ffn_norm.weight", (N_EMBD,), T_F32, f32_vec(rng, N_EMBD, 1.0, 0.1)))
    add_moe(mtp, il_mtp, rng, pool, draft=True)

    mtp_path = os.path.join(out_dir, "nc_tiny-mtp-bf16.gguf")
    write_gguf(mtp_path, build_common_kvs(mtp_blocks, has_mtp=True), mtp)

    # --- Token lists ---
    tok_rng = random.Random(SEED + 99)
    short_ids = [1] + [tok_rng.randrange(32, 127) for _ in range(11)]
    sparse_ids = [1] + [tok_rng.randrange(32, 127) for _ in range(39)]
    with open(os.path.join(out_dir, "tokens_short.txt"), "w") as f:
        f.write(" ".join(str(x) for x in short_ids) + "\n")
    with open(os.path.join(out_dir, "tokens_sparse.txt"), "w") as f:
        f.write(" ".join(str(x) for x in sparse_ids) + "\n")

    # --- imatrix corpus (~12 KB printable ASCII) ---
    base_line = (
        "The quick brown fox jumps over the lazy dog while evaluating sparse attention "
        "and gated delta-net recurrences with 3-stream residuals and latent MoE routing. 0123456789\n"
    )
    with open(os.path.join(out_dir, "imatrix_corpus.txt"), "w") as f:
        f.write(base_line * 80)

    # --- Quantization type-mix files ---
    iq_mix = [
        r"blk\.0\.ffn_up\.weight=iq3_s",
        r"blk\.0\.ffn_down\.weight=iq4_xs",
        r"blk\.2\.ffn_up_exps\.weight=iq3_s",
        r"blk\.2\.ffn_down_exps\.weight=iq3_xxs",
        r"blk\.3\.ffn_up_exps\.weight=iq2_s",
        r"blk\.3\.ffn_down_exps\.weight=iq2_xs",
        r"blk\.4\.ffn_up_exps\.weight=iq2_xxs",
        r"blk\.4\.ffn_down_exps\.weight=iq1_s",
        r"blk\.2\.ffn_up_shexp\.weight=iq1_m",
        r"blk\.3\.ffn_up_shexp\.weight=q4_k",
        r"blk\.4\.ffn_up_shexp\.weight=q8_0",
        r"blk\.0\.attn_k\.weight=iq3_xxs",
        r"blk\.2\.attn_q\.weight=iq2_s",
        r"blk\.3\.ffn_latent_down\.weight=iq2_xs",
        r"blk\.4\.ffn_latent_up\.weight=iq3_s",
        r"token_embd\.weight=q8_0",
        r"output\.weight=q8_0",
    ]
    with open(os.path.join(out_dir, "nc_tiny_iq_mix.txt"), "w") as f:
        f.write("\n".join(iq_mix) + "\n")

    mtp_mix = [
        r"blk\.5\.ffn_(up|down)_exps\.weight=mxfp4",
        r"blk\.5\.(attn_q|attn_k|attn_v|attn_output|ffn_latent_down|ffn_latent_up|ffn_up_shexp|ffn_down_shexp|nextn\.eh_proj)\.weight=q8_0",
        r"(token_embd|output)\.weight=q8_0",
    ]
    with open(os.path.join(out_dir, "nc_tiny_mtp_mix.txt"), "w") as f:
        f.write("\n".join(mtp_mix) + "\n")

    meta = {
        "n_vocab": N_VOCAB,
        "n_embd": N_EMBD,
        "n_layer": N_LAYER,
        "n_stream": N_STREAM,
        "blocks": TRUNK_BLOCKS,
        "mtp_block": il_mtp,
        "n_head": N_HEAD,
        "head_dim": HEAD_DIM,
        "ssm_group": SSM_GROUP,
        "ssm_state": SSM_STATE,
        "ssm_v_head": SSM_V_HEAD,
        "ssm_conv": SSM_CONV,
        "idx_heads": IDX_HEADS,
        "idx_dim": IDX_DIM,
        "idx_top_k": IDX_TOP_K,
        "moe_latent": MOE_LATENT,
        "n_expert": N_EXPERT,
        "n_expert_used": N_EXPERT_USED,
        "n_ff_dense": N_FF_DENSE,
        "n_ff_exp": N_FF_EXP,
        "short_len": len(short_ids),
        "sparse_len": len(sparse_ids),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print(
        f"wrote {trunk_path} ({os.path.getsize(trunk_path) / (1<<20):.1f} MiB) "
        f"and {mtp_path} ({os.path.getsize(mtp_path) / (1<<20):.1f} MiB)"
    )


if __name__ == "__main__":
    main()
