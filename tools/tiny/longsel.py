#!/usr/bin/env python3
"""LP-B0: the oracle's indexer selections of the tiny Qwen4 at long sequences (up to 50x its sparse limit of 35 cells), with the block scores behind them.

usage: longsel.py OUT GGUF [LEN:SEED ...]     (the private venv of docs/dev/testing.md "Qwen4 tiny"; LLAMA_GGUF_PY set as for q4tiny.py oracle)
Per case `L<len>s<seed>` it writes, in OUT: `.ids` (the token ids, one per line: the input of `sluice --tokens`), `.sel` (the picked blocks of every sparse (layer, position),
the format of SLUICE_TEST_DUMP_IDX), and `.scores.L<layer>.npy`: float32 [T, n_blocks], the score of every block for every query token EXACTLY as Qwen's indexer
computes it (relu(q . k) summed over the heads / sqrt(dim), float32, before the visibility mask; row t is valid for blocks b < (t + 1) // 4).
The model is the one of `q4tiny.py oracle --experts-from GGUF` (BF16 inputs, experts of that file dequantized, Q8_K activations)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4tiny as Q  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as M  # noqa: E402

out, gguf = sys.argv[1], sys.argv[2]
cases = [tuple(int(v) for v in a.split(":")) for a in sys.argv[3:]] or [(64, 1), (128, 1), (256, 1), (512, 1), (1024, 1), (1750, 1)]
os.makedirs(out, exist_ok=True)

cfg = Q.tiny_config()
model, g = Q.build_model(cfg)
mtp = Q.build_mtp(cfg, g)
Q.install_bf16_inputs(model, mtp)
types_ = Q.load_experts_from_gguf(model, mtp, gguf)
Q.install_expert_quant(model, mtp, "q8_0" if types_ == ["Q8_0"] else "q8_k")

raw = {}
_orig = M.select_compression_indices
_layer = [0]


def capture(scores, *a, **kw):
    raw[_layer[0]] = scores.detach()[0].float().clone()
    return _orig(scores, *a, **kw)


M.select_compression_indices = capture
for il, layer in enumerate(model.model.layers):
    if hasattr(layer, "self_attn"):
        layer.self_attn.indexer.register_forward_pre_hook(lambda mod, args, kwargs, il=il: _layer.__setitem__(0, il), with_kwargs=True)

for n, seed in cases:
    name = "L%ds%d" % (n, seed)
    ids = Q.make_sequence(n, Q.SEED + 1000 * seed + n)
    raw.clear()
    logits, hk, _ = Q.run_trunk(model, ids)
    with open(os.path.join(out, name + ".ids"), "w") as f:
        f.write("\n".join(str(i) for i in ids) + "\n")
    import struct
    with open(os.path.join(out, name + ".sel"), "wb") as f:
        for il, t, blocks in Q.indexer_picks(hk, n):
            f.write(struct.pack("<3i", il, t, len(blocks)) + struct.pack("<%di" % len(blocks), *blocks))
    for il, sc in sorted(raw.items()):
        np.save(os.path.join(out, "%s.scores.L%d.npy" % (name, il)), sc.numpy().astype(np.float32))
    print(name, "T", n, "layers", sorted(raw), "scores", tuple(raw[min(raw)].shape), flush=True)
