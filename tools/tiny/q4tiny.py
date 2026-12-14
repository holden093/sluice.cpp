#!/usr/bin/env python3
"""Qwen4 tiny (Q4T): a miniature Qwen4-35B-A3B with random weights and an independent PyTorch oracle.

The architecture is the real one (Qwen4MoeTextModel of transformers, the code Qwen's checkpoint is loaded with); only the sizes are small and the weights random with
a fixed seed. This script (run with the private venv, see docs/dev/testing.md "Qwen4 tiny") does three things:

  weights  OUT    writes the HF-format checkpoint directory (config.json, model.safetensors with the real tensor names, a tiny tokenizer) that
                  llama.cpp's convert_hf_to_gguf.py (conversion/qwen4exp.py) turns into a GGUF file; every weight is rounded to BF16 values, so BF16 and F32
                  GGUF files hold exactly the oracle's values;
  oracle   OUT    runs the float32 CPU oracle (Qwen4MoeTextModel plus an MTP head written from llama.cpp's graph_mtp, because transformers has none) on the
                  fixed token sequences and writes, per case, the files tools/ref_compare.cpp and tests read (see CASES and write_case);
  stats    OUT    prints routing and gate statistics of the oracle's runs.

Everything is deterministic: SEED fixes the weights, the token sequences come from a seeded generator."""
import argparse
import hashlib
import json
import math
import os
import struct
import sys

import numpy as np
import torch

SEED = 20261211
ROUTER_K = 3.0
ATTN_NORM_W = 1.0  # the zero-centred q_norm / k_norm weights of the attention layers are drawn around this: with 0 the attention is nearly uniform (logit standard deviation 1) and
# a 1% error of its scale moves nothing the tests can see; with 1 it is peaked (docs/dev/testing.md, Qwen4 tiny)

# ---- the tiny configuration (the real one: docs/roadmap/epic-evidence/Q4/tiny/numbers.md lists every constraint) -----------------------------------------------
V = 1024
E = 512
HC = 4
N_LAYER = 8
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "<think>", "</think>", "<tool_call>",
            "</tool_call>", "<tool_response>", "</tool_response>", "<|fim_prefix|>"]
EOS = V - len(SPECIALS)  # <|endoftext|>
IMAGE = EOS + 5

CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "image_token_id": IMAGE,
    "language_model_only": True,
    "model_type": "qwen4_moe",
    "text_config": {
        "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": EOS, "dtype": "bfloat16", "eos_token_id": EOS, "full_attention_interval": 4,
        "hc_count": HC, "hc_lowrank": 64, "head_dim": 256, "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": E,
        "indexer_budget": 32, "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4,
        "initializer_range": 0.02,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"],
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_value_head_dim": 128,
        "make_ngram_vocab_size_divisible_by": 512, "mamba_ssm_dtype": "float32", "max_position_embeddings": 4096, "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 256,
        "mtp": {"hybrid": True, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": None, "num_hidden_layers": 1, "rope_theta": 10000},
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False, "ngram_size": 3, "ngram_vocab_size_base": 211,
        "num_attention_heads": 8, "num_experts": 16, "num_experts_per_tok": 8, "num_hidden_layers": N_LAYER, "num_key_value_heads": 1,
        "output_gate_type": "sigmoid", "output_router_logits": False, "pad_token_id": None, "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4,
        "ple_embed_dim": 512, "ple_layer_ids": [2], "rms_norm_eps": 1e-6,
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000, "rope_type": "default"},
        "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 256, "split_ngram_parts": 8, "tie_word_embeddings": False, "use_cache": True,
        "vocab_size": V,
    },
    "tie_word_embeddings": False,
    "transformers_version": "5.27.1",
}
IDX_BLOCKS = CONFIG["text_config"]["indexer_budget"] // CONFIG["text_config"]["indexer_compress_ratio"]  # 8
FIRST_SPARSE_POSITION = (IDX_BLOCKS + 1) * CONFIG["text_config"]["indexer_compress_ratio"] - 1  # 0-based: the first token that has more than 8 complete blocks before it is the 36th, at position 35

# The oracle cases: name, prompt length, generated (teacher-forced) tokens, ubatch.
# short: below the sparse limit; just_past: the sparse limit plus a few tokens; x8: about 8 times; x20: about 20 times.
CASES = [("s24", 24, 8, 512), ("p44", 44, 32, 512), ("x8", 280, 32, 128), ("x20", 700, 32, 512)]


def weight_std(name, shape):
    """The standard deviation of a random 2-D weight by role: unit-scale outputs for dense matrices; decisive routing (logit std ROUTER_K); hyper-connection gates that
    leave 0.5 (their pre-sigmoid values would be ~0 with a plain scale) so that the gates and the injections vary between 0.1 and 0.9."""
    fan_in = shape[-1]
    if name.endswith("mlp.gate.weight"):
        return ROUTER_K / math.sqrt(fan_in)
    if name.endswith("shared_expert_gate.weight"):
        return 1.0 / math.sqrt(fan_in)
    if name.endswith("input_mix_weight_down.weight"):
        return 4.0 / math.sqrt(fan_in)
    if name.endswith("input_mix_weight_up.weight"):
        return 2.4 / math.sqrt(fan_in)
    if name.endswith("block_inject_weight.weight"):
        return 4.0 / math.sqrt(fan_in)
    return 1.0 / math.sqrt(fan_in)


def bf16(t):
    return t.to(torch.bfloat16).to(torch.float32)


def tiny_config():
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    tc = dict(CONFIG["text_config"])
    mtp = tc.pop("mtp")
    cfg = Qwen4MoeTextConfig(**tc, mtp=mtp)
    cfg._attn_implementation = "eager"
    return cfg


def build_model(cfg):
    """The model with the seeded random weights, every weight rounded to a BF16 value."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    g = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    model = M.Qwen4MoeForCausalLM(cfg).float().eval()

    def normal(shape, std):
        return torch.randn(shape, generator=g) * std

    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("embed_tokens.weight"):
                p.copy_(normal(p.shape, 1.0))
            elif name == "lm_head.weight":
                p.copy_(normal(p.shape, 0.4))
            elif name.endswith("ngram_embedding.weight"):
                p.copy_(normal(p.shape, 1.0))
            elif name.endswith("experts.gate_up_proj") or name.endswith("experts.down_proj"):
                p.copy_(normal(p.shape, 0.7 / math.sqrt(p.shape[-1])))
            elif name.endswith("conv1d.weight"):
                p.copy_(normal(p.shape, 0.3))
            elif name.endswith("A_log"):
                p.copy_(torch.empty(p.shape).uniform_(0.01, 16, generator=g).log())
            elif name.endswith("dt_bias"):
                p.copy_(1.0 + normal(p.shape, 0.3))
            elif name.endswith("linear_attn.norm.weight"):
                p.copy_(1.0 + normal(p.shape, 0.1))
            elif name.endswith("self_attn.q_norm.weight") or name.endswith("self_attn.k_norm.weight"):
                p.copy_(ATTN_NORM_W + normal(p.shape, 0.1))  # (1 + w) = 2: the query and key are normed to twice the unit scale, the attention logits have a standard deviation of about 4
            elif p.dim() == 1:  # the zero-centred RMS norms (1 + w)
                p.copy_(normal(p.shape, 0.1))
            elif p.dim() == 2:
                p.copy_(normal(p.shape, weight_std(name, p.shape)))
            else:
                raise RuntimeError("unhandled parameter " + name)
        for p in model.parameters():
            p.copy_(bf16(p))
    return model, g


def build_mtp(cfg, g):
    """The MTP head's modules (transformers has none): fc_embedding, fc_hidden, the two input norms, one decoder layer with an indexer, the head mixer."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    import copy
    mcfg = copy.deepcopy(cfg)
    mcfg.num_hidden_layers = 1
    mcfg.layer_types = ["indexed_attention"]
    mcfg.ple_layer_ids = []
    mcfg.rope_parameters = dict(cfg.rope_parameters)
    layer = M.Qwen4MoeTextDecoderLayer(mcfg, 0).float().eval()
    mixer = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False).float().eval()
    fc_e = torch.nn.Linear(E, E, bias=False)
    fc_h = torch.nn.Linear(E, E, bias=False)
    norm_e = torch.nn.Parameter(torch.zeros(E))
    norm_h = torch.nn.Parameter(torch.zeros(HC * E))
    with torch.no_grad():
        for name, p in list(layer.named_parameters()) + list(mixer.named_parameters("mixer")):
            if name.endswith("experts.gate_up_proj") or name.endswith("experts.down_proj"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.7 / math.sqrt(p.shape[-1]))
            elif name.endswith("self_attn.q_norm.weight") or name.endswith("self_attn.k_norm.weight"):
                p.copy_(ATTN_NORM_W + torch.randn(p.shape, generator=g) * 0.1)
            elif p.dim() == 1:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
            elif p.dim() == 2:
                p.copy_(torch.randn(p.shape, generator=g) * weight_std(name, p.shape))
        fc_e.weight.copy_(torch.randn(fc_e.weight.shape, generator=g) / math.sqrt(E))
        fc_h.weight.copy_(torch.randn(fc_h.weight.shape, generator=g) / math.sqrt(E))
        norm_e.copy_(torch.randn(E, generator=g) * 0.1)
        norm_h.copy_(torch.randn(HC * E, generator=g) * 0.1)
        for p in list(layer.parameters()) + list(mixer.parameters()) + [fc_e.weight, fc_h.weight, norm_e, norm_h]:
            p.copy_(bf16(p))
    return layer, mixer, fc_e, fc_h, norm_e, norm_h


# ---- the HF-format checkpoint -------------------------------------------------------------------------------------------------------------------------------

def checkpoint_tensors(model, mtp):
    """name -> tensor, with the names of the real checkpoint (model.safetensors.index.json of Qwen/Qwen4-35B-A3B)."""
    out = {}
    sd = model.state_dict()
    for k, v in sd.items():
        if k.endswith("rotary_emb.inv_freq") or "layer_multipliers" in k or "ngram_heads" in k:
            continue
        nk = k
        if k.startswith("model."):
            nk = "model.language_model." + k[len("model."):]
        if ".ple.ple_embedding.ngram_embedding.weight" in nk:
            continue  # the shards below
        # the real names of the Qwen4MoeTextPLELayer / GatedResidual members
        nk = nk.replace(".ple.key_proj.", ".ple.key_proj.")
        out[nk] = v.detach().clone()
    # the PLE table: split_ngram_parts shards of rows
    cfg = model.config
    for li, layer in enumerate(model.model.layers):
        if layer.ple is None:
            continue
        emb = layer.ple.ple_embedding
        tab = emb.ngram_embedding.weight.detach()
        parts = cfg.split_ngram_parts
        rows = tab.shape[0] // parts
        assert rows * parts == tab.shape[0], "the padded table rows must divide into the shards"
        for s in range(parts):
            out["model.language_model.layers.%d.ple.ple_embedding.ngram_embedding.shard_%d.weight" % (li, s)] = tab[s * rows:(s + 1) * rows].clone()
        pre = "model.language_model.layers.%d.ple.ple_embedding." % li
        out[pre + "layer_multipliers"] = emb.layer_multipliers.detach().clone()
        out[pre + "ngram_heads_offsets"] = emb.ngram_heads_offsets.detach().clone()
        out[pre + "ngram_heads_vocab_sizes"] = emb.ngram_heads_vocab_sizes.detach().clone()
    layer, mixer, fc_e, fc_h, norm_e, norm_h = mtp
    for k, v in layer.state_dict().items():
        out["mtp.layers.0." + k] = v.detach().clone()
    for k, v in mixer.state_dict().items():
        out["mtp.hyper_connection_mixer." + k] = v.detach().clone()
    out["mtp.fc_embedding.weight"] = fc_e.weight.detach().clone()
    out["mtp.fc_hidden.weight"] = fc_h.weight.detach().clone()
    out["mtp.pre_fc_norm_embedding.weight"] = norm_e.detach().clone()
    out["mtp.pre_fc_norm_hidden.weight"] = norm_h.detach().clone()
    return out


def write_tokenizer(outdir, text):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    n_bpe = V - len(SPECIALS)
    tr = trainers.BpeTrainer(vocab_size=n_bpe, special_tokens=[], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator([text], tr)
    assert tok.get_vocab_size() == n_bpe, tok.get_vocab_size()
    tok.add_special_tokens(SPECIALS)
    assert tok.get_vocab_size() == V and tok.token_to_id("<|endoftext|>") == EOS
    tok.save(os.path.join(outdir, "tokenizer.json"))
    with open(os.path.join(outdir, "tokenizer_config.json"), "w") as f:
        json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": None, "unk_token": None,
                   "model_max_length": 4096, "added_tokens_decoder": {}}, f, indent=1)


def cmd_weights(args):
    from safetensors.torch import save_file
    out = args.out
    os.makedirs(out, exist_ok=True)
    cfg = tiny_config()
    model, g = build_model(cfg)
    mtp = build_mtp(cfg, g)
    tensors = checkpoint_tensors(model, mtp)
    st = {}
    for k, v in tensors.items():
        st[k] = v.to(torch.int64) if v.dtype == torch.int64 else v.to(torch.bfloat16)
    save_file(st, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)
    write_tokenizer(out, open(args.corpus, encoding="utf-8").read())
    n = sum(v.numel() for v in tensors.values())
    print("weights:", len(tensors), "tensors", n, "values;", "hash multipliers", model.model.layers[1].ple.ple_embedding.layer_multipliers.tolist(),
          "head vocab sizes", model.model.layers[1].ple.ple_embedding.ngram_heads_vocab_sizes.tolist(), "table rows", model.model.layers[1].ple.ple_embedding.ngram_embedding.weight.shape[0])


# ---- the oracle -----------------------------------------------------------------------------------------------------------------------------------------------

def make_sequence(n, seed):
    """n token ids: a random walk with repeats (so that n-grams recur), none of them a special token."""
    rng = np.random.RandomState(seed)
    ids = []
    while len(ids) < n:
        if ids and rng.rand() < 0.15 and len(ids) > 8:
            s = rng.randint(0, len(ids) - 4)
            ids.extend(ids[s:s + rng.randint(2, 5)])  # repeat a short phrase
        else:
            ids.append(int(rng.randint(0, EOS)))
    return ids[:n]


class Hooks:
    """Collects the routing, the indexer picks and the layer outputs of one forward."""

    def __init__(self, model):
        self.route = {}      # layer -> (logits [T, n_expert], indices [T, 8])
        self.sel = {}        # layer -> topk_indices [B, T, budget + group - 1]
        self.out = {}        # layer -> [T, hc * E]
        self.gates = {}      # name -> tensor
        self.handles = []
        for li, layer in enumerate(model.model.layers):
            self.handles.append(layer.mlp.gate.register_forward_hook(self._route(li)))
            self.handles.append(layer.register_forward_hook(self._layer(li)))
            if hasattr(layer, "self_attn"):
                self.handles.append(layer.self_attn.indexer.register_forward_hook(self._sel(li)))
            for nm, mod in (("attn", layer.attn_hyper_connection), ("mlp", layer.mlp_hyper_connection)):
                self.handles.append(mod.input_mix_weight_up.register_forward_hook(self._gate("L%d.%s" % (li, nm))))

    def remove(self):
        for h in self.handles:
            h.remove()

    def _route(self, li):
        def h(mod, inp, out):
            self.route[li] = (out[0].detach(), out[2].detach())
        return h

    def _layer(self, li):
        def h(mod, inp, out):
            self.out[li] = out.detach()[0]
        return h

    def _sel(self, li):
        def h(mod, inp, out):
            self.sel[li] = out.detach()
        return h

    def _gate(self, name):
        def h(mod, inp, out):
            self.gates[name] = out.detach()[0]
        return h


def run_trunk(model, ids):
    """Teacher-forced float32 forward of one whole sequence: logits [T, V], hooks, the residual before the head mixer [T, hc * E]."""
    hk = Hooks(model)
    with torch.no_grad():
        x = torch.tensor([ids], dtype=torch.long)
        o = model.model(input_ids=x, use_cache=False)
        # the residual before the head mixer is the last layer's output
        h_last = hk.out[N_LAYER - 1]
        logits = model.lm_head(o.last_hidden_state)[0]
    hk.remove()
    return logits, hk, h_last


def rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w)


def mtp_rows(model, mtp, ids, h_prev, extra_rows=None):
    """The MTP block over the rows (token ids[i], trunk residual h_prev[i]) at the positions 0..n-1, causal, with its own indexer and no cache.
    Returns the block's residual [n, hc * E] and the logits of every row [n, V]. h_prev[i] is the trunk residual of position i - 1 (zero for i = 0)."""
    layer, mixer, fc_e, fc_h, norm_e, norm_h = mtp
    n = len(ids)
    x = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        emb = model.model.embed_tokens(x)[0]                       # [n, E]
        e = rms(emb, norm_e)                                       # [n, E]
        hs = rms(h_prev.reshape(n, HC, E), norm_h.reshape(HC, E))  # the norm of every stream, with that stream's weights
        res = fc_e(e).unsqueeze(1) + fc_h(hs)                      # [n, HC, E]: eh_proj(cat(e, h_s)) = fc_embedding(e) + fc_hidden(h_s)
        res = res.reshape(1, n, HC * E)
        pos = torch.arange(n).view(1, 1, -1).expand(3, 1, -1)
        cos, sin = model.model.rotary_emb(res, pos)
        from transformers.masking_utils import create_compression_mask
        mask = create_compression_mask(config=model.config, inputs_embeds=res, attention_mask=None, cache=None)
        out = layer(res, position_embeddings=(cos, sin), attention_mask=mask, conv_mask=None, cache=None, ple_input_ids=None)
        mixed = mixer(out)[0]                                      # [n, E]
        logits = model.lm_head(mixed)
    return out[0], logits


def mtp_chain(model, mtp, ids_all, h_all, pos, tok):
    """The three draft steps after the trunk token `tok` at position `pos` (ref_mtp's flow): the catch-up rows 0..pos are the teacher-forced ones
    (token ids_all[i], the trunk residual of position i - 1), then each draft step appends a row (its token, the previous step's residual)."""
    ids = list(ids_all[:pos]) + [tok]
    h_prev = torch.cat([torch.zeros(1, HC * E), h_all[:pos]], dim=0)  # rows 0..pos
    res, logits = mtp_rows(model, mtp, ids, h_prev)
    outs = []
    cur_h, cur_l = res[-1], logits[-1]
    for step in range(3):
        outs.append((cur_l.clone(), cur_h.clone()))
        nxt = int(torch.argmax(cur_l))
        ids = ids + [nxt]
        h_prev = torch.cat([h_prev, cur_h.unsqueeze(0)], dim=0)
        res, logits = mtp_rows(model, mtp, ids, h_prev)
        cur_h, cur_l = res[-1], logits[-1]
    return outs


def write_layers(prefix, hk, n_prompt, n_gen, ub, h_all_by_layer):
    """The .layers / .layers.idx / .experts files in ref_dump's order: for every decode call (the prompt in ubatches, then one call a generated token), every layer's
    output rows [tokens, hc, E] (the last layer keeps one row a call: the output rows), and the routed experts of the same rows."""
    calls = []
    for i in range(0, n_prompt, ub):
        calls.append((i, min(ub, n_prompt - i)))
    for g in range(n_gen):
        calls.append((n_prompt + g, 1))
    lines = []
    with open(prefix + ".layers", "wb") as fl, open(prefix + ".experts", "wb") as fe:
        for start, n in calls:
            for il in range(N_LAYER):
                rows = 1 if il == N_LAYER - 1 else n
                lo = start + n - rows
                fl.write(h_all_by_layer[il][lo:lo + rows].numpy().astype("<f4").tobytes())
                lines.append("l_last-%d %d %d %d 1" % (il, E, HC, rows))
                fe.write(hk.route[il][1][lo:lo + rows].numpy().astype("<i4").tobytes())
    with open(prefix + ".layers.idx", "w") as f:
        f.write("\n".join(lines) + "\n")
    return [n for _, n in calls]


def indexer_picks(hk, T):
    """Per sparse (layer, position): the blocks the indexer picks, ascending, in the format of SLUICE_TEST_DUMP_IDX: int32 layer, position, count, the blocks."""
    ratio = CONFIG["text_config"]["indexer_compress_ratio"]
    budget = CONFIG["text_config"]["indexer_budget"]
    rec = []
    for il in sorted(hk.sel):
        sel = hk.sel[il][0]  # [T, budget + ratio - 1]
        for t in range(T):
            nv = (t + 1) // ratio
            if nv <= budget // ratio:
                continue
            idx = sel[t, :budget]
            idx = idx[idx >= 0]
            blocks = sorted(set((idx // ratio).tolist()))
            rec.append((il, t, blocks))
    return rec


def write_case(model, mtp, name, n_prompt, n_gen, ub, outdir, seed_off, do_mtp, follow=None):
    ids = make_sequence(n_prompt + n_gen, SEED + seed_off)
    # the teacher-forced "generated" tokens are the oracle's own greedy choices, so the reference run (which is greedy) and the oracle follow one path; the sequence
    # of the case is the prompt followed by them
    seq = ids[:n_prompt]
    if follow:  # a noise run: the tokens of the oracle it is a noise sample of
        seq = [int(x) for x in open(os.path.join(follow, name + ".ids")).read().split()] + [int(x) for x in open(os.path.join(follow, name + ".gen.ids")).read().split()]
        assert len(seq) == n_prompt + n_gen
    else:
        # the greedy chain must be taken from the forward of the sequence itself: re-run with the greedy tokens (a loop over n_gen whole forwards: the model is tiny)
        for g in range(n_gen):
            lg, _, _ = run_trunk(model, seq)
            seq.append(int(torch.argmax(lg[-1])))
    ids = seq
    logits, hk, h_last = run_trunk(model, ids)
    T = len(ids)
    pref = os.path.join(outdir, name)
    with open(pref + ".ids", "w") as f:
        f.write("\n".join(str(i) for i in ids[:n_prompt]) + "\n")
    with open(pref + ".gen.ids", "w") as f:
        f.write("\n".join(str(i) for i in ids[n_prompt:]) + "\n")
    out_pos = list(range(n_prompt - 1, T))  # the logits after the prompt, then after each generated token
    # ref_dump writes the logits after the prompt and after every generated token except the last forced one: n_gen + 1 vectors
    with open(pref + ".logits", "wb") as f:
        f.write(logits[n_prompt - 1:T].numpy().astype("<f4").tobytes())
    if not LIGHT:
        with open(pref + ".logits_all", "wb") as f:
            f.write(logits.numpy().astype("<f4").tobytes())
    layers = [hk.out[il].reshape(T, HC * E) for il in range(N_LAYER)]
    # the calls of ref_dump: the prompt in ubatches, then one single-token call for each of the n_gen forced tokens (n_gen + 1 logit vectors in all)
    calls = write_layers(pref, hk, n_prompt, n_gen, ub, layers)
    with open(pref + ".calls", "w") as f:
        f.write(",".join(str(c) for c in calls) + "\n")
    picks = indexer_picks(hk, T)
    with open(pref + ".sel", "wb") as f:
        for il, t, blocks in picks:
            f.write(struct.pack("<3i", il, t, len(blocks)) + struct.pack("<%di" % len(blocks), *blocks))
    # the full routing table of every position (for the statistics), and the gates
    if not LIGHT:
      np.save(pref + ".route.npy", np.stack([hk.route[il][1].numpy() for il in range(N_LAYER)]).astype(np.int32))
      np.save(pref + ".router_logits.npy", np.stack([hk.route[il][0].numpy() for il in range(N_LAYER)]).astype(np.float32))
      np.save(pref + ".hidden.npy", torch.stack(layers).numpy().astype(np.float32))
    stats = case_stats(name, ids, n_prompt, logits, hk, picks)
    if do_mtp:
        write_mtp(model, mtp, pref, ids, n_prompt, n_gen, h_last)
    return stats


def write_mtp(model, mtp, pref, ids, n_prompt, n_gen, h_last):
    """<case>.mtp: for each of n_gen groups, 3 draft steps: logits[V] then h[hc * E] (ref_mtp's file), plus <case>.mtp_all (the head's logits of every row)."""
    h_prev = torch.cat([torch.zeros(1, HC * E), h_last[:-1]], dim=0)
    res, lg = mtp_rows(model, mtp, ids, h_prev)
    if not LIGHT:
        with open(pref + ".mtp_all", "wb") as f:
            f.write(lg.numpy().astype("<f4").tobytes())
    with open(pref + ".mtp", "wb") as f:
        for g in range(n_gen):
            pos = n_prompt + g
            steps = mtp_chain(model, mtp, ids, h_last, pos, ids[pos])
            for l, h in steps:
                f.write(l.numpy().astype("<f4").tobytes())
                f.write(h.numpy().astype("<f4").tobytes())


def case_stats(name, ids, n_prompt, logits, hk, picks):
    T = len(ids)
    lines = ["== case %s: prompt %d, sequence %d tokens" % (name, n_prompt, T)]
    p = torch.softmax(logits, -1)
    ent = -(p * torch.log(p + 1e-30)).sum(-1)
    top2 = torch.topk(logits, 2, dim=-1).values
    lines.append("logits: std %.3f, entropy of the next-token distribution mean %.3f (uniform %.3f), top1-top2 gap median %.3f min %.3f" % (
        logits.std(), ent.mean(), math.log(V), (top2[:, 0] - top2[:, 1]).median(), (top2[:, 0] - top2[:, 1]).min()))
    ne = CONFIG["text_config"]["num_experts"]
    for il in range(N_LAYER):
        rl, ri = hk.route[il]
        pr = torch.softmax(rl, -1)
        ent_l = -(pr * torch.log(pr + 1e-30)).sum(-1)
        topv = torch.topk(pr, 8, -1).values
        tl = torch.topk(rl, 9, -1).values
        gap = tl[:, 7] - tl[:, 8]  # router logit difference of the 8th and 9th expert: the near ties that flip a choice
        counts = torch.bincount(ri.reshape(-1), minlength=ne).float()
        lines.append("L%d routing: entropy %.3f of %.3f max, top-8 mass %.3f, 8th-9th logit gap median %.4f min %.5f share<0.01 %.3f, experts used %d of %d (per-expert share min %.3f max %.3f)" % (
            il, ent_l.mean(), math.log(ne), topv.sum(-1).mean(), gap.median(), gap.min(), (gap < 0.01).float().mean(), int((counts > 0).sum()), ne, counts.min() / counts.sum() * ne, counts.max() / counts.sum() * ne))
    for k, v in sorted(hk.gates.items()):
        s = torch.sigmoid(v)
        lines.append("%s gate sigmoid: mean %.3f, share >0.99 %.4f, share <0.01 %.4f" % (k, s.mean(), (s > 0.99).float().mean(), (s < 0.01).float().mean()))
    if picks:
        by = {}
        for il, t, b in picks:
            by.setdefault(il, []).append(len(b))
        for il, c in sorted(by.items()):
            lines.append("L%d indexer: %d sparse positions (%d..%d), %d to %d blocks picked each of up to %d visible at the last position" % (
                il, len(c), FIRST_SPARSE_POSITION, T - 1, min(c), max(c), T // 4))
    return "\n".join(lines)


def load_experts_from_gguf(model, mtp, path):
    """Replaces the routed experts of the trunk and of the MTP block, and the token embedding when the file holds it quantized, by the values of the quantized GGUF file
    (dequantized to float32): the oracle then computes with exactly the weights the file holds, and what remains between it and a runtime is the runtime's own arithmetic (the activations' quantization, the order of the sums)."""
    sys.path.insert(0, os.environ.get("LLAMA_GGUF_PY", ""))
    import gguf
    rd = gguf.GGUFReader(path)
    by = {t.name: t for t in rd.tensors}
    n_ff = CONFIG["text_config"]["moe_intermediate_size"]
    types = set()

    def deq(name):
        t = by[name]
        types.add(t.tensor_type.name)
        return torch.from_numpy(np.array(gguf.dequantize(t.data, t.tensor_type), dtype=np.float32))

    experts = [(il, layer.mlp.experts) for il, layer in enumerate(model.model.layers)] + [(N_LAYER, mtp[0].mlp.experts)]
    with torch.no_grad():
        for il, ex in experts:
            gate, up, down = (deq("blk.%d.ffn_%s_exps.weight" % (il, k)) for k in ("gate", "up", "down"))
            ex.gate_up_proj.copy_(torch.cat([gate, up], dim=1))
            ex.down_proj.copy_(down)
        embd = by["token_embd.weight"]
        if embd.tensor_type.name == "IQ4_NL": # its own list: the experts' types alone choose the oracle's activation quantization
            print("token_embd from", embd.tensor_type.name)
            model.model.embed_tokens.weight.copy_(torch.from_numpy(np.array(gguf.dequantize(embd.data, embd.tensor_type), dtype=np.float32)))
    return sorted(types)


NOISE_REL = 5e-5  # relative noise on every element of every layer's input residual of a noise sample. UNCALIBRATED: a calibration was made on a set that no longer exists and was not recorded; q4_tiny does not use noise samples
LIGHT = False  # --light: only the files the test reads (no debug arrays)


def install_noise(model, mtp, seed, rel=NOISE_REL):
    """A noise sample of the oracle (docs/dev/testing.md, rule 5): what the runtimes' own arithmetic does that the float32 oracle does not. (1) The indexer's raw keys and
    pooled keys are rounded to F16, as the reference's key cache holds them (llama.cpp and sluice do the same: a near tie between two blocks' scores flips with the rounding);
    (2) every layer's input residual gets a relative noise NOISE_REL (seeded): the reference kernels' sums differ from the oracle's in the last bits."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    gen = torch.Generator().manual_seed(seed)
    orig = M.apply_rotary_pos_emb

    def rope_f16_keys(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
        r = orig(q, k, cos, sin, unsqueeze_dim)
        if k is None and q.dim() == 4 and q.shape[2] == 1:  # the indexer's pooled keys [B, blocks, 1, D]
            r = r.half().float()
        return r

    M.apply_rotary_pos_emb = rope_f16_keys

    def round_raw_keys(mod, args, out):
        d = mod.index_head_dim * mod.index_n_heads
        return torch.cat([out[..., :d], out[..., d:].half().float()], dim=-1)

    def perturb(mod, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        x = x * (1 + rel * torch.randn(x.shape, generator=gen)) if rel else x
        if args:
            return (x,) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = x
        return args, kwargs

    layers = list(model.model.layers) + [mtp[0]]
    for layer in layers:
        layer.register_forward_pre_hook(perturb, with_kwargs=True)
        if hasattr(layer, "self_attn"):
            layer.self_attn.indexer.index_qk_proj.register_forward_hook(round_raw_keys.__get__(layer.self_attn.indexer) if False else
                                                                        (lambda m, a, o, ind=layer.self_attn.indexer: round_raw_keys(ind, a, o)))


def install_bf16_inputs(model, mtp):
    """ggml's convention (and sluice's, docs/dev/testing.md): the input of a product with BF16 weights is rounded to BF16 first. Every weight matrix of the GGUF files is BF16 except the
    router and the shared expert's gate (F32); the routed experts are quantized (their inputs are quantized by each runtime, not rounded here). This hook rounds the input of every such
    nn.Linear and the input of the n-gram conv (the normalised rows). Without it the oracle sits 1e-3 from both runtimes, which hides errors below a few percent in the layers after the first attention."""
    def rnd(mod, args):
        return (args[0].to(torch.bfloat16).to(torch.float32),) + tuple(args[1:])
    roots = [("", model), ("", mtp[0]), ("", mtp[1]), ("", mtp[2]), ("", mtp[3])]
    for _, root in roots:
        for name, m in root.named_modules():
            if isinstance(m, torch.nn.Linear) and not (name.endswith("mlp.gate") or name.endswith("shared_expert_gate")):
                m.register_forward_pre_hook(rnd)
    for m in model.modules():
        if type(m).__name__ == "Qwen4MoeTextPLELayer":
            m.norm_conv.register_forward_hook(lambda mod, a, o: o.to(torch.bfloat16).to(torch.float32))


def q8_input(x, kind):
    """The input of a quantized routed-expert product as the runtimes quantize it (ggml quantize_row_q8_K_ref and quantize_row_q8_0_ref): blocks of 256 (Q8_K: the value of largest magnitude
    maps to -127) or 32 (Q8_0: scale amax/127, the scale rounded to F16), round to nearest even; returned dequantized, so the float product of it with the dequantized weights is what the integer dot computes."""
    n = x.shape[-1]
    if kind == "q8_k":
        b = x.reshape(*x.shape[:-1], n // 256, 256)
        idx = b.abs().argmax(-1, keepdim=True)
        mx = torch.gather(b, -1, idx)
        iscale = torch.where(mx == 0, torch.zeros_like(mx), -127.0 / mx)
        q = torch.clamp(torch.round(b * iscale), max=127)
        d = torch.where(iscale == 0, torch.zeros_like(iscale), 1.0 / iscale)
        return (q * d).reshape(x.shape)
    b = x.reshape(*x.shape[:-1], n // 32, 32)
    amax = b.abs().amax(-1, keepdim=True)
    d = (amax / 127.0).to(torch.float16).to(torch.float32)
    inv = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    q = torch.round(b * inv)
    return (q * d).reshape(x.shape)


def install_expert_quant(model, mtp, kind):
    """The routed experts of a quantized file see quantized activations in both runtimes: gate and up read the block input, down reads act(gate) * up, each quantized as ."""
    def fwd(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        xq = q8_input(hidden_states, kind)
        for e in range(self.num_experts):
            tok, pos = torch.where(top_k_index == e)
            if tok.numel() == 0:
                continue
            gate, up = torch.nn.functional.linear(xq[tok], self.gate_up_proj[e]).chunk(2, dim=-1)
            h = q8_input(self.act_fn(gate) * up, kind)
            h = torch.nn.functional.linear(h, self.down_proj[e]) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, h)
        return out
    import types
    for layer in list(model.model.layers) + [mtp[0]]:
        layer.mlp.experts.forward = types.MethodType(fwd, layer.mlp.experts)


def cmd_oracle(args):
    global LIGHT
    LIGHT = args.light
    cfg = tiny_config()
    model, g = build_model(cfg)
    mtp = build_mtp(cfg, g)
    if not args.float_inputs:
        install_bf16_inputs(model, mtp)
    if args.noise_seed:
        install_noise(model, mtp, args.noise_seed, args.noise_rel)
    if args.experts_from:
        types_ = load_experts_from_gguf(model, mtp, args.experts_from)
        print("experts from", args.experts_from, types_)
        if not args.float_inputs:
            install_expert_quant(model, mtp, "q8_0" if types_ == ["Q8_0"] else "q8_k")
    os.makedirs(args.out, exist_ok=True)
    allstats = []
    for k, (name, n_prompt, n_gen, ub) in enumerate(CASES):
        if args.cases and name not in args.cases:
            continue
        s = write_case(model, mtp, name, n_prompt, n_gen, ub, args.out, k + 1, do_mtp=name in ("s24", "p44", "x8"), follow=args.follow)
        print(s)
        allstats.append(s)
    with open(os.path.join(args.out, "stats.txt"), "a") as f:
        f.write("\n".join(allstats) + "\n")
    meta = {"seed": SEED, "torch": torch.__version__, "numpy": np.__version__}
    import transformers
    meta["transformers"] = transformers.__version__
    meta["cases"] = [{"name": n, "prompt": p, "gen": g_, "ubatch": u} for n, p, g_, u in CASES]
    meta["first_sparse_position"] = FIRST_SPARSE_POSITION
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("weights")
    w.add_argument("out")
    w.add_argument("--corpus", required=True, help="a text file the tiny BPE vocabulary is trained on")
    o = sub.add_parser("oracle")
    o.add_argument("out")
    o.add_argument("--cases", nargs="*")
    o.add_argument("--light", action="store_true", help="write only the files the test reads")
    o.add_argument("--float-inputs", action="store_true", help="do not round the inputs of the BF16 products to BF16 (the pure float32 oracle of round 1)")
    o.add_argument("--noise-seed", type=int, default=0, help="a noise sample of the oracle: F16 indexer keys and a relative noise (--noise-rel, default 5e-5, uncalibrated) on every layer's input (seeded); a tool for studying a limit, not used by q4_tiny")
    o.add_argument("--noise-rel", type=float, default=NOISE_REL, help="the relative noise of a noise sample (0: only the F16 rounding of the indexer keys)")
    o.add_argument("--follow", help="take the tokens of the cases from this oracle directory (a noise sample follows its oracle's greedy tokens)")
    o.add_argument("--experts-from", help="a quantized GGUF file: its routed-expert tensors (dequantized) replace the BF16 ones in the oracle")
    args = ap.parse_args()
    {"weights": cmd_weights, "oracle": cmd_oracle}[args.cmd](args)


if __name__ == "__main__":
    main()
