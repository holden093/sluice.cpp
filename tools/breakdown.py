#!/usr/bin/env python3
"""Where the time of a token or of a prefill batch goes (E5.8): runs `sluice` with the existing timing switches and parses its stderr.

Usage:
  breakdown.py run OUTDIR LABEL [ENV=VALUE ...] -- SLUICE ARGS...   run it, save OUTDIR/LABEL.err and OUTDIR/LABEL.json
  breakdown.py parse FILE.err                                       print the parsed numbers as JSON
  breakdown.py bytes MODEL.gguf                                     bytes that one generated token reads, per part (from the tensor sizes)
  breakdown.py decode PROFILE_N.json PROFILE_1.json                 the decode profile per token: (profile of -n N minus profile of -n 1) / the extra decodes

What it reads (no new hook in the program): the `--stats` block (prefill and generation speed, hit rates, misses, NVMe reads, the stage table with ms per
generated token), the `SLUICE_GPU_PROFILE` table (seconds per kind of step, steps run one at a time, so the total is above the real GPU time; Qwen4 prints one
table a batch, which are added up, and one of the small calls, kept apart) and the
`SLUICE_GPU_TIMING=1` lines (CPU enqueue, wait for the GPU, handoffs, prefetch waits of each batch of 1,024 tokens or more).
The decode profile subtracts a run with -n 1 (only the prompt batch) from a run with -n N, which leaves N - 1 single-token decodes."""
import json
import os
import re
import struct
import subprocess
import sys


def parse(text):
    r = {}
    m = re.search(r"^prompt\s+(\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\)", text, re.M)
    if m:
        r["prompt_tokens"], r["prompt_s"], r["prompt_tps"] = int(m.group(1)), float(m.group(2)), float(m.group(3))
    m = re.search(r"^generation\s+(\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\)", text, re.M)
    if m:
        r["gen_tokens"], r["gen_s"], r["gen_tps"] = int(m.group(1)), float(m.group(2)), float(m.group(3))
    m = re.search(r"^experts\s+hit rate ([\d.]+)% \((\d+) hits, (\d+) misses, (\d+) evictions\)", text, re.M)
    if m:
        r["hit_rate"], r["hits"], r["misses"], r["evictions"] = float(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    m = re.search(r"^nvme reads\s+([\d.]+) GiB in ([\d.]+) s", text, re.M)
    if m:
        r["nvme_gib"], r["nvme_s"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"^prompt\s+hit rate ([\d.]+)%, ([\d.]+) GiB read, ([\d.]+) s of I/O", text, re.M)
    if m:
        r["prompt_hit"], r["prompt_read_gib"], r["prompt_io_s"] = float(m.group(1)), float(m.group(2)), float(m.group(3))
    m = re.search(r"^generation\s+hit rate ([\d.]+)%, ([\d.]+) GiB read, ([\d.]+) s of I/O", text, re.M)
    if m:
        r["gen_hit"], r["gen_read_gib"], r["gen_io_s"] = float(m.group(1)), float(m.group(2)), float(m.group(3))
    m = re.search(r"^prefetch\s+(\d+) experts, ([\d.]+) GiB, ([\d.]+) s, (\d+) used, ([\d.]+) s waited", text, re.M)
    if m:
        r["prefetch_experts"], r["prefetch_gib"], r["prefetch_busy_s"], r["prefetch_used"], r["prefetch_waited_s"] = int(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4)), float(m.group(5))
    stages = {}
    for m in re.finditer(r"^  (embed|routing|experts|shared|deltanet|attention|lm_head|io|gpu|sampling|other|mtp head|\(gdn update\)|\(attn scan\)|\(pool wake\)|\(pool wait\))\s+([\d.]+)\s+[\d.]+%\s+([\d.]+)\s+[\d.]+%\s+([\d.]+)$", text, re.M):
        stages[m.group(1)] = {"prompt_s": float(m.group(2)), "gen_s": float(m.group(3)), "gen_ms_per_tok": float(m.group(4))}
    if stages:
        r["stages"] = stages
    prof, small = {}, {}
    for m in re.finditer(r"^  ([a-z][\w. +,()]*?)\s{2,}([\d.]+) s\s+[\d.]+%\s+(\d+) runs(?:\s+([\d.]+) ms a token)?$", text, re.M):
        if m.group(4):
            small[m.group(1)] = {"s": float(m.group(2)), "runs": int(m.group(3)), "ms_per_tok": float(m.group(4))}
            continue
        e = prof.setdefault(m.group(1), {"s": 0.0, "runs": 0})  # Qwen4: one table a batch
        e["s"], e["runs"] = round(e["s"] + float(m.group(2)), 3), e["runs"] + int(m.group(3))
    if small:
        r["profile_small"] = small
    if prof:
        r["profile"] = prof
        m = re.search(r"total ([\d.]+) s:", text)
        walls = re.findall(r"^gpu profile q4 batch .* wall ([\d.]+) s ", text, re.M)
        r["profile_total_s"] = float(m.group(1)) if m else round(sum(map(float, walls)), 3) if walls else None
    timing = []
    for m in re.finditer(r"gpu timing n=(\d+): decode ([\d.]+) s = embed ([\d.]+) \+ run ([\d.]+); CPU: enqueue ([\d.]+) s, waiting for the GPU ([\d.]+) s.*?handoffs ([\d.]+) s, prefetch calls ([\d.]+) s, prefetch waits ([\d.]+) s.*?final wait ([\d.]+) s", text):
        k = ["n", "decode_s", "embed_s", "run_s", "enqueue_s", "wait_gpu_s", "handoffs_s", "prefetch_calls_s", "prefetch_waits_s", "final_wait_s"]
        timing.append({a: (int(b) if a == "n" else float(b)) for a, b in zip(k, m.groups())})
    if timing:
        r["gpu_timing"] = timing
    m = re.search(r"^peak rss\s+([\d.]+) GiB", text, re.M)
    if m:
        r["peak_rss_gib"] = float(m.group(1))
    return r


def run(outdir, label, env_pairs, cmd):
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env.update(dict(p.split("=", 1) for p in env_pairs))
    load0 = float(open("/proc/loadavg").read().split()[0])
    p = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    text = p.stderr.decode(errors="replace")
    open(os.path.join(outdir, label + ".err"), "w").write(text)
    res = parse(text)
    res.update({"label": label, "rc": p.returncode, "load_start": load0, "load_end": float(open("/proc/loadavg").read().split()[0]), "env": env_pairs, "cmd": cmd})
    json.dump(res, open(os.path.join(outdir, label + ".json"), "w"), indent=1)
    print(json.dumps({k: res.get(k) for k in ("label", "rc", "prompt_tps", "gen_tps", "hit_rate", "load_start")}))
    return p.returncode


# ---- bytes per token, from the GGUF tensor sizes (offset differences)
def tensors(path):
    f = open(path, "rb")
    _, _, nt, nk = struct.unpack("<4sIQQ", f.read(24))

    def s():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(t):
        if t == 8:
            s()
        elif t == 9:
            a, n = struct.unpack("<IQ", f.read(12))
            if a in sz:
                f.seek(n * sz[a], 1)
            else:
                for _ in range(n):
                    skip(a)
        else:
            f.seek(sz[t], 1)
    align = 32
    for _ in range(nk):
        k = s()
        t = struct.unpack("<I", f.read(4))[0]
        if k == "general.alignment" and t == 4:
            align = struct.unpack("<I", f.read(4))[0]
        else:
            skip(t)
    items = []
    for _ in range(nt):
        n = s()
        nd = struct.unpack("<I", f.read(4))[0]
        ne = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        ty, off = struct.unpack("<IQ", f.read(12))
        items.append((off, n, ne))
    items.sort()
    out = {}
    for i, (off, n, ne) in enumerate(items):
        nxt = items[i + 1][0] if i + 1 < len(items) else None
        out[n] = (ne, nxt - off if nxt is not None else None)
    return out


def classify(name):
    if name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight")):
        return "routed experts gate+up"
    if name.endswith("ffn_down_exps.weight"):
        return "routed experts down"
    if "_shexp" in name or name.endswith("ffn_gate_inp_shexp.weight"):
        return "shared expert"
    if name.endswith("ffn_gate_inp.weight"):
        return "router"
    if name.startswith("output.weight"):
        return "output head"
    if name.startswith("token_embd"):
        return "embedding (one row per token)"
    if re.search(r"\.attn_(q|k|v|output)\.weight$", name):
        return "attention matrices"
    if re.search(r"\.(attn_qkv|attn_gate|ssm_[a-z_]+)\.weight$", name):
        return "deltanet matrices"
    return "norms and small tensors"


def bytes_per_token(path, n_used=8):
    t = tensors(path)
    cat = {}
    for n, (ne, size) in t.items():
        if size is None:
            continue
        c = classify(n)
        if c.startswith("routed"):
            # one token reads n_used of the n_expert experts of this tensor
            size = size * n_used // ne[-1]
        if c.startswith("embedding"):
            size = size // ne[-1]
        cat[c] = cat.get(c, 0) + size
    return cat


def decode_profile(pn, p1):
    """Per generated token and kind of step: the profile of a run with -n N minus the profile of a run with -n 1 (the prompt batch alone, one decode), divided by the number
    of extra decodes, which are the difference of the generated tokens of the two runs."""
    out = {}
    for k, v in pn["profile"].items():
        v1 = p1["profile"].get(k)
        if not v1 or v1["runs"] <= 0:
            continue
        extra = pn.get("gen_tokens", 0) - p1.get("gen_tokens", 0)  # the extra decodes: the token counts of the two runs (the run counters also include the prompt batches)
        if extra <= 0 or v["runs"] <= v1["runs"]:
            continue
        out[k] = {"ms_per_token": 1000 * (v["s"] - v1["s"]) / extra, "extra_decodes": extra}
    return out


def main():
    a = sys.argv[1:]
    if len(a) >= 4 and a[0] == "run":
        i = a.index("--")
        return run(a[1], a[2], a[3:i], a[i + 1:])
    if len(a) == 2 and a[0] == "parse":
        print(json.dumps(parse(open(a[1]).read()), indent=1))
        return 0
    if len(a) == 2 and a[0] == "bytes":
        cat = bytes_per_token(a[1])
        for k, v in sorted(cat.items(), key=lambda kv: -kv[1]):
            print("%-34s %9.1f MiB per token" % (k, v / 2**20))
        print("%-34s %9.1f MiB per token" % ("total", sum(cat.values()) / 2**20))
        return 0
    if len(a) == 3 and a[0] == "decode":
        d = decode_profile(json.load(open(a[1])), json.load(open(a[2])))
        for k, v in sorted(d.items(), key=lambda kv: -kv[1]["ms_per_token"]):
            print("%-30s %8.3f ms per token" % (k, v["ms_per_token"]))
        return 0
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
