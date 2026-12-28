#!/usr/bin/env python3
"""Extract an activation steering control vector from positive and negative layer dumps.

Computes normalized mean(positive) - mean(negative) per layer and writes a GGUF v3
control vector (`direction.<layer>` F32 tensors) compatible with `llama.cpp --control-vector`
and `sluice --steer`.

Input format:
  Each dump file is raw little-endian float32 data holding [n_layer][width] (or [n_layer][n_tok][width]
  when --tokens-per-layer is given, taking the last token of each layer).
  Pass one or more files for --pos and --neg (or directories containing *.bin / *.f32 files).

Pure Python standard library (no numpy required).
"""
import argparse
import glob
import math
import os
import struct
import sys

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_F32 = 0
GGUF_KV_STRING = 8
GGUF_DEFAULT_ALIGN = 32


def collect_files(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            found = sorted(
                f for ext in ("*.bin", "*.f32", "*.raw")
                for f in glob.glob(os.path.join(p, ext))
            )
            if not found:
                raise ValueError(f"no dump files (*.bin, *.f32, *.raw) found in directory: {p}")
            out.extend(found)
        elif os.path.isfile(p):
            out.append(p)
        else:
            raise ValueError(f"dump path not found: {p}")
    return out


def read_layer_dump(path, n_layer, width, tokens_per_layer, streams):
    raw = open(path, "rb").read()
    row_width = width * streams
    expected = n_layer * tokens_per_layer * row_width * 4
    if len(raw) != expected:
        raise ValueError(
            f"{path}: size {len(raw)} bytes does not match expected {expected} "
            f"(n_layer={n_layer}, tokens_per_layer={tokens_per_layer}, width={width}, streams={streams})"
        )
    vals = struct.unpack(f"<{n_layer * tokens_per_layer * row_width}f", raw)
    layers = []
    stride_layer = tokens_per_layer * row_width
    last_tok_off = (tokens_per_layer - 1) * row_width
    inv_s = 1.0 / streams
    for l in range(n_layer):
        start = l * stride_layer + last_tok_off
        if streams == 1:
            layers.append(vals[start : start + width])
        else:
            avg = [0.0] * width
            for s in range(streams):
                so = start + s * width
                for j in range(width):
                    avg[j] += vals[so + j]
            layers.append([v * inv_s for v in avg])
    return layers


def compute_directions(pos_files, neg_files, n_layer, width, tokens_per_layer, streams, layer_first, layer_last, normalize):
    if not pos_files or not neg_files:
        raise ValueError("need at least one positive and one negative dump file")
    pos_sum = [[0.0] * width for _ in range(n_layer)]
    neg_sum = [[0.0] * width for _ in range(n_layer)]

    for f in pos_files:
        ld = read_layer_dump(f, n_layer, width, tokens_per_layer, streams)
        for l in range(n_layer):
            acc = pos_sum[l]
            row = ld[l]
            for j in range(width):
                acc[j] += row[j]

    for f in neg_files:
        ld = read_layer_dump(f, n_layer, width, tokens_per_layer, streams)
        for l in range(n_layer):
            acc = neg_sum[l]
            row = ld[l]
            for j in range(width):
                acc[j] += row[j]

    inv_p = 1.0 / len(pos_files)
    inv_n = 1.0 / len(neg_files)
    directions = {}
    for l in range(layer_first, layer_last + 1):
        vec = [pos_sum[l][j] * inv_p - neg_sum[l][j] * inv_n for j in range(width)]
        if normalize:
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 1e-12:
                inv = 1.0 / norm
                vec = [v * inv for v in vec]
            else:
                vec = [0.0] * width
        directions[l] = vec
    return directions


def pack_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf_cv(out_path, directions, width, hint):
    layers = sorted(directions.keys())
    kvs = [("general.type", "controlvector"), ("controlvector.model_hint", hint)]
    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", GGUF_VERSION, len(layers), len(kvs))
    for k, v in kvs:
        buf += pack_str(k)
        buf += struct.pack("<I", GGUF_KV_STRING)
        buf += pack_str(v)

    tensor_data = bytearray()
    for l in layers:
        offset = len(tensor_data)
        buf += pack_str(f"direction.{l}")
        buf += struct.pack("<IQ", 1, width)
        buf += struct.pack("<IQ", GGUF_TYPE_F32, offset)
        vec = directions[l]
        tensor_data += struct.pack(f"<{width}f", *vec)
        pad = (-len(tensor_data)) % GGUF_DEFAULT_ALIGN
        if pad:
            tensor_data += b"\x00" * pad

    hdr_pad = (-len(buf)) % GGUF_DEFAULT_ALIGN
    if hdr_pad:
        buf += b"\x00" * hdr_pad

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(buf)
        f.write(tensor_data)


def parse_range(s, n_layer):
    if not s:
        return 0, n_layer - 1
    if "-" in s:
        a_s, b_s = s.split("-", 1)
        a, b = int(a_s), int(b_s)
    else:
        a = b = int(s)
    if a < 0 or b < a or b >= n_layer:
        raise ValueError(f"layer range {s!r} out of bounds for n_layer={n_layer}")
    return a, b


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build a GGUF control vector from positive/negative layer dumps.")
    ap.add_argument("--pos", nargs="+", required=True, help="Positive layer dump files or directories")
    ap.add_argument("--neg", nargs="+", required=True, help="Negative layer dump files or directories")
    ap.add_argument("--n-layer", type=int, required=True, help="Number of layers in each dump")
    ap.add_argument("--width", type=int, required=True, help="Hidden width per stream (n_embd)")
    ap.add_argument("--streams", type=int, default=1, help="Residual streams per token (4 for Qwen4 --dump-layers; averaged)")
    ap.add_argument("--tokens-per-layer", type=int, default=1, help="Rows per layer in each dump (uses last row)")
    ap.add_argument("--layers", default="", help="Inclusive layer range A-B to emit (default: all layers)")
    ap.add_argument("--model-hint", default="qwen4exp", help="GGUF controlvector.model_hint metadata string")
    ap.add_argument("--no-normalize", action="store_true", help="Do not unit-normalize output vectors")
    ap.add_argument("-o", "--output", required=True, help="Output GGUF control-vector path")
    args = ap.parse_args(argv)

    if args.n_layer <= 0 or args.width <= 0 or args.streams <= 0 or args.tokens_per_layer <= 0:
        ap.error("--n-layer, --width, --streams, and --tokens-per-layer must be positive")
    l0, l1 = parse_range(args.layers, args.n_layer)
    pos_files = collect_files(args.pos)
    neg_files = collect_files(args.neg)
    dirs = compute_directions(
        pos_files, neg_files, args.n_layer, args.width, args.tokens_per_layer, args.streams, l0, l1, not args.no_normalize
    )
    write_gguf_cv(args.output, dirs, args.width, args.model_hint)
    print(f"wrote {len(dirs)} direction tensors (width={args.width}, layers={l0}-{l1}) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
