#!/usr/bin/env python3
"""Round-trip test for tools/extract_steer.py."""
import math
import os
import struct
import subprocess
import sys
import tempfile


def write_dump(path, layers_data):
    with open(path, "wb") as f:
        for row in layers_data:
            f.write(struct.pack(f"<{len(row)}f", *row))


def parse_gguf_directions(path):
    raw = open(path, "rb").read()
    assert raw[:4] == b"GGUF", "bad GGUF magic"
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", raw, 4)
    assert ver == 3, f"unexpected version {ver}"
    pos = 24

    def rd_str():
        nonlocal pos
        (n,) = struct.unpack_from("<Q", raw, pos)
        pos += 8
        s = raw[pos : pos + n].decode("utf-8")
        pos += n
        return s

    for _ in range(n_kv):
        rd_str()
        (t,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        assert t == 8
        rd_str()

    tensors = []
    for _ in range(n_tensors):
        name = rd_str()
        (nd,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        assert nd == 1
        (ne0,) = struct.unpack_from("<Q", raw, pos)
        pos += 8
        ttype, off = struct.unpack_from("<IQ", raw, pos)
        pos += 12
        tensors.append((name, ne0, ttype, off))

    base = (pos + 31) & ~31
    out = {}
    for name, ne0, ttype, off in tensors:
        assert ttype == 0, f"expected F32, got {ttype}"
        vals = struct.unpack_from(f"<{ne0}f", raw, base + off)
        out[name] = vals
    return out


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(repo, "tools", "extract_steer.py")
    with tempfile.TemporaryDirectory() as td:
        # 3 layers, width=8, streams=4 (Qwen4-style), 2 tokens per layer
        pos_f = os.path.join(td, "pos.f32")
        neg_f = os.path.join(td, "neg.f32")
        out_g = os.path.join(td, "cv.gguf")

        # Token 0 is noise; token 1 (last token) carries the exact signal.
        pos_rows = [
            [9.0] * 32 + ([3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] * 4),
            [9.0] * 32 + ([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0] * 4),
            [9.0] * 32 + ([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0] * 4),
        ]
        neg_rows = [
            [-9.0] * 32 + ([0.0] * 32),
            [-9.0] * 32 + ([0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0] * 4),
            [-9.0] * 32 + ([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0] * 4),
        ]
        write_dump(pos_f, pos_rows)
        write_dump(neg_f, neg_rows)

        subprocess.run(
            [
                sys.executable,
                script,
                "--pos", pos_f,
                "--neg", neg_f,
                "--n-layer", "3",
                "--width", "8",
                "--streams", "4",
                "--tokens-per-layer", "2",
                "--layers", "0-2",
                "-o", out_g,
            ],
            check=True,
        )
        dirs = parse_gguf_directions(out_g)
        assert sorted(dirs.keys()) == ["direction.0", "direction.1", "direction.2"], dirs.keys()

        d0 = dirs["direction.0"]
        assert abs(d0[0] - 0.6) < 1e-6 and abs(d0[1] - 0.8) < 1e-6, d0
        assert abs(math.sqrt(sum(v * v for v in d0)) - 1.0) < 1e-6, d0

        d1 = dirs["direction.1"]
        assert abs(d1[2] - 1.0) < 1e-6 and abs(d1[0]) < 1e-6, d1

        # Equal pos/neg at layer 2 -> safe zero vector.
        d2 = dirs["direction.2"]
        assert all(v == 0.0 for v in d2), d2

    print("test_extract_steer: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
