#!/usr/bin/env python3
"""Writes the router matrices of every layer (blk.N.ffn_gate_inp.weight, F32 [2048 x 256] in qwen35moe) of a GGUF file, one after the other, to OUT (E5.9 micro-benchmarks).
Usage: router_dump.py MODEL.gguf OUT.bin   (80 MiB for the 40 layers of Qwen3.6-35B-A3B). The real type and size are checked: anything but F32 stops the tool."""
import struct
import sys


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
        key = s()
        t = struct.unpack("<I", f.read(4))[0]
        if key == "general.alignment" and t == 4:
            align = struct.unpack("<I", f.read(4))[0]
        else:
            skip(t)
    out = {}
    for _ in range(nt):
        n = s()
        nd = struct.unpack("<I", f.read(4))[0]
        ne = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        ty, off = struct.unpack("<IQ", f.read(12))
        out[n] = (ne, ty, off)
    return f, out, (f.tell() + align - 1) // align * align


def main():
    f, t, data = tensors(sys.argv[1])
    o = open(sys.argv[2], "wb")
    n = 0
    while n < 40 and f"blk.{n}.ffn_gate_inp.weight" in t:  # the 41st (the MTP head) has another type
        ne, ty, off = t[f"blk.{n}.ffn_gate_inp.weight"]
        if ty != 0 or ne != (2048, 256):
            raise SystemExit(f"layer {n}: type {ty} dims {ne}: not F32 2048 x 256")
        f.seek(data + off)
        o.write(f.read(2048 * 256 * 4))
        n += 1
    print(f"{n} router matrices, {n * 2048 * 256 * 4 / 2**20:.0f} MiB, F32 2048 x 256 each")


if __name__ == "__main__":
    main()
