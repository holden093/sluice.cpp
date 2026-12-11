#!/usr/bin/env python3
"""Makes a header-only GGUF (no tensors) from a model file: it copies general.architecture and every tokenizer.* key.
It opens the model read-only and reads only the header (about 12 MB of a file of tens of GB); it never copies a tensor.
The token_type array is put at an offset divisible by 4 with a padding key, because the engine reads it as int32_t (finding 1).
usage: extract_vocab.py MODEL.gguf OUT.gguf"""
import hashlib, struct, sys

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

def read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        sys.exit("short read")
    return b

def read_value(f, t):
    """returns the raw bytes of a value of type t, as the file stores it"""
    if t == 8:
        n = read_exact(f, 8)
        return n + read_exact(f, struct.unpack("<Q", n)[0])
    if t == 9:
        head = read_exact(f, 12)
        el, n = struct.unpack("<IQ", head)
        out = [head]
        if el == 8:
            for _ in range(n):
                out.append(read_value(f, 8))
        else:
            out.append(read_exact(f, SIZES[el] * n))
        return b"".join(out)
    return read_exact(f, SIZES[t])

def main(src, dst):
    kept = []
    with open(src, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", read_exact(f, 24))
        if magic != 0x46554747 or version != 3:
            sys.exit("not a GGUF v3 file")
        for _ in range(n_kv):
            klen = struct.unpack("<Q", read_exact(f, 8))[0]
            key = read_exact(f, klen)
            t = struct.unpack("<I", read_exact(f, 4))[0]
            val = read_value(f, t)
            if key == b"general.architecture" or key.startswith(b"tokenizer."):
                kept.append((key, t, val))
        header_end = f.tell()
    items = []
    for key, t, val in kept:
        if key == b"tokenizer.ggml.token_type":
            # the padding key: its value is 0..3 bytes, chosen so that the array's data starts at a multiple of 4
            before = 24 + sum(8 + len(k) + 4 + len(v) for k, _, v in items)
            pad = 0
            while (before + 8 + 11 + 4 + 8 + pad + 8 + len(key) + 4 + 12) % 4:
                pad += 1
            items.append((b"general.pad", 8, struct.pack("<Q", pad) + b"x" * pad))
        items.append((key, t, val))
    out = bytearray(struct.pack("<IIQQ", 0x46554747, 3, 0, len(items)))
    for key, t, val in items:
        out += struct.pack("<Q", len(key)) + key + struct.pack("<I", t) + val
    with open(dst, "wb") as g:
        g.write(out)
    print("%s: header of %d bytes read, %d keys kept, %d bytes written, sha256 %s" % (src, header_end, len(items), len(out), hashlib.sha256(out).hexdigest()))

main(sys.argv[1], sys.argv[2])
