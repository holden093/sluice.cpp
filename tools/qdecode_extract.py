#!/usr/bin/env python3
"""Q4.12k-a: copy the raw bytes of named tensors out of a GGUF file (header read only, the data by offset), so a big model never has to be copied whole.

usage: qdecode_extract.py FILE OUTDIR NAME [NAME ...]
Writes OUTDIR/<NAME>.<TYPE>.raw for each tensor (consecutive blocks of the tensor's type, as stored) and prints "NAME TYPE bytes". `qdecode_check raw TYPE FILE` reads them.
"""
import struct
import sys

T = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
     16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16"}
# elements per block and bytes per block, for the types an expert tensor can have
BLK = {"Q4_K": (256, 144), "IQ3_S": (256, 110), "IQ3_XXS": (256, 98), "IQ2_S": (256, 82), "IQ2_XS": (256, 74), "IQ2_XXS": (256, 66), "IQ1_M": (256, 56), "IQ1_S": (256, 50)}


def main():
    path, outdir, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    f = open(path, "rb")

    def rd(fmt):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

    def rstr():
        n, = rd("<Q")
        return f.read(n).decode()

    def val(t):
        if t == 8:
            return rstr()
        if t == 9:
            et, n = rd("<IQ")
            return [val(et) for _ in range(n)]
        return rd({0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t])[0]

    _, _, nt, nkv = rd("<4sIQQ")
    align = 32
    for _ in range(nkv):
        k = rstr()
        t, = rd("<I")
        v = val(t)
        if k == "general.alignment":
            align = v
    tensors = {}
    for _ in range(nt):
        name = rstr()
        nd, = rd("<I")
        dims = rd("<" + "Q" * nd)
        ty, off = rd("<IQ")
        tensors[name] = (T.get(ty, str(ty)), dims, off)
    data = (f.tell() + align - 1) // align * align
    for n in names:
        ty, dims, off = tensors[n]
        elems = 1
        for d in dims:
            elems *= d
        be, bb = BLK[ty]
        size = elems // be * bb
        f.seek(data + off)
        with open(f"{outdir}/{n}.{ty}.raw", "wb") as o:
            left = size
            while left:
                b = f.read(min(left, 1 << 24))
                if not b:
                    sys.exit("short read")
                o.write(b)
                left -= len(b)
        print(n, ty, size)


main()
