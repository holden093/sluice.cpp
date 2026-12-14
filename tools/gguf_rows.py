"""Q4.10k-d-draft: reads BF16 rows of a GGUF by offset (never the whole file) and writes them as raw float32 (the inputs of tests/test_sycl_pack.cpp, SYCL_PACK_REAL).
usage: gguf_rows.py GGUF OUT_PREFIX [N_IN [ROWS]]   (defaults 2048 and 512)
Writes OUT_PREFIX.a.f32 (the first ROWS rows of the first BF16 tensor with N_IN values a row and at least ROWS rows) and OUT_PREFIX.b.f32 (the same from the second such tensor) and prints their names.
antirez file: gguf_rows.py FILE.gguf /path/antirez; the tiny BF16 file: gguf_rows.py tiny-bf16.gguf /path/tiny 512 64. Only the rows are read (a seek and ROWS * N_IN * 2 bytes a tensor); the model is never copied."""
import struct, sys
NIN = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
MINR = int(sys.argv[4]) if len(sys.argv) > 4 else 512
f = open(sys.argv[1], "rb")
rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
assert f.read(4) == b"GGUF"
ver, nt, nkv = rd("IQQ")
def rstr():
    n, = rd("Q"); return f.read(n).decode("utf-8", "replace")
def skipval(t):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sizes: f.read(sizes[t])
    elif t == 8: rstr()
    elif t == 9:
        et, n = rd("IQ")
        for _ in range(n): skipval(et)
    else: raise SystemExit("kv type %d" % t)
align = 32
for _ in range(nkv):
    k = rstr(); t, = rd("I")
    if k == "general.alignment": align, = rd("I")
    else: skipval(t)
tens = []
for _ in range(nt):
    name = rstr(); nd, = rd("I"); dims = rd("Q" * nd); ty, off = rd("IQ")
    tens.append((name, dims, ty, off))
base = (f.tell() + align - 1) // align * align
got = 0
for name, dims, ty, off in tens:
    if ty == 30 and len(dims) == 2 and dims[0] == NIN and dims[1] >= MINR:
        f.seek(base + off)
        raw = f.read(MINR * NIN * 2)
        out = bytearray(len(raw) * 2)
        out[2::4] = raw[0::2]
        out[3::4] = raw[1::2]
        open("%s.%s.f32" % (sys.argv[2], "ab"[got]), "wb").write(out)
        print(name, dims, "rows 0..%d" % (MINR - 1) + " -> %s.%s.f32" % (sys.argv[2], "ab"[got]))
        got += 1
        if got == 2: break
