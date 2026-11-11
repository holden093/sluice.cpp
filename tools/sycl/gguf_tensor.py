#!/usr/bin/env python3
"""Print dims, type and absolute file offset of one GGUF tensor.
Usage: gguf_tensor.py <file.gguf> <tensor name>"""
import struct
import sys

f = open(sys.argv[1], 'rb')


def rd(fmt):
    return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))


def rstr():
    n, = rd('Q')
    return f.read(n).decode()


def rval(t):
    simple = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    if t in simple:
        return rd(simple[t])[0]
    if t == 8:
        return rstr()
    if t == 9:
        et, = rd('I')
        n, = rd('Q')
        return [rval(et) for _ in range(n)]
    raise SystemExit('unknown value type %d' % t)


assert f.read(4) == b'GGUF'
ver, = rd('I')
nt, nk = rd('QQ')
align = 32
for _ in range(nk):
    k = rstr()
    t, = rd('I')
    v = rval(t)
    if k == 'general.alignment':
        align = v
tensors = []
for i in range(nt):
    name = rstr()
    nd, = rd('I')
    dims = rd('Q' * nd)
    ty, off = rd('IQ')
    tensors.append((name, dims, ty, off))
data_start = (f.tell() + align - 1) // align * align
for name, dims, ty, off in tensors:
    if name == sys.argv[2]:
        print(name, 'dims', list(dims), 'type', ty, 'offset', data_start + off)
        break
else:
    raise SystemExit('tensor not found')
