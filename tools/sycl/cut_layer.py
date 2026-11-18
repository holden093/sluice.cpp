#!/usr/bin/env python3
"""Cuts one layer out of an engine --dump-experts file (raw int32; layers 0..38 of a prompt batch of n tokens, each token's 8
routed expert ids, layer-major) into a fixture for tests/test_sycl_kernels.cpp.
Usage: cut_layer.py dump.i32 n layer out.i32
The committed fixture: cut_layer.py docs/roadmap/sycl-evidence/Y2/round-2/experts-1314.i32 1314 18 tests/data/experts-l18-1314.i32
(the dump came from: build/sluice -m models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --tokens build/bench/long.ids --warm-tokens 1314 -n 1 --temp 0
-c 131072 -b 2048 --cache-mib 8192 --dump-experts dump.i32)"""
import sys
src, n, layer, dst = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
data = open(src, "rb").read()
size = n * 8 * 4
assert 0 <= layer < 39 and len(data) >= (layer + 1) * size, "dump too short"
open(dst, "wb").write(data[layer * size:(layer + 1) * size])
print("wrote %s: layer %d, %d tokens, %d bytes" % (dst, layer, n, size))
