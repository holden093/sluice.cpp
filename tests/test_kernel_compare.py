#!/usr/bin/env python3
"""Unit tests for tools/sycl/kernel_compare.py, including --allow-unpaired when no kernel is in both programs."""
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "..", "tools", "sycl", "kernel_compare.py")
AOT = b"__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen"


def make_elf(sections):
    """Build a minimal little-endian ELF64 with the given [(name_bytes, type, body_bytes)] sections."""
    shstr = b"\0"
    name_offs = []
    for name, _, _ in sections:
        name_offs.append(len(shstr))
        shstr += name + b"\0"
    shstr_name = len(shstr)
    shstr += b".shstrtab\0"

    all_secs = [(0, 0, b"")] + [(off, kind, body) for off, (_, kind, body) in zip(name_offs, sections)]
    all_secs.append((shstr_name, 3, shstr))  # SHT_STRTAB

    eh_size = 64
    sh_ent = 64
    body_buf = bytearray()
    offsets = []
    for _, kind, body in all_secs:
        offsets.append(eh_size + len(body_buf))
        if kind != 8:
            body_buf += body
    sh_off = eh_size + len(body_buf)
    sh_count = len(all_secs)
    shstr_idx = sh_count - 1

    eh = bytearray(eh_size)
    eh[0:6] = b"\x7fELF\x02\x01"
    eh[6] = 1
    struct.pack_into("<Q", eh, 0x28, sh_off)
    struct.pack_into("<HHH", eh, 0x3A, sh_ent, sh_count, shstr_idx)

    sh = bytearray()
    for (name_off, kind, body), off in zip(all_secs, offsets):
        sh += struct.pack("<IIQQQQIIQQ", name_off, kind, 0, 0, off, len(body), 0, 0, 0, 0)
    return bytes(eh) + bytes(body_buf) + bytes(sh)


def make_aot_program(kernel_name):
    ze_info = (
        "kernels:\n"
        f"  - name: {kernel_name}\n"
        "    execution_env:\n"
        "      grf_count: 128\n"
        "      spill_size: 0\n"
    ).encode("ascii")
    inner = make_elf([
        (f".text.{kernel_name}".encode("ascii"), 1, b"\x00" * 16),
        (b".ze_info", 1, ze_info),
    ])
    return make_elf([(AOT, 1, inner)])


def run_tool(*args):
    return subprocess.run([sys.executable, "-I", TOOL, *args], capture_output=True, text=True)


def main():
    with tempfile.TemporaryDirectory(prefix="kc_test_") as d:
        a = os.path.join(d, "prog_a")
        b = os.path.join(d, "prog_b")
        c = os.path.join(d, "prog_c")
        with open(a, "wb") as f:
            f.write(make_aot_program("_ZTS1A"))
        with open(b, "wb") as f:
            f.write(make_aot_program("_ZTS1B"))
        with open(c, "wb") as f:
            f.write(make_aot_program("_ZTS1A"))

        # Disjoint kernels without --allow-unpaired: FAIL with "no kernel is in both programs".
        r = run_tool(a, b)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "no kernel is in both programs: nothing was compared" in r.stdout, r.stdout
        assert r.stdout.rstrip().splitlines()[-1] == "FAIL", r.stdout

        # Disjoint kernels WITH --allow-unpaired: still FAIL with "nothing was compared".
        r = run_tool("--allow-unpaired", a, b)
        assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
        assert "no kernel is in both programs: nothing was compared" in r.stdout, r.stdout
        assert r.stdout.rstrip().splitlines()[-1] == "FAIL", r.stdout
        assert "WARNING" not in r.stdout, r.stdout

        # Matching kernel: PASS.
        r = run_tool(a, c)
        assert r.returncode == 0, (r.returncode, r.stdout, r.stderr)
        assert r.stdout.rstrip().splitlines()[-1] == "PASS", r.stdout

    print("test_kernel_compare: PASS")


if __name__ == "__main__":
    main()
