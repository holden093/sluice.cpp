#!/usr/bin/env python3
"""Compare the GPU kernels of two programs of ahead-of-time builds, to see whether an update of the compiler changed them
(docs/dev/build.md, "The device compile"; tests/test_device_compile.sh).

Usage: kernel_compare.py [--allow-unpaired] OLD_PROGRAM NEW_PROGRAM

Reads the programs only; needs Python 3 and nothing else. The last line is PASS (exit status 0) or FAIL (1; a wrong command line: 2).
FAIL: the two are the same file; a program has no finished device image or no kernel; a kernel differs; a kernel is in one program only
(not with --allow-unpaired, for two different programs); a part of the device section cannot be read as an image.

A program of an ahead-of-time build holds its device code in the section __CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen: ELF images, each with
one section .text.<kernel> a kernel and one record of all its kernels (.ze_info, YAML text). Kernels are paired by name. They differ in
  code       any byte of .text.<kernel>, except the four identifier words after the end of the thread (below)
  size       the length of .text.<kernel>
  spills     spill_size of the record: bytes of registers spilled to memory
  arguments  any other line of the kernel's record: arguments and their layout, registers, SIMD width, buffers
  constants  the relocations of the kernel, or the constant data of its image (counted for every kernel of the image: which kernel reads it is not known)
The identifier words: after its last instruction (a send with the end-of-thread bit) the compiler writes four moves of a 32-bit number to
the null register, then zeros. They are never executed, and the numbers depend on the module around the kernel. Only the four numbers
are left out. A kernel without this known end is compared whole. Not compared: the embedded SPIR-V, the symbol tables, the
notes, the build options, the version line of .ze_info and the names of argument types (kernels_misc_info): none of them is kernel code or data."""
import argparse
import os
import re
import struct
import sys

AOT = '__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen'
JIT = '__CLANG_OFFLOAD_BUNDLE__sycl-spir64'
MAGIC = b'\x7fELF\x02\x01'  # ELF64, little-endian
IDENT = bytes.fromhex('610010802042010000000000')  # mov (16) null:ud <32-bit number>: the first 12 of the 16 bytes
KINDS = ('code', 'size', 'spills', 'arguments', 'constants')


class Bad(Exception):
    """The program cannot be compared."""


def elf_sections(data):
    """[(name, type, bytes, link, info)] of an ELF64 file or image at the start of data; None if its section table is not readable."""
    if data[:6] != MAGIC or len(data) < 64:
        return None
    table, = struct.unpack_from('<Q', data, 0x28)
    entry, count, names = struct.unpack_from('<HHH', data, 0x3a)
    if entry != 64 or not names < count or table + entry * count > len(data):
        return None
    heads = [struct.unpack_from('<IIQQQQIIQQ', data, table + i * entry) for i in range(count)]
    strings = heads[names][4]
    out = []
    for name, kind, _, _, offset, size, link, info, _, _ in heads:
        end = data.find(b'\0', strings + name)
        body = data[offset:offset + size] if kind != 8 else b''  # 8: NOBITS
        if end < 0 or (kind != 8 and len(body) != size):
            return None
        out.append((data[strings + name:end].decode('latin1'), kind, body, link, info))
    return out


def image_end(data):
    table, = struct.unpack_from('<Q', data, 0x28)
    entry, count = struct.unpack_from('<HH', data, 0x3a)
    return table + entry * count


def without_identifiers(code):
    """The code with the four identifier numbers set to zero; None when the kernel does not end in the known way."""
    pos = end = 0
    while pos + 8 <= len(code):  # an instruction has 16 bytes, or 8 when its compaction bit (29) is set
        word, = struct.unpack_from('<Q', code, pos)
        pos += 8 if word >> 29 & 1 else 16
        if word & 0x7f in (0x31, 0x32) and word >> 34 & 1:  # send, sendc; the end-of-thread bit
            end = pos
    tail = code[end:]
    if end == 0 or len(tail) < 64 or any(tail[i:i + 12] != IDENT for i in range(0, 64, 16)):
        return None
    return code[:end] + (IDENT + bytes(4)) * 4 + tail[64:]


def records(text):
    """{kernel: its lines} of the "kernels:" part of a .ze_info text."""
    out, part, lines = {}, None, None
    for line in text.splitlines():
        if re.match(r'\S', line):
            part, lines = line.split(':')[0], None
        elif part == 'kernels':
            start = re.match(r'  - name: +(\S+)', line)
            if start:
                lines = out[start[1].strip('\'"')] = []
            elif lines is not None:
                lines.append(line.rstrip())
    return out


def constants(sections, kernel):
    """The relocations of a kernel with the names of their symbols, and the constant data of its image."""
    out = []
    for name, kind, body, link, _ in sections:
        if name not in ('.rel.text.' + kernel, '.rela.text.' + kernel) or kind not in (4, 9):
            continue
        symbols = sections[link][2]
        strings = sections[sections[link][3]][2]
        step = 24 if kind == 4 else 16  # RELA, REL
        for at in range(0, len(body), step):
            offset, info = struct.unpack_from('<QQ', body, at)
            addend = body[at + 16:at + step]
            sym, _, _, _, value, size = struct.unpack_from('<IBBHQQ', symbols, (info >> 32) * 24)
            label = strings[sym:strings.index(b'\0', sym)]
            out.append((offset, info & 0xffffffff, addend, label, value, size))
    return tuple(sorted(out)), tuple(sorted((s[0], s[2]) for s in sections if s[0].startswith('.data')))


def load(path):
    """A program's kernels, {name: [a copy: dict of raw, masked, size, spills, arguments, constants]}, and the parts of its device section
    that cannot be read, [text]. The images fill the section, with a few zero bytes between them: anything else is an unreadable image."""
    try:
        with open(path, 'rb') as f:
            program = f.read()
    except OSError as e:
        raise Bad(f'{path}: cannot read it: {e.strerror}') from e
    sections = elf_sections(program)
    if sections is None:
        raise Bad(f'{path}: not a 64-bit ELF program')
    images = [s[2] for s in sections if s[0].startswith(AOT)]
    if not images:
        jit = any(s[0].startswith(JIT) for s in sections)
        raise Bad(f'{path}: no device image ' + ('finished ahead of time: a program of a JIT build, whose kernels are compiled at run time'
                                                 if jit else '(a host program, or a CPU-only build)'))
    kernels, unreadable = {}, []

    def between(bundle, start, end):
        part = bundle[start:end]
        if part.strip(b'\0'):
            names = len(set(re.findall(rb'\.text\.(_Z[^\0]+)\0', part)))
            unreadable.append(f'{path}: {len(part)} bytes at {start} of the device section are not a readable image'
                              + (f' ({names} kernel names in them)' if names else ''))

    for bundle in images:
        at, done = bundle.find(MAGIC), 0  # done: the end of the last image read
        while at >= 0:
            image = bundle[at:]
            parts = elf_sections(image)
            if parts is None:
                at = bundle.find(MAGIC, at + 1)
                continue
            between(bundle, done, at)
            texts = [(s[0][6:], s[2]) for s in parts if s[0].startswith('.text.') and s[0] != '.text.Intel_Symbol_Table_Void_Program']
            info = records('\n'.join(s[2].decode('latin1') for s in parts if s[0] == '.ze_info'))
            for name, code in texts:
                if name not in info:
                    raise Bad(f'{path}: the kernel {name} has no record in .ze_info')
                kernels.setdefault(name, []).append({
                    'raw': code, 'masked': without_identifiers(code), 'size': len(code),
                    'spills': tuple(l for l in info[name] if l.strip().startswith('spill_size:')),
                    'arguments': tuple(l for l in info[name] if not l.strip().startswith('spill_size:')),
                    'constants': constants(parts, name)})
            done = at + image_end(image)
            at = bundle.find(MAGIC, done)
        between(bundle, done, len(bundle))
    if not kernels:
        raise Bad('\n'.join([f'{path}: 0 kernels in its device images'] + unreadable))
    return kernels, unreadable


def values(copies, kind):
    if kind == 'code':
        return {c['raw'] if c['masked'] is None else c['masked'] for c in copies}
    return {c[kind] for c in copies}


def detail(kind, old, new):
    """What differs, in one line."""
    if kind == 'size':
        return f'{"/".join(map(str, sorted(old)))} -> {"/".join(map(str, sorted(new)))} bytes'
    if kind == 'spills':
        show = [' '.join(sorted({l.split(':')[1].strip() for t in side for l in t})) or '0' for side in (old, new)]
        return f'{show[0]} -> {show[1]} bytes'
    if kind == 'arguments':
        a, b = sorted(old)[0], sorted(new)[0]
        lines = [f'{x.strip()} -> {y.strip()}' for x, y in zip(a, b) if x != y]
        return f'{len(a)} and {len(b)} lines; first: {lines[0]}' if lines else f'{len(a)} and {len(b)} lines'
    if kind == 'code':
        a, b = sorted(old)[0], sorted(new)[0]
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        return f'first at byte {first}'
    return 'relocations or constant data'


def compare(old_path, new_path, allow_unpaired):
    if os.path.exists(old_path) and os.path.exists(new_path) and os.path.samefile(old_path, new_path):
        raise Bad(f'{old_path} and {new_path} are the same file: a program compared with itself says nothing')
    problems = []
    sides = []
    for path in (old_path, new_path):
        try:
            sides.append(load(path))
        except Bad as e:
            problems.append(str(e))
    if problems:
        raise Bad('\n'.join(problems))
    (old, old_bad), (new, new_bad) = sides
    paired = sorted(set(old) & set(new))
    only = [sorted(set(old) - set(new)), sorted(set(new) - set(old))]
    differing, equal, whole = {}, 0, 0
    for name in paired:
        a, b = old[name], new[name]
        whole += any(c['masked'] is None for c in a + b)
        equal += {c['raw'] for c in a} == {c['raw'] for c in b}
        kinds = [k for k in KINDS if values(a, k) != values(b, k)]
        if kinds:
            differing[name] = [(k, detail(k, values(a, k), values(b, k))) for k in kinds]
    print(f'OLD: {old_path}: {len(old)} kernels\nNEW: {new_path}: {len(new)} kernels')
    print(f'kernels compared:  {len(paired)}\nkernels differing: {len(differing)}')
    for kind in KINDS:
        print(f'  in {kind + ":":11}{sum(any(k == kind for k, _ in d) for d in differing.values())}')
    print(f'only in OLD:       {len(only[0])}\nonly in NEW:       {len(only[1])}')
    print(f'byte-equal:        {equal} (also the identifier words after the end of the kernel)')
    if old_bad or new_bad:
        print(f'not readable:      {len(old_bad)} in OLD, {len(new_bad)} in NEW: kernels may be missing from this comparison')
        for text in old_bad + new_bad:
            print(f'  {text}')
    if whole:
        print(f'compared whole:    {whole} (no known end: every byte counts)')
    for name, kinds in differing.items():
        print(f'  differs in {", ".join(k for k, _ in kinds)}: {name}')
        for kind, text in kinds:
            print(f'      {kind}: {text}')
    for side, names in zip(('OLD', 'NEW'), only):
        for name in names:
            print(f'  only in {side}: {name}')
    if not paired:
        raise Bad('no kernel is in both programs: nothing was compared')
    ok = not differing and not old_bad and not new_bad and (allow_unpaired or not any(only))
    if ok and equal == len(paired) and not any(only):
        print('WARNING: every kernel is byte-equal. After an update of the compiler or of ocloc this can mean that the rebuild kept the old '
              'kernels: build from nothing and compare again (docs/dev/build.md, "The device compile"). A rebuild with the same compiler gives it too.')
    return ok


def main():
    p = argparse.ArgumentParser(description='Compare the GPU kernels of two programs of ahead-of-time builds.')
    p.add_argument('--allow-unpaired', action='store_true', help='kernels that only one program has are no failure (two different programs)')
    p.add_argument('old', metavar='OLD_PROGRAM')
    p.add_argument('new', metavar='NEW_PROGRAM')
    a = p.parse_args()
    try:
        ok = compare(a.old, a.new, a.allow_unpaired)
    except Bad as e:
        print(e)
        ok = False
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
