#!/bin/bash
# The guards of a compiler update (BLT B3, docs/dev/build.md "The device compile"; no model, no GPU). One case a ctest entry:
#   kernel_compare  the tool tools/sycl/kernel_compare.py on the built programs and on copies of sluice with single bytes changed: PASS for a
#                   copy (with the warning that every kernel is byte-equal) and for a change of the words after a kernel's end; FAIL for a host
#                   program, the same file twice, kernels without a partner, an image that cannot be read (also on both sides), a changed byte
#                   of code (also in a kernel without the known end), spill size, argument, relocation or constant data.
#   device_compiler the build notices another version of icpx, ocloc or libigc: cmake/device_compiler.cmake with stand-in programs writes its file
#                   for a new version of each and leaves it alone otherwise; and the build's own make files run it at every build and make every
#                   src/sycl object depend on the file. (That a build then compiles all 11 units again was measured by hand: docs/dev/testing.md.)
# Usage: tests/test_device_compile.sh <kernel_compare|device_compiler> <build dir> <aot|jit|none>   (only an ahead-of-time build has finished kernels: else skipped, 77)
set -u
here=$(cd "$(dirname "$0")" && pwd)
case=${1:-}; mode=${3:-}
[ -n "${2:-}" ] && [ -d "$2" ] || { echo "usage: test_device_compile.sh <case> <build dir> <aot|jit|none>" >&2; exit 2; }
build=$(cd "$2" && pwd)
. "$here/isolate_config.sh"
. "$here/clean_dumps.sh"
export LC_ALL=C
if [ "$mode" != aot ]; then echo "a $mode build has no ahead-of-time device code: skipped"; exit 77; fi
work=$build/device_compile_$case
fresh_dir "$build" "$work"
failed=0
check() { # description, command...
    local what=$1
    shift
    if "$@"; then echo "ok   $what"; else echo "FAIL $what"; failed=1; fi
}

kernel_compare() {
    local tool=$here/../tools/sycl/kernel_compare.py s=$build/sluice n m name out rc u
    # The test's own reading of a program (not the tool's): the number of kernel names in its device section, and copies with one change.
    cat > "$work/fixture.py" <<'EOF'
import re, struct, sys
prog, kind = sys.argv[1:3]
d = bytearray(open(prog, 'rb').read())
def sections(base):
    sh, = struct.unpack_from('<Q', d, base + 0x28); es, n, si = struct.unpack_from('<HHH', d, base + 0x3a)
    s = [struct.unpack_from('<IIQQQQ', d, base + sh + i * es) for i in range(n)]; t = base + s[si][4]
    return [(bytes(d[t + x[0]:d.index(b'\0', t + x[0])]).decode(), base + x[4], x[5]) for x in s]
name, start, size = next(x for x in sections(0) if x[0].startswith('__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen'))
if kind == 'count':
    print(len(set(re.findall(rb'\.text\.(_ZTS[^\0]+)\0', bytes(d[start:start + size]))))); sys.exit()
images = []; at = d.find(b'\x7fELF\x02\x01', start, start + size)
while at >= 0: images.append(at); at = d.find(b'\x7fELF\x02\x01', at + 4, start + size)
if kind == 'last': d[images[-1] + 1] ^= 1; images = []               # the last image is no longer found
for im in images:
    secs = sections(im); k = next((x for x in secs if x[0].startswith('.text._ZTS')), None)
    if k is None: continue
    ident = bytes.fromhex('610010802042010000000000'); words = [p for p in range(k[1], k[1] + k[2], 16) if d[p:p + 12] == ident]
    if kind == 'code': d[k[1] + 12] ^= 1; break                     # the immediate of the first instruction
    if kind == 'after-end': d[words[-1] + 12] ^= 1; break           # an identifier word after the end of the thread
    if kind == 'constant':
        c = next((x for x in secs if x[0] == '.data.global' and x[2]), None)
        if c is None: continue
        d[c[1]] ^= 1; break
    if kind == 'padding': d[k[1] + k[2] - 1] ^= 1; break            # the zero padding after them
    if kind == 'image': d[im + 1] ^= 1; break                       # the whole image is no longer found
    if kind == 'table': d[im + 0x3a] ^= 1; break                    # its section table is no longer readable
    if kind == 'no-end': d[words[0] + 2] ^= 1; break                # the first word after the end is not the known one
    if kind == 'relocation':
        r = next((x for x in secs if x[0].startswith('.rel.text._ZTS') and x[2]), None)
        if r is None: continue
        d[r[1]] ^= 1; k = (r[0][4:],); break                        # the place that the first relocation patches
    z = next(x for x in secs if x[0] == '.ze_info'); text = bytes(d[z[1]:z[1] + z[2]])
    m = re.search({'spill': rb'\n      spill_size: +(\d)', 'argument': rb'\n        offset: +(\d)'}[kind], text)
    if m:                                                            # the record of the kernel that the line belongs to
        p = z[1] + m.start(1); d[p] = ord('1') if d[p] != ord('1') else ord('2')
        k = [('.text.' + re.findall(rb'\n  - name: +(\S+)', text[:m.start()])[-1].decode(),)]; k = k[0]; break
else:
    if kind != 'last': sys.exit('no place for the change ' + kind)
    k = ('.text.',)
open(sys.argv[3], 'wb').write(d); print(k[0][6:])
EOF
    run() { out=$(python3 -I "$tool" "$@" 2>&1); rc=$?; }  # the tool's output in $out, its exit status in $rc
    says() { grep -qE -- "$1" <<< "$out"; }
    last() { [ "$(tail -n 1 <<< "$out")" = "$1" ]; }
    result() { # description, PASS|FAIL
        check "$1: the last line is $2" last "$2"
        if [ "$2" = PASS ]; then check "$1: exit status 0" test $rc -eq 0; else check "$1: exit status 1" test $rc -eq 1; fi
        [ "$2" = PASS ] || check "$1: no byte-equal warning with FAIL" test -z "$(grep WARNING <<< "$out")"
        [ $failed -eq 0 ] || echo "$out" | tail -n 8
    }
    n=$(python3 -I "$work/fixture.py" "$s" count)
    check "sluice has kernels ($n)" test "$n" -gt 0

    cp "$s" "$work/copy"
    run "$s" "$work/copy"
    result "a copy of sluice" PASS
    check "a copy of sluice: all $n kernels compared" says "^kernels compared: +$n\$"
    check "a copy of sluice: warns that every kernel is byte-equal" says '^WARNING: .*byte-equal.*build from nothing'

    run "$s" "$build/test_sampler"
    result "a host program as NEW" FAIL
    check "a host program: says no device image" says 'test_sampler: no device image'
    run "$build/test_sampler" "$build/sluice-agent"
    result "two host programs (nothing to compare)" FAIL

    run "$s" "$s"
    result "the same path twice" FAIL
    check "the same path: says so" says 'the same file'
    ln -s "$s" "$work/link"
    run "$s" "$work/link"
    result "a link to the same file" FAIL

    m=$(python3 -I "$work/fixture.py" "$build/test_sycl_mem" count)
    check "test_sycl_mem carries kernels of its own ($m, sluice $n)" test "$m" -gt "$n"
    run "$build/test_sycl_mem" "$s"
    result "kernels without a partner" FAIL
    check "without a partner: $((m - n)) only in OLD" says "^only in OLD: +$((m - n))\$"
    run --allow-unpaired "$build/test_sycl_mem" "$s"
    result "kernels without a partner, --allow-unpaired" PASS
    check "--allow-unpaired: the $n paired kernels compared" says "^kernels compared: +$n\$"
    run --allow-unpaired "$s" "$build/test_sampler"
    result "a host program, --allow-unpaired" FAIL

    differs() { # change, what the tool must call it
        name=$(python3 -I "$work/fixture.py" "$s" "$1" "$work/changed")
        run "$s" "$work/changed"
        result "one changed byte ($1)" FAIL
        check "$1: one kernel differs" says '^kernels differing: +1$'
        check "$1: names the kernel and says '$2'" grep -qxF -- "  differs in $2: $name" <<< "$out"
    }
    differs code code
    differs padding code
    differs spill spills
    differs argument arguments
    differs relocation constants
    python3 -I "$work/fixture.py" "$s" constant "$work/changed" > /dev/null
    run "$s" "$work/changed"
    result "one changed byte (constant data)" FAIL
    check "constant data: seen as such" says '^  in constants: +[1-9]'
    check "constant data: nothing else differs" says '^  in code: +0$'
    python3 -I "$work/fixture.py" "$s" after-end "$work/changed" > /dev/null
    run "$s" "$work/changed"
    result "a changed word after the end of a kernel" PASS
    check "after the end: no byte-equal warning" test -z "$(grep WARNING <<< "$out")"
    python3 -I "$work/fixture.py" "$s" image "$work/changed" > /dev/null
    run "$s" "$work/changed"
    result "one image not readable" FAIL
    check "one image not readable: said" says '^not readable: +0 in OLD, 1 in NEW'
    run --allow-unpaired "$s" "$work/changed"
    result "one image not readable in NEW, --allow-unpaired" FAIL
    run --allow-unpaired "$work/changed" "$s"
    result "one image not readable in OLD, --allow-unpaired" FAIL
    for u in image table last; do
        python3 -I "$work/fixture.py" "$s" $u "$work/changed" > /dev/null
        cp "$work/changed" "$work/copy"
        run "$work/changed" "$work/copy"
        result "the same image not readable on both sides ($u)" FAIL
        check "both sides ($u): said" says '^not readable: +1 in OLD, 1 in NEW'
        run --allow-unpaired "$work/changed" "$work/copy"
        result "the same on both sides ($u), --allow-unpaired" FAIL
    done

    name=$(python3 -I "$work/fixture.py" "$s" no-end "$work/copy")
    python3 -I "$work/fixture.py" "$work/copy" code "$work/changed" > /dev/null
    run "$work/copy" "$work/changed"
    result "one changed code byte in a kernel without the known end" FAIL
    check "without the known end: compared whole" says '^compared whole: +1 '
    check "without the known end: names the kernel" grep -qxF -- "  differs in code: $name" <<< "$out"

    run "$s" "$work/no-such-file"
    result "a missing program" FAIL
    check "a missing program: named" says 'no-such-file: cannot read it'
}

device_compiler() {
    local f=$work/versions.txt u n=0 before
    mkdir "$work/bin"
    printf '#!/bin/bash\nif [ "$1" = --version ]; then echo "icpx $(cat %s/icpx.v)"; echo more; else echo " \\"%s/bin/ocloc\\" \\"-file\\"" >&2; fi\n' "$work" "$work" > "$work/bin/icpx"
    printf '#!/bin/bash\necho "$(cat %s/ocloc.v)"\n' "$work" > "$work/bin/ocloc"
    printf '#!/bin/bash\necho "	libigc.so.2 (libc6,x86-64) => %s/$(cat %s/igc.v)"\n' "$work" "$work" > "$work/bin/ldconfig"
    chmod +x "$work"/bin/*
    echo 1.0 > "$work/icpx.v"; echo 2.0 > "$work/ocloc.v"; echo libigc.so.2.3 > "$work/igc.v"
    versions() { cmake -DICPX="$work/bin/icpx" -DTARGET=t -DLDCONFIG="$work/bin/ldconfig" -DOUT="$f" -P "$here/../cmake/device_compiler.cmake" > "$work/out" 2>&1; }
    old() { touch -d '2020-01-01 00:00:00' "$f"; before=$(stat -c %Y "$f"); }
    written() { [ "$(stat -c %Y "$f")" != "$before" ]; }
    kept() { ! written; }
    versions
    check "the three versions are recorded" test "$(cat "$f")" = "$(printf 'icpx: icpx 1.0\nocloc: 2.0\nlibigc: libigc.so.2.3')"
    old; versions
    check "the same versions: the file is not touched" kept
    touch "$work/bin/ocloc"; versions
    check "a newer program file with the same version: not touched" kept
    for u in "icpx 1.1" "ocloc 2.1" "igc libigc.so.2.4"; do
        old; echo "${u#* }" > "$work/${u%% *}.v"; versions
        check "another version of ${u%% *}: the file is written" written
        check "  and names it" grep -qF -- "${u#* }" "$f"
        check "  and the build says so" grep -qF 'the device compiler changed' "$work/out"
    done
    rm "$work/bin/ocloc"; versions
    check "no ocloc: no failure, recorded" grep -qx 'ocloc: not found' "$f"

    check "the build has its version file" grep -qE '^ocloc: .*[0-9]' "$build/device_compiler.txt"
    if [ ! -f "$build/CMakeFiles/sluicecore.dir/build.make" ]; then echo "not make files: the build's rules are not checked"; return; fi
    for u in "$here"/../src/sycl/*.cpp; do
        n=$((n + 1)); u=$(basename "$u")
        check "$u depends on the version file" grep -qE "^CMakeFiles/sluicecore\.dir/src/sycl/$u\.o: (.*/)?device_compiler\.txt\$" "$build/CMakeFiles/sluicecore.dir/build.make"
    done
    check "src/sycl has units ($n)" test $n -gt 0
    check "the version file's rule runs at every build" grep -qE '^device_compiler\.txt: device_compiler_check$' "$build/CMakeFiles/sluicecore.dir/build.make"
    check "nothing makes device_compiler_check" test ! -e "$build/device_compiler_check"
    check "the rule runs the script" grep -qF 'cmake/device_compiler.cmake' "$build/CMakeFiles/sluicecore.dir/build.make"
}

case $case in
device_compiler) device_compiler ;;
kernel_compare) kernel_compare ;;
*) echo "unknown case '$case'" >&2; exit 2 ;;
esac
[ $failed -eq 0 ] || { echo "$case: FAIL"; exit 1; }
clean_dumps "$build" "$work"
echo "$case: PASS"
