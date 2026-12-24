#!/bin/bash
# BLT B1: only the programs that run SYCL kernels carry device code. cmake/device_link.cmake writes LIST (link_classes.txt in the build
# directory): one line per program that links sluicecore, "<class> <file> <target> <built-by-all>", class device or host. MODE is the build:
#   aot  (SLUICE_SYCL_TARGET set): every device program has a non-empty ahead-of-time image section __CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen*,
#        every host program has no __CLANG_OFFLOAD_BUNDLE__sycl* section at all;
#   jit  (SLUICE_SYCL_TARGET empty): the same with a non-empty JIT image section __CLANG_OFFLOAD_BUNDLE__sycl-spir64;
#   none (-DSLUICE_SYCL=OFF): no program has any such section.
# In the aot and jit modes the shipped programs sluice and sluice-server must carry their image whatever their line's class says
# (a wrong list entry must not ship a sluice that crashes at its first kernel); sluice-agent does not link sluicecore and is not listed.
# The section is what the program carries; the image comes from the link (icpx -fsycl), so a host program linked with the device
# link again, or a device program that lost it, fails here. A program built by `all` must exist; one outside `all` (bf16_own_bench) is
# checked only when it was built. Needs readelf (binutils).
# BLT B2: in the aot and jit modes it also reads COMMANDS (compile_commands.json) and checks the compile of every src/sycl unit
# (docs/dev/build.md, "The device compile"). Every kernels*.cpp unit keeps -fp-model=precise and -foffload-fp32-prec-div/-sqrt, and
# the device -cc1 of the compiler's own dry run (-###) ends with -fgpu-rdc. aot: the device code is compiled and linked at the unit's
# compile (-fno-sycl-rdc, then -Xclang -fgpu-rdc): the dry run must show the device link (sycl-post-link) and, for every kernels*.cpp
# unit, ocloc called with -ze-fp32-correctly-rounded-divide-sqrt (the option the two precision flags give; ocloc runs at the compile,
# not at the link). jit: no unit has -fno-sycl-rdc (it gains nothing there). No other source file has it in either mode.
# Needs python3. Usage: tests/check_link_classes.sh LIST MODE [COMMANDS]
build=$(cd "$(dirname "$1")" && pwd)
. "$(dirname "$0")/isolate_config.sh"
list=$1; mode=$2; commands=$3
[ -f "$list" ] || { echo "FAIL: no class list $list (written by cmake/device_link.cmake at configure)"; exit 1; }
case $mode in aot|jit|none) ;; *) echo "FAIL: mode '$mode' is not aot, jit or none"; exit 1 ;; esac
command -v readelf > /dev/null || { echo "FAIL: readelf not found (binutils)"; exit 1; }
fail=0; n=0; nd=0; nh=0; skipped=0
if [ "$mode" != none ]; then
    [ -n "$commands" ] && [ -f "$commands" ] || { echo "FAIL: no compile commands '$commands' (CMAKE_EXPORT_COMPILE_COMMANDS)"; exit 1; }
    python3 -I - "$commands" "$mode" "$(cd "$(dirname "$0")/../src/sycl" && pwd)" <<'EOF' || fail=1
import glob, json, os, shlex, subprocess, sys
cc, mode, srcdir = sys.argv[1:4]
units = sorted(os.path.basename(p) for p in glob.glob(srcdir + '/*.cpp'))
seen = {}; bad = 0
def fail(msg):
    global bad; bad = 1; print('FAIL:', msg)
for e in json.load(open(cc)):
    f = e['file']; w = shlex.split(e['command']) if 'command' in e else e['arguments']
    if os.path.dirname(os.path.realpath(f)) != os.path.realpath(srcdir):
        if '-fno-sycl-rdc' in w: fail(f'{f}: compiled with -fno-sycl-rdc: the option is only for the src/sycl units (cmake/device_link.cmake)')
        continue
    u = os.path.basename(f); seen[u] = seen.get(u, 0) + 1
    if '-fsycl' not in w: fail(f'{u}: compiled without -fsycl'); continue
    if mode == 'jit':
        if '-fno-sycl-rdc' in w: fail(f'{u}: compiled with -fno-sycl-rdc in a jit build (it is for ahead-of-time builds: cmake/device_link.cmake)')
    elif '-fno-sycl-rdc' not in w:
        fail(f'{u}: compiled without -fno-sycl-rdc: its device code would be compiled again at every device link (cmake/device_link.cmake)'); continue
    if mode == 'aot' and not any(w[j] == '-Xclang' and w[j + 1] == '-fgpu-rdc' for j in range(w.index('-fno-sycl-rdc') + 1, len(w) - 1)):
        fail(f'{u}: no "-Xclang -fgpu-rdc" after -fno-sycl-rdc: the device code of 28 kernels would compile to other code (BLT B2, docs/dev/build.md)')
    if mode == 'aot' and not any(x.startswith('-fsycl-targets=') for x in w): fail(f'{u}: no ahead-of-time target (-fsycl-targets=) in an aot build')
    kern = u.startswith('kernels')
    if kern:
        for o in ('-fp-model=precise', '-foffload-fp32-prec-div', '-foffload-fp32-prec-sqrt'):
            if o not in w: fail(f'{u}: {o} is missing from the compile of a kernel unit (the device compile happens here)')
    r = subprocess.run(w + ['-###'], cwd=e['directory'], capture_output=True, text=True)
    dry = [shlex.split(l) for l in (r.stdout + r.stderr).splitlines() if l.startswith(' "')]
    dev = [a for a in dry if '-cc1' in a and '-fsycl-is-device' in a]
    if r.returncode != 0 or not dev: fail(f'{u}: the dry run (-###) of its compile failed or shows no device -cc1 (rc {r.returncode})'); continue
    for a in dev:
        last = [x for x in a if x in ('-fgpu-rdc', '-fno-gpu-rdc')]
        if not last or last[-1] != '-fgpu-rdc': fail(f'{u}: the device -cc1 ends with {last[-1] if last else "no rdc option"}, not -fgpu-rdc')
    if mode == 'aot' and not any(os.path.basename(a[0]) == 'sycl-post-link' for a in dry): fail(f'{u}: no device link (sycl-post-link) in its compile')
    if mode == 'aot' and kern:
        oc = [a for a in dry if os.path.basename(a[0]) == 'llvm-foreach' and any(os.path.basename(x) == 'ocloc' for x in a)]
        if not any('-ze-fp32-correctly-rounded-divide-sqrt' in a[a.index('-options') + 1] for a in oc if '-options' in a):
            fail(f'{u}: ocloc is not given -ze-fp32-correctly-rounded-divide-sqrt at its compile (-foffload-fp32-prec-div/-sqrt)')
for u in units:
    if seen.get(u, 0) == 0: fail(f'src/sycl/{u} has no compile command')
how = 'with their device link (-fno-sycl-rdc, -Xclang -fgpu-rdc)' if mode == 'aot' else 'without -fno-sycl-rdc'
if not bad: print(f'ok: {len(seen)} src/sycl units compiled {how}; precise math on the '
                  f'{sum(1 for u in seen if u.startswith("kernels"))} kernel units' + (', ocloc with correctly rounded division and sqrt' if mode == 'aot' else ''))
sys.exit(bad)
EOF
fi
while read -r cls file target inall; do
    [ -n "$cls" ] || continue
    if [ ! -f "$file" ]; then
        if [ "$inall" = 0 ]; then skipped=$((skipped + 1)); continue; fi
        echo "FAIL: $target ($cls) is built by all but $file is missing"; fail=1; continue
    fi
    n=$((n + 1))
    secs=$(readelf -SW "$file" 2>/dev/null) || { echo "FAIL: readelf cannot read $file"; fail=1; continue; }
    # "name size" of every SYCL device-image section
    img=$(awk '{for (i = 1; i <= NF; i++) if ($i ~ /^__CLANG_OFFLOAD_BUNDLE__sycl/) { print $i, $(i + 4); break }}' <<<"$secs")
    shipped=0
    case $target in sluice|sluice-server) [ "$mode" != none ] && shipped=1 ;; esac
    want=""
    if [ "$mode" = aot ]; then want='^__CLANG_OFFLOAD_BUNDLE__sycl-spir64_gen'; fi
    if [ "$mode" = jit ]; then want='^__CLANG_OFFLOAD_BUNDLE__sycl-spir64 '; fi
    if [ $shipped = 1 ] && [ "$cls" != device ]; then
        echo "FAIL: shipped program $target is listed as $cls: sluice and sluice-server must be in SLUICE_DEVICE_PROGRAMS (cmake/device_link.cmake)"; fail=1
    fi
    if { [ "$cls" = device ] || [ $shipped = 1 ]; } && [ "$mode" != none ]; then
        nd=$((nd + 1))
        if ! awk -v w="$want" '($0 " ") ~ w && $2 !~ /^0+$/ {ok = 1} END {exit !ok}' <<<"$img"; then
            echo "FAIL: ${cls/host/shipped} program $target has no $mode device image (sections: ${img:-none}); is it linked with sluice_device (cmake/device_link.cmake)?"; fail=1
        fi
    elif [ "$cls" = device ] || [ "$cls" = host ]; then
        [ "$cls" = host ] && nh=$((nh + 1))
        if [ -n "$img" ]; then
            echo "FAIL: $cls program $target carries a device image ($(tr '\n' ' ' <<<"$img")) in a $mode build: it is linked with the device link"; fail=1
        fi
    else
        echo "FAIL: unknown class '$cls' for $target"; fail=1
    fi
done < "$list"
[ "$n" -gt 0 ] || { echo "FAIL: no program checked"; exit 1; }
[ $fail -eq 0 ] || exit 1
echo "ok: $n programs ($mode build): $nd device programs with their image, $nh host programs without a device image; $skipped outside all and not built"
