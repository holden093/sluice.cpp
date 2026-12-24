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
# checked only when it was built. Needs readelf (binutils). Usage: tests/check_link_classes.sh LIST MODE
build=$(cd "$(dirname "$1")" && pwd)
. "$(dirname "$0")/isolate_config.sh"
list=$1; mode=$2
[ -f "$list" ] || { echo "FAIL: no class list $list (written by cmake/device_link.cmake at configure)"; exit 1; }
case $mode in aot|jit|none) ;; *) echo "FAIL: mode '$mode' is not aot, jit or none"; exit 1 ;; esac
command -v readelf > /dev/null || { echo "FAIL: readelf not found (binutils)"; exit 1; }
fail=0; n=0; nd=0; nh=0; skipped=0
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
