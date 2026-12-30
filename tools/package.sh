#!/bin/bash
# Makes the tarball of the precompiled programs (docs/dev/build.md, "The package"): a build from nothing with fixed options, its install, checks of
# what was installed, and a tar with fixed names, owner, modes and times. Test: tests/test_package.sh (ctest `package`).
set -euo pipefail
unset CDPATH # with it, cd can go to another directory, and it prints the directory

oneapi=2026.2 # the version of the oneAPI compiler; the programs look for its runtime in the directories of `rpath`
target=linux-x86_64-lunarlake

icpx=/opt/intel/oneapi/compiler/$oneapi/bin/icpx
rpath=/opt/intel/oneapi/compiler/$oneapi/lib:/opt/intel/oneapi/umf/latest/lib:/opt/intel/oneapi/tcm/latest/lib
build_targets=(sluice-server sluice-agent sluice-download)
programs=(sluice-server sluice-agent sluice-cli sluice-download)

usage() {
    cat << EOF
usage: tools/package.sh [--cpu-only] [BUILD_DIR]

Builds sluice-server, sluice-agent (with sluice-cli symlink), and sluice-download from nothing in BUILD_DIR (default: build/package in the source tree) and makes
BUILD_DIR/sluice-VERSION-$target.tar.gz. BUILD_DIR must be empty or absent.
Needs $icpx.

The project publishes no binary: docs/dev/build.md, "The package".

  --cpu-only   build without the GPU part and without oneAPI, and add -cpu to the name. For the test \`package\` only: its programs do not use the GPU.
  -h, --help   print this text

SOURCE_DATE_EPOCH: the time of the files in the tarball (seconds since 1970; default: the time of the last commit).
SLUICE_TEST_LAUNCHER: a prefix for the starts of the programs, for a machine that cannot run them (docs/dev/testing.md).
EOF
}
stop() { echo "error: $*" >&2; exit 1; }

cpu_only=0
build=
for arg in "$@"; do
    case $arg in
        --cpu-only) cpu_only=1 ;;
        -h | --help) usage; exit 0 ;;
        -*) usage >&2; exit 2 ;;
        *) [ -z "$build" ] || { usage >&2; exit 2; }; build=$arg ;;
    esac
done
src=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
build=${build:-$src/build/package}
if [ -e "$build" ]; then
    [ -d "$build" ] || stop "$build is not a directory"
    [ -z "$(ls -A "$build")" ] || stop "$build is not empty: the package is always built from nothing. Delete the directory or name another one"
fi

# the source tree is a git checkout of its own (a copy of the tree inside another checkout is not)
is_git() { [ "$(git -C "$src" rev-parse --show-toplevel 2> /dev/null)" = "$src" ]; }
epoch=${SOURCE_DATE_EPOCH:-}
if [ -z "$epoch" ]; then
    is_git || stop "SOURCE_DATE_EPOCH is not set and $src is not a git checkout: there is no date for the files of the tarball. Set SOURCE_DATE_EPOCH"
    epoch=$(git -C "$src" log -1 --format=%ct)
fi
[[ $epoch =~ ^[0-9]+$ ]] || stop "SOURCE_DATE_EPOCH is '$epoch', not a number of seconds"

mkdir -p "$build"
build=$(cd "$build" && pwd -P)

# cmake and the compilers see the same environment whatever the caller's shell has
clean() { env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="${HOME:-/}" LC_ALL=C "$@"; }

options=(-DCMAKE_BUILD_TYPE=Release -DSLUICE_MARCH=lunarlake -DSLUICE_PACKAGE=ON)
if [ $cpu_only -eq 1 ]; then
    options+=(-DSLUICE_SYCL=OFF)
    target+=-cpu
else
    [ -x "$icpx" ] || stop "the compiler $icpx is not installed"
    options+=(-DSLUICE_SYCL_TARGET=intel_gpu_lnl_m -DCMAKE_CXX_COMPILER="$icpx")
fi
clean cmake -S "$src" -B "$build" "${options[@]}"
clean cmake --build "$build" -j4 --target "${build_targets[@]}"

version=$(sed -n 's/^CMAKE_PROJECT_VERSION:STATIC=//p' "$build/CMakeCache.txt")
[ -n "$version" ] || stop "$build/CMakeCache.txt has no CMAKE_PROJECT_VERSION"
name=sluice-$version-$target
stage=$build/stage/$name
clean cmake --install "$build" --prefix "$stage"
sed "s/@VERSION@/$version/g" "$src/tools/package_README.txt" > "$stage/README"

# the checks
list=$src/tools/package_files.txt
(cd "$stage" && find . ! -type d | sed 's|^\./||' | LC_ALL=C sort) > "$build/package_files.found"
LC_ALL=C sort "$list" > "$build/package_files.wanted"
missing=$(LC_ALL=C comm -23 "$build/package_files.wanted" "$build/package_files.found" | tr '\n' ' ')
extra=$(LC_ALL=C comm -13 "$build/package_files.wanted" "$build/package_files.found" | tr '\n' ' ')
[ -z "$missing$extra" ] || stop "the installed files are not those of $list. Missing: ${missing:-none }. Not in the list: ${extra:-none }"

for p in "${programs[@]}"; do
    file=$stage/bin/$p
    if [ "$p" = sluice-cli ]; then
        [ -L "$file" ] && [ "$(readlink "$file")" = "sluice-agent" ] ||
            stop "bin/sluice-cli is not a relative symlink to sluice-agent"
    else
        for path in "$src" "$build"; do
            if grep -qaF -e "$path" "$file"; then stop "bin/$p holds a path of the build machine: $path"; fi
        done
    fi
    # SLUICE_TEST_LAUNCHER is a prefix of several words
    # shellcheck disable=SC2086
    printed=$(timeout 60 ${SLUICE_TEST_LAUNCHER:-} "$file" --version < /dev/null) || stop "bin/$p --version failed"
    [ "$printed" = "$p $version" ] || stop "bin/$p --version prints '$printed', not '$p $version'"
    if [ $cpu_only -eq 0 ] && [ "$p" != sluice-cli ]; then
        wanted=$rpath
        case $p in sluice-agent|sluice-download) wanted= ;; esac
        found=$(readelf -d "$file" | sed -n -E 's/.*\((RPATH|RUNPATH)\).*\[(.*)\]$/\2/p')
        [ "$found" = "$wanted" ] || stop "bin/$p has the RPATH '$found', not '$wanted'"
    fi
done

tarball=$build/$name.tar.gz
tar --sort=name --format=gnu --owner=0 --group=0 --numeric-owner --mode=u=rwX,go=rX --mtime="@$epoch" -C "$build/stage" -cf - "$name" | gzip -n > "$tarball"

echo
echo "tarball: $tarball"
echo "size:    $(stat -c %s "$tarball") bytes"
echo "sha256:  $(sha256sum "$tarball" | cut -d' ' -f1)"
[ $cpu_only -eq 0 ] || echo "This CPU-only tarball is for the test \`package\` only: its programs do not use the GPU."
if is_git && [ -n "$(git -C "$src" status --porcelain)" ]; then
    echo "warning: $src has changes that are not committed: this tarball is not the state of a commit" >&2
fi
