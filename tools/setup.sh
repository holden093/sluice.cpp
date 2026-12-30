#!/bin/bash
# Sets up sluice on Ubuntu (docs/dev/build.md, "The setup script"; docs/runbook/setup.md): installs the packages that sluice was tested with and
# builds it from this source tree, or installs only the runtime packages. It shows every root command and asks before it runs one.
# Test: tests/test_setup.sh (ctest `setup`).
set -euo pipefail
unset CDPATH # with it, cd can go to another directory, and it prints the directory

# --- the pinned values: every version number of this script. A change here also changes tests/data/setup_*.txt, the manual commands in
# docs/runbook/setup.md, docs/dev/build.md, tools/package.sh and Containerfile.
os_id=ubuntu
os_version=26.04
machine=x86_64
oneapi=2026.2 # the release of Intel's compiler: its packages have it in their names, and the programs look for its directory
# package, version, route (both, or build only). Intel's packages ask for "this version or a later one" of each other, so each package of the
# compiler that the build or the programs use a file of is named here: a pin on one of them does not hold the others.
pins=(
    "intel-oneapi-compiler-dpcpp-cpp-runtime-2026.2 2026.2.1-990 both"       # libsycl
    "intel-oneapi-compiler-shared-runtime-2026.2 2026.2.1-990 both"          # libraries that the GPU adapters load
    "intel-oneapi-openmp-2026.2 2026.2.1-990 both"                           # the Level Zero adapters
    "intel-oneapi-umf-1.2 1.2.0-116 both"                                    # libumf
    "intel-oneapi-tcm-1.6 1.6.0-178 both"                                    # libhwloc
    "libze1 1.34.0-1~26.04~ppa1 both"                                        # the Level Zero loader
    "libze-intel-gpu1 26.40.40196.15-1~26.04~ppa1 both"                      # the GPU driver
    "libigc2 2.42.14-1~26.04 both"                                           # the driver needs it; for ocloc it generates the kernels
    "intel-oneapi-dpcpp-cpp-2026.2 2026.2.1-990 build"                       # icpx
    "intel-oneapi-compiler-dpcpp-cpp-common-2026.2 2026.2.1-990 build"       # the SYCL headers
    "intel-oneapi-compiler-shared-2026.2 2026.2.1-990 build"                 # tools and static libraries of icpx
    "intel-oneapi-compiler-shared-common-2026.2 2026.2.1-990 build"          # tools of icpx, sycl-ls
    "intel-ocloc 26.40.40196.15-1~26.04~ppa1 build"                          # compiles the GPU kernels
    "libze-dev 1.34.0-1~26.04~ppa1 build"                                    # the Level Zero headers
)
key_url=https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB
# all keys of that file, in its order
key_fingerprints='BF4385F91CA5FC005AB39E1C1A8497B11911E097 52ABD6E87E421793971873FFACFA9FC57E6C5DBE E1BA4ECEFB0656C61BF9794936B9569B3F1A1BC7 6113D31362A0D280FC025AAB640736427872A220 E9BF0AFC46D6E8B7DA5882F1BAC6F0C353D04109'
keyring=/usr/share/keyrings/oneapi-archive-keyring.gpg
intel_repo=apt.repos.intel.com/oneapi
intel_source="deb [signed-by=$keyring] https://$intel_repo all main"
ppa=kobuk-team/intel-graphics
# --- end of the pinned values

# From Ubuntu, in the version that it has: what this script needs, what both routes need, what the build needs
tools=(ca-certificates curl gnupg software-properties-common)
plain_both=(bubblewrap)                        # the sandbox of sluice-agent
plain_build=(cmake make gcc g++ git python3)   # git and python3: the tests, tools/package.sh and tools/sycl/kernel_compare.py
icpx_root=/opt/intel/oneapi/compiler/$oneapi
changes_kernels=(intel-oneapi-dpcpp-cpp-$oneapi intel-ocloc libigc2) # a new version of one of these can make other GPU kernels
programs=(sluice-server sluice-agent sluice-cli sluice-download)

usage() {
    cat << EOF
usage: tools/setup.sh [--route build|runtime] [--build-dir DIR] [--yes] [--allow-newer]
       tools/setup.sh --dry-run --route build|runtime

Sets up sluice on Ubuntu $os_version ($machine). It shows what it found, asks which route you want, shows every command that needs root, and
asks before it runs them.

  --route build     install the packages and build sluice from this source tree (the supported way)
  --route runtime   install only the runtime packages, for a tarball that you built with tools/package.sh on another machine of your own.
                    This script also works alone for this route, without the source tree. It downloads no sluice program: none is published
  --build-dir DIR   with --route build: build in DIR (default: build in the source tree)
  --yes             answer yes to every question; needs --route
  --allow-newer     take a newer version of a package when the tested one is not offered or a newer one is installed. That combination was
                    not tested. It never takes an older version, and it does not apply to the packages with $oneapi in their names
  --dry-run         print the commands that the route runs on a fresh Ubuntu $os_version, one per line, and run none; needs --route. sudo is
                    always shown; root does not need it
  -h, --help        print this text

The versions that sluice was tested with, which the script installs:
$(for pin in "${pins[@]}"; do read -r p v r <<< "$pin"; [ "$r" = both ] || p="$p (build)"; printf '  %-57s %s\n' "$p" "$v"; done)

Exit status:
  0  done, or nothing to do
  1  this machine cannot be used: another system or architecture, a CPU feature is missing (route build), not root and no sudo, no source
     tree (route build)
  2  wrong use
  3  not confirmed: you said no, or there is no terminal and --route or --yes is missing
  4  a version is not the pinned one
  5  a command failed (download, fingerprint, apt, cmake)
  6  the build directory cannot be used
EOF
}
say() { echo "$*" >&2; } # everything but the list of --dry-run and the help goes to the error output
stop() { say "error: ${*:2}"; exit "$1"; }
wrong_use() { say "error: $*"; say "tools/setup.sh --help prints the options"; exit 2; }

route= build_dir= yes=0 allow_newer=0 dry_run=0
while [ $# -gt 0 ]; do
    case $1 in
        --route | --build-dir)
            [ $# -ge 2 ] && [ -n "$2" ] || wrong_use "$1 needs a value"
            if [ "$1" = --route ]; then route=$2; else build_dir=$2; fi
            shift
            ;;
        --yes) yes=1 ;;
        --allow-newer) allow_newer=1 ;;
        --dry-run) dry_run=1 ;;
        -h | --help) usage; exit 0 ;;
        *) wrong_use "unknown option $1" ;;
    esac
    shift
done
case $route in '' | build | runtime) ;; *) wrong_use "unknown route $route (build or runtime)" ;; esac
[ -n "$route" ] || [ $yes -eq 0 ] || wrong_use "--yes needs --route"
[ -n "$route" ] || [ $dry_run -eq 0 ] || wrong_use "--dry-run needs --route"
[ "$route" != runtime ] || [ -z "$build_dir" ] || wrong_use "--build-dir is for the route build"
case $build_dir in '' | /*) ;; *) build_dir=$PWD/$build_dir ;; esac # before any cd
export HOME="${HOME:-/}"

# For the test only (docs/dev/testing.md, "The setup script"): a directory whose etc/ is READ in place of the real one, for os-release and the package
# sources. No command changes with it. It must hold a marker file, so that it cannot act by accident.
test_root=${SLUICE_TEST_ROOT:-}
[ -z "$test_root" ] || [ -f "$test_root/sluice-test-root" ] || stop 2 "SLUICE_TEST_ROOT is for the test of this script only, and $test_root has no file sluice-test-root. Unset it"

# --- 1. the system. The file is read as text, not run.
os_file=$test_root/etc/os-release
os_value() { sed -n "s/^$1=//p" "$os_file" 2> /dev/null | head -n 1 | tr -d "\"'"; }
found_id=$(os_value ID || true)
found_version=$(os_value VERSION_ID || true)
[ "$found_id $found_version" = "$os_id $os_version" ] ||
    stop 1 "this script is for Ubuntu $os_version only; this system is '${found_id:-unknown} ${found_version:-}'. The manual way: docs/runbook/setup.md"
[ "$(uname -m)" = "$machine" ] || stop 1 "sluice needs an $machine machine; this one is $(uname -m)"

# --- 2. the report
# The version of an installed package, or nothing.
installed() {
    local state version
    read -r state version <<< "$(LC_ALL=C dpkg-query -W -f='${db:Status-Status} ${Version}\n' "$1" 2> /dev/null | head -n 1 || true)"
    [ "$state" != installed ] || echo "$version"
}
newer() { dpkg --compare-versions "$1" gt "$2"; }

# The state of a CPU feature: yes, missing, or unknown without a gcc that knows it. /proc/cpuinfo does not name AVX-VNNI-INT8 or AVX-VNNI on every kernel that
# has it, so gcc is asked, in English: it can translate "enabled". The output goes to /dev/null because gcc otherwise makes a temporary file for it.
read_cpu() { cpu=$(LC_ALL=C gcc -march=native -Q --help=target -S -o /dev/null 2> /dev/null || true); }
features=("AVX2 -mavx2" "FMA -mfma" "F16C -mf16c" "AVX-VNNI-INT8 -mavxvnniint8" "AVX-VNNI -mavxvnni") # the names are those of src/cpu_check.c
feature_state() {
    case $(awk -v f="$1" '$1 == f { print $2 }' <<< "$cpu") in
        '[enabled]') echo yes ;;
        '[disabled]') echo missing ;;
        *) echo "not known yet (needs gcc)" ;;
    esac
}
cpu_with() { # STATE: the names of the features that have it
    local f names=
    for f in "${features[@]}"; do
        case $(feature_state "${f#* }") in "$1"*) names+="${names:+, }${f% *}" ;; esac
    done
    echo "$names"
}
refuse_old_cpu() {
    local f missing=
    for f in "AVX2 -mavx2" "FMA -mfma" "F16C -mf16c"; do
        [ "$(feature_state "${f#* }")" = missing ] && missing+="${missing:+, }${f% *}"
    done
    if [ "$(feature_state -mavxvnniint8)" = missing ] && [ "$(feature_state -mavxvnni)" = missing ]; then
        missing+="${missing:+, }AVX-VNNI-INT8 or AVX-VNNI"
    fi
    [ -z "$missing" ] || stop 1 "sluice needs a CPU with AVX2, FMA, F16C and (AVX-VNNI-INT8 or AVX-VNNI); missing here: $missing"
}

report() {
    local f node pin p v r have
    [ -z "$test_root" ] || say "note: SLUICE_TEST_ROOT is set (for tests only): the system and the package sources are read from $test_root"
    say "System:  Ubuntu $found_version, $machine"
    say "CPU:"
    for f in "${features[@]}"; do say "  ${f% *}: $(feature_state "${f#* }")"; done
    say "GPU:"
    have=
    for node in /dev/dri/renderD*; do
        [ -e "$node" ] || continue
        have=1
        if [ -r "$node" ] && [ -w "$node" ]; then
            say "  $node: you can read and write it"
        else
            say "  $node: you cannot read and write it (note: its group is $(stat -c %G "$node" 2> /dev/null || echo unknown))"
        fi
    done
    [ -n "$have" ] || say "  no /dev/dri/renderD* (note: without the GPU, sluice runs on the CPU, much slower)"
    say "Locked memory (ulimit -l): $(ulimit -l) (note: sluice locks the memory that it uses; if it warns that mlock2 failed, raise this limit)"
    say "Packages (the tested version, and what is installed):"
    for pin in "${pins[@]}"; do
        read -r p v r <<< "$pin"
        have=$(installed "$p")
        [ "$r" = both ] || r="route build only"
        say "  $p $v: ${have:-not installed}$([ "$r" = both ] || echo " ($r)")"
    done
    say ""
}
read_cpu
report

# --- 3. the route
ask() { # PROMPT: the answer in $answer; no terminal, or the end of the input, is not a yes
    [ -t 0 ] || stop 3 "not confirmed: there is no terminal to ask on. Give --route and --yes"
    printf '%s ' "$1" >&2
    read -r answer || { say ""; stop 3 "not confirmed"; }
}
confirm() { # QUESTION
    [ $yes -eq 0 ] || return 0
    ask "$1 [y/N]"
    case $answer in [yY] | [yY][eE][sS]) ;; *) stop 3 "not confirmed; nothing was changed by this step" ;; esac
}
if [ -z "$route" ]; then
    say "What do you want?"
    say "  1  install the packages and build sluice from this source tree (the supported way)"
    say "  2  install only the runtime packages, for a tarball that you built on another machine of your own"
    while [ -z "$route" ]; do
        ask "Route (1 or 2)?"
        case $answer in 1) route=build ;; 2) route=runtime ;; esac
    done
fi

# The commands. What --dry-run prints and what a run executes are the same strings, made here.
wanted=() # package=version of the pinned packages of the route
plain=("${plain_both[@]}")
for pin in "${pins[@]}"; do
    read -r p v r <<< "$pin"
    [ "$r" = both ] || [ "$route" = build ] || continue
    wanted+=("$p=$v")
done
[ "$route" = runtime ] || plain+=("${plain_build[@]}")

update='sudo apt-get update'
install='sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y'
# Sets `sources`: the commands before the installation of the packages. TOOLS: the missing packages of `tools`; INTEL, PPA: 1 to add that source.
source_commands() {
    sources=("$update")
    [ -z "$1" ] || sources+=("$install $1")
    if [ "$2" -eq 1 ]; then
        sources+=(
            # shellcheck disable=SC2016
            'work=$(mktemp -d)'
            "curl -fsSL -o \"\$work/intel.asc\" $key_url"
            "[ \"\$(gpg --homedir \"\$work\" --show-keys --with-colons \"\$work/intel.asc\" | awk -F: '\$1 == \"fpr\" { print \$10 }' | xargs)\" = '$key_fingerprints' ] || { echo 'error: this is not the key file of Intel that sluice knows' >&2; rm -f \"\$work/intel.asc\"; false; }"
            'gpg --homedir "$work" --dearmor -o "$work/intel.gpg" "$work/intel.asc"'
            "sudo install -m 644 \"\$work/intel.gpg\" $keyring"
            "echo '$intel_source' | sudo tee /etc/apt/sources.list.d/oneAPI.list"
            'rm -rf "$work"'
        )
    fi
    [ "$3" -eq 0 ] || sources+=("sudo add-apt-repository -y ppa:$ppa")
    [ "$2$3" = 00 ] || sources+=("$update")
}

# Sets the commands of the build. DIR: the build directory, as the commands name it.
build_commands() {
    local dir p
    printf -v dir %q "$1"
    enter="cd $(printf %q "$src")"
    # the clean environment and the compiler of tools/package.sh; the CPU is that of this machine
    configure="env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=\"\$HOME\" LC_ALL=C cmake -S . -B $dir -DCMAKE_BUILD_TYPE=Release -DSLUICE_SYCL_TARGET=intel_gpu_lnl_m -DCMAKE_CXX_COMPILER=$icpx_root/bin/icpx"
    compile="cmake --build $dir -j4"
    versions=()
    for p in "${programs[@]}"; do versions+=("$dir/$p --version"); done
}

if [ "$route" = build ]; then
    src=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
    [ -f "$src/CMakeLists.txt" ] && [ -f "$src/src/main.c" ] && [ -f "$src/tools/setup.sh" ] ||
        stop 1 "the route build needs the source tree of sluice, and this script is not in one ($src)"
    build_commands "${build_dir:-build}"
    build_path=${build_dir:-$src/build}
fi

if [ $dry_run -eq 1 ]; then
    source_commands "${tools[*]}" 1 1
    printf '%s\n' "${sources[@]}" "$install ${wanted[*]} ${plain[*]}"
    [ "$route" = runtime ] || printf '%s\n' "$enter" "$configure" "$compile" "${versions[@]}"
    exit 0
fi

work=
trap '[ -z "$work" ] || rm -rf "$work"' EXIT
is_root=0
[ "$(id -u)" -ne 0 ] || is_root=1
as_user() { if [ $is_root -eq 1 ]; then echo "${1//sudo /}"; else echo "$1"; fi; } # root runs the same commands without sudo
execute() {
    local line
    line=$(as_user "$1")
    say "+ $line"
    eval "$line" || stop 5 "this command failed: $line"
}

# --- the build directory, before any download
again=0
if [ "$route" = build ]; then
    refuse_old_cpu
    if [ -e "$build_path" ] || [ -L "$build_path" ]; then
        [ -d "$build_path" ] || stop 6 "$build_path is not a directory. Name another one with --build-dir"
        if [ -n "$(ls -A "$build_path")" ]; then
            cache() { sed -n "s/^$1:[A-Z]*=//p" "$build_path/CMakeCache.txt" 2> /dev/null || true; }
            home=$(cache CMAKE_HOME_DIRECTORY)
            [ -n "$home" ] && [ "$(cd "$home" 2> /dev/null && pwd -P)" = "$src" ] && [ "$(cache SLUICE_SYCL_LIB)" = "$icpx_root/lib/libsycl.so" ] ||
                stop 6 "$build_path is not empty and is not a build of this source tree with $icpx_root. Nothing in it was changed. Name another directory with --build-dir"
            again=1
        fi
    fi
fi

# --- 4. and 5. the packages: the versions, what is missing, the question, the installation
kernel_note() {
    [ "$route" = runtime ] || say "Other versions of the compiler, intel-ocloc or libigc2 can make other GPU kernels. Compare them with those of a build that was tested: tools/sycl/kernel_compare.py (docs/dev/build.md, \"The device compile\")."
}
newer_allowed() { [ $allow_newer -eq 1 ] && [[ $1 != *"$oneapi"* ]]; }
wrong_version() { # PACKAGE PINNED WHAT
    say "error: $1: sluice was tested with version $2, but $3."
    if [[ $1 == *"$oneapi"* ]]; then
        say "The option --allow-newer does not apply to this package: sluice needs this release of the compiler."
    elif [ $allow_newer -eq 1 ]; then
        say "The option --allow-newer takes only a newer version."
    else
        say "The option --allow-newer takes a newer version. That combination was not tested."
    fi
    kernel_note
    exit 4
}
untested() { say "note: $1 $2 is newer than the tested $3. This combination was not tested."; }

# Sets `missing`: the pinned packages of the route that are absent or older. Stops at one that is newer.
check_versions() {
    local w p v have
    missing=()
    for w in "${wanted[@]}"; do
        p=${w%%=*} v=${w#*=}
        have=$(installed "$p")
        if [ -z "$have" ]; then
            missing+=("$w")
        elif [ "$have" != "$v" ]; then
            if ! newer "$have" "$v"; then
                missing+=("$w")
            elif newer_allowed "$p"; then
                untested "$p" "$have" "$v"
            else
                wrong_version "$p" "$v" "$have is installed"
            fi
        fi
    done
}
# After apt-get update: is each version of `missing` offered? With --allow-newer the newest one takes its place when it is newer.
check_offered() {
    local i p v offered best o
    for i in "${!missing[@]}"; do
        p=${missing[i]%%=*} v=${missing[i]#*=}
        if ! offered=$(LC_ALL=C apt-cache madison "$p"); then
            stop 5 "apt-cache madison $p failed"
        fi
        offered=$(awk '{ print $3 }' <<< "$offered")
        ! grep -qxF -e "$v" <<< "$offered" || continue
        best=
        for o in $offered; do [ -n "$best" ] && ! newer "$o" "$best" || best=$o; done
        if [ -n "$best" ] && newer "$best" "$v" && newer_allowed "$p"; then
            untested "$p" "$best" "$v"
            missing[i]=$p=$best
        else
            wrong_version "$p" "$v" "the package sources offer ${best:-no version of it}"
        fi
    done
}
kernel_versions() { local p; for p in "${changes_kernels[@]}"; do echo "$p $(installed "$p")"; done; }
other_kernels() {
    say "error: $build_path holds a build, and $1 the compiler, intel-ocloc or libigc2. A build in it would overwrite the program that the new GPU kernels must be compared with."
    say "Name a new directory with --build-dir, and then compare the kernels: python3 tools/sycl/kernel_compare.py OLD NEW (docs/dev/build.md, \"The device compile\")."
    exit 6
}
# Does an active source of apt name this repository? NAME: its address without the scheme; WHERE: `start` when the address begins with it, `inside`
# when it stands after a "/". After NAME comes a "/" or the end of the address. The formats: the man page sources.list(5).
names_source() { # WHERE NAME
    local f format
    for f in "$test_root"/etc/apt/sources.list "$test_root"/etc/apt/sources.list.d/*.list "$test_root"/etc/apt/sources.list.d/*.sources; do
        [ -f "$f" ] || continue
        format=lines
        [[ $f != *.sources ]] || format=stanzas
        ! awk -v format=$format -v where="$1" -v name="$2" '
            function wanted(address) {
                if (where == "inside") return index(address "/", "/" name "/") > 0
                return sub(/^https?:\/\//, "", address) && index(address "/", name "/") == 1
            }
            function end_of_stanza(   w, n, i, deb, named, enabled) {
                n = split(value["types"], w)
                for (i = 1; i <= n; i++) if (w[i] == "deb") deb = 1
                n = split(value["uris"], w)
                for (i = 1; i <= n; i++) if (wanted(w[i])) named = 1
                enabled = tolower(value["enabled"]) # the whole value, as apt reads it: "no way" does not disable, a zero in any C spelling does
                gsub(/^[ \t]+|[ \t\r]+$/, "", enabled)
                if (deb && named && enabled !~ /^(no|false|without|off|disable|[+-]?(0[xb])?0+)$/) found = 1
                value["types"] = value["uris"] = value["enabled"] = field = ""
            }
            format == "lines" { # deb [options] address ...
                if ($1 != "deb") next
                sub(/^[ \t]*deb[ \t]+/, "")
                sub(/^\[[^]]*\][ \t]*/, "")
                if (wanted($1)) found = 1
                next
            }
            /^#/ { next }
            /^$/ { end_of_stanza(); next }
            /^[ \t]/ { value[field] = value[field] " " $0; next } # it continues the field
            { field = tolower($0); sub(/[ \t]*:.*/, "", field); sub(/^[^:]*:/, ""); value[field] = $0 }
            END { if (format == "stanzas") end_of_stanza(); exit !found }' "$f" || return 0
    done
    return 1
}

check_versions
missing_plain=()
for p in "${plain[@]}"; do [ -n "$(installed "$p")" ] || missing_plain+=("$p"); done
if [ $again -eq 1 ]; then
    for w in "${missing[@]}"; do
        for p in "${changes_kernels[@]}"; do [ "${w%%=*}" != "$p" ] || other_kernels "this run would change"; done
    done
    confirm "$build_path holds a build of this source tree. Build again in it?"
fi

if [ $((${#missing[@]} + ${#missing_plain[@]})) -eq 0 ]; then
    say "All packages are installed: nothing to install."
else
    add_intel=0 add_ppa=0
    for w in "${missing[@]}"; do case $w in intel-oneapi-*) add_intel=1 ;; *) add_ppa=1 ;; esac; done
    [ $add_intel -eq 0 ] || ! names_source start "$intel_repo" || add_intel=0
    [ $add_ppa -eq 0 ] || ! names_source inside "$ppa" || add_ppa=0
    missing_tools=
    if [ $((add_intel + add_ppa)) -gt 0 ]; then
        for p in "${tools[@]}"; do [ -n "$(installed "$p")" ] || missing_tools+="${missing_tools:+ }$p"; done
    fi
    source_commands "$missing_tools" $add_intel $add_ppa
    packages=("${missing[@]}" "${missing_plain[@]}")
    say "These commands install what is missing:"
    for line in "${sources[@]}" "$install ${packages[*]}"; do say "  $(as_user "$line")"; done
    say ""
    [ $is_root -eq 1 ] || command -v sudo > /dev/null || stop 1 "you are not root, and there is no sudo. Run this script as root, or install sudo"
    [ $allow_newer -eq 0 ] || say "note: --allow-newer: a newer version can take the place of a tested one. Such a combination was not tested."
    [ "$route" = runtime ] || [ $add_intel -eq 0 ] || say "On a fresh system this is a download of about 1 GB."
    confirm "Run these commands?"
    before=$(kernel_versions)
    for line in "${sources[@]}"; do execute "$line"; done
    check_offered
    packages=("${missing[@]}" "${missing_plain[@]}")
    execute "$install ${packages[*]}"
    # the check after the installation
    check_versions
    [ ${#missing[@]} -eq 0 ] || stop 4 "after the installation these packages do not have the tested version: ${missing[*]}"
    [ $again -eq 0 ] || [ "$(kernel_versions)" = "$before" ] || other_kernels "this run changed"
fi

# --- 6. the end of the route
if [ "$route" = runtime ]; then
    say ""
    say "The runtime packages are installed. Now unpack the tarball that you built with tools/package.sh, and start bin/sluice-server --version in its folder."
    exit 0
fi

read_cpu # gcc is there now
refuse_old_cpu
[ -z "$(cpu_with 'not known')" ] || stop 5 "gcc -march=native -Q --help=target does not tell the CPU features"
execute "$enter"
[ $again -eq 1 ] || execute "$configure"
execute "$compile"
for line in "${versions[@]}"; do execute "$line"; done
say ""
say "The programs are in $build_path: ${programs[*]}"
say "Next: get a model file (docs/models/supported-files.md), then follow docs/runbook/setup.md, \"First run\"."
