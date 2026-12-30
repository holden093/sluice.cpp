#!/bin/bash
# tools/setup.sh (docs/dev/build.md, "The setup script"): its lists of commands, its refusals, its questions and its exit statuses. Nothing is
# installed: every program that could change the system or use the network is a stub in the first directory of PATH, and the script reads the system
# and the package sources from a made-up root (SLUICE_TEST_ROOT). The script deletes its own temporary directory: `start_script`, the one place that
# starts it, first makes sure that HOME, TMPDIR and the current directory are throwaway directories of this test. No model, no GPU, no compiler, no network, no root, and the machine need not be Ubuntu. What this test cannot see: docs/dev/testing.md, "The setup script".
# Usage: tests/test_setup.sh BUILD_DIR
unset CDPATH # with it, cd can go to another directory and print it
unset LC_ALL # the gcc stub answers in another language unless the script itself asks for this one
build=$(cd "$1" && pwd) || exit 1
src=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
. "$src/tests/isolate_config.sh"
script=$src/tools/setup.sh
work=$build/setup_work
rm -rf "$work"
mkdir -p "$work" || exit 1
work=$(cd "$work" && pwd -P)
[ -x "$script" ] || { echo "FAIL: there is no program tools/setup.sh"; exit 1; }
mkdir -p "$work/stubs" "$work/home/Documents" "$work/tmp" "$work/alone" "$work/elsewhere" "$work/links" || exit 1
for d in home home/Documents tmp elsewhere; do echo "kept in $d" > "$work/$d/marker"; done # no run may touch these

fail=0
check() { # WHAT STATUS
    if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi
}

# The lists, written by hand; the test takes none from the script. In the list of the build, @SOURCE@ stands for the source tree.
sed "s|@SOURCE@|$(printf '%q' "$src" | sed 's/[&|\\]/\\&/g')|" "$src/tests/data/setup_build.txt" > "$work/build.want"
cp "$src/tests/data/setup_runtime.txt" "$work/runtime.want"
# "package version" of what a list installs; a package without a pinned version gets the version 1
versions() { sed -n 's/^sudo env .* apt-get install -y //p' "$1" | tr ' ' '\n' | sed -e 's/=/ /' -e '/ /!s/$/ 1/'; }

# The stubs. Each records its call in $CALLS and fails.
# env too: the configure command starts cmake with a PATH of its own, past the stub of cmake.
for p in sudo env apt-get apt apt-cache add-apt-repository curl wget gpg cmake podman docker install tee; do
    printf '#!/bin/bash\necho "%s $*" >> "$CALLS"\nexit 97\n' "$p" > "$work/stubs/$p"
done
# These only answer. dpkg-query: the packages of the file $INSTALLED ("package version", or "package version state" for another state than installed). gcc: a CPU with every feature, or without those of $LACKS.
cat > "$work/stubs/dpkg-query" << 'EOF'
#!/bin/bash
awk -v p="${@: -1}" '$1 == p { print (NF > 2 ? $3 : "installed") " " $2; found = 1 } END { exit !found }' "$INSTALLED"
EOF
# With $GCC_LATER it is absent until the package gcc is in $INSTALLED; with $OLD_GCC it knows no feature. Like gcc, it speaks the user's language.
cat > "$work/stubs/gcc" << 'EOF'
#!/bin/bash
[ -z "$GCC_LATER" ] || grep -q '^gcc ' "$INSTALLED" || exit 127
[ -z "$OLD_GCC" ] || { echo "  -mtune=native"; exit 0; }
on=abilitato off=disabilitato
[ "$LC_ALL" != C ] || on=enabled off=disabled
for f in avx2 fma f16c avxvnniint8 avxvnni; do
    case " $LACKS " in *" $f "*) state=$off ;; *) state=$on ;; esac
    printf '  -m%-28s[%s]\n' "$f" "$state"
done
EOF
printf '#!/bin/bash\necho "${MACHINE:-x86_64}"\n' > "$work/stubs/uname"
printf '#!/bin/bash\necho "${USER_ID:-1000}"\n' > "$work/stubs/id" # not the real user: a test run as root would leave out sudo
# dpkg --compare-versions A lt|gt B, where there is no dpkg
command -v dpkg > /dev/null || cat > "$work/stubs/dpkg" << 'EOF'
#!/bin/bash
[ "$2" != "$4" ] || exit 1
first=$(printf '%s\n' "$2" "$4" | sort -V | head -n 1)
case $3 in lt) [ "$first" = "$2" ] ;; gt) [ "$first" = "$4" ] ;; *) exit 98 ;; esac
EOF
chmod +x "$work"/stubs/*

# The made-up roots: an os-release and a folder for the package sources, empty as on a fresh system.
new_root() { # NAME ID VERSION
    mkdir -p "$work/roots/$1/etc/apt/sources.list.d"
    : > "$work/roots/$1/sluice-test-root"
    printf 'NAME="%s"\nID=%s\nVERSION_ID="%s"\nID_LIKE=debian\n' "$2" "$2" "$3" > "$work/roots/$1/etc/os-release"
}
new_root ubuntu ubuntu 26.04
new_root old ubuntu 24.04
new_root debian debian 13
new_root fedora fedora 44
new_root mint linuxmint 26.04
new_root none ubuntu 26.04
rm "$work/roots/none/etc/os-release"

export CALLS=$work/calls HOME=$work/home TMPDIR=$work/tmp SLUICE_TEST_ROOT=$work/roots/ubuntu INSTALLED=$work/none LACKS=
: > "$work/none"
versions "$work/build.want" > "$work/all"

# Every start of the script goes through start_script, and that begins with this guard. A script that deletes the wrong directory must find only
# throwaway ones: HOME, TMPDIR and the directory that it starts in stand below $work, and $work is the directory of this test. Else the test ends here.
guard() {
    local d real
    [[ $work == /*/setup_work ]] && [ "$(cd "$work" 2> /dev/null && pwd -P)" = "$work" ] || { echo "FAIL: the script is not started: '$work' is not the directory of this test"; exit 1; }
    [[ ${HOME@a}${TMPDIR@a} == *x*x* ]] || { echo "FAIL: the script is not started: HOME or TMPDIR is not exported"; exit 1; }
    for d in "$HOME" "$TMPDIR" "$work/elsewhere"; do
        real=
        [ -z "$d" ] || real=$(cd "$d" 2> /dev/null && pwd -P)
        [[ $real == "$work"/?* ]] || { echo "FAIL: the script is not started: HOME, TMPDIR or the current directory, '$d', is not a directory below $work"; exit 1; }
    done
}
# What no run may change: names, types, modes and contents. The build directory of the small tree ("a tree", section 11) is among them; a run with
# $BUILDS set may make it and must leave the three programs in it.
places=(home tmp elsewhere roots no-marker foreign ours links "a tree")
state() { (cd "$work" && find "${places[@]}" -type f -printf 'f %m %p\n' -exec cksum {} + -o -printf '%y %m %p -> %l\n' 2> /dev/null | LC_ALL=C sort); }
but_the_build() { grep -vE ' a tree/build(/sluice(-server|-agent|-cli|-download)?)?( -> .*)?$' "$1"; }
starts=0
start_script() { # WHAT PATH COMMAND...: COMMAND with a time limit and the standard input $STDIN (default: empty); sets rc, writes $work/out and $work/err
    local what=$1 path=$2 p ok=1
    shift 2
    guard
    rm -rf "${work:?}/kept"
    mkdir "$work/kept"
    for p in "${places[@]}"; do [ ! -e "$work/$p" ] || cp -a "$work/$p" "$work/kept/"; done
    state > "$work/state.before"
    (cd "$work/elsewhere" && PATH=$path timeout 60 "$@" < "${STDIN:-/dev/null}") > "$work/out" 2> "$work/err"
    rc=$?
    starts=$((starts + 1))
    state > "$work/state.after"
    if [ -n "$BUILDS" ]; then
        for p in sluice-server sluice-agent sluice-cli sluice-download; do [ -x "$work/a tree/build/$p" ] || ok=0; done
        diff <(but_the_build "$work/state.before") <(but_the_build "$work/state.after") > "$work/state.diff" || ok=0
    else
        diff "$work/state.before" "$work/state.after" > "$work/state.diff" || ok=0
    fi
    [ $ok -eq 0 ] || return
    check "$what: it leaves everything else as it was" 1
    head -n 12 "$work/state.diff"
    for p in "${places[@]}"; do
        rm -rf "${work:?}/$p"
        [ ! -e "$work/kept/$p" ] || cp -a "$work/kept/$p" "$work/"
    done
}

# run WHAT STATUS CALLS ARGS...: starts $program without a terminal, and checks the status and the recorded calls (a regular expression for all of
# them in one line; "" for no call).
program=$script
run() {
    local what=$1 want=$2 calls=$3 rc
    shift 3
    : > "$CALLS"
    start_script "$what" "$work/stubs:$PATH" "$program" "$@"
    [ $rc -eq "$want" ] && [[ $(tr '\n' ';' < "$CALLS") =~ ^${calls}$ ]]
    if [ $? -eq 0 ]; then check "$what (status $rc)" 0; return; fi
    check "$what (status $rc, not $want, or other calls)" 1
    sed 's/^/  called: /' "$CALLS"
    tail -n 8 "$work/err" | sed 's/^/  /'
}
says() { # WHAT TEXT...: the error output of the last run has every TEXT
    local what=$1 t bad=0
    shift
    for t in "$@"; do grep -qF -e "$t" "$work/err" || { echo "  not said: $t"; bad=1; }; done
    check "$what" $bad
}
tree() { (cd "$src" && find . -path ./build -prune -o -path './build-*' -prune -o -path ./.git -prune -o -path ./docs/roadmap -prune -o -path ./reference -prune -o -path ./.worktrees -prune -o -name __pycache__ -prune -o -print | LC_ALL=C sort); }

# 1 and 2. the dry run prints the list, calls nothing and writes nothing
tree > "$work/tree.before"
for route in build runtime; do
    run "the dry run of the route $route runs nothing" 0 "" --dry-run --route $route
    diff "$work/$route.want" "$work/out" > "$work/diff"
    check "it prints tests/data/setup_$route.txt" $?
    head -n 20 "$work/diff"
    INSTALLED=$work/all run "with every package installed" 0 "" --dry-run --route $route
    cmp -s "$work/$route.want" "$work/out"
    check "it prints the same list" $?
    USER_ID=0 run "as root" 0 "" --dry-run --route $route
    cmp -s "$work/$route.want" "$work/out"
    check "it prints the same list, with sudo" $?
done
tree | diff "$work/tree.before" -
check "the dry runs wrote nothing in the source tree" $?
bash -n "$script"
check "bash can read the script" $?
if command -v shellcheck > /dev/null; then
    shellcheck -S error "$script"
    check "shellcheck" $?
else
    echo "shellcheck: not installed, not run"
fi

# 3. the manual commands of the runbook: the one sh block that begins with the first line of the list
python3 -I - "$src/docs/runbook/setup.md" "$work/build.want" << 'EOF'
import re, sys, textwrap
want = [l for l in open(sys.argv[2]).read().splitlines() if not l.startswith("cd ")]
blocks = [textwrap.dedent(b).splitlines() for b in re.findall(r"^ *```sh\n(.*?)^ *```$", open(sys.argv[1]).read(), re.M | re.S)]
found = [b for b in blocks if b and b[0] == want[0]]
if found != [want]:
    print("  %d blocks begin with '%s'" % (len(found), want[0]))
    for b in found:
        for a, c in zip(b + [""] * len(want), want + [""] * len(b)):
            if a != c:
                print("  setup.md: %s\n  list:     %s" % (a, c))
                break
    sys.exit(1)
EOF
check "the manual block of docs/runbook/setup.md has the lines of the list, without cd" $?

# 4. other systems and machines
for os in "old Ubuntu 24.04" "debian Debian 13" "fedora Fedora 44"; do
    SLUICE_TEST_ROOT=$work/roots/${os%% *} run "${os#* } is refused" 1 "" --route runtime --yes
    says "in one line that names it" "${os##* }"
    [ "$(wc -l < "$work/err")" -eq 1 ]
    check "and nothing else" $?
done
SLUICE_TEST_ROOT=$work/roots/mint run "another system with the version 26.04 is refused" 1 "" --route runtime --yes
says "in one line that names it" "'linuxmint 26.04'"
[ "$(wc -l < "$work/err")" -eq 1 ]
check "and nothing else" $?
SLUICE_TEST_ROOT=$work/roots/none run "a system without os-release is refused" 1 "" --route runtime --yes
says "in one line that says so" "'unknown '"
[ "$(wc -l < "$work/err")" -eq 1 ]
check "and nothing else" $?
MACHINE=aarch64 run "a machine that is not x86-64 is refused" 1 "" --route runtime --yes
says "in one line that names it" aarch64
[ "$(wc -l < "$work/err")" -eq 1 ]
check "and nothing else" $?

mkdir "$work/no-marker"
cp -r "$work/roots/ubuntu/etc" "$work/no-marker/"
SLUICE_TEST_ROOT=$work/no-marker run "SLUICE_TEST_ROOT without its marker file is refused" 2 "" --route runtime --yes
says "in one line that names it" SLUICE_TEST_ROOT
[ "$(wc -l < "$work/err")" -eq 1 ]
check "and nothing else" $?

# 5. no terminal, packages missing: no question can be asked
run "without a terminal and without --route" 3 ""
run "without a terminal and without --yes" 3 "" --route runtime
says "it shows the root commands first" "sudo apt-get update" "libze1=1.34.0-1~26.04~ppa1"
run "the same for the route build" 3 "" --route build --build-dir "$work/new"
run "with --yes it starts the first command, which fails (stub), and stops there" 5 "sudo apt-get update;" --route runtime --yes
USER_ID=0 run "root runs the same command without sudo" 5 "apt-get update;" --route runtime --yes
LACKS="avxvnniint8 avxvnni" run "a CPU without AVX-VNNI-INT8 or AVX-VNNI is refused before anything is installed (route build)" 1 "" --route build --yes --build-dir "$work/new"
says "the message names both" "missing here: AVX-VNNI-INT8 or AVX-VNNI"
for f in "avx2 AVX2" "fma FMA" "f16c F16C"; do
    LACKS=${f% *} run "a CPU without ${f#* } is refused too" 1 "" --route build --yes --build-dir "$work/new"
    [ "$(tail -n 1 "$work/err")" = "error: sluice needs a CPU with AVX2, FMA, F16C and (AVX-VNNI-INT8 or AVX-VNNI); missing here: ${f#* }" ]
    check "the message names ${f#* } alone" $?
done
LACKS="avx2 fma f16c avxvnniint8 avxvnni" run "a CPU without any of them is refused" 1 "" --route build --yes --build-dir "$work/new"
says "the message names all" "missing here: AVX2, FMA, F16C, AVX-VNNI-INT8 or AVX-VNNI"

# 6. the versions
with() { awk -v p="$1" -v v="$2" '$1 == p { $2 = v } { print }' "$work/all" > "$work/changed"; } # PACKAGE VERSION: the installed packages, one changed
INSTALLED=$work/all run "every pinned version is installed" 0 "" --route runtime
says "it says that there is nothing to install" "nothing to install"
says "the report names a package with its tested and its installed version, the memory limit and the test root" "  libze1 1.34.0-1~26.04~ppa1: 1.34.0-1~26.04~ppa1" \
    "Locked memory (ulimit -l): $(ulimit -l) " "GPU:" "AVX-VNNI-INT8: yes" "AVX-VNNI: yes" "note: SLUICE_TEST_ROOT is set (for tests only): the system and the package sources are read from $work/roots/ubuntu"
says "the last message says what to do with the tarball" "unpack the tarball" "bin/sluice-server --version"
LACKS=avxvnniint8 INSTALLED=$work/all run "the route runtime reports AVX-VNNI-INT8 missing and AVX-VNNI yes" 0 "" --route runtime
says "report shows AVX-VNNI-INT8 missing and AVX-VNNI yes" "AVX-VNNI-INT8: missing" "AVX-VNNI: yes"
LACKS=avxvnni INSTALLED=$work/all run "the route runtime reports AVX-VNNI-INT8 yes and AVX-VNNI missing" 0 "" --route runtime
says "report shows AVX-VNNI-INT8 yes and AVX-VNNI missing" "AVX-VNNI-INT8: yes" "AVX-VNNI: missing"
LACKS="avxvnniint8 avxvnni" INSTALLED=$work/all run "the route runtime does not refuse a CPU" 0 "" --route runtime
says "but the report says what is missing" "AVX-VNNI-INT8: missing" "AVX-VNNI: missing"
with libze1 1.99.0-1
INSTALLED=$work/changed run "a newer version is refused" 4 "" --route runtime --yes
says "the message names the package, both versions and the option" libze1 1.34.0-1~26.04~ppa1 1.99.0-1 --allow-newer
! grep -q kernel "$work/err"
check "the message of the route runtime does not speak of kernels" $?
INSTALLED=$work/changed run "the same for the route build" 4 "" --route build --yes --build-dir "$work/new"
says "the message names the kernel comparison" tools/sycl/kernel_compare.py docs/dev/build.md
INSTALLED=$work/changed run "--allow-newer takes it" 0 "" --route runtime --yes --allow-newer
says "it says that this was not tested" "not tested"
with intel-oneapi-openmp-2026.2 2026.2.9-1
INSTALLED=$work/changed run "a newer package of the oneAPI release is refused also with --allow-newer" 4 "" --route runtime --yes --allow-newer
says "the message names it, and says that the option does not apply" intel-oneapi-openmp-2026.2 2026.2.1-990 2026.2.9-1 "The option --allow-newer does not apply to this package"

# 7. the build directory
mkdir "$work/foreign" && echo kept > "$work/foreign/file"
INSTALLED=$work/all run "a directory with other files is refused" 6 "" --route build --yes --build-dir "$work/foreign"
says "the message names --build-dir" --build-dir
[ "$(cat "$work/foreign/file")" = kept ] && [ "$(ls -A "$work/foreign")" = file ]
check "the file is still there, alone" $?
run "it is refused before the question, also when packages are missing" 6 "" --route build --build-dir "$work/foreign"
mkdir "$work/ours"
printf 'CMAKE_HOME_DIRECTORY:INTERNAL=%s\nSLUICE_SYCL_LIB:FILEPATH=/opt/intel/oneapi/compiler/2026.2/lib/libsycl.so\n' "$src" > "$work/ours/CMakeCache.txt"
INSTALLED=$work/all run "a build directory of this tree: no terminal, no --yes" 3 "" --route build --build-dir "$work/ours"
INSTALLED=$work/all run "with --yes it is built again, not configured (the cmake stub fails)" 5 "cmake --build [^ ;]*/ours -j4;" --route build --yes --build-dir "$work/ours"
for p in intel-oneapi-dpcpp-cpp-2026.2 intel-ocloc libigc2; do
    grep -v "^$p " "$work/all" > "$work/changed"
    INSTALLED=$work/changed run "it is refused when this run would change $p" 6 "" --route build --yes --build-dir "$work/ours"
done
says "the message names the kernel comparison" tools/sycl/kernel_compare.py
sed -i 's|2026.2/lib/libsycl|2026.1/lib/libsycl|' "$work/ours/CMakeCache.txt"
INSTALLED=$work/all run "a build of this tree with another compiler is refused" 6 "" --route build --yes --build-dir "$work/ours"
INSTALLED=$work/all run "a file in the place of the directory is refused" 6 "" --route build --yes --build-dir "$work/foreign/file"
says "the message says so" "is not a directory"
[ "$(cat "$work/foreign/file")" = kept ]
check "the file is unchanged" $?
ln -s "$work/nowhere" "$work/links/dangling"
INSTALLED=$work/all run "a link that points nowhere is refused" 6 "" --route build --yes --build-dir "$work/links/dangling"
says "the message says that it is no directory" "is not a directory"
sed -i -e 's|2026.1/lib/libsycl|2026.2/lib/libsycl|' -e 's|^CMAKE_HOME_DIRECTORY:INTERNAL=.*|CMAKE_HOME_DIRECTORY:INTERNAL=/elsewhere|' "$work/ours/CMakeCache.txt"
INSTALLED=$work/all run "a build directory of another tree is refused" 6 "" --route build --yes --build-dir "$work/ours"
INSTALLED=$work/all run "a build directory of another tree is refused without --yes" 6 "" --route build --build-dir "$work/ours"
run "a build directory of another tree is refused before the question, also when packages are missing" 6 "" --route build --build-dir "$work/ours"
INSTALLED=$work/all run "a new directory, named from the caller's folder, is configured with the options of the list (the env stub fails)" 5 \
    "env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=$HOME LC_ALL=C cmake -S [.] -B $work/elsewhere/new -DCMAKE_BUILD_TYPE=Release -DSLUICE_SYCL_TARGET=intel_gpu_lnl_m -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2026.2/bin/icpx;" \
    --route build --yes --build-dir new

# 8. wrong uses and the help
run "an unknown option" 2 "" --no-such-option
run "an unknown route" 2 "" --route download
run "--route without a value" 2 "" --route
run "--route with an empty value" 2 "" --route ""
run "--build-dir without a value" 2 "" --route build --build-dir
run "--build-dir with an empty value" 2 "" --route build --build-dir ""
run "--yes without --route" 2 "" --yes
run "--dry-run without --route" 2 "" --dry-run
run "--build-dir with the route runtime" 2 "" --route runtime --build-dir x
run "-h" 0 "" -h
cp "$work/out" "$work/help"
run "--help" 0 "" --help
cmp -s "$work/help" "$work/out"
check "-h prints the same" $?
bad=0
for o in --route --build-dir --yes --allow-newer --dry-run --help; do grep -qE -e "^ .*$o" "$work/out" || { echo "  not in the help: $o"; bad=1; }; done
for s in 0 1 2 3 4 5 6; do grep -qE "^ +$s  " "$work/out" || { echo "  not in the help: status $s"; bad=1; }; done
check "it names every option and every status" $bad

# 9. the script alone
cp "$script" "$work/alone/setup.sh"
program=$work/alone/setup.sh
run "the script alone: the dry run of the route runtime" 0 "" --dry-run --route runtime
cmp -s "$work/runtime.want" "$work/out"
check "it prints the same list" $?
run "the script alone: the route build is refused" 1 "" --route build --yes
says "the message says why" "source tree"

# 10. version numbers stand only in the block of the script
begin=$(grep -n '^# --- the pinned values' "$script" | cut -d: -f1)
end=$(grep -n '^# --- end of the pinned values' "$script" | cut -d: -f1)
[ -n "$begin" ] && [ -n "$end" ] && [ "$begin" -lt "$end" ] && [ $((end - begin)) -lt 60 ]
check "the script has one block of pinned values" $?
sed "${begin:-1},${end:-1}d" "$script" | grep -nE '2026\.|26\.04|26\.40|1\.34' > "$work/numbers"
[ $? -eq 1 ]
check "no version number stands outside it" $?
cat "$work/numbers"
grep -qxF 'FROM ubuntu:26.04' "$src/Containerfile" && sed -n "${begin:-1},${end:-1}p" "$script" | grep -qE '^os_version=26\.04( |$)'
check "Containerfile names the system of the block" $?
[ "$(sed -n "${begin:-1},${end:-1}s/^oneapi=\([0-9.]*\).*/\1/p" "$script")" = "$(sed -n 's/^oneapi=\([0-9.]*\).*/\1/p' "$src/tools/package.sh")" ]
check "tools/package.sh has the same oneAPI release" $?

# 11. whole runs on a made-up fresh system. The script stands in a small source tree of its own, so that the default build directory is not that of the
# real tree. Now the stubs succeed, and what the script showed, what it executed and what the stubs were asked to do are compared with the lists.
tree="$work/a tree"
mkdir -p "$work/fake" "$tree/src" "$tree/tools"
: > "$tree/CMakeLists.txt"
: > "$tree/src/main.c"
cp "$script" "$tree/tools/setup.sh"
sed "s|@SOURCE@|$(printf '%q' "$tree" | sed 's/[&|\\]/\\&/g')|" "$src/tests/data/setup_build.txt" > "$work/tree-build.want"
cp "$work/runtime.want" "$work/tree-runtime.want"
cp "$work"/stubs/* "$work/fake/"
# The root commands, with and without sudo. An installation writes the packages to $INSTALLED; it leaves out $APT_SKIPS and also gives $APT_GIVES
# ("package version"); with $APT_FAILS the one of libze1 fails. env with cmake -S makes the build directory.
cat > "$work/fake/sudo" << 'EOF'
#!/bin/bash
call="${0##*/} $*"
echo "$call" >> "$CALLS"
case $call in
    "sudo tee "* | "tee "*) cat >> "$CALLS" ;;
    *"apt-get install -y "*)
        [ -z "$APT_FAILS" ] || [[ $call != *" libze1="* ]] || exit 100
        { cat "$INSTALLED"; tr ' ' '\n' <<< "${call#* install -y }" | sed -e 's/=/ /' -e '/ /!s/$/ 1/'; echo "$APT_GIVES"; } |
            awk -v skip="$APT_SKIPS" 'NF == 2 && $1 != skip { v[$1] = $2 } END { for (p in v) print p, v[p] }' > "$INSTALLED.new"
        mv "$INSTALLED.new" "$INSTALLED"
        ;;
    "env -i "*" cmake -S "*) while [ "$1" != -B ]; do shift; done; mkdir -p "$2" ;;
esac
EOF
for p in apt-get env install tee add-apt-repository; do cp "$work/fake/sudo" "$work/fake/$p"; done
cat > "$work/fake/cmake" << 'EOF'
#!/bin/bash
echo "cmake $*" >> "$CALLS"
[ "$1" = --build ] || exit 97
for p in sluice-server sluice-agent sluice-cli sluice-download; do
    printf '#!/bin/bash\necho "$0 $*" >> "$CALLS"\necho "${0##*/} 0.0.1"\n' > "$2/$p"
    [ "$p" != "$BROKEN" ] || echo "exit 1" >> "$2/$p"
    chmod +x "$2/$p"
done
EOF
cat > "$work/fake/curl" << 'EOF'
#!/bin/bash
echo "curl $*" >> "$CALLS"
[ -z "$CURL_WAITS" ] || exec sleep 30
echo key > "$3"
EOF
cat > "$work/fake/gpg" << 'EOF'
#!/bin/bash
echo "gpg $*" >> "$CALLS"
[ -s "${@: -1}" ] || exit 2
case "$*" in
    *--show-keys*) for k in $KEYS; do echo "pub:-:"; echo "fpr:::::::::$k:"; done ;;
    *--dearmor*) echo key > "$5" ;;
esac
EOF
printf '#!/bin/bash\n[ -n "$APT_CACHE_FAILS" ] && exit 1\n[ "$1" = madison ] && awk -v p="$2" '"'"'$1 == p { print p " | " $2 " | https://example.invalid" }'"'"' "$OFFERED"\n' > "$work/fake/apt-cache"
keys=$(sed -n "s/^\[ .* = '\([0-9A-F ]*\)' \].*/\1/p" "$work/runtime.want")
export KEYS=$keys OFFERED=$work/all GCC_LATER=1 OLD_GCC= APT_SKIPS= APT_GIVES= APT_FAILS= APT_CACHE_FAILS= BROKEN= CURL_WAITS=

# The calls that the stubs must record for a list: a line that starts none of them is left out, the rest as the shell gives it to the program.
calls_of() {
    sed -e '/^work=/d' -e '/^rm /d' -e '/^cd /d' -e 's/^\[ "$(\(gpg .*intel.asc"\) | awk .*/\1/' \
        -e "s/^echo '\(.*\)' | \(sudo tee .*\)/\2\n\1/" -e "s|HOME=\"\$HOME\"|HOME=$HOME|" -e 's/"//g' "$1"
}
recorded() { sed "s|$TMPDIR/tmp\.[A-Za-z0-9]*|\$work|g" "$CALLS"; } # with the name of the temporary directory as in the list
same() { # WHAT WANTED FOUND: two files are equal
    diff "$2" "$3" > "$work/diff"
    check "$1" $?
    head -n 12 "$work/diff"
}
calls_are() { recorded > "$work/found"; same "$1" "$2" "$work/found"; } # WHAT WANTED
executed_are() { sed -n 's/^+ //p' "$work/err" > "$work/found"; same "$1" "$2" "$work/found"; }
shown_are() { awk '/^These commands install what is missing:$/ { on = 1; next } on && !NF { exit } on' "$work/err" | sed 's/^  //' > "$work/found"; same "$1" "$2" "$work/found"; }
to_packages() { sed '/ libze1=/q' "$1"; } # a list up to the installation of the packages

# fresh WHAT STATUS ARGS...: starts $program with $start as the installed packages, without a terminal
program=$tree/tools/setup.sh
start=$work/none
fresh() {
    local what=$1 want=$2 rc
    shift 2
    : > "$CALLS"
    cp "$start" "$work/now"
    INSTALLED=$work/now start_script "$what" "$work/fake:$PATH" "$program" "$@"
    [ $rc -eq "$want" ]
    check "made-up fresh system: $what (status $rc)" $?
    [ $rc -eq "$want" ] || tail -n 8 "$work/err"
}
cat > "$work/pty.py" << 'EOF'
# pty.py STATUS PROGRAM [ARG]... -- [PROMPT BYTES]...: starts PROGRAM on a pseudo-terminal, sends the BYTES (with escapes: \n is Enter, \x04 the end of the
# input, \x03 Ctrl-C) when it has shown the PROMPT, and prints what it showed. The PROMPT @curl waits for the recorded call of curl, and the BYTES
# SIGTERM send that signal to PROGRAM alone. Fails when the status is another one (-N: ended by signal N), when something was not sent, or when
# the question [y/N] was not asked exactly as often as it stands among the prompts.
import os, pty, select, signal, sys, time
cut = sys.argv.index("--")
want, program, rest = int(sys.argv[1]), sys.argv[2:cut], sys.argv[cut + 1:]
answers = list(zip(rest[::2], rest[1::2]))
questions = sum(p.endswith("[y/N]") for p, b in answers)
pid, fd = pty.fork()
if pid == 0:
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    os.execv(program[0], program)
seen, at, status, start = b"", 0, None, time.monotonic()
while True:
    if select.select([fd], [], [], 0.02)[0]:
        try:
            data = os.read(fd, 4096)
        except OSError:
            data = b""
        if not data:
            break
        seen += data
    elif status is not None:
        break
    else:
        done, code = os.waitpid(pid, os.WNOHANG)
        if done:
            status = code
    if answers:
        prompt, send = answers[0]
        if prompt == "@curl":
            found = any(l.startswith("curl ") for l in open(os.environ["CALLS"]))
        else:
            found = seen.find(prompt.encode(), at) >= 0
            at = seen.find(prompt.encode(), at) + 1 if found else at
        if found:
            answers.pop(0)
            if send == "SIGTERM":
                os.kill(pid, signal.SIGTERM)
            else:
                os.write(fd, send.encode().decode("unicode_escape").encode("latin-1"))
if status is None:
    status = os.waitpid(pid, 0)[1]
try:
    os.killpg(pid, signal.SIGKILL)  # what a signal to PROGRAM alone left behind
except ProcessLookupError:
    pass
print(seen.decode())
status = os.waitstatus_to_exitcode(status)
if answers or status != want or seen.count(b"[y/N]") != questions:
    sys.exit("not sent: %s, status %s, questions [y/N]: %d, %.1f s" % (answers, status, seen.count(b"[y/N]"), time.monotonic() - start))
EOF
on_terminal() { # WHAT STATUS ARGS... -- [PROMPT BYTES]...: like fresh, but on a pseudo-terminal
    local what=$1 want=$2 rc
    shift 2
    : > "$CALLS"
    cp "$start" "$work/now"
    INSTALLED=$work/now start_script "$what" "$work/fake:$PATH" python3 -I "$work/pty.py" "$want" "$program" "$@"
    check "on a terminal: $what" $rc
    [ $rc -eq 0 ] || tail -n 6 "$work/out" "$work/err"
    tr -d '\r' < "$work/out" > "$work/err"
}
no_calls() { # WHAT
    [ ! -s "$CALLS" ]
    check "$1: nothing is called" $?
    head -n 4 "$CALLS"
}
no_build() { rm -rf "${tree:?}/build"; }
our_build() { # a build of the small tree, made with the pinned compiler
    no_build
    mkdir "$tree/build"
    printf 'CMAKE_HOME_DIRECTORY:INTERNAL=%s\nSLUICE_SYCL_LIB:FILEPATH=/opt/intel/oneapi/compiler/2026.2/lib/libsycl.so\n' "$tree" > "$tree/build/CMakeCache.txt"
}
for route in build runtime; do calls_of "$work/tree-$route.want" > "$work/$route.calls"; done
to_packages "$work/build.calls" > "$work/installed.calls" # nothing after the installation

# the two routes, from nothing to the end
for route in build runtime; do
    no_build
    BUILDS=${route#runtime} fresh "the route $route" 0 --route $route --yes
    executed_are "route $route: the executed lines are the list" "$work/tree-$route.want"
    calls_are "route $route: all recorded calls are those of the list, in order" "$work/$route.calls"
    to_packages "$work/tree-$route.want" > "$work/shown.want"
    shown_are "route $route: the shown commands are the list up to the packages" "$work/shown.want"
    grep ' libze1=' "$work/$route.calls" | tr ' ' '\n' | grep = | LC_ALL=C sort > "$work/pins.want"
    grep ' apt-get install -y .*libze1' "$CALLS" | tr ' ' '\n' | grep = | LC_ALL=C sort > "$work/pins"
    same "route $route: every package has its pinned version in the call" "$work/pins.want" "$work/pins"
    says "route $route: without gcc the CPU features are not known yet" "AVX2: not known yet" "FMA: not known yet" "F16C: not known yet" "AVX-VNNI-INT8: not known yet" "AVX-VNNI: not known yet"
    ! grep -q ': missing' "$work/err"
    check "route $route: and none is called missing" $?
    says "route $route: the report names the packages that are not installed" "  libze1 1.34.0-1~26.04~ppa1: not installed" "  intel-ocloc 26.40.40196.15-1~26.04~ppa1: not installed (route build only)"
    [ $route = runtime ] || says "the last message names the programs and the next step" "The programs are in $tree/build: sluice-server sluice-agent sluice-cli sluice-download" docs/models/supported-files.md "First run" \
        "On a fresh system this is a download of about 1 GB."
done
! grep -qE '1 GB|note: --allow-newer' "$work/err"
check "route runtime: no word of 1 GB, and without --allow-newer no note about it" $?
program=$work/alone/setup.sh fresh "the script alone, route runtime" 0 --route runtime --yes
calls_are "the script alone runs the same" "$work/runtime.calls"

# root, as in Containerfile: the same without sudo
no_build
sed 's/sudo //g' "$work/tree-build.want" > "$work/root.want"
sed 's/^sudo //' "$work/build.calls" > "$work/root.calls"
BUILDS=1 USER_ID=0 fresh "the route build as root" 0 --route build --yes
executed_are "root: the executed lines are the list without sudo" "$work/root.want"
calls_are "root: and so are the calls" "$work/root.calls"

# on a terminal: the route, one question, yes
no_build
BUILDS=1 on_terminal "the route 1 and one yes are enough" 0 -- "Route (1 or 2)" '1\n' "[y/N]" 'y\n'
calls_are "on a terminal: the calls are the same" "$work/build.calls"
no_build
on_terminal "another answer than 1 or 2 asks for the route again" 3 -- "Route (1 or 2)" '\n' "Route (1 or 2)" '3\n' "Route (1 or 2)" 'x\n' \
    "Route (1 or 2)" 'build\n' "Route (1 or 2)" 'y\n' "Route (1 or 2)" '2\n' "[y/N]" 'n\n'
no_calls "the route again"
on_terminal "the end of the input at the route" 3 -- "Route (1 or 2)" '\x04'
no_calls "the end of the input at the route"

# The question before the root commands: y and yes, in any letter case and with spaces around, are a yes. Everything else is a no: status 3, no call, no
# build directory (start_script). \x04 is the end of the input.
for answer in 'n\n' 'N\n' 'no\n' 'NO\n' '\n' 'x\n' 'yes please\n' 'ye\n' '0\n' '1\n' '\x04' 'y\x04\x04'; do
    on_terminal "the answer $answer is a no" 3 --route build -- "[y/N]" "$answer"
    no_calls "the answer $answer"
done
for answer in 'y\n' 'Y\n' 'yes\n' 'YES\n' 'Yes\n' ' y \n'; do
    on_terminal "the answer $answer is a yes" 0 --route runtime -- "[y/N]" "$answer"
    calls_are "the answer $answer: the calls are the whole list" "$work/runtime.calls"
done
mkfifo "$work/pipe"
printf 'y\n' > "$work/pipe" &
STDIN=$work/pipe fresh "a y on a pipe is no answer: there is no terminal" 3 --route runtime
wait
no_calls "a y on a pipe"

# signals while the key is downloaded: nothing more is called, and the temporary directory goes (start_script)
sed '/^curl /q' "$work/runtime.calls" > "$work/to-curl.calls"
CURL_WAITS=1 on_terminal "Ctrl-C during the download" -2 --route runtime --yes -- @curl '\x03'
calls_are "Ctrl-C during the download: nothing is called after it" "$work/to-curl.calls"
CURL_WAITS=1 on_terminal "SIGTERM to the script during the download" -15 --route runtime --yes -- @curl SIGTERM
calls_are "SIGTERM during the download: nothing is called after it" "$work/to-curl.calls"
on_terminal "Ctrl-C at the question" -2 --route runtime -- "[y/N]" '\x03'
no_calls "Ctrl-C at the question"

# not root, and no sudo: a PATH with the stubs and only the harmless programs that the script uses
mkdir "$work/nosudo"
cp "$work"/fake/* "$work/nosudo/"
rm "$work/nosudo/sudo"
for p in bash sed head tr awk grep ls cat stat dirname mktemp rm xargs timeout dpkg mv mkdir chmod echo; do
    [ -e "$work/nosudo/$p" ] || ln -s "$(type -P $p)" "$work/nosudo/$p"
done
: > "$CALLS"
INSTALLED=$work/none start_script "not root and no sudo" "$work/nosudo" "$program" --route runtime --yes
[ $rc -eq 1 ] && [ ! -s "$CALLS" ] && grep -q 'there is no sudo' "$work/err"
check "not root and no sudo: status 1, nothing is called" $?
no_build
: > "$CALLS"
: > "$work/now"
BUILDS=1 USER_ID=0 INSTALLED=$work/now start_script "root without sudo" "$work/nosudo" "$program" --route build --yes
check "root and no sudo, as in Containerfile: status 0" $rc
calls_are "root and no sudo: the calls are the list without sudo" "$work/root.calls"

# after the installation: the CPU, the versions, the kernels
no_build
BUILDS=1 LACKS=avxvnniint8 fresh "gcc is there now and AVX-VNNI without AVX-VNNI-INT8 is accepted" 0 --route build --yes
no_build
LACKS="avxvnniint8 avxvnni" fresh "gcc is there now and says that a CPU feature is missing" 1 --route build --yes
says "cpu: the message names it" "missing here: AVX-VNNI-INT8 or AVX-VNNI"
calls_are "cpu: nothing is called after the installation" "$work/installed.calls"
OLD_GCC=1 fresh "a gcc that does not know the features" 5 --route build --yes
says "old gcc: the message says so" "does not tell the CPU features"
calls_are "old gcc: nothing is called after the installation" "$work/installed.calls"
APT_SKIPS=libze1 fresh "not the version: apt succeeds, but a package is absent afterwards" 4 --route build --yes
says "not the version: the message names it" "after the installation these packages do not have the tested version: libze1=1.34.0-1~26.04~ppa1"
calls_are "not the version: nothing is called after the installation" "$work/installed.calls"
APT_GIVES="libze1 1.28.2-2" fresh "not the version: apt succeeds, but a package is older afterwards" 4 --route build --yes
says "not the version: the message names it" "after the installation these packages do not have the tested version: libze1=1.34.0-1~26.04~ppa1"
calls_are "not the version: nothing is called after the installation" "$work/installed.calls"
APT_FAILS=1 fresh "the installation fails" 5 --route build --yes
says "the installation fails: the message names the command" "error: this command failed: sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y intel-oneapi"
calls_are "the installation fails: nothing is called after it" "$work/installed.calls"
BUILDS=1 BROKEN=sluice-server fresh "a program that was built does not start" 5 --route build --yes
says "it does not start: the message names it" "error: this command failed: build/sluice-server --version"
sed '/sluice-server --version/q' "$work/build.calls" > "$work/broken.calls"
calls_are "it does not start: nothing is called after it" "$work/broken.calls"
our_build
start=$work/start
grep -v '^libze-dev ' "$work/all" > "$start"
APT_GIVES="libigc2 2.99.0-1" fresh "kernels: apt also moves libigc2, with a build in the directory" 6 --route build --yes --allow-newer
says "kernels: the message says that this run changed them" "this run changed"
! grep -q cmake "$CALLS"
check "kernels: cmake is not called" $?

# a build directory that is there
start=$work/all
our_build
BUILDS=1 fresh "again: a build of this tree, everything installed" 0 --route build --yes
sed -n -e '/^cd /p' -e '/^cmake --build/,$p' "$work/tree-build.want" > "$work/again.want"
executed_are "again: it only builds" "$work/again.want"
sed -n '/^cmake --build/,$p' "$work/build.calls" > "$work/again.calls"
calls_are "again: and calls nothing else" "$work/again.calls"
[ -f "$tree/build/CMakeCache.txt" ]
check "again: the old cache is still there" $?
our_build
for answer in 'n\n' 'no\n' '\n' 'x\n' '\x04'; do
    on_terminal "build again? The answer $answer is a no" 3 --route build -- "Build again in it? [y/N]" "$answer" # start_script: the directory is unchanged
    no_calls "build again? The answer $answer"
done
BUILDS=1 on_terminal "build again? y" 0 --route build -- "[y/N]" 'y\n'
calls_are "build again? y: it only builds" "$work/again.calls"
start=$work/start
grep -v '^libze-dev ' "$work/all" > "$start"
our_build
on_terminal "build again? y, but no to the installation" 3 --route build -- "Build again in it? [y/N]" 'y\n' "Run these commands? [y/N]" 'n\n'
no_calls "build again? y, installation n"
BUILDS=1 on_terminal "build again? y, and yes to an installation that changes no kernel" 0 --route build -- "Build again in it? [y/N]" 'y\n' "Run these commands? [y/N]" 'y\n'
{
    printf '%s\n' "sudo apt-get update" "sudo add-apt-repository -y ppa:kobuk-team/intel-graphics" "sudo apt-get update" \
        "sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y libze-dev=1.34.0-1~26.04~ppa1"
    cat "$work/again.calls"
} > "$work/both-yes.calls"
calls_are "it installs that package and only builds" "$work/both-yes.calls"
! grep -q '1 GB' "$work/err"
check "without Intel's packages there is no word of 1 GB" $?
awk '$1 == "libigc2" { $2 = "2.28.4-4" } { print }' "$work/all" > "$start"
our_build
fresh "an older libigc2 is installed, with a build in the directory" 6 --route build --yes
says "it is refused before the installation" "this run would change"
no_calls "an older libigc2"
start=$work/all
no_build
mkdir "$tree/build"
BUILDS=1 fresh "an empty build directory" 0 --route build --yes
sed -n '/^cd /,$p' "$work/tree-build.want" > "$work/empty.want"
executed_are "it is configured and built" "$work/empty.want"
no_build

# the key
start=$work/none
KEYS="${keys% *} 0000000000000000000000000000000000000000" fresh "another key" 5 --route runtime --yes
! grep -qE 'dearmor|sudo install|sudo tee|add-apt|libze1' "$CALLS"
check "nothing was installed from it" $?
KEYS="$keys 0000000000000000000000000000000000000000" fresh "one key more" 5 --route runtime --yes

# 12. the package sources. sources WHAT INTEL PPA: a run with the root `case`; INTEL and PPA are 1 when the script must add that source. All calls are
# compared: without a source to add, there is one update and no tool to install.
new_case() { rm -rf "$work/roots/case"; new_root case ubuntu 26.04; }
in_case() { cat > "$work/roots/case/etc/apt/$1"; }
sources_want() { # INTEL PPA PACKAGES: the calls of the route runtime with these sources to add
    local intel='/^curl /,/^deb /d' ppa='/add-apt-repository/d'
    [ "$1" -eq 0 ] || intel=
    [ "$2" -eq 0 ] || ppa=
    if [ "$1$2" = 00 ]; then sed -e "$intel" -e "$ppa" "$work/runtime.calls" | sed -e 2,3d; else sed -e "$intel" -e "$ppa" "$work/runtime.calls"; fi |
        sed "s/^\(sudo env .* install -y \).*libze1=.*/\1$3/"
}
runtime_packages=$(sed -n 's/^sudo env .* install -y \(.*libze1=.*\)/\1/p' "$work/runtime.want")
sources() {
    sources_want "$2" "$3" "$runtime_packages" > "$work/sources.want"
    SLUICE_TEST_ROOT=$work/roots/case fresh "sources: $1" 0 --route runtime --yes
    calls_are "sources: $1: Intel's is $([ "$2" -eq 1 ] || echo "not ")added, the PPA is $([ "$3" -eq 1 ] || echo "not ")added" "$work/sources.want"
}
intel_line='deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main'
ppa_uri=https://ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu/
stanza() { printf 'Types: %s\nURIs: %s\nSuites: resolute\nComponents: main\n' "$1" "$2"; } # TYPES URI
key_block() { printf 'Signed-By: \n -----BEGIN PGP PUBLIC KEY BLOCK-----\n .\n bWFkZSB1cA==\n =abcd\n -----END PGP PUBLIC KEY BLOCK-----\n'; }

new_case
echo "$intel_line" | in_case sources.list.d/oneAPI.list
{ stanza deb "$ppa_uri"; key_block; } | in_case sources.list.d/kobuk.sources
sources "both are there, as add-apt-repository and this script write them" 0 0
new_case
{ echo "$intel_line"; echo 'deb [arch=amd64 trusted=no] http://ppa.launchpad.net/kobuk-team/intel-graphics/ubuntu resolute main'; } | in_case sources.list
sources "both are in sources.list, the PPA with its older address" 0 0
new_case
{ printf '# other spellings that apt takes\ntypes: deb-src deb\nURIS: https://example.invalid/a\n%s\nENABLED: yes\n' " $ppa_uri"; } | in_case sources.list.d/a.sources
{ stanza deb https://apt.repos.intel.com/oneapi/; } | in_case sources.list.d/b.sources
sources "deb822 with two addresses, field names in other cases, Enabled: yes" 0 0
new_case
{ echo "# $intel_line"; echo "#deb $ppa_uri resolute main"; } | in_case sources.list.d/a.list
stanza deb "$ppa_uri" | sed 's/^/#/' | in_case sources.list.d/b.sources
sources "only as comments" 1 1
new_case
{ stanza deb "$ppa_uri"; echo "Enabled: no"; } | in_case sources.list.d/a.sources
{ echo "Enabled: No"; stanza deb https://apt.repos.intel.com/oneapi; } | in_case sources.list.d/b.sources
sources "both disabled" 1 1
# The values of Enabled as apt itself takes them, measured on 25 December 2026 (apt-get --print-uris update). Disabled: one stanza for each, so that a
# single one that the script takes as active shows. Active: a run for each pair, the PPA with the first one, Intel's repository with the second one.
new_case
for uri in "$ppa_uri" https://apt.repos.intel.com/oneapi; do
    for value in ' no' ' NO' ' No' ' nO' ' false' ' FALSE' ' False' ' without' ' WITHOUT' ' Without' ' off' ' OFF' ' Off' ' oFf' ' disable' ' DISABLE' ' Disable' \
        ' 0' ' 00' ' 0x0' ' 0X0' ' +0' ' -0' ' 0b0' no 0 '   no   ' $'\tno\t' $' 0\t' $'\n no' $' no\n ' $' no\r'; do
        stanza deb "$uri"
        printf 'Enabled:%s\n\n' "$value"
    done > "$work/stanzas"
    if [ "$uri" = "$ppa_uri" ]; then in_case sources.list.d/a.sources; else in_case sources.list.d/b.sources; fi < "$work/stanzas"
done
sources "every spelling of Enabled that disables" 1 1
while IFS='|' read -r first second; do
    new_case
    { stanza deb "$ppa_uri"; printf 'Enabled:%b\n' "$first"; } | in_case sources.list.d/a.sources
    { stanza deb https://apt.repos.intel.com/oneapi; printf 'Enabled:%b\n' "$second"; } | in_case sources.list.d/b.sources
    sources "active with 'Enabled:$first' and 'Enabled:$second'" 0 0
done << 'EOF'
 yes| 1
 2| nonsense
 no way|
 0 0| no\n way
 0x| 08
 disabled| no #x
 -1| true
EOF
new_case
echo "$intel_line" | in_case sources.list.d/oneAPI.list
stanza deb https://ppa.launchpadcontent.net/kobuk-team/intel-graphics-testing/ubuntu/ | in_case sources.list.d/a.sources
sources "another PPA whose name begins the same, deb822" 0 1
new_case
echo "$intel_line" | in_case sources.list.d/oneAPI.list
echo 'deb https://ppa.launchpadcontent.net/kobuk-team/intel-graphics-testing/ubuntu/ resolute main' | in_case sources.list.d/a.list
sources "another PPA whose name begins the same, one line" 0 1
new_case
{ echo 'deb https://apt.repos.intel.com/oneapi-old all main'; echo 'deb https://apt-repos.intel.com/oneapi all main'; echo 'deb https://example.invalid/apt.repos.intel.com/oneapi all main'; } | in_case sources.list.d/a.list
stanza deb "$ppa_uri" | in_case sources.list.d/b.sources
sources "addresses that look like Intel's" 1 0
new_case
{ stanza deb "$ppa_uri"; echo "Enabled: no"; echo; stanza deb "$ppa_uri"; } | in_case sources.list.d/a.sources
sources "the PPA disabled, then the PPA active" 1 0
new_case
{ stanza deb https://example.invalid/ubuntu; echo; stanza deb "$ppa_uri"; echo "Enabled: no"; } | in_case sources.list.d/a.sources
sources "another repository active, then the PPA disabled" 1 1
new_case
{ echo "${intel_line/deb /deb-src }"; } | in_case sources.list.d/a.list
stanza deb-src "$ppa_uri" | in_case sources.list.d/b.sources
sources "only the sources: Intel's in one line, the PPA in deb822" 1 1
new_case
echo "deb-src $ppa_uri resolute main" | in_case sources.list.d/a.list
stanza deb-src https://apt.repos.intel.com/oneapi | in_case sources.list.d/b.sources
sources "only the sources, the formats the other way round" 1 1
new_case
{ echo "X-Repolib-Name: $ppa_uri"; echo "# $ppa_uri"; stanza deb https://example.invalid/ubuntu; } | in_case sources.list.d/a.sources
echo "deb https://example.invalid/ubuntu resolute main # $ppa_uri" | in_case sources.list.d/b.list
sources "the PPA only in another field and in comments" 1 1

# a source is added only for a package that needs it, and only the missing tools are installed
new_case
start=$work/start
grep -v '^libze1 ' "$work/all" > "$start"
runtime_packages=libze1=1.34.0-1~26.04~ppa1
sources_want 0 1 "$runtime_packages" | sed 2d > "$work/some.want"
fresh "only a package of the PPA is missing" 0 --route runtime --yes
calls_are "no key, no source of Intel, no tool" "$work/some.want"
grep -v '^intel-oneapi-umf-1.2 ' "$work/all" > "$start"
sources_want 1 0 intel-oneapi-umf-1.2=1.2.0-116 | sed 2d > "$work/some.want"
fresh "only a package of Intel is missing" 0 --route runtime --yes
calls_are "no add-apt-repository, no tool" "$work/some.want"
sed 's/^libze1 .*/& config-files/' "$work/all" > "$start"
sources_want 0 1 "$runtime_packages" | sed 2d > "$work/some.want"
fresh "a package that was removed, but whose configuration dpkg still has, is missing" 0 --route runtime --yes
calls_are "it is installed" "$work/some.want"
sed 's/^libze1 .*/libze1 1.28.2-2/' "$work/all" > "$start"
fresh "an older version is installed" 0 --route runtime --yes
calls_are "the pinned one is installed" "$work/some.want"
grep -v '^bubblewrap ' "$work/all" > "$start"
printf '%s\n' "sudo apt-get update" "sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y bubblewrap" > "$work/some.want"
fresh "only bubblewrap is missing" 0 --route runtime --yes
calls_are "no source, no tool" "$work/some.want"
grep -E '^(curl|gnupg) ' "$work/all" > "$start"
sed '2s/ curl gnupg / /' "$work/runtime.calls" > "$work/some.want"
fresh "two of the four tools are there" 0 --route runtime --yes
calls_are "only the other two are installed" "$work/some.want"

# the versions that are offered
start=$work/none
with libze1 1.99.0-1
export OFFERED=$work/changed
fresh "a pinned version is not offered" 4 --route runtime --yes
says "the message names the package, both versions and the option" libze1 1.34.0-1~26.04~ppa1 1.99.0-1 --allow-newer
! grep -q libze1 "$CALLS"
check "nothing was installed" $?
fresh "with --allow-newer the newer version is taken" 0 --route runtime --yes --allow-newer
grep -q ' libze1=1.99.0-1 ' "$CALLS" && grep -q ' libigc2=2.42.14-1~26.04 ' "$CALLS"
check "it is named in the command, and the others keep the pinned version" $?
# the note comes twice: before the installation, when the newer version is chosen, and after it, when it is found installed
note='note: libze1 1.99.0-1 is newer than the tested 1.34.0-1~26.04~ppa1. This combination was not tested.'
awk -v note="$note" '/^\+ sudo env .* libze1=1\.99\.0-1 / { ran = 1 } $0 == note { n[ran + 0]++ } END { exit !(ran && n[0] == 1) }' "$work/err"
check "the note names the package and both versions before the installation" $?
awk -v note="$note" '/^\+ sudo env .* libze1=1\.99\.0-1 / { ran = 1 } $0 == note { n[ran + 0]++ } END { exit !(ran && n[1] == 1) }' "$work/err"
check "and again after it" $?
{ cat "$work/all"; echo "libze1 1.99.0-1"; } > "$work/both"
OFFERED=$work/both fresh "with --allow-newer, but the pinned version is offered too" 0 --route runtime --yes --allow-newer
calls_are "the pinned version is taken" "$work/runtime.calls"
! grep -q 'is newer than the tested' "$work/err"
check "then no package is called newer" $?
says "the general note stands before the question" "note: --allow-newer: a newer version can take the place of a tested one. Such a combination was not tested."
start=$work/all
fresh "--allow-newer with every pinned version installed" 0 --route runtime --yes --allow-newer
! grep -q 'is newer than the tested' "$work/err"
check "no package is called newer" $?
no_calls "--allow-newer, all installed"
start=$work/none
for two in "1.98.0-1 1.99.0-1" "1.99.0-1 1.98.0-1"; do
    { grep -v '^libze1 ' "$work/all"; printf 'libze1 %s\n' $two; } > "$work/both"
    OFFERED=$work/both fresh "with --allow-newer and $two offered" 0 --route runtime --yes --allow-newer
    grep -q ' libze1=1.99.0-1 ' "$CALLS"
    check "the newest is taken" $?
done
grep -v '^libze1 ' "$work/all" > "$work/both"
OFFERED=$work/both fresh "no version is offered" 4 --route runtime --yes --allow-newer
says "the message says so" "libze1: sluice was tested with version 1.34.0-1~26.04~ppa1, but the package sources offer no version of it."
with libze1 1.28.2-2
fresh "an older version is not taken, also with --allow-newer" 4 --route runtime --yes --allow-newer
says "the message says that only a newer one would be" "but the package sources offer 1.28.2-2." "The option --allow-newer takes only a newer version."
! grep -q libze1 "$CALLS"
check "nothing was installed" $?
with intel-oneapi-openmp-2026.2 2026.2.9-1
fresh "--allow-newer does not apply to the packages of the oneAPI release" 4 --route runtime --yes --allow-newer
! grep -q libze1 "$CALLS"
check "nothing was installed" $?
APT_CACHE_FAILS=1 fresh "apt-cache madison failing stops with status 5" 5 --route runtime --yes
says "the message names apt-cache" "apt-cache madison"
! grep -q libze1 "$CALLS"
check "nothing was installed" $?

echo "the script was started $starts times"
[ $fail -eq 0 ] && rm -rf "$work"
exit $fail
