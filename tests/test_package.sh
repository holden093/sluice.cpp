#!/bin/bash
# tools/package.sh makes a tarball that works where it is unpacked (docs/dev/build.md, "The package"): the script builds a CPU-only package from
# nothing; then the tarball's name, file list, modes, times and contents are checked, and the four programs run from it, without the source tree's
# files. The script's refusals are checked too. No model file, no GPU. What this test does not see: docs/dev/testing.md, "The package".
# Usage: tests/test_package.sh BUILD_DIR VERSION MAKE_SYNTH STAND_IN_SERVER
unset CDPATH # with it, cd can go to another directory and print it
build=$(cd "$1" && pwd) || exit 1
version=$2; synth=$3; server=$4
src=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
. "$src/tests/isolate_config.sh"
work=$build/package_work
rm -rf "$work"
mkdir -p "$work/home" "$work/state" "$work/elsewhere" "$work/unpacked" || exit 1
work=$(cd "$work" && pwd -P)
export HOME=$work/home XDG_STATE_HOME=$work/state
unset SLUICE_PROFILE_DIR SLUICE_AGENT_PROMPT_DIR

# What this test knows by itself. It is not read from the files that are checked: what is taken out of them must be missed here.
# The statement about binaries, on one line of the README of the tarball (tools/package_README.txt) and of docs/dev/build.md, "The package".
phrase='The project publishes no binary'
build_bins=(sluice-agent sluice-download sluice-server)                                  # real binaries built in build dir
programs=(sluice-agent sluice-cli sluice-download sluice-server)                         # all that bin/ holds (sluice-cli is a symlink)
texts=(CHANGELOG.md LICENSE licenses/geist-OFL.txt licenses/llhttp-LICENSE licenses/llhttp-LICENSE-MIT licenses/stb-LICENSE licenses/yyjson-LICENSE) # in share/doc/sluice/
epoch=1000000000                                                         # the time that every entry of the tarball gets

fail=0
check() { # WHAT STATUS
    if [ "$2" -eq 0 ]; then echo "$1: PASS"; else echo "$1: FAIL"; fail=1; fi
}
stop() { echo "FAIL: $*"; exit 1; }
launch() { # PROGRAM ARGS...: from another directory, under SLUICE_TEST_LAUNCHER (a prefix of several words), with a time limit
    # shellcheck disable=SC2086
    (cd "$work/elsewhere" && timeout 120 $SLUICE_TEST_LAUNCHER "$@" < /dev/null)
}

# 1. the script succeeds, and the tarball's name has the version that ctest passes. The start is a hard one: a relative path, from the folder above
# the source tree, by a caller whose environment would change the build: CDPATH (cd uses it for such a path), CFLAGS (cmake), DESTDIR (the install).
name=sluice-$version-linux-x86_64-lunarlake-cpu
[ -x "$src/tools/package.sh" ] || stop "there is no program tools/package.sh"
above=$(dirname "$src")
(cd "$above" && env CDPATH="$above" CFLAGS=-DSLUICE_TEST_CALLER_ENV DESTDIR="$work/destdir" SOURCE_DATE_EPOCH=$epoch \
    "${src##*/}/tools/package.sh" --cpu-only "$work/build") > "$work/package.log" 2>&1
rc=$?

# the options of the build are the fixed ones, and nothing of the caller's environment is in it
if [ -f "$work/build/CMakeCache.txt" ]; then
    bad=0
    for option in CMAKE_BUILD_TYPE=Release SLUICE_MARCH=lunarlake SLUICE_PACKAGE=ON SLUICE_SYCL=OFF CMAKE_C_FLAGS=; do
        grep -qxE "${option%%=*}:[A-Z]+=${option#*=}" "$work/build/CMakeCache.txt" ||
            { echo "  wanted $option, found $(grep "^${option%%=*}:" "$work/build/CMakeCache.txt")"; bad=1; }
    done
    check "the build has the fixed options, whatever the caller's environment" $bad
fi
[ $rc -eq 0 ] || { tail -n 40 "$work/package.log"; stop "tools/package.sh --cpu-only failed"; }
tarball=$work/build/$name.tar.gz
made=$(cd "$work/build" && ls -- *.tar.gz 2> /dev/null)
[ "$made" = "$name.tar.gz" ] || stop "the tarball is '$made', not '$name.tar.gz'"
check "the package is built, with the version $version in its name" 0
[ "$(cd "$work/build" && find . -maxdepth 1 -type f -perm -u+x | sed 's|^\./||' | LC_ALL=C sort)" = "$(printf '%s\n' "${build_bins[@]}")" ]
check "only the three real binaries are built" $?
[ -L "$work/build/sluice-cli" ] && [ "$(readlink "$work/build/sluice-cli")" = "sluice-agent" ]
check "sluice-cli in build dir is a relative symlink to sluice-agent" $?
sum=$(sha256sum "$tarball" | cut -d' ' -f1)
grep -qxF "tarball: $tarball" "$work/package.log" && grep -qxF "size:    $(stat -c %s "$tarball") bytes" "$work/package.log" &&
    grep -qxF "sha256:  $sum" "$work/package.log"
check "the script prints the tarball's path, size and sha256" $?

# what the script refuses, and its help: no build
refuse() { # WHAT STATUS TEXT COMMAND...: a non-zero STATUS (any: another than 0) and TEXT in the output
    local what=$1 want=$2 text=$3 rc
    shift 3
    (cd "$work/elsewhere" && timeout 300 "$@" < /dev/null) > "$work/refused.log" 2>&1
    rc=$?
    if [ "$want" = any ]; then [ $rc -ne 0 ] && [ $rc -ne 124 ]; else [ $rc -eq "$want" ]; fi && grep -qF -e "$text" "$work/refused.log"
    check "$what (status $rc)" $?
}
package=("$src/tools/package.sh" --cpu-only)
refuse "a build directory that is not empty is refused" any "is not empty" env SOURCE_DATE_EPOCH=$epoch "${package[@]}" "$work/build"
[ "$(sha256sum "$tarball" | cut -d' ' -f1)" = "$sum" ]
check "the tarball in it is unchanged" $?
mkdir "$work/hidden" && echo x > "$work/hidden/.kept"
refuse "a build directory with only a hidden file is refused" any "is not empty" env SOURCE_DATE_EPOCH=$epoch "${package[@]}" "$work/hidden"
[ "$(ls -A "$work/hidden")" = .kept ]
check "the hidden file is alone in it" $?
echo x > "$work/file"
refuse "a file as build directory is refused" any "is not a directory" env SOURCE_DATE_EPOCH=$epoch "${package[@]}" "$work/file"
refuse "a SOURCE_DATE_EPOCH that is no number is refused" any "not a number of seconds" env SOURCE_DATE_EPOCH=x "${package[@]}" "$work/none"
mkdir -p "$work/nogit/tools" && cp "$src/tools/package.sh" "$work/nogit/tools/"
refuse "no date for the files is refused" any "there is no date" env -u SOURCE_DATE_EPOCH "$work/nogit/tools/package.sh" --cpu-only "$work/none"
refuse "an unknown option is refused" 2 "usage: tools/package.sh" env SOURCE_DATE_EPOCH=$epoch "${package[@]}" --no-such-option "$work/none"
refuse "two build directories are refused" 2 "usage: tools/package.sh" env SOURCE_DATE_EPOCH=$epoch "${package[@]}" "$work/none" "$work/none2"
refuse "--help prints the usage" 0 "usage: tools/package.sh" "${package[@]}" --help
[ ! -e "$work/none" ] && [ ! -e "$work/none2" ] && [ ! -e "$work/nogit/build" ]
check "a refused start makes no build directory" $?

# 2. the file list, the modes and the owner, read from the finished tarball
tar -tzf "$tarball" > "$work/entries" || stop "tar cannot read the tarball"
[ "$(cut -d/ -f1 "$work/entries" | sort -u)" = "$name" ]
check "one top directory, $name" $?
grep -v '/$' "$work/entries" | sed "s|^$name/||" | LC_ALL=C sort > "$work/files"
LC_ALL=C sort "$src/tools/package_files.txt" | diff - "$work/files" > "$work/files.diff"
check "the files are those of tools/package_files.txt" $?
cat "$work/files.diff"
tar --numeric-owner -tvzf "$tarball" | awk -v top="$name/" '
    { if ($6 == top "bin/sluice-cli") {
          if (substr($1, 1, 1) != "l" || $2 != "0/0" || $8 != "sluice-agent") { print "wrong symlink (" top "bin/sluice-cli -> sluice-agent 0/0 expected): " $0; bad = 1 }
          next
      }
      want = $1 ~ /^d/ ? "drwxr-xr-x" : index($6, top "bin/") == 1 ? "-rwxr-xr-x" : "-rw-r--r--"
      if ($1 != want || $2 != "0/0") { print "wrong mode or owner (" want " 0/0 expected): " $0; bad = 1 } }
    END { exit bad || !NR }'
check "programs 0755, sluice-cli symlink, other files 0644, owner 0/0" $?
python3 -I - "$tarball" $epoch << 'EOF'
import gzip, sys, tarfile
path, epoch = sys.argv[1], int(sys.argv[2])
bad = []
head = open(path, "rb").read(10)
if head[3] != 0 or head[4:8] != bytes(4):
    bad.append("the gzip header holds a file name or a time: " + head.hex())
if gzip.open(path).read(265)[257:] != b"ustar  \0":
    bad.append("the tar is not in the gnu format")
with tarfile.open(path) as t:
    entries = t.getmembers()
for m in entries:
    if m.mtime != epoch:
        bad.append("%s has the time %s, not %d" % (m.name, m.mtime, epoch))
    if m.uname or m.gname:
        bad.append("%s has the owner names '%s' and '%s'" % (m.name, m.uname, m.gname))
names = [m.name.split("/") for m in entries]
if not names or names != sorted(names):
    bad.append("the entries are not sorted by name")
print("".join("  %s\n" % b for b in bad), end="")
sys.exit(bool(bad))
EOF
check "every entry has the time SOURCE_DATE_EPOCH, no owner name and its sorted place, and the gzip header no time and no name" $?

# 3. unpacked: every file but the programs and README equals its source, and no profile, prompt or settings file is missing
tar -xzf "$tarball" -C "$work/unpacked" || stop "tar cannot unpack the tarball"
top=$work/unpacked/$name
[ -d "$top/bin" ] || stop "there is no $top/bin"
[ "$(LC_ALL=C ls -A "$top/bin")" = "$(printf '%s\n' "${programs[@]}")" ]
check "bin/ holds the four programs and nothing else" $?
bad=0
for f in "${texts[@]}"; do
    [ -s "$top/share/doc/sluice/$f" ] || { echo "  share/doc/sluice/$f is not in the package"; bad=1; }
done
check "the changelog and the licences are in it" $bad
bad=0
for p in "${programs[@]}"; do
    if [ "$p" = sluice-cli ]; then
        [ -L "$top/bin/sluice-cli" ] && [ "$(readlink "$top/bin/sluice-cli")" = "sluice-agent" ] ||
            { echo "  bin/sluice-cli is not a relative symlink to sluice-agent"; bad=1; }
        continue
    fi
    readelf -SW "$top/bin/$p" | grep -qF ' .symtab ' || { echo "  bin/$p has no symbol table: it is stripped"; bad=1; }
done
check "the programs are not stripped and sluice-cli links to sluice-agent" $bad
source_of() { # the source of a file of the tarball, empty if this test does not know the file
    case $1 in
        share/doc/sluice/CHANGELOG.md | share/doc/sluice/LICENSE) echo "${1##*/}" ;;
        share/doc/sluice/licenses/yyjson-LICENSE) echo third_party/yyjson/LICENSE ;;
        share/doc/sluice/licenses/llhttp-LICENSE) echo third_party/llhttp/LICENSE ;;
        share/doc/sluice/licenses/llhttp-LICENSE-MIT) echo third_party/llhttp/LICENSE-MIT ;;
        share/doc/sluice/licenses/geist-OFL.txt) echo src/server/web/fonts/OFL.txt ;;
        share/doc/sluice/licenses/stb-LICENSE) echo third_party/stb/LICENSE ;;
        share/sluice/agent/*) echo "src/agent/models/${1#share/sluice/agent/}" ;;
        share/sluice/config.json) echo "catalog/config.json" ;;
        share/sluice/profiles/*) echo "profiles/${1#share/sluice/profiles/}" ;;
    esac
}
bad=0; n=0
while IFS= read -r f; do
    case $f in bin/sluice-agent | bin/sluice-cli | bin/sluice-download | bin/sluice-server | README) continue ;; esac
    from=$(source_of "$f")
    if [ -z "$from" ] || ! cmp -s "$src/$from" "$top/$f"; then echo "  $f is not equal to its source '$from'"; bad=1; fi
    n=$((n + 1))
done < "$work/files"
[ $bad -eq 0 ] && [ $n -gt 0 ]
check "$n data files equal their sources" $?
bad=0
while IFS= read -r f; do
    [ -f "$top/share/sluice/profiles/${f#"$src/profiles/"}" ] || { echo "  $f is not in the package"; bad=1; }
done < <(find "$src/profiles" -type f)
for f in "$src"/src/agent/models/*.prompt "$src"/src/agent/models/*.profile; do
    [ -f "$top/share/sluice/agent/${f##*/}" ] || { echo "  $f is not in the package"; bad=1; }
done
check "every profile, prompt and settings file is in it" $bad
sed "s/@VERSION@/$version/g" "$src/tools/package_README.txt" | cmp - "$top/README" && grep -qF "$version" "$top/README" && ! grep -q '@' "$top/README"
check "README is tools/package_README.txt with the version" $?
for f in "$top/README" "$src/docs/dev/build.md"; do
    grep -qF "$phrase" "$f"
    check "${f##*/} says on one line: $phrase" $?
done

# 4. nothing of the build machine
grep -rlaF -e "$src" "$top" > "$work/paths"
[ $? -eq 1 ]
check "no file holds the path of the source tree" $?
cat "$work/paths"

# 5. the four programs start from another directory
for p in "${programs[@]}"; do
    out=$(launch "$top/bin/$p" --version 2> "$work/err")
    rc=$?
    [ $rc -eq 0 ] && [ "$out" = "$p $version" ]
    check "$p --version (status $rc, '$out')" $?
done

# 6. sluice-server loads synthetic qwen4exp models with the unpacked profiles
"$synth" "$work/models" > "$work/models.txt" || stop "make_synth failed"
q4=$(sed -n 1p "$work/models.txt")
q4s=$(sed -n 2p "$work/models.txt")
server_opts=(--port 0 --no-config --cpu --cache-mib 64 -c 512 -b 16 -t 2)
srv_check() { # LABEL ARGS...
    local label=$1; shift
    python3 -I - "$top/bin/sluice-server" "$work/elsewhere" "$label" "$@" << 'EOF'
import http.client, json, os, shlex, signal, subprocess, sys
exe, cwd, label, *args = sys.argv[1:]
launcher = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
p = subprocess.Popen(launcher + [exe] + args, cwd=cwd, stdin=subprocess.DEVNULL,
                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
try:
    line = p.stdout.readline().strip()
    if not line.startswith("listening "):
        err = p.communicate(timeout=30)[1]
        print("FAIL:", label, "stdout=%r stderr=%r" % (line, err[:400]))
        sys.exit(1)
    port = int(line.split()[1])
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", "/health")
    r = c.getresponse()
    body = r.read().decode("utf-8", "replace")
    c.close()
    if r.status != 200:
        print("FAIL:", label, "/health status", r.status, body)
        sys.exit(1)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", "/v1/models")
    r = c.getresponse()
    models = json.loads(r.read().decode("utf-8", "replace"))
    c.close()
    ids = [m.get("id") for m in models.get("data", [])]
    if "sluice" not in ids:
        print("FAIL:", label, "/v1/models missing sluice:", ids)
        sys.exit(1)
finally:
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
    try:
        p.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate(timeout=10)
EOF
}
srv_check "q4s" -m "$q4s" "${server_opts[@]}" -P non-thinking
check "sluice-server loads the single-file synthetic qwen4exp model" $?
srv_check "q4" -m "$q4" "${server_opts[@]}"
check "sluice-server loads the split synthetic qwen4exp model" $?

# 7. without the data files it refuses, and does not look in the source tree
mv "$top/share" "$work/share-away" || exit 1
launch "$top/bin/sluice-server" -m "$q4s" "${server_opts[@]}" -P non-thinking > "$work/none.out" 2> "$work/none.err"
rc=$?
mv "$work/share-away" "$top/share" || exit 1
[ $rc -ne 0 ] && grep -qF "no profile for architecture" "$work/none.err" && ! grep -qF "$src/profiles" "$work/none.err"
check "without share/ it refuses, and names no folder of the source tree (status $rc)" $?
[ $fail -eq 0 ] || tail -n 10 "$work/none.err"

# 8. the agent and sluice-cli talk to the stand-in server
timeout 300 python3 -I "$src/tests/agent/test_agent_client.py" "$top/bin/sluice-agent" "$server" "$work/client" "$top/share/sluice/agent" > "$work/client.log" 2>&1
rc=$?
check "sluice-agent --once against the stand-in server" $rc
[ $rc -eq 0 ] || tail -n 20 "$work/client.log"

python3 -I - "$top/bin/sluice-cli" "$server" "$work/cli" << 'EOF' > "$work/cli.log" 2>&1
import os, select, signal, subprocess, sys
cli, srv, wd = sys.argv[1:4]
os.makedirs(wd, exist_ok=True)
p = subprocess.Popen([srv, "--port", "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
try:
    if not select.select([p.stdout], [], [], 10)[0]:
        raise RuntimeError("stand-in did not print listening line: " + p.stderr.read())
    line = p.stdout.readline().strip()
    if not line.startswith("listening "):
        raise RuntimeError("bad stand-in line: %r stderr=%r" % (line, p.stderr.read()))
    port = int(line.split()[1])
    r = subprocess.run([cli, "-u", "http://127.0.0.1:%d" % port, "-p", "hello", "--no-config"],
                       cwd=wd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not r.stdout.strip():
        print("rc:", r.returncode, "stdout:", repr(r.stdout), "stderr:", repr(r.stderr))
        sys.exit(1)
finally:
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
    p.communicate(timeout=15)
EOF
rc=$?
check "sluice-cli -p against the stand-in server" $rc
[ $rc -eq 0 ] || tail -n 20 "$work/cli.log"

[ $fail -eq 0 ] && rm -rf "$work"
exit $fail
