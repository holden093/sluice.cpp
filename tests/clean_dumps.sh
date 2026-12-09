# Sourced by the tests that write large files into the build tree. Every removal goes through _dumps_dir: it needs a build directory that is not empty and not "/", and a work
# directory that lies strictly inside it once links and ".." are resolved; else it says why, removes nothing and fails.
#
#   fresh_dir BUILD_DIR WORK_DIR    at the start of a test: empties and creates WORK_DIR, and from then on a failing exit prints "dumps kept in WORK_DIR".
#   clean_dumps BUILD_DIR WORK_DIR  once everything passed: removes every regular file over 1 MiB below WORK_DIR except *.log (the logs hold the tables a reader wants);
#                                   links are not followed. SLUICE_TEST_KEEP_DUMPS=1 keeps everything and names the directory.
_dumps_dir() { # build work: prints the resolved work directory
    local build work
    [ -n "${1:-}" ] && [ -n "${2:-}" ] || { echo "clean_dumps: empty path (build \"${1:-}\", work \"${2:-}\"): nothing removed" >&2; return 1; }
    build=$(realpath -e -- "$1" 2>/dev/null) && [ -d "$build" ] && [ "$build" != / ] || { echo "clean_dumps: \"$1\" is not a build directory: nothing removed" >&2; return 1; }
    work=$(realpath -m -- "$2")
    case $work in
        "$build"/?*) printf '%s\n' "$work" ;;
        *) echo "clean_dumps: $work is not inside the build directory $build: nothing removed" >&2; return 1 ;;
    esac
}

_dumps_on_exit() { # the EXIT trap of fresh_dir
    local status=$?
    [ "$status" = 0 ] || echo "dumps kept in $_dumps_work"
}

fresh_dir() {
    local work
    work=$(_dumps_dir "${1:-}" "${2:-}") || return 1
    rm -rf -- "$work"
    mkdir -p -- "$work"
    _dumps_work=$work
    trap _dumps_on_exit EXIT
}

clean_dumps() {
    local work n
    work=$(_dumps_dir "${1:-}" "${2:-}") || return 1
    [ -d "$work" ] || return 0
    if [ "${SLUICE_TEST_KEEP_DUMPS:-}" = 1 ]; then
        echo "dumps kept in $work (SLUICE_TEST_KEEP_DUMPS=1)"
        return 0
    fi
    n=$(find "$work" -type f -size +1M ! -name '*.log' -print -delete | wc -l)
    [ "$n" = 0 ] || echo "removed $n large file(s) from $work (SLUICE_TEST_KEEP_DUMPS=1 keeps them)"
}
