#!/bin/sh
# The replay executables must fail on an empty corpus (a replay that ran nothing would pass for nothing).
# usage: check_empty.sh WORKDIR REPLAY_EXE...
work=$1
shift
mkdir -p "$work/empty" || exit 1
for exe in "$@"; do
    if "$exe" "$work/empty" > "$work/out.txt" 2>&1; then
        echo "$exe passed on an empty corpus" >&2
        exit 1
    fi
    if ! grep -q "no inputs in" "$work/out.txt"; then
        echo "$exe failed on an empty corpus, but not with the 'no inputs' message:" >&2
        cat "$work/out.txt" >&2
        exit 1
    fi
done
echo "every replay refuses an empty corpus"
