#!/bin/bash
# Q4.6: the 2,051-token stop of Q4.5 is gone (the indexer selects blocks above it). Prompts of 2,051 and 2,052 tokens, the two sides of the old limit, run and exit with status 0, and
# a generation that goes past the limit runs too.
# Usage: tests/test_q4_long.sh <model part 1 .gguf> <build dir> <oracle dir>. Skips (77) without the model or the oracle.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
here=$(cd "$(dirname "$0")" && pwd)
if [ ! -f "$model" ] || [ ! -f "$oracle/p1314.ids" ]; then
    echo "no Qwen4 model or recorded oracle ($oracle): skipped"
    exit 77
fi
. "$here/isolate_config.sh"
work=$build/q4_long_work
rm -rf "$work"
mkdir -p "$work"
# The 1,314 ids of the long prompt, then the first of them again: 2,051 and 2,052 tokens.
python3 -I - "$oracle/p1314.ids" "$work" <<'PY'
import sys
ids = open(sys.argv[1]).read().split()
for n in (2051, 2052):
    open("%s/p%d.ids" % (sys.argv[2], n), "w").write("\n".join((ids + ids)[:n]) + "\n")
PY
run() { "$build/sluice" -m "$model" --cpu --tokens "$work/p$1.ids" -n "$2" --temp 0 --ignore-eos --draft-max 0 -b 512 -c 4096 --cache-mib 6144 > "$work/run$1.log" 2>&1; }
for n in 2051 2052; do
    rc=0
    run $n 0 || rc=$?
    if [ "$rc" != 0 ] || grep -q "exact only up to" "$work/run$n.log"; then tail -3 "$work/run$n.log"; echo "q4_long: $n tokens must run (exit status $rc)"; exit 1; fi
done
rc=0
run 2051 3 || rc=$?
if [ "$rc" != 0 ]; then tail -3 "$work/run2051.log"; echo "q4_long: a generation past 2,051 tokens must run (exit status $rc)"; exit 1; fi
echo "q4_long: PASS (2,051 and 2,052 tokens run with exit status 0, and a generation past the old limit)"
