#!/bin/bash
# Q4.5: the dense-attention limit of qwen4exp (2,051 tokens, docs/dev/model.md). A prompt of exactly 2,051 tokens runs (CPU, no generation); one of 2,052 stops with the
# message that names the limit and exits with status 1, whatever the batch it fell in.
# Usage: tests/test_q4_stop.sh <model part 1 .gguf> <build dir> <oracle dir>. Skips (77) without the model or the oracle.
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
work=$build/q4_stop_work
rm -rf "$work"
mkdir -p "$work"
# The 1,314 ids of the long prompt, then the first of them again: 2,051 and 2,052 tokens.
python3 -I - "$oracle/p1314.ids" "$work" <<'PY'
import sys
ids = open(sys.argv[1]).read().split()
for n in (2051, 2052):
    open("%s/p%d.ids" % (sys.argv[2], n), "w").write("\n".join((ids + ids)[:n]) + "\n")
PY
run() { "$build/sluice" -m "$model" --cpu --tokens "$work/p$1.ids" -n 0 --temp 0 -b 512 -c 4096 --cache-mib 6144 > "$work/run$1.log" 2>&1; }
run 2051 || { tail -3 "$work/run2051.log"; echo "q4_stop: 2,051 tokens must run"; exit 1; }
if run 2052; then echo "q4_stop: 2,052 tokens must stop"; exit 1; fi
grep -q "the context would reach 2052 tokens.*exact only up to 2051 tokens" "$work/run2052.log" || { tail -3 "$work/run2052.log"; echo "q4_stop: no message naming the limit"; exit 1; }
echo "q4_stop: PASS (2,051 runs, 2,052 stops with the message)"
