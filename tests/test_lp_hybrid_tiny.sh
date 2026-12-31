#!/bin/bash
# LP-B12: the sparse path of the GPU forward (src/sycl/lp_sparse.cpp) in the loop of the CPU forward of the tiny Qwen4, on the OpenCL CPU device (docs/dev/testing.md, "The sparse path on the
# device"; cmake/lp_b12.cmake; a JIT build, -DSLUICE_SYCL_TARGET=). sluice_lp is sluice with the hooks of tests/lp_hybrid.cpp: at every indexer layer of every batch the device selects and attends
# with the batch's arguments (SLUICE_TEST_LP_HYBRID=check|sel|full, see there). Random token sequences, each well past the model's sparse limit (35 tokens), at many lengths and batch sizes:
#   1. check: the device's picks against the CPU's (tools/sel_compare.py --exact: both break ties by block id, so every set must be identical and no position missing); the attention output against
#      the CPU's scan over the same list (2e-5 of the largest value);
#   2. sel and full: the forward goes on with the device's selection (and attention): it runs through, and its output stays within the noise of the CPU's own (top token, 1 - cosine).
# Usage: tests/test_lp_hybrid_tiny.sh <tiny dir> <build dir (JIT)>. Skips (77) without the tiny set, a JIT build or an OpenCL CPU device. SLUICE_TEST_EMULATOR='sde64 -lnl --' runs the CPU model under
# Intel SDE (the kernels' JIT compile is cached in <build>/lp_sycl_cache: the first run of a fresh cache takes about 8 minutes, the next ones about a minute a sequence).
# SLUICE_TEST_LP_LENGTHS="36 64 ..." sets the lengths (default 44 128 512 1024); SLUICE_TEST_NUMPY_PYTHON is a python with numpy for tools/sel_compare.py (carl: /home/kevin/tools/q4tiny-venv/bin/python).
set -eu
tiny=${1:-}
build=$(cd "${2:-build}" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
bin=$build/sluice_lp
if [ -z "$tiny" ] || [ ! -f "$tiny/gguf/tiny-bf16.gguf" ] || [ ! -x "$bin" ]; then
    echo "no tiny Qwen4 tiny-bf16.gguf ($tiny) or no sluice_lp (a SYCL build with -DSLUICE_SYCL_TARGET=): skipped"
    exit 77
fi
tiny=$(cd "$tiny" && pwd)
. "$here/isolate_config.sh"
work=$build/lp_hybrid
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
export SYCL_CACHE_PERSISTENT=1 SYCL_CACHE_DIR=$build/lp_sycl_cache
py=${SLUICE_TEST_NUMPY_PYTHON:-python3}
"$py" -c "import numpy" 2>/dev/null || { echo "no python with numpy (SLUICE_TEST_NUMPY_PYTHON): skipped"; exit 77; }
engine=("$bin")
if [ -n "${SLUICE_TEST_EMULATOR:-}" ]; then read -r -a emu <<< "$SLUICE_TEST_EMULATOR"; engine=("${emu[@]}" "$bin"); fi
lengths=${SLUICE_TEST_LP_LENGTHS:-"44 128 512 1024"}
fail=0
mkid() { # length -> ids file: a seeded generator, vocabulary 1024 (the tiny model's tokens below 1024)
    python3 -I - "$1" "$work/L$1.ids" <<'PY'
import sys
n, out = int(sys.argv[1]), sys.argv[2]
s = 12345 + n
ids = []
for _ in range(n):
    s = (s * 6364136223846793005 + 1442695040888963407) % (1 << 64)
    ids.append((s >> 33) % 1024)
open(out, "w").write("\n".join(map(str, ids)) + "\n")
PY
}
run() { # name length batch mode
    local name=$1 len=$2 ub=$3 mode=$4
    SLUICE_TEST_LP_HYBRID=$mode SLUICE_TEST_LP_STATS="$work/$name.stats" \
        SLUICE_TEST_DUMP_IDX="$work/$name.cpu.sel" SLUICE_TEST_DUMP_IDX_SCORES="$work/$name.cpu.scores" \
        SLUICE_TEST_LP_DUMP_IDX="$work/$name.gpu.sel" SLUICE_TEST_LP_DUMP_IDX_SCORES="$work/$name.gpu.scores" \
        "${engine[@]}" -m "$tiny/gguf/tiny-bf16.gguf" --cpu --tokens "$work/L$len.ids" -n 8 --temp 0 --ignore-eos --draft-max 0 -b "$ub" -c $((len + 64)) --cache-mib 512 \
        --dump-logits "$work/$name.logits" > "$work/$name.out" 2> "$work/$name.err" || { tail -5 "$work/$name.err"; echo "lp_hybrid_tiny: FAIL (sluice_lp $name)"; return 1; }
}
judge() { # name
    local name=$1
    "$py" -I "$repo/tools/sel_compare.py" "$work/$name.cpu.sel" "$work/$name.gpu.sel" --ref-scores "$work/$name.cpu.scores" --other-scores "$work/$name.gpu.scores" --k 8 --eps 1e-5 \
        --noise-mean-overlap 1.0 --margin 0 --exact > "$work/$name.cmp" || { cat "$work/$name.cmp"; echo "lp_hybrid_tiny: FAIL ($name: selection not identical)"; return 1; }
    python3 -I - "$work/$name.cmp" "$work/$name.stats" <<'PY' || { echo "lp_hybrid_tiny: FAIL ($name: statistics)"; return 1; }
import re, sys
cmp_, stats = open(sys.argv[1]).read(), open(sys.argv[2]).read()
m = re.search(r"pairs (\d+)\s+identical (\d+) \(([\d.]+)\)", cmp_)
pairs, ident = int(m.group(1)), int(m.group(2))
assert pairs > 0, "no sparse pair"
assert ident == pairs, "identical %d of %d pairs" % (ident, pairs)
a = re.search(r"attention: (\d+) tokens compared, worst max\|cpu - device\| / max\|cpu\| ([\d.e+-]+) .*, (\d+) above", stats)
assert int(a.group(1)) > 0, "no attention output compared"
assert float(a.group(2)) <= 2e-5, "attention deviation %s of the largest value" % a.group(2)
assert int(a.group(3)) == 0
print("   %d pairs, %d identical (%.2f%%); attention: %s tokens compared, worst %s" % (pairs, ident, 100.0 * ident / pairs, a.group(1), a.group(2)))
PY
}
# the kernels on random data first (no model)
"$build/test_sycl_lp" > "$work/unit.log" 2>&1 || { rc=$?; [ $rc = 77 ] && { echo "no OpenCL CPU device: skipped"; exit 77; }; tail -5 "$work/unit.log"; echo "lp_hybrid_tiny: FAIL (test_sycl_lp)"; exit 1; }
n=0
for len in $lengths; do
    mkid "$len"
    ubs=(512 64 128 7)
    ub=${ubs[$((n % 4))]}
    n=$((n + 1))
    echo "length $len, batch $ub"
    run "c$len" "$len" "$ub" check && judge "c$len" || fail=1
done
# the forward goes on with the device's selection and attention
len=$(echo $lengths | awk '{print $NF}')
for mode in sel full; do
    run "$mode$len" "$len" 128 "$mode" || { fail=1; continue; }
    cat "$work/$mode$len.stats" | tail -2 | sed 's/^/   /'
    python3 -I "$here/lp_logit_cmp.py" "$work/c$len.logits" "$work/$mode$len.logits" 1024 > "$work/$mode$len.logcmp" || { cat "$work/$mode$len.logcmp"; echo "lp_hybrid_tiny: FAIL ($mode: logits)"; fail=1; }
    cat "$work/$mode$len.logcmp" | sed 's/^/   /'
done
[ "$fail" = 0 ] || exit 1
clean_dumps "$build" "$work"
echo "lp_hybrid_tiny: PASS"
