#!/bin/bash
# Q4.5 item 5: greedy generation of qwen4exp on the CPU, no test switch: 64 tokens after the oracle's 37-token prompt against the reference's own greedy tokens.
# Rule: two runs of the same model agree token for token until a near-tie of the two best logits flips; the reference's untiled run (noise) diverges from its tiled
# run at step 22 (oracle p37g64.ids and p37g64u.ids), so sluice must follow the reference for at least those 22 steps (and it is also checked that the first 17 steps
# have the reference's top token, as the output rule demands: tests/test_q4_forward.sh judges them by logits).
# Usage: tests/test_q4_gen.sh <model part 1 .gguf> <build dir> <oracle dir>. Skips (77) without the model or the oracle.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
here=$(cd "$(dirname "$0")" && pwd)
if [ ! -f "$model" ] || [ ! -f "$oracle/p37g64.ids" ]; then
    echo "no Qwen4 model or recorded generation ($oracle/p37g64.ids): skipped"
    exit 77
fi
. "$here/isolate_config.sh"
work=$build/q4_gen_work
rm -rf "$work"
mkdir -p "$work"
"$build/sluice" -m "$model" --cpu --tokens "$oracle/p37.ids" -n 64 --temp 0 --ignore-eos -c 4096 --cache-mib 6144 --dump-logits "$work/eng.logits" > "$work/run.log" 2>&1
python3 -I - "$work/eng.logits" "$oracle/p37g64.ids" "$oracle/p37g64u.ids" <<'PY'
import array, sys
V = 248320
a = array.array("f")
with open(sys.argv[1], "rb") as f:
    a.frombytes(f.read())
n = len(a) // V
eng = [max(range(V), key=a[k * V:(k + 1) * V].__getitem__) for k in range(n)]
ref = [int(x) for x in open(sys.argv[2]).read().split()]
unt = [int(x) for x in open(sys.argv[3]).read().split()]
def first(x, y):
    return next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
fe, fu = first(eng, ref), first(unt, ref)
print("q4_gen: %d steps, sluice follows the reference for %d, the reference's untiled run for %d" % (n, fe, fu))
if n != len(ref) or fe < fu:
    print("q4_gen: FAIL (sluice must follow the reference for at least %d steps)" % fu)
    sys.exit(1)
print("q4_gen: PASS")
PY
