#!/bin/bash
# Q4.5 item 5: greedy generation of qwen4exp on the CPU, no test switch: 64 tokens after the oracle's 37-token prompt against the reference's own greedy tokens.
# Rule: two runs of the same model agree token for token until a near-tie of the two best logits flips; the reference's untiled run (noise) diverges from its tiled
# run at step 22 (oracle p37g64.ids and p37g64u.ids), so sluice must follow the reference for at least those 22 steps (and it is also checked that the first 17 steps
# have the reference's top token, as the output rule demands: tests/test_q4_forward.sh judges them by logits).
# Q4_GPU=1 (Q4.9e, the q4_gpu_gen registrations): the same run on the GPU (no --cpu), with its own work directory.
# Usage: tests/test_q4_gen.sh <model part 1 .gguf> <build dir> <oracle dir> [prompt ...]. A prompt is an oracle set (default p37) with
# <prompt>.ids, <prompt>g64.ids and <prompt>g64u.ids. prompt:N also requires at least N steps, the noise's value when the oracle was recorded: without it a damaged or
# wrong <prompt>g64.ids lowers the bar together with itself (both numbers are measured against that file). Skips (77) without the model or the oracle.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
here=$(cd "$(dirname "$0")" && pwd)
shift 3
[ $# -gt 0 ] || set -- p37
for spec in "$@"; do
    p=${spec%%:*}
    if [ ! -f "$model" ] || [ ! -f "$oracle/${p}g64.ids" ]; then
        echo "no Qwen4 model or recorded generation ($oracle/${p}g64.ids): skipped"
        exit 77
    fi
done
. "$here/isolate_config.sh"
# an oracle directory named oracle<suffix> gets its own work directory
engine=(--cpu)
suffix=
if [ -n "${Q4_GPU:-}" ]; then engine=(--stats); suffix=_gpu; fi # --stats: the table that check_gpu_forward.py reads
work=$build/q4_gen_work$(basename "$oracle" | sed 's/^oracle//')$suffix
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
for spec in "$@"; do
p=${spec%%:*}
floor=0
case $spec in *:*) floor=${spec#*:} ;; esac
"$build/sluice" -m "$model" "${engine[@]}" --tokens "$oracle/$p.ids" -n 64 --temp 0 --ignore-eos --draft-max 0 -c 4096 --cache-mib 6144 --dump-logits "$work/$p.logits" > "$work/$p.log" 2>&1
if [ -n "${Q4_GPU:-}" ]; then python3 -I "$here/check_gpu_forward.py" "$work/$p.log" || { tail -3 "$work/$p.log"; echo "q4_gen: FAIL (not the GPU forward)"; exit 1; }; fi
# the noise runs: the untiled one and, when recorded, one without llamafile; the one that leaves the reference first counts
r=$oracle/${p}g64r.ids
[ -f "$r" ] || r=$oracle/${p}g64u.ids
python3 -I - "$work/$p.logits" "$oracle/${p}g64.ids" "$oracle/${p}g64u.ids" "$p" "$floor" "$r" <<'PY'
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
fe, fu = first(eng, ref), min(first(unt, ref), first([int(x) for x in open(sys.argv[6]).read().split()], ref))
print("q4_gen %s: %d steps, sluice follows the reference for %d, its noise runs for %d" % (sys.argv[4], n, fe, fu))
need = max(fu, int(sys.argv[5]))
if n != len(ref) or fe < need:
    print("q4_gen: FAIL (sluice must follow the reference for at least %d steps)" % need)
    sys.exit(1)
print("q4_gen: PASS")
PY
done
clean_dumps "$build" "$work"
