#!/bin/bash
# Q4.5 item 5: greedy generation of qwen4exp on the CPU, no test switch: 64 tokens after the oracle's 37-token prompt against the reference's own greedy tokens.
# Rule: two runs of the same model agree token for token until a near-tie of the two best logits flips; the reference's untiled run (noise) diverges from its tiled
# run at step 22 (oracle p37g64.ids and p37g64u.ids), so sluice must follow the reference for at least those 22 steps (and it is also checked that the first 17 steps
# have the reference's top token, as the output rule demands: tests/test_q4_forward.sh judges them by logits).
# Q4_GPU=1 (Q4.9e, the q4_gpu_gen registrations): the same run on the GPU (no --cpu), with its own work directory; then a run of 8 tokens with the profile of the small calls
# (SLUICE_GPU_PROFILE=1 SLUICE_TEST_Q4_PROF_DECODE=1): its one table, and the same logits as the unprofiled run.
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
if [ -n "${Q4_GPU:-}" ]; then
# The profile of the small calls. The counts: the prompt (37 tokens for p37, below the 256 of Q4_TIMING_MIN and below the batch size) is one decode call of all its tokens, and with drafting off
# main.c decodes every one of the -n generated tokens in a call of its own, the last one too: 1 + n calls and prompt + n tokens (p37, -n 8: 9 calls, 45 tokens).
SLUICE_GPU_PROFILE=1 SLUICE_TEST_Q4_PROF_DECODE=1 "$build/sluice" -m "$model" "${engine[@]}" --tokens "$oracle/$p.ids" -n 8 --temp 0 --ignore-eos --draft-max 0 -c 4096 --cache-mib 6144 --dump-logits "$work/$p.prof.logits" > "$work/$p.prof.out" 2> "$work/$p.prof.log" || { tail -3 "$work/$p.prof.log"; echo "q4_gen: FAIL (the profiled run)"; exit 1; }
python3 -I - "$work/$p.prof.log" "$work/$p.prof.logits" "$work/$p.logits" "$oracle/$p.ids" 8 <<'PY'
import re, sys
log, prof, plain, ids, n = sys.argv[1:5] + [int(sys.argv[5])]
def fail(why):
    print("q4_gen: FAIL (profile of the small calls: %s)" % why)
    sys.exit(1)
lines = open(log, errors="replace").read().split("\n")
heads = [i for i, l in enumerate(lines) if l.startswith("gpu profile q4 small calls")]
if len(heads) != 1: fail("%d tables, not 1" % len(heads))
if any(l.startswith("gpu profile q4 batch") for l in lines): fail("a table of a large batch")
head = lines[heads[0]]
m = re.search(r": (\d+) calls, (\d+) tokens, wall ([\d.]+) s, [\d.]+ ms a token \(steps run one at a time\):$", head)
if not m: fail("header: " + head)
n_prompt = len(open(ids).read().split())
want = (1 + n, n_prompt + n)
if (int(m[1]), int(m[2])) != want: fail("%s calls and %s tokens, not %d and %d" % ((m[1], m[2]) + want))
rows = {}
for l in lines[heads[0] + 1:]:
    r = re.match(r"  (\S+|\(not timed\)) +(-?[\d.]+) s +-?[\d.]+% +(\d+) runs +-?[\d.]+ ms a token$", l)
    if not r: break
    rows[r[1]] = (float(r[2]), int(r[3]))
if "(not timed)" not in rows: fail("no row (not timed)")
if rows.get("output", (0, 0))[1] != want[0]: fail("the stage output has %d runs, not one a call (%d)" % (rows.get("output", (0, 0))[1], want[0]))
total, wall = sum(t for t, _ in rows.values()), float(m[3])
if wall <= 0 or abs(total - wall) > 0.0005 * (len(rows) + 1) + 1e-9: fail("the rows sum to %.3f s, the wall is %.3f s" % (total, wall)) # every number is rounded to 1 ms
# the logits: one row for the prompt and one a generated token, so the dump of n tokens is the start of the unprofiled run's
size = (1 + n) * 248320 * 4
a, b = open(prof, "rb").read(), open(plain, "rb").read(size)
if len(a) != size or a != b: fail("the logits differ from the unprofiled run's (%d bytes, want %d)" % (len(a), size))
print("q4_gen: PASS (profile of the small calls: %d calls, %d tokens, %d rows, wall %.3f s, logits equal)" % (want + (len(rows), wall)))
PY
fi
done
clean_dumps "$build" "$work"
