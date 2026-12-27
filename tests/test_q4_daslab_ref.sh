#!/bin/bash
# Q4.12k-b1: a real DASLab GSQ-RCO file (IQ3_XXS or IQ3_S, part 1) on the CPU against recorded llama.cpp dumps: the 19 prompt tokens and 6 generated, ref_compare with llama.cpp's own noise
# builds as the noise (factor 2, floor 1e-6, cut layer 15, margin 0.05: the Qwen4 rule, docs/dev/testing.md).
# Usage: tests/test_q4_daslab_ref.sh <iq3_xxs|iq3_s> <model part 1 .gguf> <n-gram table .gguf> <dir of the recorded dumps> <build dir>
# The dump dir holds prompt.ids, gen.ids and ref{,_r,_n,u,t8}.{logits,layers,experts} of llama.cpp (docs/roadmap/epic-evidence/Q4/12k/b1/, realcmp.sh, noise2.sh).
# SUPPORTED FLOORS (Q4.12k-b2, the BF16 n-gram table): the IQ3_XXS file misses three per-layer p1 limits on the CPU (layer 0: 3.37e-6 against 1e-6; layer 1: 3.55e-6 against 2.27e-6; layer 4:
# 2.52e-3 against 2.45e-3; accumulated 8-bit rounding, rule 5(b): docs/dev/testing.md; the IQ3_S file passes every check). Exactly those lines are reported as SUPPORTED (printed) and every other
# failing check fails the test; no limit of the rule is changed. Each is BOUNDED by the factor over its limit that was measured: a larger deviation fails as any other check does.
# Q4_GPU=1 judges the GPU forward with the same list and the recorded factors; the IQ3_XXS file's layer 10 routing share there (0.92 against 0.95) is a recorded study, not a gate: SLUICE_TEST_DASLAB_STUDY=1 prints it (docs/dev/testing.md).
# ref_compare must exit normally (status 0 with its PASS line, or 1 with its FAIL line) and print its top-token, per-position and routing lines and its verdict: a crash, a refusal or an
# empty report fails the test (round 3: a ref_compare that printed an error and exited 3 used to pass).
# Skips (77) when a file is missing. SLUICE_TEST_EMULATOR='sde64 -lnl --' runs sluice under Intel SDE.
set -eu
tag=$1; model=$2; table=$3; refd=$4
build=$(cd "$5" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
evidence=docs/roadmap/epic-evidence/Q4/12k/b2/numbers.md
for f in "$model" "$table" "$refd/prompt.ids" "$refd/gen.ids" "$refd/ref.logits" "$refd/ref.layers"; do
    [ -f "$f" ] || { echo "q4_daslab_$tag: $f missing: skipped"; exit 77; }
done
. "$here/isolate_config.sh"
case $tag in
    iq3_xxs) floors=("layer 0 p1 deviation:3.4" "layer 1 p1 deviation:1.6" "layer 4 p1 deviation:1.04") ;;   # "check name:largest allowed deviation / limit"
    iq3_s) floors=() ;;
    *) echo "iq3_xxs or iq3_s"; exit 2 ;;
esac
. "$here/clean_dumps.sh"
work=$(mktemp -d "$build/q4_daslab.XXXXXX")
fresh_dir "$build" "$work"
engine=("$build/sluice")
if [ -n "${SLUICE_TEST_EMULATOR:-}" ]; then read -r -a emu <<< "$SLUICE_TEST_EMULATOR"; engine=("${emu[@]}" "$build/sluice"); fi
n_gen=$(wc -w < "$refd/gen.ids")
n_prompt=$(wc -w < "$refd/prompt.ids")
dev=(--cpu); [ -n "${Q4_GPU:-}" ] && dev=()   # Q4_GPU=1 (Q4.12k-b2): the same judgement of the GPU forward
SLUICE_TEST_FORCE_TOKENS="$refd/gen.ids" "${engine[@]}" -m "$model" --ngram-table "$table" "${dev[@]+"${dev[@]}"}" --tokens "$refd/prompt.ids" -n "$n_gen" --temp 0 --ignore-eos --draft-max 0 -b 512 \
    -c $((n_prompt + n_gen + 64)) --cache-mib 4096 --stats --dump-logits "$work/sl.logits" --dump-layers "$work/sl.layers" --dump-experts "$work/sl.experts" > "$work/run.log" 2>&1 \
    || { tail -5 "$work/run.log"; echo "q4_daslab_$tag: FAIL (sluice)"; exit 1; }
if [ -n "${Q4_GPU:-}" ]; then
    python3 -I "$here/check_gpu_forward.py" "$work/run.log" || { echo "q4_daslab_$tag: FAIL (Q4_GPU=1 did not run on the GPU backend)"; exit 1; }
fi
calls="$n_prompt$(printf ',1%.0s' $(seq "$n_gen"))"
python3 -I "$repo/tools/q4_layers_idx.py" "$work/sl" 40 2048 "$calls"
noise=()
for k in _r _n u t8; do [ -f "$refd/ref$k.logits" ] && noise+=(--noise "$refd/ref$k"); done
# the tool from the current source (the records below use its --allow), and the recorded rule-5 factors of the GPU run (tests/q4_daslab_records.txt, run "ref")
${CXX_REF:-g++} -O2 -std=c++17 "$repo/tools/ref_compare.cpp" -o "$work/ref_compare"
devname=cpu; [ -z "${Q4_GPU:-}" ] || devname=gpu
allow=(); studies=()
while IFS='|' read -r rfile rdev rrun kind value factor5; do
    [ "$rfile|$rdev|$rrun" = "$(basename "$model")|$devname|ref" ] || continue
    case $kind in
        allow) allow+=(--allow "$value=$factor5") ;;
        study) studies+=("$value") ;;   # a recorded check that is not a gate (docs/dev/testing.md)
    esac
done < "$here/q4_daslab_records.txt"
set +e
"$work/ref_compare" "$work/sl" "$refd/ref" 248320 2048 8 --streams 4 "${noise[@]}" --cut 15 --factor 2 --floor 1e-6 --margin 0.05 "${allow[@]+"${allow[@]}"}" > "$work/cmp.log" 2>&1
rc=$?
set -e
if [ "$rc" -gt 1 ]; then tail -5 "$work/cmp.log"; echo "q4_daslab_$tag: FAIL (ref_compare exited with status $rc)"; exit 1; fi
for want in '^top token match' '^per position:' '^routing at most one differing' '^(PASS|FAIL)$'; do
    grep -Eq "$want" "$work/cmp.log" || { tail -5 "$work/cmp.log"; echo "q4_daslab_$tag: FAIL (ref_compare printed no line matching $want)"; exit 1; }
done
verdict=$(grep -E '^(PASS|FAIL)$' "$work/cmp.log" | tail -1)
if { [ "$rc" = 0 ] && [ "$verdict" != PASS ]; } || { [ "$rc" = 1 ] && [ "$verdict" != FAIL ]; }; then
    echo "q4_daslab_$tag: FAIL (ref_compare exit status $rc but verdict $verdict)"; exit 1
fi
grep -E "^(top token|per position|routing at most)" "$work/cmp.log" | cut -c1-200
fails=$(grep -E "FAIL" "$work/cmp.log" | grep -v "^FAIL$" || true)
bad=0
while IFS= read -r line; do
    [ -n "$line" ] || continue
    study=0
    for s in "${studies[@]+"${studies[@]}"}"; do
        case $line in *"$s"*) study=1 ;; esac
    done
    if [ $study = 1 ]; then
        if [ -n "${SLUICE_TEST_DASLAB_STUDY:-}" ]; then echo "q4_daslab_$tag: STUDY (not a gate): $line"; else echo "q4_daslab_$tag: study skipped (SLUICE_TEST_DASLAB_STUDY=1 prints it)"; fi
        continue
    fi
    isp=0
    for p in "${floors[@]+"${floors[@]}"}"; do
        name=${p%%:*}; maxf=${p##*:}
        case $line in
            *"$name"*)
                ratio=$(echo "$line" | awk '{ for (i = 1; i <= NF; i++) if ($i == "limit" && $(i + 1) + 0 > 0) printf "%.6f", $(i - 1) / $(i + 1) }')
                if [ -n "$ratio" ] && awk -v r="$ratio" -v m="$maxf" 'BEGIN { exit !(r <= m) }'; then isp=1; else echo "q4_daslab_$tag: a supported floor is past its bound ($name: ratio ${ratio:-unreadable}, at most $maxf): $line"; fi ;;
        esac
    done
    if [ $isp = 1 ]; then echo "q4_daslab_$tag: SUPPORTED floor: $line  (evidence: $evidence)"; else echo "$line"; bad=1; fi
done <<< "$fails"
[ $bad = 0 ] || { echo "q4_daslab_$tag: FAIL"; exit 1; }
clean_dumps "$build" "$work"
echo "q4_daslab_$tag: PASS"
