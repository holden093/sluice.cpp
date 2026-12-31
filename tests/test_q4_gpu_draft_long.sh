#!/bin/bash
# LP-B3: drafting past the GPU's dense reach (2,051 tokens of context), on a real Qwen4 file with an MTP head, on the GPU (the sparse selection and list attention on):
#   (a) a prompt of 2,030 tokens and 48 generated: the context crosses 2,051 during the generation, so a verify batch straddles the limit (dense tokens and sparse tokens in one batch);
#   (b) the 8,192-token prompt and 48 generated tokens: every verify batch is sparse.
# Each case runs undrafted (--draft-max 0) and at depth 1 (the default, named here): the greedy text must be byte-identical (the verify batch of a draft gives the same tokens as plain decodes),
# the drafted run must have drafted (its --stats say so), and both must be the GPU's (tests/check_gpu_forward.py) with the sparse attention on the device.
# F2, the head's short pass: where its output is not used (the prompt, the verified rows of a round) the MTP head writes its cells and indexer keys only and skips the rest of its layer;
# SLUICE_Q4_MTP_FULL_CATCHUP=1 runs the whole layer there. Each prompt runs drafted with both passes and a prompt cache saved after the generation (it holds every slot's K, V and raw indexer keys, the
# head's included, and the pending hidden state): the two files must be byte-equal, the texts and the drafted, accepted and rounds counts too, and the short pass must have used fewer head experts
# (the statistics count those of the passes that run the head's MoE: equal counts mean that the short pass did not run). At 8,192 tokens three draft steps after each of 4 tokens (--dump-mtp:
# logits and hidden state) must be byte-equal too: they read the pooled indexer keys, which the cache file does not hold.
# The undrafted 2,030-token run also has the second level of the GPU profile (SLUICE_GPU_PROFILE=2, docs/dev/gpu-backend.md): each of its four batch tables must hold the names of the calls inside hc_mix,
# deltanet and moe_experts, not those three stages' own names, and the rows must add up to the batch's wall time.
# Usage: tests/test_q4_gpu_draft_long.sh <model part 1 .gguf> <build dir> <oracle dir>. Skips (77) without the model or the oracle's p8k.ids.
set -eu
model=$1
build=$(cd "${2:-build}" && pwd)
oracle=$3
here=$(cd "$(dirname "$0")" && pwd)
if [ ! -f "$model" ] || [ ! -f "$oracle/p8k.ids" ]; then
    echo "no Qwen4 model or $oracle/p8k.ids: skipped"
    exit 77
fi
. "$here/isolate_config.sh"
work=$build/q4_gpu_draft_long_work$(basename "$oracle" | sed 's/^oracle//')
. "$here/clean_dumps.sh"
fresh_dir "$build" "$work"
tr -s ' \n' '\n\n' < "$oracle/p8k.ids" | head -2030 > "$work/p2030.ids"
cp "$oracle/p8k.ids" "$work/p8192.ids"
run() { # name ids ctx depth [VAR=VALUE]
    env "${@:5}" "$build/sluice" -m "$model" --tokens "$work/$2.ids" -n 48 --temp 0 --ignore-eos --draft-max "$4" -b 512 -c "$3" --cache-mib 4096 --stats > "$work/$1.out" 2> "$work/$1.err" \
        || { tail -5 "$work/$1.err"; echo "q4_gpu_draft_long: FAIL (sluice $1)"; exit 1; }
}
passes() { # name ids ctx args...: the same run with the head's short pass (NAME-short) and with its full pass (NAME-full)
    local name=$1 ids=$2 ctx=$3 p
    shift 3
    for p in short full; do
        local sw=(-u SLUICE_Q4_MTP_FULL_CATCHUP)
        [ $p = short ] || sw=(SLUICE_Q4_MTP_FULL_CATCHUP=1)
        env "${sw[@]}" SLUICE_TEST_PCACHE_INTERVAL=2048 "$build/sluice" -m "$model" --tokens "$work/$ids.ids" --temp 0 --ignore-eos -b 512 -c "$ctx" --cache-mib 4096 --stats "${@//PASS/$p}" \
            > "$work/$name-$p.out" 2> "$work/$name-$p.err" || { tail -5 "$work/$name-$p.err"; echo "q4_gpu_draft_long: FAIL (sluice $name-$p)"; exit 1; }
        grep -q "^gpu         MTP head on the GPU" "$work/$name-$p.err" || { echo "q4_gpu_draft_long: FAIL ($name-$p: the head is not on the GPU)"; exit 1; }
    done
}
parts() { # the log of a run of p2030 with SLUICE_GPU_PROFILE=2
    python3 -I - "$1" "$(basename "$oracle")" <<'PY' || exit 1
import re, sys
is_antirez = sys.argv[2].endswith("-antirez") # its mixers and DeltaNet matrices are BF16, which read the float rows: nothing is quantized for them
order = {
    "hc_mix": ["norm", "down", "split"] + ([] if is_antirez else ["quant"]) + ["up", "gate_mix", "combine_norm", "combine"],
    "deltanet": ([] if is_antirez else ["quant_in"]) + ["wqkv", "wqkv_gate", "alpha_beta", "gate", "conv", "gdn", "norm"] + ([] if is_antirez else ["quant_out"]) + ["ssm_out"],
    "moe_experts": ["gate_up", "silu", "quant", "down"],
}
bare_stages = {"hc_mix", "deltanet", "attn_qkv_idxq", "moe_route", "moe_experts", "moe_shared"}
heavy = {"hc_mix.down", "hc_mix.up", "deltanet.wqkv", "deltanet.wqkv_gate", "deltanet.gdn", "deltanet.ssm_out", "moe_experts.gate_up", "moe_experts.down"}
def fail(why):
    print("q4_gpu_draft_long: FAIL (p2030, SLUICE_GPU_PROFILE=2: %s)" % why)
    sys.exit(1)
tables = []
for l in open(sys.argv[1], errors="replace"):
    m = re.match(r"gpu profile q4 batch \d+: pos0=\d+ n=\d+ outputs=\d+, wall ([\d.]+) s ", l)
    if m: tables.append((float(m[1]), []))
    m = re.match(r"  (\S+) +([\d.]+) s +[\d.]+% +(\d+) runs$", l)
    if m and tables: tables[-1][1].append((m[1], float(m[2]), int(m[3])))
if len(tables) != 4: fail("%d tables, not one for each of the 4 batches" % len(tables))
for i, (wall, entries) in enumerate(tables, 1):
    names = [nm for nm, _, _ in entries]
    if len(names) != len(set(names)): fail("batch %d: duplicate row names" % i)
    bad_bare = sorted(bare_stages & set(names))
    if bad_bare: fail("batch %d: unexpected bare stage row(s) %s" % (i, bad_bare))
    rows = {nm: sec for nm, sec, _ in entries}
    runs = {nm: cnt for nm, _, cnt in entries}
    for stage, seq in order.items():
        want_seq = ["%s.%s" % (stage, p) for p in seq]
        have_seq = [nm for nm in names if nm.split(".")[0] == stage]
        if have_seq != want_seq:
            fail("batch %d: %s rows %s, expected order %s" % (i, stage, have_seq, want_seq))
    hc_n = runs["hc_mix.down"]
    hc_same = ["hc_mix.%s" % p for p in ("down", "split", "up", "gate_mix") + (() if is_antirez else ("quant",))]
    if hc_n <= 0 or any(runs[k] != hc_n for k in hc_same):
        fail("batch %d: inconsistent hc_mix run counts %s" % (i, {k: runs[k] for k in hc_same}))
    if runs["hc_mix.combine_norm"] + runs["hc_mix.combine"] != hc_n:
        fail("batch %d: hc_mix.combine_norm (%d) + hc_mix.combine (%d) != %d" % (i, runs["hc_mix.combine_norm"], runs["hc_mix.combine"], hc_n))
    if not (1 <= runs["hc_mix.norm"] < hc_n):
        fail("batch %d: hc_mix.norm runs %d out of [1, %d)" % (i, runs["hc_mix.norm"], hc_n))
    for stage in ("deltanet", "moe_experts"):
        ks = ["%s.%s" % (stage, p) for p in order[stage]]
        if len({runs[k] for k in ks}) != 1 or runs[ks[0]] <= 0:
            fail("batch %d: inconsistent %s run counts %s" % (i, stage, {k: runs[k] for k in ks}))
    if runs["moe_experts.gate_up"] * 2 != hc_n:
        fail("batch %d: moe_experts runs (%d) * 2 != hc_mix runs (%d)" % (i, runs["moe_experts.gate_up"], hc_n))
    zero_heavy = sorted(k for k in heavy if rows[k] <= 0.0)
    if zero_heavy:
        fail("batch %d: heavy part(s) reported 0.000 s (misplaced mark?): %s" % (i, zero_heavy))
    if wall <= 0 or abs(sum(rows.values()) - wall) > 0.0005 * (len(rows) + 1) + 1e-9: fail("batch %d: the rows add up to %.3f s, the wall is %.3f s" % (i, sum(rows.values()), wall)) # every number is rounded to 1 ms
print("q4_gpu_draft_long (p2030): SLUICE_GPU_PROFILE=2: 4 batch tables of %d rows, the names, order, counts and timings inside the three stages complete" % len(tables[0][1]))
PY
}
drafts() { sed -n 's/^draft  *\([0-9]* drafted, [0-9]* accepted, [0-9]* rounds\).*/\1/p' "$1"; }
experts() { sed -n 's/^draft .*, \([0-9]*\) head experts used.*/\1/p' "$1"; }
bad=0
no() { echo "q4_gpu_draft_long: FAIL ($1)"; bad=1; }
for c in "p2030 2200" "p8192 8300"; do
    set -- $c
    if [ "$1" = p2030 ]; then
        run "$1-plain" "$1" "$2" 0 SLUICE_GPU_PROFILE=2
        parts "$work/$1-plain.err"
    else
        run "$1-plain" "$1" "$2" 0
    fi
    run "$1-draft" "$1" "$2" 1
    cmp -s "$work/$1-plain.out" "$work/$1-draft.out" || { echo "q4_gpu_draft_long: FAIL ($1: the drafted text differs from the undrafted one)"; exit 1; }
    [ -s "$work/$1-plain.out" ] || { echo "q4_gpu_draft_long: FAIL ($1: no text)"; exit 1; }
    d=$(sed -n 's/^draft  *\([0-9]*\) drafted.*/\1/p' "$work/$1-draft.err" | head -1)
    [ -n "$d" ] && [ "$d" -gt 0 ] || { echo "q4_gpu_draft_long: FAIL ($1: the depth-1 run drafted nothing)"; exit 1; }
    ! grep -qE "^draft +[0-9]+ drafted" "$work/$1-plain.err" || { echo "q4_gpu_draft_long: FAIL ($1: --draft-max 0 still drafts)"; exit 1; }
    for r in plain draft; do
        grep -q "sparse attention on the device" "$work/$1-$r.err" || { echo "q4_gpu_draft_long: FAIL ($1 $r: the sparse attention is not on)"; exit 1; }
        python3 -I "$here/check_gpu_forward.py" "$work/$1-$r.err" > /dev/null || { echo "q4_gpu_draft_long: FAIL ($1 $r: not the GPU forward)"; exit 1; }
    done
    echo "q4_gpu_draft_long ($1): drafted $d, text identical ($(wc -c < "$work/$1-plain.out") bytes)"
    passes "$1-state" "$1" "$2" -n 48 --draft-max 1 --prompt-cache "$work/$1-PASS.pc"
    a=$work/$1-state-short b=$work/$1-state-full
    cmp "$work/$1-short.pc" "$work/$1-full.pc" || no "$1: the prompt cache files of the head's short and full pass differ"
    cmp "$a.out" "$b.out" || no "$1: the texts of the head's short and full pass differ"
    [ -n "$(drafts "$a.err")" ] && [ "$(drafts "$a.err")" = "$(drafts "$b.err")" ] || no "$1: drafts of the short pass: $(drafts "$a.err"); of the full pass: $(drafts "$b.err")"
    [ "$(experts "$a.err")" -lt "$(experts "$b.err")" ] || no "$1: the short pass is not short: $(experts "$a.err") head experts used, $(experts "$b.err") with the full pass"
    echo "q4_gpu_draft_long ($1): head passes: cache files of $(stat -c %s "$work/$1-short.pc") bytes compared, $(drafts "$a.err"), head experts used $(experts "$a.err") (short) and $(experts "$b.err") (full)"
    rm -f "$work/$1"-short.pc* "$work/$1"-full.pc*
done
passes p8192-steps p8192 8300 -n 4 --draft-max 0 --dump-mtp "$work/p8192-PASS.mtp"
[ -s "$work/p8192-short.mtp" ] || no "p8192: no draft steps were dumped"
cmp "$work/p8192-short.mtp" "$work/p8192-full.mtp" || no "p8192: the draft steps after the short and the full pass differ"
rm -f "$work"/p8192-short.mtp "$work"/p8192-full.mtp
[ "$bad" = 0 ] || exit 1
clean_dumps "$build" "$work"
echo "q4_gpu_draft_long: PASS"
