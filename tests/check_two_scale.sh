#!/bin/bash
# Q4.12k-b1 round 3: source guard for the batch (prompt-path) XMX kernels in src/sycl/kernels.cpp, which cannot run without a GPU. Every batch kernel must take the two-step path (two zero-masked
# weight tiles, then two_scale_combine of src/sycl/two_scale.h, whose arithmetic tests/test_qdecode.c checks against ggml's weights) for every type with a scale per 16 weights
# (TWO_SCALE<T>: Q6_K, IQ2_XS, IQ2_S, IQ1_M), not for Q6_K alone. Usage: tests/check_two_scale.sh [repo]
repo=${1:-$(cd "$(dirname "$0")/.." && pwd)}
k=$repo/src/sycl/kernels.cpp
[ -f "$k" ] || { echo "FAIL: $k missing"; exit 1; }
fail=0
count() { grep -c -e "$1" "$k"; }
chk() { # description, got, want
    if [ "$2" != "$3" ]; then echo "FAIL: $1: $2, want $3"; fail=1; fi
}
chk "kernels with the two-step flag (TWO = TWO_SCALE<T>)" "$(count 'constexpr bool TWO = TWO_SCALE<T>')" 5
chk "combinations through two_scale_combine" "$(count 'two_scale_combine(static_cast<int>(wm\[e\]), static_cast<int>(wh\[e\])')" 5
chk "second scales stored by decode_weights for TWO_SCALE" "$(count 'if constexpr (TWO_SCALE<T>) ar.hipre')" 1
chk "mm_run: packed second operand and hipre chosen by two_scale_type" "$(count 'pre && two_scale_type(type) ? 2 : 1')$(count 'a.hipre = two_scale_type(type)')" 11
chk "mm_quant, mm_expert combinations with the scales of both halves (Cs[e], Cs[SCN + e])" "$(count 'wh\[e\]), Cs\[e\], Cs\[SCN + e\])')" 4
chk "decode-once combination with Lo[e], Hi[e]" "$(count 'wh\[e\]), Lo\[e\], Hi\[e\])')" 1
chk "a flag tied to Q6_K alone (constexpr bool ... = T == T_Q6_K)" "$(count 'constexpr bool [A-Za-z0-9_]* = T == T_Q6_K')" 0
chk "if constexpr (T == T_Q6_K)" "$(count 'if constexpr (T == T_Q6_K)')" 0
chk "a runtime type == T_Q6_K choice in mm_run" "$(count 'type == T_Q6_K')" 0
# the hand-written products of the two sums with their scales must be gone
chk "wm * scale + wh * scale written by hand" "$(count 'static_cast<int>(wm\[e\]) \* [A-Za-z]*\[[^]]*\] + static_cast<int>(wh')" 0
[ $fail = 0 ] && echo "two_scale: PASS" || exit 1
