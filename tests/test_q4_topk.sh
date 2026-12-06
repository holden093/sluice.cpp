#!/bin/bash
# Q4.6: the replica of std::partial_sort (src/model_topk.c) against the standard library, many ties (tests/test_q4_topk.cpp). Needs gcc and g++, no model.
# Usage: tests/test_q4_topk.sh [build dir]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
work=${1:-build}/q4_topk_work
mkdir -p "$work"
${CC_REF:-gcc} -O2 -c "$here/../src/model_topk.c" -o "$work/model_topk.o"
${CXX_REF:-g++} -O2 -std=c++17 "$here/test_q4_topk.cpp" "$work/model_topk.o" -o "$work/test_q4_topk"
"$work/test_q4_topk"
rm -rf "$work"
