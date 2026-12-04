#!/bin/bash
# Unit test of tools/ref_compare.cpp (the Qwen4 noise-gauge and verdict tool) on synthetic dumps: builds the tool with g++ and runs tests/test_ref_compare.py.
# Usage: tests/test_ref_compare.sh [build dir]. Needs g++ and python3, no model.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
build=${1:-build}
work=$build/ref_compare_test
mkdir -p "$work"
${CXX_REF:-g++} -O2 -std=c++17 -Wall -Wextra "$here/../tools/ref_compare.cpp" -o "$work/ref_compare"
python3 -I "$here/test_ref_compare.py" "$work/ref_compare" "$work"
rm -rf "$work"
