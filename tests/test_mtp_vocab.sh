#!/bin/bash
# Q4.9f-c-draft: the reduced draft vocabulary's host state (src/sycl/mtp_vocab.h, tests/test_mtp_vocab.cpp) under AddressSanitizer and UndefinedBehaviorSanitizer. Needs g++ with the sanitizers, no model, no SYCL.
# Usage: tests/test_mtp_vocab.sh [build dir]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
work=${1:-build}/mtp_vocab_work
mkdir -p "$work"
${CXX_REF:-g++} -O1 -g -std=c++17 -fsanitize=address,undefined -fno-sanitize-recover=all -I"$here/../src" "$here/test_mtp_vocab.cpp" -o "$work/test_mtp_vocab"
"$work/test_mtp_vocab"
rm -rf "$work"
