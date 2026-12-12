#!/bin/bash
# Q4.10k-d-draft round 2: every test switch of tests/test_sycl_pack.cpp is named in docs/dev/testing.md, the row extractor the test names exists in the tree and is named in docs/dev/tools.md.
# usage: cpuh/docs_check.sh [ROOT]   (ROOT: the tree to check, default this one; the mutation copies of the round-2 evidence pass theirs)
cd "${1:-$(dirname "$0")/..}"
rc=0
for v in $(grep -o 'getenv("[A-Z_0-9]*")' tests/test_sycl_pack.cpp | sed 's/getenv("//; s/")//' | sort -u); do
    grep -q "$v" docs/dev/testing.md || { echo "FAIL: $v is not documented in docs/dev/testing.md"; rc=1; }
done
tool=$(grep -o 'tools/[a-z_]*\.py' tests/test_sycl_pack.cpp | sort -u)
[ -n "$tool" ] || { echo "FAIL: the test names no extractor"; rc=1; }
for t in $tool; do
    [ -f "$t" ] || { echo "FAIL: $t is named by the test and not in the tree"; rc=1; }
    grep -q "$(basename $t)" docs/dev/tools.md || { echo "FAIL: $t is not documented in docs/dev/tools.md"; rc=1; }
done
[ $rc = 0 ] && echo "docs_check: ok"
exit $rc
