#!/bin/bash
# Y6 check: after the rename and the removal of Vulkan, no tracked file outside the allow-list names the old binary
# (build/engine, build-sycl/engine), an ENGINE_ setting or Vulkan; and (KO-BF16-SWITCH W2) after the removal of oneMKL, none names
# an identifier of it: its build options, its settings, its functions, its source file or its bench. Usage: tests/check_names.sh [repo]
repo=${1:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$repo" || exit 1
# Intentional mentions: the history under docs/history/ (it keeps the names of its time), the license, this script, and the host emulation of the former
# Vulkan shaders' math that tests/test_sycl_kernels.cpp keeps as a test oracle.
# The file list is git's: tracked files plus untracked ones that are not ignored (docs/roadmap/ is left out). Outside a git
# checkout, or without git, the list would be empty and the check would prove nothing, so it fails.
command -v git > /dev/null || { echo "FAIL: git is not installed, the check cannot list the repository files"; exit 1; }
tracked=$(git ls-files) || { echo "FAIL: $repo is not a git checkout, the check cannot list the repository files"; exit 1; }
untracked=$(git ls-files --others --exclude-standard) || { echo "FAIL: git ls-files --others failed"; exit 1; }
[ -n "$tracked" ] || { echo "FAIL: git lists no files in $repo"; exit 1; }
files=$(printf '%s\n%s\n' "$tracked" "$untracked" | sort -u | grep -v -e '^$' -e '^docs/history/' -e '^LICENSE$' -e '^tests/check_names.sh$' -e '^docs/roadmap/' -e '^tests/test_sycl_kernels.cpp$')
bad=$(echo "$files" | xargs grep -n -I -e 'build/engine' -e 'build-sycl/engine' -e 'ENGINE_' -e '[Vv]ulkan' \
    -e 'cmake/embed_spv' -e '--target engine' -e '"b", "engine"' -e 'test_gpu' -e '"tools", "cmake"' -e '"cmake", "tools"' 2>/dev/null)
bad2=$(grep -n -I -e 'build/engine' -e 'build-sycl/engine' -e 'ENGINE_' tests/test_sycl_kernels.cpp)
# The oneMKL identifiers (the word oneMKL itself stays legal), in every listed file and in tests/test_sycl_kernels.cpp. The only lines that may hold one are the dated
# records below, each given as "file:the whole line" and matched as a fixed string against the whole line (grep -x -F), so a re-wrap of other lines does not
# move them and any other line with an identifier fails, in those files too. A record line that is edited on purpose must be edited here with it: an entry
# that no longer matches exactly one line of its file fails the check.
IFS= read -r -d '' mkl_records <<'MKL_RECORDS_END'
tests/q4_layer_floors.txt:# Q4.10k-a: eight antirez entries (L1, L3, L38 at n120: hc_gate, hc_mixed, and hc_gate#1 and hc_mixed#1 of L3) were RAISED to the deviations with oneMKL's BF16 GEMM (the in-house kernel, SLUICE_NO_ONEMKL=1, stays far
tests/q4_layer_floors.txt:# KO-BF16-SWITCH WL (2026-12-22): 13 DASLab entries (IQ3_S 9, IQ3_XXS 4; n120) were RE-RECORDED with SLUICE_Q4L_RECORD, each the larger of the in-house kernel (SLUICE_NO_ONEMKL=1) and the own BF16
MKL_RECORDS_END
mkl_records=${mkl_records%$'\n'}
mkl_files=$(printf '%s\n%s\n' "$tracked" "$untracked" | sort -u | grep -v -e '^$' -e '^docs/history/' -e '^LICENSE$' -e '^tests/check_names.sh$' -e '^docs/roadmap/')
mkl_hits=$(echo "$mkl_files" | xargs grep -H -I -e 'SLUICE_NO_ONEMKL' -e 'SLUICE_ONEMKL' -e 'SLUICE_MKL_ROOT' -e 'SLUICE_TEST_EXPECT_ONEMKL' -e 'sk_have_onemkl' -e 'sk_onemkl_round' \
    -e 'kernels_onemkl' -e 'onemkl_bf16_bench' 2>/dev/null)
bad3=$(echo "$mkl_hits" | grep -v -e '^$' | grep -v -x -F -f <(printf '%s\n' "$mkl_records"))
while IFS= read -r rec; do
    n=$(echo "$mkl_hits" | grep -c -x -F -e "$rec")
    [ "$n" -eq 1 ] || bad3=$(printf '%s\nthe record exemption matches %s lines, not 1 (edit the list in tests/check_names.sh with the record): %s' "$bad3" "$n" "$rec")
done <<< "$mkl_records"
if [ -n "$bad$bad2$bad3" ]; then
    echo "old names still present:"; echo "$bad"; echo "$bad2"; echo "$bad3"; exit 1
fi
echo "ok: no build/engine, ENGINE_, Vulkan or oneMKL identifier outside the allow-list"
