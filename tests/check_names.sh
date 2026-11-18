#!/bin/bash
# Y6 check: after the rename and the removal of Vulkan, no tracked file outside the allow-list names the old binary
# (build/engine, build-sycl/engine), an ENGINE_ setting or Vulkan. Usage: tests/check_names.sh [repo]
repo=${1:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$repo" || exit 1
# Intentional mentions: the history in docs/results.md and docs/plan.md, the license, this script, and the host emulation of the former
# Vulkan shaders' math that tests/test_sycl_kernels.cpp keeps as a test oracle.
# The file list is git's: tracked files plus untracked ones that are not ignored (docs/roadmap/ is left out). Outside a git
# checkout, or without git, the list would be empty and the check would prove nothing, so it fails.
command -v git > /dev/null || { echo "FAIL: git is not installed, the check cannot list the repository files"; exit 1; }
tracked=$(git ls-files) || { echo "FAIL: $repo is not a git checkout, the check cannot list the repository files"; exit 1; }
untracked=$(git ls-files --others --exclude-standard) || { echo "FAIL: git ls-files --others failed"; exit 1; }
[ -n "$tracked" ] || { echo "FAIL: git lists no files in $repo"; exit 1; }
files=$(printf '%s\n%s\n' "$tracked" "$untracked" | sort -u | grep -v -e '^$' -e '^docs/results.md$' -e '^docs/plan.md$' -e '^LICENSE$' -e '^tests/check_names.sh$' -e '^docs/roadmap/' -e '^tests/test_sycl_kernels.cpp$')
bad=$(echo "$files" | xargs grep -n -I -e 'build/engine' -e 'build-sycl/engine' -e 'ENGINE_' -e '[Vv]ulkan' \
    -e 'cmake/embed_spv' -e '--target engine' -e '"b", "engine"' -e 'test_gpu' -e '"tools", "cmake"' -e '"cmake", "tools"' 2>/dev/null)
bad2=$(grep -n -I -e 'build/engine' -e 'build-sycl/engine' -e 'ENGINE_' tests/test_sycl_kernels.cpp)
if [ -n "$bad$bad2" ]; then
    echo "old names still present:"; echo "$bad"; echo "$bad2"; exit 1
fi
echo "ok: no build/engine, ENGINE_ or Vulkan outside the allow-list"
