#!/usr/bin/env python3
"""Y5d mutations on a disposable copy of the sources (default build/y5d/mut), never on the repository.
Usage: y5d_mutate.py EVIDENCE_DIR NAME [RUNS]    NAME: X1 X2 X3 X4 X5 X5g F_link
Copies the sources, applies the NAME patch (it must change the file exactly once), builds the test target, runs it RUNS times (default 1),
and saves the build log, each run's output and exit code, and the sha256 of the test file under EVIDENCE_DIR/mutations/NAME/.
The copy is deleted afterwards. A mutation is caught when every run exits non-zero."""
import hashlib, os, shutil, subprocess, sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = os.path.join(REPO, "models", "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
ENV = dict(os.environ, LD_LIBRARY_PATH="/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib")
K = "src/sycl/kernels.cpp"
G = "src/sycl/gpu_sycl.cpp"
PATCHES = {
    # (file, old, new, test target)
    "X1": (K, "            const uint8_t *wbase = (set ? ar.table2 : ar.table)[t.group];\n            float *const yo = set ? ar.y2 : ar.y;\n            const uint32_t subs = ar.n_in / 32, nsc",
           "            const uint8_t *wbase = (set ? ar.table2 : ar.table)[t.group == 3 ? 2 : t.group]; // MUTATION X1: the 4th expert reads the 3rd expert's weights\n            float *const yo = set ? ar.y2 : ar.y;\n            const uint32_t subs = ar.n_in / 32, nsc", "test_sycl_kernels"),
    "X2": (K, "                        const sycl::float4 pp = p4[j4];\n                            const sycl::int4 vv = v4[j4];",
           "                        const sycl::float4 pp = p4[j4 ^ 1u]; // MUTATION X2: the 16 terms of a chunk are added in another order\n                            const sycl::int4 vv = v4[j4 ^ 1u];", "test_sycl_kernels"),
    "X3": (K, "            float *const yo = set ? ar.y2 : ar.y;\n            const uint32_t subs = ar.n_in / 32, nsc", "            float *const yo = ar.y2 ? (set ? ar.y : ar.y2) : ar.y; // MUTATION X3: gate and up outputs swapped\n            const uint32_t subs = ar.n_in / 32, nsc", "test_sycl_kernels"),
    "X4": (K, "            if (row0 >= ar.n_rows) return;\n            const TileDesc t = tile_of(ar.tiles, ar.n, g);\n            const uint8_t *wbase = (set ? ar.table2", "            if (row0 + R >= ar.n_rows) return; // MUTATION X4: the last row block is skipped\n            const TileDesc t = tile_of(ar.tiles, ar.n, g);\n            const uint8_t *wbase = (set ? ar.table2", "test_sycl_kernels"),
    "X5": (K, "    if (!g_experts_mv || !a.tiles || n_tiles == 0", "    if (true || !a.tiles || n_tiles == 0 /* MUTATION X5: dispatch back to the joint_matrix kernels */", "test_sycl_kernels"),
    "X5g": (K, "    if (!g_experts_mv || !a.tiles || n_tiles == 0", "    if (true || !a.tiles || n_tiles == 0 /* MUTATION X5g: dispatch back to the joint_matrix kernels */", "test_sycl_gpu"),
    "F_link": ("CMakeLists.txt", "-no-intel-lib=libimf -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)", "-no-intel-lib=libimf) # MUTATION F_link", "test_sycl_kernels"),
}

def sh(cmd, cwd, log):
    with open(log, "ab") as f:
        f.write(("$ %s  (cwd %s)\n" % (cmd, cwd)).encode())
        f.flush()
        return subprocess.run(cmd, shell=True, cwd=cwd, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode

def main():
    ev, name = os.path.abspath(sys.argv[1]), sys.argv[2]
    runs = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    out = os.path.join(ev, "mutations", name)
    os.makedirs(out, exist_ok=True)
    work = os.path.join(REPO, "build", "y5d", "mut")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    for d in ("src", "tests", "tools", "cmake"):
        shutil.copytree(os.path.join(REPO, d), os.path.join(work, d))
    shutil.copy(os.path.join(REPO, "CMakeLists.txt"), work)
    fn, old, new, target = PATCHES[name]
    p = os.path.join(work, fn)
    s = open(p).read()
    if True:
        if s.count(old) != 1:
            sys.exit("%s: the patch matches %d times in %s" % (name, s.count(old), fn))
        s = s.replace(old, new)
    open(p, "w").write(s)
    open(os.path.join(out, "patch.diff"), "w").write(subprocess.run(["diff", "-u", os.path.join(REPO, fn), p], capture_output=True, text=True).stdout)
    test = os.path.join(work, "tests", target + ".cpp")
    open(os.path.join(out, "test.sha256"), "w").write(hashlib.sha256(open(test, "rb").read()).hexdigest() + "  tests/%s.cpp\n" % target)
    log = os.path.join(out, "build.log")
    open(log, "w").close()
    cfg = ("cmake -S . -B b -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2025.3/bin/icpx -DENGINE_SYCL=ON -DENGINE_VULKAN=OFF -DENGINE_TEST_MODEL=" + MODEL)
    rc = sh(cfg, work, log) or sh("cmake --build b -j8 --target %s" % target, work, log)
    if rc:
        sys.exit("%s: build failed, see %s" % (name, log))
    codes = []
    for r in range(1, runs + 1):
        with open(os.path.join(out, "run%d.log" % r), "wb") as f:
            rc = subprocess.run([os.path.join(work, "b", target), MODEL], cwd=REPO, env=dict(ENV, SYCL_CHECK_Y5D_ONLY="1") if target == "test_sycl_kernels" and name != "F_link" else ENV, stdout=f, stderr=subprocess.STDOUT).returncode
        codes.append(rc)
        print("%s run %d exit %d" % (name, r, rc))
    open(os.path.join(out, "exit-codes.txt"), "w").write(" ".join(map(str, codes)) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    print("%s: %s" % (name, "CAUGHT" if all(c != 0 for c in codes) else "NOT CAUGHT"))

main()
