#!/usr/bin/env python3
"""Y5b mutations on a disposable copy of the sources (default build/y5b/mut), never on the repository.
Usage: y5b_mutate.py EVIDENCE_DIR NAME [RUNS]    NAME: E1 E2 E3 E4 E5 M5 K1 K2 R2 R3 R2c R3c F_link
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
    "E1": (K, "                for (uint32_t uu = lane; uu < static_cast<uint32_t>(SCN); uu += 16) {\n                    const uint32_t r = uu / KB, s = uu % KB, u = s * RR + r, sbi = sb0 + s, gr = row0 + r;\n                    Sub d;\n                    if (gr < n_rows && sbi < subs) {",
           "                for (uint32_t uu = lane; uu < static_cast<uint32_t>(SCN); uu += 16) {\n                    const uint32_t r = uu / KB, s = uu % KB, u = s * RR + r, sbi = sb0 + s, gr = row0 + r;\n                    Sub d;\n                    if (before > 0) continue; // MUTATION E1: the second tile of an expert decodes nothing (stale weights)\n                    if (gr < n_rows && sbi < subs) {", "test_sycl_kernels"),
    "E2": (K, "            if (act) {\n                for (int j = 0; j < TN; j++) {\n                    if (static_cast<uint32_t>(j) >= nl) continue;\n                    const uint32_t col = j * 16 + lane;\n                    if (col >= td.count) continue;\n                    const uint32_t m = td.m0 + col, orow = ar.out_idx ? ar.out_idx[m] : m;\n                    auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[j]);",
           "            if (act) {\n                for (int j = 0; j < TN; j++) {\n                    if (static_cast<uint32_t>(j) >= nl) continue;\n                    const uint32_t col = j * 16 + lane;\n                    if (col >= td.count) continue;\n                    const uint32_t m = td.m0 + col + (ti > 0 ? 1 : 0), orow = ar.out_idx ? ar.out_idx[m] : m; // MUTATION E2\n                    auto wa = sycl::ext::oneapi::detail::get_wi_data(sg, acc[j]);", "test_sycl_kernels"),
    "E3": (K, "float *const yo = set ? ar.y2 : ar.y;\n            const uint32_t row0 = rg * RR, n_rows = ar.n_rows;\n            const uint32_t subs", "float *const yo = ar.y2 ? (set ? ar.y : ar.y2) : ar.y; // MUTATION E3: gate and up outputs swapped\n            const uint32_t row0 = rg * RR, n_rows = ar.n_rows;\n            const uint32_t subs", "test_sycl_kernels"),
    "E4": (K, "const uint8_t *wbase = ar.table ? (set ? ar.table2 : ar.table)[t0.group] : ar.w;\n            float *const yo = set ? ar.y2 : ar.y;\n            const uint32_t row0 = rg * RR, n_rows = ar.n_rows;\n            const uint32_t subs = ar.n_in / 32;\n            const size_t row_bytes = ar.row_bytes;\n\n            auto wsp",
           "const uint8_t *wbase = ar.table ? ar.table[t0.group] : ar.w; // MUTATION E4: up is computed with the gate weights\n            float *const yo = set ? ar.y2 : ar.y;\n            const uint32_t row0 = rg * RR, n_rows = ar.n_rows;\n            const uint32_t subs = ar.n_in / 32;\n            const size_t row_bytes = ar.row_bytes;\n\n            auto wsp", "test_sycl_kernels"),
    "K1": ("src/sycl/sycl_kernels.h", "return ((uint64_t)persistent_count << 32) | session_heat;", "return (uint64_t)session_heat; /* MUTATION K1 */", "test_sycl_gpu"),
    "K2": ("src/sycl/sycl_kernels.h", "return ((uint64_t)persistent_count << 32) | session_heat;", "return (uint64_t)persistent_count << 32; /* MUTATION K2 */", "test_sycl_gpu"),
    "M5": (K, "if (type_a != type_b || row_bytes_a != row_bytes_b || type_a == T_F32 || v != MM_FUSED_EXPERT_DEF) {", "if (type_a == T_F32 || v != MM_FUSED_EXPERT_DEF) { /* MUTATION M5: mixed types run the fused kernel with the gate type */", "test_sycl_kernels"),
    "E5": (K, "const TileDesc td = tile_of(ar.tiles, ar.n, g + tt);", "TileDesc td = tile_of(ar.tiles, ar.n, g + tt);\n                if (tt > 0) td.m0 += 1; // MUTATION E5: wrong member offset for the later tiles of an expert (decode-once down kernel)", "test_sycl_kernels"),
    "R4": (G, "for (size_t i = 0; i < (size_t)L * (size_t)m->n_expert; i++) g->key[i] = sk_order_key(m->expert_counts[i], g->heat[i]);", "/* MUTATION R4: the rebuild of every key is gone */", "test_sycl_gpu"),
    "R2": (G, "= sk_order_key(*ce, *ht);", "= sk_order_key(0, *ht); /* MUTATION R2 */", "test_sycl_gpu"),
    "R2c": (G, "= sk_order_key(*ce, *ht);", "= sk_order_key(*ce, 0); /* MUTATION R2c */", "test_sycl_gpu"),
    "R3": (G, "g->key[i] = sk_order_key(m->expert_counts[i], g->heat[i]);", "g->key[i] = sk_order_key(0, g->heat[i]); /* MUTATION R3 */", "test_sycl_gpu"),
    "R3c": (G, "g->key[i] = sk_order_key(m->expert_counts[i], g->heat[i]);", "g->key[i] = sk_order_key(m->expert_counts[i], 0); /* MUTATION R3c */", "test_sycl_gpu"),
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
    work = os.path.join(REPO, "build", "y5b", "mut")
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
            rc = subprocess.run([os.path.join(work, "b", target), MODEL], cwd=REPO, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
        codes.append(rc)
        print("%s run %d exit %d" % (name, r, rc))
    open(os.path.join(out, "exit-codes.txt"), "w").write(" ".join(map(str, codes)) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    print("%s: %s" % (name, "CAUGHT" if all(c != 0 for c in codes) else "NOT CAUGHT"))

main()
