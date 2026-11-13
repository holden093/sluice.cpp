#!/usr/bin/env python3
"""Y3b mutation runner. Each mutation is a text patch of src/sycl/kernels_attn.cpp. For every mutation: the patched copy is written to
<evidence>/mutations/<name>.cpp, copied into a disposable build tree (<tree>: a copy of the repo's CMakeLists.txt, cmake, src, tests, tools,
configured with the host build's options), test_sycl_kernels is rebuilt and run (Y3b cases only), the log (with the sha256 of the mutated
file, the test file and the unmutated file) and the diff are saved to <evidence>/mutation-logs/, the tree's kernels_attn.cpp is restored and
the patched copy is deleted.
Usage: y3b_mutate.py <repo> <tree> <evidence> <model> NAME...   (NAME: A1 A2 A3 A3b A4 A5 A6 A7 A8 L1, or STUB)"""
import hashlib, os, subprocess, sys, shutil, difflib

repo, tree, evid, model = sys.argv[1:5]
names = sys.argv[5:]
src = open(os.path.join(repo, "src/sycl/kernels_attn.cpp")).read()

def sub(text, old, new, count=1):
    assert text.count(old) == count, "pattern occurs %d times, expected %d: %s" % (text.count(old), count, old[:80])
    return text.replace(old, new)

def a1(t):  # causal mask off by one: a query also attends cell pos0 + t + 1
    return sub(t, "const int lq = a.pos0 + tq + 1;", "const int lq = a.pos0 + tq + 2;")

def a2(t):  # no rescale of the accumulator when the running max changes
    return sub(t, "if (b > 0) {", "if (false) {")

def a3(t):  # score scale missing
    return sub(t, "const float scale = 1.0f / sycl::sqrt(static_cast<float>(D));", "const float scale = 1.0f;")

def a3b(t):  # score scale squared
    return sub(t, "const float scale = 1.0f / sycl::sqrt(static_cast<float>(D));", "const float scale = 1.0f / sycl::sqrt(static_cast<float>(D)) / sycl::sqrt(static_cast<float>(D));")

def a4(t):  # keys of the wrong KV head
    return sub(t, "const half *Kb = a.kk + static_cast<size_t>(kh) * a.n_ctx * D;", "const half *Kb = a.kk + static_cast<size_t>(a.HK - 1 - kh) * a.n_ctx * D;")

def a5(t):  # the last KV block of a context is skipped
    return sub(t, "const int nblk = c_end > c_begin ? (c_end - c_begin + BK - 1) / BK : 0;", "const int nblk = c_end > c_begin ? (c_end - c_begin + BK - 1) / BK - 1 : 0;")

def a6(t):  # exp_poly (the polynomial, bit-exact with the CPU's vec_silu / vec_softmax exp) instead of the exp_acc port in the softmax
    poly = """inline float bits_f(uint32_t u) { return sycl::bit_cast<float>(u); }
inline float exp_poly(float x) {
    const float z = sycl::fma(x, bits_f(0x3fb8aa3bu), bits_f(0x4b400000u));
    const float n = z - bits_f(0x4b400000u);
    const float b = sycl::fma(-n, bits_f(0x35bfbe8eu), sycl::fma(-n, bits_f(0x3f317200u), x));
    const uint32_t e = sycl::bit_cast<uint32_t>(z) << 23;
    const float k = bits_f(e + 0x3f800000u);
    const float u = b * b;
    const float j = sycl::fma(sycl::fma(sycl::fma(bits_f(0x3c072010u), b, bits_f(0x3d2b9f17u)), u, sycl::fma(bits_f(0x3e2aaf33u), b, bits_f(0x3efffedbu))), u,
                              bits_f(0x3f7ffff6u) * b);
    if (!(sycl::fabs(n) > 126.0f)) return sycl::fma(j, k, k);
    const uint32_t g = n <= 0.0f ? 0x82000000u : 0u;
    const float s1 = bits_f(g + 0x7f000000u), s2 = bits_f(e - g);
    if (sycl::fabs(n) > 192.0f) return s1 * s1;
    return sycl::fma(s2, j, s2) * s1;
}
"""
    t = sub(t, "inline float exp_fast(float x) {\n", poly + "inline float exp_fast(float x) {\n    return exp_poly(x);\n")
    return t

def a7(t):  # the split-K reduction drops the last partial
    return sub(t, "        float num = 0.0f, den = 0.0f;\n        for (int s = 0; s < a.nsplit; s++) {", "        float num = 0.0f, den = 0.0f;\n        for (int s = 0; s < a.nsplit - 1; s++) {")

def a8(t):  # values read from the next 32-dim slice
    return sub(t, "const size_t slice = static_cast<size_t>(dim0 / 32), off", "const size_t slice = static_cast<size_t>((dim0 / 32 + 1) % (D / 32)), off")

def l1(t):  # plain fp32 sum for the softmax denominator (compensation removed)
    return sub(t, "                        const float y = sums[c2 * NQ + jq] - lcomp, t = l + y;\n                        lcomp = (t - l) - y;\n                        l = t;", "                        l += sums[c2 * NQ + jq];")

def stub(t):  # fail-first: the attention call does nothing
    return sub(t, "    if (p->n <= 0) return;\n    AttnArgs a = {", "    if (p->n <= 0) return;\n    return; // STUB\n    AttnArgs a = {")

M = {"A1": a1, "A2": a2, "A3": a3, "A3b": a3b, "A4": a4, "A5": a5, "A6": a6, "A7": a7, "A8": a8, "STUB": stub, "L1": l1}
env = dict(os.environ, LD_LIBRARY_PATH="/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib", SYCL_CHECK_Y3B_ONLY="1")
if not os.path.isdir(os.path.join(tree, "build")):
    os.makedirs(tree, exist_ok=True)
    for d in ("src", "tests", "cmake", "tools"):
        shutil.copytree(os.path.join(repo, d), os.path.join(tree, d), dirs_exist_ok=True)
    shutil.copy(os.path.join(repo, "CMakeLists.txt"), tree)
    os.symlink(os.path.join(repo, "models"), os.path.join(tree, "models"))
    subprocess.run(["cmake", "-S", tree, "-B", os.path.join(tree, "build"), "-DCMAKE_C_COMPILER=gcc", "-DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2025.3/bin/icpx",
                    "-DENGINE_SYCL=ON", "-DENGINE_VULKAN=OFF", "-DENGINE_TEST_MODEL=" + model], check=True, capture_output=True)
os.makedirs(os.path.join(evid, "mutations"), exist_ok=True)
os.makedirs(os.path.join(evid, "mutation-logs"), exist_ok=True)
orig = os.path.join(tree, "src/sycl/kernels_attn.cpp")
for rel in ("src/sycl/kernels_attn.cpp", "src/sycl/sycl_kernels.h", "src/sycl/sycl_dev.hpp", "src/sycl/kernels.cpp", "src/sycl/kernels_misc.cpp", "tests/test_sycl_kernels.cpp", "CMakeLists.txt"):
    shutil.copy(os.path.join(repo, rel), os.path.join(tree, rel))
sha = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()
for name in names:
    mutated = M[name](src)
    mpath = os.path.join(evid, "mutations", name + ".cpp")
    open(mpath, "w").write(mutated)
    diff = "".join(difflib.unified_diff(src.splitlines(True), mutated.splitlines(True), "kernels_attn.cpp", "kernels_attn.cpp (%s)" % name, n=1))
    open(os.path.join(evid, "mutation-logs", name + ".diff"), "w").write(diff)
    shutil.copy(mpath, orig)
    log = open(os.path.join(evid, "mutation-logs", name + ".log"), "w")
    log.write("== sha256 mutated kernels_attn.cpp %s\n== sha256 tests/test_sycl_kernels.cpp %s\n== sha256 unmutated kernels_attn.cpp %s\n" % (sha(mpath), sha(os.path.join(repo, "tests/test_sycl_kernels.cpp")), hashlib.sha256(src.encode()).hexdigest()))
    b = subprocess.run(["cmake", "--build", os.path.join(tree, "build"), "--target", "test_sycl_kernels", "-j8"], env=env, capture_output=True, text=True)
    log.write("== build exit %d\n%s\n" % (b.returncode, (b.stdout + b.stderr)[-3000:]))
    if b.returncode == 0:
        r = subprocess.run([os.path.join(tree, "build/test_sycl_kernels"), model], env=env, capture_output=True, text=True, timeout=3000, cwd=tree)
        log.write("== run exit %d\n== stdout\n%s\n== stderr (FAIL lines first, then all)\n" % (r.returncode, r.stdout))
        fails = [l for l in r.stderr.splitlines() if "FAIL" in l]
        log.write("\n".join(fails[:40]) + "\n== full stderr\n" + r.stderr)
        print("%s: build 0, run exit %d, %d FAIL lines; first: %s" % (name, r.returncode, len(fails), fails[0][:170] if fails else "-"), flush=True)
    else:
        print("%s: BUILD FAILED, see log" % name, flush=True)
    log.close()
    shutil.copy(os.path.join(repo, "src/sycl/kernels_attn.cpp"), orig)
    os.remove(mpath)
