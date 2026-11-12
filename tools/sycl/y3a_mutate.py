#!/usr/bin/env python3
"""Y3a mutation runner. Each mutation is a text patch of src/sycl/kernels_misc.cpp. For every mutation: the patched copy is written to
<evidence>/mutations/<name>.cpp, copied into a disposable build tree (<tree>: a copy of the repo's CMakeLists.txt, cmake, src, tests, tools,
configured with the host build's options), test_sycl_kernels is rebuilt and run (Y3a cases only), the log (with the sha256 of the mutated
file, the test file and the unmutated file) and the diff are saved to <evidence>/mutation-logs/, the tree's kernels_misc.cpp is restored and
the patched copy is deleted.
Usage: y3a_mutate.py <repo> <tree> <evidence> <model> NAME...   (NAME: N1a N1b N2 E1 C1 G1 G2 R1 R2 K1 P1a P1b F1, XV1..XV7, or STUB)"""
import hashlib, os, re, subprocess, sys, shutil, difflib

repo, tree, evid, model = sys.argv[1:5]
names = sys.argv[5:]
src = open(os.path.join(repo, "src/sycl/kernels_misc.cpp")).read()

def sub(text, old, new, count=1):
    assert text.count(old) >= 1, "pattern not found: " + old[:80]
    if count == 0:
        return text.replace(old, new)
    assert text.count(old) == count, "pattern occurs %d times, expected %d: %s" % (text.count(old), count, old[:80])
    return text.replace(old, new)

def n1a(t):  # no epsilon
    t = sub(t, "ff_val(tot) / static_cast<float>(c.n) + c.eps)", "ff_val(tot) / static_cast<float>(c.n))")
    return sub(t, "ff_val(acc) / static_cast<float>(c.n) + c.eps)", "ff_val(acc) / static_cast<float>(c.n))")

def n1b(t):  # denominator n - 1
    t = sub(t, "ff_val(tot) / static_cast<float>(c.n) + c.eps)", "ff_val(tot) / static_cast<float>(c.n - 1) + c.eps)")
    return sub(t, "ff_val(acc) / static_cast<float>(c.n) + c.eps)", "ff_val(acc) / static_cast<float>(c.n - 1) + c.eps)")

def n2(t):  # sigmoid with sycl::native::exp instead of the exp_acc port
    return sub(t, "inline float sigmoid_acc(float x) { return 1.0f / (1.0f + exp_acc(-x)); }", "inline float sigmoid_acc(float x) { return 1.0f / (1.0f + sycl::native::exp(-x)); }")

def e1(t):  # expert activation with swapped operands: silu(b) * x
    return sub(t, "if constexpr (OP == 1) return silu_poly(v) * b[i];", "if constexpr (OP == 1) return silu_poly(b[i]) * v;")

def c1(t):  # the conv window starts one token late
    return sub(t, "const uint32_t r = t0 + j;", "const uint32_t r = t0 + j + 1;")

def g1(t):  # decay after the update instead of before the dot products
    t = sub(t, "                    row[r][i] *= decay;\n                    s += row[r][i] * kc[i];", "                    s += row[r][i] * kc[i];")
    return sub(t, "row[r][i] = sycl::fma(kc[i], delta, row[r][i]);\n                    s += row[r][i] * qc[i];", "row[r][i] = sycl::fma(kc[i], delta, row[r][i]) * decay;\n                    s += row[r][i] * qc[i];")

def g2(t):  # the state is not written back (sub-group layouts)
    return sub(t, "                P[0] = sycl::float4(row[r][0], row[r][1], row[r][2], row[r][3]);\n                P[1] = sycl::float4(row[r][4], row[r][5], row[r][6], row[r][7]);\n", "                (void)P;\n")

def r1(t):  # ties go to the higher id in the sub-group exchange
    return sub(t, "if (ov > bv || (ov == bv && oi < bi))", "if (ov > bv || (ov == bv && oi > bi))")

def r2(t):  # 7 of the 8 experts
    t = sub(t, "        uint32_t rid[8];\n        float rv[8];\n        for (int r = 0; r < 8; r++) {", "        uint32_t rid[8] = {};\n        float rv[8] = {};\n        for (int r = 0; r < 7; r++) {")
    return t

def k1(t):  # one routed weight dropped
    return sub(t, "for (uint32_t s = 0; s < 8; s++) {\n                const float w = weights[t * 8 + s];", "for (uint32_t s = 0; s < 7; s++) {\n                const float w = weights[t * 8 + s];")

def p1a(t):  # sin and cos swapped in the flat grid
    t = sub(t, "const float cs = c.rope[(static_cast<size_t>(t) * half_rot + i) * 2], sn = c.rope[(static_cast<size_t>(t) * half_rot + i) * 2 + 1];", "const float sn = c.rope[(static_cast<size_t>(t) * half_rot + i) * 2], cs = c.rope[(static_cast<size_t>(t) * half_rot + i) * 2 + 1];")
    return sub(t, "const float cs = c.rope[(static_cast<size_t>(t) * half_rot + d) * 2], sn = c.rope[(static_cast<size_t>(t) * half_rot + d) * 2 + 1];", "const float sn = c.rope[(static_cast<size_t>(t) * half_rot + d) * 2], cs = c.rope[(static_cast<size_t>(t) * half_rot + d) * 2 + 1];")

def p1b(t):  # the cache cell one too far
    return sub(t, "const size_t cell = c.pos0 + t, src = (static_cast<size_t>(t) * c.kv_heads + h) * D, key", "const size_t cell = c.pos0 + t + 1, src = (static_cast<size_t>(t) * c.kv_heads + h) * D, key")

def f1(t):  # fused norm + Q8_0 quantization with a wrong scale (128 for 127)
    i = t.index("float vals[32];")
    j = t.index("127.0f / amax", i)
    return t[:j] + "128.0f / amax" + t[j + len("127.0f / amax"):]

def stub(t):  # fail-first: sk_rmsnorm does nothing
    return sub(t, "void sk_rmsnorm(const sk_rms *p) {\n    const RmsArgs a = rms_args(p);\n    if (a.rows == 0) return;", "void sk_rmsnorm(const sk_rms *p) {\n    return; // STUB\n    const RmsArgs a = rms_args(p);\n    if (a.rows == 0) return;")

# ---- round 2: one swap of the exp port per call site (exp_acc <-> exp_poly), XV1 and XV2 are the reviewer's
def xv1(t):  # sigmoid_acc (ew ops 0 and 2, ew_ssm beta, combine) with the polynomial
    return sub(t, "inline float sigmoid_acc(float x) { return 1.0f / (1.0f + exp_acc(-x)); }", "inline float sigmoid_acc(float x) { return 1.0f / (1.0f + exp_poly(-x)); }")

def xv2(t):  # route_sg softmax with exp_acc
    return sub(t, "p[i] = e < E ? exp_poly(p[i] - mx) : 0.0f;", "p[i] = e < E ? exp_acc(p[i] - mx) : 0.0f;")

def xv3(t):  # softplus_dev (ew op 3, ew_ssm gamma) with the polynomial
    return sub(t, "sycl::log(1.0f + exp_acc(a))", "sycl::log(1.0f + exp_poly(a))")

def xv4(t):  # gdn decay of the sub-group layouts (:610)
    return sub(t, "dec = exp_acc(gam);", "dec = exp_poly(gam);")

def xv5(t):  # gdn decay of the gdn.comp layout (:700)
    return sub(t, "const float decay = exp_acc(c.gamma[", "const float decay = exp_poly(c.gamma[")

def xv6(t):  # route_wg softmax with exp_acc
    return sub(t, "const float e = t < E ? exp_poly(v - mx) : 0.0f;", "const float e = t < E ? exp_acc(v - mx) : 0.0f;")

def xv7(t):  # silu_poly (ew ops 1 and 4, rmsnorm mul_silu) with exp_acc
    return sub(t, "inline float silu_poly(float x) { return x / (1.0f + exp_poly(-x)); }", "inline float silu_poly(float x) { return x / (1.0f + exp_acc(-x)); }")


def nv1(t):  # the compensated sum replaced by a plain float sum (reviewer's NV1)
    return sub(t, "    const float s = a.hi + v;\n    if (!comp) return {s, 0.0f};", "    const float s = a.hi + v;\n    if (true) return {s, 0.0f};")

M = {"N1a": n1a, "N1b": n1b, "N2": n2, "E1": e1, "C1": c1, "G1": g1, "G2": g2, "R1": r1, "R2": r2, "K1": k1, "P1a": p1a, "P1b": p1b, "F1": f1, "STUB": stub, "NV1": nv1, "XV1": xv1, "XV2": xv2, "XV3": xv3, "XV4": xv4, "XV5": xv5, "XV6": xv6, "XV7": xv7}
env = dict(os.environ, LD_LIBRARY_PATH="/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib", SYCL_CHECK_Y3A_ONLY="1")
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
orig = os.path.join(tree, "src/sycl/kernels_misc.cpp")
for rel in ("src/sycl/kernels_misc.cpp", "src/sycl/sycl_kernels.h", "src/sycl/sycl_dev.hpp", "src/sycl/kernels.cpp", "tests/test_sycl_kernels.cpp", "CMakeLists.txt"):
    shutil.copy(os.path.join(repo, rel), os.path.join(tree, rel))
sha = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()
for name in names:
    mutated = M[name](src)
    mpath = os.path.join(evid, "mutations", name + ".cpp")
    open(mpath, "w").write(mutated)
    diff = "".join(difflib.unified_diff(src.splitlines(True), mutated.splitlines(True), "kernels_misc.cpp", "kernels_misc.cpp (%s)" % name, n=1))
    open(os.path.join(evid, "mutation-logs", name + ".diff"), "w").write(diff)
    shutil.copy(mpath, orig)
    log = open(os.path.join(evid, "mutation-logs", name + ".log"), "w")
    log.write("== sha256 mutated kernels_misc.cpp %s\n== sha256 tests/test_sycl_kernels.cpp %s\n== sha256 unmutated kernels_misc.cpp %s\n" % (sha(mpath), sha(os.path.join(repo, "tests/test_sycl_kernels.cpp")), hashlib.sha256(src.encode()).hexdigest()))
    b = subprocess.run(["cmake", "--build", os.path.join(tree, "build"), "--target", "test_sycl_kernels", "-j8"], env=env, capture_output=True, text=True)
    log.write("== build exit %d\n%s\n" % (b.returncode, (b.stdout + b.stderr)[-3000:]))
    if b.returncode == 0:
        r = subprocess.run([os.path.join(tree, "build/test_sycl_kernels"), model], env=env, capture_output=True, text=True, timeout=1800, cwd=tree)
        log.write("== run exit %d\n== stdout\n%s\n== stderr (FAIL lines first, then all)\n" % (r.returncode, r.stdout))
        fails = [l for l in r.stderr.splitlines() if "FAIL" in l]
        log.write("\n".join(fails[:40]) + "\n== full stderr\n" + r.stderr)
        print("%s: build 0, run exit %d, %d FAIL lines; first: %s" % (name, r.returncode, len(fails), fails[0][:150] if fails else "-"), flush=True)
    else:
        print("%s: BUILD FAILED, see log" % name, flush=True)
    log.close()
    shutil.copy(os.path.join(repo, "src/sycl/kernels_misc.cpp"), orig)
    os.remove(mpath)
