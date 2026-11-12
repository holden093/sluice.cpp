#!/usr/bin/env python3
"""Y2 mutation runner. Each mutation is a text patch of src/sycl/kernels.cpp. For every mutation: the patched copy is written to
<evidence>/mutations/<name>.cpp, copied into a disposable build tree (<tree>, a copy of the repo's CMakeLists.txt, cmake, src,
tests, tools configured with the host build's options), test_sycl_kernels is rebuilt and run, the log (and the diff) is saved to
<evidence>/mutation-logs/, the tree's kernels.cpp is restored and the patched copy is deleted.
Usage: y2_mutate.py <repo> <tree> <evidence> <model> NAME...   (NAME: X1..X9 or STUB, the fail-first stub)"""
import hashlib, os, re, subprocess, sys, shutil, difflib

repo, tree, evid, model = sys.argv[1:5]
names = sys.argv[5:]
src = open(os.path.join(repo, "src/sycl/kernels.cpp")).read()

def sub(text, old, new, count=1):
    assert text.count(old) >= 1, "pattern not found: " + old[:70]
    if count == 0:
        return text.replace(old, new)
    assert text.count(old) == count, "pattern occurs %d times, expected %d: %s" % (text.count(old), count, old[:70])
    return text.replace(old, new)

def x1(t):
    return sub(t, """            mxe::joint_matrix_mad(sg, mc, am[i], b, mc);
            auto wm = sycl::ext::oneapi::detail::get_wi_data(sg, mc);""", """            mxe::joint_matrix_mad(sg, mc, am[i], b, mc);
            if ((sb & 1u) == 0 && sb + 1 < c.subs) { // MUTANT: s32 of two sub-blocks summed before the scale
                jm_a a2;
                jm_b b3;
                mxe::joint_matrix_load(sg, a2, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(c.Ag + static_cast<size_t>(c.row0 + i * 8) * c.n_in + static_cast<size_t>(sb + 1) * 32), c.n_in);
                mxe::joint_matrix_load(sg, b3, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(bptr + 512 * NB), 64);
                mxe::joint_matrix_mad(sg, mc, a2, b3, mc);
            } else if ((sb & 1u) == 1u) {
                continue;
            }
            auto wm = sycl::ext::oneapi::detail::get_wi_data(sg, mc);""")

def x2(t):
    t = sub(t, "static_cast<int>(wh[e]) * Hi[e]", "static_cast<int>(wh[e]) * Lo[e]")
    return sub(t, "static_cast<int>(wh[e]) * Cs[SCN + e]", "static_cast<int>(wh[e]) * Cs[e]")

def x3(t):
    return sub(t, "(Ds[e] * dx)", "(Ds[7 - e] * dx)", 0)

def x4(t):
    t = sub(t, "for (uint32_t sb0 = 0; sb0 < c.subs; sb0 += UN) {", "for (uint32_t sb0 = 0; sb0 + 1 < c.subs; sb0 += UN) {")
    t = sub(t, "for (uint32_t sb = 0; sb < c.subs; sb++) pre_step<T, TM, TN, true>", "for (uint32_t sb = 0; sb + 1 < c.subs; sb++) pre_step<T, TM, TN, true>")
    return sub(t, "const uint32_t nsb = sycl::min(static_cast<uint32_t>(KB), subs - sb0);", "const uint32_t nsb = sycl::min(static_cast<uint32_t>(KB), subs - sb0 - (sb0 + KB >= subs ? 1u : 0u));")

def x5(t):
    return sub(t, "if (col >= t.count) continue;", "if (col >= 64) continue;", 2)

def x6(t):
    return sub(t, "orow = ar.out_idx ? ar.out_idx[m] : m", "orow = m", 0)

def x7(t):
    return sub(t, "row = in_idx ? in_idx[m] : m;", "row = m;")

def x8(t):
    t = sub(t, "using jm_b = ", "using jm_a_col = mxe::joint_matrix<sycl::sub_group, int8_t, mxe::use::a, 8, 32, mxe::layout::col_major>;\nusing jm_b = ")
    return sub(t, "    jm_a am[TM];\n    for (int i = 0; i < TM; i++)\n        mxe::joint_matrix_load(sg, am[i], sycl::address_space_cast", "    std::conditional_t<T == T_IQ3_S, jm_a_col, jm_a> am[TM]; // MUTANT: A of IQ3_S loaded column-major\n    for (int i = 0; i < TM; i++)\n        mxe::joint_matrix_load(sg, am[i], sycl::address_space_cast")

def x9(t):  # the pad of the decoded rows restored to 8 (the round-1 bug)
    return sub(t, "return (n_rows + PRE_ROWS - 1) / PRE_ROWS * PRE_ROWS;", "return (n_rows + 7) / 8 * 8; /* MUTANT: pad 8 */")

def stub(t):
    return sub(t, "    if (n_tiles == 0) return;\n    if (type == T_F32) {", "    if (n_tiles == 0) return;\n    return; // STUB: no batch kernel\n    if (type == T_F32) {")

M = {"X1": x1, "X2": x2, "X3": x3, "X4": x4, "X5": x5, "X6": x6, "X7": x7, "X8": x8, "X9": x9, "STUB": stub}
env = dict(os.environ, LD_LIBRARY_PATH="/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib")
os.makedirs(os.path.join(evid, "mutations"), exist_ok=True)
os.makedirs(os.path.join(evid, "mutation-logs"), exist_ok=True)
orig = os.path.join(tree, "src/sycl/kernels.cpp")
shutil.copy(os.path.join(repo, "src/sycl/kernels.cpp"), orig)
shutil.copy(os.path.join(repo, "tests/test_sycl_kernels.cpp"), os.path.join(tree, "tests/test_sycl_kernels.cpp"))
for name in names:
    mutated = M[name](src)
    mpath = os.path.join(evid, "mutations", name + ".cpp")
    open(mpath, "w").write(mutated)
    diff = "".join(difflib.unified_diff(src.splitlines(True), mutated.splitlines(True), "kernels.cpp", "kernels.cpp (%s)" % name, n=1))
    open(os.path.join(evid, "mutation-logs", name + ".diff"), "w").write(diff)
    shutil.copy(mpath, orig)
    log = open(os.path.join(evid, "mutation-logs", name + ".log"), "w")
    sha = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()
    log.write("== sha256 mutated kernels.cpp %s\n== sha256 tests/test_sycl_kernels.cpp %s\n== sha256 unmutated kernels.cpp %s\n" % (sha(mpath), sha(os.path.join(repo, "tests/test_sycl_kernels.cpp")), hashlib.sha256(src.encode()).hexdigest()))
    b = subprocess.run(["cmake", "--build", os.path.join(tree, "build"), "--target", "test_sycl_kernels", "-j8"], env=env, capture_output=True, text=True)
    log.write("== build exit %d\n%s\n" % (b.returncode, (b.stdout + b.stderr)[-3000:]))
    if b.returncode == 0:
        r = subprocess.run([os.path.join(tree, "build/test_sycl_kernels"), model], env=env, capture_output=True, text=True, timeout=1800)
        log.write("== run exit %d\n== stdout\n%s\n== stderr (FAIL lines first, then all)\n" % (r.returncode, r.stdout))
        fails = [l for l in r.stderr.splitlines() if "FAIL" in l]
        log.write("\n".join(fails[:40]) + "\n== full stderr\n" + r.stderr)
        print("%s: build 0, run exit %d, %d FAIL lines; first: %s" % (name, r.returncode, len(fails), fails[0] if fails else "-"))
    else:
        print("%s: BUILD FAILED, see log" % name)
    log.close()
    shutil.copy(os.path.join(repo, "src/sycl/kernels.cpp"), orig)
    os.remove(mpath)
