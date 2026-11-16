#!/usr/bin/env python3
"""Y5e mutations on a disposable copy of the sources (build/y5e/mut), never on the repository.
Usage: y5e_mutate.py EVIDENCE_DIR NAME    NAME: M1 M2 M3 M4 M5 M7 M8 A B (cli, round 3) F_link   (M6, the draft head on the GPU, does not exist in this round)
Copies the sources, applies the patch (it must match exactly once), builds the named test target, runs it (test_sycl_gpu with only T14, test_sycl_kernels for F_link,
tools/sycl/y5e_cmp.py on the engine for M5), saves build log, output, exit code and the test's sha256 under EVIDENCE_DIR/mutations/NAME/, deletes the copy.
A mutation is caught when the run exits non-zero."""
import hashlib, os, shutil, subprocess, sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = os.path.join(REPO, "models", "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
ENV = dict(os.environ, LD_LIBRARY_PATH="/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib")
MC, KM, MN = "src/model.c", "src/sycl/kernels_misc.cpp", "src/main.c"
PATCHES = {  # name: (file, old, new, target)
    "M1": (MC, "(char *)l->dn_snap + (size_t)(n - 1) * m->dn_bytes", "(char *)l->dn_snap + (size_t)(n > 1 ? n - 2 : 0) * m->dn_bytes /* MUTATION M1: the state of the wrong token */", "test_sycl_gpu"),
    "M2": (MC, "    m->n_past -= n;\n    m->mtp_past", "    m->mtp_past", "test_sycl_gpu"),  # MUTATION M2: n_past (and with it the KV truncation) not undone... see below
    "M3": (MC, "        memcpy(l->conv_state, (char *)l->conv_snap + (size_t)(n - 1) * m->conv_bytes, m->conv_bytes);\n", "        /* MUTATION M3: conv state not restored */\n", "test_sycl_gpu"),
    "M4": (MC, "(n_keep == 0 || (m->gpu_rollback && n < 64))", "(n_keep == 0 /* MUTATION M4: verify on the CPU */)", "test_sycl_gpu"),
    "M5": (MN, "if (r < n_draft) model_rollback(m, n_draft - r);", "if (r < n_draft) model_rollback(m, n_draft - r - (n_draft - r > 1)); /* MUTATION M5: off by one */", "engine"),
    "M7": (KM, "const uint32_t undo = c.n - 1 - t;\n                if (undo >= 1 && undo <= c.n_keep) store_point(undo);", "const uint32_t undo = c.n - t;\n                if (undo >= 1 && undo <= c.n_keep) store_point(undo); // MUTATION M7: each point stored one token late", "test_sycl_gpu"),
    "M8": (KM, "const uint32_t col = nu - k + i;", "const uint32_t col = nu - k + i + 1; // MUTATION M8: conv points one column late\n            ", "test_sycl_gpu"),
    "A": (MN, "if (model_n_past(m) >= a.n_ctx) {\n                fprintf(stderr, \"\\ncontext full at %d tokens: generation stopped\\n\", a.n_ctx);\n                break;\n            }\n            if (!a.ignore_eos && tokenizer_is_eog(tk, tok)) break;", "if (model_n_past(m) > a.n_ctx) { /* MUTATION A: > instead of >= */\n                fprintf(stderr, \"\\ncontext full at %d tokens: generation stopped\\n\", a.n_ctx);\n                break;\n            }\n            if (!a.ignore_eos && tokenizer_is_eog(tk, tok)) break;", "cli"),
    "B": (MN, "int room = a.n_ctx - model_n_past(m) - 1,", "int room = a.n_ctx - model_n_past(m), /* MUTATION B: room without the -1 */", "cli"),
    "F_link": ("CMakeLists.txt", "-no-intel-lib=libimf -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)", "-no-intel-lib=libimf) # MUTATION F_link", "test_sycl_kernels"),
}

def sh(cmd, cwd, log):
    with open(log, "ab") as f:
        f.write(("$ %s  (cwd %s)\n" % (cmd, cwd)).encode())
        f.flush()
        return subprocess.run(cmd, shell=True, cwd=cwd, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode

def main():
    ev, name = os.path.abspath(sys.argv[1]), sys.argv[2]
    out = os.path.join(ev, "mutations", name)
    os.makedirs(out, exist_ok=True)
    work = os.path.join(REPO, "build", "y5e", "mut")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    for d in ("src", "tests", "tools", "cmake"):
        shutil.copytree(os.path.join(REPO, d), os.path.join(work, d))
    shutil.copy(os.path.join(REPO, "CMakeLists.txt"), work)
    fn, old, new, target = PATCHES[name]
    p = os.path.join(work, fn)
    s = open(p).read()
    if s.count(old) != 1:
        sys.exit("%s: the patch matches %d times in %s" % (name, s.count(old), fn))
    open(p, "w").write(s.replace(old, new))
    open(os.path.join(out, "patch.diff"), "w").write(subprocess.run(["diff", "-u", os.path.join(REPO, fn), p], capture_output=True, text=True).stdout)
    tfile = {"test_sycl_gpu": "tests/test_sycl_gpu.cpp", "test_sycl_kernels": "tests/test_sycl_kernels.cpp", "engine": "tools/sycl/y5e_cmp.py", "cli": "tests/test_cli.sh"}[target]
    open(os.path.join(out, "test.sha256"), "w").write(hashlib.sha256(open(os.path.join(work, tfile), "rb").read()).hexdigest() + "  %s\n" % tfile)
    log = os.path.join(out, "build.log")
    open(log, "w").close()
    cfg = "cmake -S . -B b -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2025.3/bin/icpx -DENGINE_SYCL=ON -DENGINE_VULKAN=OFF -DENGINE_TEST_MODEL=" + MODEL
    if sh(cfg, work, log) or sh("cmake --build b -j8 --target %s" % ("engine" if target == "cli" else target), work, log):
        sys.exit("%s: build failed, see %s" % (name, log))
    with open(os.path.join(out, "run.log"), "wb") as f:
        if target == "cli":
            rc = subprocess.run([os.path.join(work, "tests", "test_cli.sh"), MODEL, os.path.join(work, "b")], cwd=REPO, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
        elif target == "engine":
            rc = subprocess.run([sys.executable, "-I", os.path.join(REPO, "tools/sycl/y5e_cmp.py"), os.path.join(work, "b", "engine"), os.path.join(out, "cmp"), "2", "code"], cwd=REPO, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
        else:
            e = dict(ENV, SYCL_GPU_ONLY_T14="1") if target == "test_sycl_gpu" else ENV
            rc = subprocess.run([os.path.join(work, "b", target), MODEL], cwd=REPO, env=e, stdout=f, stderr=subprocess.STDOUT).returncode
    open(os.path.join(out, "exit-code.txt"), "w").write("%d\n" % rc)
    shutil.rmtree(work, ignore_errors=True)
    print("%s: exit %d -> %s" % (name, rc, "CAUGHT" if rc != 0 else "NOT CAUGHT"))

main()
