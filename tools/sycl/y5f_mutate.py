#!/usr/bin/env python3
"""Y5f mutations on a disposable copy of the sources (build/y5f/mut), never on the repository.
Usage: y5f_mutate.py EVIDENCE_DIR NAME    NAME: P1 P2 P3 P4 P5 P5b H1 F_link
A patch is a list of (file, old, new, expected count); every old text must match exactly the expected number of times. The copy is built for the named test target and the target
is run (test_expert_cache; test_sycl_kernels with only the Y5f cases; test_sycl_gpu with only T16). Build log, run log, exit code, patch and the sha256 of the test source go to
EVIDENCE_DIR/mutations/NAME/; the copy is deleted. A mutation is caught when the run exits non-zero."""
import hashlib, os, shutil, subprocess, sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = os.path.join(REPO, "models", "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
ENV = dict(os.environ, LD_LIBRARY_PATH="/opt/intel/oneapi/compiler/2025.3/lib:/opt/intel/oneapi/umf/1.0/lib")
EC, KC, GS, CM = "src/expert_cache.c", "src/sycl/kernels.cpp", "src/sycl/gpu_sycl.cpp", "CMakeLists.txt"
# P1/P2 give load_part a flag for its hook call; the pool path always passes 1.
HOOKFLAG = [(EC, "static void load_part(expert_cache *c, int layer, int slot_idx, int expert, int part) {", "static void load_part(expert_cache *c, int layer, int slot_idx, int expert, int part, int hook) {", 1),
            (EC, "    if (c->repack) {\n        c->repack(c->repack_ctx, layer, part, dst + (off - base), bytes);", "    if (c->repack && hook) {\n        c->repack(c->repack_ctx, layer, part, dst + (off - base), bytes);", 1),
            (EC, "load_part(l->c, l->layer, l->slots[task / 3], l->experts[task / 3], task % 3);", "load_part(l->c, l->layer, l->slots[task / 3], l->experts[task / 3], task % 3, 1);", 1)]
PATCHES = {
    # prefetched slots (the reader threads with the queue not a demand's) are never repacked
    "P1": (HOOKFLAG + [(EC, "load_part(c, e.layer, e.slot, e.expert, (int)(t % 3));", "load_part(c, e.layer, e.slot, e.expert, (int)(t % 3), c->q_demand); /* MUTATION P1 */", 1)], "test_expert_cache"),
    # the reader counts a part read finished before the hook ran: an acquire can return with unrepacked slots
    "P2": (HOOKFLAG + [(EC, "load_part(c, e.layer, e.slot, e.expert, (int)(t % 3));", "load_part(c, e.layer, e.slot, e.expert, (int)(t % 3), 0); /* MUTATION P2: hook after the part counts as read */", 1),
                       (EC, "        if (c->layer_pend[e.layer] == 0 || c->q_unfinished == 0) pthread_cond_broadcast(&c->rdone);\n",
                        "        if (c->layer_pend[e.layer] == 0 || c->q_unfinished == 0) pthread_cond_broadcast(&c->rdone);\n        pthread_mutex_unlock(&c->rmu);\n        if (c->repack) { /* MUTATION P2 */\n            const long t2 = t;\n            const ec_ent e2 = e;\n            const expert_layer_spec *sp = &c->specs[e2.layer];\n"
                        "            const int part = (int)(t2 % 3);\n            const uint64_t off0 = (part == 0 ? sp->gate_off : part == 1 ? sp->up_off : sp->down_off);\n            const uint32_t by = (part == 0 ? sp->gate_bytes : part == 1 ? sp->up_bytes : sp->down_bytes);\n"
                        "            const size_t start = part == 0 ? 0 : part == 1 ? align_up(sp->gate_bytes) + SECTOR : align_up(sp->gate_bytes) + SECTOR + align_up(sp->up_bytes) + SECTOR;\n            const uint64_t off = off0 + (uint64_t)e2.expert * by;\n"
                        "            c->repack(c->repack_ctx, e2.layer, part, slot_ptr(c, e2.slot) + start + (off - align_down(off)), by);\n        }\n        pthread_mutex_lock(&c->rmu);\n", 1)], "test_expert_cache"),
    # the planar sub-block read one place off (both decodes: the batch kernels' and the few-member kernel's)
    "P3": ([(KC, "const uint32_t signs = B[36 + i];", "const uint32_t signs = B[36 + ((i + 1) & 15u)]; // MUTATION P3", 2)], "test_sycl_kernels"),
    # the batch kernels still read the original layout
    "P4": ([(KC, "case T_IQ3_S_P: *n = sizeof mv_iq3_s_p / sizeof *mv_iq3_s_p; *def = MM_PRE_DEF; return mv_iq3_s_p;", "case T_IQ3_S_P: *n = sizeof mv_iq3_s / sizeof *mv_iq3_s; *def = MM_PRE_DEF; return mv_iq3_s; // MUTATION P4", 1)], "test_sycl_kernels"),
    # the repack runs twice (the SYCL backend's hook)
    "P5": ([(GS, "    sk_iq3s_repack(data, bytes / row, r->n_in);\n}", "    sk_iq3s_repack(data, bytes / row, r->n_in);\n    sk_iq3s_repack(data, bytes / row, r->n_in); // MUTATION P5\n}", 1)], "test_sycl_gpu"),
    # the cache calls the hook twice
    "P5b": ([(EC, "        c->repack(c->repack_ctx, layer, part, dst + (off - base), bytes);\n", "        c->repack(c->repack_ctx, layer, part, dst + (off - base), bytes);\n        c->repack(c->repack_ctx, layer, part, dst + (off - base), bytes); /* MUTATION P5b */\n", 1)], "test_expert_cache"),
    # the head's default layout with another lane mapping (r1 sg32): other summation order, other logits
    "H1": ([(KC, "DEF_IQ4_XS = 2, DEF_Q6_K = 2,", "DEF_IQ4_XS = 2, DEF_Q6_K = 3, /* MUTATION H1 */", 1)], "test_sycl_kernels"),
    "F_link": ([(CM, "-no-intel-lib=libimf -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)", "-no-intel-lib=libimf) # MUTATION F_link", 1)], "test_sycl_kernels"),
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
    work = os.path.join(REPO, "build", "y5f", "mut")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    for d in ("src", "tests", "tools", "cmake"):
        shutil.copytree(os.path.join(REPO, d), os.path.join(work, d))
    shutil.copy(os.path.join(REPO, "CMakeLists.txt"), work)
    edits, target = PATCHES[name]
    diff = ""
    for fn, old, new, cnt in edits:
        p = os.path.join(work, fn)
        s = open(p).read()
        if s.count(old) != cnt:
            sys.exit("%s: the patch matches %d times (expected %d) in %s" % (name, s.count(old), cnt, fn))
        before = p + ".orig"
        shutil.copy(p, before)
        open(p, "w").write(s.replace(old, new))
        diff += subprocess.run(["diff", "-u", os.path.join(REPO, fn), p], capture_output=True, text=True).stdout
        os.remove(before)
    open(os.path.join(out, "patch.diff"), "w").write(diff)
    tfile = {"test_sycl_gpu": "tests/test_sycl_gpu.cpp", "test_sycl_kernels": "tests/test_sycl_kernels.cpp", "test_expert_cache": "tests/test_expert_cache.c"}[target]
    open(os.path.join(out, "test.sha256"), "w").write(hashlib.sha256(open(os.path.join(work, tfile), "rb").read()).hexdigest() + "  %s\n" % tfile)
    log = os.path.join(out, "build.log")
    open(log, "w").close()
    cfg = "cmake -S . -B b -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2025.3/bin/icpx -DENGINE_SYCL=ON -DENGINE_VULKAN=OFF -DENGINE_TEST_MODEL=" + MODEL
    if sh(cfg, work, log) or sh("cmake --build b -j8 --target %s" % target, work, log):
        sys.exit("%s: build failed, see %s" % (name, log))
    env = dict(ENV)
    if target == "test_sycl_gpu":
        env["SYCL_GPU_ONLY_T16"] = "1"
    if target == "test_sycl_kernels":
        env["SYCL_CHECK_Y5F_ONLY"] = "1"
    cmd = [os.path.join(work, "b", target)] + ([] if target == "test_expert_cache" else [MODEL])
    with open(os.path.join(out, "run.log"), "wb") as f:
        rc = subprocess.run(cmd, cwd=os.path.join(work, "b"), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    open(os.path.join(out, "exit-code.txt"), "w").write("%d\n" % rc)
    shutil.rmtree(work, ignore_errors=True)
    print("%s: exit %d -> %s" % (name, rc, "CAUGHT" if rc != 0 else "NOT CAUGHT"))

main()
