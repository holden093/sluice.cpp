#!/usr/bin/env python3
"""The layering of src/ (docs/dev/agent.md, docs/dev/server.md), enforced as a test (ctest `layering`).

Four places, by folder: the engine (src/*.c, src/*.h, src/sycl/), the server core (src/server/), the agent (src/agent/), and bridge/ (the one place that joins the engine and the server core).
  1. The engine includes no header of the server or the agent.
  2. The server includes no header of the agent, and no engine header.
  3. The agent includes only the engine headers that it declares in AGENT_ENGINE below (what the agent reuses, docs/dev/agent.md),
     no server header, and every header of that list is used (the list is the real set of edges, not a wish).
  4. There is no include cycle between the files of src/ and bridge/.
  5. Nothing under src/ includes a header of bridge/ (the bridge sits on top of the layers: an include of it from below would put the join back inside one).
  6. bridge/ (the sibling folder of SRC_DIR: it adapts the server core's engine.h to the engine, docs/dev/server.md "The real engine") may include the engine headers and the server
     core's headers, and nothing of the agent. It is the only place that includes both: rules 1 and 2 keep every file of src/ from doing so.

The authority is the compiler. For every translation unit of src/ and bridge/ that the build compiles (the entries of BUILD_DIR/compile_commands.json, written by CMake at configure time), the
test runs the same compiler command with its own flags, -D and -I paths, as a preprocessing run that lists every header it opens (gcc/clang -M), maps each header, by its real path (links
followed, ".." folded), to the folder it lies in, and applies rules 1, 2, 5 and 6, and the agent's ban on server headers, to that list: so an include behind a macro, a comment, a symbolic link,
another header, or a #if that the build's flags turn on, is seen. A translation unit that cannot be preprocessed fails the test. Rules 3 (the list AGENT_ENGINE: direct includes) and 4 (cycles)
need the text of the includes and use it.
The test fails when the build lists no translation unit of src/ or bridge/, and for every .c/.cpp file under src/ or bridge/ that compile_commands.json does not list (a new file that no
target compiles, a target with EXPORT_COMPILE_COMMANDS off) and that the list EXEMPT below does not excuse for this configuration, with its reason. What each build (read from its CMakeCache)
compiles, and so checks with the compiler:
  SYCL (SLUICE_SYCL=ON): every file but src/sycl/gpu_stub.c.
  CPU-only (SLUICE_SYCL=OFF): every file but the src/sycl/*.cpp that EXEMPT names one by one; only a SYCL build checks those.
  core-only (SLUICE_SERVER_CORE_ONLY=ON): src/server/ and src/agent/ only; a new engine or bridge file passes there and is caught by the other two.
An entry of EXEMPT without a reason, and an entry for a file that is gone, fail in every build.
What this covers: every header the compiler opens for the translation units that the build under test compiles, with the flags it compiles them with. What it does not: code that the build
does not compile (the files above; code behind a -D or a #if that this build does not set, so run it on the other configurations
too), and a header that no compiled translation unit includes. For those the TEXT PRE-CHECK is the only look, and it is only an extra: it reads the #include lines of every file under src/
and bridge/ and resolves them to real paths against the file's folder and the include directories named in CMakeLists.txt and cmake/*.cmake (it does not understand an include built by a
macro, and cannot be the authority).
usage: check_layering.py SRC_DIR BUILD_DIR
"""
import glob, os, re, sys

# the engine headers that src/agent/ includes directly, and the engine files that carry them
AGENT_ENGINE = {"cpu_check.h", "profile.h", "term.h", "tools.h", "util.h"}
# quoted includes that no file of the repository provides: headers that the build generates into the build directory
UNRESOLVED = set()
# The source files of src/ and bridge/ that a configuration does not compile: (file or folder, configuration, why). A file is named one by one; a folder ("x/" is all below it, "x/*" the
# files directly in it) only for core-only, which compiles nothing there. A new file that no target compiles is on no entry and fails.
SYCL_UNIT = "a SYCL translation unit (SLUICE_SYCL_SOURCES of CMakeLists.txt): a CPU-only build has no icpx compile line for it; the SYCL build compiles and checks it"
CORE_ONLY = "a core-only build (SLUICE_SERVER_CORE_ONLY) compiles src/server/ and src/agent/ only; the full builds compile and check it"
EXEMPT = [
    ("src/sycl/gpu_stub.c", "sycl", "the GPU backend of a CPU-only build (CMakeLists.txt adds it only with SLUICE_SYCL=OFF); that build compiles and checks it"),
    ("src/sycl/gpu_sycl.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/kernels.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/kernels_xe2.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/kernels_attn.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/kernels_bf16.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/kernels_misc.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/sycl_guard.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/sycl_mem.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/kernels_lp.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/kernels_lora.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/kernels_moe_gen.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/kernels_pack.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/kernels_steer.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/kernels_nemochonk.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/kernels_dsa.cpp", "cpu", SYCL_UNIT),
    ("src/sycl/lp_sparse.cpp", "cpu", SYCL_UNIT),
    ("src/*", "core", CORE_ONLY),
    ("src/sycl/", "core", CORE_ONLY),
    ("bridge/", "core", CORE_ONLY),
]

def covers(entry, rel):
    if entry.endswith("/*"): return os.path.dirname(rel) == entry[:-2]
    return rel.startswith(entry) if entry.endswith("/") else rel == entry

def exempt(rel, config):
    return any(c == config and reason.strip() and covers(path, rel) for path, c, reason in EXEMPT)

def exempt_problems(root):
    bad = []
    for path, config, reason in EXEMPT:
        if not reason.strip(): bad.append("the exemption of %s (%s build) has no reason" % (path, config))
        if not os.path.exists(os.path.join(root, path[:-1] if path.endswith(("/", "*")) else path)): bad.append("the exemption of %s (%s build) names nothing that exists" % (path, config))
    return bad

INC = re.compile(r'^\s*#\s*include\s+([<"])([^>"]+)[>"]', re.M)

def build_include_dirs(root):
    """The include directories that the build names, as real paths of existing folders."""
    dirs = []
    texts = [open(p, errors="replace").read() for p in [os.path.join(root, "CMakeLists.txt")] + sorted(glob.glob(os.path.join(root, "cmake", "*.cmake")))]
    var = {}  # set(NAME value) with a value that is a path under the source directory
    for t in texts:
        for m in re.finditer(r'\bset\s*\(\s*(\w+)\s+(\S+?)\s*\)', t):
            var[m.group(1)] = m.group(2).replace("${CMAKE_SOURCE_DIR}/", "").replace("${CMAKE_CURRENT_SOURCE_DIR}/", "").strip('"')
    def expand(tok):
        tok = tok.replace("${CMAKE_SOURCE_DIR}/", "").replace("${CMAKE_CURRENT_SOURCE_DIR}/", "").strip('"')
        for _ in range(3):
            tok = re.sub(r'\$\{(\w+)\}', lambda m: var.get(m.group(1), m.group(0)), tok)
        return tok
    for t in texts:
        for m in re.finditer(r'(?:target_include_directories|include_directories)\s*\((.*?)\)', t, re.S):
            toks = m.group(1).split()
            for tok in toks:
                tok = expand(tok)
                if "$" in tok or tok in ("PUBLIC", "PRIVATE", "INTERFACE", "SYSTEM", "BEFORE", "AFTER"): continue
                d = os.path.join(root, tok)
                if os.path.isdir(d): dirs.append(os.path.realpath(d))
        for m in re.finditer(r'-I\s*(\S+)', t):
            d = os.path.join(root, m.group(1).replace("${CMAKE_SOURCE_DIR}/", ""))
            if "$" not in d and os.path.isdir(d): dirs.append(os.path.realpath(d))
    seen, out = set(), []
    for d in dirs:
        if d not in seen: seen.add(d); out.append(d)
    return out

def text_check(src):
    """The text pre-check (an extra, not the authority). Returns (problems, number of files, number of bridge files, edges, include dirs, engine headers the agent uses)."""
    src = os.path.abspath(src)
    root = os.path.realpath(os.path.dirname(src))
    incdirs = build_include_dirs(root)
    def rel(path): return os.path.relpath(os.path.realpath(path), root)
    def layer(r):
        parts = r.split(os.sep)
        if parts[0] == "bridge": return "bridge"
        if parts[0] == "src": return parts[1] if len(parts) > 2 and parts[1] in ("server", "agent") else "engine"
        return "elsewhere"
    scanned = []
    for base in (os.path.join(root, "src"), os.path.join(root, "bridge")):
        for dp, dn, fn in os.walk(base):
            dn[:] = [d for d in dn if d != "sycl_gen"]
            for f in fn:
                if f.endswith((".c", ".h", ".cpp")): scanned.append(rel(os.path.join(dp, f)))
    scanned = sorted(set(scanned))
    bad = []
    def resolve(frm_real, kind, inc):
        """The real paths that an include can mean: its own folder first, then (all of) the build's include directories."""
        cand = os.path.join(os.path.dirname(frm_real), inc)
        if os.path.isfile(cand): return [os.path.realpath(cand)]
        out = []
        for d in incdirs:
            c = os.path.join(d, inc)
            if os.path.isfile(c) and os.path.realpath(c) not in out: out.append(os.path.realpath(c))
        return out
    elsewhere_cache = {}
    def through(path_real, seen):
        """What a header outside the scanned folders includes, followed all the way (the includer is judged by it)."""
        r = []
        if path_real in seen: return r
        seen.add(path_real)
        text = open(path_real, errors="replace").read()
        for m in INC.finditer(text):
            for c in resolve(path_real, m.group(1), m.group(2)):
                cr = os.path.relpath(c, root)
                if layer(cr) == "elsewhere": r += through(c, seen)
                else: r.append(cr)
        return r
    edges = {}
    for r in scanned:
        real = os.path.join(root, r)
        out = set()
        for m in INC.finditer(open(real, errors="replace").read()):
            kind, inc = m.group(1), m.group(2)
            cands = resolve(real, kind, inc)
            if not cands:
                if kind == '"' and inc not in UNRESOLVED: bad.append("%s includes \"%s\", which resolves to no file of the repository nor of the build's include directories (UNRESOLVED in this test lists the generated ones)" % (r, inc))
                continue
            for c in cands:
                cr = os.path.relpath(c, root)
                if layer(cr) == "elsewhere":
                    for t in through(c, set()): out.add((t, "%s (through %s)" % (t, cr)))
                else: out.add((cr, cr))
        edges[r] = out
    used_engine = set()
    for r, out in edges.items():
        a = layer(r)
        for t, shown in sorted(out):
            b = layer(t)
            if b == "bridge" and a != "bridge":
                bad.append("%s (%s) includes %s: nothing under src/ includes bridge/ (rule 5)" % (r, a, shown))
                continue
            if a == "bridge":
                if b == "agent": bad.append("%s (bridge) includes %s (agent): the bridge joins the engine and the server core only (rule 6)" % (r, shown))
                continue
            if a == "engine" and b != "engine": bad.append("%s (engine) includes %s (%s)" % (r, shown, b))
            if a == "server" and b != "server": bad.append("%s (server) includes %s (%s)" % (r, shown, b))
            if a == "agent" and b == "server": bad.append("%s (agent) includes %s (server)" % (r, shown))
            if a == "agent" and b == "engine":
                used_engine.add(os.path.basename(t))
                if os.path.basename(t) not in AGENT_ENGINE: bad.append("%s (agent) includes the engine header %s, which AGENT_ENGINE of this test does not list" % (r, shown))
    for h in sorted(AGENT_ENGINE - used_engine): bad.append("AGENT_ENGINE lists %s, which no file of src/agent/ includes: the list must be the real edges" % h)
    # cycles (depth-first) between the scanned files
    state = {}
    graph = {r: sorted(t for t, _ in out if t in edges) for r, out in edges.items()}
    def visit(n, path):
        state[n] = 1
        for t in graph.get(n, ()):
            if state.get(t) == 1:
                bad.append("include cycle: " + " -> ".join(path[path.index(t):] + [n, t]) if t in path else "include cycle through %s and %s" % (n, t))
            elif t not in state:
                visit(t, path + [n])
        state[n] = 2
    for n in sorted(edges):
        if n not in state: visit(n, [])
    n_bridge = sum(1 for r in scanned if layer(r) == "bridge")
    return bad, len(edges), n_bridge, sum(len(v) for v in edges.values()), len(incdirs), used_engine

import json, shlex, subprocess
from concurrent.futures import ThreadPoolExecutor

def compiler_check(src, build):
    """The authority: the headers that the compiler opens for each translation unit of src/ and bridge/ in the build's compile_commands.json. Returns (problems, units, header count)."""
    root = os.path.realpath(os.path.dirname(os.path.abspath(src)))
    cc = os.path.join(build, "compile_commands.json")
    if not os.path.isfile(cc): return (["%s does not exist: the layering test reads the build's compile commands (configure with CMAKE_EXPORT_COMPILE_COMMANDS, which CMakeLists.txt sets)" % cc], 0, 0)
    entries = json.load(open(cc))
    def rel_(p): return os.path.relpath(os.path.realpath(p), root)
    def layer(r):
        parts = r.split(os.sep)
        if parts[0] == "bridge": return "bridge"
        if parts[0] == "src": return parts[1] if len(parts) > 2 and parts[1] in ("server", "agent") else "engine"
        return "elsewhere"
    units = []
    for e in entries:
        f = os.path.realpath(os.path.join(e["directory"], e["file"]))
        r = os.path.relpath(f, root)
        if layer(r) != "elsewhere" and f.endswith((".c", ".cpp")): units.append((e, r))
    def deps(item):
        e, r = item
        args = shlex.split(e["command"]) if "command" in e else list(e["arguments"])
        out, skip = [], False
        for a in args:
            if skip: skip = False; continue
            if a in ("-o", "-MF", "-MT", "-MQ"): skip = True; continue
            if a in ("-c", "-MD", "-MMD", "-MP", "-M", "-MM", "-MG") or a.startswith("-MF") or a.startswith("-MT"): continue
            out.append(a)
        p = subprocess.run(out + ["-M"], cwd=e["directory"], capture_output=True, text=True)
        err = ""
        if p.returncode != 0:  # it cannot be preprocessed: that fails; the headers it did reach are still judged (-MG goes on past a missing one), so the message names the layer too
            lines = p.stderr.strip().splitlines()
            err = next((l for l in lines if "error" in l), lines[0] if lines else "no message")[:220]
            p = subprocess.run(out + ["-M", "-MG"], cwd=e["directory"], capture_output=True, text=True)
            if p.returncode != 0: return r, set(), err
        text = p.stdout.replace("\\\n", " ")
        text = text.split(":", 1)[1] if ":" in text else text
        toks = re.split(r"(?<!\\)\s+", text.strip())
        hs = set()
        for t in toks:
            t = t.replace("\\ ", " ")
            if not t: continue
            hs.add(os.path.relpath(os.path.realpath(os.path.join(e["directory"], t)), root))
        return r, hs, err
    bad, n_headers = [], 0
    if not units: bad.append("the build lists no translation unit of src/ or bridge/ in %s: nothing was checked" % cc)
    have = {r for _, r in units}
    cache = os.path.join(build, "CMakeCache.txt")
    def cache_on(name): return os.path.isfile(cache) and re.search(r'^%s:BOOL=(ON|TRUE|1)\s*$' % name, open(cache, errors="replace").read(), re.M) is not None
    config = "core" if cache_on("SLUICE_SERVER_CORE_ONLY") else "sycl" if cache_on("SLUICE_SYCL") else "cpu"
    bad += exempt_problems(root)
    for base in (os.path.join(root, "src"), os.path.join(root, "bridge")):
        for dp, dn, fn in os.walk(base):
            for f in fn:
                r = rel_(os.path.join(dp, f))
                if f.endswith((".c", ".cpp")) and r not in have and not exempt(r, config):
                    bad.append("%s is a source file of src/ or bridge/ that compile_commands.json does not list (the build does not compile it, or its target has EXPORT_COMPILE_COMMANDS off): the compiler never looked at it" % r)
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(deps, units))
    for r, hs, err in sorted(results, key=lambda x: x[0]):
        if err: bad.append("%s cannot be preprocessed with the build's flags: %s" % (r, err))
        a = layer(r)
        n_headers += len(hs)
        for h in sorted(hs):
            b = layer(h)
            if b == "elsewhere" or h == r: continue
            if b == "bridge" and a != "bridge": bad.append("%s (%s) includes %s, the compiler says: nothing under src/ includes bridge/ (rule 5)" % (r, a, h))
            elif a == "bridge" and b == "agent": bad.append("%s (bridge) includes %s (agent), the compiler says: the bridge joins the engine and the server core only (rule 6)" % (r, h))
            elif a == "engine" and b in ("server", "agent"): bad.append("%s (engine) includes %s (%s), the compiler says (rule 1)" % (r, h, b))
            elif a == "server" and b in ("agent", "engine"): bad.append("%s (server) includes %s (%s), the compiler says (rule 2)" % (r, h, b))
            elif a == "agent" and b == "server": bad.append("%s (agent) includes %s (server), the compiler says (rule 3)" % (r, h))
    return bad, len(units), n_headers

def main(src, build):
    cbad, units, n_headers = compiler_check(src, build)
    tbad, n_files, n_bridge, n_edges, n_incdirs, used_engine = text_check(src)
    if cbad or tbad:
        print("layering: %d problem(s)" % (len(cbad) + len(set(tbad))))
        for b in cbad: print("  " + b)
        for b in sorted(set(tbad)): print("  (text pre-check) " + b)
        return 1
    print("layering ok: the compiler opened %d headers for %d translation units of src/ and bridge/ and none crosses a layer; text pre-check: %d files (%d in bridge/), %d include edges, %d include directories; the agent includes the engine headers %s" % (n_headers, units, n_files, n_bridge, n_edges, n_incdirs, ", ".join(sorted(used_engine))))
    return 0

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: check_layering.py SRC_DIR BUILD_DIR")
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
