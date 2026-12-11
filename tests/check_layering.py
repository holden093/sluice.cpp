#!/usr/bin/env python3
"""The layering of src/ (docs/dev/agent.md, docs/dev/server.md), enforced as a test (ctest `layering`).

Three layers, by folder: the engine (src/*.c, src/*.h, src/sycl/), the server core (src/server/) and the agent (src/agent/).
  1. The engine includes no header of the server or the agent.
  2. The server includes no header of the agent, and no engine header.
  3. The agent includes only the engine headers that it declares in AGENT_ENGINE below (what the agent reuses, docs/dev/agent.md),
     no server header, and every header of that list is used (the list is the real set of edges, not a wish).
  4. There is no include cycle between the files of src/.
usage: check_layering.py SRC_DIR
"""
import os, re, sys

# the engine headers that src/agent/ includes directly, and the engine files that carry them
AGENT_ENGINE = {"profile.h", "term.h", "tools.h", "util.h"}

def layer(rel):
    top = rel.split("/")[0]
    return top if top in ("server", "agent") else "engine"

def main(src):
    src = os.path.abspath(src)
    files = []
    for dp, dn, fn in os.walk(src):
        dn[:] = [d for d in dn if d not in ("sycl_gen",)]
        for f in fn:
            if f.endswith((".c", ".h", ".cpp")): files.append(os.path.relpath(os.path.join(dp, f), src))
    edges = {}
    for rel in files:
        out = set()
        for m in re.finditer(r'^\s*#\s*include\s+"([^"]+)"', open(os.path.join(src, rel), errors="replace").read(), re.M):
            cand = os.path.normpath(os.path.join(os.path.dirname(rel), m.group(1)))
            if os.path.exists(os.path.join(src, cand)): out.add(cand)
            elif os.path.exists(os.path.join(src, m.group(1))): out.add(os.path.normpath(m.group(1)))
        edges[rel] = out
    bad = []
    used_engine = set()
    for rel, out in edges.items():
        a = layer(rel)
        for t in out:
            b = layer(t)
            if a == "engine" and b != "engine": bad.append("%s (engine) includes %s (%s)" % (rel, t, b))
            if a == "server" and b != "server": bad.append("%s (server) includes %s (%s)" % (rel, t, b))
            if a == "agent" and b == "server": bad.append("%s (agent) includes %s (server)" % (rel, t))
            if a == "agent" and b == "engine":
                used_engine.add(os.path.basename(t))
                if os.path.basename(t) not in AGENT_ENGINE: bad.append("%s (agent) includes the engine header %s, which AGENT_ENGINE of this test does not list" % (rel, t))
    for h in sorted(AGENT_ENGINE - used_engine): bad.append("AGENT_ENGINE lists %s, which no file of src/agent/ includes: the list must be the real edges" % h)
    # cycles (depth-first)
    state = {}
    def visit(n, path):
        state[n] = 1
        for t in sorted(edges.get(n, ())):
            if state.get(t) == 1:
                bad.append("include cycle: " + " -> ".join(path[path.index(t):] + [n, t]) if t in path else "include cycle through %s and %s" % (n, t))
            elif t not in state:
                visit(t, path + [n])
        state[n] = 2
    for n in sorted(edges):
        if n not in state: visit(n, [])
    if bad:
        print("layering: %d problem(s)" % len(bad))
        for b in bad: print("  " + b)
        return 1
    n_edges = sum(len(v) for v in edges.values())
    print("layering ok: %d files, %d include edges; no engine file includes the server or the agent, no server file the agent; the agent includes the engine headers %s" % (len(edges), n_edges, ", ".join(sorted(used_engine))))
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "src"))
