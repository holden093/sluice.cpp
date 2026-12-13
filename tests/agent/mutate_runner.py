#!/usr/bin/env python3
"""A7b-c mutants of tools/agent_tasks.py: each must fail test_tasks_standin.py on an assertion (a line "FAIL: ..."; a crash of the mutated runner counts, its stderr is printed by the test, but a traceback of the test itself or a missing task set is a setup error); an
unchanged control must pass. A mutant that fails for any other reason is a SETUP ERROR and ends this tool with status 2, so that a broken tool cannot
claim a catch. usage: mutate_runner.py REPO AGENT EV"""
import glob
import os
import shutil
import subprocess
import sys

repo, agent, ev = [os.path.abspath(a) for a in sys.argv[1:4]]
M = {
    "pass-when-check-fails": ("passed = crc == 0 and not check_timed_out", "passed = True"),
    "tokens-lost": ("if isinstance(r.get(key), int):", "if False:"),
    "marker-left": ("    if os.path.lexists(marker):\n        os.remove(marker)\n", ""),
    "check-from-copy": ('os.path.abspath(tdir + "/check")', 'os.path.join(copy, "check")'),
    "record-inside-copy": ('record = recdir + "/record.json"', 'record = copy + "/record.json"'),
    "sluice-env-kept": ('env = {k: v for k, v in os.environ.items() if not k.startswith("SLUICE_")}', "env = dict(os.environ)"),
    "copy-reused": ("    shutil.rmtree(base, ignore_errors=True)\n    copy,", "    copy,"),
    "no-new-session": ("stdout=fo, stderr=fe, start_new_session=True, **kw)", "stdout=fo, stderr=fe, **kw)"),
    "no-final-sweep": ("    try:  # children that outlived the leader\n        os.killpg(pgid, signal.SIGKILL)\n    except ProcessLookupError:\n        pass\n", ""),
    "check-no-timeout": ("args.check_timeout, grace=1", "10 ** 6, grace=1"),
}


def run(name, text):
    d = "%s/mut-%s" % (ev, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d + "/tools")
    open(d + "/tools/agent_tasks.py", "w").write(text)
    try:
        r = subprocess.run([sys.executable, "-I", repo + "/tests/agent/test_tasks_standin.py", agent, d + "/tools/agent_tasks.py",
                            repo + "/tests/agent/tasks/v1", d + "/work"], capture_output=True, text=True, timeout=600)
        out, rc = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired:
        out, rc = "timed out\n", 124
    for f in glob.glob(d + "/work/*.pids"):  # what a failing test or a mutated runner left running: the test records its pids there
        for x in open(f).read().split():
            try:
                os.kill(int(x), 9)
            except (ProcessLookupError, ValueError):
                pass
    open("%s/mutant-runner-%s.log" % (ev, name), "w").write(out + "exit code %d\n" % rc)
    shutil.rmtree(d)
    return rc, out


src = open(repo + "/tools/agent_tasks.py").read()
rc, out = run("control", src)
print("%-24s %s" % ("control", "PASSES (as it must)" if rc == 0 else "FAILS: SETUP ERROR"))
if rc:
    sys.exit(2)
bad = 0
for name, (a, b) in M.items():
    if src.count(a) != 1:
        print("%-24s SETUP ERROR: the text to change occurs %d times" % (name, src.count(a)))
        sys.exit(2)
    rc, out = run(name, src.replace(a, b))
    asserts = [l for l in out.splitlines() if l.startswith("FAIL:")]
    if rc and (not asserts or "agent_tasks: no task" in out or "test_tasks_standin.py\", line" in out):
        print("%-24s SETUP ERROR (no assertion line): see mutant-runner-%s.log" % (name, name))
        sys.exit(2)
    print("%-24s %s   %s" % (name, "CAUGHT" if rc else "SURVIVED", asserts[0][:110] if asserts else ""))
    bad += rc == 0
sys.exit(1 if bad else 0)
