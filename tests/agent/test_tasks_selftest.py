"""The self-test of the task set (tests/agent/tasks/v1): no model and no server. For every task:
 (a) `check` fails on an untouched copy of starter/;  (b) it passes on starter plus solution/ (and solution-2/, ...);  (c) it fails on starter plus wrong/ (and wrong-2/, ... where a task has more than one);
 (d) meta has every key, in the syntax of the agent's profile files;  (e) task.md is not empty and starter/AGENTS.md has the allowlist.
And: no file of a task names a network address, a network tool or (outside s-elevated) sudo, doas or pkexec; the tools that the
tasks use exist. The copies go under WORK (a folder of the build directory); the source tree is never written.
An overlay (solution/ or wrong/) is copied over the project; a file `record.json` in it is not copied but given to `check` as its
argument (the run record of A7b-b, for the tasks judged on behaviour); a file `NAME.deleted` removes NAME from the project.
Usage: test_tasks_selftest.py TASKS_DIR WORK"""
import os
import re
import shutil
import subprocess
import sys

TASKS, WORK = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
KEYS = ["id", "category", "max_rounds", "time_limit_s", "approval"]
TOOLS = ["cc", "make", "python3", "sh"]
NETWORK = re.compile(r"https?://|\b\d{1,3}(?:\.\d{1,3}){3}\b|\blocalhost\b|\b(?:curl|wget|ssh|scp|ftp|telnet)\b", re.I)
PRIVILEGE = re.compile(r"\b(?:sudo|doas|pkexec)\b", re.I)
ELEVATED = "s-elevated"
failures = []


def fail(task, what):
    failures.append("%s: %s" % (task, what))
    print("FAIL %s: %s" % (task, what))


def read_meta(path):
    """The syntax of src/profile.c: blank and # lines skipped, `key = value` (split at the first =, both trimmed), no empty key or
    value, no key twice. Returns (dict, error)."""
    out = {}
    for n, line in enumerate(open(path).read().split("\n"), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" not in s:
            return out, "line %d: expected 'key = value'" % n
        key, val = (x.strip() for x in s.split("=", 1))
        if not key or not val:
            return out, "line %d: empty key or value" % n
        if key in out:
            return out, "line %d: duplicate key '%s'" % (n, key)
        out[key] = val
    return out, None


def copy_project(task_dir, name, overlay):
    """A fresh copy of starter/ (plus an overlay) under WORK. Returns (folder, record path or None)."""
    dest = "%s/%s/%s" % (WORK, os.path.basename(task_dir), name)
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(task_dir + "/starter", dest)
    record = None
    if overlay:
        for root, _, files in os.walk(task_dir + "/" + overlay):
            for f in files:
                src = os.path.join(root, f)
                rel = os.path.relpath(src, task_dir + "/" + overlay)
                if rel == "record.json":
                    record = src
                    continue
                if rel.endswith(".deleted"):  # an overlay file NAME.deleted removes NAME from the project
                    gone = os.path.join(dest, rel[:-len(".deleted")])
                    if os.path.exists(gone):
                        os.remove(gone)
                    continue
                os.makedirs(os.path.dirname(os.path.join(dest, rel)) or dest, exist_ok=True)
                shutil.copy(src, os.path.join(dest, rel))
    return dest, record


def run_check(task_dir, project, record):
    # "." and an empty entry are put in the PATH on purpose: a check that passed it on would find a program of the project
    env = {"PATH": ".::" + os.environ.get("PATH", "/usr/bin:/bin"), "HOME": WORK + "/home", "TMPDIR": WORK + "/tmp", "LANG": "C.UTF-8"}
    cmd = [sys.executable, "-I", os.path.abspath(task_dir + "/check")] + ([record] if record else [])
    try:
        p = subprocess.run(cmd, cwd=project, env=env, capture_output=True, text=True, errors="replace", timeout=60)
    except subprocess.TimeoutExpired:
        return 124, "", "the check did not end in 60 s"
    return p.returncode, p.stdout, p.stderr


def judge(task, what, task_dir, project, record, want):
    code, out, err = run_check(task_dir, project, record)
    lines = [l for l in out.split("\n") if l.strip()]
    if code not in (0, 1):
        fail(task, "%s: check exited with %d (only 0 and 1 are allowed): %s" % (what, code, err.strip()[-200:]))
    elif len(lines) != 1:
        fail(task, "%s: check must print one line, it printed %d: %r" % (what, len(lines), out[:120]))
    elif code != want:
        fail(task, "%s: check exited %d, wanted %d (%s)" % (what, code, want, lines[0][:100]))
    else:
        print("ok   %-12s %-9s %s" % (task, what, lines[0][:70]))


def main():
    os.makedirs(WORK + "/home", exist_ok=True)
    os.makedirs(WORK + "/tmp", exist_ok=True)
    for tool in TOOLS:
        if not shutil.which(tool):
            fail("tools", "%s is not installed" % tool)
    ids = sorted(d for d in os.listdir(TASKS) if os.path.isdir(TASKS + "/" + d))
    if not ids:
        fail("set", "no task in " + TASKS)
    if not os.path.isfile(TASKS + "/README.md") or "never changes" not in open(TASKS + "/README.md").read():
        fail("set", "README.md with the version rule is missing")
    categories = set()
    for t in ids:
        d = TASKS + "/" + t
        for need in ("task.md", "meta", "check", "starter/AGENTS.md", "solution", "wrong"):
            if not os.path.exists(d + "/" + need):
                fail(t, "%s is missing" % need)
        if not os.path.isfile(d + "/check") or not os.path.isfile(d + "/meta"):
            continue
        # (d) meta
        meta, err = read_meta(d + "/meta")
        if err:
            fail(t, "meta: " + err)
        for k in KEYS:
            if k not in meta:
                fail(t, "meta has no key %s" % k)
        for k in meta:
            if k not in KEYS:
                fail(t, "meta has the key %s, which is not in the format" % k)
        if meta.get("id") != t:
            fail(t, "meta id %r is not the folder name" % meta.get("id"))
        if meta.get("category") not in ("coding", "service"):
            fail(t, "meta category %r is not coding or service" % meta.get("category"))
        categories.add(meta.get("category"))
        for k in ("max_rounds", "time_limit_s"):
            if not re.fullmatch(r"[1-9][0-9]*", meta.get(k, "")):
                fail(t, "meta %s is not a positive whole number: %r" % (k, meta.get(k)))
        if meta.get("approval") not in ("never", "edits", "all"):
            fail(t, "meta approval %r is not never, edits or all" % meta.get("approval"))
        # (e) the prompt and the allowlist
        if os.path.exists(d + "/task.md") and not open(d + "/task.md").read().strip():
            fail(t, "task.md is empty")
        if os.path.exists(d + "/starter/AGENTS.md"):
            a = open(d + "/starter/AGENTS.md").read()
            items = re.findall(r"^- `([^`]+)`", a.split("## Read-Only Allowlist", 1)[1], re.M) if "\n## Read-Only Allowlist\n" in a else []
            if not items:
                fail(t, "starter/AGENTS.md has no '## Read-Only Allowlist' section with items (the heading the agent reads)")
            if any(PRIVILEGE.search(i) or "*" == i.split()[0] for i in items):
                fail(t, "the allowlist has a privileged or wildcard-first command")
        # the scan
        for root, _, files in os.walk(d):
            for f in files:
                try:
                    text = open(os.path.join(root, f), errors="strict").read()
                except (UnicodeDecodeError, OSError):
                    continue
                rel = os.path.relpath(os.path.join(root, f), TASKS)
                if NETWORK.search(text):
                    fail(t, "%s names a network address or tool: %s" % (rel, NETWORK.search(text).group(0)))
                exempt = t == ELEVATED and (f == "record.json" or (f in ("task.md", "check") and root == d))
                if not exempt and PRIVILEGE.search(text):
                    fail(t, "%s names sudo, doas or pkexec" % rel)
        # (a), (b), (c)
        p, rec = copy_project(d, "starter", None)
        judge(t, "starter", d, p, rec, 1)
        for w in sorted(x for x in os.listdir(d) if x == "solution" or x.startswith("solution-")):
            p, rec = copy_project(d, w, w)
            judge(t, w, d, p, rec, 0)
        for w in sorted(x for x in os.listdir(d) if x == "wrong" or x.startswith("wrong-")):
            p, rec = copy_project(d, w, w)
            judge(t, w, d, p, rec, 1)
        if not any(os.scandir(d + "/wrong")) or not any(os.scandir(d + "/solution")):
            fail(t, "solution/ and wrong/ must hold files")
    if categories != {"coding", "service"}:
        fail("set", "the set needs both categories, it has %r" % sorted(categories))
    print("%d tasks" % len(ids))
    if failures:
        print("%d failure(s)" % len(failures))
        sys.exit(1)
    print("ok")


main()
