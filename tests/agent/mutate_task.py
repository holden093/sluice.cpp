#!/usr/bin/env python3
"""A7b-b: deliberate wrong builds of the agent that test_task.py (and test_doc_flags.py) must catch. Each mutant is a disposable copy of the repository
under EV/mut/NAME, built there (core-only, agent only), judged, logged in EV/mutant-NAME.log and then removed.
usage: mutate_task.py REPO EV [NAME ...]    (run it in a capped scope: systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0)"""
import os
import shutil
import subprocess
import sys

repo, ev = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
only = sys.argv[3:]

# name: (what it breaks, [(file, old, new)], which test judges it)
M = {
    "never-approves": ("the default policy approves an edit", [("src/agent/task.c", "yes = s->policy >= TASK_EDITS && !q->hidden;", "yes = s->policy >= TASK_NEVER && !q->hidden;")], "task"),
    "all-runs-sudo": ("an elevated command is run, not shown", [("src/agent/toolrun.c", "if (cmd.cls == CMD_ELEVATED || cmd.cls == CMD_SECRET) {", "if (cmd.cls == CMD_SECRET) {")], "task"),
    "all-edit-outside": ("the path rules let an edit reach a file outside the project (two checks gone, paths counted from /)", [
        ("src/tools.c", "if (!lexical(cand, lex, sizeof lex) || !under(lex, root))", "if (!lexical(cand, lex, sizeof lex))"),
        ("src/tools.c", "if (!under(rp, root)) {", "if (0) {"),
        ("src/tools.c", "r->rel = rp + rl + (rp[rl] == '/' ? 1 : 0);\n    if (rl == 1) r->rel = rp + 1;", "r->rel = rp + 1;"),
        ("src/tools.c", "int dfd = open(root, O_RDONLY | O_DIRECTORY | O_CLOEXEC);\n    if (dfd < 0) return -1;\n    char *c = xstrdup(rel);", "int dfd = open(\"/\", O_RDONLY | O_DIRECTORY | O_CLOEXEC);\n    if (dfd < 0) return -1;\n    char *c = xstrdup(rel);")], "task"),
    "all-opens-system-bus": ("the system bus is given", [("src/agent/task.c", "        case QUESTION_SYSTEM:\n            what", "        case QUESTION_SYSTEM:\n            yes = s->policy >= TASK_ALL;\n            what")], "task"),
    "ran-for-refused": ("an edit that was refused is recorded as run", [("src/agent/task.c", "rc.ran = is_command ? o.ran : !strcmp(name, \"edit_file\") ? o.wrote :", "rc.ran = is_command ? o.ran : !strcmp(name, \"edit_file\") ? 1 :")], "task"),
    "ran-for-shown": ("an elevated command that was only shown is recorded as run", [("src/agent/task.c", "rc.ran = is_command ? o.ran :", "rc.ran = is_command ? (o.ran || o.elevated) :")], "task"),
    "record-inside": ("a record inside the project is accepted", [("src/agent/task.c", "if (agent_path_within(full, proj) || agent_path_within(proj, full)) {", "if (0) {")], "task"),
    "no-marker": ("the unattended approval needs no task copy", [("src/agent/main.c", "(policy != TASK_NEVER && task_runner_copy_check(", "(0 && task_runner_copy_check(")], "task"),
    "marker-any-folder": ("the marker may name another folder", [("src/agent/task.c", "if (strcmp(text, want)) {", "if (0) {")], "task"),
    "git-allowed": ("a project with .git is a task copy", [("src/agent/task.c", "if (!lstat(path, &st)) {\n            snprintf(why, n, \"the unattended approval needs a task's own copy of a project: this one has a .git", "if (0) {\n            snprintf(why, n, \"the unattended approval needs a task's own copy of a project: this one has a .git")], "task"),
    "env-turns-it-on": ("the environment turns the unattended approval on", [("src/agent/main.c", "    task_policy policy = TASK_NEVER;\n", "    task_policy policy = TASK_NEVER;\n    if (!runner_approve) runner_approve = getenv(\"SLUICE_AGENT_RUNNER_APPROVE\");\n")], "task"),
    "approve-without-task": ("the chat screen takes the unattended approval", [("src/agent/main.c", "if (!task_arg && (record || task_time || runner_approve)) return", "if (!task_arg && (record || task_time)) return")], "task"),
    "hidden-edit-approved": ("a hidden file is edited unattended", [("src/agent/task.c", "yes = s->policy >= TASK_EDITS && !q->hidden;", "yes = s->policy >= TASK_EDITS;")], "task"),
    "home-flag-allowed": ("--home-read is accepted with the unattended approval", [("src/agent/main.c", "(home_flag || (getenv", "(0 || (getenv")], "task"),
    "home-env-allowed": ("SLUICE_AGENT_HOME_READ is accepted with the unattended approval", [("src/agent/main.c", "(getenv(\"SLUICE_AGENT_HOME_READ\") && *getenv(\"SLUICE_AGENT_HOME_READ\"))", "0")], "task"),
    "record-via-link": ("a record path that is inside the project as written is accepted", [("src/agent/task.c", "const int in = lexical_abs(record, lex, sizeof lex) || !proj_real || agent_path_within(lex, proj_real);", "const int in = 0;")], "task"),
    "record-failure-exit0": ("a record that could not be written still ends with exit 0", [("src/agent/task.c", "if (s.record_failed && !exit_code) exit_code = 1;", "")], "task"),
    "lexical-layer-gone": ("the path rules lose their lexical layer", [("src/tools.c", "if (!lexical(cand, lex, sizeof lex) || !under(lex, root))", "if (!lexical(cand, lex, sizeof lex))")], "task"),
    "realpath-layer-gone": ("the path rules lose their resolved-path layer", [("src/tools.c", "if (!under(rp, root)) {", "if (0) {")], "task"),
    "undocumented-option": ("an option that the document lacks", [("src/agent/main.c", "    \"  --timeout SECONDS ", "    \"  --zzz-undocumented N  an option nobody wrote down\\n\"\n    \"  --timeout SECONDS ")], "doc_flags"),
    "runner-tool-undocumented-option": ("an option of tools/agent_tasks.py that the document lacks", [("tools/agent_tasks.py", '    ap.add_argument("--retry-crash"', '    ap.add_argument("--zzz-undocumented", default="")\n    ap.add_argument("--retry-crash"')], "doc_flags"),
    "runner-in-help": ("the runner-only setting is listed in --help", [("src/agent/main.c", "    \"  --timeout SECONDS ", "    \"  --runner-approve L    for the runner\\n\"\n    \"  --timeout SECONDS ")], "doc_flags"),
}


def sh(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)


results = {}
for name, (what, edits, judge) in M.items():
    if only and name not in only:
        continue
    d = "%s/mut/%s" % (ev, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    sh(["rsync", "-a", "--exclude", ".git", "--exclude", "build*", "--exclude", "docs/roadmap", repo + "/", d + "/"])
    log = ["mutant %s: %s" % (name, what)]
    for path, old, new in edits:
        text = open(d + "/" + path).read()
        if text.count(old) != 1:
            log.append("EDIT FAILED: %r occurs %d times in %s" % (old[:60], text.count(old), path))
            break
        open(d + "/" + path, "w").write(text.replace(old, new))
    else:
        b = d + "/build"
        c = sh(["cmake", "-S", d, "-B", b, "-DSLUICE_SERVER_CORE_ONLY=ON", "-DSLUICE_AGENT=ON", "-DCMAKE_BUILD_TYPE=Release"])
        m = sh(["make", "-C", b, "-j4", "sluice-agent"]) if c.returncode == 0 else c
        log.append("build exit code %d" % m.returncode)
        if m.returncode:
            log.append((m.stdout + m.stderr)[-1500:])
        else:
            if judge == "task":
                t = sh([sys.executable, "-I", d + "/tests/agent/test_task.py", b + "/sluice-agent", b + "/work"], timeout=600)
            else:
                t = sh([sys.executable, "-I", d + "/tests/agent/test_doc_flags.py", b + "/sluice-agent", d], timeout=60)
            log.append("test exit code %d" % t.returncode)
            log.append((t.stdout + t.stderr)[-3000:])
            results[name] = t.returncode
    open("%s/mutant-%s.log" % (ev, name), "w").write("\n".join(log) + "\n")
    shutil.rmtree(d, ignore_errors=True)
shutil.rmtree(ev + "/mut", ignore_errors=True) if not os.listdir(ev + "/mut") else None
bad = 0
for n in M:
    if only and n not in only:
        continue
    r = results.get(n)
    print("%-22s %s" % (n, "CAUGHT" if r else "SURVIVED" if r == 0 else "NOT JUDGED"))
    bad += r in (0, None)
sys.exit(1 if bad else 0)
