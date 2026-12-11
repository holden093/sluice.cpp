"""The agent's help against docs/dev/agent.md: every option that `sluice-agent --help` lists, and every SLUICE_AGENT_* setting that the help or the
sources name, must be written in the document, and the help must not list an option the program treats as hidden (the runner's own).
Usage: test_doc_flags.py AGENT REPO"""
import os
import re
import subprocess
import sys

agent, repo = sys.argv[1], sys.argv[2]
doc = open(os.path.join(repo, "docs/dev/agent.md")).read()
help_text = subprocess.run([agent, "--help"], capture_output=True, text=True).stdout
options = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", help_text))
settings = set(re.findall(r"SLUICE_AGENT_[A-Z_]+", help_text))
src = os.path.join(repo, "src/agent")
for name in os.listdir(src):
    if name.endswith(".c"):
        settings |= set(re.findall(r'"(SLUICE_AGENT_[A-Z_]+)"', open(os.path.join(src, name)).read()))
bad = []
if len(options) < 20:
    bad.append("the help lists only %d options: the pattern or the help is wrong" % len(options))
for o in sorted(options):
    if not re.search(r"(?<![\w-])" + re.escape(o) + r"(?![\w-])", doc):
        bad.append("option %s is not in docs/dev/agent.md" % o)
for s in sorted(settings):
    if s not in doc:
        bad.append("setting %s is not in docs/dev/agent.md" % s)
if "--runner-approve" in help_text or "runner-approve" in help_text:
    bad.append("the runner-only setting is in --help")
for b in bad:
    print("FAIL:", b)
print("%d options and %d settings checked, %d problems" % (len(options), len(settings), len(bad)))
sys.exit(1 if bad else 0)
