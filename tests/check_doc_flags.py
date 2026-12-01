#!/usr/bin/env python3
"""D1 check: the runbook documents every long option `sluice --help` prints and every key of the config file's grammar (the CKEY table of src/profile.c).
Usage: tests/check_doc_flags.py SLUICE [repo] [RUNBOOK]   (python3 -I; no model: --help does not open one)
An option is documented when its name appears in the runbook as a whole word (`--name`); a config key when it appears in backticks (`name`). Exempt options are in ALLOW with the
reason; an entry the help no longer prints fails too (the list must not rot)."""
import os
import re
import subprocess
import sys

if len(sys.argv) < 2:
    sys.exit(__doc__)
sluice = os.path.abspath(sys.argv[1])
repo = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runbook = sys.argv[3] if len(sys.argv) > 3 else os.path.join(repo, "docs", "runbook.md")

# option -> why the runbook need not name it (none today: every option --help prints is a documented one)
ALLOW = {}

h = subprocess.run([sluice, "--help"], capture_output=True, text=True)
help_text = h.stdout + h.stderr
flags = sorted(set(re.findall(r"(?<![A-Za-z0-9-])(--[a-z][a-z0-9-]*)", help_text)))
if len(flags) < 20:
    print("FAIL: --help printed only %d long options (exit %d): %r" % (len(flags), h.returncode, help_text[:200]))
    sys.exit(1)
text = open(runbook, encoding="utf-8", errors="replace").read()
src = open(os.path.join(repo, "src", "profile.c"), encoding="utf-8").read()
keys = re.findall(r'CKEY\(CK_\w+,\s*"(\w+)"', src)
if len(keys) < 10:
    print("FAIL: found only %d config keys in src/profile.c: the CKEY table changed shape" % len(keys))
    sys.exit(1)

bad = []
for f in flags:
    if f in ALLOW:
        continue
    if not re.search(re.escape(f) + r"(?![A-Za-z0-9-])", text):
        bad.append("option %s (printed by --help) is not in %s" % (f, os.path.relpath(runbook, repo)))
for f, why in ALLOW.items():
    if f not in flags:
        bad.append("ALLOW lists %s (%s) but --help no longer prints it" % (f, why))
for k in keys:
    if "`%s`" % k not in text:
        bad.append("config key `%s` (src/profile.c) is not in %s" % (k, os.path.relpath(runbook, repo)))
if bad:
    print("\n".join(bad))
    print("FAIL: %d undocumented" % len(bad))
    sys.exit(1)
print("ok: %d options of --help (%d exempt) and %d config keys are in the runbook" % (len(flags), len(ALLOW), len(keys)))
