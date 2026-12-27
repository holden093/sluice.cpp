#!/usr/bin/env python3
"""D1/D2 check: the runbook (docs/runbook/*.md) documents every long option `sluice --help` prints, and docs/runbook/settings.md every key of the config file's grammar (the CKEY table of src/profile.c).
Usage: tests/check_doc_flags.py PROGRAM [repo] [RUNBOOK_DIR]   (python3 -I; no model: --help does not open one). PROGRAM is sluice, sluice-server or sluice-agent.
An option is documented when its name appears in the runbook as a whole word (`--name`); a config key when it appears in backticks (`name`) in settings.md. Exempt options are in ALLOW with the
reason; an entry the help no longer prints fails too (the list must not rot)."""
import os
import re
import shlex
import subprocess
import sys

if len(sys.argv) < 2:
    sys.exit(__doc__)
sluice = os.path.abspath(sys.argv[1])
repo = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runbook = sys.argv[3] if len(sys.argv) > 3 else os.path.join(repo, "docs", "runbook")

# option -> why the runbook need not name it (none today: every option --help prints is a documented one)
ALLOW = {}

launcher = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
h = subprocess.run(launcher + [sluice, "--help"], capture_output=True, text=True)
help_text = h.stdout + h.stderr
# The usage text is a printf format string: a bare '%' in it is read as a conversion (E5 final review: "75% of RAM" printed as "75143f RAM"). The percent signs of the help must come out as written.
for want in (("75% of RAM",) if os.path.basename(sluice) == "sluice" else ()):  # only the command line prints that sentence
    if want not in help_text:
        print("FAIL: --help does not print %r (a '%%' in the usage format string of src/main.c must be written '%%%%'): %r" % (want, [l for l in help_text.splitlines() if "RAM" in l]))
        sys.exit(1)
flags = sorted(set(re.findall(r"(?<![A-Za-z0-9-])(--[a-z][a-z0-9-]*)", help_text)))
if len(flags) < (20 if os.path.basename(sluice) == "sluice" else 15):  # a help text that lost most of its options
    print("FAIL: --help printed only %d long options (exit %d): %r" % (len(flags), h.returncode, help_text[:200]))
    sys.exit(1)
pages = {f: open(os.path.join(runbook, f), encoding="utf-8", errors="replace").read() for f in sorted(os.listdir(runbook)) if f.endswith(".md")}
if "settings.md" not in pages:
    print("FAIL: %s has no settings.md" % runbook)
    sys.exit(1)
text = "\n".join(pages.values())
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
        bad.append("option %s (printed by --help) is not in %s/*.md" % (f, os.path.relpath(runbook, repo)))
for f, why in ALLOW.items():
    if f not in flags:
        bad.append("ALLOW lists %s (%s) but --help no longer prints it" % (f, why))
for k in keys:
    if "`%s`" % k not in pages["settings.md"]:
        bad.append("config key `%s` (src/profile.c) is not in %s/settings.md" % (k, os.path.relpath(runbook, repo)))
if bad:
    print("\n".join(bad))
    print("FAIL: %d undocumented" % len(bad))
    sys.exit(1)
print("ok: %d options of --help (%d exempt) and %d config keys are in the runbook" % (len(flags), len(ALLOW), len(keys)))
