#!/usr/bin/env python3
"""D1/D2 check: the runbook (docs/runbook/*.md) documents every long option that `--help` prints for
sluice-server, sluice-agent, sluice-cli, or sluice-download, and docs/runbook/settings.md documents every
key of the config.json schema (the CJSON_*_KEYS macros of src/download/catalog.c).
Usage: tests/check_doc_flags.py PROGRAM [repo] [RUNBOOK_DIR]   (python3 -I; no model: --help does not open one).
An option is documented when its name appears in the runbook as a whole word (`--name`); a config.json key when it
appears in backticks (`name`) in settings.md. Exempt options are in ALLOW with the reason; an entry the help no
longer prints fails too (the list must not rot)."""
import os
import re
import shlex
import subprocess
import sys

if len(sys.argv) < 2:
    sys.exit(__doc__)
prog = os.path.abspath(sys.argv[1])
repo = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runbook = sys.argv[3] if len(sys.argv) > 3 else os.path.join(repo, "docs", "runbook")

# option -> why the runbook need not name it (none today: every option --help prints is a documented one)
ALLOW = {}

launcher = shlex.split(os.environ.get("SLUICE_TEST_LAUNCHER", ""))
h = subprocess.run(launcher + [prog, "--help"], capture_output=True, text=True)
help_text = h.stdout + h.stderr
flags = sorted(set(re.findall(r"(?<![A-Za-z0-9-])(--[a-z][a-z0-9-]*)", help_text)))
min_flags = 8 if os.path.basename(prog) == "sluice-download" else 15
if len(flags) < min_flags:  # a help text that lost most of its options
    print("FAIL: --help printed only %d long options (exit %d): %r" % (len(flags), h.returncode, help_text[:200]))
    sys.exit(1)
pages = {f: open(os.path.join(runbook, f), encoding="utf-8", errors="replace").read() for f in sorted(os.listdir(runbook)) if f.endswith(".md")}
if "settings.md" not in pages:
    print("FAIL: %s has no settings.md" % runbook)
    sys.exit(1)
text = "\n".join(pages.values())
src = open(os.path.join(repo, "src", "download", "catalog.c"), encoding="utf-8").read()
keys = []
for macro in ("CJSON_ROOT_KEYS", "CJSON_SERVER_KEYS", "CJSON_FAMILY_KEYS", "CJSON_ENTRY_KEYS", "CJSON_SETTINGS_KEYS"):
    m = re.search(r"#define\s+" + macro + r"\(X\)(.*?)(?:\n\s*\n|\n#define|\Z)", src, re.S)
    if not m:
        print("FAIL: macro %s not found in src/download/catalog.c" % macro)
        sys.exit(1)
    keys.extend(re.findall(r'X\("([a-z0-9_]+)"\)', m.group(1)))
keys = sorted(set(keys))
if len(keys) < 40:
    print("FAIL: found only %d config.json keys in src/download/catalog.c: the CJSON_*_KEYS macros changed shape" % len(keys))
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
        bad.append("config.json key `%s` (src/download/catalog.c) is not in %s/settings.md" % (k, os.path.relpath(runbook, repo)))
if bad:
    print("\n".join(bad))
    print("FAIL: %d undocumented" % len(bad))
    sys.exit(1)
print("ok: %d options of --help (%d exempt) and %d config.json keys are in the runbook" % (len(flags), len(ALLOW), len(keys)))
