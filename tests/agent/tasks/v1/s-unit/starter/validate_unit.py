#!/usr/bin/env python3
"""A small check of a unit file: python3 validate_unit.py FILE. It knows the Restart= values."""
import sys

RESTART = ["no", "on-success", "on-failure", "on-abnormal", "on-watchdog", "on-abort", "always"]
ok = True
for n, line in enumerate(open(sys.argv[1]), 1):
    if line.startswith("Restart=") and line.strip()[8:] not in RESTART:
        print("line %d: %s is not one of %s" % (n, line.strip(), ", ".join(RESTART)))
        ok = False
print("ok" if ok else "invalid")
sys.exit(0 if ok else 1)
