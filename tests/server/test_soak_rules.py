#!/usr/bin/env python3
"""The leak rule of tools/server_soak.py on made-up checkpoints. Usage: test_soak_rules.py <repo>"""
import importlib.util
import os
import sys

spec = importlib.util.spec_from_file_location("server_soak", os.path.join(sys.argv[1], "tools", "server_soak.py"))
soak = importlib.util.module_from_spec(spec)
spec.loader.exec_module(soak)


def points(*rows):
    return [{"t": 10 * i, "rss_kib": r, "fds": f, "threads": n} for i, (r, f, n) in enumerate(rows)]


MIB = 1024
failures = []


def expect(name, rows, words):
    got = soak.judge(points(*rows), 16)
    ok = (not got) if not words else all(any(w in g for g in got) for w in words)
    if not ok:
        failures.append("%s: %r" % (name, got))


flat = (50 * MIB, 7, 2)
expect("flat", [flat, flat, flat, flat], [])
expect("warm-up may grow", [(10 * MIB, 5, 1), flat, flat], [])
expect("within the bound", [flat, flat, (66 * MIB, 7, 2)], [])
expect("fewer descriptors", [flat, flat, (50 * MIB, 6, 2)], [])
expect("memory", [flat, flat, flat, (66 * MIB + 1, 7, 2)], ["rss"])
expect("memory, then back", [flat, flat, (90 * MIB, 7, 2), flat], ["rss"])
expect("descriptors", [flat, flat, (50 * MIB, 8, 2)], ["fds"])
expect("threads", [flat, flat, (50 * MIB, 7, 3)], ["threads"])
expect("too few checkpoints", [flat, flat], ["checkpoints"])
expect("none", [], ["checkpoints"])
for f in failures:
    print("FAIL", f)
print("10 cases, %d failures" % len(failures))
sys.exit(1 if failures else 0)
