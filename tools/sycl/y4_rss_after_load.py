#!/usr/bin/env python3
"""RSS of an engine process right after the model load (Y4 round 2): runs the engine and reads /proc/PID/status when the engine prints its
'gpu' line (gpu_create, the last step of the load), i.e. before the first prompt. Usage: y4_rss_after_load.py ENGINE ARGS..."""
import os, subprocess, sys
p = subprocess.Popen(sys.argv[1:], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, bufsize=1)
def status(pid):
    d = {}
    for l in open("/proc/%d/status" % pid):
        k, _, v = l.partition(":")
        if k in ("VmRSS", "VmLck", "VmSwap", "RssAnon", "RssFile"):
            d[k] = int(v.split()[0]) / 1024
    return d
seen = False
for line in p.stderr:
    if not seen and line.startswith("gpu "):
        s = status(p.pid)
        print("after load: " + "  ".join("%s %.0f MiB" % kv for kv in s.items()))
        seen = True
p.wait()
sys.exit(p.returncode)
