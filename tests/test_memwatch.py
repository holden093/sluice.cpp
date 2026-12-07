#!/usr/bin/env python3
"""tools/memwatch.py must end promptly after SIGTERM and write its record, also when the signal arrives while the main thread holds the lock of the event it waits on
(a handler that touches that lock again deadlocks: the hang that kept a run wrapper waiting for hours). No model, no systemd scope.

Usage: test_memwatch.py <repository> <scratch directory>
"""
import json
import os
import signal
import subprocess
import sys
import time

repo, work = sys.argv[1], sys.argv[2]
os.makedirs(work, exist_ok=True)
tool = os.path.join(repo, "tools", "memwatch.py")

# Delivers SIGTERM from inside the main thread's wait: for an Event, with its lock held (the worst moment); for a sleep, during it.
INJECT = r"""
import os, signal, sys, threading, time, runpy
real_wait, real_sleep, sent = threading.Event.wait, time.sleep, [False]
def wait(self, timeout=None):
    if threading.current_thread() is threading.main_thread() and timeout == 0.2 and not sent[0]:
        sent[0] = True
        with self._cond:
            os.kill(os.getpid(), signal.SIGTERM)
            real_sleep(0.05)
        return self.is_set()
    return real_wait(self, timeout)
def sleep(s):
    if threading.current_thread() is threading.main_thread() and s == 0.2 and not sent[0]:
        sent[0] = True
        os.kill(os.getpid(), signal.SIGTERM)
    real_sleep(s)
threading.Event.wait, time.sleep = wait, sleep
tool, log = sys.argv[1], sys.argv[2]
sys.argv = [tool, "none.scope", log, "--min-gib", "0"]
runpy.run_path(tool, run_name="__main__")
"""

failures = 0


def record_ok(log):
    try:
        return json.loads(open(log).read().splitlines()[-1])["unit"] == "none.scope"
    except (OSError, IndexError, KeyError, ValueError):
        return False


log = os.path.join(work, "inject.log")
if os.path.exists(log):
    os.remove(log)
try:
    r = subprocess.run([sys.executable, "-I", "-c", INJECT, tool, log], timeout=10)
    if r.returncode != 0 or not record_ok(log):
        print("FAIL: SIGTERM inside the wait: exit status %d, record %s" % (r.returncode, record_ok(log)))
        failures += 1
except subprocess.TimeoutExpired:
    print("FAIL: SIGTERM inside the wait: still running after 10 s")
    failures += 1

log = os.path.join(work, "plain.log")
if os.path.exists(log):
    os.remove(log)
p = subprocess.Popen([sys.executable, "-I", tool, "none.scope", log, "--min-gib", "0"])
time.sleep(1.0)
p.send_signal(signal.SIGTERM)
try:
    if p.wait(timeout=5) != 0 or not record_ok(log):
        print("FAIL: SIGTERM: exit status %d, record %s" % (p.returncode, record_ok(log)))
        failures += 1
except subprocess.TimeoutExpired:
    p.kill()
    p.wait()
    print("FAIL: SIGTERM: still running after 5 s")
    failures += 1

print("memwatch: %s" % ("%d FAILED" % failures if failures else "PASS"))
sys.exit(1 if failures else 0)
