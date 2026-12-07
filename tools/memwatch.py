#!/usr/bin/env python3
"""MemAvailable watchdog for model runs.

CLI (beside a named scope):  python3 -I tools/memwatch.py UNIT.scope LOG [--min-gib 3] [--container NAME]
  Samples MemAvailable (/proc/meminfo) every 0.5 s. Below --min-gib in two samples in a row it kills the systemd user scope
  (`systemctl --user kill --signal=SIGKILL UNIT`, then `stop`; `podman kill NAME` for a container) and prints FIRED. SIGTERM or SIGINT
  ends it; it appends one JSON line to LOG: the first and the lowest MemAvailable, samples, seconds, fired.
  Start the scope with: systemd-run --user --scope --unit=NAME -p MemoryMax=16G -p MemorySwapMax=0 ...  (UNIT = NAME.scope).
Module (tools/bench.py, tools/regress.py): Watch(kill, min_gib) samples in a thread and calls kill() once; stop() returns the record.
Why: the GPU memory of some backends (a llama.cpp GPU backend) is outside the process RSS and the cgroup cap, and a run that eats all
MemAvailable stalls the desktop (docs/runbook/tests.md, results.md E3)."""
import json
import signal
import subprocess
import sys
import threading
import time

MIN_GIB = 3.0


def available_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1 << 20)
    raise SystemExit("memwatch: no MemAvailable")


class Watch:
    def __init__(self, kill, min_gib=MIN_GIB):
        self.kill, self.min_gib = kill, min_gib
        self.first = self.low = available_gib()
        self.n, self.fired, self.fired_at = 0, False, None
        self.t0 = time.time()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        low_run = 0
        while not self._stop.is_set():
            a = available_gib()
            self.n += 1
            self.low = min(self.low, a)
            low_run = low_run + 1 if a < self.min_gib else 0
            if low_run >= 2 and not self.fired:
                self.fired, self.fired_at = True, a
                print(f"memwatch: FIRED: MemAvailable {a:.2f} GiB < {self.min_gib} GiB", file=sys.stderr, flush=True)
                self.kill()
            self._stop.wait(0.5)

    def stop(self):
        self._stop.set()
        self._th.join()
        return {"min_gib_limit": self.min_gib, "avail_first_gib": round(self.first, 2), "avail_min_gib": round(self.low, 2), "samples": self.n,
                "seconds": round(time.time() - self.t0, 1), "fired": self.fired, "fired_at_gib": round(self.fired_at, 2) if self.fired else None}


def main():
    unit, log = sys.argv[1], sys.argv[2]
    min_gib = float(sys.argv[sys.argv.index("--min-gib") + 1]) if "--min-gib" in sys.argv else MIN_GIB
    container = sys.argv[sys.argv.index("--container") + 1] if "--container" in sys.argv else None

    def kill():
        subprocess.run(["systemctl", "--user", "kill", "--signal=SIGKILL", unit], capture_output=True)
        subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True)
        if container:
            subprocess.run(["podman", "kill", container], capture_output=True)

    # The handlers only append to a list: setting a threading.Event here deadlocks when the signal arrives while the main thread holds that event's lock.
    done = []
    signal.signal(signal.SIGTERM, lambda *_: done.append(1))
    signal.signal(signal.SIGINT, lambda *_: done.append(1))
    w = Watch(kill, min_gib)
    while not done and not w.fired:
        time.sleep(0.2)
    rec = w.stop()
    rec["unit"] = unit
    with open(log, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
