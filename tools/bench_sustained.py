#!/usr/bin/env python3
"""Sustained speed and temperature. Usage: bench_sustained.py <hours> <log> [engine flags]

Repeats generation on the code prompt with a short context, so attention cost stays
constant and any speed change comes from the machine. Appends one line per run.
"""
import os
import re
import subprocess
import sys
import time

hours, log = float(sys.argv[1]), sys.argv[2]
extra = sys.argv[3:]
MODEL = os.environ.get("MODEL", "models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")
ids = "build/bench/sustained.ids"
# a user's config file must not change what is measured: --no-config, and an empty XDG_CONFIG_HOME for an older binary
XDG_EMPTY = os.path.abspath("build/bench/xdg-empty")
os.makedirs(XDG_EMPTY, exist_ok=True)
ENV = dict(os.environ, XDG_CONFIG_HOME=XDG_EMPTY)
subprocess.run(["build/sluice", "--no-config", "-m", MODEL, "-f", "tests/data/bench/code.txt", "--dump-tokens", ids], check=True, env=ENV)


def temp():
    for z in sorted(os.listdir("/sys/class/thermal")):
        p = f"/sys/class/thermal/{z}"
        try:
            if open(f"{p}/type").read().strip() == "x86_pkg_temp":
                return int(open(f"{p}/temp").read()) // 1000
        except OSError:
            pass
    return 0


def full_psi():
    for line in open("/proc/pressure/memory"):
        if line.startswith("full"):
            return float(line.split()[1].split("=")[1])
    return 0.0


t0 = time.time()
with open(log, "a") as f:
    n = 0
    while time.time() - t0 < hours * 3600:
        n += 1
        cmd = ["build/sluice", "--no-config", "-m", MODEL, "--tokens", ids, "-n", "1000", "--temp", "0", "--ignore-eos", "-c", "2048", "--stats"] + extra
        p = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
        if p.returncode:
            f.write(f"run {n} FAILED rc={p.returncode}: {p.stderr[-300:]}\n")
            f.flush()
            continue
        tps = re.search(r"^generation\s+\d+ tokens in [\d.]+ s \(([\d.]+) tok/s", p.stderr, re.M).group(1)
        hit = re.search(r"^generation\s+hit rate ([\d.]+)%", p.stderr, re.M).group(1)
        rss = re.search(r"^peak rss\s+([\d.]+)", p.stderr, re.M).group(1)
        f.write(f"{(time.time() - t0) / 60:7.1f} min run {n:3d} gen {tps} tok/s hit {hit}% rss {rss} GiB temp {temp()} C load {os.getloadavg()[0]:.1f} psi_full {full_psi():.2f}\n")
        f.flush()
