#!/usr/bin/env python3
"""Model-free check of tools/regress.py verdict() and tools/memwatch.py (synthetic numbers). Run: python3 -I tests/test_regress.py"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import memwatch  # noqa: E402
import regress  # noqa: E402


def m(med, lo=None, hi=None):
    return {"median": med, "min": lo if lo is not None else med, "max": hi if hi is not None else med}


cases = [
    ("gen", m(22.0, 21.9, 22.1), m(22.0, 21.9, 22.1), "PASS"),
    ("gen", m(22.0, 21.9, 22.1), m(22.0 * 0.97, 21.0, 22.0), "PASS"),
    ("gen", m(22.0 * 0.95, 21, 21), m(22.0), "WARN"),
    ("gen", m(22.0 * 0.93, 20.5, 20.5), m(22.0), "FAIL"),
    ("gen", m(22.0 * 0.93, 18, 23), m(22.0), "PASS"),  # the reps' own range is 23%: noise
    ("gen", m(22.0 * 0.975, 21.5, 21.5), m(22.0), "PASS"),  # -2.5%, floor 6%: between band/3 (2%) and band/2 (3%), still PASS
    ("gen", m(22.0 * 0.969, 21.3, 21.3), m(22.0), "WARN"),  # -3.1%: just beyond band/2
    ("prefill", m(650 * 0.88), m(650), "WARN"),
    ("prefill", m(650 * 0.80), m(650), "FAIL"),
    ("prefill", m(650 * 1.2), m(650), "PASS (faster)"),
]
bad = 0
for kind, cur, ref, want in cases:
    got = regress.verdict(kind, cur, ref)[0]
    if got != want:
        bad += 1
        print(f"BAD {kind} {cur} vs {ref}: {got}, want {want}")

# power limit: equal -> FAIL stays FAIL; different or changing -> WARN, which is not a FAIL (exit code 0)
ref_pl = (25, 30)
for readings, kind in (([(25, 30)] * 4, None), ([(25, 30), (24.5, 30)], None), ([(20, 30)] * 4, "differs"), ([(25, 30), (20, 30)], "changed"),
                       ([(25, 25)] * 4, "differs")):
    got, why = regress.power_check(ref_pl, readings)
    if got != kind:
        bad += 1
        print("BAD power_check", readings, got, why, "want", kind)
    word = regress.power_word("FAIL (loaded run: repeat)", why)
    want_fail = kind is None
    if word.startswith("FAIL") != want_fail or (not want_fail and not word.startswith("WARN (power limit")):
        bad += 1
        print("BAD power_word", kind, word)
# the readings come from the run records: a power limit that changed only during the run (the after readings) is seen
rows = [{"pl1_before_w": 25, "pl2_before_w": 30, "pl1_after_w": 25, "pl2_after_w": 30}, {"pl1_before_w": 25, "pl2_before_w": 30, "pl1_after_w": 20, "pl2_after_w": 30}]
readings = regress.pl_readings(rows)
if readings != [(25, 30), (25, 30), (25, 30), (20, 30)]:
    bad += 1
    print("BAD pl_readings", readings)
if regress.power_check((25, 30), readings)[0] != "changed":
    bad += 1
    print("BAD an after-run power change is not reported:", regress.power_check((25, 30), readings))
if regress.effective_pl({"pl1_msr_w": 35, "pl2_msr_w": 37, "pl1_mmio_w": 20, "pl2_mmio_w": 37}) != (20, 37):
    bad += 1
    print("BAD effective_pl is not the lower zone")

# a user's config file never reaches a measurement: the commands the tools build carry --no-config, and every run gets an empty XDG_CONFIG_HOME
import bench  # noqa: E402
import tempfile  # noqa: E402

with tempfile.TemporaryDirectory() as td:
    ids = os.path.join(td, "p.ids")
    open(ids, "w").write("1\n")
    bench.OUT = td
    open(os.path.join(td, "long.ids"), "w").write("1\n")  # ensure_ids finds it: no sluice is run
    cmds = [bench.engine_cmd(ids), bench.engine_cmd(ids, 128, 8192, 131072, 2048, ["--warm-tokens", 1442], True)] + [s[1] for s in regress.settings(None)]
    for c in cmds:
        if c[0] != bench.SLUICE or "--no-config" not in c:
            bad += 1
            print("BAD a built sluice command line has no --no-config:", c)
    env = bench.isolated_env()
    xdg = env.get("XDG_CONFIG_HOME", "")
    if not (os.path.isdir(xdg) and not os.listdir(xdg)):
        bad += 1
        print("BAD isolated_env is not an empty directory:", env)
    # a base binary (it may predate --no-config) gets the command without the flag, relying on the environment
    base_cmd = bench.with_binary("old/sluice", cmds[0])
    if base_cmd[0] != "old/sluice" or "--no-config" in base_cmd or base_cmd[1:] != [a for a in cmds[0][1:] if a != "--no-config"]:
        bad += 1
        print("BAD with_binary:", base_cmd)
# the launchers that are scripts (no importable builder) name it in their source
tools_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools")
for f in ("soak.py", "bench_sustained.py", "tools_reliability.py", "bench_cache.sh"):
    src = open(os.path.join(tools_dir, f)).read()
    if not re.search(r"\"--no-config\"|[\s]--no-config\s+-m", src) or "XDG_CONFIG_HOME" not in src:  # in an argv list or a command line, not only in a comment
        bad += 1
        print("BAD", f, "does not isolate the user's config (--no-config and XDG_CONFIG_HOME)")

# bench.run_one passes the empty XDG_CONFIG_HOME to the child: the only guard for a SLUICE_BASE binary that predates --no-config
class _FakeProc:
    pid = 1

    def __init__(self, cmd, **kw):
        seen.append(kw.get("env", {}))


seen = []
real_popen, real_wait4 = bench.subprocess.Popen, bench.os.wait4
with tempfile.TemporaryDirectory() as td:
    bench.OUT = td
    os.environ["BENCH_MEMWATCH"] = "0"
    bench.subprocess.Popen = _FakeProc
    bench.os.wait4 = lambda pid, opt: (pid, 0, type("RU", (), {"ru_maxrss": 1 << 20})())
    try:
        bench.run_one(["old/sluice", "-m", "x"])
    finally:
        bench.subprocess.Popen, bench.os.wait4 = real_popen, real_wait4
    xdg = seen[0].get("XDG_CONFIG_HOME", "") if seen else ""
    if not (xdg and os.path.isdir(xdg) and not os.listdir(xdg)):
        bad += 1
        print("BAD run_one does not pass an empty XDG_CONFIG_HOME to the child:", xdg)

# tools/sycl/sweep_cell.py (run by sweep_power.sh as `sudo -u USER -H`, which keeps HOME): the command carries --no-config, the child gets an empty XDG_CONFIG_HOME
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("sweep_cell", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "sycl", "sweep_cell.py"))
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)
cmd = sc.engine_args("build/sluice", False, "x.ids", 1, 1, [], ["--cache-mib", "8192"], 0, [])
if "--no-config" not in cmd or cmd[0] != "build/sluice":
    bad += 1
    print("BAD sweep_cell command has no --no-config:", cmd)
if "--no-config" in sc.engine_args("old/sluice", True, "x.ids", 1, 1, [], [], 0, []):
    bad += 1
    print("BAD sweep_cell passes --no-config to an explicit --bin binary (it may predate the option)")
with tempfile.TemporaryDirectory() as td:
    env = sc.child_env(td)
    xdg = env.get("XDG_CONFIG_HOME", "")
    if not (os.path.isdir(xdg) and not os.listdir(xdg)):
        bad += 1
        print("BAD sweep_cell child env has no empty XDG_CONFIG_HOME:", xdg)
if not re.search(r"Popen\(args, [^\n]*env=child_env\(", open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "sycl", "sweep_cell.py")).read()):
    bad += 1
    print("BAD sweep_cell starts sluice without env=child_env(...)")
# the other tools/sycl launchers (they run old and new binaries): the python ones are run with a fake subprocess.run and the command and environment they pass are checked;
# the shell ones (no importable builder) name the isolation in their source
sycl_dir = os.path.join(tools_dir, "sycl")
for f in ("y5a_ab.sh", "y5f_profile_runs.sh"):
    src = open(os.path.join(sycl_dir, f)).read()
    if not re.search(r"XDG_CONFIG_HOME[=\"': ]+\"?/nonexistent-sluice-config", src):
        bad += 1
        print("BAD", f, "does not set XDG_CONFIG_HOME for the sluice child")


def load_sycl(name):
    sp = importlib.util.spec_from_file_location(name, os.path.join(sycl_dir, name + ".py"))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def capture(mod, fn, *a):
    """Calls fn(*a) with mod.subprocess.run/Popen faked; returns the (args, env) of the first sluice start, or None when none was made."""
    got = []

    class FakeRun:
        returncode = 0
        pid = 1
        stdout = stderr = b""

        def __init__(self, args, **kw):
            got.append((list(args), kw.get("env")))

        def wait(self, *x, **k):
            return 0

        def poll(self):
            return 0

    real_run, real_popen = mod.subprocess.run, mod.subprocess.Popen
    mod.subprocess.run = lambda args, **kw: FakeRun(args, **kw)
    mod.subprocess.Popen = FakeRun
    try:
        with tempfile.TemporaryDirectory() as d:
            try:
                fn(d, *a)
            except Exception:  # the launcher goes on to read files the fake run did not write: only the first start matters
                pass
    finally:
        mod.subprocess.run, mod.subprocess.Popen = real_run, real_popen
    return got[0] if got else None


def check_launch(name, got, new_flag):
    global bad
    if got is None:
        bad += 1
        print("BAD", name, "started no sluice under the fake subprocess")
        return
    args, env = got
    if not env or env.get("XDG_CONFIG_HOME") != "/nonexistent-sluice-config":
        bad += 1
        print("BAD", name, "does not pass XDG_CONFIG_HOME=/nonexistent-sluice-config to the child:", (env or {}).get("XDG_CONFIG_HOME"))
    if new_flag is not None and ("--no-config" in args) != new_flag:
        bad += 1
        print("BAD", name, "--no-config in the command is", "--no-config" in args, "want", new_flag)


m_cmp = load_sycl("y5e_cmp")
check_launch("y5e_cmp.run", capture(m_cmp, lambda d: m_cmp.run("old/sluice", d, "code", 1)), None)
m_ctx = load_sycl("y5e_ctx")
check_launch("y5e_ctx.run", capture(m_ctx, lambda d: m_ctx.run("old/sluice", d, 240, 1)), None)
for name, cell in (("y5d_paired", "long"), ("y5e_paired", "code"), ("y5f_paired", "code")):
    mod = load_sycl(name)
    cell = next(iter(mod.CELLS))
    for which in ("new", "base"):
        if name == "y5d_paired":
            fn = lambda d, w=which: mod.one(d, cell, w, "t", False)
        else:
            mode = next(iter(mod.MODES))
            fn = lambda d, w=which: mod.one(d, cell, mode, 0, w, "t", False)
        check_launch("%s.one(%s)" % (name, which), capture(mod, fn), which == "new")
# y5a_ab.py builds its command inside a long main(): its source must name both the empty directory and the child's env
src = open(os.path.join(sycl_dir, "y5a_ab.py")).read()
if not re.search(r"env=\{\*\*env0, \"XDG_CONFIG_HOME\": \"/nonexistent-sluice-config\"", src):
    bad += 1
    print("BAD y5a_ab.py does not pass XDG_CONFIG_HOME to the sluice child")

# tools/soak_rules.py (the rss/vmlck/live rules of tools/soak.py): the first /reset cycle is the one-time warm-up, the baseline is the second checkpoint
import soak_rules  # noqa: E402

MIB = 1024


def cp(turn, rss, lck=8000, live=161, hi=1000):
    return {"turn": turn, "rss": rss * MIB, "lck": lck * MIB, "live": live, "hi": hi}


# the E4b soak: 8499 MiB at the first reset, then a flat 8902/8903 after the warm-up step: passes
if soak_rules.check([cp(5, 8499), cp(10, 8902), cp(15, 8903)], 16, False, 0):
    bad += 1
    print("BAD a one-time warm-up step in the first cycle fails the rss rule:", soak_rules.check([cp(5, 8499), cp(10, 8902), cp(15, 8903)], 16, False, 0))
# growth after the baseline still fails (rss, vmlck, live), and so does a session with fewer than three checkpoints
for name, cps, want in (("rss growth", [cp(5, 8499), cp(10, 8902), cp(15, 8902 + 17)], "rss:"), ("vmlck growth", [cp(5, 8499), cp(10, 8902), cp(15, 8902, lck=8100)], "vmlck:"),
                        ("live change", [cp(5, 8499), cp(10, 8902), cp(15, 8902, live=160)], "live:"), ("two checkpoints", [cp(5, 8499), cp(10, 9500)], "need three"),
                        ("steady growth", [cp(5, 8499), cp(10, 8600), cp(15, 8700), cp(20, 8800)], "rss:")):
    f = soak_rules.check(cps, 16, False, 0)
    if not any(x.startswith(want) for x in f):
        bad += 1
        print("BAD soak rule", name, "did not fail with", want, ":", f)
# KV pages of a higher context reached since the baseline are allowed; the governor compares net of the live pieces
if soak_rules.check([cp(5, 8499), cp(10, 8902, hi=1000), cp(15, 8902 + 100, hi=2000)], 16, False, 0.1 * 1024):
    bad += 1
    print("BAD the KV allowance is not applied")
if soak_rules.check([cp(5, 8499, live=100), cp(10, 8902, live=100), cp(15, 8902 + 64, live=101)], 16, True, 0):
    bad += 1
    print("BAD the governor's net comparison fails a grow of one piece")

# memwatch: a limit above any MemAvailable fires and calls kill() once; a limit of 0 never fires
hits = []
w = memwatch.Watch(lambda: hits.append(1), 1e6)
time.sleep(1.6)
r = w.stop()
if not (r["fired"] and len(hits) == 1):
    bad += 1
    print("BAD memwatch did not fire once:", r, hits)
w = memwatch.Watch(lambda: hits.append(2), 0.0)
time.sleep(1.1)
r = w.stop()
if r["fired"] or r["samples"] < 2:
    bad += 1
    print("BAD memwatch fired or did not sample at limit 0:", r)
print("regress/memwatch checks:", "FAILED" if bad else "ok")
sys.exit(1 if bad else 0)
