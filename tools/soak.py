#!/usr/bin/env python3
"""Soak test of a piped `sluice -i` session: many turns, leak and drift checks (docs/dev/tools.md, docs/runbook.md section 13).

  tools/soak.py --sluice build/sluice --model M.gguf --csv out.csv --turns 500 --reset-every 50 [--memhog 6] -- [sluice flags]

One session, short / ~1.3K-token / thinking turns, /reset every K turns, /preset and /stats now and then, a /think toggle around the thinking
turns. After every turn it samples /proc/<pid>/status (VmRSS, VmLck, VmHWM) and the import counters that SLUICE_TEST_MEM_TRACE=1 makes
sluice print ("mem N: imports total T live L"; 0 and 0 on a CPU-only build) into the CSV. Flags after -- go to sluice (e.g. --draft-max 0,
--mem-target-gib 20, --cpu).

Rules (exit 1 when one fails; the first /reset is the baseline, every later /reset is checked against it):
  rss      VmRSS at each later /reset <= baseline + --rss-bound-mib (default 16) + the KV pages of any higher context reached since the baseline
  vmlck    VmLck at each later /reset <= baseline + --rss-bound-mib
  live     imports live at each later /reset == the baseline (without the governor). With the governor (--mem-target-gib) a shrink and a
           grow move whole 64 MiB cache pieces, so live only has to stay within 1..total, and the rss and vmlck rules compare the
           values net of live*64 MiB (bound: one piece, 64 MiB)
  total    imports total constant from turn 2 on (the fixed cache makes all its pieces at load, so nothing imports during a turn);
           with the governor it may grow, only by a grow's re-imports: it is reported, not failed
  tps      per turn type and 2,048-token context band (6 turns at least), the mean tok/s of the last 10% of turns >= (1 - --tps-band) of the first 10%'s (default band 0.25);
           not checked with --memhog (pressure changes the speed on purpose)
  exit     sluice exits 0 on /quit, no turn times out
"""
import argparse, csv, os, re, select, signal, subprocess, sys, time

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog="flags after -- go to sluice")
ap.add_argument("--sluice", default="build/sluice")
ap.add_argument("--model", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--turns", type=int, default=100)
ap.add_argument("--reset-every", type=int, default=50)
ap.add_argument("--preset-every", type=int, default=40, help="a /preset command (coder, planner, chat in turn) every N turns, 0 = never")
ap.add_argument("--context", type=int, default=16384)
ap.add_argument("--max-tokens", type=int, default=128)
ap.add_argument("--rss-bound-mib", type=float, default=16)
ap.add_argument("--tps-band", type=float, default=0.25)
ap.add_argument("--turn-timeout", type=int, default=600)
ap.add_argument("--memhog", type=float, default=0, metavar="FLOOR_GIB", help="run tools/memhog.py FLOOR_GIB 120 in a loop alongside (pushes the governor)")
ap.add_argument("--memhog-hold", type=float, default=120)
ap.add_argument("sluice_args", nargs="*")
args = ap.parse_args()

SHORT = "Name a color, then describe it in about 40 words."
THINK = "What is 17 times 23? Think briefly."
SENT = "Item %d of the ledger records that crate %d of dried figs was weighed, sealed with wax and moved to the north shed before the rain came. "


def long_prompt(i):
    body = "".join(SENT % (i * 100 + k, k) for k in range(38))
    return "Turn %d. Read this ledger and write about 60 words on what was moved. %s" % (i, body)


def turn_type(i):
    if i % 10 == 0: return "long"
    if i % 7 == 3: return "think"
    return "short"


class Proc:
    def __init__(self, argv, env):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, bufsize=0)
        self.out = b""
        self.err = b""
        self.logs = (open(args.csv + ".stdout", "wb"), open(args.csv + ".stderr", "wb")) # written as it arrives, a hang leaves them

    def pump(self, timeout=.2):
        r, _, _ = select.select([self.p.stdout, self.p.stderr], [], [], timeout)
        for f in r:
            d = os.read(f.fileno(), 65536)
            if not d: return False # end of the stream
            log = self.logs[0 if f is self.p.stdout else 1]
            log.write(d)
            log.flush()
            if f is self.p.stdout: self.out += d
            else: self.err += d
        return bool(r)

    def wait(self, needle, stream, start, timeout):
        end = time.time() + timeout
        while time.time() < end:
            buf = self.out if stream == "out" else self.err
            if needle in buf[start:]: return
            if self.p.poll() is not None and not self.pump(0): break
            self.pump()
        raise SystemExit("soak: timeout or exit waiting for %r (rc=%r); stderr tail=%r" % (needle, self.p.poll(), self.err[-1500:]))

    def send(self, line):
        self.p.stdin.write(line.encode() + b"\n")
        self.p.stdin.flush()

    def status(self):
        d = {}
        for line in open("/proc/%d/status" % self.p.pid):
            if line.startswith(("VmRSS:", "VmLck:", "VmHWM:")):
                k, v, _ = line.split()
                d[k.rstrip(":")] = int(v)
        return d


xdg_empty = os.path.abspath(args.csv + ".xdg-empty")  # a user's config file must not change what is measured (--no-config; the empty XDG_CONFIG_HOME also covers an older binary)
os.makedirs(xdg_empty, exist_ok=True)
env = dict(os.environ, SLUICE_TEST_MEM_TRACE="1", XDG_CONFIG_HOME=xdg_empty)
for k in ("SLUICE_TEST_INTERRUPT_AFTER", "SLUICE_TEST_INTERRUPT_PREFILL"): env.pop(k, None)
argv = [os.path.abspath(args.sluice), "--no-config", "-m", os.path.abspath(args.model), "-i", "-P", "chat", "--temp", "0", "--think", "off",
        "-n", str(args.max_tokens), "-c", str(args.context), "--stats"] + args.sluice_args
governor = "--mem-target-gib" in args.sluice_args
pr = Proc(argv, env)
hog = None
if args.memhog:
    # its own transient scope: started inside the caller's capped scope, memhog's GiBs would count against that cap and get the session OOM-killed
    hog_cmd = "while true; do systemd-run --user --scope -q python3 -I %s %g %g; done" % (os.path.join(os.path.dirname(os.path.abspath(__file__)), "memhog.py"), args.memhog, args.memhog_hold)
    hog = subprocess.Popen(["bash", "-c", hog_cmd], stdout=open(args.csv + ".memhog.log", "wb"), stderr=subprocess.STDOUT, preexec_fn=os.setsid)

rows, checkpoints, failures = [], [], []
t0 = time.time()
try:
    pr.wait(b"/help lists", "err", 0, 900)
    ctx_now = 0
    presets = ["coder", "planner", "chat"]
    n_preset = 0
    for i in range(1, args.turns + 1):
        typ = turn_type(i)
        reset = i > 1 and ((i - 1) % args.reset_every == 0 or (typ == "long" and ctx_now > args.context * 0.7))
        if reset:
            m = len(pr.out)
            pr.send("/reset")
            pr.wait(b"new conversation", "out", m, 120)
            time.sleep(.3)
            st = pr.status()
            checkpoints.append({"turn": i - 1, "rss": st["VmRSS"], "lck": st["VmLck"], "live": rows[-1]["imp_live"] if rows else 0,
                                "hi": max(r["ctx"] for r in rows) if rows else 0})
            ctx_now = 0
        if args.preset_every and i > 1 and (i - 1) % args.preset_every == 0:
            m = len(pr.out)
            pr.send("/preset " + presets[n_preset % 3])
            n_preset += 1
            pr.wait(b"for the next turns", "out", m, 60)
        if i % 25 == 0:
            m = len(pr.out)
            pr.send("/stats")
            pr.wait(b"session", "out", m, 60)
        if typ == "think":
            m = len(pr.out)
            pr.send("/think on")
            pr.wait(b"thinking on", "out", m, 60)
        text = {"short": SHORT, "long": long_prompt(i), "think": THINK}[typ]
        m = len(pr.err)
        pr.send(text)
        pr.wait(("mem %d:" % i).encode(), "err", m, args.turn_timeout)
        if typ == "think":
            m2 = len(pr.out)
            pr.send("/think off")
            pr.wait(b"thinking off", "out", m2, 60)
        tail = pr.err[m:].decode("utf-8", "replace")
        t = re.search(r"turn %d: prompt (\d+) tokens \(context (\d+) -> (\d+)\) in ([\d.]+) s, generated (\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\), stop (\w+), context now (\d+)/(\d+)" % i, tail)
        mm = re.search(r"mem %d: imports total (\d+) live (\d+)" % i, tail)
        if not t or not mm:
            raise SystemExit("soak: turn %d lines not found in %r" % (i, tail[-800:]))
        st = pr.status()
        ctx_now = int(t.group(9))
        rows.append(dict(turn=i, type=typ, t_s=round(time.time() - t0, 1), rss_kib=st["VmRSS"], vmlck_kib=st["VmLck"], vmhwm_kib=st["VmHWM"],
                         imp_total=int(mm.group(1)), imp_live=int(mm.group(2)), prompt_tok=int(t.group(1)), prefill_s=float(t.group(4)),
                         gen_tok=int(t.group(5)), gen_s=float(t.group(6)), gen_tps=float(t.group(7)), stop=t.group(8), ctx=ctx_now))
        if i % 10 == 0:
            print("turn %d/%d %s rss %d MiB lck %d MiB imports %s/%s %.1f tok/s" % (i, args.turns, typ, st["VmRSS"] >> 10, st["VmLck"] >> 10, mm.group(1), mm.group(2), float(t.group(7))), flush=True)
    pr.send("/quit")
    try:
        rc = pr.p.wait(timeout=120)
    except subprocess.TimeoutExpired:
        pr.p.kill()
        rc = None
    while pr.pump(.2): pass
finally:
    if hog:
        os.killpg(hog.pid, signal.SIGTERM)
        hog.wait()
    if pr.p.poll() is None: pr.p.kill()

with open(args.csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

if rc != 0: failures.append("exit: sluice returned %r" % rc)
mib = lambda kib: kib / 1024.0
if len(checkpoints) >= 2:
    base = checkpoints[0]
    bound = args.rss_bound_mib * 1024
    if governor:
        # the governor moves whole 64 MiB cache pieces, so RSS and VmLck are compared net of the live imports (64 MiB each), one piece of slack
        gb = max(bound, 64 * 1024)
        net = lambda c, k: c[k] - c["live"] * 64 * 1024
        for c in checkpoints[1:]:
            for k, name in (("rss", "rss"), ("lck", "vmlck")):
                if net(c, k) > net(base, k) + gb: failures.append("%s: net of live imports %.1f MiB at the /reset after turn %d, baseline %.1f MiB (+%.0f allowed)" % (name, mib(net(c, k)), c["turn"], mib(net(base, k)), gb / 1024))
        checkpoints_checked = []
    else: checkpoints_checked = checkpoints[1:]
    kvm = re.search(r"context ([\d,]+) tokens \(([\d.]+) GiB KV\)", pr.err.decode("utf-8", "replace"))
    kv_kib_tok = float(kvm.group(2)) * 1024 * 1024 / int(kvm.group(1).replace(",", "")) if kvm else 0
    for c in checkpoints_checked:
        # KV pages are touched up to the highest context reached, so a later /reset may legitimately hold more than the baseline's
        extra = (c["hi"] - base["hi"]) * kv_kib_tok
        if c["rss"] > base["rss"] + bound + extra: failures.append("rss: %.1f MiB at the /reset after turn %d, baseline %.1f MiB (+%.1f allowed)" % (mib(c["rss"]), c["turn"], mib(base["rss"]), args.rss_bound_mib))
        if c["lck"] > base["lck"] + bound: failures.append("vmlck: %.1f MiB at the /reset after turn %d, baseline %.1f MiB" % (mib(c["lck"]), c["turn"], mib(base["lck"])))
        if not governor and c["live"] != base["live"]: failures.append("live: %d imports at the /reset after turn %d, baseline %d" % (c["live"], c["turn"], base["live"]))
else:
    failures.append("no two /reset checkpoints: raise --turns or lower --reset-every")
if governor:
    bad = [r["turn"] for r in rows if r["imp_live"] > r["imp_total"] or r["imp_live"] < 1]
    if bad: failures.append("live: not within 1..total at turns %s" % bad[:5])
else:
    totals = {r["imp_total"] for r in rows[1:]}
    if len(totals) > 1: failures.append("total: imports total changed after turn 2: %s" % sorted(totals))
tps = {}
unchecked = []
# Compare like with like: the speed of a turn falls with its context (a long turn raises it by about 1.5K tokens), so a turn type is compared
# only within one 2,048-token band of the context after the turn (a /reset starts the bands again), first 10% of the band's turns against the last 10%.
for typ in ("short", "long", "think"):
    n_before = len(tps)
    for band in sorted({r["ctx"] // 2048 for r in rows}):
        sel = [r for r in rows if r["type"] == typ and r["ctx"] // 2048 == band and r["gen_tok"] >= 16 and r["gen_tps"] > 0]
        if len(sel) < 6: continue
        k = max(2, len(sel) // 10)
        first, last = sum(r["gen_tps"] for r in sel[:k]) / k, sum(r["gen_tps"] for r in sel[-k:]) / k
        tps[(typ, band * 2048)] = (first, last)
        if not args.memhog and last < first * (1 - args.tps_band): failures.append("tps: %s turns at context %d-%d: %.2f tok/s at the start, %.2f at the end (band %.0f%%)" % (typ, band * 2048, band * 2048 + 2047, first, last, args.tps_band * 100))
    if len(tps) == n_before: unchecked.append(typ)

a, z = rows[1] if len(rows) > 1 else rows[0], rows[-1]
print("\nsoak summary: %d turns in %.0f s, %d /reset checkpoints, rc %r" % (len(rows), time.time() - t0, len(checkpoints), rc))
print("  RSS    turn 2 %.1f MiB, end %.1f MiB, max growth over the first /reset %.1f MiB, peak (VmHWM) %.1f MiB" % (
    mib(a["rss_kib"]), mib(z["rss_kib"]), max([mib(c["rss"] - checkpoints[0]["rss"]) for c in checkpoints[1:]] or [0]), mib(z["vmhwm_kib"])))
print("  VmLck  turn 2 %.1f MiB, end %.1f MiB, max growth over the first /reset %.1f MiB" % (
    mib(a["vmlck_kib"]), mib(z["vmlck_kib"]), max([mib(c["lck"] - checkpoints[0]["lck"]) for c in checkpoints[1:]] or [0])))
print("  imports total/live: turn 2 %d/%d, end %d/%d" % (a["imp_total"], a["imp_live"], z["imp_total"], z["imp_live"]))
for (typ, lo), (f, l) in tps.items(): print("  tok/s %-5s context %5d-%5d: first 10%% %.2f, last 10%% %.2f" % (typ, lo, lo + 2047, f, l))
for typ in unchecked: print("  tok/s %s: not enough like-context turns (6 in one 2,048-token context band), drift NOT checked for this type" % typ)
print("  tok/s rule: %d of 3 turn types checked, %d not checked" % (3 - len(unchecked), len(unchecked)))
print("  load average at the end (other tenants of the machine move tok/s): %s" % open("/proc/loadavg").read().split()[:3])
if failures:
    print("FAILED:")
    for x in failures: print("  " + x)
    sys.exit(1)
print("PASS")
