#!/usr/bin/env python3
"""Phase 9 measurements under the plan's rules: settings alternate round by round, and each
run records load, package temperature, GPU clock and battery.

Usage: python3 -I tools/igpu_bench.py <experiment> [rounds]
  verify                  GPU against CPU and the engine, on each export
  mem                     host-pointer import against Vulkan allocations, GPU alone
  alone                   the scan alone: CPU, GPU, GPU with idle gaps, per context
  batch                   the scan in prompt batches, alone: CPU and GPU, per context
  concurrent              engine alone, engine with GPU loop, engine with paced GPU loop
  paired                  engine alone and with a paced GPU loop, 32K, for more rounds
  prefill                 engine on the long prompt, alone and with a batched GPU loop
  prefill_paced           engine on the long prompt, alone and with a paced batched GPU loop
  gpu_only                engine alone against the whole token on the GPU, per context
  gpu_only_cool           gpu_only at 8K and 32K, each run after a cool-down
  gpu_only_sustained [m]  the GPU-only token loop at 32K, with temperature and clock
  sustained [minutes]     engine and paced GPU loop together, for the sustained check
  sustained_full [min]    the same with the GPU loop never idle

Raw output goes to build/igpu/<experiment>.jsonl.
"""
import json
import os
import statistics
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

OUT = "build/igpu"
TOOL = "build/igpu_attn"
KV, REC = f"{OUT}/fill32k.kv", f"{OUT}/fill32k.rec"
CONTEXTS = (8192, 32768, 131072)
FREQ = "/sys/class/drm/card1/device/tile0/gt0/freq0"


def gpu_freq():
    try:
        return int(open(f"{FREQ}/act_freq").read())
    except OSError:
        return -1


def throttle():
    try:
        return open(f"{FREQ}/throttle/reasons").read().strip()
    except OSError:
        return "?"


def state():
    return {"load": os.getloadavg()[0], "temp": bench.package_temp(), "battery": bench.battery(), "gpu_mhz": gpu_freq(),
            "power_w": power(), "status": status(), "throttle": throttle()}


def power():
    try:
        return int(open("/sys/class/power_supply/BAT0/power_now").read()) / 1e6
    except OSError:
        return -1


def status():
    try:
        return open("/sys/class/power_supply/BAT0/status").read().strip()
    except OSError:
        return "?"


def log(name, row):
    with open(f"{OUT}/{name}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    brief = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items() if k not in ("ticks", "cmd")}
    print(brief, file=sys.stderr, flush=True)


def tool_cmd(backend, cells, seconds, batch=1, gap=0, mem="import"):
    return [TOOL, "--bench", backend, "--kv", KV, "--rec", REC, "--cells", str(cells), "--seconds", str(seconds),
            "--batch", str(batch), "--gap-us", str(gap), "--mem", mem, "--report-sec", "2"]


def parse_kv(line):
    return {k: float(v) for k, v in (p.split("=") for p in line.split()[1:] if "=" in p and p.split("=")[1].replace(".", "").isdigit())}


def run_tool(cmd):
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if out.returncode:
        raise SystemExit(f"failed: {' '.join(cmd)}\n{out.stdout[-2000:]}")
    res = [line for line in out.stdout.splitlines() if line.startswith("RESULT")]
    return parse_kv(res[-1])


class Loop:
    """The tool running in the background, with its report times kept."""

    def __init__(self, cmd):
        self.ticks = []
        self.ready = threading.Event()
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.t = threading.Thread(target=self._read)
        self.t.start()

    def _read(self):
        for line in self.p.stdout:
            if line.startswith("TICK"):
                self.ticks.append((time.time(), parse_kv(line)["median_ms"]))
                self.ready.set()

    def stop(self):
        self.p.terminate()
        self.p.wait()
        self.t.join()

    def wait_ready(self):
        if not self.ready.wait(240):
            raise SystemExit("GPU loop did not start")

    def median_since(self, t0):
        vals = [v for t, v in self.ticks if t >= t0]
        return statistics.median(vals) if vals else None


def engine_gen(cells, n=60):
    return bench.engine_cmd("code", n, 8192, cells + 512, 512, ["--mem-target-gib", 16, "--warm-tokens", 200, "--bench-fill-context", cells], True)


def med_range(vals):
    return f"{statistics.median(vals):.2f} ({min(vals):.2f}-{max(vals):.2f})"


def table(rows, key, fields):
    print(f"| {key} | Load | Temp C | GPU MHz | " + " | ".join(fields) + " |")
    print("|---|---|---|---|" + "---|" * len(fields))
    labels = []
    for r in rows:
        if r["label"] not in labels:
            labels.append(r["label"])
    for label in labels:
        sel = [r for r in rows if r["label"] == label]
        cells = [med_range([r[f] for r in sel if r.get(f) is not None]) if any(r.get(f) is not None for r in sel) else "n/a" for f in fields]
        print(f"| {label} | {statistics.median(r['load'] for r in sel):.1f} | {statistics.median(r['temp'] for r in sel):.0f} | {statistics.median(r['gpu_mhz'] for r in sel):.0f} | " + " | ".join(cells) + " |")


def cool_down(limit=70.0, longest=180):
    """Waits until the package is below limit C, at most `longest` seconds. Returns the wait."""
    t0 = time.time()
    while bench.package_temp() >= limit and time.time() - t0 < longest:
        time.sleep(5)
    return time.time() - t0


def alternate(name, settings, rounds, fields, key="Setting", cool=False):
    rows = []
    for rep in range(rounds):
        for label, fn in settings:
            waited = cool_down() if cool else 0.0
            s = state()
            s["cool_wait_s"] = waited
            r = fn()
            r.update(s, label=label, rep=rep)
            rows.append(r)
            log(name, r)
    table(rows, key, fields)


def timed_tool(backend, cells, seconds=20, batch=1, gap=0, mem="import"):
    def go():
        r = run_tool(tool_cmd(backend, cells, seconds, batch, gap, mem))
        return {"ms": r["median_ms_per_token"], "min": r["min"], "max": r["max"], "samples": r["samples"]}
    return go


def exp_verify(_):
    for rec in ("real8k", "fill32k"):
        for mem in ("import", "cached", "wc"):
            cmd = [TOOL, "--verify", "--kv", f"{OUT}/{rec}.kv", "--rec", f"{OUT}/{rec}.rec", "--mem", mem]
            print("$ " + " ".join(cmd), flush=True)
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            print(r.stdout, f"rc={r.returncode}", flush=True)


def exp_mem(rounds):
    alternate("mem", [(m, timed_tool("gpu", 32768, mem=m)) for m in ("import", "cached", "wc")], rounds, ["ms", "min", "max"], "Memory")


def exp_alone(rounds):
    settings = []
    for c in CONTEXTS:
        settings += [(f"cpu {c}", timed_tool("cpu", c)), (f"gpu {c}", timed_tool("gpu", c)), (f"gpu paced {c}", timed_tool("gpu", c, gap=15000))]
    alternate("alone", settings, rounds, ["ms", "min", "max", "samples"])


def exp_batch(rounds):
    settings = []
    for c in CONTEXTS:
        settings += [(f"cpu {c}", timed_tool("cpu", c, batch=16, seconds=40)), (f"gpu {c}", timed_tool("gpu", c, batch=16, seconds=40))]
    alternate("batch", settings, rounds, ["ms", "min", "max", "samples"])


class Sampler:
    """GPU clock, package temperature and throttle reasons while a run is going."""

    def __init__(self):
        self.freq, self.temp, self.reasons = [], [], set()
        self.done = threading.Event()
        self.t = threading.Thread(target=self._run)
        self.t.start()

    def _run(self):
        while not self.done.wait(2):
            self.freq.append(gpu_freq())
            self.temp.append(bench.package_temp())
            self.reasons.add(throttle())

    def stop(self):
        self.done.set()
        self.t.join()
        return {"run_gpu_mhz": statistics.median(self.freq) if self.freq else None, "run_temp_max": max(self.temp) if self.temp else None,
                "run_throttle": sorted(self.reasons)}


def engine_with(cmd, gpu_cmd):
    def go():
        loop = None
        if gpu_cmd:
            loop = Loop(gpu_cmd)
            loop.wait_ready()
        t0 = time.time()
        sampler = Sampler()
        try:
            r, _, wall = bench.run_one(cmd)
        finally:
            if loop:
                loop.stop()
            sampled = sampler.stop()
        out = {k: r.get(k) for k in ("gen_tps", "prompt_tps", "gen_hit", "rss")}
        out["scan_ms"] = r.get("gms:(attn scan)")
        out["attention_ms"] = r.get("gms:attention")
        out["p_attention_s"] = r.get("p:attention")
        out["p_scan_s"] = r.get("p:(attn scan)")
        out["prompt_s"] = r.get("prompt_s")
        out["wall"] = wall
        out.update(sampled)
        if loop:
            # Only the generation phase, at the end of the run. Prompt runs use the whole run.
            gen_s = r.get("gen_toks", 0) / r["gen_tps"] if r.get("gen_tps") else 0
            start = time.time() - gen_s if gen_s > 4 else t0
            out["gpu_ms"] = loop.median_since(start)
        return out
    return go


GPU_LONG = 100000


def exp_concurrent(rounds):
    settings = []
    for c in CONTEXTS:
        cmd = engine_gen(c)
        settings += [(f"engine {c}", engine_with(cmd, None)),
                     (f"engine + gpu {c}", engine_with(cmd, tool_cmd("gpu", c, GPU_LONG))),
                     (f"engine + paced gpu {c}", engine_with(cmd, tool_cmd("gpu", c, GPU_LONG, gap=15000)))]
    alternate("concurrent", settings, rounds, ["gen_tps", "scan_ms", "attention_ms", "gpu_ms", "gen_hit", "run_gpu_mhz", "run_temp_max"])


def exp_paired(rounds):
    # 32K only, more rounds. The 9 ms gap is the measured non-scan time per attention layer.
    cmd = engine_gen(32768)
    alternate("paired", [("engine 32768", engine_with(cmd, None)), ("engine + paced gpu 32768", engine_with(cmd, tool_cmd("gpu", 32768, GPU_LONG, gap=9000)))],
              rounds, ["gen_tps", "scan_ms", "attention_ms", "gpu_ms", "gen_hit", "run_temp_max"])


def exp_prefill(rounds):
    cmd = bench.engine_cmd("long", 1, 8192, 4096, 512, ["--warm-tokens", 1314], True)
    settings = [("prefill", engine_with(cmd, None))]
    for c in CONTEXTS:
        settings.append((f"prefill + gpu batches {c}", engine_with(cmd, tool_cmd("gpu", c, GPU_LONG, batch=16))))
    alternate("prefill", settings, rounds, ["prompt_tps", "p_scan_s", "p_attention_s", "prompt_s", "gpu_ms", "run_gpu_mhz", "run_temp_max"])


def exp_prefill_paced(rounds):
    # A fill to 32K averages 16K cells. The 34 ms gap is the non-scan time per layer for 16 tokens.
    cmd = bench.engine_cmd("long", 1, 8192, 4096, 512, ["--warm-tokens", 1314], True)
    alternate("prefill_paced", [("prefill", engine_with(cmd, None)),
                                ("prefill + paced gpu 16384", engine_with(cmd, tool_cmd("gpu", 16384, GPU_LONG, batch=16, gap=34000)))],
              rounds, ["prompt_tps", "p_scan_s", "p_attention_s", "prompt_s", "gpu_ms", "run_gpu_mhz", "run_temp_max"])


def exp_sustained(minutes):
    sustained(minutes, 9000, "sustained_paced")


def exp_sustained_full(minutes):
    sustained(minutes, 0, "sustained_full")


def sustained(minutes, gap, name):
    # Both sides run the whole time: the engine in repeated generation runs at 32K cells.
    if status() != "Charging" and power() < 5:
        print(f"warning: battery {bench.battery()}%, {status()}, {power():.1f} W", file=sys.stderr)
    end = time.time() + minutes * 60
    cells = 32768
    loop = Loop(tool_cmd("gpu", cells, minutes * 60 + 600, gap=gap))
    loop.wait_ready()
    t0 = time.time()
    try:
        while time.time() < end:
            if bench.battery() < 5 and status() != "Charging":
                print("stopping: battery low", file=sys.stderr)
                break
            s = state()
            r, _, wall = bench.run_one(engine_gen(cells, 300))
            gen_s = r["gen_toks"] / r["gen_tps"]
            row = {"t_min": (time.time() - t0) / 60, "gen_tps": r["gen_tps"], "scan_ms": r.get("gms:(attn scan)"), "gen_hit": r.get("gen_hit"),
                   "gpu_ms": loop.median_since(time.time() - gen_s), "wall": wall, "temp_end": bench.package_temp(), "gpu_mhz_end": gpu_freq(), **s, "label": name}
            log(name, row)
    finally:
        loop.stop()
    with open(f"{OUT}/{name}_ticks.json", "w") as f:
        json.dump([[t - t0, v] for t, v in loop.ticks], f)


GPU_TOOL = "build/igpu_gpu"
MISS_EVERY = 5  # 8 misses per token


def gpu_only_cmd(mode, cells, seconds, report=0):
    cmd = [GPU_TOOL, "--model", bench.MODEL, "--bench", mode, "--cells", str(cells), "--seconds", str(seconds), "--miss-every", str(MISS_EVERY)]
    return cmd + (["--report-sec", str(report)] if report else [])


def gpu_only_run(mode, cells, seconds=20):
    def go():
        sampler = Sampler()
        try:
            out = subprocess.run(gpu_only_cmd(mode, cells, seconds), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        finally:
            sampled = sampler.stop()
        if out.returncode:
            raise SystemExit(f"failed: {mode} {cells}\n{out.stdout[-2000:]}")
        r = parse_kv([line for line in out.stdout.splitlines() if line.startswith("RESULT")][-1])
        return {"ms": r["median_ms_per_token"], "tok_s": r["tok_s"], "min": r["min"], "max": r["max"], "misses": r["misses_per_token"], **sampled}
    return go


def engine_gen_run(cells):
    def go():
        sampler = Sampler()
        try:
            r, _, wall = bench.run_one(bench.engine_cmd("code", 60, 8192, cells + 512, 512, ["--warm-tokens", 200, "--bench-fill-context", cells], True))
        finally:
            sampled = sampler.stop()
        return {"tok_s": r["gen_tps"], "ms": 1000 / r["gen_tps"], "gen_hit": r.get("gen_hit"), "io_ms": r.get("gms:io"), "sampling_ms": r.get("gms:sampling"),
                "scan_ms": r.get("gms:(attn scan)"), "wall": wall, **sampled}
    return go


def exp_gpu_only(rounds):
    # Engine on the CPU against the whole token on the GPU, with the CPU idle. Same cache size.
    settings = []
    for c in CONTEXTS:
        settings += [(f"engine {c}", engine_gen_run(c)), (f"gpu none {c}", gpu_only_run("none", c)),
                     (f"gpu handoff {c}", gpu_only_run("handoff", c)), (f"gpu miss {c}", gpu_only_run("miss", c))]
    alternate("gpu_only", settings, rounds, ["tok_s", "ms", "gen_hit", "io_ms", "sampling_ms", "misses", "run_gpu_mhz", "run_temp_max"])


def exp_gpu_only_cool(rounds):
    # As gpu_only at 8K and 32K, each run starting below 70 C where possible.
    settings = []
    for c in (8192, 32768):
        settings += [(f"engine {c}", engine_gen_run(c)), (f"gpu handoff {c}", gpu_only_run("handoff", c)), (f"gpu miss {c}", gpu_only_run("miss", c))]
    alternate("gpu_only_cool", settings, rounds, ["tok_s", "ms", "gen_hit", "io_ms", "misses", "run_temp_max", "temp", "load", "cool_wait_s"], cool=True)


def exp_gpu_only_sustained(minutes):
    s = state()
    sampler = Sampler()
    out = subprocess.run(gpu_only_cmd("handoff", 32768, minutes * 60, report=30), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    sampled = sampler.stop()
    with open(f"{OUT}/gpu_only_sustained.out", "w") as f:
        f.write(out.stdout)
    ticks = [parse_kv(line) for line in out.stdout.splitlines() if line.startswith("TICK")]
    log("gpu_only_sustained", {"rc": out.returncode, "ticks": [[t["elapsed"], t["median_ms"]] for t in ticks], **s, **sampled, "label": "sustained",
                               "temp_series": sampler.temp, "freq_series": sampler.freq})


if __name__ == "__main__":
    fn = globals().get("exp_" + sys.argv[1]) if len(sys.argv) > 1 else None
    if not fn:
        raise SystemExit(__doc__)
    fn(int(sys.argv[2]) if len(sys.argv) > 2 else (15 if "sustained" in sys.argv[1] else 3))
