#!/usr/bin/env python3
"""Per-step GPU time per generated token from ENGINE_GPU_PROFILE runs: the profile of a run with -n 129 minus that of -n 1 (same warm pass),
divided by 128. Usage: y5d_profile.py DIR REPS   (files p-{base,new}-n{1,129}-r{1..REPS}.err). The steps run one at a time, so the sum is above the unprofiled GPU time."""
import collections, re, statistics, sys

def prof(f):
    d, on = {}, False
    for l in open(f, errors="replace"):
        if l.startswith("gpu profile"):
            on = True
            continue
        if on:
            m = re.match(r"\s+(.+?)\s{2,}([\d.]+) s\s+[\d.]+%\s+(\d+) runs", l)
            if m:
                d[m.group(1)] = float(m.group(2))
            elif not l.startswith(" "):
                on = False
    return d

def main():
    E, reps = sys.argv[1], int(sys.argv[2])
    out = {}
    for w in ("base", "new"):
        per = collections.defaultdict(list)
        for r in range(1, reps + 1):
            a, b = prof("%s/p-%s-n1-r%d.err" % (E, w, r)), prof("%s/p-%s-n129-r%d.err" % (E, w, r))
            for k in b:
                per[k].append((b[k] - a.get(k, 0.0)) / 128 * 1e6)
        out[w] = per
    names = sorted(out["new"], key=lambda k: -statistics.median(out["base"].get(k, [0])))
    print("%-30s %10s %10s   (us per token, median of %d, min-max in brackets)" % ("step", "base", "new", reps))
    tb = tn = 0
    for k in names:
        b, n = statistics.median(out["base"][k]), statistics.median(out["new"][k])
        tb += b
        tn += n
        print("%-30s %10.0f %10.0f   [%.0f-%.0f] [%.0f-%.0f]" % (k, b, n, min(out["base"][k]), max(out["base"][k]), min(out["new"][k]), max(out["new"][k])))
    print("%-30s %10.0f %10.0f" % ("sum", tb, tn))

main()
