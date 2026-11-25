"""The rss, vmlck and live rules of tools/soak.py as a function (tests/test_regress.py checks them with synthetic checkpoints, no model)."""
import re


def baseline_and_checked(checkpoints):
    """The first /reset cycle holds the one-time warm-up (the first long turns touch pages the short ones did not), so the baseline is the second checkpoint
    and the ones after it are checked. Needs three checkpoints; returns (None, [])  with fewer."""
    if len(checkpoints) < 3:
        return None, []
    return checkpoints[1], checkpoints[2:]


def check(checkpoints, bound_mib, governor, kv_kib_tok):
    """checkpoints: dicts with turn, rss, lck (KiB), live, hi. Returns the failure strings."""
    mib = lambda kib: kib / 1024.0
    base, later = baseline_and_checked(checkpoints)
    if base is None:
        return ["need three /reset checkpoints (the first is warm-up, the second the baseline): raise --turns or lower --reset-every"]
    fails = []
    bound = bound_mib * 1024
    if governor:
        # the governor moves whole 64 MiB cache pieces, so RSS and VmLck are compared net of the live imports (64 MiB each), one piece of slack
        gb = max(bound, 64 * 1024)
        net = lambda c, k: c[k] - c["live"] * 64 * 1024
        for c in later:
            for k, name in (("rss", "rss"), ("lck", "vmlck")):
                if net(c, k) > net(base, k) + gb:
                    fails.append("%s: net of live imports %.1f MiB at the /reset after turn %d, baseline %.1f MiB (+%.0f allowed)" % (name, mib(net(c, k)), c["turn"], mib(net(base, k)), gb / 1024))
        return fails
    for c in later:
        # KV pages are touched up to the highest context reached, so a later /reset may legitimately hold more than the baseline's
        extra = (c["hi"] - base["hi"]) * kv_kib_tok
        if c["rss"] > base["rss"] + bound + extra:
            fails.append("rss: %.1f MiB at the /reset after turn %d, baseline %.1f MiB (+%.1f allowed)" % (mib(c["rss"]), c["turn"], mib(base["rss"]), bound_mib))
        if c["lck"] > base["lck"] + bound:
            fails.append("vmlck: %.1f MiB at the /reset after turn %d, baseline %.1f MiB" % (mib(c["lck"]), c["turn"], mib(base["lck"])))
        if c["live"] != base["live"]:
            fails.append("live: %d imports at the /reset after turn %d, baseline %d" % (c["live"], c["turn"], base["live"]))
    return fails
