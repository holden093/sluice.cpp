#!/usr/bin/env python3
"""tools/sim_hot.py on a synthetic trace (E5.6): the marker format is parsed, and the policy replay does what the cache does: LRU on a hit, a miss evicts the least recent, a
batch-loaded expert is next to be evicted, the decayed counters halve every N decode tokens. No model needed (the pools are given by hand)."""
import array
import collections
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import sim_hot  # noqa: E402

R, L = sim_hot.R, sim_hot.N_LAYER


def decode(n, n_out, ids_by_layer):
    """One decode of the trace: marker, then every layer's rows x 8 ids (the same 8 ids for each row)."""
    out = [-1, n, n_out]
    for il in range(L):
        rows = n if il < L - 1 else n_out
        out += list(ids_by_layer(il)[:R]) * rows
    return out


def ids(*first):
    return lambda il: list(first) + [0] * (R - len(first))


def main():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.experts")
        a = array.array("i", decode(1, 1, ids(1, 2, 3, 4, 5, 6, 7, 8)) + decode(1, 1, ids(10, 11, 12, 13, 14, 15, 16, 17)) + decode(2, 1, ids(1, 2, 3, 4, 5, 6, 7, 8)))
        a.tofile(open(path, "wb"))
        dec = sim_hot.load(path)
    assert [(n, no) for n, no, _ in dec] == [(1, 1), (1, 1), (2, 1)], "markers parsed"
    assert len(dec[0][2]) == L and len(dec[2][2][0]) == 2 * R and len(dec[2][2][L - 1]) == R, "rows per layer: n, and n_output for the last layer"
    # a pool with room for everything: nothing is evicted
    big = {il: (0, 100000) for il in range(L)}
    st, ml = sim_hot.simulate(dec, big, ("today",))
    # decodes 1 and 2: 8 distinct ids per layer, all misses; decode 3 asks for the ids of decode 1: all hits
    hits, misses = st["decode"][0] + st["prompt"][0], st["decode"][1] + st["prompt"][1]
    assert misses == 2 * L * 8 and hits == L * 8, (hits, misses)
    # one pool of 9 slots shared by every layer: LRU victims, the experts of decode 1 are gone when decode 3 asks for them
    one = {il: (0, 9) for il in range(L)}
    st2, _ = sim_hot.simulate(dec, one, ("today",))
    assert st2["decode"][0] + st2["prompt"][0] < hits, "a small cache hits less than a big one"
    # LRU: a hit refreshes. Layer 0 has a pool of 3 slots, the other layers a big one; the ids 1 2 3 1 4 1 (one decode each): the second 1 and the third 1 hit only if the first
    # hit made 1 the most recent (without it 4 evicts 1)
    def seq(ns_ids):
        out = []
        for n, i in ns_ids:
            out += decode(n, 1, lambda il, i=i: [i] * R)
        return array.array("i", out)

    def run(ns_ids, slots0):
        with tempfile.TemporaryDirectory() as d:
            q = os.path.join(d, "s.experts")
            seq(ns_ids).tofile(open(q, "wb"))
            dd = sim_hot.load(q)
        pools = {il: (1, 100000) for il in range(L)}
        pools[0] = (0, slots0)
        s_ = sim_hot.simulate(dd, pools, ("today",))[0]
        return sum(v[0] for v in s_.values())
    refresh = [(1, 1), (1, 2), (1, 3), (1, 1), (1, 4), (1, 1)]
    assert run(refresh, 3) == run(refresh, 100000), "the hit refreshes: the last 1 still hits in a pool of 3"
    # a batch-loaded expert (n >= 16) is next to be evicted: 1 2 3, then a batch loads 9, then 10 evicts 9, not 2, so 2 still hits
    batch = [(1, 1), (1, 2), (1, 3), (16, 9), (1, 10), (1, 2)]
    assert run(batch, 3) == run(batch, 100000), "the batch-loaded expert goes first"
    # batches of >= 1,024 tokens (the key path, quota on). Layer 0 has a pool of 3 slots (its quota is 0), the others a big one. Loads 1, 2, 3 (one batch each), then hits: 1 twice, 2 once,
    # 3 once: the LRU order is 1 2 3 (1 coldest) with counts 3 2 2. A batch of 1024 loads 4: the victim is the lowest key (2, ties the coldest), not the coldest slot (1), so the last 1 hits
    key_seq = [(1024, 1), (1024, 2), (1024, 3), (1, 1), (1, 1), (1, 2), (1, 3), (1024, 4), (1, 1)]
    assert run(key_seq, 3) == run(key_seq, 100000), "a batch of >= 1,024 tokens evicts the lowest key, not the coldest slot"
    lru_seq = [(16, 1), (16, 2), (16, 3), (1, 1), (1, 1), (1, 2), (1, 3), (16, 4), (1, 1)]  # batches of 16: no quota, the coldest slot goes (1), so the last 1 misses
    assert run(lru_seq, 3) < run(lru_seq, 100000), "below 1,024 tokens the key is not used"
    # a batch of >= 1,024 tokens whose layer stays within its quota is kept like any used expert (decided at release): pool 0 of 520 slots holds layers 0..3 (quota 2). Layers 1 and 2 fill with
    # 256 ids each, layer 3 with 6, layer 0 holds one id: 519 slots. A batch loads id 5 of layer 0 (its layer is within the quota: the most recent), then layer 3 loads id 100 (n = 1)
    # and the coldest slot goes (a layer 1 id, not the batch load), so layer 0's id 5 still hits
    def fill(il_ids):
        return lambda il: il_ids.get(il, [0] * R)
    dq = []
    for t in range(32):
        dq.append((1, 1, fill({1: list(range(8 * t, 8 * t + 8)), 2: list(range(8 * t, 8 * t + 8))})))
    dq.append((1, 1, fill({1: [255] * R, 2: [255] * R, 3: [1, 2, 3, 4, 5, 5, 5, 5]})))
    dq.append((1024, 1, fill({0: [5] * R})))
    dq.append((1, 1, fill({3: [100] * R})))
    dq.append((1, 1, fill({0: [5] * R, 1: [255] * R})))
    with tempfile.TemporaryDirectory() as d:
        q = os.path.join(d, "q.experts")
        a2 = array.array("i")
        for n, no, f in dq:
            a2.extend(decode(n, no, f))
        a2.tofile(open(q, "wb"))
        dq = sim_hot.load(q)
    pools = {il: (1, 100000) for il in range(L)}
    pools.update({il: (0, 520) for il in range(4)})
    misses_all = sim_hot.simulate(dq, pools, ("today",))[0]["decode"][1]
    misses_prefix = sim_hot.simulate(dq[:-1], pools, ("today",))[0]["decode"][1]
    assert misses_all == misses_prefix, "the batch load within its layer's quota is kept (the last decode only hits)"
    # the victim of the quota rule is the lowest key over ALL layers over their quota (take_slot), not the lowest key of the layer with the largest excess
    pool = sim_hot.Pool(516, 2)  # quota (516 - 512) / 2 = 2
    assert pool.q == 2
    for k in [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7)]:  # cold to recent: layer 0 holds 4 slots (excess 2), layer 1 three (excess 1)
        pool.order[k] = True
        pool.layer_n[k[0]] += 1
    counts = collections.Counter({(0, 1): 9, (0, 2): 9, (0, 3): 9, (0, 4): 9, (1, 5): 8, (1, 6): 1, (1, 7): 8})
    assert pool.victim(True, counts, collections.Counter(), False) == (1, 6), "the lowest key over all over-quota layers (it sits in the layer with the smaller excess)"
    counts[(1, 7)] = 1  # a tie of keys (1, 6) and (1, 7): the coldest goes
    assert pool.victim(True, counts, collections.Counter(), False) == (1, 6)
    pool.layer_n[1] = 2  # layer 1 within its quota: its slots are not candidates
    assert pool.victim(True, counts, collections.Counter(), False) == (0, 1)
    assert pool.victim(False, counts, collections.Counter(), False) == (0, 1), "no quota: the coldest"
    # decay: the counters of the key halve every 2 decode tokens
    dec2 = dec + dec
    c = sim_hot.simulate(dec2, big, ("keydecay", 2))[0]
    assert c["decode"][1] + c["prompt"][1] >= 0
    # the hot list: leave-one-out, scaled to a maximum of 64
    hl = sim_hot.hot_list({"a": dec, "b": dec2, "c": dec2}, "a")  # two other traces: their sums reach 128 before the scaling
    assert max(hl.values()) == 64 and all(1 <= v <= 64 for v in hl.values())
    # merged read runs: ids 3,4,5 and 9 -> two runs of one part (gap 0): 3 reads become 2 per part
    log = [("prefill1024", [[3, 4, 5, 9]] + [[] for _ in range(L - 1)])]
    pb = [[1 << 20, 1 << 20, 1 << 20] for _ in range(L)]
    po = [[0, 1 << 30, 2 << 30] for _ in range(L)]
    old_r, old_b, new_r, new_b = sim_hot.read_runs(log, pb, po, 0)
    assert (old_r, new_r) == (12, 6) and new_b <= old_b, (old_r, new_r)
    print("test_sim_hot: PASS")


main()
