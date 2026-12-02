#!/usr/bin/env python3
"""Why the knapsack both-sides box had hit rate 0."""
import numpy as np
from scripts.run_mkp_transfer import load_cb

problems = load_cb("data/mkp/mknapcb5.txt", 3)

for prob in problems:
    w = prob["weight"].astype(np.float64)
    mu = w.mean(axis=0)
    n, m = w.shape
    half = m // 2
    ceil = w[:, :half] / mu[:half]
    floor = w[:, half:] / mu[half:]
    # item scores in units of "mean items"
    ceil_load = ceil.sum(axis=1)          # higher = worse for the caps
    floor_gain = floor.sum(axis=1)        # higher = better for the floors
    print(f"\n{prob['id']} n={n} corr(ceil_load, floor_gain)={np.corrcoef(ceil_load, floor_gain)[0,1]:.3f}")
    print(f"  item ceil_load mean={ceil_load.mean():.2f}  floor_gain mean={floor_gain.mean():.2f}")

    # Greedy: repeatedly add the item with best floor gain per unit ceiling load.
    chosen = []
    remain = set(range(n))
    csum = np.zeros(half)
    fsum = np.zeros(m - half)
    best = None
    for step in range(30):
        scores = []
        for i in remain:
            new_c = csum + ceil[i]
            new_f = fsum + floor[i]
            # violation: ceiling over 8, floor under 20
            viol = np.maximum(0, new_c - 8).sum() + np.maximum(0, 20 - new_f).sum()
            scores.append((viol, ceil_load[i] / max(floor_gain[i], 1e-6), i))
        viol, _, i = min(scores)
        remain.remove(i)
        chosen.append(i)
        csum = csum + ceil[i]
        fsum = fsum + floor[i]
        cap_ok = bool(np.all(csum <= 8 + 1e-8))
        floor_ok = bool(np.all(fsum >= 20 - 1e-8))
        if cap_ok and floor_ok and best is None:
            best = (step + 1, viol)
        if step + 1 in (5, 8, 12, 20, 30) or (cap_ok and floor_ok):
            print(
                f"  k={step+1:2d} ceil_max={csum.max():.2f}/8 floor_min={fsum.min():.2f}/20 "
                f"viol={viol:.2f} ok={cap_ok and floor_ok}"
            )
    # Lightest-on-ceiling sets still checked against the floor.
    order = np.argsort(ceil_load)
    for k in (8, 15, 30):
        idx = order[:k]
        print(
            f"  {k} lightest-ceiling: ceil_max={ceil[idx].sum(0).max():.2f}/8 "
            f"floor_min={floor[idx].sum(0).min():.2f}/20"
        )

    # One exact check per instance via a tiny DP on a scalarized budget is too heavy.
    # Instead: random 200k biased toward low ceiling-load items, k=8..20.
    rng = np.random.default_rng(0)
    hits = 0
    draws = 200000
    # sample without replacement using exponential race on inverse ceiling load
    weight = 1.0 / np.maximum(ceil_load, 1e-6)
    for _ in range(draws):
        k = int(rng.integers(8, 21))
        # Gumbel-top-k
        keys = np.log(rng.random(n)) / weight
        idx = np.argpartition(keys, k)[:k]
        if np.all(ceil[idx].sum(0) <= 8) and np.all(floor[idx].sum(0) >= 20):
            hits += 1
            break
    print(f"  biased draws {draws}: hits_found={hits}")
