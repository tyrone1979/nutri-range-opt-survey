#!/usr/bin/env python3
"""Which side of the knapsack box actually binds at cardinality 5-30."""
from __future__ import annotations

import numpy as np

from scripts.run_mkp_transfer import load_cb, make_target

problems = load_cb("data/mkp/mknapcb5.txt", 3)
rng = np.random.default_rng(0)
print("k=30 mean sum as a fraction of capacity, and where the box sits")
for prob in problems:
    w = prob["weight"]
    cap = prob["cap"]
    # expected sum of 30 random items / capacity
    frac = (30 / prob["n"]) * w.sum(axis=0) / cap
    tgt = make_target(prob, 0.495, wide=False)
    wide = make_target(prob, 0.495, wide=True)
    print(prob["id"], "k30_mean/cap", np.round(frac, 3),
          "tight_lo/cap", np.round(tgt.lower_bounds / cap, 3),
          "center/cap", np.round((0.5 * (tgt.lower_bounds + tgt.upper_bounds)) / cap, 3))

    def sides(box, k=None, n=4000):
        below = above = inside = 0
        for _ in range(n):
            kk = int(k) if k else int(rng.integers(5, 31))
            idx = rng.choice(prob["n"], size=kk, replace=False)
            s = w[idx].sum(axis=0)
            b = np.any(s < box.lower_bounds)
            a = np.any(s > box.upper_bounds)
            below += b and not a
            above += a and not b
            if a and b:
                below += 1  # count mixed with the side that exists; also track mixed
            inside += (not a) and (not b)
        return below / n, above / n, inside / n

    # redo mixed properly
    def tally(box, k=None, n=4000):
        only_lo = only_hi = both = ok = 0
        for _ in range(n):
            kk = int(k) if k else int(rng.integers(5, 31))
            idx = rng.choice(prob["n"], size=kk, replace=False)
            s = w[idx].sum(axis=0)
            b = bool(np.any(s < box.lower_bounds))
            a = bool(np.any(s > box.upper_bounds))
            if b and a:
                both += 1
            elif b:
                only_lo += 1
            elif a:
                only_hi += 1
            else:
                ok += 1
        z = n
        return only_lo / z, only_hi / z, both / z, ok / z

    for label, box, k in (
        ("tight k=5-30", tgt, None),
        ("tight k=30", tgt, 30),
        ("wide k=5-30", wide, None),
    ):
        lo, hi, both, ok = tally(box, k)
        print(f"  {label}: only_below={lo:.3f} only_above={hi:.3f} both={both:.3f} inside={ok:.3f}")
