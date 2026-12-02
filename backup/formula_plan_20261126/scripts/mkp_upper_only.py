#!/usr/bin/env python3
"""Realize the upper-bound-only regime on the Chu-Beasley weights."""
from __future__ import annotations

import numpy as np

from scripts.run_mkp_transfer import load_cb

problems = load_cb("data/mkp/mknapcb5.txt", 3)
rng = np.random.default_rng(1)
KMIN, KMAX = 5, 30

for b_star in (8, 12, 18):
    print(f"\n=== target b={b_star} so Over=1 if b<={KMAX}, Under=0 if L=0 ===")
    for prob in problems[:1]:
        w = prob["weight"]
        colsum = w.sum(axis=0)
        mu = colsum / prob["n"]
        hi = b_star * mu
        lo = np.zeros_like(hi)
        a = lo / np.maximum(mu, 1e-12)
        b = hi / mu
        under = int(np.max(a) > KMIN)
        over = int(np.min(b) < KMAX)
        print(prob["id"], f"a={a.mean():.2f} b={b.mean():.2f} Under={under} Over={over}")

        def tally(n=5000, k=None):
            only_lo = only_hi = both = ok = 0
            for _ in range(n):
                kk = int(k) if k else int(rng.integers(KMIN, KMAX + 1))
                s = w[rng.choice(prob["n"], size=kk, replace=False)].sum(axis=0)
                below = bool(np.any(s < lo))
                above = bool(np.any(s > hi))
                if below and above:
                    both += 1
                elif below:
                    only_lo += 1
                elif above:
                    only_hi += 1
                else:
                    ok += 1
            z = float(n)
            return only_lo / z, only_hi / z, both / z, ok / z

        for label, k in (("k=5-30", None), ("k=5", 5), ("k=30", 30)):
            lo_r, hi_r, both_r, ok_r = tally(k=k)
            print(f"  {label}: only_below={lo_r:.3f} only_above={hi_r:.3f} both={both_r:.3f} inside={ok_r:.3f}")
