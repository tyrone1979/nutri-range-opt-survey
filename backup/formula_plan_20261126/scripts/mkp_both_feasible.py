#!/usr/bin/env python3
"""Find a nonempty (Under, Over)=(1, 1) box on the first knapsack instance."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scripts.run_mkp_transfer import load_cb

prob = load_cb("data/mkp/mknapcb5.txt", 1)[0]
w = prob["weight"].astype(np.float64)
mu = w.mean(axis=0)
n, m = w.shape
half = m // 2
Wc = w[:, :half].T
Wf = w[:, half:].T


def feasible(a, b, k, limit=15):
    A = np.vstack([Wc, -Wf, np.ones((1, n)), -np.ones((1, n))])
    ub = np.concatenate([
        b * mu[:half],
        -(a * mu[half:]),
        np.array([float(k), -float(k)]),
    ])
    res = milp(
        np.zeros(n), integrality=np.ones(n), bounds=Bounds(0, 1),
        constraints=LinearConstraint(A, -np.inf, ub),
        options={"time_limit": limit},
    )
    return bool(res.success)


def uniform_rate(a, b, draws=20000):
    rng = np.random.default_rng(1)
    hit = 0
    for _ in range(draws):
        k = int(rng.integers(5, 31))
        idx = rng.choice(n, size=k, replace=False)
        total = w[idx].sum(axis=0)
        if np.all(total[:half] <= b * mu[:half]) and np.all(total[half:] >= a * mu[half:]):
            hit += 1
    return hit / draws

print("a floor on resources 5-9, b ceiling on resources 0-4")
for a in (8, 10, 12):
    for b in (12, 14, 16, 18):
        ks = [k for k in range(5, 31) if feasible(a, b, k, limit=8)]
        rate = uniform_rate(a, b) if ks else 0.0
        under = int(a > 5)
        over = int(b < 30)
        print(f"  a={a:2d} b={b:2d} Under={under} Over={over} feasible_k={ks[:8]}{'...' if len(ks)>8 else ''} n_k={len(ks)} uniform_p={rate:.4f}")
