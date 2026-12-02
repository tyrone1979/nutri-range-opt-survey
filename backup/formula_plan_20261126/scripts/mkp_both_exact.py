#!/usr/bin/env python3
"""Exact feasibility of the knapsack both-sides box at each cardinality."""
import numpy as np
from scipy.optimize import LinearConstraint, Bounds, milp
from scripts.run_mkp_transfer import load_cb

prob = load_cb("data/mkp/mknapcb5.txt", 1)[0]
w = prob["weight"].astype(np.float64)
mu = w.mean(axis=0)
n, m = w.shape
half = m // 2
# inequalities A x <= b
# ceiling: W_c x <= 8 mu
# floor: -W_f x <= -20 mu
# cardinality added per k
Wc = w[:, :half].T
Wf = w[:, half:].T
c = np.zeros(n)

for k in (8, 10, 12, 15, 18, 20):
    A = np.vstack([Wc, -Wf, np.ones((1, n)), -np.ones((1, n))])
    ub = np.concatenate([
        8.0 * mu[:half],
        -20.0 * mu[half:],
        np.array([k, -k], dtype=np.float64),
    ])
    res = milp(
        c, integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(A, -np.inf, ub),
        options={"time_limit": 20},
    )
    print(f"k={k:2d} success={res.success} status={res.status} message={res.message}")
