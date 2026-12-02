#!/usr/bin/env python3
"""Check whether the fitted peak is the mode of the normal sum-in-box probability."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from scripts.run_factor_formula import build_boxes, load_rows

matrix, meal, names, group = load_rows()
fs, boxes = build_boxes(matrix, meal, names)
# Rebuild the same 10k row index used by the sweep.
from e1_scaling import FoodSpace, sample_food_space

cats = np.array([i // 1000 if i >= 1000 else i for i in range(len(matrix))], dtype=np.int32)
index_space = FoodSpace(
    nutrients=np.arange(len(matrix), dtype=np.float32).reshape(-1, 1),
    meal_tags=meal,
    categories=cats,
    food_ids=np.arange(len(matrix), dtype=np.int32),
    min_foods=5, max_foods=30, has_meal_constraint=True,
)
rows = sample_food_space(index_space, 10000, seed=42).nutrients[:, 0].astype(np.int32)
sub = matrix[rows].astype(np.float64)
mu = sub.mean(axis=0)
var = sub.var(axis=0, ddof=1)
std = np.sqrt(var)
print("pool", len(rows))
print("means", dict(zip(names, np.round(mu, 2))))

meas = pd.read_csv("results/raw/factor_card_mix.csv")
meas = meas[(meas["lambda"] == 0.0) & (meas.factor == 1.0)]

ks = np.arange(1, 41)


def log_diag(col_idx, lo, hi, k):
    m = k * mu[col_idx]
    s = np.sqrt(k * var[col_idx])
    s = np.maximum(s, 1e-12)
    zhi = (hi - m) / s
    zlo = (lo - m) / s
    # clip to avoid log(0) from Φ saturation
    p = norm.cdf(zhi) - norm.cdf(zlo)
    p = np.clip(p, 1e-300, 1.0)
    return float(np.sum(np.log(p)))


print("\n=== diagonal-normal mode vs measured mode, f=1, lambda=0 ===")
for box in boxes:
    if box["factor"] != 1.0:
        continue
    logs = np.array([log_diag(box["col_idx"], box["lo"], box["hi"], int(k)) for k in ks])
    k_hat = int(ks[int(np.argmax(logs))])
    g = meas[meas.target_id == box["target_id"]]
    k_obs = int(g.loc[g.p.idxmax(), "k"]) if len(g) else -1
    p_obs = float(g.p.max()) if len(g) else float("nan")
    # nutrients whose mean at k_hat sits inside the box
    m = k_hat * mu[box["col_idx"]]
    inside = (m >= box["lo"]) & (m <= box["hi"])
    # k interval where the mean itself is inside each margin
    spans = []
    for j, name_i in enumerate(box["col_idx"]):
        mj = mu[name_i]
        if mj <= 1e-8:
            spans.append(f"{names[name_i]}:mean0")
            continue
        klo = box["lo"][j] / mj
        khi = box["hi"][j] / mj
        spans.append(f"{names[name_i]}:[{klo:.1f},{khi:.1f}]")
    print(
        f"{box['target_id']}  normal_k*={k_hat}  logp={logs.max():.2f}  "
        f"meas_k*={k_obs}  meas_p={p_obs:.3e}  mean_inside={int(inside.sum())}/{len(inside)}"
    )
    print("   " + " ".join(spans))
