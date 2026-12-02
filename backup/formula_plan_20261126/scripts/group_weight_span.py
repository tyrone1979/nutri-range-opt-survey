#!/usr/bin/env python3
"""Show how lambda reweights the 49 two-digit food groups on the 10k pool."""
from __future__ import annotations

import numpy as np

from scripts.run_factor_formula import food_weights, load_rows
from e1_scaling import FoodSpace, sample_food_space

matrix, meal, names, group = load_rows()
cats = np.array([i // 1000 if i >= 1000 else i for i in range(len(matrix))], dtype=np.int32)
index_space = FoodSpace(
    nutrients=np.arange(len(matrix), dtype=np.float32).reshape(-1, 1),
    meal_tags=meal,
    categories=cats,
    food_ids=np.arange(len(matrix), dtype=np.int32),
    min_foods=5, max_foods=30, has_meal_constraint=True,
)
rows = sample_food_space(index_space, 10000, seed=42).nutrients[:, 0].astype(np.int32)
g = group[rows]
codes, counts = np.unique(g, return_counts=True)
order = np.argsort(counts)
print(f"groups={len(codes)} N={len(g)}")
print(f"size min={counts.min()} median={int(np.median(counts))} max={counts.max()}")
print("smallest", [(codes[i], int(counts[i])) for i in order[:5]])
print("largest", [(codes[i], int(counts[i])) for i in order[-5:]])
for lam in (0.0, 0.5, 1.0):
    w = food_weights(g, lam)
    # total probability mass by group
    mass = []
    for c in codes:
        mass.append(w[g == c].sum())
    mass = np.array(mass)
    mass = mass / mass.sum()
    print(f"lambda={lam} group-mass min={mass.min():.4f} max={mass.max():.4f} "
          f"ratio={mass.max()/mass.min():.2f} top5_share={np.sort(mass)[-5:].sum():.3f}")
