#!/usr/bin/env python3
"""Nutrient means of two-digit food groups on the 10k pool."""
from __future__ import annotations

import numpy as np

from e1_scaling import FoodSpace, sample_food_space
from scripts.run_factor_formula import load_rows

matrix, meal, names, group = load_rows()
cats = np.array([i // 1000 if i >= 1000 else i for i in range(len(matrix))], dtype=np.int32)
index_space = FoodSpace(
    nutrients=np.arange(len(matrix), dtype=np.float32).reshape(-1, 1),
    meal_tags=meal, categories=cats,
    food_ids=np.arange(len(matrix), dtype=np.int32),
    min_foods=5, max_foods=30, has_meal_constraint=True,
)
rows = sample_food_space(index_space, 10000, seed=42).nutrients[:, 0].astype(np.int32)
sub = matrix[rows].astype(np.float64)
g = group[rows]
want = ["calorie", "protein", "carb", "potassium", "sodium"]
idx = [names.index(n) for n in want]
mu = sub.mean(axis=0)
print("pool", len(rows), " ".join(f"{n}={mu[i]:.1f}" for n, i in zip(want, idx)))
codes, counts = np.unique(g, return_counts=True)
# k=10 sum of group mean vs rep_000-like box
box = {"calorie": (1400, 2300), "protein": (0, 50), "carb": (200, 350), "potassium": (2600, 5000), "sodium": (0, 1500)}
print("k=10 pool sum", " ".join(f"{n}={10*mu[i]:.0f}" for n, i in zip(want, idx)))
order = np.argsort(-counts)
print("largest and smallest groups, k=10 x mean, mark if outside rep_000 box")
show = list(order[:8]) + list(order[-5:])
for j in show:
    code, n = codes[j], int(counts[j])
    m = sub[g == code].mean(axis=0)
    bits = []
    for nme, i in zip(want, idx):
        s = 10 * m[i]
        lo, hi = box[nme]
        flag = "" if lo <= s <= hi else " OUT"
        bits.append(f"{nme}={s:.0f}{flag}")
    print(f"  {code} n={n:4d} " + " ".join(bits))
