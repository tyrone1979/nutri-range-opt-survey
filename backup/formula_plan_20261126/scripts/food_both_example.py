#!/usr/bin/env python3
"""One real subset that is under the sodium cap and over the potassium floor."""
import numpy as np
import common as cm
from e1_scaling import load_nhanes_full, sample_food_space
from run_benchmark import align_target_to_space, load_representative_targets
from sparsity_ops import empirical_meal_caps, prepare_sparsity_target

matrix, meal, names, _ = cm.load_data("data/nhanes.csv", "data/food_type.csv", "data/target.csv")
full = load_nhanes_full()
full.nutrients = matrix.astype(np.float32)
full.meal_tags = meal.astype(np.int8)
full.food_ids = np.arange(len(matrix), dtype=np.int32)
fs = sample_food_space(full, 10000, seed=42)
names = list(names)
tgt = None
for t in load_representative_targets("data/representative_targets.csv", 1):
    tgt = align_target_to_space(t, names)
    break
caps = empirical_meal_caps(
    fs.nutrients, tgt.col_idx, fs.food_ids, fs.meal_tags,
    5, 30, True, n_samples=600, percentile=99.0, seed=42 + tgt.n_dims,
)
arr, _ = prepare_sparsity_target(tgt.target_array, 1.0, caps)
lo, hi = arr[:, 0], arr[:, 1]
labels = list(tgt.nutrient_names)
na = labels.index("sodium")
k = labels.index("potassium")
sub = fs.nutrients[:, tgt.col_idx].astype(np.float64)
# Prefer foods that add potassium without much sodium.
score = sub[:, k] - 4.0 * sub[:, na]
order = np.argsort(-score)
chosen = []
total = np.zeros(sub.shape[1])
for i in order:
    trial = total + sub[i]
    if np.any(trial > hi + 1e-6):
        continue
    chosen.append(int(i))
    total = trial
    if len(chosen) >= 5 and np.all(total >= lo - 1e-6) and np.all(total <= hi + 1e-6):
        break
    if len(chosen) >= 30:
        break
print("nutrient lo hi total")
for j, name in enumerate(labels):
    print(f"  {name:16s} {lo[j]:8.1f} {hi[j]:8.1f} {total[j]:8.1f}")
print("n_foods", len(chosen), "inside", bool(np.all(total >= lo - 1e-6) and np.all(total <= hi + 1e-6)))
print("mean sodium", sub[:, na].mean(), "mean potassium", sub[:, k].mean())
print("chosen sodium mean", sub[chosen, na].mean() if chosen else None)
print("chosen potassium mean", sub[chosen, k].mean() if chosen else None)
