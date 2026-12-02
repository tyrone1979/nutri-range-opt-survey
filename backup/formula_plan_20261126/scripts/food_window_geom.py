#!/usr/bin/env python3
"""Geometry only: does shrinking the food window change D*, or only the Over bit."""
import numpy as np

from e1_scaling import load_nhanes_full, sample_food_space
from run_benchmark import align_target_to_space, load_representative_targets
from sparsity_ops import empirical_meal_caps, prepare_sparsity_target
import common as cm


def interval(a, b, kmin, kmax):
    A, B = float(np.max(a)), float(np.min(b))
    lo, hi = max(kmin, A), min(kmax, B)
    if lo <= hi:
        dist = max(lo - kmin, kmax - hi, 0.0)
        kind = "inside" if dist == 0 else "finite"
    else:
        dist, kind = float("inf"), "crossed"
    over = int(B < kmax)
    under = int(A > kmin)
    return A, B, under, over, kind, dist


def main():
    matrix, meal, names, _ = cm.load_data("data/nhanes.csv", "data/food_type.csv", "data/target.csv")
    full = load_nhanes_full()
    full.nutrients = matrix.astype(np.float32)
    full.meal_tags = meal.astype(np.int8)
    full.food_ids = np.arange(len(matrix), dtype=np.int32)
    fs = sample_food_space(full, 10000, seed=42)
    names = list(names)
    mu_all = fs.nutrients.astype(np.float64).mean(axis=0)
    for t in load_representative_targets("data/representative_targets.csv", 4):
        at = align_target_to_space(t, names)
        if at is None or at.n_dims < 4:
            continue
        caps = empirical_meal_caps(
            fs.nutrients, at.col_idx, fs.food_ids, fs.meal_tags,
            5, 30, True, n_samples=600, percentile=99.0, seed=42 + at.n_dims,
        )
        arr, _ = prepare_sparsity_target(at.target_array, 1.0, caps)
        lo0 = arr[:, 0].astype(np.float64)
        hi0 = arr[:, 1].astype(np.float64)
        mu = mu_all[np.asarray(at.col_idx)]
        # ceiling-only box: floors off, published ceilings kept
        a = np.zeros_like(mu)
        b = hi0 / np.maximum(mu, 1e-12)
        print(at.target_id, "dims", at.n_dims, "tightest ceiling", round(float(b.min()), 2))
        for kmin, kmax in ((5, 30), (1, 3)):
            A, B, under, over, kind, dist = interval(a, b, kmin, kmax)
            print(f"  window [{kmin},{kmax}] A={A:.2f} B={B:.2f} Under={under} Over={over} {kind} D*={dist}")
        break


if __name__ == "__main__":
    main()
