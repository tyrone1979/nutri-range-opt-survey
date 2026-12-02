#!/usr/bin/env python3
"""How feasible probability depends on cardinality and food-group proportions.

The pool, targets, and capped interval boxes stay fixed. Cardinality k is the
number of distinct foods in one draw. For k >= 3 the draw takes one food from
each meal class and k-3 further foods. Food group is the first two digits of
the food code. lambda=0 keeps each food equally likely; lambda=1 gives every
group the same total probability.

  python scripts/run_factor_formula.py
"""
from __future__ import annotations

import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd

import common as cm
from e1_scaling import FoodSpace, Target, load_nhanes_full, sample_food_space
from run_benchmark import align_target_to_space, load_representative_targets
from sparsity_ops import empirical_meal_caps, prepare_sparsity_target

SEED = 42
KS = [1, 3, 5, 8, 10, 15, 20, 30, 40, 60]
FACTORS = [0.5, 1.0, 1.5]
LAMBDAS = [0.0, 0.5, 1.0]
DRAWS = int(os.environ.get("FACTOR_DRAWS", "200000"))
CHUNK = 20000


def load_rows():
    nhanes = pd.read_csv("data/nhanes.csv", low_memory=False, na_values=["", " ", "NA"])
    ft = pd.read_csv("data/food_type.csv")
    ft_best = ft.groupby("food_id")["eating_type"].agg(lambda x: x.value_counts().index[0]).reset_index()
    ft_best["meal_type"] = ft_best["eating_type"].map(cm.EATING_TYPE_MAP)
    ft_map = dict(zip(ft_best["food_id"].astype(str), ft_best["meal_type"]))
    nhanes["meal_type"] = nhanes["food_id"].astype(str).map(ft_map)
    nhanes = nhanes[nhanes["meal_type"].notna()].copy()
    nutrients = [c for c in nhanes.columns if c not in {"food_id", "grams", "meal_type"}]
    for c in nutrients:
        nhanes[c] = pd.to_numeric(nhanes[c], errors="coerce")
    drop_cols = [c for c in nutrients if nhanes[c].isnull().mean() > 0.5]
    nhanes = nhanes.drop(columns=drop_cols)
    nutrients = [c for c in nutrients if c not in drop_cols]
    nhanes[nutrients] = nhanes[nutrients].fillna(0)
    meal = nhanes["meal_type"].map({"breakfast": 0, "lunch": 1, "dinner": 2}).to_numpy(np.int8)
    food_id = nhanes["food_id"].astype(str).to_numpy()
    group = np.array([g[:2] for g in food_id])
    matrix = nhanes[nutrients].to_numpy(np.float32)
    return matrix, meal, nutrients, group


def build_boxes(matrix, meal, names):
    full = load_nhanes_full()
    full.nutrients = matrix
    full.meal_tags = meal
    full.food_ids = np.arange(len(matrix), dtype=np.int32)
    fs = sample_food_space(full, 10000, seed=SEED)
    raw = []
    for t in load_representative_targets("data/representative_targets.csv", 12):
        at = align_target_to_space(t, names)
        if at is not None and at.n_dims >= 4:
            raw.append(at)
    raw = raw[:12]
    boxes = []
    for tgt in raw:
        caps = empirical_meal_caps(
            fs.nutrients, tgt.col_idx, fs.food_ids, fs.meal_tags,
            fs.min_foods, fs.max_foods, True,
            n_samples=600, percentile=99.0, seed=SEED + tgt.n_dims,
        )
        for fac in FACTORS:
            arr, _ = prepare_sparsity_target(tgt.target_array, fac, caps)
            boxes.append({
                "target_id": tgt.target_id,
                "factor": fac,
                "col_idx": np.asarray(tgt.col_idx, dtype=np.int32),
                "lo": arr[:, 0].astype(np.float64),
                "hi": arr[:, 1].astype(np.float64),
            })
    return fs, boxes


def food_weights(group: np.ndarray, lam: float) -> np.ndarray:
    _, inv, counts = np.unique(group, return_inverse=True, return_counts=True)
    n = len(group)
    g = len(counts)
    # lambda=0: every food equal. lambda=1: every group equal total weight.
    return (1.0 - lam) + lam * (n / (g * counts[inv]))


def cdf_for(ids: np.ndarray, weights: np.ndarray):
    w = weights[ids].astype(np.float64)
    total = w.sum()
    if total <= 0:
        w = np.ones(len(ids))
        total = float(len(ids))
    cdf = np.cumsum(w / total)
    cdf[-1] = 1.0
    return ids.astype(np.int32), cdf


def take(rng, ids, cdf, c):
    j = np.searchsorted(cdf, rng.random(c), side="left")
    return ids[np.clip(j, 0, len(ids) - 1)]


def draw(rng, k, c, n, meals, global_cdf):
    """Return (c, k) food indices. k>=3 uses one food from each meal."""
    if k < 3:
        chosen = np.empty((c, k), dtype=np.int32)
        chosen[:, 0] = take(rng, *global_cdf, c)
        for j in range(1, k):
            todo = np.arange(c)
            while todo.size:
                pick = take(rng, *global_cdf, int(todo.size))
                clash = (chosen[todo, :j] == pick[:, None]).any(axis=1)
                chosen[todo[~clash], j] = pick[~clash]
                todo = todo[clash]
        return chosen
    base = np.column_stack([take(rng, *meals[m], c) for m in range(3)])
    extra_n = k - 3
    if extra_n == 0:
        return base
    extra = np.empty((c, extra_n), dtype=np.int32)
    for j in range(extra_n):
        todo = np.arange(c)
        while todo.size:
            pick = take(rng, *global_cdf, int(todo.size))
            have = np.concatenate([base[todo], extra[todo, :j]], axis=1) if j else base[todo]
            clash = (have == pick[:, None]).any(axis=1)
            extra[todo[~clash], j] = pick[~clash]
            todo = todo[clash]
    return np.concatenate([base, extra], axis=1)


def count_hits(mat, lo, hi, rng, k, c_total, n, meals, global_cdf):
    hits = 0
    done = 0
    ids, cdf = global_cdf
    meal_ids = [m[0] for m in meals]
    meal_cdf = [m[1] for m in meals]
    while done < c_total:
        c = min(CHUNK, c_total - done)
        chosen = np.empty((c, k), dtype=np.int32)
        if k >= 3:
            for m in range(3):
                u = rng.random(c)
                chosen[:, m] = meal_ids[m][np.clip(np.searchsorted(meal_cdf[m], u, side="left"), 0, len(meal_ids[m]) - 1)]
            extra_n = k - 3
            if extra_n:
                u = rng.random((c, extra_n))
                chosen[:, 3:] = ids[np.clip(np.searchsorted(cdf, u, side="left"), 0, len(ids) - 1)]
        else:
            u = rng.random((c, k))
            chosen = ids[np.clip(np.searchsorted(cdf, u, side="left"), 0, len(ids) - 1)]
        order = np.sort(chosen, axis=1)
        bad = (order[:, 1:] == order[:, :-1]).any(axis=1)
        good = ~bad
        if good.any():
            z = mat[chosen[good]].sum(axis=1)
            hits += int(np.all((z >= lo) & (z <= hi), axis=1).sum())
        # Rejected rows are not counted as draws. Top up on the next chunk by
        # not advancing `done` for them.
        done += int(good.sum())
    return hits


def main():
    t0 = time.time()
    matrix, meal, names, group = load_rows()
    fs, boxes = build_boxes(matrix, meal, names)
    idx = np.arange(fs.n_foods)
    # sample_food_space returns food_ids 0..n-1 into the subset matrix.
    sub_mat = fs.nutrients
    sub_meal = fs.meal_tags
    # Recover group labels for the subset. sample_food_space keeps row order of chosen full indices
    # only inside nutrients; original positions are not stored. Recompute groups on the subset by
    # matching is unnecessary: rebuild the subset indices the same way.
    full = load_nhanes_full()
    full.nutrients = matrix
    full.meal_tags = meal
    full.categories = np.arange(len(matrix)) // 1000
    full.food_ids = np.arange(len(matrix), dtype=np.int32)
    from e1_scaling import sample_food_space as sample_again
    # The FoodSpace from build_boxes already used dummy categories inside load_nhanes_full.
    # Reconstruct the selected full-library rows by repeating that sampler on an index column.
    cats = np.array([i // 1000 if i >= 1000 else i for i in range(len(matrix))], dtype=np.int32)
    index_space = FoodSpace(
        nutrients=np.arange(len(matrix), dtype=np.float32).reshape(-1, 1),
        meal_tags=meal,
        categories=cats,
        food_ids=np.arange(len(matrix), dtype=np.int32),
        min_foods=5, max_foods=30, has_meal_constraint=True,
    )
    picked = sample_again(index_space, 10000, seed=SEED)
    rows = picked.nutrients[:, 0].astype(np.int32)
    sub_group = group[rows]
    sub_mat = matrix[rows]
    sub_meal = meal[rows]
    n = len(rows)
    print(f"pool={n} groups={len(np.unique(sub_group))} draws={DRAWS}", flush=True)

    tasks = []
    for lam in LAMBDAS:
        w = food_weights(sub_group, lam)
        meals = []
        for m in range(3):
            ids = np.flatnonzero(sub_meal == m)
            meals.append(cdf_for(ids, w))
        global_cdf = cdf_for(np.arange(n, dtype=np.int32), w)
        ks = KS if lam == 0.0 else [5, 10, 15, 30]
        factors = FACTORS if lam == 0.0 else [1.0]
        for box in boxes:
            if box["factor"] not in factors:
                continue
            for k in ks:
                tasks.append((box, k, lam, meals, global_cdf))

    if os.environ.get("FACTOR_SMOKE"):
        tasks = [t for t in tasks if t[0]["target_id"] == tasks[0][0]["target_id"] and t[0]["factor"] == 1.0 and t[1] in (1, 10, 30)]
    out_rows = []
    rngs = np.random.default_rng(SEED).spawn(len(tasks)) if hasattr(np.random.default_rng(SEED), "spawn") else None
    for i, (box, k, lam, meals, global_cdf) in enumerate(tasks):
        rng = np.random.default_rng(SEED + 10007 * i + 17 * k)
        mat = sub_mat[:, box["col_idx"]]
        hits = count_hits(mat, box["lo"], box["hi"], rng, k, DRAWS, n, meals, global_cdf)
        p = hits / DRAWS
        lo_p = 0.0 if hits == 0 else float(hits / DRAWS * (1 - 1.96 / math.sqrt(hits)))
        hi_p = -math.log(0.05) / DRAWS if hits == 0 else float(hits / DRAWS * (1 + 1.96 / math.sqrt(hits)))
        out_rows.append({
            "target_id": box["target_id"], "factor": box["factor"], "k": k, "lambda": lam,
            "draws": DRAWS, "hits": hits, "p": p, "p_lo": max(lo_p, 0.0), "p_hi": hi_p,
        })
        if i % 12 == 0:
            print(f"[{i+1}/{len(tasks)}] f={box['factor']} k={k} lam={lam} {box['target_id']} hits={hits}", flush=True)
            pd.DataFrame(out_rows).to_csv("results/raw/factor_card_mix.csv", index=False)
    df = pd.DataFrame(out_rows)
    path = Path("results/raw/factor_card_mix.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    _fit(df)
    print(f"saved {path} in {time.time()-t0:.0f}s", flush=True)


def _fit(df: pd.DataFrame) -> None:
    use = df[(df["hits"] >= 5) & (df["lambda"] == 0.0)].copy()
    print("cardinality at f=1, mean p over targets", flush=True)
    sub = df[(df["factor"] == 1.0) & (df["lambda"] == 0.0)]
    print(sub.groupby("k")["p"].mean().to_string(), flush=True)
    if len(use) < 8:
        print("too few nonzero cells to fit", flush=True)
        return
    y = np.log(use["p"].to_numpy())
    k = use["k"].to_numpy(dtype=float)
    f = np.log(use["factor"].to_numpy(dtype=float))
    # target indicators
    targets = sorted(use["target_id"].unique())
    xcols = [np.ones(len(use)), k, k ** 2, f]
    names = ["intercept", "k", "k2", "log_f"]
    for t in targets[1:]:
        xcols.append((use["target_id"] == t).to_numpy(dtype=float))
        names.append(t)
    x = np.column_stack(xcols)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ coef
    ss = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum((y - pred) ** 2) / ss if ss else float("nan")
    print("log p ~ 1 + k + k^2 + log(f) + target", flush=True)
    for name, c in zip(names[:4], coef[:4]):
        print(f"  {name} {c:.4g}", flush=True)
    print(f"  r2 {r2:.3f} n {len(use)}", flush=True)
    if coef[2] < 0:
        print(f"  vertex k {-coef[1] / (2 * coef[2]):.1f}", flush=True)
    mix = df[(df["factor"] == 1.0) & (df["k"] == 10)]
    if len(mix):
        print("lambda at f=1 k=10, mean p", flush=True)
        print(mix.groupby("lambda")["p"].mean().to_string(), flush=True)


if __name__ == "__main__":
    main()
