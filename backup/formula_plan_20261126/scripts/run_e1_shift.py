#!/usr/bin/env python3
"""Light-to-heavy nested enlargement of the food library.

Within each meal class, foods are ordered from light to heavy. A prefix keeps
the lightest fraction of every class, so larger libraries are nested and add
heavier foods. Interval boxes are capped once on the full library and then
held fixed, so a heavier library cannot loosen the box.

Usage on the server:
  python scripts/run_e1_shift.py diag
  python scripts/run_e1_shift.py random
  python scripts/run_e1_shift.py solvers
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd

import common as cm
from benchmark_core import RunBudget, make_seed
from e1_scaling import FoodSpace, Target, load_nhanes_full
from parallel_jobs import default_workers, run_job_batch
from run_benchmark import align_target_to_space, load_representative_targets
from sparsity_ops import empirical_meal_caps, prepare_sparsity_target

SCALES = [5000, 10000, 25000, 50000, 100000, 210620]
SEED = 42
SOLVERS = ["MA", "NSGA2", "SPEA2", "Greedy", "RandomRepair", "Random"]


def load_full():
    matrix, meal_tags, nutrients, _ = cm.load_data(
        "data/nhanes.csv", "data/food_type.csv", "data/target.csv"
    )
    full = load_nhanes_full()
    full.nutrients = matrix.astype(np.float32)
    full.meal_tags = meal_tags.astype(np.int8)
    full.food_ids = np.arange(len(matrix), dtype=np.int32)
    return full, list(nutrients)


def row_scores(nutrients: np.ndarray) -> np.ndarray:
    """Sum of log(1 + x / positive-median) over columns. Full-library medians."""
    x = np.asarray(nutrients, dtype=np.float64)
    score = np.zeros(x.shape[0], dtype=np.float64)
    for j in range(x.shape[1]):
        pos = x[:, j]
        pos = pos[pos > 0]
        if pos.size == 0:
            continue
        med = float(np.median(pos))
        if med <= 0:
            continue
        score += np.log1p(x[:, j] / med)
    return score


def light_first_indices(meal_tags: np.ndarray, scores: np.ndarray, n_foods: int) -> np.ndarray:
    """Nested lightest fraction of each meal class. Returns indices into the full library."""
    n = len(scores)
    if n_foods >= n:
        return np.arange(n, dtype=np.int32)
    priorities = []
    indices = []
    for meal in np.unique(meal_tags):
        idx = np.flatnonzero(meal_tags == meal)
        order = idx[np.argsort(scores[idx], kind="mergesort")]
        priority = (np.arange(len(order), dtype=np.float64) + 0.5) / len(order)
        priorities.append(priority)
        indices.append(order)
    priority = np.concatenate(priorities)
    indices = np.concatenate(indices)
    take = np.argsort(priority, kind="mergesort")[:n_foods]
    return np.sort(indices[take].astype(np.int32))


def subset_space(full: FoodSpace, idx: np.ndarray) -> FoodSpace:
    return FoodSpace(
        nutrients=full.nutrients[idx],
        meal_tags=full.meal_tags[idx],
        categories=full.categories[idx] if full.categories is not None else np.zeros(len(idx), np.int32),
        food_ids=np.arange(len(idx), dtype=np.int32),
        min_foods=full.min_foods,
        max_foods=full.max_foods,
        has_meal_constraint=full.has_meal_constraint,
    )


def frozen_targets(full: FoodSpace, names: list) -> tuple[list[Target], list[Target]]:
    """Caps from the full library, factor 1, reused at every scale. Also the raw E1 targets."""
    raw = []
    for t in load_representative_targets("data/representative_targets.csv", 12):
        at = align_target_to_space(t, names)
        if at is not None and at.n_dims >= 4:
            raw.append(at)
    raw = raw[:12]
    capped = []
    for tgt in raw:
        caps = empirical_meal_caps(
            full.nutrients, tgt.col_idx, full.food_ids, full.meal_tags,
            full.min_foods, full.max_foods, full.has_meal_constraint,
            n_samples=600, percentile=99.0, seed=SEED + tgt.n_dims,
        )
        arr, _ = prepare_sparsity_target(tgt.target_array, 1.0, caps)
        capped.append(Target(
            tgt.target_id, arr[:, 0], arr[:, 1], tgt.nutrient_names, tgt.col_idx, arr,
        ))
    return capped, raw


def diagnose() -> None:
    full, _names = load_full()
    scores = row_scores(full.nutrients)
    rows = []
    for n in SCALES:
        idx = light_first_indices(full.meal_tags, scores, n)
        tags = full.meal_tags[idx]
        rows.append({
            "n": int(len(idx)),
            "score_median": float(np.median(scores[idx])),
            "score_mean": float(np.mean(scores[idx])),
            "meals": {str(int(m)): int(np.sum(tags == m)) for m in np.unique(full.meal_tags)},
            "nested_in_next": None,
        })
    sets = [set(light_first_indices(full.meal_tags, scores, n).tolist()) for n in SCALES]
    for i in range(len(sets) - 1):
        rows[i]["nested_in_next"] = sets[i].issubset(sets[i + 1])
    rows[-1]["nested_in_next"] = True
    out = {
        "n_full": int(full.n_foods),
        "score_median_full": float(np.median(scores)),
        "scales": rows,
    }
    path = Path("results/stats/e1_shift_diag.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def _run(mode: str) -> None:
    full, names = load_full()
    scores = row_scores(full.nutrients)
    capped, raw = frozen_targets(full, names)
    algorithms = ["Random"] if mode == "random" else SOLVERS
    budget = RunBudget(pop_size=500, max_evaluations=100_000, n_generations=10_000, early_stop_feasible=None)
    workers = default_workers(int(os.environ.get("NUTRIOPT_WORKERS", "20")))
    out_path = Path(f"results/raw/e1_shift_{mode}.csv")
    partial = str(out_path) + ".partial.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    os.makedirs("results/logs", exist_ok=True)
    rows, done = [], set()
    if os.path.exists(partial) and os.path.getsize(partial) > 0:
        prev = pd.read_csv(partial)
        rows = prev.to_dict("records")
        done = {(r["dataset"], int(r["scale"]), r["algorithm"], r["target_id"], int(r["rep"])) for r in rows}
        print(f"resume {len(rows)}", flush=True)

    arms = [("light_first", n, capped) for n in SCALES]
    if mode == "random":
        arms.append(("full_raw", full.n_foods, raw))

    def key_from_row(r):
        return (r["dataset"], int(r["scale"]), r["algorithm"], r["target_id"], int(r["rep"]))

    t0 = time.time()
    for dataset, n, targets in arms:
        idx = light_first_indices(full.meal_tags, scores, n)
        fs = subset_space(full, idx) if n < full.n_foods or dataset == "light_first" else full
        if dataset == "full_raw":
            fs = full
        jobs = []
        for tgt in targets:
            for alg in algorithms:
                for rep in range(10):
                    key = (dataset, int(fs.n_foods), alg, tgt.target_id, rep)
                    if key in done:
                        continue
                    run_seed = make_seed(SEED, f"e1_shift_{dataset}", fs.n_foods, tgt.target_id, alg, rep)
                    jobs.append({
                        "algorithm": alg,
                        "seed": run_seed,
                        "target": tgt,
                        "meta": {
                            "experiment": "e1_shift",
                            "dataset": dataset,
                            "scale": int(fs.n_foods),
                            "dim": tgt.n_dims,
                            "sparsity": 1.0,
                            "algorithm": alg,
                            "target_id": tgt.target_id,
                            "rep": rep,
                            "seed": run_seed,
                            "score_median": float(np.median(scores[idx])),
                        },
                    })
        print(f"{dataset} n={fs.n_foods} jobs={len(jobs)} workers={workers}", flush=True)
        run_job_batch(
            jobs, fs, budget, workers, rows, done, key_from_row,
            len(jobs) + len(done), partial, "results/logs", t0,
            checkpoint_every=20, print_every=10, log_prefix=f"{dataset}:{fs.n_foods} ",
        )
        pd.DataFrame(rows).to_csv(out_path, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    if os.path.exists(partial):
        try:
            os.remove(partial)
        except OSError:
            pass
    _summarize(df)
    print(f"saved {out_path} in {time.time() - t0:.0f}s", flush=True)


def _summarize(df: pd.DataFrame) -> None:
    if df.empty or "FHR" not in df.columns:
        return
    rnd = df[df["algorithm"] == "Random"]
    print("Random mean FHR and cell p_F", flush=True)
    for (dataset, scale), g in rnd.groupby(["dataset", "scale"]):
        # Ten runs per target; cell estimator uses pooled ever-hit indicators.
        hit = (g["FHR"] > 0).astype(float)
        h, r = float(hit.sum()), float(len(hit))
        b = float(np.median(g["n_evals"])) if "n_evals" in g else 100000.0
        miss = 1.0 - h / r if r else 1.0
        p = 0.0 if miss >= 1 else (-math.log(miss) / b if miss > 0 else math.inf)
        print(f"  {dataset} n={int(scale)} FHR={g['FHR'].mean():.3f} hits={int(h)}/{int(r)} pF={p:.3e}", flush=True)
    others = df[df["algorithm"] != "Random"]
    if len(others):
        print(others.groupby(["dataset", "scale", "algorithm"])["FHR"].mean().round(3), flush=True)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "diag"
    if mode == "diag":
        diagnose()
    elif mode in ("random", "solvers"):
        _run(mode)
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
