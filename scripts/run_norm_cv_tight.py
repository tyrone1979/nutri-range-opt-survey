#!/usr/bin/env python3
"""Tight-cell rerun with width-normalized nutrient coordinates.

Scales each active column and both of its bounds by 1/(U-L). The feasible
set is unchanged; raw violation sums become width-normalized violation.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

import common as cm
from benchmark_core import RunBudget, make_seed
from e1_scaling import Target, load_nhanes_full, sample_food_space
from parallel_jobs import algo_worker_job, default_workers, run_job_batch
import parallel_jobs
from run_benchmark import align_target_to_space, load_representative_targets
from sparsity_ops import empirical_meal_caps, prepare_sparsity_target


_ORIG = algo_worker_job


def _scaled_job(job):
    fs = parallel_jobs._WORKER_FS
    cols = np.asarray(job["target"].col_idx, dtype=np.int32)
    w = np.asarray(job["coord_scale"], dtype=np.float32)
    saved = fs.nutrients[:, cols].copy()
    fs.nutrients[:, cols] = saved * w
    tgt = job["target"]
    ta = np.array(tgt.target_array, dtype=np.float64, copy=True)
    ta[:, 0] *= w
    ta[:, 1] *= w
    job2 = dict(job)
    job2["target"] = Target(tgt.target_id, ta[:, 0], ta[:, 1], tgt.nutrient_names, tgt.col_idx, ta)
    try:
        return _ORIG(job2)
    finally:
        fs.nutrients[:, cols] = saved


def main():
    parallel_jobs.algo_worker_job = _scaled_job
    seed = 42
    budget = RunBudget(pop_size=500, max_evaluations=100000, n_generations=10000, early_stop_feasible=None)
    algorithms = ["MA", "Random", "Greedy", "RandomRepair", "NSGA2", "SPEA2"]
    workers = default_workers(int(os.environ.get("NUTRIOPT_WORKERS", "16")))
    out_path = "results/raw/e2_f05_cvnorm.csv"
    partial_path = out_path + ".partial.csv"
    os.makedirs("results/raw", exist_ok=True)
    os.makedirs("results/logs", exist_ok=True)
    matrix, meal_tags, nutrients, _ = cm.load_data("data/nhanes.csv", "data/food_type.csv", "data/target.csv")
    full = load_nhanes_full()
    full.nutrients = matrix.astype(np.float32)
    full.meal_tags = meal_tags.astype(np.int8)
    full.food_ids = np.arange(len(matrix), dtype=np.int32)
    fs = sample_food_space(full, 10000, seed=seed)
    targets = []
    for t in load_representative_targets("data/representative_targets.csv", 12):
        at = align_target_to_space(t, nutrients)
        if at is not None:
            targets.append(at)
    rows, done_keys = [], set()
    if os.path.exists(partial_path) and os.path.getsize(partial_path) > 0:
        prev = pd.read_csv(partial_path)
        rows = prev.to_dict("records")
        done_keys = {(r["algorithm"], r["target_id"], int(r["rep"])) for r in rows}
        print(f"resume {len(rows)}")
    jobs = []
    for tgt in targets:
        caps = empirical_meal_caps(
            fs.nutrients, tgt.col_idx, fs.food_ids, fs.meal_tags,
            fs.min_foods, fs.max_foods, True, n_samples=600, percentile=99.0, seed=seed + tgt.n_dims,
        )
        scaled, _meta = prepare_sparsity_target(tgt.target_array, 0.5, caps)
        lo, hi = scaled[:, 0], scaled[:, 1]
        width = np.maximum(hi - lo, 0.0)
        w = np.ones(len(width), dtype=np.float64)
        w[width > 0] = 1.0 / width[width > 0]
        adj = Target(tgt.target_id, lo, hi, tgt.nutrient_names, tgt.col_idx, scaled)
        for alg in algorithms:
            for rep in range(10):
                key = (alg, tgt.target_id, rep)
                if key in done_keys:
                    continue
                run_seed = make_seed(seed, "e2_f05_cvnorm", fs.n_foods, tgt.target_id, alg, rep)
                jobs.append({
                    "algorithm": alg,
                    "seed": run_seed,
                    "target": adj,
                    "coord_scale": w.astype(np.float32),
                    "meta": {
                        "experiment": "e2_f05_cvnorm",
                        "scale": fs.n_foods,
                        "sparsity": 0.5,
                        "algorithm": alg,
                        "target_id": tgt.target_id,
                        "rep": rep,
                        "seed": run_seed,
                    },
                })
    if os.environ.get("CVNORM_SMOKE"):
        jobs = jobs[:1]
    print(f"jobs={len(jobs)} workers={workers}", flush=True)
    t0 = time.time()

    def key_from_row(r):
        return (r["algorithm"], r["target_id"], int(r["rep"]))

    run_job_batch(
        jobs, fs, budget, workers, rows, done_keys, key_from_row,
        len(jobs) + len(done_keys), partial_path, "results/logs", t0,
        checkpoint_every=20, print_every=10, log_prefix="cvnorm ",
    )
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    if len(df):
        print(df.groupby("algorithm")["FHR"].mean().round(3))
    print(f"saved {out_path} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
