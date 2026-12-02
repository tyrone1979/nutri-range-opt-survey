#!/usr/bin/env python3
"""Run four family representatives on label-pool / smoke targets.

  FAMILY_MODE=smoke|train_fit|holdout_eval
  FAMILY_REPS=3 FAMILY_WORKERS=8 FAMILY_EVALS=100000
  FAMILY_LIMIT=0   # optional cap on targets
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SEED = 42
POOL = Path("results/prereg/label_pool.json")
SPLIT_META_NUTRIENTS = None  # filled in main
REPS_ALGOS = ["SMSEMOA", "MOEAD", "CTAEA", "Greedy"]  # v2 train representatives
MODE = os.environ.get("FAMILY_MODE", "smoke")
OUT = Path(os.environ.get("FAMILY_OUT", f"results/raw/family_labels_{MODE}_v2.csv"))


def _worker(job):
    import common
    from run_benchmark import run_algorithm

    common.MIN_FOODS = int(job["kmin"])
    common.MAX_FOODS = int(job["kmax"])
    t1 = time.time()
    status, err = "ok", ""
    try:
        # All v2 reps (incl. Greedy) go through run_benchmark.run_algorithm
        res = run_algorithm(job["algorithm"], job["fs"], job["target"], job["budget"], job["seed"])
        for k in ("objectives", "nutrient_violation", "feasible_mask"):
            res.pop(k, None)
    except Exception as e:  # noqa: BLE001
        status, err = "error", str(e)
        res = {
            "fhr": 0.0,
            "ever_hit": 0.0,
            "final_hit": 0.0,
            "final_fsc": 0,
            "final_fsc_ratio": 0.0,
            "ffg_evals": job["budget"].max_evaluations,
            "n_evals": 0,
            "best_fitness": 0.0,
            "best_violation": float("nan"),
            "measured_pop": 0,
        }
    meta = dict(job["meta"])
    meta.update({
        "FHR": float(res.get("fhr", 0.0)),
        "ever_hit": float(res.get("ever_hit", res.get("fhr", 0.0))),
        "final_hit": float(
            res.get("final_hit", 1.0 if float(res.get("final_fsc", 0) or 0) > 0 else 0.0)
        ),
        "final_fsc": res.get("final_fsc", 0),
        "final_fsc_ratio": res.get("final_fsc_ratio", 0.0),
        "FFG_evals": res.get("ffg_evals", res.get("n_evals", 0)),
        "BestFit": res.get("best_fitness", 0.0),
        "best_violation": res.get("best_violation", float("nan")),
        "n_evals": res.get("n_evals", 0),
        "runtime": time.time() - t1,
        "status": status,
        "error": err,
    })
    return meta


def main():
    import pandas as pd
    from benchmark_core import RunBudget, make_seed
    from common import load_data
    from e1_scaling import FoodSpace, Target

    pool = json.loads(POOL.read_text(encoding="utf-8"))
    if MODE == "smoke":
        idxs = list(pool["smoke_idx"])
        reps = int(os.environ.get("FAMILY_REPS", str(pool["reps"]["smoke"])))
    elif MODE == "train_fit":
        idxs = list(pool["train_fit_idx"])
        reps = int(os.environ.get("FAMILY_REPS", str(pool["reps"]["train_fit"])))
    elif MODE == "holdout_eval":
        idxs = list(pool["holdout_eval_idx"])
        reps = int(os.environ.get("FAMILY_REPS", str(pool["reps"]["holdout_eval"])))
    else:
        raise SystemExit(f"unknown FAMILY_MODE={MODE}")

    limit = int(os.environ.get("FAMILY_LIMIT", "0"))
    if limit > 0:
        idxs = idxs[:limit]

    matrix, meal_tags, nutrients, all_targets = load_data(
        "data/nhanes.csv", "data/food_type.csv", "data/target.csv"
    )
    by_idx = {int(t["idx"]): t for t in all_targets}
    n = matrix.shape[0]
    has_meal = os.environ.get("FAMILY_MEAL", "0") == "1"
    fs = FoodSpace(
        nutrients=matrix.astype(np.float32),
        meal_tags=meal_tags.astype(np.int8),
        categories=np.arange(n, dtype=np.int32),
        food_ids=np.arange(n, dtype=np.int32),
        min_foods=5,
        max_foods=30,
        has_meal_constraint=has_meal,
    )
    budget = RunBudget(
        pop_size=500,
        max_evaluations=int(os.environ.get("FAMILY_EVALS", "100000")),
        n_generations=10000,
    )
    workers = int(os.environ.get("FAMILY_WORKERS", "8"))

    jobs = []
    for idx in idxs:
        t = by_idx[int(idx)]
        box = t["target_array"].astype(np.float32)
        target = Target(
            target_id=str(idx),
            lower_bounds=box[:, 0],
            upper_bounds=box[:, 1],
            nutrient_names=list(t["nutrients"]),
            col_idx=np.asarray(t["col_idx"], dtype=np.int32),
            target_array=box,
        )
        for alg in REPS_ALGOS:
            for rep in range(reps):
                run_seed = make_seed(SEED, "family", 0, str(idx), alg, rep)
                jobs.append({
                    "algorithm": alg,
                    "fs": fs,
                    "target": target,
                    "budget": budget,
                    "seed": run_seed,
                    "kmin": 5,
                    "kmax": 30,
                    "meta": {
                        "target_idx": int(idx),
                        "algorithm": alg,
                        "rep": rep,
                        "seed": run_seed,
                        "m": len(t["nutrients"]),
                        "mode": MODE,
                    },
                })

    print(
        f"mode={MODE} targets={len(idxs)} algos={len(REPS_ALGOS)} reps={reps} "
        f"jobs={len(jobs)} workers={workers} meal={has_meal}",
        flush=True,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(OUT) + ".partial.csv")
    rows = []
    if partial.exists():
        rows = pd.read_csv(partial).to_dict("records")
    done = {
        (int(r["target_idx"]), r["algorithm"], int(r["rep"]))
        for r in rows
        if r.get("status") == "ok"
    }
    todo = [
        j
        for j in jobs
        if (j["meta"]["target_idx"], j["meta"]["algorithm"], j["meta"]["rep"]) not in done
    ]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_worker, j) for j in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            rows.append(row)
            if i <= 3 or i % 20 == 0 or i == len(todo):
                print(
                    f"[{i}/{len(todo)}] t{row['target_idx']} {row['algorithm']:12s} "
                    f"r{row['rep']} ever={row['ever_hit']:.0f} final={row['final_hit']:.0f} "
                    f"{row['runtime']:.1f}s {row['status']}",
                    flush=True,
                )
                pd.DataFrame(rows).to_csv(partial, index=False)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT} rows={len(rows)} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
