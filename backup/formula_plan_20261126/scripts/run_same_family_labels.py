#!/usr/bin/env python3
"""Run same-family transfer algorithms on preregistered suite.

  SAME_FAMILY_REPS=30 SAME_FAMILY_WORKERS=24 SAME_FAMILY_MEAL=0
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

SEED = 42
POOL = Path("results/prereg/same_family_pool.json")
OUT = Path(
    os.environ.get("SAME_FAMILY_OUT", "results/raw/family_labels_same_family_v2.csv")
)


def _worker(job):
    import common
    from run_benchmark import run_algorithm

    common.MIN_FOODS = int(job["kmin"])
    common.MAX_FOODS = int(job["kmax"])
    t1 = time.time()
    status, err = "ok", ""
    try:
        res = run_algorithm(
            job["algorithm"], job["fs"], job["target"], job["budget"], job["seed"]
        )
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
        }
    meta = dict(job["meta"])
    meta.update(
        {
            "FHR": float(res.get("fhr", 0.0)),
            "ever_hit": float(res.get("ever_hit", res.get("fhr", 0.0))),
            "final_hit": float(
                res.get(
                    "final_hit",
                    1.0 if float(res.get("final_fsc", 0) or 0) > 0 else 0.0,
                )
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
        }
    )
    return meta


def main():
    import pandas as pd
    from benchmark_core import RunBudget, make_seed
    from common import load_data
    from e1_scaling import FoodSpace, Target

    global OUT
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    idxs = list(pool["idxs"])
    algos = list(pool["algorithms"])
    reps = int(os.environ.get("SAME_FAMILY_REPS", str(pool.get("reps", 30))))
    limit = int(os.environ.get("SAME_FAMILY_LIMIT", "0"))
    if limit > 0:
        idxs = idxs[:limit]
    env_out = os.environ.get("SAME_FAMILY_OUT", "").strip()
    if env_out:
        OUT = Path(env_out)
    else:
        OUT = Path(pool.get("out_csv", "results/raw/family_labels_same_family_v2.csv"))

    matrix, meal_tags, nutrients, all_targets = load_data(
        "data/nhanes.csv", "data/food_type.csv", "data/target.csv"
    )
    by_idx = {int(t["idx"]): t for t in all_targets}
    n = matrix.shape[0]
    has_meal = os.environ.get("SAME_FAMILY_MEAL", "0") == "1"
    fs = FoodSpace(
        nutrients=matrix.astype("float32"),
        meal_tags=meal_tags.astype("int8"),
        categories=__import__("numpy").arange(n, dtype="int32"),
        food_ids=__import__("numpy").arange(n, dtype="int32"),
        min_foods=5,
        max_foods=30,
        has_meal_constraint=has_meal,
    )
    budget = RunBudget(
        pop_size=500,
        max_evaluations=int(os.environ.get("SAME_FAMILY_EVALS", "100000")),
        n_generations=10000,
    )
    workers = int(os.environ.get("SAME_FAMILY_WORKERS", "24"))

    jobs = []
    for idx in idxs:
        t = by_idx[int(idx)]
        box = t["target_array"].astype("float32")
        target = Target(
            target_id=str(idx),
            lower_bounds=box[:, 0],
            upper_bounds=box[:, 1],
            nutrient_names=list(t["nutrients"]),
            col_idx=__import__("numpy").asarray(t["col_idx"], dtype="int32"),
            target_array=box,
        )
        for alg in algos:
            for rep in range(reps):
                run_seed = make_seed(SEED, "samefam", 0, str(idx), alg, rep)
                jobs.append(
                    {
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
                            "family": pool["algo_to_family"][alg],
                            "rep": rep,
                            "seed": run_seed,
                            "m": len(t["nutrients"]),
                            "mode": "same_family",
                        },
                    }
                )

    print(
        f"same_family targets={len(idxs)} algos={len(algos)} reps={reps} "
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
    with ProcessPoolExecutor(max_workers=workers) as pool_ex:
        futs = [pool_ex.submit(_worker, j) for j in todo]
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
