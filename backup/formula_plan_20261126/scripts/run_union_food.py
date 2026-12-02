"""Heterogeneous-row test. Geometry is printed before any solver runs.

Same NHANES matrix, two boxes.

open
  Protein and sugar floors at 12 column-means, calorie ceiling open.
  Best-item descent finishes in a few steps. Those two tails do not
  co-occur, but each added row is legal. Prediction: every solver hits,
  and RandomRepair is first on evaluations to the first hit.

cap20
  Same floors, calorie ceiling at 20 column-means.
  The best sugar row and the best protein row each fit under the ceiling;
  together they exceed it. Best-item descent stalls. A 5-row mix that
  avoids those extreme rows fits. Prediction: RandomRepair is not first.
  NSGA-II and RVEA, which mate index lists, reach the mix before MA.
  MA deletes toward the box center, and the open protein and sugar
  uppers put that center above the calorie ceiling. Greedy cannot delete
  the sugar row that fills the ceiling. SPEA2 and MOEA/D can drop the
  few low-violation subsets.

UNION_MODE=geometry|full
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import common
from benchmark_core import RunBudget, make_seed
from e1_scaling import FoodSpace, Target
from run_benchmark import run_algorithm
from scripts.dstar_lib import best_descent

SEED = 42
COLS = ["calorie", "protein", "sugar"]
ALGOS = ["RandomRepair", "Greedy", "Random", "MA", "NSGA2", "RVEA", "SPEA2", "MOEAD"]


def load_matrix():
    import pandas as pd

    frame = pd.read_csv("data/nhanes.csv", usecols=COLS)
    mat = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    keep = np.isfinite(mat).all(axis=1) & (mat >= 0).all(axis=1)
    return mat[keep]


def boxes(mu):
    floors = np.array([0.0, 12.0 * mu[1], 12.0 * mu[2]])
    open_hi = np.array([1e9, 1e9, 1e9])
    cap_hi = np.array([20.0 * mu[0], 1e9, 1e9])
    return {
        "open": (floors, open_hi, "best-item finishes; RandomRepair first on FFG"),
        "cap20": (floors, cap_hi, "best-item stalls, cheap mix fits; NSGA2/RVEA before MA"),
    }


def cheap_mix(mat, lo, hi):
    chosen = []
    total = np.zeros(mat.shape[1])
    for _ in range(12):
        if len(chosen) >= 5 and np.all(total >= lo - 1e-6) and np.all(total <= hi + 1e-6):
            return len(chosen), total
        need = np.maximum(lo - total, 0.0)
        score = mat @ need - 0.5 * mat[:, 0]
        if chosen:
            score[np.asarray(chosen)] = -1e300
        for i in np.argsort(-score)[:500]:
            trial = total + mat[i]
            if np.all(trial <= hi + 1e-6):
                chosen.append(int(i))
                total = trial
                break
        else:
            return None
    return None


def space_of(mat):
    n = mat.shape[0]
    return FoodSpace(
        nutrients=mat.astype(np.float32),
        meal_tags=np.zeros(n, dtype=np.int8),
        categories=np.zeros(n, dtype=np.int32),
        food_ids=np.full(n, 10, dtype=np.int32),
        min_foods=5,
        max_foods=30,
        has_meal_constraint=False,
    )


def target_of(name, lo, hi):
    box = np.column_stack([lo, hi]).astype(np.float32)
    return Target(name, box[:, 0], box[:, 1], list(COLS), np.arange(len(COLS), dtype=np.int32), box)


def describe(mat):
    mu = mat.mean(axis=0)
    print("predictions written before solver results", flush=True)
    print(f"n={len(mat)} means={np.round(mu, 2)}", flush=True)
    built = boxes(mu)
    for name, (lo, hi, predict) in built.items():
        steps = [best_descent(mat, mu, lo, hi, k, max_steps=25) for k in (5, 8)]
        mix = cheap_mix(mat, lo, hi)
        mix_s = "none" if mix is None else f"n={mix[0]} sum={np.round(mix[1], 1)}"
        print(f"{name}: best-item {steps} mix {mix_s} | {predict}", flush=True)
    return mu, built


def _worker(job):
    common.MIN_FOODS = 5
    common.MAX_FOODS = 30
    t1 = time.time()
    status, err = "ok", ""
    try:
        res = run_algorithm(job["algorithm"], job["fs"], job["target"], job["budget"], job["seed"])
    except Exception as exc:  # noqa: BLE001
        status, err = "error", str(exc)
        res = {"fhr": 0.0, "ffg_evals": job["budget"].max_evaluations, "n_evals": 0}
    meta = dict(job["meta"])
    meta.update({
        "FHR": float(res.get("fhr", 0.0)),
        "FFG_evals": res.get("ffg_evals", res.get("n_evals", 0)),
        "n_evals": res.get("n_evals", 0),
        "runtime": time.time() - t1,
        "status": status,
        "error": err,
    })
    return meta


def main():
    mat = load_matrix()
    mu, built = describe(mat)
    if os.environ.get("UNION_MODE", "geometry") != "full":
        return
    import pandas as pd

    reps = int(os.environ.get("UNION_REPS", "10"))
    workers = int(os.environ.get("UNION_WORKERS", "8"))
    budget = RunBudget(
        pop_size=500,
        max_evaluations=int(os.environ.get("UNION_EVALS", "100000")),
        n_generations=10000,
    )
    fs = space_of(mat)
    jobs = []
    for name, (lo, hi, _) in built.items():
        target = target_of(name, lo, hi)
        for alg in ALGOS:
            for rep in range(reps):
                run_seed = make_seed(SEED, "union", 0, name, alg, rep)
                jobs.append({
                    "algorithm": alg, "fs": fs, "target": target, "budget": budget, "seed": run_seed,
                    "meta": {"cell": name, "algorithm": alg, "rep": rep, "seed": run_seed},
                })
    out = os.environ.get("UNION_OUT", "results/raw/union_food.csv")
    partial = out + ".partial.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"jobs={len(jobs)} workers={workers}", flush=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            if i <= 3 or i % 10 == 0 or i == len(jobs):
                print(
                    f"[{i}/{len(jobs)}] {row['cell']:8s} {row['algorithm']:12s} r{row['rep']} "
                    f"FHR={float(row['FHR']):.0f} ffg={row['FFG_evals']} t={row['runtime']:.1f}s "
                    f"{row['status']} {row['error']}",
                    flush=True,
                )
            if i % 10 == 0:
                pd.DataFrame(rows).to_csv(partial, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    if os.path.exists(partial):
        os.remove(partial)
    print("\nmean FHR and evaluations to first hit", flush=True)
    for cell, g in df.groupby("cell"):
        print(cell, flush=True)
        order = g.groupby("algorithm").FFG_evals.mean().sort_values()
        for alg in order.index:
            ga = g[g.algorithm == alg]
            print(f"  {alg:12s} FHR={ga.FHR.mean():.3f}  FFG={ga.FFG_evals.mean():.0f}", flush=True)
    print(f"saved {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
