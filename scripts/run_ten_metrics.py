#!/usr/bin/env python3
"""Record all ten indicators on the formula cells whose populations were not saved.

Prints the already registered hit-rate and first-hit sentences before any
solver runs. The five front indicators have no registered name. This script
does not edit choose_algorithm.py and does not touch a running union_food job.

TEN_MODE=geometry|full
TEN_CELLS=spotify_zero,fleet_band  (default: every cell below)
TEN_REPS=10 TEN_WORKERS=6 TEN_EVALS=100000
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import common
from benchmark_core import RunBudget, make_seed
from common import save_front
from e1_scaling import FoodSpace, Target
from run_benchmark import run_algorithm
from scripts.compute_front_metrics import load_directory
from scripts.derive_three_metrics import best_names
from scripts.run_dstar_proof import knapsack_case, load_spotify, space_of, spotify_cases, target_of
from scripts.run_regime_cells import ALL
from simple_baselines import RandomRepair

SEED = 42
FRONT_ROOT = "results/fronts"
RAW_OUT = "results/raw/ten_metrics.csv"


def fleet_case():
    import pandas as pd

    cols = ["city08", "co2TailpipeGpm", "displ", "fuelCost08"]
    frame = pd.read_csv("data/candidates/fueleconomy/vehicles.csv")
    keep = frame[cols].apply(pd.to_numeric, errors="coerce")
    keep = keep[(keep.notna().all(axis=1)) & ((keep >= 0).all(axis=1))]
    mat = keep.to_numpy(dtype=np.float64)
    mu = mat.mean(axis=0)
    return dict(
        name="fleet_band", mat=mat, cols=cols, lo=10.0 * mu, hi=12.0 * mu,
        kmin=5, kmax=30, meal=False, meal_tags=None,
        predict="mean path inside the window; RandomRepair first on evaluations to the first hit",
    )


def food_cases():
    import pandas as pd

    cols = ["calorie", "protein", "sugar"]
    frame = pd.read_csv("data/nhanes.csv", usecols=["food_id", *cols])
    mat_all = frame[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    keep = np.isfinite(mat_all).all(axis=1) & (mat_all >= 0).all(axis=1)
    mat = mat_all[keep]
    mu = mat.mean(axis=0)
    floors = np.array([0.0, 12.0 * mu[1], 12.0 * mu[2]])
    open_hi = np.array([1e9, 1e9, 1e9])
    cap_hi = np.array([20.0 * mu[0], 1e9, 1e9])
    meal_mat, tags = meal_aligned(frame.loc[keep, "food_id"].to_numpy(), mat)
    cases = [
        dict(name="food_open", mat=mat, cols=cols, lo=floors, hi=open_hi, kmin=5, kmax=30,
             meal=False, meal_tags=None,
             predict="best-item finishes; RandomRepair first on evaluations to the first hit"),
        dict(name="food_cap20", mat=mat, cols=cols, lo=floors, hi=cap_hi, kmin=5, kmax=30,
             meal=False, meal_tags=None,
             predict="best-item stalls and a cheap mix fits; RandomRepair is not first on the first hit"),
    ]
    if tags is not None:
        meal_mu = meal_mat.mean(axis=0)
        meal_lo = np.array([0.0, 12.0 * meal_mu[1], 12.0 * meal_mu[2]])
        meal_hi = np.array([20.0 * meal_mu[0], 1e9, 1e9])
        cases.append(dict(
            name="food_cap20_meal", mat=meal_mat, cols=cols, lo=meal_lo, hi=meal_hi, kmin=5, kmax=30,
            meal=True, meal_tags=tags,
            predict="meal coverage varies, so the hit-rate argument names MA; front indicators have no registered name",
        ))
    else:
        print("food_cap20_meal skipped: meal tags are not aligned", flush=True)
    return cases


def meal_aligned(food_ids: np.ndarray, mat: np.ndarray):
    import pandas as pd

    path = "data/food_type.csv"
    if not os.path.exists(path):
        return None, None
    table = pd.read_csv(path)
    if "food_id" not in table.columns or "eating_type" not in table.columns:
        return None, None
    best = table.groupby(table["food_id"].astype(str))["eating_type"].agg(lambda s: s.value_counts().index[0])
    meal = best.map(common.EATING_TYPE_MAP)
    code = {"breakfast": 0, "lunch": 1, "dinner": 2}
    mapped = pd.Series(food_ids).astype(str).map(lambda fid: code.get(meal.get(fid)))
    known = mapped.notna().to_numpy()
    tags = mapped[known].to_numpy(dtype=np.int8)
    if len(tags) < 30 or len(np.unique(tags)) < 3:
        return None, None
    return mat[known], tags


def as_case(raw, predict):
    return dict(
        name=raw["name"], mat=raw["mat"], cols=raw["cols"], lo=np.asarray(raw["lo"], dtype=np.float64),
        hi=np.asarray(raw["hi"], dtype=np.float64), kmin=int(raw["kmin"]), kmax=int(raw["kmax"]),
        meal=False, meal_tags=None, predict=predict,
    )


def all_cases():
    cols, mat = load_spotify()
    mu = mat.mean(axis=0)
    cases = []
    predicts = {
        "spotify_zero": "every solver hits; do not rank the first hit",
        "spotify_finite": "RandomRepair first on evaluations to the first hit",
        "spotify_infinite": "the registered hit-rate sentence named MA; front indicators have no registered name",
        "spotify_empty": "no feasible solution; every success rate is 0",
    }
    for raw in spotify_cases(mat, mu, cols):
        cases.append(as_case(raw, predicts[raw["name"]]))
    mkp = knapsack_case()
    cases.append(as_case(mkp, "finite distance on the knapsack window; RandomRepair first on the first hit"))
    cases.append(fleet_case())
    cases.extend(food_cases())
    return cases


def space_for(case):
    if case["meal_tags"] is None:
        return space_of(case["mat"], case["kmin"], case["kmax"])
    n = case["mat"].shape[0]
    return FoodSpace(
        nutrients=case["mat"].astype(np.float32),
        meal_tags=case["meal_tags"],
        categories=np.zeros(n, dtype=np.int32),
        food_ids=np.arange(n, dtype=np.int32),
        min_foods=case["kmin"],
        max_foods=case["kmax"],
        has_meal_constraint=True,
    )


def _worker(job):
    common.MIN_FOODS = int(job["kmin"])
    common.MAX_FOODS = int(job["kmax"])
    t1 = time.time()
    status, err = "ok", ""
    try:
        if job["algorithm"] == "RandomRepair" and int(job["kmax"]) > 30:
            fs, target, budget = job["fs"], job["target"], job["budget"]
            res = RandomRepair().run(
                fs.nutrients[:, target.col_idx], fs.meal_tags, fs.food_ids, target.target_array,
                list(range(len(target.nutrient_names))),
                pop_size=budget.pop_size, max_evaluations=budget.max_evaluations,
                n_generations=budget.n_generations, min_foods=fs.min_foods, max_foods=fs.max_foods,
                has_meal_constraint=fs.has_meal_constraint, seed=job["seed"], max_repair_steps=26,
            )[0]
        else:
            res = run_algorithm(job["algorithm"], job["fs"], job["target"], job["budget"], job["seed"])
        objectives = res.pop("objectives", None)
        violation = res.pop("nutrient_violation", None)
        feasible = res.pop("feasible_mask", None)
        if objectives is not None:
            save_front(job["front_path"], objectives, violation, feasible)
    except Exception as e:  # noqa: BLE001
        status, err = "error", str(e)
        res = {"fhr": 0.0, "ffg_evals": job["budget"].max_evaluations, "n_evals": 0,
               "best_fitness": 0.0, "best_violation": float("nan"), "final_fsc": 0,
               "ever_hit": 0.0, "final_hit": 0.0, "measured_pop": 0, "final_fsc_ratio": 0.0}
    meta = dict(job["meta"])
    meta.update({
        "FHR": float(res.get("fhr", 0.0)),
        "ever_hit": float(res.get("ever_hit", res.get("fhr", 0.0))),
        "final_hit": float(res.get("final_hit", 1.0 if float(res.get("final_fsc", 0) or 0) > 0 else 0.0)),
        "FFG_evals": res.get("ffg_evals", res.get("n_evals", 0)),
        "BestFit": res.get("best_fitness", 0.0),
        "best_violation": res.get("best_violation", float("nan")),
        "final_fsc": res.get("final_fsc", 0),
        "measured_pop": res.get("measured_pop", 0),
        "final_fsc_ratio": res.get("final_fsc_ratio", 0.0),
        "n_evals": res.get("n_evals", 0),
        "runtime": time.time() - t1,
        "status": status,
        "error": err,
    })
    return meta


def write_winners(scalar: pd.DataFrame, fronts: pd.DataFrame, path: str) -> None:
    import pandas as pd

    rows = []
    larger = {
        "success_rate": True, "best_fitness": True, "final_fsc": True, "HV": True, "nd_count": True,
        "evals_to_first_feasible": False, "best_violation": False, "IGD_plus": False,
        "epsilon": False, "spacing": False,
    }
    for cell, group in scalar.groupby("cell"):
        specs = {
            "success_rate": group.groupby("algorithm")["FHR"].mean(),
            "best_fitness": group.groupby("algorithm")["BestFit"].mean(),
            "best_violation": group.groupby("algorithm")["best_violation"].mean(),
            "final_fsc": group.groupby("algorithm")["final_fsc"].mean(),
        }
        ok = group[group["FHR"] > 0]
        if ok.empty:
            specs["evals_to_first_feasible"] = pd.Series(dtype=float)
        else:
            specs["evals_to_first_feasible"] = ok.groupby("algorithm")["FFG_evals"].mean()
        if not fronts.empty:
            part = fronts[fronts["cell"] == cell]
            for metric in ("HV", "IGD_plus", "epsilon", "spacing", "nd_count"):
                specs[metric] = part.groupby("algorithm")[metric].mean()
            degenerate = int(part["hv_degenerate"].max()) if len(part) else 0
        else:
            degenerate = 0
        for metric, scores in specs.items():
            names, value = best_names(scores, larger[metric])
            rows.append({
                "cell": cell, "metric": metric, "optimal": names, "value": value,
                "hv_degenerate": degenerate,
            })
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    for _, row in out.iterrows():
        value = "nan" if pd.isna(row["value"]) else f"{row['value']:.4g}"
        mark = " degenerate" if row["metric"] == "HV" and int(row["hv_degenerate"]) else ""
        print(f"{row['cell']:20s} {row['metric']:26s} {row['optimal']:24s} {value}{mark}", flush=True)


def main():
    import pandas as pd

    cases = all_cases()
    chosen = os.environ.get("TEN_CELLS", "").strip()
    if chosen:
        keep = {name.strip() for name in chosen.split(",") if name.strip()}
        cases = [case for case in cases if case["name"] in keep]
    print("predictions written before solver results", flush=True)
    print("front indicators have no registered algorithm name", flush=True)
    for case in cases:
        print(f"{case['name']:20s} {case['predict']}", flush=True)
    if os.environ.get("TEN_MODE", "geometry") != "full":
        return
    reps = int(os.environ.get("TEN_REPS", "10"))
    workers = int(os.environ.get("TEN_WORKERS", "6"))
    budget = RunBudget(
        pop_size=500,
        max_evaluations=int(os.environ.get("TEN_EVALS", "100000")),
        n_generations=10000,
    )
    jobs = []
    for case in cases:
        fs = space_for(case)
        target = target_of(case["name"], case["cols"], case["lo"], case["hi"])
        for alg in ALL:
            for rep in range(reps):
                run_seed = make_seed(SEED, "ten", 0, case["name"], alg, rep)
                front_path = os.path.join(FRONT_ROOT, case["name"], f"{alg}_r{rep}.npz")
                jobs.append({
                    "algorithm": alg, "fs": fs, "target": target, "budget": budget, "seed": run_seed,
                    "kmin": case["kmin"], "kmax": case["kmax"], "front_path": front_path,
                    "meta": {"cell": case["name"], "algorithm": alg, "rep": rep, "seed": run_seed},
                })
    os.makedirs(os.path.dirname(RAW_OUT), exist_ok=True)
    partial = RAW_OUT + ".partial.csv"
    rows = []
    if os.path.exists(partial):
        rows = pd.read_csv(partial).to_dict("records")
    done = {(row["cell"], row["algorithm"], int(row["rep"])) for row in rows if row.get("status") == "ok"}
    t0 = time.time()
    for case in cases:
        cell_jobs = [job for job in jobs if job["meta"]["cell"] == case["name"]
                     and (job["meta"]["cell"], job["meta"]["algorithm"], int(job["meta"]["rep"])) not in done
                     and not os.path.exists(job["front_path"])]
        print(f"{case['name']}: jobs={len(cell_jobs)} workers={workers}", flush=True)
        if not cell_jobs:
            continue
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker, job) for job in cell_jobs]
            for i, fut in enumerate(as_completed(futures), 1):
                row = fut.result()
                rows.append(row)
                if i <= 2 or i % 20 == 0 or i == len(cell_jobs):
                    print(
                        f"[{i}/{len(cell_jobs)}] {row['cell']:20s} {row['algorithm']:12s} r{row['rep']} "
                        f"FHR={float(row['FHR']):.0f} ffg={row['FFG_evals']} t={row['runtime']:.1f}s "
                        f"{row['status']} {row['error']}",
                        flush=True,
                    )
                    pd.DataFrame(rows).to_csv(partial, index=False)
    scalar = pd.DataFrame(rows)
    scalar.to_csv(RAW_OUT, index=False)
    print(f"scalar rows={len(scalar)} saved {time.time() - t0:.0f}s", flush=True)
    fronts = load_directory(FRONT_ROOT)
    fronts.to_csv("results/raw/front_metrics.csv", index=False)
    write_winners(scalar, fronts, "results/raw/ten_metrics_winners.csv")


if __name__ == "__main__":
    main()
