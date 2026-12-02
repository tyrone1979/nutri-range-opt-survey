#!/usr/bin/env python3
"""Pre-registered check of the SWEVO case lemmas and inversion proposition.

CASE_MODE=prereg|full
CASE_DIR=results/cases
CASE_REPS=30 CASE_WORKERS=6 CASE_EVALS=100000
CASE_FILTER=inverted,empty_equal   (optional)
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SEED = 42
CASE_DIR = Path(os.environ.get("CASE_DIR", "results/cases"))
PREREG = Path(os.environ.get("CASE_PREREG", "results/prereg/case_predictions.json"))
RAW_OUT = Path(os.environ.get("CASE_OUT", "results/raw/case_check.csv"))
FRONT_ROOT = Path(os.environ.get("CASE_FRONT", "results/fronts/cases"))
# One representative per retention class in theory.tex (inversion check).
ALL = ["NSGA2", "RVEA", "MA", "RandomRepair", "Greedy"]


def git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def load_instances():
    meta = json.loads((CASE_DIR / "suite_meta.json").read_text(encoding="utf-8"))
    chosen = os.environ.get("CASE_FILTER", "").strip()
    if chosen:
        keep = {x.strip() for x in chosen.split(",") if x.strip()}
        meta = [m for m in meta if m["case"] in keep or m["name"] in keep]
    out = []
    for m in meta:
        npz = np.load(CASE_DIR / f"{m['name']}.npz")
        out.append({
            **m,
            "mat": npz["mat"].astype(np.float64),
            "lo": npz["lo"].astype(np.float64),
            "hi": npz["hi"].astype(np.float64),
            "food_ids": npz["food_ids"].astype(np.int32),
            "meal_tags": npz["meal_tags"].astype(np.int8),
            "kmin": int(npz["kmin"]),
            "kmax": int(npz["kmax"]),
            "has_meal_constraint": bool(int(npz["has_meal_constraint"])),
            "step_bound": int(npz["step_bound"]) if "step_bound" in npz.files else 20,
        })
    return out


def space_of(inst):
    from e1_scaling import FoodSpace

    n = inst["mat"].shape[0]
    return FoodSpace(
        nutrients=inst["mat"].astype(np.float32),
        meal_tags=inst["meal_tags"],
        categories=np.zeros(n, dtype=np.int32),
        food_ids=inst["food_ids"],
        min_foods=inst["kmin"],
        max_foods=inst["kmax"],
        has_meal_constraint=inst["has_meal_constraint"],
    )


def target_of(inst):
    from e1_scaling import Target

    box = np.column_stack([inst["lo"], inst["hi"]]).astype(np.float32)
    names = [f"c{j}" for j in range(box.shape[0])]
    return Target(inst["name"], box[:, 0], box[:, 1], names, np.arange(box.shape[0], dtype=np.int32), box)


def write_prereg(instances):
    PREREG.parent.mkdir(parents=True, exist_ok=True)
    if PREREG.exists():
        print(f"prereg already exists: {PREREG} (not overwritten)", flush=True)
        return json.loads(PREREG.read_text(encoding="utf-8"))
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head(),
        "reps": int(os.environ.get("CASE_REPS", "30")),
        "evals": int(os.environ.get("CASE_EVALS", "100000")),
        "pop_size": 500,
        "instances": [
            {
                "name": inst["name"],
                "case": inst["case"],
                "kmin": inst["kmin"],
                "kmax": inst["kmax"],
                "step_bound": inst.get("step_bound", 20),
                "eps": inst.get("eps"),
                "b": inst.get("b"),
                "w": inst.get("w"),
                "C": inst.get("C"),
                "predict": inst.get("predict"),
            }
            for inst in instances
        ],
    }
    PREREG.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {PREREG} instances={len(instances)} commit={payload['git_head'][:12]}", flush=True)
    return payload


def _worker(job):
    import common
    from run_benchmark import run_algorithm
    from simple_baselines import RandomRepair

    common.MIN_FOODS = int(job["kmin"])
    common.MAX_FOODS = int(job["kmax"])
    t1 = time.time()
    status, err = "ok", ""
    try:
        if job["algorithm"] == "RandomRepair":
            fs, target, budget = job["fs"], job["target"], job["budget"]
            res = RandomRepair().run(
                fs.nutrients[:, target.col_idx], fs.meal_tags, fs.food_ids, target.target_array,
                list(range(len(target.nutrient_names))),
                pop_size=budget.pop_size, max_evaluations=budget.max_evaluations,
                n_generations=budget.n_generations, min_foods=fs.min_foods, max_foods=fs.max_foods,
                has_meal_constraint=fs.has_meal_constraint, seed=job["seed"],
                max_repair_steps=int(job["step_bound"]),
            )[0]
        else:
            res = run_algorithm(job["algorithm"], job["fs"], job["target"], job["budget"], job["seed"])
        res.pop("objectives", None)
        res.pop("nutrient_violation", None)
        res.pop("feasible_mask", None)
    except Exception as e:  # noqa: BLE001
        status, err = "error", str(e)
        res = {
            "fhr": 0.0, "ffg_evals": job["budget"].max_evaluations, "n_evals": 0,
            "best_fitness": 0.0, "best_violation": float("nan"), "final_fsc": 0,
            "ever_hit": 0.0, "final_hit": 0.0, "measured_pop": 0, "final_fsc_ratio": 0.0,
        }
    meta = dict(job["meta"])
    meta.update({
        "case": job["case"],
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


def main():
    instances = load_instances()
    print("predictions written before solver results", flush=True)
    for inst in instances:
        print(f"{inst['name']:32s} {inst['case']:18s} {inst.get('predict')}", flush=True)
    prereg = write_prereg(instances)
    if os.environ.get("CASE_MODE", "prereg") != "full":
        print("CASE_MODE!=full; stop after prereg", flush=True)
        return

    import pandas as pd
    from benchmark_core import RunBudget, make_seed

    reps = int(os.environ.get("CASE_REPS", str(prereg.get("reps", 30))))
    workers = int(os.environ.get("CASE_WORKERS", "6"))
    budget = RunBudget(
        pop_size=500,
        max_evaluations=int(os.environ.get("CASE_EVALS", "100000")),
        n_generations=10000,
    )
    jobs = []
    for inst in instances:
        fs = space_of(inst)
        target = target_of(inst)
        for alg in ALL:
            for rep in range(reps):
                run_seed = make_seed(SEED, "case", 0, inst["name"], alg, rep)
                jobs.append({
                    "algorithm": alg, "fs": fs, "target": target, "budget": budget,
                    "seed": run_seed, "kmin": inst["kmin"], "kmax": inst["kmax"],
                    "step_bound": inst.get("step_bound", 20), "case": inst["case"],
                    "meta": {
                        "cell": inst["name"], "algorithm": alg, "rep": rep, "seed": run_seed,
                    },
                })

    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(RAW_OUT) + ".partial.csv")
    rows = []
    if partial.exists():
        rows = pd.read_csv(partial).to_dict("records")
    done = {(r["cell"], r["algorithm"], int(r["rep"])) for r in rows if r.get("status") == "ok"}
    t0 = time.time()
    for inst in instances:
        cell_jobs = [
            j for j in jobs
            if j["meta"]["cell"] == inst["name"]
            and (j["meta"]["cell"], j["meta"]["algorithm"], int(j["meta"]["rep"])) not in done
        ]
        print(f"{inst['name']}: jobs={len(cell_jobs)} workers={workers}", flush=True)
        if not cell_jobs:
            continue
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker, j) for j in cell_jobs]
            for i, fut in enumerate(as_completed(futures), 1):
                row = fut.result()
                rows.append(row)
                if i <= 2 or i % 20 == 0 or i == len(cell_jobs):
                    print(
                        f"[{i}/{len(cell_jobs)}] {row['cell']:32s} {row['algorithm']:12s} "
                        f"r{row['rep']} ever={row['ever_hit']:.0f} final={row['final_hit']:.0f} "
                        f"t={row['runtime']:.1f}s {row['status']}",
                        flush=True,
                    )
                    pd.DataFrame(rows).to_csv(partial, index=False)
    scalar = pd.DataFrame(rows)
    scalar.to_csv(RAW_OUT, index=False)
    print(f"saved {RAW_OUT} rows={len(scalar)} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
