#!/usr/bin/env python3
"""Solver runs for the regime cells that the natural boxes do not already cover.

Food natural boxes are (Under, Over)=(1, 1). This script adds
  lower: keep the floors, push every ceiling to at least 30 column-means
  upper: set every floor to 0 and keep the ceilings
Knapsack tight boxes are (1, 0). This script adds
  upper: floors 0, ceilings 12 column-means
  both: half the resources capped at 8 means, half floored at 20 means

  REGIME_DOMAIN=food|mkp REGIME_MODE=geometry|full python scripts/run_regime_cells.py
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from benchmark_core import RunBudget, make_seed
from e1_scaling import FoodSpace, Target, load_nhanes_full, sample_food_space
from run_benchmark import align_target_to_space, load_representative_targets, run_algorithm
from scripts.run_mkp_transfer import load_cb, make_space
from sparsity_ops import empirical_meal_caps, prepare_sparsity_target

SEED = 42
KMIN, KMAX = 5.0, 30.0
ALL = [
    "MA", "NSGA2", "SPEA2", "Greedy", "RandomRepair", "Random",
    "BMOEA", "ACMO-Diet", "RVEA", "NSGA3", "MOEAD", "CTAEA", "AGEMOEA", "SMSEMOA",
]


def indicators(mu, lo, hi):
    mu = np.asarray(mu, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    a = np.zeros(len(mu))
    b = np.full(len(mu), np.inf)
    ok = mu > 1e-8
    a[ok] = lo[ok] / mu[ok]
    b[ok] = hi[ok] / mu[ok]
    a[lo <= 1e-8] = 0.0
    ja, jb = int(np.argmax(a)), int(np.argmin(b))
    under = int(float(a[ja]) > KMIN)
    over = int(float(b[jb]) < KMAX)
    return under, over, float(a[ja]), float(b[jb]), ja, jb


def side_tally(mat, lo, hi, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    n_items = mat.shape[0]
    counts = {"only_below": 0, "only_above": 0, "both": 0, "inside": 0}
    for _ in range(n):
        k = int(rng.integers(int(KMIN), int(KMAX) + 1))
        total = mat[rng.choice(n_items, size=k, replace=False)].sum(axis=0)
        below = bool(np.any(total < lo - 1e-6))
        above = bool(np.any(total > hi + 1e-6))
        if below and above:
            counts["both"] += 1
        elif below:
            counts["only_below"] += 1
        elif above:
            counts["only_above"] += 1
        else:
            counts["inside"] += 1
    return {k: v / n for k, v in counts.items()}


def food_cases():
    import common as cm

    matrix, meal, names, _ = cm.load_data("data/nhanes.csv", "data/food_type.csv", "data/target.csv")
    full = load_nhanes_full()
    full.nutrients = matrix.astype(np.float32)
    full.meal_tags = meal.astype(np.int8)
    full.food_ids = np.arange(len(matrix), dtype=np.int32)
    fs = sample_food_space(full, 10000, seed=SEED)
    fs.min_foods = 5
    fs.max_foods = 30
    mu_all = fs.nutrients.astype(np.float64).mean(axis=0)
    names = list(names)
    raw = []
    for t in load_representative_targets("data/representative_targets.csv", 12):
        at = align_target_to_space(t, names)
        if at is not None and at.n_dims >= 4:
            raw.append(at)
    cases = []
    for tgt in raw[:12]:
        caps = empirical_meal_caps(
            fs.nutrients, tgt.col_idx, fs.food_ids, fs.meal_tags,
            fs.min_foods, fs.max_foods, True,
            n_samples=600, percentile=99.0, seed=SEED + tgt.n_dims,
        )
        arr, _ = prepare_sparsity_target(tgt.target_array, 1.0, caps)
        lo0 = arr[:, 0].astype(np.float64)
        hi0 = arr[:, 1].astype(np.float64)
        cols = np.asarray(tgt.col_idx)
        mu = mu_all[cols]
        # Sum of the 30 largest items: a ceiling no subset in the window can cross.
        top30 = np.sort(fs.nutrients[:, cols].astype(np.float64), axis=0)[-30:].sum(axis=0)
        specs = {
            "lower": (lo0.copy(), np.maximum(hi0, top30)),
            "upper": (np.zeros_like(lo0), hi0.copy()),
        }
        for cell, (lo, hi) in specs.items():
            under, over, amax, bmin, ja, jb = indicators(mu, lo, hi)
            box = np.column_stack([lo, hi]).astype(np.float32)
            target = Target(
                f"{tgt.target_id}_{cell}",
                box[:, 0], box[:, 1], list(tgt.nutrient_names),
                np.asarray(tgt.col_idx, dtype=np.int32), box,
            )
            mat = fs.nutrients[:, tgt.col_idx].astype(np.float64)
            tally = side_tally(mat, lo, hi, seed=SEED + tgt.n_dims)
            names_j = list(tgt.nutrient_names)
            cases.append({
                "domain": "food", "cell": cell, "instance": tgt.target_id,
                "fs": fs, "target": target, "under": under, "over": over,
                "amax": amax, "bmin": bmin,
                "a_name": names_j[ja], "b_name": names_j[jb], "tally": tally,
            })
    return cases


def mkp_cases():
    problems = load_cb("data/mkp/mknapcb5.txt", 10)
    cases = []
    for prob in problems:
        weight = prob["weight"].astype(np.float64)
        mu = weight.mean(axis=0)
        m = weight.shape[1]
        lo_u = np.zeros(m)
        hi_u = 12.0 * mu
        lo_b = np.zeros(m)
        hi_b = np.zeros(m)
        lo_f = np.zeros(m)
        hi_f = np.zeros(m)
        for j in range(m):
            if j < m // 2:
                lo_b[j] = 0.0
                hi_b[j] = 8.0 * mu[j]
                lo_f[j] = 0.0
                hi_f[j] = 12.0 * mu[j]
            else:
                lo_b[j] = 20.0 * mu[j]
                hi_b[j] = 40.0 * mu[j]
                lo_f[j] = 10.0 * mu[j]
                hi_f[j] = 80.0 * mu[j]
        fs = make_space(prob["weight"])
        for cell, lo, hi in (("upper", lo_u, hi_u), ("both", lo_b, hi_b), ("both_feas", lo_f, hi_f)):
            under, over, amax, bmin, ja, jb = indicators(mu, lo, hi)
            box = np.column_stack([lo, hi]).astype(np.float32)
            labels = [f"r{j}" for j in range(m)]
            target = Target(
                f"{prob['id']}_{cell}", box[:, 0], box[:, 1], labels,
                np.arange(m, dtype=np.int32), box,
            )
            tally = side_tally(weight, lo, hi, seed=SEED)
            cases.append({
                "domain": "mkp", "cell": cell, "instance": prob["id"],
                "fs": fs, "target": target, "under": under, "over": over,
                "amax": amax, "bmin": bmin,
                "a_name": labels[ja], "b_name": labels[jb], "tally": tally,
            })
    return cases


def _worker(job):
    t1 = time.time()
    status, err = "ok", ""
    try:
        res = run_algorithm(job["algorithm"], job["fs"], job["target"], job["budget"], job["seed"])
    except Exception as e:  # noqa: BLE001
        status, err = "error", str(e)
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
    domain = os.environ.get("REGIME_DOMAIN", "food")
    mode = os.environ.get("REGIME_MODE", "geometry")
    keep = {c.strip() for c in os.environ.get("REGIME_CELLS", "lower,upper,both").split(",") if c.strip()}
    cases = food_cases() if domain == "food" else mkp_cases()
    cases = [c for c in cases if c["cell"] in keep]
    print(f"domain={domain} cases={len(cases)} mode={mode}", flush=True)
    for case in cases:
        t = case["tally"]
        print(
            f"{case['instance']:8s} {case['cell']:5s} Under={case['under']} Over={case['over']} "
            f"a={case['amax']:.2f}({case['a_name']}) b={case['bmin']:.2f}({case['b_name']}) "
            f"below={t['only_below']:.3f} above={t['only_above']:.3f} "
            f"both={t['both']:.3f} inside={t['inside']:.3f}",
            flush=True,
        )
    if mode != "full":
        return
    reps = int(os.environ.get("REGIME_REPS", "10"))
    workers = int(os.environ.get("REGIME_WORKERS", "4"))
    budget = RunBudget(
        pop_size=500,
        max_evaluations=int(os.environ.get("REGIME_EVALS", "100000")),
        n_generations=10000,
    )
    jobs = []
    for case in cases:
        for alg in ALL:
            for rep in range(reps):
                run_seed = make_seed(SEED, f"regime_{case['cell']}", 0, case["instance"], alg, rep)
                jobs.append({
                    "algorithm": alg,
                    "fs": case["fs"],
                    "target": case["target"],
                    "budget": budget,
                    "seed": run_seed,
                    "meta": {
                        "domain": domain, "cell": case["cell"], "instance": case["instance"],
                        "under": case["under"], "over": case["over"],
                        "algorithm": alg, "rep": rep, "seed": run_seed,
                    },
                })
    out = os.environ.get("REGIME_OUT", f"results/raw/{domain}_regime_cells.csv")
    partial = out + ".partial.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"jobs={len(jobs)} workers={workers}", flush=True)
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            if i <= 5 or i % 10 == 0 or i == len(jobs):
                print(
                    f"[{i}/{len(jobs)}] {row['cell']:5s} {row['algorithm']:12s} {row['instance']} "
                    f"r{row['rep']} FHR={float(row['FHR']):.0f} ffg={row['FFG_evals']} "
                    f"t={row['runtime']:.1f}s {row['status']} {row['error']}",
                    flush=True,
                )
            if i % 20 == 0:
                pd.DataFrame(rows).to_csv(partial, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    if os.path.exists(partial):
        os.remove(partial)
    print("\nmean FHR and evaluations to first hit", flush=True)
    for cell, g in df.groupby("cell"):
        print(cell, flush=True)
        for alg, ga in g.groupby("algorithm"):
            print(f"  {alg:12s} FHR={ga.FHR.mean():.3f}  FFG={ga.FFG_evals.mean():.0f}", flush=True)
    print(f"saved {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
