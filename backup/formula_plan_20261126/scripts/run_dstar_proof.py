#!/usr/bin/env python3
"""Proof cells for the class-naming rule.

Same Spotify matrix, four boxes chosen so D* falls in each branch:
  zero      lo=0, hi=40*mean. Mean path inside the whole window, D*=0.
  finite    floors 12 and 16 means on energy and acousticness, other ceilings 80 means.
            I=[16,30], D*=11.
  infinite  speech and instrumental floors at 30 means, energy ceiling at 6 means.
            Best-item descent stalls; a 7-song mix is feasible. D*=infinity.
  empty     energy floor at 50 means. 30 songs cannot reach it. F is empty.

Knapsack cb5_00 tight box with the window widened to [5, 70], so the
ceiling at about 62 items falls inside the window. D* stays finite.

Cap check, equal rows, sum of k ones, box [16, 30], start fixed at k=5:
  D*=11. Cap 11 must hit, cap 10 must miss.

DSTAR_MODE=geometry|full
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import common
from benchmark_core import RunBudget, make_seed
from e1_scaling import FoodSpace, Target
from run_benchmark import run_algorithm
from scripts.dstar_lib import mix_witness, worst_descent
from scripts.run_mkp_transfer import load_cb, make_space
from scripts.run_regime_cells import ALL
from simple_baselines import RandomRepair

SEED = 42


def load_spotify():
    cols = ["energy", "acousticness", "speechiness", "instrumentalness"]
    frame = pd.read_csv("data/candidates/spotify/spotify_songs.csv")
    keep = frame[cols].apply(pd.to_numeric, errors="coerce")
    keep = keep[(keep.notna().all(axis=1)) & ((keep >= 0).all(axis=1))]
    return cols, keep.to_numpy(dtype=np.float64)


def space_of(mat, kmin, kmax):
    n = mat.shape[0]
    return FoodSpace(
        nutrients=mat.astype(np.float32),
        meal_tags=np.zeros(n, dtype=np.int8),
        categories=np.zeros(n, dtype=np.int32),
        food_ids=np.arange(n, dtype=np.int32),
        min_foods=kmin,
        max_foods=kmax,
        has_meal_constraint=False,
    )


def target_of(name, cols, lo, hi):
    box = np.column_stack([lo, hi]).astype(np.float32)
    return Target(name, box[:, 0], box[:, 1], list(cols), np.arange(len(cols), dtype=np.int32), box)


def spotify_cases(mat, mu, cols):
    cases = []
    lo = np.zeros(len(cols))
    hi = 40.0 * mu
    cases.append(dict(name="spotify_zero", mat=mat, cols=cols, lo=lo, hi=hi, kmin=5, kmax=30,
                       D="0", predict="all four classes FHR=1; do not rank FFG"))
    lo = np.zeros(len(cols))
    hi = 80.0 * mu
    lo[cols.index("energy")] = 12.0 * mu[cols.index("energy")]
    lo[cols.index("acousticness")] = 16.0 * mu[cols.index("acousticness")]
    cases.append(dict(name="spotify_finite", mat=mat, cols=cols, lo=lo, hi=hi, kmin=5, kmax=30,
                       D="11", predict="class face-directed FFG first (RandomRepair); D*=11"))
    lo = np.zeros(len(cols))
    hi = np.full(len(cols), 1e6)
    lo[cols.index("speechiness")] = 30.0 * mu[cols.index("speechiness")]
    lo[cols.index("instrumentalness")] = 30.0 * mu[cols.index("instrumentalness")]
    hi[cols.index("energy")] = 6.0 * mu[cols.index("energy")]
    cases.append(dict(name="spotify_infinite", mat=mat, cols=cols, lo=lo, hi=hi, kmin=5, kmax=30,
                       D="inf", predict="class keep-and-edit FHR first (MA); face-directed does not finish"))
    lo = np.zeros(len(cols))
    hi = np.full(len(cols), 1e6)
    lo[cols.index("energy")] = 50.0 * mu[cols.index("energy")]
    cases.append(dict(name="spotify_empty", mat=mat, cols=cols, lo=lo, hi=hi, kmin=5, kmax=30,
                       D="empty", predict="all four classes FHR=0"))
    return cases


def knapsack_case():
    prob = load_cb("data/mkp/mknapcb5.txt", 1)[0]
    mat = prob["weight"].astype(np.float64)
    mu = mat.mean(axis=0)
    cap = prob["cap"].astype(np.float64)
    lo = 0.495 * cap
    hi = cap.copy()
    a = lo / mu
    b = hi / mu
    # window [5, 70]: I = [max(5,A), min(70,B)]
    A, B = float(a.max()), float(b.min())
    lo_i, hi_i = max(5.0, A), min(70.0, B)
    dist = max(lo_i - 5.0, 70.0 - hi_i, 0.0) if lo_i <= hi_i else float("inf")
    return dict(
        name="mkp_window70", mat=mat, cols=[f"r{j}" for j in range(mat.shape[1])],
        lo=lo, hi=hi, kmin=5, kmax=70,
        D=f"{dist:.2f}",
        predict=f"A={A:.2f} B={B:.2f} D*={dist:.2f} finite, so face-directed FFG first",
        instance=prob["id"],
    )


def describe(case):
    mat, lo, hi = case["mat"], case["lo"], case["hi"]
    mu = mat.mean(axis=0)
    floors = [j for j in range(mat.shape[1]) if lo[j] > 0]
    if case["name"] == "spotify_infinite":
        finite, _ = worst_descent(mat, mu, lo, hi)
        wit = mix_witness(mat, lo, hi, 2, 3)
        print(
            f"{case['name']}: precomputed best-item descent {len(finite)}/26 "
            f"witness={None if wit is None else wit[0]} | {case['predict']}",
            flush=True,
        )
        return
    if case["name"] == "spotify_empty":
        reachable = float(mat[:, 0].max() * case["kmax"])
        print(
            f"{case['name']}: energy floor {lo[0]:.3f} > max {case['kmax']}-sum {reachable:.3f} | {case['predict']}",
            flush=True,
        )
        return
    print(f"{case['name']}: D*={case['D']} | {case['predict']}", flush=True)


def cap_check():
    """Equal rows. Sum equals cardinality. Box [16, 30]. Start fixed at 5. D*=11."""
    mat = np.ones((400, 1), dtype=np.float64)
    tags = np.zeros(400, dtype=np.int8)
    valid = np.arange(400, dtype=np.int32)
    box = np.array([[16.0, 30.0]], dtype=np.float32)
    print("cap check equal-rows D*=11 start_k=5", flush=True)
    for cap in (11, 10):
        hits = []
        for rep in range(20):
            common.MIN_FOODS = 5
            common.MAX_FOODS = 30
            res = RandomRepair().run(
                mat, tags, valid, box, [0],
                pop_size=20, max_evaluations=5000, n_generations=5000,
                min_foods=5, max_foods=30, has_meal_constraint=False,
                seed=SEED + rep, max_repair_steps=cap, start_k=5,
            )[0]
            hits.append(res["fhr"])
        print(f"  cap={cap} FHR={float(np.mean(hits)):.2f} over {len(hits)}", flush=True)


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
                has_meal_constraint=False, seed=job["seed"], max_repair_steps=26,
            )[0]
        else:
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
    mode = os.environ.get("DSTAR_MODE", "geometry")
    cols, mat = load_spotify()
    mu = mat.mean(axis=0)
    cases = spotify_cases(mat, mu, cols)
    cases.append(knapsack_case())
    print("predictions written before solver results", flush=True)
    for case in cases:
        describe(case)
    if mode == "geometry":
        return
    cap_check()
    if mode == "cap":
        return
    reps = int(os.environ.get("DSTAR_REPS", "10"))
    workers = int(os.environ.get("DSTAR_WORKERS", "12"))
    budget = RunBudget(pop_size=500, max_evaluations=int(os.environ.get("DSTAR_EVALS", "100000")), n_generations=10000)
    jobs = []
    for case in cases:
        fs = space_of(case["mat"], case["kmin"], case["kmax"])
        target = target_of(case["name"], case["cols"], case["lo"], case["hi"])
        for alg in ALL:
            for rep in range(reps):
                run_seed = make_seed(SEED, "dstar", 0, case["name"], alg, rep)
                jobs.append({
                    "algorithm": alg, "fs": fs, "target": target, "budget": budget, "seed": run_seed,
                    "kmin": case["kmin"], "kmax": case["kmax"],
                    "meta": {
                        "cell": case["name"], "D": case["D"], "algorithm": alg,
                        "rep": rep, "seed": run_seed, "kmin": case["kmin"], "kmax": case["kmax"],
                    },
                })
    out = os.environ.get("DSTAR_OUT", "results/raw/dstar_proof.csv")
    partial = out + ".partial.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"jobs={len(jobs)} workers={workers}", flush=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            if i <= 3 or i % 20 == 0 or i == len(jobs):
                print(
                    f"[{i}/{len(jobs)}] {row['cell']:18s} {row['algorithm']:12s} r{row['rep']} "
                    f"FHR={float(row['FHR']):.0f} ffg={row['FFG_evals']} t={row['runtime']:.1f}s "
                    f"{row['status']} {row['error']}",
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
        print(cell, "D*", g["D"].iloc[0], flush=True)
        order = g.groupby("algorithm").FFG_evals.mean().sort_values()
        for alg in order.index:
            ga = g[g.algorithm == alg]
            print(f"  {alg:12s} FHR={ga.FHR.mean():.3f}  FFG={ga.FFG_evals.mean():.0f}", flush=True)
    print(f"saved {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
