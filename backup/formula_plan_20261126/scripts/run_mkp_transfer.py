#!/usr/bin/env python3
"""Second-domain check: Chu-Beasley multidimensional knapsack matrices.

Items are rows and resource constraints are columns. The published capacities
are upper bounds only, so the empty set would be feasible. Each resource is
therefore given a two-sided box [c * capacity, capacity]. c is chosen so that
Random's hit rate on the tight box lies near 0.2--0.5. The wide box scales
that box's half-width by 1.5 about its center.

Data: OR-Library mknapcb5 (n=250, m=10). The first 10 problems are tightness 0.25.

  MKP_MODE=pilot MKP_WORKERS=6 python scripts/run_mkp_transfer.py
  MKP_MODE=full  MKP_C=0.35     python scripts/run_mkp_transfer.py
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from benchmark_core import RunBudget, make_seed
from e1_scaling import FoodSpace, Target
from run_benchmark import run_algorithm

DATA = "data/mkp/mknapcb5.txt"
N_TIGHT = 10
ALGOS = ["Random", "Greedy", "RandomRepair", "NSGA2", "SPEA2", "MA"]


def selected_algos():
    raw = os.environ.get("MKP_ALGOS", "").strip()
    if not raw:
        return list(ALGOS)
    return [name.strip() for name in raw.split(",") if name.strip()]
CS = [0.485, 0.490, 0.495]
SEED = 42


def load_cb(path: str, limit: int) -> list[dict]:
    toks = []
    with open(path) as f:
        for line in f:
            toks.extend(line.split())
    it = iter(toks)
    n_prob = int(float(next(it)))
    problems = []
    for k in range(n_prob):
        n = int(float(next(it)))
        m = int(float(next(it)))
        _opt = float(next(it))
        profit = np.array([float(next(it)) for _ in range(n)], dtype=np.float64)
        weight = np.array([float(next(it)) for _ in range(m * n)], dtype=np.float64).reshape(m, n).T
        cap = np.array([float(next(it)) for _ in range(m)], dtype=np.float64)
        problems.append({"id": f"cb5_{k:02d}", "profit": profit, "weight": weight, "cap": cap, "n": n, "m": m})
        if len(problems) >= limit:
            break
    return problems


def make_space(weight: np.ndarray) -> FoodSpace:
    n = weight.shape[0]
    return FoodSpace(
        nutrients=weight.astype(np.float32),
        meal_tags=np.zeros(n, dtype=np.int8),
        categories=np.zeros(n, dtype=np.int32),
        food_ids=np.arange(n, dtype=np.int32),
        min_foods=5,
        max_foods=30,
        has_meal_constraint=False,
    )


def make_target(problem: dict, c: float, wide: bool) -> Target:
    cap = problem["cap"]
    lo = c * cap
    hi = cap.copy()
    if wide:
        center = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo) * 1.5
        lo = np.maximum(center - half, 0.0)
        hi = center + half
    arr = np.column_stack([lo, hi]).astype(np.float32)
    name = problem["id"] + ("_wide" if wide else "_tight")
    cols = np.arange(problem["m"], dtype=np.int32)
    labels = [f"r{j}" for j in range(problem["m"])]
    return Target(name, arr[:, 0], arr[:, 1], labels, cols, arr)


def _worker(job: dict) -> dict:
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


def run_jobs(jobs, workers, out_path):
    rows = []
    partial = out_path + ".partial.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            if i <= 5 or i % 10 == 0 or i == len(jobs):
                print(
                    f"[{i}/{len(jobs)}] {row['algorithm']:12s} {row['instance']} c={row['c']} "
                    f"{row['width']} r{row['rep']} FHR={float(row['FHR']):.0f} "
                    f"ffg={row['FFG_evals']} t={row['runtime']:.1f}s {row['status']} {row['error']}",
                    flush=True,
                )
            if i % 20 == 0:
                pd.DataFrame(rows).to_csv(partial, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    if os.path.exists(partial):
        os.remove(partial)
    return df


def build_jobs(problems, mode, c_fixed, reps):
    budget = RunBudget(
        pop_size=500,
        max_evaluations=int(os.environ.get("MKP_EVALS", "100000")),
        n_generations=10000,
    )
    jobs = []
    if mode == "pilot":
        grid = [(c, False, "Random") for c in CS]
    else:
        grid = [(c_fixed, wide, alg) for wide in (False, True) for alg in selected_algos()]
    for prob in problems:
        fs = make_space(prob["weight"])
        for c, wide, alg in grid:
            tgt = make_target(prob, c, wide)
            width = "wide" if wide else "tight"
            for rep in range(reps):
                run_seed = make_seed(SEED, f"mkp_c{c}_{width}", prob["n"], prob["id"], alg, rep)
                jobs.append({
                    "algorithm": alg,
                    "fs": fs,
                    "target": tgt,
                    "budget": budget,
                    "seed": run_seed,
                    "meta": {
                        "instance": prob["id"], "c": c, "width": width,
                        "algorithm": alg, "rep": rep, "seed": run_seed,
                    },
                })
    return jobs


def summarize_pilot(df: pd.DataFrame) -> None:
    print("\nRandom hit rate by c", flush=True)
    best = None
    for c, g in df.groupby("c"):
        mean = float(g.FHR.mean())
        print(f"  c={float(c):.3f}  FHR={mean:.3f}  n={len(g)}", flush=True)
        if 0.2 <= mean <= 0.5:
            dist = abs(mean - 0.35)
            if best is None or dist < best[0]:
                best = (dist, c, mean)
    if best:
        print(f"recommend MKP_C={best[1]}  FHR={best[2]:.3f}", flush=True)
    else:
        print("no c landed in [0.2, 0.5]", flush=True)


def summarize_full(df: pd.DataFrame) -> None:
    print("\nmean FHR and evaluations to first hit", flush=True)
    for width, g in df.groupby("width"):
        print(width)
        for alg, ga in g.groupby("algorithm"):
            print(f"  {alg:12s} FHR={ga.FHR.mean():.3f}  FFG={ga.FFG_evals.mean():.0f}")


def main():
    mode = os.environ.get("MKP_MODE", "pilot")
    workers = int(os.environ.get("MKP_WORKERS", "6"))
    reps = int(os.environ.get("MKP_REPS", "3" if mode == "pilot" else "10"))
    c_fixed = float(os.environ.get("MKP_C", "0.25"))
    problems = load_cb(DATA, int(os.environ.get("MKP_N", str(N_TIGHT))))
    ratio = problems[0]["cap"] / problems[0]["weight"].sum(axis=0)
    print(
        f"problems={len(problems)} n={problems[0]['n']} m={problems[0]['m']} "
        f"cap/sum={np.round(ratio, 3)} mode={mode} reps={reps}",
        flush=True,
    )
    jobs = build_jobs(problems, mode, c_fixed, reps)
    default_out = "results/raw/mkp_cb_pilot.csv" if mode == "pilot" else "results/raw/mkp_cb_transfer.csv"
    out = os.environ.get("MKP_OUT", default_out)
    print(f"jobs={len(jobs)} workers={workers}", flush=True)
    t0 = time.time()
    df = run_jobs(jobs, workers, out)
    if mode == "pilot":
        summarize_pilot(df)
    else:
        summarize_full(df)
    print(f"saved {out} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
