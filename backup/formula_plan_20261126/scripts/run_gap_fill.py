#!/usr/bin/env python3
"""Experiments for the three clauses that had no run.

wide    400 ones, box [0, 100], window [5, 30]. Every admissible subset is feasible.
        sigma = 0, so 1/rho^2 = 0.
noisy   normal(1, 0.05), same box and window. 1/rho^2 is printed and is far below 0.01.
singlek 400 ones, box [15.5, 16.5]. Only cardinality 16 is feasible.
swap    thirty 2s and six 8s, cardinality fixed at 6, start is six 2s (sum 12), floor 30.
        Each replacement of a 2 by an 8 adds 6. Three swaps reach 30, two stop at 24.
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
from scripts.run_regime_cells import ALL
from simple_baselines import RandomRepair

SEED = 42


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


def target_of(name, lo, hi):
    box = np.array([[lo, hi]], dtype=np.float32)
    return Target(name, box[:, 0], box[:, 1], ["c0"], np.array([0], dtype=np.int32), box)


def chebyshev(mat, kmin, kmax, lo, hi):
    mu = float(mat[:, 0].mean())
    n = mat.shape[0]
    var = float(mat[:, 0].var(ddof=0))
    worst = 0.0
    detail = (kmin, kmin * mu, 0.0, 0.0, 0.0)
    for k in range(kmin, kmax + 1):
        sigma = np.sqrt(var * k * (n - k) / max(n - 1, 1))
        mean = k * mu
        slack = min(mean - lo, hi - mean)
        if slack < 0:
            bound = np.inf
        elif sigma == 0:
            bound = 0.0
        else:
            bound = (sigma / slack) ** 2
        if bound >= worst:
            worst = bound
            detail = (k, mean, slack, sigma, bound)
    return worst, detail


def swap_check():
    mat = np.concatenate([np.full(30, 2.0), np.full(6, 8.0)])
    mu = float(mat.mean())
    mean_sum = 6 * mu
    gamma = (30.0 - mean_sum) / mu
    tau = 8.0 / mu - 1.0
    acc = 0.0
    d_tau = 0
    while acc < gamma - 1e-9 and d_tau < 6:
        d_tau += 1
        acc += tau
    # Actual start is six 2s, which sit below the mean. Each 2->8 adds 6.
    start = 12.0
    need = 0
    total = start
    while total < 30.0 - 1e-9:
        total += 6.0
        need += 1
    print(
        f"swap: mu={mu:.4f} gamma_from_mean={gamma:.4f} tau_of_8={tau:.4f} "
        f"D_tau={d_tau} acc={acc:.4f} swaps_from_six_2s={need}",
        flush=True,
    )

    def policy(cap):
        hits = 0
        for _ in range(20):
            chosen = [2.0] * 6
            pool = [8.0] * 6
            for _s in range(cap):
                if sum(chosen) >= 30.0 - 1e-9:
                    break
                chosen.remove(2.0)
                chosen.append(pool.pop())
            hits += int(abs(sum(chosen) - (12.0 + 6.0 * min(cap, 6))) < 1e-9 and sum(chosen) >= 30.0 - 1e-9)
        return hits / 20.0

    print(f"  ordered swap cap={need} FHR={policy(need):.2f}", flush=True)
    print(f"  ordered swap cap={need - 1} FHR={policy(need - 1):.2f}", flush=True)

    rng = np.random.default_rng(SEED)
    feas = sum(int(rng.choice(mat, size=6, replace=False).sum() >= 30.0 - 1e-9) for _ in range(2000))
    print(f"  random 6-subset feasible {feas}/2000 = {feas / 2000:.4f}", flush=True)

    common.MIN_FOODS = 6
    common.MAX_FOODS = 6
    tags = np.zeros(len(mat), dtype=np.int8)
    valid = np.arange(len(mat), dtype=np.int32)
    box = np.array([[30.0, 1000.0]], dtype=np.float32)
    hits = []
    for rep in range(20):
        res = RandomRepair().run(
            mat.reshape(-1, 1).astype(np.float32), tags, valid, box, [0],
            pop_size=20, max_evaluations=need, n_generations=need,
            min_foods=6, max_foods=6, has_meal_constraint=False,
            seed=SEED + rep, max_repair_steps=need,
        )[0]
        hits.append(res["fhr"])
    print(f"  RandomRepair budget={need} FHR={float(np.mean(hits)):.2f}", flush=True)


def batch_miss():
    p = 25 / 26
    print("singlek premise, only k=16 feasible, window has 26 cardinalities", flush=True)
    print(f"  P(batch of 500 all miss)={p ** 500:.3e}", flush=True)
    print(f"  P(batch of 13 all miss)={p ** 13:.4f}", flush=True)
    rng = np.random.default_rng(SEED)
    reps = 2000
    m500 = m13 = 0
    for _ in range(reps):
        m500 += int(np.all(rng.integers(5, 31, size=500) != 16))
        m13 += int(np.all(rng.integers(5, 31, size=13) != 16))
    print(f"  simulated miss rate batch500={m500 / reps:.4f} batch13={m13 / reps:.4f}", flush=True)


def build_cases():
    rng = np.random.default_rng(SEED)
    specs = [
        ("wide", np.ones((400, 1)), 0.0, 100.0, 5, 30),
        ("noisy", rng.normal(1.0, 0.05, size=(4000, 1)), 0.0, 100.0, 5, 30),
        ("singlek", np.ones((400, 1)), 15.5, 16.5, 5, 30),
    ]
    out = []
    for name, mat, lo, hi, kmin, kmax in specs:
        mat = np.asarray(mat, dtype=np.float64)
        bound, detail = chebyshev(mat, kmin, kmax, lo, hi)
        k, mean, slack, sigma, b = detail
        print(
            f"{name}: worst 1/rho^2={bound:.6g} at k={k} mean={mean:.3f} slack={slack:.3f} sd={sigma:.4f}",
            flush=True,
        )
        out.append(dict(name=name, mat=mat, lo=lo, hi=hi, kmin=kmin, kmax=kmax, bound=float(bound)))
    return out


def _worker(job):
    common.MIN_FOODS = int(job["kmin"])
    common.MAX_FOODS = int(job["kmax"])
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
        "runtime": time.time() - t1,
        "status": status,
        "error": err,
    })
    return meta


def main():
    print("checked before solvers", flush=True)
    swap_check()
    batch_miss()
    built = build_cases()
    if os.environ.get("GAP_MODE", "full") == "geometry":
        return
    reps = int(os.environ.get("GAP_REPS", "10"))
    workers = int(os.environ.get("GAP_WORKERS", "12"))
    budget = RunBudget(
        pop_size=500,
        max_evaluations=int(os.environ.get("GAP_EVALS", "20000")),
        n_generations=40,
        early_stop_feasible=1,
    )
    jobs = []
    for case in built:
        fs = space_of(case["mat"], case["kmin"], case["kmax"])
        target = target_of(case["name"], case["lo"], case["hi"])
        for alg in ALL:
            for rep in range(reps):
                run_seed = make_seed(SEED, "gap", 0, case["name"], alg, rep)
                jobs.append({
                    "algorithm": alg, "fs": fs, "target": target, "budget": budget, "seed": run_seed,
                    "kmin": case["kmin"], "kmax": case["kmax"],
                    "meta": {"cell": case["name"], "bound": case["bound"], "algorithm": alg, "rep": rep},
                })
    out = os.environ.get("GAP_OUT", "results/raw/gap_fill.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    print(f"jobs={len(jobs)} workers={workers}", flush=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            if i <= 3 or i % 30 == 0 or i == len(jobs):
                print(
                    f"[{i}/{len(jobs)}] {row['cell']:8s} {row['algorithm']:12s} r{row['rep']} "
                    f"FHR={float(row['FHR']):.0f} ffg={row['FFG_evals']} {row['status']} {row['error']}",
                    flush=True,
                )
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print("\nmean FHR and evaluations to first hit", flush=True)
    for cell, g in df.groupby("cell"):
        print(cell, "worst 1/rho^2", g["bound"].iloc[0], flush=True)
        for alg, ga in g.groupby("algorithm"):
            print(f"  {alg:12s} FHR={ga.FHR.mean():.3f}  FFG={ga.FFG_evals.mean():.0f}", flush=True)
    print(f"saved {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
