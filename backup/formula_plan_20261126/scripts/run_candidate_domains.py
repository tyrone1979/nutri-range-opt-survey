#!/usr/bin/env python3
"""Validate the (gamma, C) rule on the two candidate matrices.

Spotify conflict (pre-registered from the geometry probe):
  floors at 12 column-means on speechiness and instrumentalness,
  energy ceiling at 4 column-means, other bounds open.
  A>B so C=1 and gamma>0, uniform inside rate is 0, but a 20-step
  repair already succeeds on roughly one start in eight. Prediction:
  hit rate saturates and RandomRepair is first on evaluations to first hit.

Vehicle band:
  every column in [10, 12] column-means. gamma<0, C=0, inside rate
  about 0.02. Prediction: hit rate saturates, RandomRepair first on
  evaluations to first hit.

CAND_MODE=geometry|full python scripts/run_candidate_domains.py
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_core import RunBudget, make_seed
from e1_scaling import FoodSpace, Target
from run_benchmark import run_algorithm
from scripts.run_regime_cells import ALL, indicators, side_tally

SEED = 42
KMIN, KMAX = 5, 30


def load_numeric(path, cols):
    frame = pd.read_csv(path)
    keep = frame[cols].apply(pd.to_numeric, errors="coerce")
    keep = keep[keep.notna().all(axis=1) & (keep >= 0).all(axis=1)]
    return keep.to_numpy(dtype=np.float64)


def make_fs(mat):
    n = mat.shape[0]
    return FoodSpace(
        nutrients=mat.astype(np.float32),
        meal_tags=np.zeros(n, dtype=np.int8),
        categories=np.zeros(n, dtype=np.int32),
        food_ids=np.arange(n, dtype=np.int32),
        min_foods=KMIN,
        max_foods=KMAX,
        has_meal_constraint=False,
    )


def repair_rate(mat, lo, hi, n_repair=200, seed=0):
    rng = np.random.default_rng(seed)
    n = mat.shape[0]
    hits = 0
    for _ in range(n_repair):
        k = int(rng.integers(KMIN, KMAX + 1))
        ind = rng.choice(n, size=k, replace=False).tolist()
        ok = False
        for _s in range(20):
            idx = np.asarray(ind, dtype=np.int32)
            total = mat[idx].sum(axis=0)
            below = lo - total
            above = total - hi
            if np.all(below <= 1e-6) and np.all(above <= 1e-6):
                ok = True
                break
            if np.any(above > 1e-6) and len(ind) > KMIN:
                score = (mat[idx] * np.maximum(above, 0)).sum(axis=1)
                ind.pop(int(np.argmax(score)))
            elif np.any(below > 1e-6) and len(ind) < KMAX:
                need = np.maximum(below, 0)
                cand = rng.choice(n, size=min(30, n), replace=False)
                gains = (mat[cand] * need).sum(axis=1)
                pick = int(cand[int(np.argmax(gains))])
                if pick not in ind:
                    ind.append(pick)
            else:
                break
        hits += int(ok)
    return hits, n_repair


def cases():
    root = Path("data/candidates")
    out = []
    sp_cols = ["energy", "acousticness", "valence", "danceability", "speechiness", "instrumentalness"]
    sp = load_numeric(root / "spotify" / "spotify_songs.csv", sp_cols)
    mu = sp.mean(axis=0)
    lo = np.zeros(len(sp_cols))
    hi = np.full(len(sp_cols), 1e6) * np.maximum(mu, 1e-6)
    lo[sp_cols.index("speechiness")] = 12.0 * mu[sp_cols.index("speechiness")]
    lo[sp_cols.index("instrumentalness")] = 12.0 * mu[sp_cols.index("instrumentalness")]
    hi[sp_cols.index("energy")] = 4.0 * mu[sp_cols.index("energy")]
    out.append(("spotify", "conflict", sp, sp_cols, lo, hi))

    vh_cols = ["city08", "co2TailpipeGpm", "displ", "fuelCost08"]
    vh = load_numeric(root / "fueleconomy" / "vehicles.csv", vh_cols)
    vmu = vh.mean(axis=0)
    out.append(("fleet", "band", vh, vh_cols, 10.0 * vmu, 12.0 * vmu))

    built = []
    for domain, cell, mat, cols, lo, hi in out:
        mu_now = mat.mean(axis=0)
        under, over, amax, bmin, ja, jb = indicators(mu_now, lo, hi)
        a = np.where(lo <= 1e-8, 0.0, lo / np.maximum(mu_now, 1e-12))
        b = hi / np.maximum(mu_now, 1e-12)
        gamma = min(float(np.maximum(a - k, k - b).max()) for k in range(KMIN, KMAX + 1))
        box = np.column_stack([lo, hi]).astype(np.float32)
        target = Target(
            f"{domain}_{cell}", box[:, 0], box[:, 1], list(cols),
            np.arange(len(cols), dtype=np.int32), box,
        )
        tally = side_tally(mat, lo, hi, n=3000, seed=SEED)
        hits, trials = repair_rate(mat, lo, hi, n_repair=200, seed=SEED)
        built.append({
            "domain": domain, "cell": cell, "instance": f"{domain}_{cell}",
            "fs": make_fs(mat), "target": target,
            "under": under, "over": over, "amax": amax, "bmin": bmin,
            "a_name": cols[ja], "b_name": cols[jb], "tally": tally,
            "gamma": gamma, "C": int(amax > bmin),
            "repair_hits": hits, "repair_trials": trials,
        })
    return built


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
    mode = os.environ.get("CAND_MODE", "geometry")
    built = cases()
    print("pre-registered prediction:", flush=True)
    print("  spotify conflict C=1 gamma>0 but 20-step repair often hits -> FHR saturates, RandomRepair first on FFG", flush=True)
    print("  fleet band gamma<0 -> FHR saturates, RandomRepair first on FFG", flush=True)
    for case in built:
        t = case["tally"]
        print(
            f"{case['instance']:16s} Under={case['under']} Over={case['over']} "
            f"A={case['amax']:.2f}({case['a_name']}) B={case['bmin']:.2f}({case['b_name']}) "
            f"gamma={case['gamma']:.2f} C={case['C']} "
            f"below={t['only_below']:.3f} above={t['only_above']:.3f} "
            f"both={t['both']:.3f} inside={t['inside']:.3f} "
            f"repair20={case['repair_hits']}/{case['repair_trials']}",
            flush=True,
        )
    if mode != "full":
        return
    reps = int(os.environ.get("CAND_REPS", "10"))
    workers = int(os.environ.get("CAND_WORKERS", "8"))
    budget = RunBudget(
        pop_size=500,
        max_evaluations=int(os.environ.get("CAND_EVALS", "100000")),
        n_generations=10000,
    )
    jobs = []
    for case in built:
        for alg in ALL:
            for rep in range(reps):
                run_seed = make_seed(SEED, "candidate", 0, case["instance"], alg, rep)
                jobs.append({
                    "algorithm": alg,
                    "fs": case["fs"],
                    "target": case["target"],
                    "budget": budget,
                    "seed": run_seed,
                    "meta": {
                        "domain": case["domain"], "cell": case["cell"],
                        "instance": case["instance"],
                        "under": case["under"], "over": case["over"],
                        "gamma": case["gamma"], "C": case["C"],
                        "algorithm": alg, "rep": rep, "seed": run_seed,
                    },
                })
    out = os.environ.get("CAND_OUT", "results/raw/candidate_domains.csv")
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
                    f"[{i}/{len(jobs)}] {row['instance']:16s} {row['algorithm']:12s} "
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
    for inst, g in df.groupby("instance"):
        print(inst, flush=True)
        order = g.groupby("algorithm").FFG_evals.mean().sort_values()
        for alg in order.index:
            ga = g[g.algorithm == alg]
            print(f"  {alg:12s} FHR={ga.FHR.mean():.3f}  FFG={ga.FFG_evals.mean():.0f}", flush=True)
    print(f"saved {out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
