#!/usr/bin/env python3
"""E2 algorithms with cardinality set by the normal box probability.

k* is the cardinality that maximises the diagonal-normal probability of the
nutrient box. It uses only the food mean, the food variance, and the box.
The same 10k pool, capped boxes, population, and 100k evaluation budget as
configs/e2_full.yaml are kept.

  Random / MA / NSGA2 / SPEA2 : search only at k*
  RepairK : start at k*, delete when over an upper bound, add when under a lower bound,
            staying inside [k*-3, k*+3]
  GreedyK : same directed add/delete, and do not grow past k*+3
"""
from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy

import numpy as np
import pandas as pd

import common as cm
from benchmark_core import RunBudget, make_seed
from e1_scaling import Target, load_nhanes_full, sample_food_space
from parallel_jobs import _empty_res
from run_benchmark import align_target_to_space, load_representative_targets, run_algorithm
from simple_baselines import _finalize
from sparsity_ops import empirical_meal_caps, prepare_sparsity_target

SEED = 42
FACTORS = [1.0, 0.5, 1.5]
ALGOS = ["Random", "RepairK", "GreedyK", "MA", "NSGA2", "SPEA2"]
BASELINE = {
    (0.5, "Random"): 0.0167, (0.5, "RandomRepair"): 0.2417, (0.5, "Greedy"): 0.1083,
    (0.5, "NSGA2"): 0.2667, (0.5, "SPEA2"): 0.1833, (0.5, "MA"): 0.4583,
    (1.0, "Random"): 0.3250, (1.0, "RandomRepair"): 0.7500, (1.0, "Greedy"): 0.5500,
    (1.0, "NSGA2"): 0.9583, (1.0, "SPEA2"): 0.8417, (1.0, "MA"): 0.9917,
    (1.5, "Random"): 0.7250, (1.5, "RandomRepair"): 1.0000, (1.5, "Greedy"): 0.9083,
    (1.5, "NSGA2"): 1.0000, (1.5, "SPEA2"): 0.9833, (1.5, "MA"): 1.0000,
}
_FS = None
_BUDGET = None


def _cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def choose_k_star(mat: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> int:
    mu = mat.mean(axis=0)
    var = np.maximum(mat.var(axis=0, ddof=1), 1e-8)
    best_k, best = 3, -1e300
    for k in range(3, 31):
        scale = np.sqrt(k * var)
        p = _cdf((hi - k * mu) / scale) - _cdf((lo - k * mu) / scale)
        lp = float(np.sum(np.log(np.clip(p, 1e-300, 1.0))))
        if lp > best:
            best, best_k = lp, k
    return best_k


def sample_k(all_valid, meal_tags, k) -> np.ndarray:
    chosen = []
    for m in (0, 1, 2):
        pool = all_valid[meal_tags[all_valid] == m]
        if len(pool) == 0:
            pool = all_valid
        chosen.append(int(np.random.choice(pool)))
    need = int(k) - 3
    if need > 0:
        avail = np.setdiff1d(all_valid, np.array(chosen, dtype=np.int32), assume_unique=False)
        extra = np.random.choice(avail, size=min(need, len(avail)), replace=False)
        chosen.extend(int(x) for x in extra)
    return np.unique(np.array(chosen, dtype=np.int32))


def _run_directed(kind, matrix, meal_tags, all_valid, target_array, col_idx,
                  pop_size, max_evaluations, n_generations, k_star, seed):
    if seed is not None:
        np.random.seed(seed)
    from common import compute_max_categories

    max_categories = compute_max_categories(all_valid)
    lo, hi = target_array[:, 0], target_array[:, 1]
    k_lo = 3 if kind == "greedy" else max(3, int(k_star) - 3)
    k_hi = min(30, int(k_star) + 3)
    population = []
    ffg = ffg_evals = None
    n_evals = 0
    gen = 0

    def totals(ind):
        return matrix[ind][:, col_idx].sum(axis=0)

    while n_evals < max_evaluations and len(population) < pop_size and gen < n_generations:
        gen += 1
        ind = sample_k(all_valid, meal_tags, k_star if kind == "repair" else 3)
        guard = 0
        while n_evals < max_evaluations and guard < 40:
            guard += 1
            t = totals(ind)
            below = lo - t
            above = t - hi
            n_evals += 1
            if np.all(below <= 0) and np.all(above <= 0) and len(ind) >= 3:
                break
            if np.any(above > 0) and len(ind) > k_lo:
                contrib = matrix[ind][:, col_idx]
                score = (contrib * np.maximum(above, 0)).sum(axis=1)
                ind = np.delete(ind, int(np.argmax(score)))
            elif np.any(below > 0) and len(ind) < k_hi:
                need = np.maximum(below, 0)
                cand = np.random.choice(all_valid, size=min(30, len(all_valid)), replace=False)
                gains = (matrix[cand][:, col_idx] * need).sum(axis=1)
                ind = np.unique(np.concatenate([ind, [int(cand[int(np.argmax(gains))])]]))
                n_evals += len(cand)
            else:
                break
        population.append(ind)
        scores, feas, _, _, _ = cm.evaluate_batch(
            [ind], matrix, target_array, col_idx, meal_tags, max_categories, True
        )
        n_evals += 1
        if feas.any() and ffg is None:
            ffg, ffg_evals = gen, n_evals
    if not population:
        population = [sample_k(all_valid, meal_tags, k_star)]
    return _finalize(
        population[:pop_size], matrix, target_array, col_idx, meal_tags, max_categories,
        True, ffg, ffg_evals, n_evals, gen,
    )


def _init(fs, budget):
    global _FS, _BUDGET
    _FS, _BUDGET = fs, budget


def _worker(job):
    global _FS, _BUDGET
    t1 = time.time()
    status, err = "ok", ""
    try:
        fs = copy(_FS)
        fs.min_foods = int(job["k_star"])
        fs.max_foods = int(job["k_star"])
        name = job["algorithm"]
        if name in ("RepairK", "GreedyK"):
            mat = fs.nutrients[:, job["target"].col_idx]
            col = list(range(mat.shape[1]))
            res = _run_directed(
                "repair" if name == "RepairK" else "greedy",
                mat, fs.meal_tags, fs.food_ids, job["target"].target_array, col,
                _BUDGET.pop_size, _BUDGET.max_evaluations, _BUDGET.n_generations,
                job["k_star"], job["seed"],
            )
        else:
            res = run_algorithm(name, fs, job["target"], _BUDGET, job["seed"])
    except Exception as e:  # noqa: BLE001
        status, err = "error", str(e)
        res = _empty_res(_BUDGET)
    meta = dict(job["meta"])
    meta.update({
        "FHR": res.get("fhr", 0.0),
        "BestFit": res.get("best_fitness", 0.0),
        "n_evals": res.get("n_evals", 0),
        "n_foods": res.get("avg_n_foods", 0.0),
        "runtime": time.time() - t1,
        "status": status,
        "error": err,
        "k_star": int(job["k_star"]),
    })
    return meta


def _compare(df: pd.DataFrame) -> None:
    print("\nmean FHR  modified vs E2 baseline", flush=True)
    alias = {"RepairK": "RandomRepair", "GreedyK": "Greedy"}
    for fac in sorted(df.sparsity.unique()):
        print(f"factor {fac}")
        sub = df[df.sparsity == fac]
        for alg, g in sub.groupby("algorithm"):
            base = BASELINE.get((float(fac), alias.get(alg, alg)))
            print(f"  {alg:10s} {g.FHR.mean():.3f}  baseline {base:.3f}  delta {g.FHR.mean()-base:+.3f}  n {len(g)}")


def main():
    t0 = time.time()
    budget = RunBudget(pop_size=500, max_evaluations=int(os.environ.get("CARD_EVALS", "100000")), n_generations=10000)
    workers = int(os.environ.get("CARD_WORKERS", "6"))
    repeats = 1 if os.environ.get("CARD_SMOKE") else 10
    matrix, meal_tags, nutrients, _ = cm.load_data("data/nhanes.csv", "data/food_type.csv", "data/target.csv")
    full = load_nhanes_full()
    full.nutrients = matrix.astype(np.float32)
    full.meal_tags = meal_tags.astype(np.int8)
    full.food_ids = np.arange(len(matrix), dtype=np.int32)
    fs = sample_food_space(full, 10000, seed=SEED)
    targets = []
    for t in load_representative_targets("data/representative_targets.csv", 12):
        at = align_target_to_space(t, nutrients)
        if at is not None and at.n_dims >= 4:
            targets.append(at)
    targets = targets[:12]
    if os.environ.get("CARD_SMOKE"):
        targets = targets[:1]

    jobs = []
    print("k* from diagonal normal box probability", flush=True)
    for fac in FACTORS:
        if os.environ.get("CARD_SMOKE") and fac != 1.0:
            continue
        for tgt in targets:
            caps = empirical_meal_caps(
                fs.nutrients, tgt.col_idx, fs.food_ids, fs.meal_tags,
                5, 30, True, n_samples=600, percentile=99.0, seed=SEED + tgt.n_dims,
            )
            scaled, _ = prepare_sparsity_target(tgt.target_array, fac, caps)
            adj = Target(tgt.target_id, scaled[:, 0], scaled[:, 1], tgt.nutrient_names, tgt.col_idx, scaled)
            k_star = choose_k_star(fs.nutrients[:, tgt.col_idx].astype(np.float64), scaled[:, 0], scaled[:, 1])
            print(f"  f={fac} {tgt.target_id} k*={k_star}", flush=True)
            for alg in ALGOS:
                for rep in range(repeats):
                    run_seed = make_seed(SEED, f"e2_cardwindow_f{fac}", fs.n_foods, tgt.target_id, alg, rep)
                    jobs.append({
                        "algorithm": alg,
                        "seed": run_seed,
                        "target": adj,
                        "k_star": k_star,
                        "meta": {
                            "sparsity": fac, "algorithm": alg, "target_id": tgt.target_id,
                            "rep": rep, "seed": run_seed, "scale": fs.n_foods,
                        },
                    })
    out = "results/raw/e2_cardwindow.csv"
    partial = out + ".partial.csv"
    os.makedirs("results/raw", exist_ok=True)
    print(f"jobs={len(jobs)} workers={workers} evals={budget.max_evaluations}", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(fs, budget)) as pool:
        futures = [pool.submit(_worker, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            rows.append(row)
            if i <= 6 or i % 12 == 0 or i == len(jobs):
                print(
                    f"[{i}/{len(jobs)}] f={row['sparsity']} {row['algorithm']:10s} {row['target_id']} "
                    f"r{row['rep']} FHR={float(row['FHR']):.0f} k*={row['k_star']} "
                    f"t={row['runtime']:.1f}s {row['status']} {row['error']}",
                    flush=True,
                )
            if i % 24 == 0:
                pd.DataFrame(rows).to_csv(partial, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    if os.path.exists(partial):
        os.remove(partial)
    _compare(df)
    print(f"saved {out} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
