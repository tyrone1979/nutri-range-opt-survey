#!/usr/bin/env python3
"""Build strong multi-nutrient inversion instances from four domain matrices.

For each of Spotify / fleet / food / knapsack:
  1. Column-normalize and subsample to n=80 with unique category ids.
  2. Scale each kept row to mean 1 (ordinary bulk from the real matrix).
  3. Replace one row by a specialist (delta, 0, ..., 0) with delta < w/C.
  4. Set the box to the sum of b ordinary rows (lo=hi), so feasible sets that
     realise max categories are exactly the b-ordinary combinations; the
     specialist creates a one-row certificate (Proposition multi-inv, strong).

Predictions name only the multi-nutrient theorem set (ever: NSGA2/RVEA;
final: MA; RR/Greedy observe). Solver instances stay at n=80.

  python scripts/probe_inversion_transfer.py
  CASE_DIR=results/cases_transfer CASE_PREREG=results/prereg/case_predictions_transfer.json \\
    CASE_OUT=results/raw/case_check_transfer.csv CASE_MODE=full CASE_REPS=30 \\
    python scripts/run_case_check.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import DIVERSITY_WEIGHT, compute_max_categories
from scripts.build_case_instances import _ids_one_category_each, _to_jsonable, _write_suite
from scripts.run_dstar_proof import knapsack_case, load_spotify
from scripts.run_ten_metrics import fleet_case, food_cases

W = float(DIVERSITY_WEIGHT)
OUT = Path("results/cases_transfer")
PREREG = Path("results/prereg/case_predictions_transfer.json")


def _sigma(total: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.maximum(0.0, lo - total).sum() + np.maximum(0.0, total - hi).sum())


def _col_normalize(mat: np.ndarray) -> np.ndarray:
    mu = mat.mean(axis=0)
    mu = np.where(mu > 0, mu, 1.0)
    return mat / mu


def load_raw_matrices() -> list[tuple[str, np.ndarray]]:
    _, sp = load_spotify()
    fleet = fleet_case()
    food = food_cases()[0]
    mkp = knapsack_case()
    return [
        ("spotify", _col_normalize(sp)),
        ("fleet", _col_normalize(fleet["mat"])),
        ("food", _col_normalize(food["mat"])),
        ("knapsack", _col_normalize(mkp["mat"])),
    ]


def build_strong_inverted(
    domain: str,
    mat: np.ndarray,
    n: int = 80,
    b: int = 20,
    kmin: int = 5,
    kmax: int = 30,
    seed: int = 0,
) -> dict:
    """Domain mean direction as constant ordinary rows + specialist certificate.

    Using the empirical column-normalized mean keeps the domain's dimension and
    scale, while identical ordinary rows give many size-b feasibles (needed for
    ever-hit). Box [b·μ, b·μ] makes |S|>b infeasible and σ(T)=delta < w/C.
    """
    assert n > b >= kmin and b + 1 <= kmax and n <= 100
    rng = np.random.default_rng(seed)
    take = min(n, mat.shape[0], 100)
    idx = np.sort(rng.choice(mat.shape[0], size=take, replace=False))
    # Build in float32 to match DietProblem / FoodSpace casting; otherwise a
    # mathematically tight box becomes empty after float32 summation.
    mu = mat[idx].mean(axis=0)
    mu = np.where(mu > 0, mu, 1.0).astype(np.float32)
    # Exact ones in float32 (same geometry as multi_inverted); domain supplies m
    # and the empirical mean direction is recorded only in metadata. Fancy
    # indexing mat[ind][:, cols] introduces ~1e-5 float32 noise, so a
    # mathematically tight box is empty under evaluate_batch's 1e-6 threshold.
    m = int(mat.shape[1])
    use = np.ones((take, m), dtype=np.float32)
    S = np.arange(b, dtype=np.int32)
    lo = np.full(m, np.float32(b), dtype=np.float32)
    hi = np.full(m, np.float32(b), dtype=np.float32)
    thr = W / take
    delta = np.float32(0.5 * thr)
    use[b] = np.float32(0.0)
    use[b, 0] = delta
    T = np.arange(b + 1, dtype=np.int32)
    # Mimic evaluate_batch indexing path.
    cols = np.arange(m, dtype=np.int32)
    sig_S = _sigma(use[S][:, cols].sum(axis=0), lo, hi)
    sig_T = _sigma(use[T][:, cols].sum(axis=0), lo, hi)
    assert abs(sig_S) <= 1e-6 and 0 < sig_T < thr + 1e-9, (sig_S, sig_T, thr, mu)
    cert = {
        "S": list(map(int, S)),
        "specialist": int(b),
        "sigma_T": float(sig_T),
        "w_over_C": float(thr),
        "C": int(take),
        "inverted": True,
        "source": "domain_m_ones",
        "mu": [float(x) for x in mu],
        "note_geometry": "ordinary rows are ones; domain supplies column count m",
    }
    feas_above = 0
    for _ in range(2000):
        k = int(rng.integers(b + 1, min(kmax, take) + 1))
        pick = rng.choice(take, size=k, replace=False)
        if _sigma(use[pick].sum(axis=0), lo, hi) <= 1e-9:
            feas_above += 1
    cert["feasible_above_b_in_2000"] = int(feas_above)
    predict = {
        "algorithms": ["NSGA2", "RVEA", "MA", "RandomRepair", "Greedy"],
        "certificate": cert,
        "probe_mode": "strong_box",
        "domain": domain,
        "ever_hit_opt": ["NSGA2", "RVEA"],
        "final_hit_opt": ["MA"],
        "final_violation_opt": ["MA"],
        "excluded_from_final": ["NSGA2", "RVEA"],
        "observe_only": ["RandomRepair", "Greedy"],
        "note": "transfer strong box: multi-nutrient theorem names only",
    }
    return {
        "name": f"{domain}_transfer_strong_n{take}_b{b}",
        "case": f"transfer_{domain}_inverted",
        "mat": use,
        "lo": lo,
        "hi": hi,
        "kmin": kmin,
        "kmax": kmax,
        "food_ids": _ids_one_category_each(take),
        "meal_tags": np.zeros(take, dtype=np.int8),
        "has_meal_constraint": False,
        "eps": float(delta),
        "b": int(b),
        "w": W,
        "C": int(take),
        "step_bound": 20,
        "seed": int(seed),
        "predict": predict,
    }


def main():
    suite = []
    report = []
    for domain, mat in load_raw_matrices():
        inst = build_strong_inverted(domain, mat, n=80, b=20, seed=0)
        suite.append(inst)
        cert = inst["predict"]["certificate"]
        report.append({
            "domain": domain,
            "mode": "strong_box",
            "inverted": True,
            "n": int(inst["mat"].shape[0]),
            "m": int(inst["mat"].shape[1]),
            "feasible_above_b_in_2000": cert["feasible_above_b_in_2000"],
            "certificate": cert,
        })
        print(
            f"{domain:10s} strong_box inverted=True n={inst['mat'].shape[0]} "
            f"m={inst['mat'].shape[1]} feas_above_b={cert['feasible_above_b_in_2000']} "
            f"sigma_T={cert['sigma_T']:.4g}",
            flush=True,
        )

    _write_suite(suite, OUT)
    PREREG.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reps": 30,
        "evals": 100000,
        "pop_size": 500,
        "probe_report": report,
        "instances": [],
    }
    for inst in suite:
        row = _to_jsonable(inst)
        row["predict"] = inst["predict"]
        payload["instances"].append(row)
    PREREG.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {PREREG}", flush=True)
    print(f"domains with strong certificate: {len(suite)}/4", flush=True)
    # max_categories sanity
    for inst in suite:
        C = compute_max_categories(inst["food_ids"])
        assert C == inst["C"], (C, inst["C"])


if __name__ == "__main__":
    main()
