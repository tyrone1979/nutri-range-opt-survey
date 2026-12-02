#!/usr/bin/env python3
"""Label empty / r-row inversion certificates on all target.csv boxes.

Main path (theory): band scale d_j=max(U-L, mean, eps), then r-row certificate
σ(T)<r·w/C (Prop. multi-inv). Also report raw and mean-normalized controls.

  PYTHONPATH=. python -u scripts/prevalence_certificates.py
  PREVALENCE_LIMIT=200   # optional smoke
  PREVALENCE_TRIES=800   # random S attempts per target
  PREVALENCE_RMAX=8      # max specialist rows in r-row certificate
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import DIVERSITY_WEIGHT, compute_max_categories, get_food_category, load_data

KMIN, KMAX = 5, 30
W = float(DIVERSITY_WEIGHT)
TRIES = int(os.environ.get("PREVALENCE_TRIES", "800"))
LIMIT = int(os.environ.get("PREVALENCE_LIMIT", "0"))  # 0 = all
# Subsample rows for certificate search (full matrix kept only for empty bounds).
ROW_CAP = int(os.environ.get("PREVALENCE_ROWS", "8000"))
RMAX = int(os.environ.get("PREVALENCE_RMAX", "8"))
OUT = Path(os.environ.get("PREVALENCE_OUT", "results/prereg/target_prevalence.json"))
RNG = np.random.default_rng(42)


def _sigma(total: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.maximum(0.0, lo - total).sum() + np.maximum(0.0, total - hi).sum())


def empty_certificate(mat: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict | None:
    """Lemma empty: necessary conditions, including per-cardinality range tests."""
    if np.any(hi < lo):
        return {"kind": "empty", "reason": "U<L"}
    n, m = mat.shape
    col_max = mat.max(axis=0)
    if np.any(lo > KMAX * col_max + 1e-12):
        j = int(np.argmax(lo - KMAX * col_max))
        return {"kind": "empty", "reason": "L>kmax*max", "col": j}
    # Prefix sums of sorted columns: O(n log n) once, then O(1) per k.
    sorted_cols = np.sort(mat, axis=0)
    pref = np.cumsum(sorted_cols, axis=0)
    total = pref[-1]
    k_hi = min(KMAX, n)
    any_k_ok = False
    for k in range(KMIN, k_hi + 1):
        smallest = pref[k - 1]
        largest = total - (pref[n - k - 1] if n - k > 0 else 0.0)
        if np.all(hi + 1e-12 >= smallest) and np.all(lo - 1e-12 <= largest):
            any_k_ok = True
            break
    if not any_k_ok:
        return {"kind": "empty", "reason": "no_k_range_overlaps_box"}
    return None


def _seed_toward_box(mat: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Greedy kmin seed: cover floors with high-deficit foods, then trim ceilings."""
    n, m = mat.shape
    S: list[int] = []
    total = np.zeros(m, dtype=np.float64)
    for _ in range(KMIN):
        below = lo - total
        if not np.any(below > 0):
            # fill with lightest unused
            mass = mat.sum(axis=1)
            for i in np.argsort(mass):
                if int(i) not in S:
                    S.append(int(i))
                    total = total + mat[i]
                    break
            continue
        # pick row maximizing coverage of deficits
        scores = mat @ np.maximum(below, 0.0)
        for i in np.argsort(-scores):
            i = int(i)
            if i not in S:
                S.append(i)
                total = total + mat[i]
                break
    return np.asarray(S, dtype=np.int32)


def _face_repair(
    mat: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    S0: np.ndarray,
    steps: int = 40,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Greedy face walk: delete on excess, add on deficit (fast pool)."""
    n, m = mat.shape
    S = set(map(int, S0.tolist()))
    for _ in range(steps):
        if not (KMIN <= len(S) <= KMAX):
            break
        ind = np.array(sorted(S), dtype=np.int32)
        total = mat[ind].sum(axis=0)
        if _sigma(total, lo, hi) <= 1e-6:
            return ind, total
        above = total - hi
        below = lo - total
        if np.any(above > 1e-12) and len(S) > KMIN:
            best_i, best_g = None, -1.0
            for i in S:
                g = float(np.maximum(0.0, mat[i] * (above > 0)).sum())
                if g > best_g:
                    best_g, best_i = g, i
            if best_i is not None:
                S.remove(best_i)
                continue
        if np.any(below > 1e-12) and len(S) < KMAX:
            pool = RNG.choice(n, size=min(200, n), replace=False)
            best_i, best_g = None, -1.0
            for i in pool:
                if i in S:
                    continue
                g = float(np.maximum(0.0, mat[i] * (below > 0)).sum())
                if g > best_g:
                    best_g, best_i = g, int(i)
            if best_i is not None:
                S.add(best_i)
                continue
        break
    ind = np.array(sorted(S), dtype=np.int32)
    if KMIN <= len(ind) <= KMAX:
        total = mat[ind].sum(axis=0)
        if _sigma(total, lo, hi) <= 1e-6:
            return ind, total
    return None


def find_feasible_S(
    mat: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    tries: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (S, total) if a feasible legal set is found."""
    n = mat.shape[0]
    row_mass = mat.sum(axis=1)
    order = np.argsort(row_mass)
    seed = _seed_toward_box(mat, lo, hi)
    repaired = _face_repair(mat, lo, hi, seed, steps=80)
    if repaired is not None:
        return repaired
    # Hard-floor seeds: top foods on up to 3 tightest columns.
    means = np.maximum(mat.mean(axis=0), 1e-12)
    for j in np.argsort(-(lo / means))[:3]:
        j = int(j)
        S = list(map(int, np.argsort(-mat[:, j])[:KMIN]))
        repaired = _face_repair(mat, lo, hi, np.asarray(S, dtype=np.int32), steps=80)
        if repaired is not None:
            return repaired
    for t in range(tries):
        hi_k = min(KMAX, n)
        k = int(RNG.integers(KMIN, min(KMIN + 12, hi_k) + 1)) if t % 2 == 0 else int(
            RNG.integers(KMIN, hi_k + 1)
        )
        if t % 3 == 0:
            start = int(RNG.integers(0, n))
            idx = order[np.arange(start, start + k) % n]
        else:
            idx = RNG.choice(n, size=k, replace=False)
        total = mat[idx].sum(axis=0)
        if _sigma(total, lo, hi) <= 1e-6:
            return idx.astype(np.int32), total
        repaired = _face_repair(mat, lo, hi, idx.astype(np.int32), steps=50)
        if repaired is not None:
            return repaired
    return None


def _new_cat_pool(light, s_set, used, food_ids):
    out = []
    for i in light:
        i = int(i)
        if i in s_set:
            continue
        cat = get_food_category(int(food_ids[i]))
        if cat in used:
            continue
        out.append(i)
    return out


def find_inversion(
    mat: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    food_ids: np.ndarray,
    thr: float,
    tries: int,
) -> dict | None:
    """r-row certificate: 0 < σ(T) < r·(w/C), T=S∪R, |R|=r new categories."""
    n = mat.shape[0]
    row_mass = mat.sum(axis=1)
    light = np.argsort(row_mass)[: min(n, 800)]
    for _ in range(max(1, min(5, tries // 12))):
        found = find_feasible_S(mat, lo, hi, tries=min(30, tries))
        if found is None:
            continue
        S, total = found
        room = KMAX - len(S)
        if room <= 0:
            continue
        used = {get_food_category(int(food_ids[i])) for i in S}
        s_set = set(map(int, S.tolist()))
        pool = _new_cat_pool(light, s_set, used, food_ids)
        if not pool:
            continue
        # r=1: scan all light new-category rows for mild overshoot.
        for i in pool:
            sig = _sigma(total + mat[i], lo, hi)
            if 0 < sig < thr:
                return {
                    "kind": "inversion",
                    "sigma_T": float(sig),
                    "r": 1,
                    "threshold": float(thr),
                    "w_over_C": float(thr),
                    "|S|": int(len(S)),
                    "specialists": [int(i)],
                }
        # r>=2: grow by repeatedly adding the row with smallest positive σ.
        cur = total.copy()
        specialists: list[int] = []
        taken = set()
        used_r = set(used)
        for r in range(1, min(RMAX, room) + 1):
            best_i, best_sig = None, None
            for i in pool:
                if i in taken:
                    continue
                cat = get_food_category(int(food_ids[i]))
                if cat in used_r:
                    continue
                sig = _sigma(cur + mat[i], lo, hi)
                # Prefer smallest positive overshoot; allow σ=0 only to keep growing.
                if best_sig is None:
                    best_i, best_sig = i, sig
                elif sig > 0 and (best_sig <= 0 or sig < best_sig):
                    best_i, best_sig = i, sig
                elif best_sig <= 0 and sig <= 0 and sig < best_sig:
                    best_i, best_sig = i, sig
            if best_i is None:
                break
            taken.add(best_i)
            used_r.add(get_food_category(int(food_ids[best_i])))
            cur = cur + mat[best_i]
            specialists.append(int(best_i))
            sig = float(_sigma(cur, lo, hi))
            if 0 < sig < r * thr:
                return {
                    "kind": "inversion",
                    "sigma_T": sig,
                    "r": int(r),
                    "threshold": float(r * thr),
                    "w_over_C": float(thr),
                    "|S|": int(len(S)),
                    "specialists": list(specialists),
                }
        # Random r-subsets of the light pool (extra attempts).
        for r in range(2, min(RMAX, room, len(pool)) + 1):
            for _t in range(12):
                pick = RNG.choice(pool, size=r, replace=False)
                cats = [get_food_category(int(food_ids[i])) for i in pick]
                if len(set(cats)) < r:
                    continue
                if any(c in used for c in cats):
                    continue
                sig = _sigma(total + mat[pick].sum(axis=0), lo, hi)
                if 0 < sig < r * thr:
                    return {
                        "kind": "inversion",
                        "sigma_T": float(sig),
                        "r": int(r),
                        "threshold": float(r * thr),
                        "w_over_C": float(thr),
                        "|S|": int(len(S)),
                        "specialists": [int(i) for i in pick],
                    }
    return None


def scale_mean(mat, lo, hi, means):
    scale = np.where(means > 0, means, 1.0)
    return mat / scale, lo / scale, hi / scale


def scale_band(mat, lo, hi, means):
    """Scale by max(bandwidth, column mean) so σ is comparable to w/C."""
    band = np.maximum(hi - lo, 0.0)
    scale = np.maximum(band, np.where(means > 0, means, 1.0))
    scale = np.where(scale > 0, scale, 1.0)
    return mat / scale, lo / scale, hi / scale


def label_one(mat, lo, hi, food_ids, thr, tries):
    empty = empty_certificate(mat, lo, hi)
    if empty:
        return empty
    feas = find_feasible_S(mat, lo, hi, tries=max(tries, 80))
    if feas is None:
        return {"kind": "no_feasible_sampled"}
    inv = find_inversion(mat, lo, hi, food_ids, thr, tries)
    if inv:
        return inv
    return {"kind": "feasible_no_inversion"}


def _aligned_food_ids(n_rows: int) -> np.ndarray:
    """Match load_data row filter; fall back to arange if lengths differ."""
    import pandas as pd
    from common import EATING_TYPE_MAP

    nhanes = pd.read_csv("data/nhanes.csv", low_memory=False, na_values=["", " ", "NA"])
    ft = pd.read_csv("data/food_type.csv")
    ft_best = ft.groupby("food_id")["eating_type"].agg(lambda x: x.value_counts().index[0])
    ft_map = {str(fid): EATING_TYPE_MAP.get(et) for fid, et in ft_best.items()}
    meal = nhanes["food_id"].astype(str).map(ft_map)
    keep = meal.notna()
    ids = pd.to_numeric(nhanes.loc[keep, "food_id"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    if len(ids) != n_rows:
        print(f"food_id align {len(ids)}!={n_rows}; using arange", flush=True)
        return np.arange(n_rows, dtype=np.int32)
    return ids.astype(np.int32)


def main():
    matrix, meal_tags, nutrients, all_targets = load_data(
        "data/nhanes.csv", "data/food_type.csv", "data/target.csv"
    )
    food_ids = _aligned_food_ids(matrix.shape[0])
    # Row subsample for search speed; empty certificate still uses full column max/min.
    if matrix.shape[0] > ROW_CAP:
        pick = np.sort(RNG.choice(matrix.shape[0], size=ROW_CAP, replace=False))
        matrix_s = matrix[pick]
        food_ids_s = food_ids[pick]
        print(f"subsample rows {matrix.shape[0]} -> {ROW_CAP}", flush=True)
    else:
        matrix_s = matrix
        food_ids_s = food_ids
    C = compute_max_categories(food_ids_s)
    thr = W / max(C, 1)
    means = matrix.mean(axis=0)  # full-data means for scaling
    means_s = matrix_s.mean(axis=0)

    targets = all_targets if LIMIT <= 0 else all_targets[:LIMIT]
    print(
        f"targets={len(targets)} n_full={matrix.shape[0]} n_search={matrix_s.shape[0]} "
        f"m={matrix.shape[1]} C={C} w/C={thr:.6g} tries={TRIES}",
        flush=True,
    )

    def bump(d, kind):
        d[kind] = d.get(kind, 0) + 1

    raw_counts: dict[str, int] = {}
    mean_counts: dict[str, int] = {}
    band_counts: dict[str, int] = {}
    rows = []

    for t_i, t in enumerate(targets):
        cols = t["col_idx"]
        mat_full = matrix[:, cols].astype(np.float64)
        mat = matrix_s[:, cols].astype(np.float64)
        lo = t["target_array"][:, 0].astype(np.float64)
        hi = t["target_array"][:, 1].astype(np.float64)
        mu = means[cols].astype(np.float64)
        # Empty + search on the search pool (full-matrix empty sort is too slow
        # and does not help subsample feasibility). Feasibility is scale-invariant.
        lab_raw = label_one(mat, lo, hi, food_ids_s, thr, TRIES)

        mat_m, lo_m, hi_m = scale_mean(mat, lo, hi, mu)
        lab_mean = label_one(mat_m, lo_m, hi_m, food_ids_s, thr, TRIES)

        mat_b, lo_b, hi_b = scale_band(mat, lo, hi, mu)
        lab_band = label_one(mat_b, lo_b, hi_b, food_ids_s, thr, TRIES)

        # If band unresolved, retry once on a larger random pool from full matrix.
        if lab_band["kind"] == "no_feasible_sampled" and matrix.shape[0] > mat.shape[0]:
            big_n = min(matrix.shape[0], max(ROW_CAP * 4, 20000))
            pick2 = np.sort(RNG.choice(matrix.shape[0], size=big_n, replace=False))
            mat2 = matrix[pick2][:, cols].astype(np.float64)
            ids2 = food_ids[pick2]
            mat2b, lo2b, hi2b = scale_band(mat2, lo, hi, mu)
            lab2 = label_one(mat2b, lo2b, hi2b, ids2, thr, max(TRIES, 100))
            if lab2["kind"] != "no_feasible_sampled":
                lab_band = lab2
                # keep raw/mean consistent if we witnessed feasibility on bigger pool
                if lab_raw["kind"] == "no_feasible_sampled":
                    lab_raw = label_one(mat2, lo, hi, ids2, thr, max(TRIES, 100))
                if lab_mean["kind"] == "no_feasible_sampled":
                    mat2m, lo2m, hi2m = scale_mean(mat2, lo, hi, mu)
                    lab_mean = label_one(mat2m, lo2m, hi2m, ids2, thr, max(TRIES, 100))

        bump(raw_counts, lab_raw["kind"])
        bump(mean_counts, lab_mean["kind"])
        bump(band_counts, lab_band["kind"])
        rows.append({
            "idx": int(t["idx"]),
            "nutrients": t["nutrients"],
            "raw": lab_raw,
            "mean_normalized": lab_mean,
            "band_normalized": lab_band,
        })
        if (t_i + 1) % 5 == 0 or t_i == 0 or t_i + 1 == len(targets):
            print(
                f"[{t_i+1}/{len(targets)}] raw={raw_counts} mean={mean_counts} band={band_counts}",
                flush=True,
            )

    n = len(targets)

    def rates(d):
        return {k: v / n for k, v in d.items()}

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "normalization": {
            "main_path": "band",
            "mean_rule": "X,L,U /= column mean of X; mean<=0 -> 1",
            "band_rule": "X,L,U /= max(U-L, column mean, eps)",
            "note": "theory: band σ + r-row σ(T)<r·w/C; mean/raw controls",
            "r_max": RMAX,
            "w": W,
            "C": int(C),
            "w_over_C": thr,
            "kmin": KMIN,
            "kmax": KMAX,
            "tries_per_target": TRIES,
        },
        "n_targets": n,
        "raw_counts": raw_counts,
        "raw_rates": rates(raw_counts),
        "mean_normalized_counts": mean_counts,
        "mean_normalized_rates": rates(mean_counts),
        "band_normalized_counts": band_counts,
        "band_normalized_rates": rates(band_counts),
        "rows": rows,
    }

    def kpi(counts):
        inv = counts.get("inversion", 0)
        feas = counts.get("feasible_no_inversion", 0)
        empty = counts.get("empty", 0)
        unresolved = counts.get("no_feasible_sampled", 0)
        wit = inv + feas
        return {
            "feasible_rate": wit / n,  # witnessed feasible; gate >= 0.70
            "empty_rate": empty / n,
            "unresolved_rate": unresolved / n,  # must be residual
            "inversion_given_feasible": (inv / wit) if wit else None,  # gate >= 0.90
            "gates_ok": bool(
                wit / n >= 0.70
                and unresolved / n <= 0.15
                and (wit == 0 or inv / wit >= 0.90)
            ),
        }

    payload["kpi_band"] = kpi(band_counts)
    payload["kpi_raw"] = kpi(raw_counts)
    payload["kpi_mean"] = kpi(mean_counts)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("wrote", OUT, flush=True)
    print("RAW", payload["raw_rates"], flush=True)
    print("MEAN", payload["mean_normalized_rates"], flush=True)
    print("BAND", payload["band_normalized_rates"], flush=True)
    print("KPI_BAND", payload["kpi_band"], flush=True)


if __name__ == "__main__":
    main()
