#!/usr/bin/env python3
"""Initialization-distribution feasible frequency and scale-normalized violation.

Compares the meal-seeded reference distribution D with the uniform initializer
used by MA, NSGA-II, and SPEA2, and scores one-step edits under raw and
width-normalized violation. Does not rerun the primary solver campaigns.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

import common as cm
from e1_scaling import load_nhanes_full, sample_food_space
from estimate_feasibility import adjust_sparsity
from run_benchmark import align_target_to_space, load_representative_targets
from sparsity_ops import empirical_meal_caps


def _weights(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    width = np.maximum(hi - lo, 0.0)
    w = np.ones_like(width)
    positive = width > 0
    w[positive] = 1.0 / width[positive]
    return w


def _violations(totals: np.ndarray, lo: np.ndarray, hi: np.ndarray, w: np.ndarray):
    lower = np.maximum(0.0, lo - totals)
    upper = np.maximum(0.0, totals - hi)
    raw = lower + upper
    norm = raw * w
    feasible = raw.sum(axis=1) <= 1e-8
    return lower, upper, raw.sum(axis=1), norm.sum(axis=1), feasible


def _choice_rows(pool: np.ndarray, k: int, m: int, rng: np.random.Generator, forbid: np.ndarray | None):
    """Sample m subsets of size k from pool, optionally forbidding one row per sample."""
    if m == 0 or k == 0:
        return np.zeros((m, 0), dtype=np.int32)
    out = np.empty((m, k), dtype=np.int32)
    step = 2048
    for start in range(0, m, step):
        stop = min(m, start + step)
        b = stop - start
        keys = rng.random((b, pool.size))
        if forbid is not None:
            keys[np.arange(b), forbid[start:stop]] = 2.0
        pick = np.argpartition(keys, k - 1, axis=1)[:, :k]
        out[start:stop] = pool[pick]
    return out


def meal_totals(mat, meal_tags, kmin, kmax, n, rng):
    """Match solution_space_theory._draw: one item per meal class, then distinct extras.

    Extras are drawn with replacement and rejected until the seeded items and
    extras are all distinct, which is the vectorized form of random_individual.
    """
    pools = [np.flatnonzero(meal_tags == m) for m in (0, 1, 2)]
    base = np.column_stack([p[rng.integers(0, len(p), n)] for p in pools]).astype(np.int32)
    lo_extra = max(0, int(kmin) - 3)
    hi_extra = max(lo_extra, min(int(kmax), mat.shape[0]) - 3)
    k = rng.integers(lo_extra, hi_extra + 1, size=n)
    totals = mat[base].sum(axis=1)
    if hi_extra == 0:
        return totals
    mask = np.arange(hi_extra)[None, :] < k[:, None]
    extra = rng.integers(0, mat.shape[0], size=(n, hi_extra))
    sentinel = -1 - np.arange(hi_extra)[None, :]
    todo = np.arange(n)
    guard = 0
    while todo.size and guard < 20:
        guard += 1
        comb = np.concatenate(
            [base[todo], np.where(mask[todo], extra[todo], sentinel)], axis=1
        )
        comb.sort(axis=1)
        bad = todo[(comb[:, 1:] == comb[:, :-1]).any(axis=1)]
        if bad.size:
            extra[bad] = rng.integers(0, mat.shape[0], size=(bad.size, hi_extra))
        todo = bad
    for j in range(hi_extra):
        sel = np.flatnonzero(mask[:, j])
        if sel.size:
            totals[sel] += mat[extra[sel, j]]
    return totals


def uniform_totals(mat, kmin, kmax, n, rng):
    ks = rng.integers(int(kmin), int(kmax) + 1, size=n)
    totals = np.zeros((n, mat.shape[1]), dtype=np.float64)
    pool = np.arange(mat.shape[0], dtype=np.int32)
    for k in range(int(kmin), int(kmax) + 1):
        sel = np.flatnonzero(ks == k)
        if sel.size == 0:
            continue
        extra = _choice_rows(pool, k, sel.size, rng, None)
        totals[sel] = mat[extra].sum(axis=1)
    return totals


def one_step(ind, mat, lo, hi, w, rng):
    ind = np.unique(ind.astype(np.int32))
    base = mat[ind].sum(axis=0)
    pool = np.arange(mat.shape[0], dtype=np.int32)
    outside = np.setdiff1d(pool, ind, assume_unique=False)

    def rates(candidates, mode):
        if candidates.size == 0:
            return (0, 0, 0, 0)
        if mode == "add":
            totals = base + mat[candidates]
        elif mode == "del":
            totals = base - mat[candidates]
        else:
            totals = base - mat[candidates[:, 0]] + mat[candidates[:, 1]]
        lower = np.maximum(0.0, lo - totals)
        upper = np.maximum(0.0, totals - hi)
        raw = (lower + upper).sum(axis=1)
        norm = ((lower + upper) * w).sum(axis=1)
        raw0 = float((np.maximum(0.0, lo - base) + np.maximum(0.0, base - hi)).sum())
        norm0 = float(((np.maximum(0.0, lo - base) + np.maximum(0.0, base - hi)) * w).sum())
        return (
            int(np.sum(raw < raw0 - 1e-8)),
            int(np.sum(norm < norm0 - 1e-8)),
            int(candidates.shape[0]),
            int(candidates.shape[0]),
        )

    add = rng.choice(outside, size=min(20, outside.size), replace=False) if outside.size else np.array([], np.int32)
    delete = rng.choice(ind, size=min(8, ind.size), replace=False) if ind.size else np.array([], np.int32)
    n_sw = min(16, ind.size, outside.size)
    swap = np.column_stack([
        rng.choice(ind, size=n_sw, replace=True),
        rng.choice(outside, size=n_sw, replace=True),
    ]) if n_sw else np.zeros((0, 2), np.int32)
    out = {}
    for name, cand, mode in (("add", add, "add"), ("del", delete, "del"), ("swap", swap, "swap")):
        raw_hit, norm_hit, raw_n, norm_n = rates(cand, mode)
        out[f"{name}_raw_hit"] = raw_hit
        out[f"{name}_norm_hit"] = norm_hit
        out[f"{name}_n"] = raw_n
    return out


def main():
    n_draws = int(os.environ.get("P0_DRAWS", "1000000"))
    factors = tuple(float(x) for x in os.environ.get("P0_FACTORS", "0.5,1.0,1.5").split(",") if x)
    seed0 = 42
    matrix, meal_tags, nutrients, _ = cm.load_data(
        "data/nhanes.csv", "data/food_type.csv", "data/target.csv"
    )
    full = load_nhanes_full()
    full.nutrients = matrix.astype(np.float32)
    full.meal_tags = meal_tags.astype(np.int8)
    full.food_ids = np.arange(len(matrix), dtype=np.int32)
    fs = sample_food_space(full, 10000, seed=seed0)
    mat_full = np.asarray(fs.nutrients, dtype=np.float64)
    positive = mat_full[mat_full > 0]
    scale_ratio = float(np.quantile(positive, 0.99) / max(np.quantile(positive, 0.01), 1e-12))
    targets = load_representative_targets("data/representative_targets.csv", 12)
    rows = []
    step_rows = []
    for t in targets:
        at = align_target_to_space(t, nutrients)
        if at is None:
            continue
        caps = empirical_meal_caps(
            fs.nutrients, at.col_idx, fs.food_ids, fs.meal_tags,
            fs.min_foods, fs.max_foods, True,
            n_samples=600, percentile=99.0, seed=seed0 + at.n_dims,
        )
        mat = mat_full[:, at.col_idx]
        for fac in factors:
            ta, _meta = adjust_sparsity(at.target_array, fac, caps)
            lo = ta[:, 0].astype(np.float64)
            hi = ta[:, 1].astype(np.float64)
            w = _weights(lo, hi)
            digest = int.from_bytes(hashlib.sha256(f"{at.target_id}:{fac}".encode()).digest()[:4], "big")
            rng = np.random.default_rng(seed0 + digest)
            totals = {
                "meal": meal_totals(mat, fs.meal_tags, fs.min_foods, fs.max_foods, n_draws, rng),
                "uniform": uniform_totals(mat, fs.min_foods, fs.max_foods, n_draws, rng),
            }
            for name, total in totals.items():
                lower, upper, raw, norm, feas = _violations(total, lo, hi, w)
                rows.append({
                    "target_id": at.target_id,
                    "f": fac,
                    "distribution": name,
                    "draws": n_draws,
                    "hits": int(feas.sum()),
                    "p_hat": float(feas.mean()),
                    "mean_raw": float(raw.mean()),
                    "mean_norm": float(norm.mean()),
                    "lower_all": float(np.all(lower <= 1e-8, axis=1).mean()),
                    "upper_all": float(np.all(upper <= 1e-8, axis=1).mean()),
                    "spearman_ready_raw": raw[:20000].tolist(),
                    "spearman_ready_norm": norm[:20000].tolist(),
                })
            acc = {k: 0 for k in (
                "add_raw_hit", "add_norm_hit", "add_n",
                "del_raw_hit", "del_norm_hit", "del_n",
                "swap_raw_hit", "swap_norm_hit", "swap_n",
            )}
            found = 0
            attempts = 0
            step_bases = int(os.environ.get("P0_STEP_BASES", "12"))
            while found < step_bases and attempts < max(4000, step_bases * 20):
                attempts += 1
                ind_k = int(rng.integers(fs.min_foods, fs.max_foods + 1))
                # meal-seeded single draw
                base = np.array([rng.choice(np.flatnonzero(fs.meal_tags == m)) for m in (0, 1, 2)], dtype=np.int32)
                extra_n = max(0, ind_k - 3)
                if extra_n:
                    pool = np.setdiff1d(np.arange(mat.shape[0]), base, assume_unique=False)
                    extra = rng.choice(pool, size=extra_n, replace=False)
                    ind = np.concatenate([base, extra])
                else:
                    ind = base
                total = mat[ind].sum(axis=0)
                if np.any(total < lo - 1e-8) or np.any(total > hi + 1e-8):
                    stats = one_step(ind, mat, lo, hi, w, rng)
                    for k, v in stats.items():
                        acc[k] += v
                    found += 1
            step_rows.append({"target_id": at.target_id, "f": fac, **acc, "bases": found})
            meal_hits = rows[-2]["hits"]
            uni_hits = rows[-1]["hits"]
            print(f"{at.target_id} f={fac}: meal {meal_hits}/{n_draws} uniform {uni_hits}/{n_draws}", flush=True)

    # Drop bulky vectors after rank correlation.
    spearman = []
    slim = []
    for row in rows:
        raw = np.asarray(row.pop("spearman_ready_raw"))
        norm = np.asarray(row.pop("spearman_ready_norm"))
        if np.std(raw) > 0 and np.std(norm) > 0:
            spearman.append(float(np.corrcoef(np.argsort(np.argsort(raw)), np.argsort(np.argsort(norm)))[0, 1]))
        slim.append(row)
    out_dir = Path("results/tables")
    stat_dir = Path("results/stats")
    out_dir.mkdir(parents=True, exist_ok=True)
    stat_dir.mkdir(parents=True, exist_ok=True)
    import csv
    with (out_dir / "init_pf_by_target.csv").open("w", newline="") as f:
        fields = list(slim[0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(slim)
    with (out_dir / "cv_norm_onestep.csv").open("w", newline="") as f:
        fields = list(step_rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(step_rows)

    def cell_rate(fac, dist):
        hits = sum(r["hits"] for r in slim if r["f"] == fac and r["distribution"] == dist)
        draws = sum(r["draws"] for r in slim if r["f"] == fac and r["distribution"] == dist)
        return hits, draws, hits / draws

    summary = {"positive_value_p99_over_p01": scale_ratio, "draws_per_target": n_draws, "cells": {}, "spearman_raw_vs_norm_mean": float(np.mean(spearman)) if spearman else None}
    for fac in factors:
        meal = cell_rate(fac, "meal")
        uni = cell_rate(fac, "uniform")
        steps = [r for r in step_rows if r["f"] == fac]
        def rate(hit, n):
            h = sum(r[hit] for r in steps)
            nn = sum(r[n] for r in steps)
            return h / nn if nn else None
        summary["cells"][str(fac)] = {
            "meal_hits": meal[0], "meal_draws": meal[1], "meal_p": meal[2],
            "uniform_hits": uni[0], "uniform_draws": uni[1], "uniform_p": uni[2],
            "add_raw": rate("add_raw_hit", "add_n"),
            "add_norm": rate("add_norm_hit", "add_n"),
            "del_raw": rate("del_raw_hit", "del_n"),
            "del_norm": rate("del_norm_hit", "del_n"),
            "swap_raw": rate("swap_raw_hit", "swap_n"),
            "swap_norm": rate("swap_norm_hit", "swap_n"),
        }
    (stat_dir / "INIT_PF_AND_CVNORM.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
