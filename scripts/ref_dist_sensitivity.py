"""Reference-distribution sensitivity for the SWEVO feasibility coordinate.

D1 meal-class seeded + uniform cardinality: published 200k probe
    (results live in the pre-formula backup table init_pf_by_target.csv).
D2 uniform cardinality, uniform items, no meal seed: same table.
D3 uniform on the cardinality-bounded decision space X:
    P(k) proportional to C(N, k) for k in [Kmin, Kmax], then a uniform k-subset.
    This is not uniform on {0,1}^N.

Solver campaigns are not rerun. Feasible hit rates are read from the primary
E2 records and compared with each distribution's feasible frequency.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backup" / "pre_formula_plan_20261124" / "root_scripts"))

import common as cm
from e1_scaling import load_nhanes_full, sample_food_space
from estimate_feasibility import adjust_sparsity
from run_benchmark import align_target_to_space, load_representative_targets
from sparsity_ops import empirical_meal_caps

BACKUP = ROOT / "backup" / "pre_formula_plan_20261124"
OUT = ROOT / "manuscript" / "swevo" / "revision_data"
ALGOS = ["MA", "NSGA-II", "NSGA2", "SPEA2", "Greedy", "RandomRepair", "Random"]


def log_binom(n: int, k: int) -> float:
    if k <= 0 or k >= n:
        return 0.0
    a = np.arange(1, k + 1, dtype=np.float64)
    return float(np.sum(np.log(n - k + a) - np.log(a)))


def cardinal_mass(n: int, kmin: int, kmax: int) -> tuple[np.ndarray, np.ndarray]:
    ks = np.arange(kmin, kmax + 1)
    logc = np.array([log_binom(n, int(k)) for k in ks])
    logc -= logc.max()
    p = np.exp(logc)
    p /= p.sum()
    return ks, p


def cardinal_totals(mat, kmin, kmax, n, rng):
    ks_support, p = cardinal_mass(mat.shape[0], kmin, kmax)
    ks = rng.choice(ks_support, size=n, p=p)
    totals = np.zeros((n, mat.shape[1]), dtype=np.float64)
    pool = np.arange(mat.shape[0], dtype=np.int32)
    for k in ks_support:
        sel = np.flatnonzero(ks == k)
        if sel.size == 0:
            continue
        rows = _choice_rows(pool, int(k), int(sel.size), rng, None)
        totals[sel] = mat[rows].sum(axis=1)
    return totals, ks_support, p


def _rank(v):
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v), dtype=float)
    ranks[order] = np.arange(1, len(v) + 1, dtype=float)
    # average ties
    vals = v[order]
    i = 0
    while i < len(v):
        j = i + 1
        while j < len(v) and vals[j] == vals[i]:
            j += 1
        if j > i + 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return None, int(m.sum())
    rx, ry = _rank(x[m]), _rank(y[m])
    if np.std(rx) == 0 or np.std(ry) == 0:
        return None, int(m.sum())
    return float(np.corrcoef(rx, ry)[0, 1]), int(m.sum())


def kendall(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    if n < 3:
        return None, n
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(x[j] - x[i]) * np.sign(y[j] - y[i])
            if s > 0:
                conc += 1
            elif s < 0:
                disc += 1
    denom = conc + disc
    if denom == 0:
        return None, n
    return float((conc - disc) / denom), n


def read_dicts(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_dicts(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def col(rows, key, cast=float):
    return np.array([cast(r[key]) for r in rows])


def main():
    n_draws = int(__import__("os").environ.get("D3_DRAWS", "200000"))
    OUT.mkdir(parents=True, exist_ok=True)
    published = read_dicts(BACKUP / "results" / "tables" / "init_pf_by_target.csv")

    matrix, meal_tags, nutrients, _ = cm.load_data(
        "data/nhanes.csv", "data/food_type.csv", "data/target.csv"
    )
    full = load_nhanes_full()
    full.nutrients = matrix.astype(np.float32)
    full.meal_tags = meal_tags.astype(np.int8)
    full.food_ids = np.arange(len(matrix), dtype=np.int32)
    fs = sample_food_space(full, 10000, seed=42)
    mat_full = np.asarray(fs.nutrients, dtype=np.float64)
    ks, pmass = cardinal_mass(fs.n_foods, fs.min_foods, fs.max_foods)
    print("D3 cardinality mass, top:", list(zip(ks[-3:].tolist(), np.round(pmass[-3:], 6).tolist())), flush=True)
    print("P(k=Kmax)=", float(pmass[-1]), "N", fs.n_foods, flush=True)

    targets = load_representative_targets("data/representative_targets.csv", 12)
    rows = []
    seed0 = 42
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
        for fac in (0.5, 1.0, 1.5):
            ta, _meta = adjust_sparsity(at.target_array, fac, caps)
            lo = ta[:, 0].astype(np.float64)
            hi = ta[:, 1].astype(np.float64)
            digest = int.from_bytes(hashlib.sha256(f"D3:{at.target_id}:{fac}".encode()).digest()[:4], "big")
            rng = np.random.default_rng(10_000 + digest)
            totals, _, _ = cardinal_totals(mat, fs.min_foods, fs.max_foods, n_draws, rng)
            _lower, _upper, raw, _norm, feas = _violations(totals, lo, hi, np.ones_like(lo))
            rows.append({
                "target_id": at.target_id,
                "f": fac,
                "distribution": "cardinal",
                "draws": n_draws,
                "hits": int(feas.sum()),
                "p_hat": float(feas.mean()),
                "mean_raw": float(raw.mean()),
            })
            print(f"{at.target_id} f={fac}: cardinal {int(feas.sum())}/{n_draws}", flush=True)

    write_dicts(OUT / "d3_cardinal_pf.csv", rows)
    d3_index = {(r["target_id"], float(r["f"])): r for r in rows}

    wide = []
    grouped = defaultdict(dict)
    for r in published:
        grouped[(r["target_id"], float(r["f"]))][r["distribution"]] = r
    for (tid, fac), dists in sorted(grouped.items()):
        rec = {"target_id": tid, "f": fac}
        for name, r in dists.items():
            rec[f"hits_{name}"] = int(r["hits"])
            rec[f"p_{name}"] = float(r["p_hat"])
            rec[f"raw_{name}"] = float(r["mean_raw"])
        d3r = d3_index.get((tid, fac))
        if d3r:
            rec["hits_cardinal"] = int(d3r["hits"])
            rec["p_cardinal"] = float(d3r["p_hat"])
            rec["raw_cardinal"] = float(d3r["mean_raw"])
        wide.append(rec)

    e2 = read_dicts(BACKUP / "results" / "raw" / "e2_sparsity_full.csv")
    algos_seen = sorted({r["algorithm"] for r in e2})
    print("algorithms", algos_seen, flush=True)
    name_map = {"NSGA2": "NSGA-II", "NSGA-II": "NSGA-II"}
    keep = {"MA", "NSGA-II", "SPEA2", "Greedy", "RandomRepair", "Random"}
    sums = defaultdict(lambda: [0.0, 0])
    for r in e2:
        algo = name_map.get(r["algorithm"], r["algorithm"])
        if algo not in keep:
            continue
        key = (float(r["sparsity"]), r["target_id"], algo)
        sums[key][0] += float(r["FHR"])
        sums[key][1] += 1
    fhr_w = {}
    for (fac, tid, algo), (s, n) in sums.items():
        fhr_w.setdefault((fac, tid), {"target_id": tid, "f": fac})[algo] = s / n
    for rec in wide:
        hit = fhr_w.get((rec["f"], rec["target_id"]), {})
        for algo in keep:
            rec[algo] = hit.get(algo, float("nan"))
        ea = [rec[a] for a in ("MA", "NSGA-II", "SPEA2")]
        rec["fhr_ea"] = float(np.nanmean(ea))
    write_dicts(OUT / "ref_dist_by_target.csv", wide)

    summary = {
        "draws_d1_d2": 200000,
        "draws_d3": n_draws,
        "N": int(fs.n_foods),
        "kmin": int(fs.min_foods),
        "kmax": int(fs.max_foods),
        "p_kmax": float(pmass[-1]),
        "p_k_top": {str(int(k)): float(v) for k, v in zip(ks[-4:], pmass[-4:])},
        "note": "D3 is uniform on X = {x in {0,1}^N : Kmin <= ||x||_0 <= Kmax}, not on {0,1}^N.",
        "widths": {},
    }
    by_f = defaultdict(list)
    for rec in wide:
        by_f[rec["f"]].append(rec)
    for fac, g in by_f.items():
        block = {"n_targets": len(g)}
        for a, b in (("meal", "uniform"), ("meal", "cardinal"), ("uniform", "cardinal")):
            pa, pb = col(g, f"p_{a}"), col(g, f"p_{b}")
            rho, n = spearman(pa, pb)
            tau, _ = kendall(pa, pb)
            both = (col(g, f"hits_{a}", int) + col(g, f"hits_{b}", int)) > 0
            rho_pos, n_pos = spearman(pa[both], pb[both])
            block[f"spearman_p_{a}_{b}"] = rho
            block[f"kendall_p_{a}_{b}"] = tau
            block[f"spearman_p_{a}_{b}_uncensored_pair"] = rho_pos
            block[f"n_uncensored_pair_{a}_{b}"] = n_pos
            rho_raw, _ = spearman(col(g, f"raw_{a}"), col(g, f"raw_{b}"))
            block[f"spearman_raw_{a}_{b}"] = rho_raw
        for dist in ("meal", "uniform", "cardinal"):
            rho, _n = spearman(col(g, f"p_{dist}"), col(g, "fhr_ea"))
            hits = col(g, f"hits_{dist}", int)
            block[f"spearman_p_{dist}_fhr_ea"] = rho
            block[f"targets_with_hits_{dist}"] = int(np.sum(hits > 0))
            block[f"total_hits_{dist}"] = int(hits.sum())
        block["kappa"] = {}
        for dist in ("meal", "uniform", "cardinal"):
            hits = int(col(g, f"hits_{dist}", int).sum())
            draws = n_draws * len(g) if dist == "cardinal" else 200000 * len(g)
            p_pool = hits / draws
            block["kappa"][dist] = {"pooled_p": p_pool}
            if p_pool <= 0:
                continue
            for algo in ("MA", "NSGA-II", "SPEA2", "RandomRepair", "Greedy", "Random"):
                pi = float(np.nanmean(col(g, algo)))
                pi = min(max(pi, 0.5 / (10 * 12)), 1 - 0.5 / (10 * 12))
                kappa = float(np.log(1 - pi) / (1e5 * np.log(1 - p_pool)))
                block["kappa"][dist][algo] = kappa
        summary["widths"][str(fac)] = block

    mc = read_dicts(BACKUP / "results" / "tables" / "solution_space_mc_e2.csv")
    fhr_lookup = {(rec["f"], rec["target_id"]): rec for rec in wide}

    def band_of(p):
        if not np.isfinite(p) or p <= 0:
            p = 3.7e-9
        pb = p * 1e5
        if pb < 0.1:
            return "low"
        if pb > 10:
            return "high"
        return "intermediate"

    band_groups = defaultdict(list)
    for r in mc:
        fac = float(r["factor"])
        hit = fhr_lookup.get((fac, r["target_id"]), {})
        band_groups[(fac, band_of(float(r["p_hat"])))].append((float(r["p_hat"]), hit))
    bands = []
    for (fac, bname), items in sorted(band_groups.items()):
        ea = np.array([h.get("fhr_ea", np.nan) for _, h in items], dtype=float)
        ma = np.array([h.get("MA", np.nan) for _, h in items], dtype=float)
        rnd = np.array([h.get("Random", np.nan) for _, h in items], dtype=float)
        ps = np.array([p for p, _ in items], dtype=float)
        bands.append({
            "f": fac,
            "band": bname,
            "n_targets": len(items),
            "median_p": float(np.median(ps)),
            "mean_fhr_ea": None if np.all(np.isnan(ea)) else float(np.nanmean(ea)),
            "mean_fhr_MA": None if np.all(np.isnan(ma)) else float(np.nanmean(ma)),
            "mean_fhr_Random": None if np.all(np.isnan(rnd)) else float(np.nanmean(rnd)),
            "n_fhr_ea_at_least_0.95": int(np.nansum(ea >= 0.95)),
        })
    summary["bands_B1e5"] = bands
    ceiling = []
    by_fhr = defaultdict(list)
    for rec in wide:
        by_fhr[rec["f"]].append(rec)
    for fac, g in by_fhr.items():
        ea = col(g, "fhr_ea")
        rnd = col(g, "Random")
        ceiling.append({
            "f": fac,
            "n_targets": len(g),
            "n_ea_ge_0.95": int(np.sum(ea >= 0.95)),
            "n_ea_le_0.5": int(np.sum(ea <= 0.5)),
            "n_random_zero": int(np.sum(rnd == 0)),
            "mean_ea": float(np.nanmean(ea)),
        })
    summary["ceiling"] = ceiling

    reps = read_dicts(ROOT / "data" / "representative_targets.csv")
    sizes = [int(r["cluster_size"]) for r in reps]
    summary["clusters"] = {
        "n": len(reps),
        "cluster_size_min": min(sizes),
        "cluster_size_max": max(sizes),
        "cluster_size_sum": sum(sizes),
        "sizes": sizes,
    }
    (OUT / "ref_dist_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    # Local import path for the probe helpers. reviewer_p0_probes is not a package.
    probe_path = ROOT / "backup" / "pre_formula_plan_20261124" / "scripts" / "reviewer_p0_probes.py"
    import importlib.util
    spec = importlib.util.spec_from_file_location("reviewer_probe", probe_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["reviewer_probe"] = mod
    spec.loader.exec_module(mod)
    meal_totals = mod.meal_totals
    uniform_totals = mod.uniform_totals
    _choice_rows = mod._choice_rows
    _violations = mod._violations
    main()
