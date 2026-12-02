#!/usr/bin/env python3
"""Geometry probe for food, Spotify, and vehicle matrices. No solvers.

Shared sampler: cardinality uniform on 5..30, items without replacement.
Shared box: center at the sampler's expected sum (17.5 times the column mean),
half-width = w * center, w in {0.15, 0.30, 0.45}.

This is not the paper's dietary-interval construction. The same box rule is
used on every matrix so face balance and one-step rates can be compared.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KMIN, KMAX = 5, 30
K_BAR = (KMIN + KMAX) / 2.0  # 17.5
WIDTHS = (0.15, 0.30, 0.45)
N_DRAW = 4000
N_STEP = 200
N_ADD = 30
N_SWAP = 30
SEED = 42


def load_numeric(path: Path, cols: list[str]) -> np.ndarray:
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            vals = []
            ok = True
            for c in cols:
                try:
                    v = float(row[c])
                except (TypeError, ValueError):
                    ok = False
                    break
                if v < 0:
                    ok = False
                    break
                vals.append(v)
            if ok:
                rows.append(vals)
    return np.asarray(rows, dtype=np.float64)


def load_food() -> tuple[np.ndarray, list[str]]:
    import common as cm

    matrix, _, nutrients, _ = cm.load_data(
        "data/nhanes.csv", "data/food_type.csv", "data/target.csv"
    )
    return np.asarray(matrix, dtype=np.float64), list(nutrients)


def box_from_mean(mu: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    center = K_BAR * mu
    half = width * center
    return center - half, center + half


def sample_subset(mat: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    k = int(rng.integers(KMIN, KMAX + 1))
    return rng.choice(mat.shape[0], size=k, replace=False)


def violation(total: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[float, float, float]:
    lower = float(np.maximum(lo - total, 0.0).sum())
    upper = float(np.maximum(total - hi, 0.0).sum())
    return lower, upper, lower + upper


def one_step(mat: np.ndarray, chosen: np.ndarray, lo: np.ndarray, hi: np.ndarray, rng: np.random.Generator):
    base = mat[chosen].sum(axis=0)
    _, _, cv0 = violation(base, lo, hi)
    n = mat.shape[0]
    chosen_set = set(int(i) for i in chosen)

    delete_hit = delete_n = 0
    if chosen.size > KMIN:
        drop = chosen if chosen.size <= 15 else rng.choice(chosen, size=15, replace=False)
        for i in drop:
            total = base - mat[int(i)]
            _, _, cv = violation(total, lo, hi)
            delete_n += 1
            delete_hit += int(cv < cv0 - 1e-8)

    outside = np.setdiff1d(np.arange(n), chosen, assume_unique=False)
    add_hit = add_n = 0
    if chosen.size < KMAX and outside.size:
        cand = rng.choice(outside, size=min(N_ADD, outside.size), replace=False)
        for i in cand:
            total = base + mat[int(i)]
            _, _, cv = violation(total, lo, hi)
            add_n += 1
            add_hit += int(cv < cv0 - 1e-8)

    swap_hit = swap_n = 0
    if outside.size and chosen.size:
        outs = rng.choice(chosen, size=min(N_SWAP, chosen.size), replace=True)
        ins = rng.choice(outside, size=outs.size, replace=False if outside.size >= outs.size else True)
        for o, i in zip(outs, ins):
            if int(i) in chosen_set:
                continue
            total = base - mat[int(o)] + mat[int(i)]
            _, _, cv = violation(total, lo, hi)
            swap_n += 1
            swap_hit += int(cv < cv0 - 1e-8)

    return {
        "delete_hit": delete_hit,
        "delete_n": delete_n,
        "add_hit": add_hit,
        "add_n": add_n,
        "swap_hit": swap_hit,
        "swap_n": swap_n,
    }


def probe(name: str, mat: np.ndarray, cols: list[str]) -> list[dict]:
    mu = mat.mean(axis=0)
    zero = (mat <= 1e-12).mean(axis=0)
    rows = []
    for width in WIDTHS:
        lo, hi = box_from_mean(mu, width)
        rng = np.random.default_rng(SEED)
        counts = {"only_below": 0, "only_above": 0, "both": 0, "inside": 0}
        upper_mass = 0.0
        lower_mass = 0.0
        upper_dominates = 0
        infeasible = []
        for _ in range(N_DRAW):
            chosen = sample_subset(mat, rng)
            total = mat[chosen].sum(axis=0)
            lower, upper, cv = violation(total, lo, hi)
            below = lower > 1e-6
            above = upper > 1e-6
            if below and above:
                counts["both"] += 1
            elif below:
                counts["only_below"] += 1
            elif above:
                counts["only_above"] += 1
            else:
                counts["inside"] += 1
            lower_mass += lower
            upper_mass += upper
            if cv > 1e-6:
                upper_dominates += int(upper > lower)
                if len(infeasible) < N_STEP:
                    infeasible.append(chosen)
        step = {"delete_hit": 0, "delete_n": 0, "add_hit": 0, "add_n": 0, "swap_hit": 0, "swap_n": 0}
        for chosen in infeasible:
            part = one_step(mat, chosen, lo, hi, rng)
            for key in step:
                step[key] += part[key]
        mass = lower_mass + upper_mass
        n_out = N_DRAW - counts["inside"]
        row = {
            "domain": name,
            "n_rows": int(mat.shape[0]),
            "n_cols": int(mat.shape[1]),
            "columns": cols,
            "zero_fraction_mean": float(zero.mean()),
            "width": width,
            "draws": N_DRAW,
            "inside": counts["inside"] / N_DRAW,
            "only_below": counts["only_below"] / N_DRAW,
            "only_above": counts["only_above"] / N_DRAW,
            "both": counts["both"] / N_DRAW,
            "upper_share_of_violation": (upper_mass / mass) if mass > 0 else None,
            "upper_dominates_given_infeasible": (upper_dominates / n_out) if n_out else None,
            "onestep_n": len(infeasible),
            "delete_rate": step["delete_hit"] / step["delete_n"] if step["delete_n"] else None,
            "add_rate": step["add_hit"] / step["add_n"] if step["add_n"] else None,
            "swap_rate": step["swap_hit"] / step["swap_n"] if step["swap_n"] else None,
        }
        pooled_n = step["delete_n"] + step["add_n"] + step["swap_n"]
        pooled_hit = step["delete_hit"] + step["add_hit"] + step["swap_hit"]
        row["onestep_rate"] = pooled_hit / pooled_n if pooled_n else None
        rows.append(row)
        print(
            f"{name} w={width:.2f} inside={row['inside']:.3f} "
            f"below={row['only_below']:.3f} above={row['only_above']:.3f} both={row['both']:.3f} "
            f"upper_share={row['upper_share_of_violation']:.3f} "
            f"del={row['delete_rate']:.3f} add={row['add_rate']:.3f} "
            f"swap={row['swap_rate']:.3f} one={row['onestep_rate']:.3f}"
        )
    return rows


def candidate_csv(name: str) -> Path:
    options = [
        ROOT / "backup/formula_plan_20261126/data/candidates" / name,
        ROOT / "data/candidates" / name,
    ]
    for path in options:
        if path.is_file():
            return path
    raise FileNotFoundError(name)


def main():
    food, food_cols = load_food()
    sp_cols = [
        "energy",
        "acousticness",
        "valence",
        "danceability",
        "speechiness",
        "instrumentalness",
    ]
    vh_cols = ["city08", "co2TailpipeGpm", "displ", "fuelCost08"]
    sp = load_numeric(candidate_csv("spotify/spotify_songs.csv"), sp_cols)
    vh = load_numeric(candidate_csv("fueleconomy/vehicles.csv"), vh_cols)
    out = []
    out.extend(probe("food", food, food_cols))
    out.extend(probe("spotify", sp, sp_cols))
    out.extend(probe("vehicles", vh, vh_cols))
    dest = ROOT / "results/tables/domain_geometry_probe.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
