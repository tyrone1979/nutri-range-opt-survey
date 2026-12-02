#!/usr/bin/env python3
"""Geometry of the two candidate matrices. No solvers."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

KMIN, KMAX = 5, 30
ROOT = Path(__file__).resolve().parents[1]


def load_numeric(path, cols):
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


def gamma_of(a, b):
    best = None
    best_k = None
    for k in range(KMIN, KMAX + 1):
        g = float(np.maximum(a - k, k - b).max())
        if best is None or g < best:
            best, best_k = g, k
    return best, best_k


def describe(name, mat, cols, lo, hi, n_draw=4000, n_repair=200, seed=42):
    mu = mat.mean(axis=0)
    a = np.where(mu > 1e-12, lo / mu, 0.0)
    b = np.where(mu > 1e-12, hi / mu, np.inf)
    a = np.where(lo <= 1e-8, 0.0, a)
    A, B = float(a.max()), float(b.min())
    g, gk = gamma_of(a, b)
    rng = np.random.default_rng(seed)
    n = mat.shape[0]
    counts = np.zeros(4, dtype=np.int32)  # below, above, both, inside
    for _ in range(n_draw):
        k = int(rng.integers(KMIN, KMAX + 1))
        total = mat[rng.choice(n, size=k, replace=False)].sum(axis=0)
        below = bool(np.any(total < lo - 1e-6))
        above = bool(np.any(total > hi + 1e-6))
        counts[(below << 1) | above if False else (2 * below + above)] += 1
    # recount clearly
    counts = {"only_below": 0, "only_above": 0, "both": 0, "inside": 0}
    rng = np.random.default_rng(seed)
    for _ in range(n_draw):
        k = int(rng.integers(KMIN, KMAX + 1))
        total = mat[rng.choice(n, size=k, replace=False)].sum(axis=0)
        below = bool(np.any(total < lo - 1e-6))
        above = bool(np.any(total > hi + 1e-6))
        if below and above:
            counts["both"] += 1
        elif below:
            counts["only_below"] += 1
        elif above:
            counts["only_above"] += 1
        else:
            counts["inside"] += 1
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
    print(
        f"{name}: n={n} A={A:.2f}({cols[int(a.argmax())]}) B={B:.2f}({cols[int(b.argmin())]}) "
        f"gamma={g:.2f}@k={gk} C={int(A > B)} "
        f"below={counts['only_below']/n_draw:.3f} above={counts['only_above']/n_draw:.3f} "
        f"both={counts['both']/n_draw:.3f} inside={counts['inside']/n_draw:.3f} "
        f"repair20={hits}/{n_repair}"
    )


def open_hi(mu, scale=1e6):
    return scale * np.maximum(mu, 1e-6)


def main():
    sp_cols = ["energy", "acousticness", "valence", "danceability", "speechiness", "instrumentalness"]
    sp = load_numeric(ROOT / "data/candidates/spotify/spotify_songs.csv", sp_cols)
    mu = sp.mean(axis=0)
    print("spotify means", dict(zip(sp_cols, np.round(mu, 4))))
    # Conflict candidates: ceiling on energy, floors on heavy tails.
    specs = []
    for b_e in (3, 4, 5):
        for a_ac in (8, 12, 16):
            for a_in in (0, 8, 12):
                lo = np.zeros(len(sp_cols))
                hi = open_hi(mu)
                lo[sp_cols.index("acousticness")] = a_ac * mu[sp_cols.index("acousticness")]
                hi[sp_cols.index("energy")] = b_e * mu[sp_cols.index("energy")]
                if a_in:
                    lo[sp_cols.index("instrumentalness")] = a_in * mu[sp_cols.index("instrumentalness")]
                specs.append((f"sp e<={b_e} ac>={a_ac} in>={a_in}", lo, hi))
    # speech floor instead of instrumental, energy ceiling
    for b_e, a_ac, a_sp in ((4, 12, 8), (3, 10, 6), (4, 8, 10)):
        lo = np.zeros(len(sp_cols))
        hi = open_hi(mu)
        lo[sp_cols.index("acousticness")] = a_ac * mu[sp_cols.index("acousticness")]
        lo[sp_cols.index("speechiness")] = a_sp * mu[sp_cols.index("speechiness")]
        hi[sp_cols.index("energy")] = b_e * mu[sp_cols.index("energy")]
        specs.append((f"sp e<={b_e} ac>={a_ac} sp>={a_sp}", lo, hi))

    vh_cols = ["city08", "co2TailpipeGpm", "displ", "fuelCost08"]
    vh = load_numeric(ROOT / "data/candidates/fueleconomy/vehicles.csv", vh_cols)
    vmu = vh.mean(axis=0)
    print("vehicles means", dict(zip(vh_cols, np.round(vmu, 4))))
    for a, b in ((10, 12), (8, 14), (9, 13), (10, 14)):
        lo = a * vmu
        hi = b * vmu
        specs.append((f"vh [{a},{b}] all4", lo, hi, vh, vh_cols))

    for spec in specs:
        if len(spec) == 3:
            describe(spec[0], sp, sp_cols, spec[1], spec[2])
        else:
            describe(spec[0], spec[3], spec[4], spec[1], spec[2])


if __name__ == "__main__":
    main()
