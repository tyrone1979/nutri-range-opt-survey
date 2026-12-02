#!/usr/bin/env python3
"""Harder Spotify conflicts: repair rate low, but a tail search still finds one."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.probe_candidate_domains import describe, load_numeric, open_hi

ROOT = Path(__file__).resolve().parents[1]
COLS = ["energy", "acousticness", "valence", "danceability", "speechiness", "instrumentalness"]


def main():
    mat = load_numeric(ROOT / "data/candidates/spotify/spotify_songs.csv", COLS)
    mu = mat.mean(axis=0)
    # pairwise corr
    z = (mat - mu) / mat.std(axis=0)
    c = (z.T @ z) / (len(mat) - 1)
    print("corr")
    for i, a in enumerate(COLS):
        for j in range(i + 1, len(COLS)):
            if abs(c[i, j]) >= 0.25:
                print(f"  {a} {COLS[j]} {c[i, j]:.3f}")
    specs = []
    # floors on a pair of anti-aligned columns, ceiling on energy
    pairs = [
        ("speechiness", "instrumentalness"),
        ("energy", "acousticness"),
        ("danceability", "instrumentalness"),
        ("valence", "instrumentalness"),
        ("acousticness", "speechiness"),
    ]
    for x, y in pairs:
        for ax in (8, 12, 16):
            for ay in (8, 12):
                lo = np.zeros(len(COLS))
                hi = open_hi(mu)
                lo[COLS.index(x)] = ax * mu[COLS.index(x)]
                lo[COLS.index(y)] = ay * mu[COLS.index(y)]
                hi[COLS.index("energy")] = 4 * mu[COLS.index("energy")]
                # if energy itself is a floor column, do not also cap it at 4
                if x == "energy" or y == "energy":
                    hi[COLS.index("energy")] = open_hi(mu)[COLS.index("energy")]
                    # cap acousticness if energy is a floor, to force the conflict
                    hi[COLS.index("acousticness")] = 4 * mu[COLS.index("acousticness")]
                specs.append((f"floors {x}>={ax} {y}>={ay}", lo, hi))
    # keep only those we have not essentially seen: run all, repair sample smaller if needed
    for name, lo, hi in specs:
        describe(name, mat, COLS, lo, hi, n_draw=2000, n_repair=80, seed=1)


if __name__ == "__main__":
    main()
