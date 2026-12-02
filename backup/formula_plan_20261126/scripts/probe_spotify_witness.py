#!/usr/bin/env python3
"""Find a Spotify conflict that short repair misses but a mixed tail still hits."""
from pathlib import Path

import numpy as np

from scripts.probe_candidate_domains import describe, load_numeric, open_hi

ROOT = Path(__file__).resolve().parents[1]
COLS = ["energy", "acousticness", "valence", "danceability", "speechiness", "instrumentalness"]


def witness(mat, lo, hi, speech_i, inst_i):
    # lowest-energy songs among the top tail of each floor column
    score_s = mat[:, speech_i] - 0.5 * mat[:, 0]
    score_i = mat[:, inst_i] - 0.5 * mat[:, 0]
    top_s = np.argsort(-score_s)[:8]
    top_i = np.argsort(-score_i)[:8]
    for ns in range(2, 7):
        for ni in range(2, 7):
            ind = list(dict.fromkeys(list(top_s[:ns]) + list(top_i[:ni])))
            if not (5 <= len(ind) <= 30):
                continue
            total = mat[ind].sum(axis=0)
            if np.all(total >= lo - 1e-6) and np.all(total <= hi + 1e-6):
                return len(ind), total
    return None


def main():
    mat = load_numeric(ROOT / "data/candidates/spotify/spotify_songs.csv", COLS)
    mu = mat.mean(axis=0)
    si, ii = COLS.index("speechiness"), COLS.index("instrumentalness")
    for a_s, a_i, b_e in (
        (20, 20, 8), (24, 24, 10), (30, 30, 12), (20, 30, 8),
        (16, 20, 6), (24, 16, 8), (30, 20, 10), (40, 20, 12),
        (20, 40, 12), (30, 30, 8), (24, 24, 8),
    ):
        lo = np.zeros(len(COLS))
        hi = open_hi(mu)
        lo[si] = a_s * mu[si]
        lo[ii] = a_i * mu[ii]
        hi[0] = b_e * mu[0]
        hit = witness(mat, lo, hi, si, ii)
        describe(
            f"sp>={a_s} in>={a_i} e<={b_e} witness={hit is not None}",
            mat, COLS, lo, hi, n_draw=1500, n_repair=100, seed=2,
        )
        if hit:
            n, total = hit
            print(f"    witness n={n} sum/mu={(total / mu).round(2)}")


if __name__ == "__main__":
    main()
