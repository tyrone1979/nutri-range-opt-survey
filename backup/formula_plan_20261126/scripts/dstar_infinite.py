#!/usr/bin/env python3
"""Conflict boxes where best-item descent stalls, but a low-energy mix is feasible."""
from pathlib import Path

import numpy as np

from scripts.dstar_lib import ROOT, load_numeric, worst_descent

COLS = ["energy", "acousticness", "speechiness", "instrumentalness"]


def mix_witness(mat, lo, hi, ja, jb):
    """Take the lowest-energy songs among the top tail of two floor columns."""
    energy = mat[:, 0]
    def top(j, n=40):
        score = mat[:, j] - 0.8 * energy
        return np.argsort(-score)[:n]

    pool_a, pool_b = top(ja), top(jb)
    for na in range(1, 8):
        for nb in range(1, 8):
            ind = list(dict.fromkeys(list(pool_a[:na]) + list(pool_b[:nb])))
            if not (5 <= len(ind) <= 30):
                continue
            total = mat[ind].sum(0)
            if np.all(total >= lo - 1e-6) and np.all(total <= hi + 1e-6):
                return len(ind), np.round(total, 3)
    return None


def main():
    mat = load_numeric(ROOT / "data/candidates/spotify/spotify_songs.csv", COLS)
    mu = mat.mean(0)
    js, ji = 2, 3
    print("search speech x instrumental x energy ceiling")
    for a_s in (12, 18, 24, 30):
        for a_i in (12, 18, 24, 30):
            for b_e in (3, 4, 6, 8):
                lo = np.zeros(4)
                hi = np.full(4, 1e6)
                lo[js] = a_s * mu[js]
                lo[ji] = a_i * mu[ji]
                hi[0] = b_e * mu[0]
                finite, _ = worst_descent(mat, mu, lo, hi)
                wit = mix_witness(mat, lo, hi, js, ji)
                if len(finite) == 0 and wit is not None:
                    print(f"  INFINITE nonempty sp>={a_s} in>={a_i} e<={b_e} witness_n={wit[0]} sum={wit[1]}", flush=True)
                elif len(finite) == 0 and wit is None and a_s >= 24 and a_i >= 24 and b_e <= 4:
                    print(f"  maybe empty sp>={a_s} in>={a_i} e<={b_e}", flush=True)


if __name__ == "__main__":
    main()
