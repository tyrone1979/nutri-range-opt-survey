#!/usr/bin/env python3
"""Find Spotify boxes for D*=0, finite, infinite-but-feasible, and empty."""
from pathlib import Path

import numpy as np

from scripts.dstar_lib import ROOT, dstar_closed, load_numeric, tau_of, witness_mix, worst_descent

COLS = ["energy", "acousticness", "speechiness", "instrumentalness"]


def report(name, mat, mu, lo, hi, floors):
    info = dstar_closed(mu, lo, hi)
    kind = info["kind"]
    extra = ""
    if kind in ("floor", "ceiling"):
        tau = tau_of(mat, mu, kind, info["j"])
        g = info["gamma"]
        extra = f" tau={tau:.3f} ceil_g/tau={np.ceil(g / tau) if tau > 1e-9 else float('inf')}"
    finite, _ = worst_descent(mat, mu, lo, hi)
    wit = witness_mix(mat, mu, lo, hi, floors)
    nfin = len(finite)
    mx = max(finite) if finite else None
    print(
        f"{name}: kind={kind} A={info['A']:.2f} B={info['B']:.2f} gamma={info['gamma']:.2f} "
        f"closedD={info.get('D', '-')}{extra} descent_ok={nfin}/26 max_steps={mx} witness={wit}",
        flush=True,
    )


def main():
    mat = load_numeric(ROOT / "data/candidates/spotify/spotify_songs.csv", COLS)
    mu = mat.mean(0)
    print("mu", dict(zip(COLS, np.round(mu, 4))))
    # D*=0: every k in 5..30 has k*mu inside
    lo = np.zeros(len(COLS))
    hi = 40.0 * mu
    report("zero", mat, mu, lo, hi, [])

    # finite band like fleet, on spotify
    report("band10-12", mat, mu, 10 * mu, 12 * mu, [])

    # conflict grid: floors on energy and acousticness (anti-aligned), optional tight ceilings elsewhere
    ie, ia = 0, 1
    for ae in (12, 16, 20, 24):
        for aa in (8, 12, 16, 20):
            lo = np.zeros(len(COLS))
            hi = 80.0 * mu
            lo[ie] = ae * mu[ie]
            lo[ia] = aa * mu[ia]
            report(f"e>={ae} ac>={aa}", mat, mu, lo, hi, [ie, ia])

    # same floors plus a ceiling on instrumentalness so adds of some rows are punished
    for ae, aa, bi in ((16, 12, 6), (20, 12, 8), (16, 16, 6), (24, 8, 10)):
        lo = np.zeros(len(COLS))
        hi = 80.0 * mu
        lo[ie] = ae * mu[ie]
        lo[ia] = aa * mu[ia]
        hi[3] = bi * mu[3]
        report(f"e>={ae} ac>={aa} in<={bi}", mat, mu, lo, hi, [ie, ia])

    # likely empty: energy floor near the 30-song maximum and acoustic floor high
    lo = np.zeros(len(COLS))
    hi = 80.0 * mu
    lo[ie] = 40 * mu[ie]
    lo[ia] = 30 * mu[ia]
    report("empty-candidate e>=40 ac>=30", mat, mu, lo, hi, [ie, ia])


if __name__ == "__main__":
    main()
