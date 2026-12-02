#!/usr/bin/env python3
"""Cell-level p_F and kappa_A from domain_width_fhr.csv. No solvers."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

B = 100_000
ROWS = Path(__file__).resolve().parents[1] / "results/raw/domain_width_fhr.csv"
ALGOS = ["MA", "NSGA2", "SPEA2", "Greedy", "RandomRepair", "Random"]


def kappa(hits_a: float, hits_r: float, runs: int) -> tuple[float | None, bool]:
    if hits_a <= 0 and hits_r <= 0:
        return None, True
    bound = False
    a = float(hits_a)
    r = float(hits_r)
    if hits_a >= runs:
        a = runs - 0.5
        bound = True
    if hits_r <= 0:
        r = 0.5
        bound = True
    elif hits_r >= runs:
        r = runs - 0.5
        bound = True
    if a <= 0:
        return 0.0, bound
    return math.log(1 - a / runs) / math.log(1 - r / runs), bound


def p_random(hits: float, runs: int) -> tuple[float, str]:
    if hits <= 0:
        pi_u = 1 - 0.05 ** (1 / runs)
        upper = -math.log(1 - pi_u) / B
        return 0.0, f"0 (95% upper {upper:.3e})"
    if hits >= runs:
        p = -math.log(1 - (runs - 0.5) / runs) / B
        return p, f">={p:.3e}"
    p = -math.log(1 - hits / runs) / B
    return p, f"{p:.3e}"


def main() -> None:
    acc: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0])
    with ROWS.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["domain"], float(row["sparsity"]), row["algorithm"])
            acc[key][0] += float(row["FHR"])
            acc[key][1] += 1
    for domain in ("spotify", "vehicles"):
        factors = sorted({k[1] for k in acc if k[0] == domain})
        for factor in factors:
            hits_r, runs = acc[(domain, factor, "Random")]
            _p, text = p_random(hits_r, int(runs))
            print(f"{domain} f={factor} Random {int(hits_r)}/{int(runs)} p_F {text}")
            for algo in ALGOS:
                if algo == "Random":
                    continue
                hits_a, n_a = acc[(domain, factor, algo)]
                value, bound = kappa(hits_a, hits_r, int(n_a))
                shown = "n/a" if value is None else f"{value:.2f}"
                mark = ">=" if bound and value is not None else ""
                print(f"  {algo:12s} {int(hits_a):3d}/{int(n_a)} {mark}{shown}")


if __name__ == "__main__":
    main()
