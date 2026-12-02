"""Refit the E5 binomial comparison of design factors vs log10 p_F.

p_F is estimated from Random runs only. The response never includes those runs.
The published fit uses MA, NSGA-II, and SPEA2, pooled within each (N, m, f) cell.
A second fit adds RandomRepair and still excludes Random.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

CSV = Path(__file__).resolve().parents[1] / "backup" / "pre_formula_plan_20261124" / "results" / "raw" / "e5_synthetic_5mat.csv"
B = 1e5
EA3 = {"MA", "NSGA2", "NSGA-II", "SPEA2"}
EA4 = EA3 | {"RandomRepair"}


def rate(p, n):
    return min(max(p, 0.5 / n), 1 - 0.5 / n)


def load():
    rows = []
    with CSV.open(newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            if rec["algorithm"] == "BMOEA":
                continue
            rows.append(rec)
    return rows


def cells(rows, responders):
    groups = defaultdict(list)
    for rec in rows:
        key = (int(rec["scale"]), int(rec["dim"]), float(rec["sparsity"]))
        groups[key].append(rec)
    out = []
    for (N, m, f), g in sorted(groups.items()):
        rand = [r for r in g if r["algorithm"] == "Random"]
        resp = [r for r in g if r["algorithm"] in responders]
        h = sum(float(r["FHR"]) > 0 for r in rand)
        n = len(rand)
        hits = sum(float(r["FHR"]) > 0 for r in resp)
        log_pf = math.log10(-math.log(1 - rate(h / n, n)) / B)
        out.append({"N": N, "m": m, "f": f, "hits": hits, "n": len(resp), "log_pf": log_pf, "rand_h": h, "rand_n": n})
    return out


def design(cells, with_pf):
    ms = sorted({c["m"] for c in cells})
    fs = sorted({c["f"] for c in cells})
    m0, f0 = ms[0], fs[0]
    cols = ["intercept"]
    m_levels = ms[1:]
    f_levels = fs[1:]
    for m in m_levels:
        cols.append(f"m{m}")
    for f in f_levels:
        cols.append(f"f{f}")
    for m in m_levels:
        for f in f_levels:
            cols.append(f"m{m}:f{f}")
    if with_pf:
        cols.append("log_pf")
    x = np.zeros((len(cells), len(cols)))
    y = np.zeros(len(cells))
    n = np.zeros(len(cells))
    for i, c in enumerate(cells):
        x[i, 0] = 1.0
        k = 1
        for m in m_levels:
            x[i, k] = float(c["m"] == m)
            k += 1
        for f in f_levels:
            x[i, k] = float(c["f"] == f)
            k += 1
        for m in m_levels:
            for f in f_levels:
                x[i, k] = float(c["m"] == m and c["f"] == f)
                k += 1
        if with_pf:
            x[i, k] = c["log_pf"]
        y[i] = c["hits"]
        n[i] = c["n"]
    return x, y, n, cols


def fit_binomial(x, y, n):
    p = x.shape[1]
    beta = np.zeros(p)
    for _ in range(50):
        eta = np.clip(x @ beta, -20, 20)
        mu = 1 / (1 + np.exp(-eta))
        w = n * mu * (1 - mu)
        z = eta + (y / n - mu) / (mu * (1 - mu))
        sw = np.sqrt(w)
        xtw = x * sw[:, None]
        beta_new, *_ = np.linalg.lstsq(xtw, z * sw, rcond=None)
        if np.max(np.abs(beta_new - beta)) < 1e-12:
            beta = beta_new
            break
        beta = beta_new
    eta = np.clip(x @ beta, -20, 20)
    mu = 1 / (1 + np.exp(-eta))
    ll = np.sum(y * np.log(mu) + (n - y) * np.log(1 - mu))
    return beta, float(ll)


def chi2_sf_1(stat):
    return math.erfc(math.sqrt(stat / 2))


def compare(label, data):
    x0, y, n, _ = design(data, False)
    x1, _, _, cols = design(data, True)
    _, ll0 = fit_binomial(x0, y, n)
    beta, ll1 = fit_binomial(x1, y, n)
    stat = 2 * (ll1 - ll0)
    print(label)
    print(f"  cells={len(data)} trials={int(n.sum())} hits={int(y.sum())}")
    print(f"  lr_chi2_1={stat:.6f} p={chi2_sf_1(stat):.6f} coef={beta[-1]:.4f}")
    print(f"  columns={cols}")


def main():
    rows = load()
    algos = sorted({r["algorithm"] for r in rows})
    print("algorithms", algos)
    published = cells(rows, EA3)
    compare("published response: MA, NSGA-II, SPEA2", published)
    plus = cells(rows, EA4)
    compare("response adds RandomRepair; Random still excluded", plus)
    # show that putting Random in the response changes the test
    with_random = cells(rows, EA4 | {"Random"})
    compare("response includes Random (the circular specification)", with_random)


if __name__ == "__main__":
    main()
