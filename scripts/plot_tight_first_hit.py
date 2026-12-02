#!/usr/bin/env python3
"""Cumulative incidence of first feasible entry on the tight width cell.

Uses the existing E2 run table. A hit is an event at FFG_evals.
A miss is retained and right-censored at 100,000 evaluations, so it stays
in the denominator and does not become an event.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw" / "e2_sparsity_full.csv"
OUTS = [
    ROOT / "results" / "figures",
    ROOT / "manuscript" / "swevo" / "supplement_figs",
]
TAB = ROOT / "results" / "tables" / "tight_first_hit_km.csv"

ALG_ORDER = ["MA", "NSGA2", "SPEA2", "Greedy", "RandomRepair", "Random"]
SHORT = {
    "MA": "MA",
    "NSGA2": "NSGA-II",
    "SPEA2": "SPEA2",
    "Greedy": "Greedy",
    "RandomRepair": "RandomRepair",
    "Random": "Random",
}
COLORS = {
    "MA": "#1b9e77",
    "NSGA2": "#d95f02",
    "SPEA2": "#7570b3",
    "Greedy": "#e6ab02",
    "RandomRepair": "#a6761d",
    "Random": "#666666",
}
BUDGET = 100_000


def load_tight():
    with RAW.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if float(r["sparsity"]) == 0.5 and r["status"] == "ok"]


def incidence(times, events, grid):
    """Proportion of runs with an event at or before t. Censored runs stay in n."""
    n = len(times)
    ev = np.asarray(times)[np.asarray(events, dtype=bool)]
    return np.array([(ev <= t).sum() / n for t in grid])


def main():
    rows = load_tight()
    grid = np.unique(np.concatenate([
        np.array([0, BUDGET], dtype=float),
        np.linspace(0, BUDGET, 401),
    ]))
    summary = []
    curves = {}
    for alg in ALG_ORDER:
        g = [r for r in rows if r["algorithm"] == alg]
        hit = np.array([float(r["FHR"]) >= 0.5 for r in g])
        ffg = np.array([float(r["FFG_evals"]) for r in g])
        # Misses are censored at the budget; their stored FFG_evals is the
        # terminal count, not an event time.
        times = np.where(hit, ffg, BUDGET)
        y = incidence(times, hit, grid)
        curves[alg] = y
        hit_times = np.sort(ffg[hit])
        cond = float(np.median(hit_times)) if hit_times.size else float("nan")
        summary.append({
            "algorithm": alg,
            "n": len(g),
            "hits": int(hit.sum()),
            "incidence_at_budget": float(hit.mean()),
            "conditional_median_on_hits": cond,
            "median_reached": int(hit.mean() >= 0.5),
        })

    TAB.parent.mkdir(parents=True, exist_ok=True)
    with TAB.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "axes.linewidth": 0.7,
    })
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for alg in ALG_ORDER:
        ax.step(grid, curves[alg], where="post", color=COLORS[alg], lw=1.3, label=SHORT[alg])
    ax.axhline(0.5, color="0.75", lw=0.6, ls="--")
    ax.set_xlim(0, BUDGET)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Evaluations")
    ax.set_ylabel("Cumulative incidence of first feasible hit")
    ax.legend(frameon=False, ncol=2)
    ax.grid(True, ls=":", alpha=0.4)
    fig.tight_layout(pad=0.35)
    for d in OUTS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig_s4_first_hit_km.pdf", bbox_inches="tight", pad_inches=0.03)
        fig.savefig(d / "fig_s4_first_hit_km.png", dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
