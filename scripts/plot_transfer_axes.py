#!/usr/bin/env python3
"""Figures for the Spotify/vehicle scale check and the return-matrix axes."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIRS = [ROOT / "results" / "figures", ROOT / "figs"]
ALGOS = ["MA", "NSGA2", "SPEA2", "Greedy", "RandomRepair", "Random"]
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

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, stem: str) -> None:
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
        fig.savefig(d / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", stem)


def mean_by(rows: list[dict], x_of, keep) -> dict[tuple, float]:
    acc: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        if not keep(r):
            continue
        acc[(x_of(r), r["algorithm"])].append(float(r["FHR"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def lines(ax, means: dict[tuple, float], xs: list, xlabel: str, title: str, legend: bool) -> None:
    for algo in ALGOS:
        ys = [means[(x, algo)] for x in xs]
        ax.plot(
            range(len(xs)),
            ys,
            marker="o",
            ms=3.2,
            lw=1.1,
            color=COLORS[algo],
            label=SHORT[algo],
        )
    ax.set_xticks(range(len(xs)))
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Mean FHR")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(True, ls=":", alpha=0.4)
    if legend:
        ax.legend(frameon=False, ncol=2, loc="best", columnspacing=0.6, handlelength=1.2)


def main() -> None:
    scale = read_csv(ROOT / "results" / "raw" / "domain_scale_fhr.csv")
    stock = read_csv(ROOT / "results" / "raw" / "stock_axes_fhr.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45))
    spotify_n = [8000, 16000, 32833]
    vehicle_n = [12000, 24000, 48917]
    spotify = mean_by(scale, lambda r: int(r["n_rows"]), lambda r: r["domain"] == "spotify")
    vehicles = mean_by(scale, lambda r: int(r["n_rows"]), lambda r: r["domain"] == "vehicles")
    lines(axes[0], spotify, spotify_n, "Spotify pool size $N$", "(a) Spotify, $f=0.25$", True)
    axes[0].set_xticklabels(["8,000", "16,000", "32,833"])
    lines(axes[1], vehicles, vehicle_n, "Vehicle pool size $N$", "(b) Vehicles, $f=0.03$", False)
    axes[1].set_xticklabels(["12,000", "24,000", "48,917"])
    fig.tight_layout(pad=0.3, w_pad=1.0)
    save(fig, "fig_domain_scale")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45))
    scale_means = mean_by(stock, lambda r: int(r["scale"]), lambda r: r["axis"] == "scale")
    dim_rows = [r for r in stock if r["axis"] == "dim"]
    full = [r for r in stock if r["axis"] == "scale" and int(r["scale"]) == 2136]
    for r in full:
        copy = dict(r)
        copy["n_cols"] = "16"
        dim_rows.append(copy)
    dim_means = mean_by(dim_rows, lambda r: int(r["n_cols"]), lambda r: True)
    lines(axes[0], scale_means, [500, 1000, 2136], "Pool size $N$ (16 columns)", "(a) Scale", True)
    axes[0].set_xticklabels(["500", "1,000", "2,136"])
    lines(axes[1], dim_means, [6, 9, 12, 16], "Active columns", "(b) Column prefix", False)
    axes[1].set_xticklabels(["6", "9", "12", "16"])
    fig.tight_layout(pad=0.3, w_pad=1.0)
    save(fig, "fig_stock_axes")


if __name__ == "__main__":
    main()
