"""Figures from existing records only. No solver runs.

1. Two-component projection of a stated target-feature vector for all 4,019
   source records, with the twelve cluster centers marked.
2. Seed-averaged feasible hit rate of each solver on each of the twelve
   targets at the three interval widths.
"""
from __future__ import annotations

import ast
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
E2 = ROOT / "backup" / "pre_formula_plan_20261124" / "results" / "raw" / "e2_sparsity_full.csv"
NUTRIENTS = [
    "calorie", "protein", "carb", "sugar", "fiber", "saturated_fat", "cholesterol",
    "sodium", "potassium", "calcium", "vitamin_c", "vitamin_d", "iron", "folic_acid",
    "vitamin_b12", "phosphorus",
]
ALGOS = ["MA", "NSGA-II", "SPEA2", "Greedy", "RandomRepair", "Random"]
NAME = {"NSGA2": "NSGA-II", "NSGA-II": "NSGA-II"}


def load_targets(path: Path):
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            raw = rec.get("target") or next(iter(rec.values()))
            rows.append(ast.literal_eval(raw))
    return rows


def feature_row(t: dict) -> list[float]:
    feat = []
    for n in NUTRIENTS:
        if n not in t:
            feat.extend([0.0, 0.0, 0.0, 0.0])
            continue
        lo, hi = float(t[n][0]), float(t[n][1])
        one_sided = 1.0 if hi >= 99999 else 0.0
        if one_sided:
            width = 0.0
            mid = lo
        else:
            width = max(hi - lo, 0.0)
            mid = 0.5 * (lo + hi)
        feat.extend([
            1.0,
            np.log10(1.0 + max(lo, 0.0)),
            np.log10(1.0 + width),
            one_sided,
        ])
    return feat


def pca2(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    # economy SVD
    _, s, vt = np.linalg.svd(Z, full_matrices=False)
    var = (s ** 2) / max(len(Z) - 1, 1)
    ratio = var[:2] / var.sum()
    scores = Z @ vt[:2].T
    return scores, ratio


def target_fhr() -> dict[tuple[float, str, str], float]:
    sums: dict[tuple[float, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    with E2.open(newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            algo = NAME.get(rec["algorithm"], rec["algorithm"])
            if algo not in ALGOS:
                continue
            key = (float(rec["sparsity"]), rec["target_id"], algo)
            sums[key][0] += float(rec["FHR"])
            sums[key][1] += 1.0
    return {k: v[0] / v[1] for k, v in sums.items()}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    targets = load_targets(ROOT / "data" / "target.csv")
    X = np.array([feature_row(t) for t in targets], dtype=float)
    scores, ratio = pca2(X)
    reps = list(csv.DictReader((ROOT / "data" / "representative_targets.csv").open(encoding="utf-8")))
    idx = [int(r["original_idx"]) for r in reps]

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.scatter(scores[:, 0], scores[:, 1], s=6, c="#b0b0b0", alpha=0.35, linewidths=0, label="4,019 source records", rasterized=True)
    ax.scatter(scores[idx, 0], scores[idx, 1], s=42, c="#c0392b", edgecolors="k", linewidths=0.4, label="12 cluster centers", zorder=3)
    # Labels only where a center is separated from the others. The nine centers
    # in the right-hand band sit too close for readable numbers; Table 1 names them.
    label_at = {0: (-8, -10), 2: (8, -10), 6: (-8, 8)}
    for i, r in enumerate(reps):
        rid = int(r["representative_id"])
        if rid not in label_at:
            continue
        ax.annotate(
            str(rid),
            (scores[idx[i], 0], scores[idx[i], 1]),
            textcoords="offset points",
            xytext=label_at[rid],
            fontsize=8,
            color="#7b241c",
            ha="center",
        )
    ax.set_xlabel(f"Component 1 ({100 * ratio[0]:.1f}% of standardized variance)")
    ax.set_ylabel(f"Component 2 ({100 * ratio[1]:.1f}% of standardized variance)")
    ax.margins(0.08)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_target_feature_space.pdf")
    fig.savefig(FIG / "fig_target_feature_space.png", dpi=160)
    plt.close(fig)

    fhr = target_fhr()
    order = [f"rep_{i:03d}" for i in range(12)]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.8), sharey=True)
    for ax, fac in zip(axes, (0.5, 1.0, 1.5)):
        mat = np.array([[fhr[(fac, tid, algo)] for tid in order] for algo in ALGOS])
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(12))
        ax.set_xticklabels([str(i) for i in range(12)], fontsize=7)
        ax.set_title(f"$f={fac:g}$")
        ax.set_xlabel("Target")
        for i in range(len(ALGOS)):
            for j in range(12):
                val = mat[i, j]
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=5.5, color="white" if val > 0.55 else "#1c2833")
    axes[0].set_yticks(range(len(ALGOS)))
    axes[0].set_yticklabels(ALGOS, fontsize=8)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="Feasible hit rate")
    fig.savefig(FIG / "fig_target_fhr.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_target_fhr.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    print("pca variance", ratio.tolist(), "n", len(targets))
    for fac in (0.5, 1.0, 1.5):
        print("f", fac)
        for tid in order:
            ea = np.mean([fhr[(fac, tid, a)] for a in ("MA", "NSGA-II", "SPEA2")])
            print(f"  {tid} EA {ea:.4f} " + " ".join(f"{a[0]}={fhr[(fac, tid, a)]:.3f}" for a in ALGOS))


if __name__ == "__main__":
    main()
