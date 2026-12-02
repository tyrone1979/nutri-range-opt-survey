#!/usr/bin/env python3
"""Hypervolume, IGD+, additive epsilon, Schott spacing, and non-dominated count.

The reference front of a cell is the non-dominated union of every algorithm
and every repeat. The hypervolume reference point is one unit beyond that
front on both objectives. Both objectives are minimized. Points with
f1 >= 1e6 are illegal encodings and stay out of every front.

When every point on the reference front shares f2, hypervolume is a monotone
transform of f1. The table still reports it and marks the cell degenerate.
"""
from __future__ import annotations

import os
import sys
from glob import glob

import numpy as np

ILLEGAL = 1e6 - 1.0
TOL = 1e-9


def legal_points(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=np.float64)
    if F.size == 0:
        return np.zeros((0, 2))
    if F.ndim == 1:
        F = F.reshape(1, -1)
    return F[F[:, 0] < ILLEGAL]


def nondominated(F: np.ndarray) -> np.ndarray:
    """Non-dominated points for minimization, one copy of each duplicate."""
    F = legal_points(F)
    if len(F) == 0:
        return F
    order = np.lexsort((F[:, 1], F[:, 0]))
    keep = []
    best_f2 = np.inf
    for i in order:
        if F[i, 1] < best_f2 - TOL:
            keep.append(i)
            best_f2 = F[i, 1]
    return F[np.asarray(keep, dtype=int)]


def hypervolume_2d(F: np.ndarray, ref: np.ndarray) -> float:
    """2-objective hypervolume. Points that do not beat ``ref`` contribute nothing."""
    F = nondominated(F)
    if len(F) == 0:
        return 0.0
    inside = F[(F[:, 0] < ref[0] - TOL) & (F[:, 1] < ref[1] - TOL)]
    if len(inside) == 0:
        return 0.0
    inside = inside[np.lexsort((inside[:, 1], inside[:, 0]))]
    volume = 0.0
    for i, (f1, f2) in enumerate(inside):
        right = inside[i + 1, 0] if i + 1 < len(inside) else ref[0]
        volume += (right - f1) * (ref[1] - f2)
    return float(volume)


def igd_plus(approximation: np.ndarray, reference: np.ndarray) -> float:
    """Mean IGD+ from the reference front to one approximation set."""
    A = nondominated(approximation)
    R = nondominated(reference)
    if len(A) == 0 or len(R) == 0:
        return float("nan")
    total = 0.0
    for ref in R:
        gap = np.maximum(A - ref, 0.0)
        total += float(np.min(np.sqrt(np.sum(gap * gap, axis=1))))
    return total / len(R)


def additive_epsilon(approximation: np.ndarray, reference: np.ndarray) -> float:
    """Smallest epsilon such that approximation + epsilon dominates the reference front."""
    A = nondominated(approximation)
    R = nondominated(reference)
    if len(A) == 0 or len(R) == 0:
        return float("nan")
    worst = -np.inf
    for ref in R:
        worst = max(worst, float(np.min(np.max(A - ref, axis=1))))
    return float(worst)


def schott_spacing(F: np.ndarray) -> float:
    """Schott spacing. Undefined when the front has fewer than two points."""
    F = nondominated(F)
    n = len(F)
    if n < 2:
        return float("nan")
    diff = F[:, None, :] - F[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    np.fill_diagonal(dist, np.inf)
    nearest = dist.min(axis=1)
    return float(np.sqrt(np.sum((nearest - nearest.mean()) ** 2) / (n - 1)))


def reference_of(fronts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, bool]:
    """Reference front, reference point, and whether f2 does not vary."""
    pooled = [legal_points(F) for F in fronts if len(legal_points(F))]
    if not pooled:
        return np.zeros((0, 2)), np.array([np.nan, np.nan]), False
    front = nondominated(np.vstack(pooled))
    if len(front) == 0:
        return front, np.array([np.nan, np.nan]), False
    ref_point = np.array([front[:, 0].max() + 1.0, front[:, 1].max() + 1.0])
    degenerate = bool(front[:, 1].max() - front[:, 1].min() <= TOL)
    return front, ref_point, degenerate


def score_front(F: np.ndarray, reference: np.ndarray, ref_point: np.ndarray) -> dict:
    if len(reference) == 0 or not np.all(np.isfinite(ref_point)):
        return {"HV": np.nan, "IGD_plus": np.nan, "epsilon": np.nan, "spacing": np.nan, "nd_count": 0}
    own = nondominated(F)
    return {
        "HV": hypervolume_2d(own, ref_point),
        "IGD_plus": igd_plus(own, reference),
        "epsilon": additive_epsilon(own, reference),
        "spacing": schott_spacing(own),
        "nd_count": int(len(own)),
    }


def _self_check() -> None:
    points = np.array([[1.0, 3.0], [2.0, 1.0], [3.0, 3.0], [1e6, 0.0]])
    front = nondominated(points)
    assert len(front) == 2, front
    assert abs(hypervolume_2d(front, np.array([4.0, 4.0])) - 7.0) < 1e-9
    assert igd_plus(front, front) == 0.0
    assert abs(additive_epsilon(front, front)) < 1e-12
    assert schott_spacing(front) == 0.0
    assert np.isnan(schott_spacing(front[:1]))


def load_directory(root: str):
    import pandas as pd
    rows = []
    grouped: dict[str, list[tuple[str, int, np.ndarray]]] = {}
    for path in sorted(glob(os.path.join(root, "*", "*.npz"))):
        cell = os.path.basename(os.path.dirname(path))
        stem = os.path.splitext(os.path.basename(path))[0]
        algorithm, rep_token = stem.rsplit("_r", 1)
        F = np.load(path)["F"]
        grouped.setdefault(cell, []).append((algorithm, int(rep_token), F))
    for cell, runs in grouped.items():
        reference, ref_point, degenerate = reference_of([F for _, _, F in runs])
        for algorithm, rep, F in runs:
            scored = score_front(F, reference, ref_point)
            scored.update({
                "cell": cell,
                "algorithm": algorithm,
                "rep": rep,
                "hv_degenerate": int(degenerate),
                "ref_f1": ref_point[0],
                "ref_f2": ref_point[1],
            })
            rows.append(scored)
    return pd.DataFrame(rows)


def main() -> None:
    import pandas as pd

    _self_check()
    root = sys.argv[1] if len(sys.argv) > 1 else "results/fronts"
    out = sys.argv[2] if len(sys.argv) > 2 else "results/raw/front_metrics.csv"
    frame = load_directory(root)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    frame.to_csv(out, index=False)
    print(f"wrote {out} rows={len(frame)}", flush=True)


if __name__ == "__main__":
    main()
