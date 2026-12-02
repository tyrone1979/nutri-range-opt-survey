#!/usr/bin/env python3
"""Closed-form D* and a best-item descent check. No scored solvers."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KMIN, KMAX = 5, 30


def load_numeric(path, cols):
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            vals = []
            ok = True
            for c in cols:
                try:
                    v = float(row[c])
                except (TypeError, ValueError):
                    ok = False
                    break
                if v < 0:
                    ok = False
                    break
                vals.append(v)
            if ok:
                rows.append(vals)
    return np.asarray(rows, dtype=np.float64)


def dstar_closed(mu, lo, hi, kmin=KMIN, kmax=KMAX):
    a = np.where(lo <= 1e-12, 0.0, lo / np.maximum(mu, 1e-12))
    b = hi / np.maximum(mu, 1e-12)
    A, B = float(a.max()), float(b.min())
    gamma, gk = None, None
    for k in range(kmin, kmax + 1):
        g = float(np.maximum(a - k, k - b).max())
        if gamma is None or g < gamma:
            gamma, gk = g, k
    if A <= kmax and B >= kmin and A <= B:
        lo_i, hi_i = max(kmin, A), min(kmax, B)
        dist = max(lo_i - kmin, kmax - hi_i, 0.0)
        return {"kind": "band", "D": float(np.ceil(dist - 1e-9)), "A": A, "B": B, "gamma": gamma, "k": gk}
    # one-sided if A <= B
    if A <= B:
        if A > kmax:
            j = int(np.argmax(a))
            tau = float(np.max(mu * 0 + 1))  # placeholder replaced by caller
            return {"kind": "floor", "A": A, "B": B, "gamma": gamma, "k": gk, "j": j}
        j = int(np.argmin(b))
        return {"kind": "ceiling", "A": A, "B": B, "gamma": gamma, "k": gk, "j": j}
    return {"kind": "conflict", "A": A, "B": B, "gamma": gamma, "k": gk}


def tau_of(mat, mu, kind, j):
    col = mat[:, j]
    if kind == "floor":
        return float(col.max() / mu[j] - 1.0)
    return float(1.0 - col.min() / mu[j])


def V_of(total, mu, lo, hi):
    a = np.where(lo <= 1e-12, 0.0, lo / np.maximum(mu, 1e-12))
    # violation in mean-units using the actual sum
    return float(np.maximum(lo - total, 0).sum() / np.maximum(mu, 1e-12).sum() * 0
                 + np.maximum((lo - total) / np.maximum(mu, 1e-12), 0).sum()
                 + np.maximum((total - hi) / np.maximum(mu, 1e-12), 0).sum())


def best_descent(mat, mu, lo, hi, k_start, max_steps=80):
    """Face-directed greedy using the best item in the whole pool. Returns steps or None if it stalls."""
    rng = np.random.default_rng(k_start + 17)
    n = mat.shape[0]
    ind = list(rng.choice(n, size=k_start, replace=False))
    seen = set()
    for step in range(max_steps + 1):
        idx = np.asarray(ind, dtype=np.int32)
        total = mat[idx].sum(axis=0)
        if np.all(total >= lo - 1e-6) and np.all(total <= hi + 1e-6):
            return step
        key = (tuple(sorted(idx.tolist())), )
        # stall detection by violation value rounded
        v = round(V_of(total, mu, lo, hi), 5)
        state = (len(ind), v)
        if state in seen:
            return None
        seen.add(state)
        below = lo - total
        above = total - hi
        if np.any(above > 1e-8) and len(ind) > KMIN:
            score = mat[idx] @ np.maximum(above, 0)
            ind.pop(int(np.argmax(score)))
        elif np.any(below > 1e-8) and len(ind) < KMAX:
            need = np.maximum(below, 0)
            gains = mat @ need
            gains[idx] = -1e300
            pick = int(np.argmax(gains))
            ind.append(pick)
        else:
            return None
    return None


def worst_descent(mat, mu, lo, hi):
    steps = []
    for k in range(KMIN, KMAX + 1):
        s = best_descent(mat, mu, lo, hi, k)
        steps.append(s)
    finite = [s for s in steps if s is not None]
    return finite, steps


def mix_witness(mat, lo, hi, ja, jb):
    """Lowest-energy songs among the top of two floor columns. Energy is column 0."""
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
                return len(ind), total
    return None


def witness_mix(mat, mu, lo, hi, cols_floor):
    """Greedy mix: repeatedly add the pool item that most reduces V, allowing 60 steps and swaps."""
    n = mat.shape[0]
    # seed with the single best item on each floor column
    chosen = []
    for j in cols_floor:
        order = np.argsort(-mat[:, j])
        for i in order[:5]:
            if int(i) not in chosen:
                chosen.append(int(i))
                break
    if len(chosen) < KMIN:
        extra = np.argsort(-(mat @ np.maximum(lo - mat[chosen].sum(0) if chosen else lo, 0)))[:KMIN]
        for i in extra:
            if int(i) not in chosen:
                chosen.append(int(i))
            if len(chosen) >= KMIN:
                break
    for _ in range(60):
        idx = np.asarray(chosen, dtype=np.int32)
        total = mat[idx].sum(0)
        if np.all(total >= lo - 1e-6) and np.all(total <= hi + 1e-6) and KMIN <= len(chosen) <= KMAX:
            return len(chosen)
        below = np.maximum(lo - total, 0)
        above = np.maximum(total - hi, 0)
        if above.sum() > 0 and len(chosen) > KMIN:
            score = mat[idx] @ above
            chosen.pop(int(np.argmax(score)))
            continue
        if below.sum() > 0 and len(chosen) < KMAX:
            gains = mat @ below
            gains[idx] = -1e300
            chosen.append(int(np.argmax(gains)))
            continue
        return None
    return None
