#!/usr/bin/env python3
"""Stratified label pools inside the 8:2 split (compute-feasible).

  PYTHONPATH=. python -u scripts/make_label_pool.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import load_data

SEED = 43
SPLIT = Path("results/prereg/split_4019.json")
OUT = Path("results/prereg/label_pool.json")
N_TRAIN_FIT = 800
N_HOLDOUT_EVAL = 200


def _stratified_take(idxs: list[int], m_of: dict[int, int], n_take: int, rng: np.random.Generator) -> list[int]:
    by_m: dict[int, list[int]] = {}
    for i in idxs:
        by_m.setdefault(m_of[i], []).append(i)
    # proportional allocation
    total = len(idxs)
    chosen: list[int] = []
    remain_slots = n_take
    strata = sorted(by_m.keys())
    for j, m in enumerate(strata):
        pool = by_m[m][:]
        rng.shuffle(pool)
        if j == len(strata) - 1:
            k = min(remain_slots, len(pool))
        else:
            k = int(round(n_take * len(pool) / total))
            k = min(max(k, 1 if len(pool) else 0), len(pool), remain_slots)
        chosen.extend(pool[:k])
        remain_slots = n_take - len(chosen)
        if remain_slots <= 0:
            break
    if len(chosen) < n_take:
        leftover = [i for i in idxs if i not in set(chosen)]
        rng.shuffle(leftover)
        chosen.extend(leftover[: n_take - len(chosen)])
    return sorted(chosen[:n_take])


def main():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    _, _, _, targets = load_data(
        "data/nhanes.csv", "data/food_type.csv", "data/target.csv"
    )
    m_of = {int(t["idx"]): len(t["nutrients"]) for t in targets}
    rng = np.random.default_rng(SEED)
    train_fit = _stratified_take(split["train_idx"], m_of, N_TRAIN_FIT, rng)
    holdout_eval = _stratified_take(split["test_idx"], m_of, N_HOLDOUT_EVAL, rng)
    assert set(train_fit).issubset(set(split["train_idx"]))
    assert set(holdout_eval).issubset(set(split["test_idx"]))
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "preregistered",
        "reason": "Full 3215x4xR5 and 804x4xR30 infeasible; label stratified pools only.",
        "seed": SEED,
        "n_train_fit": len(train_fit),
        "n_holdout_eval": len(holdout_eval),
        "reps": {"smoke": 3, "train_fit": 5, "holdout_eval": 30},
        "train_fit_idx": train_fit,
        "holdout_eval_idx": holdout_eval,
        "smoke_idx": train_fit[:40],
    }
    if OUT.exists():
        print(f"exists {OUT}; not overwriting", flush=True)
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT} train_fit={len(train_fit)} holdout_eval={len(holdout_eval)}", flush=True)


if __name__ == "__main__":
    main()
