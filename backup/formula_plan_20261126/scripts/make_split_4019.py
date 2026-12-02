#!/usr/bin/env python3
"""Write preregistered 8:2 stratified split of target.csv indices.

  PYTHONPATH=. python -u scripts/make_split_4019.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import load_data

SEED = 42
OUT = Path("results/prereg/split_4019.json")
TRAIN_FRAC = 0.8


def main():
    _, _, _, targets = load_data(
        "data/nhanes.csv", "data/food_type.csv", "data/target.csv"
    )
    rng = np.random.default_rng(SEED)
    # Stratify by nutrient count (m).
    by_m: dict[int, list[int]] = {}
    meta = []
    for t in targets:
        m = len(t["nutrients"])
        by_m.setdefault(m, []).append(int(t["idx"]))
        meta.append({"idx": int(t["idx"]), "m": m, "nutrients": list(t["nutrients"])})

    train, test = [], []
    for m, idxs in sorted(by_m.items()):
        idxs = np.array(idxs, dtype=np.int32)
        rng.shuffle(idxs)
        n_train = int(round(len(idxs) * TRAIN_FRAC))
        # keep at least 1 in test when stratum size >= 5
        if len(idxs) >= 5:
            n_train = min(max(n_train, 1), len(idxs) - 1)
        train.extend(idxs[:n_train].tolist())
        test.extend(idxs[n_train:].tolist())

    train = sorted(train)
    test = sorted(test)
    assert not set(train) & set(test)
    assert len(train) + len(test) == len(targets)

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "preregistered",
        "seed": SEED,
        "train_frac": TRAIN_FRAC,
        "stratify": "m = number of nutrients in target",
        "n_total": len(targets),
        "n_train": len(train),
        "n_test": len(test),
        "train_idx": train,
        "test_idx": test,
        "stratum_counts": {
            str(m): {"n": len(v), "train": sum(i in set(train) for i in v), "test": sum(i in set(test) for i in v)}
            for m, v in sorted(by_m.items())
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print(f"exists {OUT}; not overwriting", flush=True)
        return
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT} train={len(train)} test={len(test)}", flush=True)


if __name__ == "__main__":
    main()
