#!/usr/bin/env python3
"""Build balanced same-family suite stratified by train-rep best_family (B1)."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "prereg" / "same_family_pool.json"
SEED = 45
N = 40
FAMILY_ORDER = ["A_dominance", "B_reference", "C_feasibility", "D_constructive"]


def balanced_quotas(counts: dict[str, int], n: int) -> dict[str, int]:
    fams = [f for f in FAMILY_ORDER if counts.get(f, 0) > 0]
    base = n // len(fams)
    quotas = {f: min(base, counts[f]) for f in fams}
    # distribute remainder to families with remaining capacity
    left = n - sum(quotas.values())
    while left > 0:
        progressed = False
        for f in fams:
            if left <= 0:
                break
            if quotas[f] < counts[f]:
                quotas[f] += 1
                left -= 1
                progressed = True
        if not progressed:
            break
    return quotas


def main():
    hold = pd.read_csv(ROOT / "results" / "formula" / "holdout_eval_labeled.csv")
    if OUT.exists():
        bak = OUT.with_name("same_family_pool_v1.json")
        if not bak.exists():
            shutil.copy(OUT, bak)
            print("archived previous pool ->", bak)

    counts = hold["best_family"].value_counts().to_dict()
    quotas = balanced_quotas(counts, N)
    rng = np.random.default_rng(SEED)
    chosen = []
    for fam, q in quotas.items():
        pool = hold.loc[hold["best_family"] == fam, "target_idx"].to_numpy()
        pick = rng.choice(pool, size=min(q, len(pool)), replace=False)
        chosen.extend(int(x) for x in pick)
    chosen = sorted(chosen)

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "preregistered",
        "version": 2,
        "seed": SEED,
        "n": len(chosen),
        "source": "holdout_eval_labeled stratified by train-rep best_family under B1 lex (ever/final/fsc_ratio)",
        "algorithms": ["SPEA2", "SMSEMOA", "MOEAD", "CTAEA", "Greedy"],
        "algo_to_family": {
            "SPEA2": "A_dominance",
            "SMSEMOA": "A_dominance",
            "MOEAD": "B_reference",
            "CTAEA": "C_feasibility",
            "Greedy": "D_constructive",
        },
        "reps": 30,
        "eval_budget": 100000,
        "lex": ["ever_hit", "final_hit", "final_fsc_ratio"],
        "metric": "see same_family_protocol.json v2",
        "quotas": quotas,
        "holdout_label_counts": counts,
        "suite_label_counts": hold.set_index("target_idx")
        .loc[chosen]["best_family"]
        .value_counts()
        .to_dict(),
        "idxs": chosen,
        "out_csv": "results/raw/family_labels_same_family_v2.csv",
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2)[:1600])


if __name__ == "__main__":
    main()
