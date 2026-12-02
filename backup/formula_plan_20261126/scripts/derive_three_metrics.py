#!/usr/bin/env python3
"""List the optimal algorithm on three metrics that existing tables already store.

Success rate is the mean of FHR. Evaluations to the first feasible subset are
averaged only over runs with FHR > 0. Best fitness is the mean of BestFit.
Each metric names its own optimum. Ties are listed together.
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict

import numpy as np

OUT = "results/raw/three_metrics_winners.csv"


def best_names(scores, larger: bool) -> tuple[str, float]:
    if hasattr(scores, "to_dict"):
        scores = scores.dropna().to_dict()
    clean = {name: value for name, value in scores.items() if value == value}
    if not clean:
        return "无定义", float("nan")
    target = max(clean.values()) if larger else min(clean.values())
    names = sorted(name for name, value in clean.items() if np.isclose(value, target))
    return "|".join(names), float(target)


def mean_by(rows, key):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["algorithm"]].append(float(row[key]))
    return {name: float(np.mean(values)) for name, values in buckets.items()}


def rows_for(records, source, cell_key):
    grouped = defaultdict(list)
    for row in records:
        grouped[row[cell_key]].append(row)
    out = []
    for cell, group in grouped.items():
        names, value = best_names(mean_by(group, "FHR"), larger=True)
        out.append({"source": source, "cell": cell, "metric": "success_rate", "optimal": names, "value": value})
        ok = [row for row in group if float(row["FHR"]) > 0 and row.get("FFG_evals", "") != ""]
        if not ok:
            aes_names, aes_value = "无定义", float("nan")
        else:
            aes_names, aes_value = best_names(mean_by(ok, "FFG_evals"), larger=False)
        out.append({
            "source": source, "cell": cell, "metric": "evals_to_first_feasible",
            "optimal": aes_names, "value": aes_value,
        })
        if "BestFit" in group[0] and group[0]["BestFit"] != "":
            fit_names, fit_value = best_names(mean_by(group, "BestFit"), larger=True)
        else:
            fit_names, fit_value = "未记录", float("nan")
        out.append({"source": source, "cell": cell, "metric": "best_fitness", "optimal": fit_names, "value": fit_value})
    return out


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    collected = []
    e2 = "results/raw/e2_sparsity_full.csv"
    if os.path.exists(e2):
        frame = read_csv(e2)
        for row in frame:
            row["cell"] = f"{row['dataset']} f={row['sparsity']}"
        collected.extend(rows_for(frame, "e2_sparsity_full", "cell"))
    proof = "results/raw/dstar_proof.csv"
    if os.path.exists(proof):
        frame = [row for row in read_csv(proof) if row.get("status") == "ok"]
        collected.extend(rows_for(frame, "dstar_proof", "cell"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "cell", "metric", "optimal", "value"])
        writer.writeheader()
        writer.writerows(collected)
    for row in collected:
        value = "nan" if row["value"] != row["value"] else f"{row['value']:.4g}"
        print(f"{row['source']:18s} {row['cell']:28s} {row['metric']:26s} {row['optimal']:20s} {value}")
    print(f"wrote {OUT} rows={len(collected)}", flush=True)


if __name__ == "__main__":
    main()
