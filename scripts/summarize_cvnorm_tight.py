#!/usr/bin/env python3
"""Seed-level summary of the width-normalized tight-cell rerun."""
import pandas as pd
from scipy.stats import friedmanchisquare

df = pd.read_csv("results/raw/e2_f05_cvnorm.csv")
order = ["MA", "NSGA2", "SPEA2", "Greedy", "RandomRepair", "Random"]
seed = df.groupby(["algorithm", "rep"], as_index=False)["FHR"].mean()
rows = []
for alg in order:
    s = seed.loc[seed["algorithm"] == alg, "FHR"]
    rows.append((alg, float(s.mean()), float(s.std(ddof=1)), int(s.size)))
print("seed-level mean sd n")
for row in rows:
    print(f"{row[0]:12s} {row[1]:.3f} {row[2]:.3f} {row[3]}")

blocked = df.groupby(["target_id", "algorithm"])["FHR"].mean().unstack()
blocked = blocked[order]
stat, p = friedmanchisquare(*[blocked[a].to_numpy() for a in order])
print(f"friedman stat={stat:.3f} p={p:.4g} targets={len(blocked)}")
print("target means")
print(blocked.mean().round(3).to_string())
