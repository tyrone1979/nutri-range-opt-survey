#!/usr/bin/env python3
import pandas as pd

path = "results/raw/mkp_both_feasible.csv.partial.csv"
df = pd.read_csv(path)
print("rows", len(df))
g = (
    df.groupby("algorithm")
    .agg(n=("FHR", "size"), FHR=("FHR", "mean"), FFG=("FFG_evals", "mean"))
    .sort_values(["FHR", "FFG"], ascending=[False, True])
)
print(g.to_string())
