#!/usr/bin/env python3
"""Print mean FHR and FFG for the finished regime runs."""
import pandas as pd

def show(title, df, keys):
    print("\n==", title, "rows", len(df))
    for key, g in df.groupby(keys):
        label = key if isinstance(key, str) else " ".join(str(x) for x in key)
        print(label, "n_rows", len(g))
        order = g.groupby("algorithm").agg(n=("FHR", "size"), FHR=("FHR", "mean"), FFG=("FFG_evals", "mean"))
        order = order.sort_values(["FHR", "FFG"], ascending=[False, True])
        for alg, row in order.iterrows():
            print(f"  {alg:12s} n={int(row.n):4d} FHR={row.FHR:.3f} FFG={row.FFG:.0f}")

mkp = pd.read_csv("results/raw/mkp_cb_transfer.csv")
extra = pd.read_csv("results/raw/mkp_cb_transfer_extra.csv")
both = pd.concat([mkp, extra], ignore_index=True)
show("mkp tight/wide 14 algos", both, ["width"])

e2 = pd.read_csv("results/raw/e2_remaining_algos.csv")
show("food natural remaining", e2, ["sparsity"])

food = pd.read_csv("results/raw/food_regime_cells.csv")
show("food constructed", food, ["cell"])

mkpr = pd.read_csv("results/raw/mkp_regime_cells.csv")
show("mkp constructed", mkpr, ["cell"])
