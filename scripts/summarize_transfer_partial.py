#!/usr/bin/env python3
import pandas as pd

df = pd.read_csv("results/raw/case_check_transfer.csv.partial.csv")
g = df.groupby(["cell", "algorithm"])[["ever_hit", "final_hit"]].mean()
print(g.to_string())
print("rows", len(df), "cells", df["cell"].nunique())
for cell, sub in df.groupby("cell"):
    n = sub.groupby("algorithm").size()
    print(f"{cell}: reps_done={dict(n)}")
