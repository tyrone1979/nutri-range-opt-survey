#!/usr/bin/env python3
import pandas as pd

df = pd.read_csv("results/raw/e2_f05_cvnorm.csv")
print("rows", len(df))
print(df.groupby(["algorithm", "rep"]).size().unstack(fill_value=0).to_string())
rr = df[df.algorithm == "RandomRepair"]
print("RR FHR counts", rr.FHR.value_counts().to_dict())
print("RR mean by rep")
print(rr.groupby("rep").FHR.mean().round(4).to_string())
print("hits by algorithm and target")
print(df.groupby(["algorithm", "target_id"]).FHR.sum().unstack().to_string())
print("median evals")
print(df.groupby("algorithm").n_evals.median().round(0).to_string())
