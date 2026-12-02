#!/usr/bin/env python3
"""Summarize the cardinality / category-mix sweep and fit the relation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

df = pd.read_csv("results/raw/factor_card_mix.csv")
print("rows", len(df), "targets", df.target_id.nunique())

base = df[df["lambda"] == 0.0]
print("\n=== mean p by factor x k (lambda=0), and targets with hits>0 ===")
for fac in sorted(base.factor.unique()):
    sub = base[base.factor == fac]
    print(f"\nfactor {fac}")
    for k, g in sub.groupby("k"):
        print(f"  k={int(k):2d}  mean_p={g.p.mean():.3e}  median_p={g.p.median():.3e}  "
              f"targets_hit={int((g.hits>0).sum())}/12  total_hits={int(g.hits.sum())}")

print("\n=== mean p by lambda x k at factor=1 ===")
mix = df[df.factor == 1.0]
for lam in sorted(mix["lambda"].unique()):
    sub = mix[mix["lambda"] == lam]
    print(f"\nlambda {lam}")
    for k, g in sub.groupby("k"):
        print(f"  k={int(k):2d}  mean_p={g.p.mean():.3e}  targets_hit={int((g.hits>0).sum())}/12  "
              f"total_hits={int(g.hits.sum())}")

print("\n=== per-target peak k (lambda=0) ===")
for tid, g in base.groupby("target_id"):
    bits = []
    for fac, gf in g.groupby("factor"):
        i = gf.p.idxmax()
        bits.append(f"f={fac}: k*={int(gf.loc[i,'k'])} p={gf.loc[i,'p']:.3e} hits={int(gf.loc[i,'hits'])}")
    print(tid, " | ".join(bits))

use = df[(df.hits >= 5)].copy()
print("\ncells with >=5 hits", len(use), "of", len(df))
print("of which lambda=0", int((use["lambda"]==0).sum()),
      "f=0.5", int((use.factor==0.5).sum()),
      "f=1", int((use.factor==1).sum()),
      "f=1.5", int((use.factor==1.5).sum()))

y = np.log(use.p.to_numpy())
k = use.k.to_numpy(dtype=float)
lf = np.log(use.factor.to_numpy(dtype=float))
lam = use["lambda"].to_numpy(dtype=float)
targets = sorted(use.target_id.unique())
cols = [np.ones(len(use)), k, k**2, lf, lam, lam * k]
names = ["intercept", "k", "k2", "log_f", "lambda", "lambda_k"]
for t in targets[1:]:
    cols.append((use.target_id == t).to_numpy(dtype=float))
    names.append(t)
x = np.column_stack(cols)
coef, *_ = np.linalg.lstsq(x, y, rcond=None)
pred = x @ coef
ss = np.sum((y - y.mean())**2)
r2 = 1 - np.sum((y - pred)**2) / ss
print("\nlog p ~ 1 + k + k^2 + log(f) + lambda + lambda*k + target")
for name, c in zip(names[:6], coef[:6]):
    print(f"  {name:10s} {c:.5g}")
print(f"  r2 {r2:.3f} n {len(use)}")
if coef[2] < 0:
    print(f"  vertex k at lambda=0: {-coef[1]/(2*coef[2]):.2f}")
    print(f"  vertex k at lambda=1: {-(coef[1]+coef[5])/(2*coef[2]):.2f}")

x0 = np.column_stack([np.ones(len(use)), k, k**2, lf, lam, lam * k])
c0, *_ = np.linalg.lstsq(x0, y, rcond=None)
pred0 = x0 @ c0
r2_0 = 1 - np.sum((y - pred0)**2) / ss
print("\nshared formula, no target intercepts")
for name, c in zip(names[:6], c0):
    print(f"  {name:10s} {c:.5g}")
print(f"  r2 {r2_0:.3f}")
if c0[2] < 0:
    print(f"  vertex k at lambda=0: {-c0[1]/(2*c0[2]):.2f}")
    print(f"  vertex k at lambda=1: {-(c0[1]+c0[5])/(2*c0[2]):.2f}")

# width ratio at shared k, targets with hits at both f=1 and f=1.5
print("\n=== p(f=1.5)/p(f=1) at lambda=0, targets with both >0 ===")
a = base[base.factor == 1.0].set_index(["target_id", "k"])
b = base[base.factor == 1.5].set_index(["target_id", "k"])
ratios = []
for key in a.index.intersection(b.index):
    pa, pb = a.loc[key, "p"], b.loc[key, "p"]
    if pa > 0 and pb > 0:
        ratios.append((key[1], pb / pa))
if ratios:
    byk = {}
    for kk, r in ratios:
        byk.setdefault(kk, []).append(r)
    for kk in sorted(byk):
        rr = np.array(byk[kk])
        print(f"  k={int(kk):2d}  n={len(rr)}  geom_ratio={math.exp(np.mean(np.log(rr))):.2f}  "
              f"median={np.median(rr):.2f}")
