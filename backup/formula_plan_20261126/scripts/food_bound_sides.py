#!/usr/bin/env python3
"""(Under, Over) of the 12 food targets on the cardinality window [5, 30]."""
from __future__ import annotations

import numpy as np

from scripts.run_factor_formula import build_boxes, load_rows

KMIN, KMAX = 5.0, 30.0

matrix, meal, names, group = load_rows()
names = list(names)
fs, boxes = build_boxes(matrix, meal, names)
mu = fs.nutrients.astype(np.float64).mean(axis=0)

print("pool", len(fs.nutrients))
print("means", {names[i]: round(float(mu[i]), 2) for i in range(len(names)) if mu[i] > 0})

for box in boxes:
    col = np.asarray(box["col_idx"], dtype=np.int32)
    lo = np.asarray(box["lo"], dtype=np.float64)
    hi = np.asarray(box["hi"], dtype=np.float64)
    mj = mu[col]
    a = np.zeros(len(col))
    b = np.full(len(col), np.inf)
    ok = mj > 1e-8
    a[ok] = lo[ok] / mj[ok]
    b[ok] = hi[ok] / mj[ok]
    a[lo <= 1e-8] = 0.0
    ja = int(np.argmax(a))
    jb = int(np.argmin(b))
    under = int(float(a[ja]) > KMIN)
    over = int(float(b[jb]) < KMAX)
    print(
        f"{box['target_id']} f={box['factor']:.1f} "
        f"a_max={a[ja]:.2f}({names[col[ja]]}) "
        f"b_min={b[jb]:.2f}({names[col[jb]]}) "
        f"Under={under} Over={over}"
    )
