#!/usr/bin/env python3
import numpy as np
from common import compute_max_categories, evaluate_batch

z = np.load("results/cases_transfer/spotify_transfer_strong_n80_b20.npz")
mat = z["mat"].astype(np.float32)
lo = z["lo"].astype(np.float32)
hi = z["hi"].astype(np.float32)
ids = z["food_ids"]
meal = z["meal_tags"]
box = np.column_stack([lo, hi]).astype(np.float32)
ind = np.arange(20, dtype=np.int32)
total = mat[ind].sum(0)
print("direct sig", float((np.maximum(0, lo - total) + np.maximum(0, total - hi)).sum()), total)
cols = np.arange(4, dtype=np.int32)
total2 = mat[ind][:, cols].sum(0)
print("colidx sig", float((np.maximum(0, box[:, 0] - total2) + np.maximum(0, total2 - box[:, 1])).sum()))
mc = compute_max_categories(ids)
out = evaluate_batch([ind], mat, box, cols, meal, mc, False, 5, 30)
print("batch keys/len", len(out), [type(x) for x in out])
print("batch feas", out[1], "scores", out[0], "n_foods", out[3] if len(out) > 3 else None)

# Inspect nutrient path manually as in evaluate_batch
n_foods = len(ind)
total = mat[ind][:, cols].sum(axis=0)
below = np.maximum(0, box[:, 0] - total)
above = np.maximum(0, total - box[:, 1])
nutrient_penalty = float((below + above).sum())
print("manual penalty", nutrient_penalty, "below", below, "above", above)

z2 = np.load("results/cases_multi/multi_inverted_n80_b20_s0.npz")
mat2 = z2["mat"].astype(np.float32)
lo2 = z2["lo"].astype(np.float32)
hi2 = z2["hi"].astype(np.float32)
box2 = np.column_stack([lo2, hi2]).astype(np.float32)
ids2 = z2["food_ids"]
meal2 = z2["meal_tags"]
mc2 = compute_max_categories(ids2)
out2 = evaluate_batch([ind], mat2, box2, np.arange(1, dtype=np.int32), meal2, mc2, False, 5, 30)
print("multi feas", out2[1], "sum", mat2[ind].sum(0), "lo", lo2, "hi", hi2)
