import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.run_e1_shift import load_full, row_scores

full, names = load_full()
scores = row_scores(full.nutrients)
order = np.argsort(scores, kind="mergesort")
show = [0, 1, 2, len(order) // 2, -1]
cols = ["calorie", "protein", "carb", "sodium", "potassium"]
idx = [names.index(c) for c in cols]
print("score", " ".join(cols))
for k in show:
    i = int(order[k])
    vals = " ".join(f"{full.nutrients[i, j]:.3g}" for j in idx)
    print(f"{scores[i]:.3f} {vals}")
