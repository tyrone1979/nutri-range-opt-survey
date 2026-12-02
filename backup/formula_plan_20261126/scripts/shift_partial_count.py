import pandas as pd
d = pd.read_csv("results/raw/e1_shift_random.csv.partial.csv")
g = d.groupby(["dataset", "scale"]).agg(n=("FHR", "size"), mean=("FHR", "mean"), hits=("FHR", lambda s: int((s > 0).sum())))
print(g.to_string())
