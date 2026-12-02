#!/usr/bin/env python3
import csv
from collections import defaultdict
from math import erf, sqrt

acc = defaultdict(lambda: defaultdict(int))
with open("results/tables/cv_norm_onestep.csv", newline="") as f:
    for row in csv.DictReader(f):
        fac = row["f"]
        for k, v in row.items():
            if k in ("target_id", "f"):
                continue
            acc[fac][k] += int(v)

for fac in ("0.5", "1.0", "1.5"):
    a = acc[fac]
    print(fac, "bases", a["bases"],
          "add", a["add_raw_hit"], "/", a["add_n"],
          "del", a["del_raw_hit"], "/", a["del_n"],
          "swap", a["swap_raw_hit"], "/", a["swap_n"],
          "addn", a["add_norm_hit"], "deln", a["del_norm_hit"], "swapn", a["swap_norm_hit"])

def two_p(h1, h2, n):
    p = (h1 + h2) / (2 * n)
    se = sqrt(2 * p * (1 - p) / n)
    z = abs(h1 - h2) / n / se
    # two-sided normal
    pval = 2 * (1 - 0.5 * (1 + erf(z / sqrt(2))))
    return z, pval

n = 2_400_000
for name, h1, h2 in (("f1.0", 39, 49), ("f1.5", 1406, 1393)):
    print(name, two_p(h1, h2, n))
