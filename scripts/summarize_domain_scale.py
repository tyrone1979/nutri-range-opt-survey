"""Six-solver means on the Spotify and vehicle scale axis. No solvers."""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

ROWS = Path(__file__).resolve().parents[1] / "results/raw/domain_scale_fhr.csv"
ALGOS = ["MA", "NSGA2", "SPEA2", "Greedy", "RandomRepair", "Random"]


def main() -> None:
    acc: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0])
    bad = 0
    with ROWS.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status") not in (None, "", "ok"):
                bad += 1
            key = (row["domain"], int(float(row["scale"])), float(row["sparsity"]), row["algorithm"])
            acc[key][0] += float(row["FHR"])
            acc[key][1] += 1
    print(f"rows={sum(v[1] for v in acc.values())} bad_status={bad}")
    domains = sorted({k[0] for k in acc})
    for domain in domains:
        scales = sorted({k[1] for k in acc if k[0] == domain})
        factor = sorted({k[2] for k in acc if k[0] == domain})
        print(f"\n{domain} factor={factor}")
        header = "scale " + " ".join(f"{a:>12s}" for a in ALGOS) + "        six"
        print(header)
        for scale in scales:
            cells = []
            six = []
            for algo in ALGOS:
                hits, n = acc[(domain, scale, factor[0], algo)]
                rate = hits / n
                cells.append(f"{int(hits):3d}/{int(n):<3d} {rate:5.3f}")
                six.append(rate)
            print(f"{scale:5d} " + " ".join(cells) + f"   {sum(six)/len(six):8.3f}")


if __name__ == "__main__":
    main()
