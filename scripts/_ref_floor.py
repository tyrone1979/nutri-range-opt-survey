"""Probability that one uniform-cardinality draw equals a frozen reference subset."""
import json
import math
from pathlib import Path

# Cardinalities are read from the frozen boxes when the file is present.
# The combinatorial floor does not need the row identities.
root = Path(__file__).resolve().parents[1]
box = root / "results/tables/domain_width_boxes.json"
N = {"spotify": 32833, "vehicles": 48917}
n_card = 26  # integers 5..30 inclusive


def log10_p(n, k):
    # P = 1 / (26 * C(n, k))
    return -(math.log10(n_card) + sum(math.log10(n - i) - math.log10(i + 1) for i in range(k)))


if box.is_file():
    boxes = json.loads(box.read_text(encoding="utf-8"))
else:
    boxes = None

for name, n in N.items():
    print(f"\n{name} N={n}")
    if boxes:
        ks = [b["reference_cardinality"] for b in boxes if b["domain"] == name]
    else:
        ks = list(range(5, 31))
        print("  (no box file; sweeping k=5..30)")
    logs = [log10_p(n, k) for k in ks]
    print(f"  k min/max {min(ks)}/{max(ks)}")
    print(f"  log10 P(exact ref) per draw: {min(logs):.1f} to {max(logs):.1f}")
    # 120 runs * 1e5 draws
    draws = 120 * 100_000
    expected = sum(10 ** lp * draws for lp in logs) if boxes else None
    if expected is not None:
        print(f"  expected exact-ref hits over 120 runs: {expected:.3e}")
    else:
        # most probable is smallest k
        exp_max = 10 ** max(logs) * draws
        print(f"  expected exact-ref hits if every box had the most probable k: {12 * exp_max:.3e}")
