#!/usr/bin/env python3
"""Block-level mean, seed-level SD, and Friedman tests for the transfer runs.

Descriptive rows match the food tables: within each seed, FHR is averaged
over the twelve boxes, then the mean and sample standard deviation are taken
across the ten seeds. Inference matches the design section: the ten runs are
averaged within a box, and a Friedman test treats the boxes as blocks.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
ALGOS = ["MA", "NSGA2", "SPEA2", "Greedy", "RandomRepair", "Random"]


def load(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if any(r["status"] != "ok" for r in rows):
        raise SystemExit(f"non-ok row in {path}")
    return rows


def holm(pairs: list[tuple[str, float]]) -> list[dict]:
    """Holm step-down on a named family. pairs are (label, raw p)."""
    m = len(pairs)
    order = sorted(range(m), key=lambda i: pairs[i][1])
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pairs[i][1])
        adj[i] = min(1.0, running)
    # Enforce monotonicity in the sorted order.
    for rank, i in enumerate(order):
        if rank:
            prev = order[rank - 1]
            adj[i] = max(adj[i], adj[prev])
        adj[i] = min(1.0, adj[i])
    return [
        {"label": pairs[i][0], "p": pairs[i][1], "p_holm": adj[i]}
        for i in order
    ]


def seed_summary(groups: dict[tuple, list[float]]) -> dict:
    """groups[(seed,)] -> list of per-box FHR already reduced, or raw.

    groups key is the replicate index, value is one FHR per box.
    """
    per_seed = []
    for rep in sorted(groups):
        per_seed.append(float(np.mean(groups[rep])))
    arr = np.asarray(per_seed, dtype=float)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)),
        "n_seeds": int(arr.size),
    }


def box_means(records: list[tuple[str, str, float]]) -> dict[str, dict[str, float]]:
    """records are (box, algorithm, fhr) at the run level. Return box -> algo -> mean."""
    acc: dict[tuple[str, str], list[float]] = defaultdict(list)
    for box, algo, fhr in records:
        acc[(box, algo)].append(fhr)
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for (box, algo), vals in acc.items():
        out[box][algo] = float(np.mean(vals))
    return out


def friedman_algos(blocked: dict[str, dict[str, float]]) -> dict:
    boxes = sorted(blocked)
    cols = []
    for algo in ALGOS:
        cols.append(np.asarray([blocked[b][algo] for b in boxes], dtype=float))
    stat, p = friedmanchisquare(*cols)
    return {"chi2": float(stat), "p": float(p), "n_boxes": len(boxes), "k": len(ALGOS)}


def friedman_factor(blocked_by_level: dict[str, dict[str, float]], levels: list[str]) -> dict:
    boxes = sorted(next(iter(blocked_by_level.values())))
    cols = []
    for level in levels:
        cols.append(np.asarray([blocked_by_level[level][b] for b in boxes], dtype=float))
    stat, p = friedmanchisquare(*cols)
    return {"chi2": float(stat), "p": float(p), "n_boxes": len(boxes), "k": len(levels), "levels": levels}


def wilcoxon_pair(a: dict[str, float], b: dict[str, float]) -> dict:
    boxes = sorted(a)
    x = np.asarray([a[k] for k in boxes])
    y = np.asarray([b[k] for k in boxes])
    res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
    return {
        "mean_a": float(x.mean()),
        "mean_b": float(y.mean()),
        "mean_diff": float((x - y).mean()),
        "p": float(res.pvalue),
        "n_nonzero": int(np.sum(x != y)),
    }


def index_runs(rows: list[dict], key_fn) -> dict:
    """Map cell key -> list of (box, algo, rep, fhr)."""
    out = defaultdict(list)
    for r in rows:
        out[key_fn(r)].append((r["target_id"], r["algorithm"], int(r["rep"]), float(r["FHR"])))
    return out


def cell_report(runs: list[tuple[str, str, int, float]]) -> dict:
    by_algo_seed: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    six_seed: dict[int, list[float]] = defaultdict(list)
    # First average algorithms within a seed and box, for the six-solver seed curve.
    seed_box_alg: dict[tuple[int, str, str], float] = {}
    for box, algo, rep, fhr in runs:
        by_algo_seed[algo][rep].append(fhr)
        seed_box_alg[(rep, box, algo)] = fhr
    # One row per run, so seed_box_alg is the run itself.
    boxes = sorted({b for b, _, _, _ in runs})
    reps = sorted({rep for _, _, rep, _ in runs})
    for rep in reps:
        alg_means = []
        for algo in ALGOS:
            vals = [seed_box_alg[(rep, b, algo)] for b in boxes]
            alg_means.append(float(np.mean(vals)))
        six_seed[rep] = alg_means  # not used as a list of boxes; handled below
    # Rebuild six-solver as the equal-weight mean of the six per-box means, then mean over boxes.
    six_by_seed_box: dict[int, list[float]] = defaultdict(list)
    for rep in reps:
        for b in boxes:
            six_by_seed_box[rep].append(float(np.mean([seed_box_alg[(rep, b, algo)] for algo in ALGOS])))
    algos = {algo: seed_summary(by_algo_seed[algo]) for algo in ALGOS}
    blocked = box_means([(b, a, f) for b, a, _, f in runs])
    return {
        "algorithms": algos,
        "six_solver": seed_summary(six_by_seed_box),
        "friedman_algorithms": friedman_algos(blocked),
        "box_algo": {b: blocked[b] for b in blocked},
        "box_six": {
            b: float(np.mean([blocked[b][a] for a in ALGOS])) for b in blocked
        },
    }


def main() -> None:
    scale_rows = load(ROOT / "results" / "raw" / "domain_scale_fhr.csv")
    stock_rows = load(ROOT / "results" / "raw" / "stock_axes_fhr.csv")

    scale_cells = index_runs(
        scale_rows,
        lambda r: (r["domain"], int(r["n_rows"])),
    )
    scale_report = {}
    scale_family = []
    scale_factor_family = []
    factor_blocks: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for key in sorted(scale_cells):
        rep = cell_report(scale_cells[key])
        label = f"{key[0]} N={key[1]}"
        scale_family.append((label, rep["friedman_algorithms"]["p"]))
        factor_blocks[key[0]][str(key[1])] = rep["box_six"]
        scale_report[label] = {
            "six_solver": rep["six_solver"],
            "algorithms": rep["algorithms"],
            "friedman_algorithms": rep["friedman_algorithms"],
        }
    for domain, levels in factor_blocks.items():
        ordered = [str(x) for x in sorted(int(k) for k in levels)]
        fr = friedman_factor(levels, ordered)
        scale_factor_family.append((f"{domain} pool size", fr["p"]))
        scale_report[f"{domain} pool-size Friedman"] = fr
        ends = wilcoxon_pair(levels[ordered[0]], levels[ordered[-1]])
        scale_report[f"{domain} six-solver first vs last"] = ends

    # Spotify MA first vs last, for the sentence that MA drops.
    spotify_ma = {}
    for key, runs in scale_cells.items():
        if key[0] != "spotify":
            continue
        blocked = box_means([(b, a, f) for b, a, _, f in runs if a == "MA"])
        spotify_ma[str(key[1])] = {b: blocked[b]["MA"] for b in blocked}
    spotify_ns = sorted(spotify_ma, key=int)
    scale_report["spotify MA first vs last"] = wilcoxon_pair(
        spotify_ma[spotify_ns[0]], spotify_ma[spotify_ns[-1]]
    )

    stock_cells = index_runs(
        stock_rows,
        lambda r: (r["axis"], int(r["n_cols"] if r["axis"] == "dim" else r["scale"]), int(r["n_cols"])),
    )
    stock_report = {}
    stock_family = []
    scale_levels: dict[str, dict[str, float]] = {}
    dim_levels: dict[str, dict[str, float]] = {}
    for key in sorted(stock_cells, key=lambda k: (k[0], k[1])):
        axis, setting, n_cols = key
        rep = cell_report(stock_cells[key])
        if axis == "scale":
            label = f"scale N={setting}"
            scale_levels[str(setting)] = rep["box_six"]
        else:
            label = f"dim p={n_cols}"
            dim_levels[str(n_cols)] = rep["box_six"]
        stock_family.append((label, rep["friedman_algorithms"]["p"]))
        stock_report[label] = {
            "six_solver": rep["six_solver"],
            "algorithms": {a: rep["algorithms"][a] for a in ALGOS},
            "friedman_algorithms": rep["friedman_algorithms"],
        }
    # Sixteen-column full pool is the scale N=2136 cell. Include it as the last prefix.
    dim_levels["16"] = scale_levels["2136"]
    stock_factor = []
    fr_s = friedman_factor(scale_levels, [str(x) for x in sorted(int(k) for k in scale_levels)])
    fr_d = friedman_factor(dim_levels, ["6", "9", "12", "16"])
    stock_factor.append(("stock pool size", fr_s["p"]))
    stock_factor.append(("stock prefix", fr_d["p"]))
    stock_report["scale pool-size Friedman"] = fr_s
    stock_report["dimension prefix Friedman"] = fr_d
    stock_report["scale six-solver first vs last"] = wilcoxon_pair(scale_levels["500"], scale_levels["2136"])
    stock_report["dimension six-solver 6 vs 16"] = wilcoxon_pair(dim_levels["6"], dim_levels["16"])

    out = {
        "scale": scale_report,
        "scale_algorithm_holm": holm(scale_family),
        "scale_factor_holm": holm(scale_factor_family),
        "stock": stock_report,
        "stock_algorithm_holm": holm(stock_family),
        "stock_factor_holm": holm(stock_factor),
    }
    dest = ROOT / "results" / "tables" / "transfer_inference.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(dest)
    print("--- scale factor ---")
    print(json.dumps(out["scale_factor_holm"], indent=2))
    print("--- scale algorithm holm ---")
    print(json.dumps(out["scale_algorithm_holm"], indent=2))
    print("--- stock factor ---")
    print(json.dumps(out["stock_factor_holm"], indent=2))
    print("--- stock algorithm holm ---")
    print(json.dumps(out["stock_algorithm_holm"], indent=2))
    for label, rep in scale_report.items():
        if "six_solver" in rep:
            s = rep["six_solver"]
            print(f"{label} six {s['mean']:.4f} ± {s['sd']:.4f}")
    print("spotify MA", json.dumps(scale_report["spotify MA first vs last"]))
    for label, rep in stock_report.items():
        if isinstance(rep, dict) and "six_solver" in rep:
            s = rep["six_solver"]
            print(f"{label} six {s['mean']:.4f} ± {s['sd']:.4f}")
    print("stock contrasts", json.dumps({
        "scale": stock_report["scale six-solver first vs last"],
        "dim": stock_report["dimension six-solver 6 vs 16"],
    }))


if __name__ == "__main__":
    main()
