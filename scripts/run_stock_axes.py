#!/usr/bin/env python3
"""Scale and dimension axes on the linear stock matrix.

Sixteen columns when the sector collapse succeeds: mean return, volatility,
three Fama-French exposures, and eleven sector indicators. Scale uses all
columns on nested pools of 500, 1,500, and the full pool. Dimension uses the
full pool and column prefixes 6, 9, 12, and 16. The full-pool, 16-column cell
is run once.

Lower bounds are not clamped at 0, because returns and exposures are signed.
Sector half-widths are at least one stock at factor 1, so a sector the
reference subset does not use is not a 1e-6 knife edge.

The factor is chosen from a uniform-cardinality probe before any solver runs.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_core import RunBudget, make_seed
from build_stock_linear import build
from e1_scaling import Target
from parallel_jobs import _init_worker
from run_domain_width import ALGOS, KMAX, KMIN, SEED, space_of, worker_job

MATRIX = ROOT / "data/candidates/stocks/stock_linear.csv"
META = ROOT / "data/candidates/stocks/stock_meta.json"
BOXES = ROOT / "results/tables/stock_boxes.json"
FACTOR_PATH = ROOT / "results/tables/stock_factor.json"
PROBE_FACTORS = (0.5, 1.0, 2.0)
DIMS = (6, 9, 12, 16)


def load_matrix() -> tuple[np.ndarray, list[str]]:
    if not MATRIX.is_file():
        build()
    frame = pd.read_csv(MATRIX)
    cols = list(frame.columns)
    return frame.to_numpy(dtype=np.float64), cols


def make_boxes(mat: np.ndarray, cols: list[str]) -> list[dict]:
    if BOXES.is_file():
        return json.loads(BOXES.read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    sector = np.array([c.startswith("sector_") for c in cols])
    boxes = []
    for i in range(12):
        k = int(rng.integers(KMIN, KMAX + 1))
        idx = np.sort(rng.choice(mat.shape[0], size=k, replace=False))
        z = mat[idx].sum(axis=0)
        half = np.maximum(0.15 * np.abs(z), 1e-6)
        half = np.where(sector, np.maximum(half, 1.0), half)
        boxes.append({
            "domain": "stocks",
            "target_id": f"stocks_{i:02d}",
            "columns": cols,
            "reference_index": idx.tolist(),
            "reference_cardinality": int(k),
            "center": z.tolist(),
            "half_width_f1": half.tolist(),
        })
    BOXES.parent.mkdir(parents=True, exist_ok=True)
    BOXES.write_text(json.dumps(boxes))
    return boxes


def bounds(box: dict, factor: float, n_cols: int) -> tuple[np.ndarray, np.ndarray]:
    center = np.asarray(box["center"][:n_cols], dtype=np.float64)
    half = np.asarray(box["half_width_f1"][:n_cols], dtype=np.float64) * float(factor)
    return center - half, center + half


def target_of(box: dict, factor: float, n_cols: int) -> Target:
    lo, hi = bounds(box, factor, n_cols)
    arr = np.column_stack([lo, hi]).astype(np.float32)
    cols = list(box["columns"][:n_cols])
    return Target(box["target_id"], arr[:, 0], arr[:, 1], cols, np.arange(n_cols, dtype=np.int32), arr)


def choose_factor(mat: np.ndarray, boxes: list[dict]) -> float:
    if FACTOR_PATH.is_file():
        return float(json.loads(FACTOR_PATH.read_text())["factor"])
    rng = np.random.default_rng(SEED)
    n_draw = 20000
    scores = []
    for factor in PROBE_FACTORS:
        hits = []
        for box in boxes:
            lo, hi = bounds(box, factor, mat.shape[1])
            got = 0
            for _ in range(n_draw):
                k = int(rng.integers(KMIN, KMAX + 1))
                idx = rng.choice(mat.shape[0], size=k, replace=False)
                total = mat[idx].sum(axis=0)
                got += int(np.all(total >= lo - 1e-6) and np.all(total <= hi + 1e-6))
            hits.append(got / n_draw)
        mean = float(np.mean(hits))
        scores.append((factor, mean))
        print(f"probe f={factor} inside={mean:.3e}", flush=True)
    positive = [item for item in scores if item[1] > 0]
    if not positive:
        raise RuntimeError("probe found no feasible draw at f=0.5, 1, or 2; solvers not started")
    # Prefer a rare box. Saturated Random (inside near 1e-4 or above) is avoided when a rarer positive factor exists.
    rare = [item for item in positive if item[1] < 5e-5]
    chosen = min(rare or positive, key=lambda item: item[0] if rare else abs(np.log10(item[1]) - (-5)))
    if rare:
        chosen = min(rare, key=lambda item: item[0])
    FACTOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    FACTOR_PATH.write_text(json.dumps({"factor": chosen[0], "probe": scores}))
    print(f"chosen factor {chosen[0]}", flush=True)
    return float(chosen[0])


def nested_indices(n_rows: int, reference: np.ndarray, size: int) -> np.ndarray:
    ref = np.unique(reference.astype(np.int64))
    rest = np.setdiff1d(np.arange(n_rows, dtype=np.int64), ref, assume_unique=False)
    rng = np.random.default_rng(SEED)
    rng.shuffle(rest)
    take = min(size, n_rows) - len(ref)
    if take < 0:
        raise ValueError(f"pool {size} smaller than {len(ref)} reference rows")
    return np.sort(np.concatenate([ref, rest[:take]]))


def run_cell(mat, boxes, indices, factor, n_cols, axis, out_path: Path, workers: int, repeats: int, budget):
    sub = mat[indices][:, :n_cols]
    # Keep the column prefix by zeroing nothing: pass only the prefix columns.
    fs = space_of(sub)
    scale = int(sub.shape[0])
    partial = Path(str(out_path) + ".partial.csv")
    rows = []
    if partial.is_file() and partial.stat().st_size > 0:
        rows = pd.read_csv(partial).to_dict("records")
    elif out_path.is_file() and out_path.stat().st_size > 0:
        rows = pd.read_csv(out_path).to_dict("records")
    done = set()
    for r in rows:
        if r.get("axis") == axis and int(r.get("scale", -1)) == scale and int(r.get("n_cols", -1)) == n_cols:
            done.add((r["algorithm"], r["target_id"], int(r["rep"])))
    trimmed = []
    for box in boxes:
        copy = dict(box)
        copy["columns"] = list(box["columns"][:n_cols])
        copy["center"] = list(box["center"][:n_cols])
        copy["half_width_f1"] = list(box["half_width_f1"][:n_cols])
        trimmed.append(copy)
    jobs = []
    for box in trimmed:
        tgt = target_of(box, factor, n_cols)
        for algo in ALGOS:
            for rep in range(repeats):
                if (algo, box["target_id"], rep) in done:
                    continue
                seed = make_seed(SEED, "stock_axes", scale, f"{axis}|{n_cols}|{box['target_id']}|{factor}", algo, rep)
                jobs.append({
                    "algorithm": algo,
                    "target": tgt,
                    "seed": seed,
                    "meta": {
                        "domain": "stocks",
                        "axis": axis,
                        "scale": scale,
                        "n_rows": scale,
                        "n_cols": n_cols,
                        "sparsity": float(factor),
                        "algorithm": algo,
                        "target_id": box["target_id"],
                        "rep": rep,
                        "seed": seed,
                    },
                })
    planned = len(trimmed) * len(ALGOS) * repeats
    print(f"{axis} N={scale} cols={n_cols} f={factor}: jobs={len(jobs)} planned={planned}", flush=True)
    if not jobs:
        return
    t0 = time.time()
    done_n = planned - len(jobs)

    def consume(row):
        nonlocal done_n
        rows.append(row)
        done_n += 1
        if done_n <= 2 or done_n % 20 == 0 or done_n == planned:
            finished = max(done_n - (planned - len(jobs)), 1)
            eta_h = ((time.time() - t0) / finished) * max(planned - done_n, 0) / 3600.0
            print(
                f"  [{done_n}/{planned}] {row['axis']} N={row['scale']} p={row['n_cols']} "
                f"{row['algorithm']:12s} {row['target_id']} r{row['rep']} FHR={float(row['FHR']):.0f} "
                f"{row['status']} ETA={eta_h:.1f}h",
                flush=True,
            )
        if done_n % 20 == 0 or done_n == planned:
            pd.DataFrame(rows).to_csv(partial, index=False)

    if workers > 1:
        try:
            mp.set_start_method("fork")
        except RuntimeError:
            pass
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(fs, budget)) as ex:
            futs = [ex.submit(worker_job, job) for job in jobs]
            for fut in as_completed(futs):
                consume(fut.result())
    else:
        _init_worker(fs, budget)
        for job in jobs:
            consume(worker_job(job))
    pd.DataFrame(rows).to_csv(partial, index=False)
    pd.DataFrame(rows).to_csv(out_path, index=False)


def main() -> None:
    mat, cols = load_matrix()
    print(f"matrix {mat.shape[0]} x {mat.shape[1]}", flush=True)
    boxes = make_boxes(mat, cols)
    factor = choose_factor(mat, boxes)
    ref = []
    for box in boxes:
        ref.extend(box["reference_index"])
    ref = np.asarray(ref, dtype=np.int64)
    n = mat.shape[0]
    p = mat.shape[1]
    if n >= 3000:
        sizes = [500, 1500, 3000]
    elif n >= 1500:
        sizes = [500, 1000, n]
    else:
        sizes = [max(KMAX * 12, n // 2), n]
    dims = [d for d in DIMS if d <= p]
    if p not in dims:
        dims.append(p)
    workers = int(os.environ.get("STOCK_WORKERS", "32"))
    repeats = 10
    budget = RunBudget(pop_size=500, max_evaluations=100000, n_generations=10000, early_stop_feasible=None)
    out = ROOT / "results/raw/stock_axes_fhr.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    # Full column count at full N is the dimension axis's last cell. Scale runs the smaller pools only, plus full N.
    for size in sizes:
        run_cell(mat, boxes, nested_indices(n, ref, size), factor, p, "scale", out, workers, repeats, budget)
    for dim in dims:
        if dim == p and n in sizes:
            continue
        run_cell(mat, boxes, np.arange(n), factor, dim, "dim", out, workers, repeats, budget)


if __name__ == "__main__":
    main()
