#!/usr/bin/env python3
"""Scale axis on the Spotify and vehicle matrices. No new box family.

Three nested pools per matrix. Every pool contains the reference rows of the
twelve frozen boxes, so each box stays attainable, and the remaining rows are
a nested prefix of one seed-42 shuffle. The interval box is held fixed:
Spotify at factor 0.25, vehicles at factor 0.03. Those are the widths whose
six-solver hit rates were away from 1.

Same six solvers, population 500, and 100,000-evaluation ceiling as the width axis.
FHR is ever-hit.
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
from parallel_jobs import _init_worker
from run_domain_width import (
    ALGOS,
    SEED,
    load_domain,
    space_of,
    target_at,
    worker_job,
)

# Width held fixed. Sizes are completed with the full matrix at runtime.
PLAN = {
    "spotify": {"factor": 0.25, "sizes": (8_000, 16_000)},
    "vehicles": {"factor": 0.03, "sizes": (12_000, 24_000)},
}


def nested_indices(n_rows: int, reference: np.ndarray, sizes: list[int]) -> list[np.ndarray]:
    ref = np.unique(reference.astype(np.int64))
    rest = np.setdiff1d(np.arange(n_rows, dtype=np.int64), ref, assume_unique=False)
    rng = np.random.default_rng(SEED)
    rng.shuffle(rest)
    pools = []
    for size in sizes:
        if size < len(ref):
            raise ValueError(f"pool {size} is smaller than the {len(ref)} reference rows")
        if size > n_rows:
            size = n_rows
        take = size - len(ref)
        chosen = np.concatenate([ref, rest[:take]])
        pools.append(np.sort(chosen))
    return pools


def run_pool(name, mat, boxes, indices, factor, budget, workers, out_path: Path, repeats: int):
    sub = mat[indices]
    fs = space_of(sub)
    scale = int(sub.shape[0])
    partial = Path(str(out_path) + ".partial.csv")
    rows = []
    done = set()
    if partial.is_file() and partial.stat().st_size > 0:
        prev = pd.read_csv(partial)
        rows = prev.to_dict("records")
    elif out_path.is_file() and out_path.stat().st_size > 0:
        prev = pd.read_csv(out_path)
        rows = prev.to_dict("records")
    for r in rows:
        if r.get("domain") == name and int(r.get("scale", -1)) == scale:
            done.add((r["algorithm"], r["target_id"], int(r["rep"])))
    use = [b for b in boxes if b["domain"] == name]
    jobs = []
    for box in use:
        tgt = target_at(box, factor)
        for algo in ALGOS:
            for rep in range(repeats):
                key = (algo, box["target_id"], rep)
                if key in done:
                    continue
                seed = make_seed(SEED, "domain_scale", scale, f"{box['target_id']}|{factor}", algo, rep)
                jobs.append({
                    "algorithm": algo,
                    "target": tgt,
                    "seed": seed,
                    "meta": {
                        "domain": name,
                        "scale": scale,
                        "n_rows": scale,
                        "n_cols": int(sub.shape[1]),
                        "sparsity": float(factor),
                        "algorithm": algo,
                        "target_id": box["target_id"],
                        "rep": rep,
                        "seed": seed,
                    },
                })
    planned = len(use) * len(ALGOS) * repeats
    print(
        f"{name} N={scale} f={factor}: jobs={len(jobs)} planned={planned} workers={workers}",
        flush=True,
    )
    if not jobs:
        return
    t0 = time.time()
    done_n = planned - len(jobs)

    def consume(row):
        nonlocal done_n
        rows.append(row)
        done_n += 1
        if done_n <= 2 or done_n % 20 == 0 or done_n == planned:
            el = time.time() - t0
            finished = max(done_n - (planned - len(jobs)), 1)
            eta_h = (el / finished) * max(planned - done_n, 0) / 3600.0
            print(
                f"  [{done_n}/{planned}] {row['domain']} N={row['scale']} {row['algorithm']:12s} "
                f"{row['target_id']} r{row['rep']} FHR={float(row['FHR']):.0f} "
                f"t={float(row['runtime']):.1f}s {row['status']} ETA={eta_h:.1f}h",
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


def main():
    smoke = os.environ.get("SCALE_SMOKE", "") == "1"
    workers = int(os.environ.get("SCALE_WORKERS", "2" if smoke else "32"))
    repeats = 1 if smoke else 10
    evals = int(os.environ.get("SCALE_EVALS", "2000" if smoke else "100000"))
    budget = RunBudget(pop_size=500, max_evaluations=evals, n_generations=10000, early_stop_feasible=None)
    box_path = ROOT / "results/tables/domain_width_boxes.json"
    out_path = ROOT / ("results/raw/domain_scale_fhr_smoke.csv" if smoke else "results/raw/domain_scale_fhr.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    boxes = json.loads(box_path.read_text(encoding="utf-8"))
    domains = ["spotify"] if smoke else ["spotify", "vehicles"]
    for name in domains:
        mat, _cols = load_domain(name)
        ref = []
        for box in boxes:
            if box["domain"] == name:
                ref.extend(box["reference_index"])
        sizes = list(PLAN[name]["sizes"]) + [mat.shape[0]]
        if smoke:
            sizes = [sizes[0]]
        pools = nested_indices(mat.shape[0], np.asarray(ref, dtype=np.int64), sizes)
        factor = PLAN[name]["factor"]
        use_boxes = boxes
        if smoke:
            use_boxes = [b for b in boxes if b["domain"] == name][:1]
        saved = ALGOS[:]
        if smoke:
            from run_domain_width import ALGOS as width_algos
            width_algos[:] = ["Random"]
        try:
            for indices in pools:
                run_pool(name, mat, use_boxes, indices, factor, budget, workers, out_path, repeats)
        finally:
            if smoke:
                from run_domain_width import ALGOS as width_algos
                width_algos[:] = saved


if __name__ == "__main__":
    main()
