#!/usr/bin/env python3
"""Width-axis feasible-hit rate on Spotify and vehicle matrices.

Same six solvers, population, and evaluation ceiling as E2. No meal constraint.
Each of 12 boxes is centered on one frozen random subset of cardinality 5--30,
with half-width 0.15|z| at factor 1. Factors 0.1, 0.25, and 0.5 scale that
half-width about the center, so the reference subset stays feasible.
Factor 0.5 was already an easy band on Spotify, so the sweep tightens
instead of widening to 1.0 or 1.5.

FHR in the output is ever-hit: 1 if the run entered the feasible set at least
once. final_hit is 1 only if the returned population still contains one.

WIDTH_SMOKE=1 runs one short Spotify check and does not write the frozen boxes.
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
from e1_scaling import FoodSpace, Target
from parallel_jobs import _init_worker
ALGOS = ["MA", "NSGA2", "SPEA2", "Greedy", "RandomRepair", "Random"]
FACTORS = [0.1, 0.25, 0.5]
N_TARGETS = 12
REPEATS = 10
SEED = 42
KMIN, KMAX = 5, 30


def load_numeric(path: Path, cols: list[str]) -> np.ndarray:
    import csv

    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            vals = []
            ok = True
            for c in cols:
                try:
                    v = float(row[c])
                except (TypeError, ValueError):
                    ok = False
                    break
                if v < 0:
                    ok = False
                    break
                vals.append(v)
            if ok:
                rows.append(vals)
    return np.asarray(rows, dtype=np.float64)


def candidate_csv(name: str) -> Path:
    for base in (ROOT / "data/candidates", ROOT / "backup/formula_plan_20261126/data/candidates"):
        path = base / name
        if path.is_file():
            return path
    raise FileNotFoundError(name)


def load_domain(name: str) -> tuple[np.ndarray, list[str]]:
    if name == "spotify":
        cols = ["energy", "acousticness", "valence", "danceability", "speechiness", "instrumentalness"]
        path = candidate_csv("spotify/spotify_songs.csv")
    elif name == "vehicles":
        cols = ["city08", "co2TailpipeGpm", "displ", "fuelCost08"]
        path = candidate_csv("fueleconomy/vehicles.csv")
    else:
        raise ValueError(name)
    return load_numeric(path, cols), cols


def space_of(mat: np.ndarray) -> FoodSpace:
    n = mat.shape[0]
    return FoodSpace(
        nutrients=mat.astype(np.float32),
        meal_tags=np.zeros(n, dtype=np.int8),
        categories=np.zeros(n, dtype=np.int32),
        food_ids=np.arange(n, dtype=np.int32),
        min_foods=KMIN,
        max_foods=KMAX,
        has_meal_constraint=False,
    )


def build_boxes(name: str, mat: np.ndarray, cols: list[str], n_targets: int) -> list[dict]:
    rng = np.random.default_rng(SEED)
    boxes = []
    for i in range(n_targets):
        k = int(rng.integers(KMIN, KMAX + 1))
        idx = np.sort(rng.choice(mat.shape[0], size=k, replace=False))
        z = mat[idx].sum(axis=0)
        half = np.maximum(0.15 * np.abs(z), 1e-6)
        arr = np.column_stack([np.maximum(z - half, 0.0), z + half]).astype(np.float64)
        boxes.append({
            "domain": name,
            "target_id": f"{name}_{i:02d}",
            "columns": cols,
            "reference_index": idx.tolist(),
            "reference_cardinality": k,
            "center": z.tolist(),
            "half_width_f1": half.tolist(),
            "lower_f1": arr[:, 0].tolist(),
            "upper_f1": arr[:, 1].tolist(),
        })
    return boxes


def scale_half(arr: np.ndarray, factor: float) -> np.ndarray:
    lo = arr[:, 0].astype(np.float64)
    hi = arr[:, 1].astype(np.float64)
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * float(factor)
    new_lo = np.maximum(center - half, 0.0)
    new_hi = np.maximum(center + half, new_lo + 1e-6)
    return np.column_stack([new_lo, new_hi]).astype(np.float32)


def target_at(box: dict, factor: float) -> Target:
    base = np.column_stack([box["lower_f1"], box["upper_f1"]]).astype(np.float64)
    arr = scale_half(base, factor)
    cols = list(box["columns"])
    return Target(
        box["target_id"],
        arr[:, 0],
        arr[:, 1],
        cols,
        np.arange(len(cols), dtype=np.int32),
        arr,
    )


def worker_job(job: dict) -> dict:
    from run_benchmark import run_algorithm

    from parallel_jobs import _WORKER_BUDGET, _WORKER_FS

    budget = _WORKER_BUDGET
    t1 = time.time()
    status, err = "ok", ""
    try:
        res = run_algorithm(job["algorithm"], _WORKER_FS, job["target"], budget, job["seed"])
    except Exception as e:  # noqa: BLE001
        status, err = "error", str(e)
        res = {"fhr": 0.0, "ever_hit": 0.0, "final_hit": 0.0, "n_evals": 0, "best_fitness": 0.0}
    row = dict(job["meta"])
    ever = float(res.get("ever_hit", res.get("fhr", 0.0)))
    final = float(res.get("final_hit", res.get("fhr", 0.0)))
    row.update({
        "FHR": ever,
        "final_hit": final,
        "n_evals": res.get("n_evals", 0),
        "BestFit": res.get("best_fitness", 0.0),
        "runtime": time.time() - t1,
        "status": status,
        "error": err,
    })
    return row


def run_domain(name: str, boxes: list[dict], budget: RunBudget, workers: int, out_path: Path, factors, repeats):
    mat, _cols = load_domain(name)
    fs = space_of(mat)
    partial = Path(str(out_path) + ".partial.csv")
    rows = []
    done = set()
    if partial.is_file() and partial.stat().st_size > 0:
        prev = pd.read_csv(partial)
        rows = prev.to_dict("records")
        for r in rows:
            if r.get("domain") == name:
                done.add((name, float(r["sparsity"]), r["algorithm"], r["target_id"], int(r["rep"])))
        print(f"resume {name}: {len(done)} rows", flush=True)
    elif out_path.is_file() and out_path.stat().st_size > 0:
        prev = pd.read_csv(out_path)
        rows = prev.to_dict("records")
        for r in rows:
            if r.get("domain") == name:
                done.add((name, float(r["sparsity"]), r["algorithm"], r["target_id"], int(r["rep"])))

    jobs = []
    for factor in factors:
        for box in boxes:
            if box["domain"] != name:
                continue
            tgt = target_at(box, factor)
            for algo in ALGOS:
                for rep in range(repeats):
                    key = (name, float(factor), algo, box["target_id"], rep)
                    if key in done:
                        continue
                    seed = make_seed(SEED, "domain_width", mat.shape[0], f"{box['target_id']}|{factor}", algo, rep)
                    jobs.append({
                        "algorithm": algo,
                        "target": tgt,
                        "seed": seed,
                        "meta": {
                            "domain": name,
                            "n_rows": int(mat.shape[0]),
                            "n_cols": int(mat.shape[1]),
                            "sparsity": float(factor),
                            "algorithm": algo,
                            "target_id": box["target_id"],
                            "rep": rep,
                            "seed": seed,
                        },
                    })
    planned = len(factors) * sum(b["domain"] == name for b in boxes) * len(ALGOS) * repeats
    print(f"{name}: jobs={len(jobs)} planned={planned} workers={workers} evals={budget.max_evaluations}", flush=True)
    if not jobs:
        return

    t0 = time.time()
    done_n = planned - len(jobs)

    def consume(row: dict) -> None:
        nonlocal done_n
        rows.append(row)
        done_n += 1
        if done_n <= 3 or done_n % 10 == 0 or done_n == planned:
            el = time.time() - t0
            eta_h = (el / max(done_n - (planned - len(jobs)), 1)) * max(planned - done_n, 0) / 3600.0
            print(
                f"  [{done_n}/{planned}] {row['domain']} {row['algorithm']:12s} "
                f"f={row['sparsity']} {row['target_id']} r{row['rep']} "
                f"FHR={float(row['FHR']):.0f} final={float(row['final_hit']):.0f} "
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
    if workers <= 1:
        _init_worker(fs, budget)
        for job in jobs:
            consume(worker_job(job))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(fs, budget)) as ex:
            futs = [ex.submit(worker_job, job) for job in jobs]
            for fut in as_completed(futs):
                consume(fut.result())
    pd.DataFrame(rows).to_csv(partial, index=False)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"wrote {out_path}", flush=True)


def inside_rate(mat: np.ndarray, box: dict, factor: float, n_draw: int, rng: np.random.Generator) -> float:
    arr = scale_half(np.column_stack([box["lower_f1"], box["upper_f1"]]), factor)
    lo = arr[:, 0].astype(np.float64)
    hi = arr[:, 1].astype(np.float64)
    ks = rng.integers(KMIN, KMAX + 1, size=n_draw)
    hit = 0
    n = mat.shape[0]
    for k in range(KMIN, KMAX + 1):
        m = int(np.sum(ks == k))
        if m == 0:
            continue
        pick = rng.integers(0, n, size=(m, k))
        totals = mat[pick].sum(axis=1)
        hit += int(np.all((totals >= lo - 1e-6) & (totals <= hi + 1e-6), axis=1).sum())
    return hit / n_draw


def probe_frequency():
    box_path = ROOT / "results/tables/domain_width_boxes.json"
    boxes = json.loads(box_path.read_text(encoding="utf-8"))
    n_draw = int(os.environ.get("WIDTH_PROBE_DRAWS", "100000"))
    specs = [("spotify", 0.1), ("vehicles", 0.1), ("vehicles", 0.05), ("vehicles", 0.03)]
    mats = {}
    rng = np.random.default_rng(SEED)
    for name, factor in specs:
        if name not in mats:
            mats[name] = load_domain(name)[0]
        rates = []
        for box in boxes:
            if box["domain"] != name:
                continue
            rates.append(inside_rate(mats[name], box, factor, n_draw, rng))
        print(
            f"{name} f={factor} draws/box={n_draw} boxes={len(rates)} "
            f"inside_mean={float(np.mean(rates)):.6g} inside_min={float(np.min(rates)):.6g} "
            f"inside_max={float(np.max(rates)):.6g}",
            flush=True,
        )


def main():
    if os.environ.get("WIDTH_PROBE", "") == "1":
        probe_frequency()
        return
    smoke = os.environ.get("WIDTH_SMOKE", "") == "1"
    factors = [1.0] if smoke else FACTORS
    if os.environ.get("WIDTH_FACTORS"):
        factors = [float(x) for x in os.environ["WIDTH_FACTORS"].split(",") if x.strip()]
    repeats = 1 if smoke else REPEATS
    n_targets = 1 if smoke else N_TARGETS
    domains = ["spotify"] if smoke else ["spotify", "vehicles"]
    if os.environ.get("WIDTH_DOMAINS"):
        domains = [x.strip() for x in os.environ["WIDTH_DOMAINS"].split(",") if x.strip()]
    algos_env = os.environ.get("WIDTH_ALGOS")
    global ALGOS
    if smoke and not algos_env:
        ALGOS = ["MA", "Random"]
    elif algos_env:
        ALGOS = [a.strip() for a in algos_env.split(",") if a.strip()]
    evals = int(os.environ.get("WIDTH_EVALS", "2000" if smoke else "100000"))
    workers = int(os.environ.get("WIDTH_WORKERS", "2" if smoke else "32"))
    budget = RunBudget(pop_size=500, max_evaluations=evals, n_generations=10000, early_stop_feasible=None)
    out_path = ROOT / ("results/raw/domain_width_fhr_smoke.csv" if smoke else "results/raw/domain_width_fhr.csv")
    box_path = ROOT / "results/tables/domain_width_boxes.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    box_path.parent.mkdir(parents=True, exist_ok=True)

    if box_path.is_file() and not smoke:
        boxes = json.loads(box_path.read_text(encoding="utf-8"))
        print(f"loaded {len(boxes)} frozen boxes", flush=True)
    else:
        boxes = []
        for name in ("spotify", "vehicles"):
            mat, cols = load_domain(name)
            boxes.extend(build_boxes(name, mat, cols, n_targets if smoke else N_TARGETS))
        if not smoke:
            box_path.write_text(json.dumps(boxes, indent=2), encoding="utf-8")
            print(f"froze {len(boxes)} boxes -> {box_path}", flush=True)
    boxes = [b for b in boxes if b["domain"] in domains]
    if smoke:
        boxes = boxes[:n_targets]

    for name in domains:
        run_domain(name, boxes, budget, workers, out_path, factors, repeats)


if __name__ == "__main__":
    main()
