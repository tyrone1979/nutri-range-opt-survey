"""Construct arithmetic instances for the SWEVO case checks.

Cases
-----
- empty_equal / empty_unequal: empty certificates (Lemma empty).
- short_equal_gain: equal-gain face walk within RandomRepair step bound.
- long_equal_gain: same geometry, walk longer than the step bound (observe only).
- inverted: cardinality box with ε < w/C and one category per row (Proposition).
- not_inverted: same structure with ε > w/C (observe only).
- multi_inverted / multi_not_inverted: two nutrients; one-row certificate
  σ(T)<w/C (or σ(T)>w/C). Final-hit names only MA among the five reps;
  RandomRepair and Greedy are observe-only.

Predictions are written before any solver runs. Constants 20/30 appear only as
operator parameters (step bound, default window), never as case cuts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DIVERSITY_WEIGHT = 10.0  # common.DIVERSITY_WEIGHT


def _ids_one_category_each(n: int) -> np.ndarray:
    """Row indices 0..n-1 that also give n distinct get_food_category labels.

    Labels are the full string for 0..9 and the first two digits thereafter, so
    n <= 100 keeps them unique. The ids must index matrix rows directly.
    """
    if n > 100:
        raise ValueError("at most 100 distinct categories with get_food_category")
    ids = np.arange(n, dtype=np.int32)
    labels = [str(int(i)) if i < 10 else str(int(i))[:2] for i in ids]
    if len(set(labels)) != n:
        raise ValueError(f"category collision for n={n}")
    return ids


def inverted_instance(
    n: int = 80,
    kmin: int = 5,
    kmax: int = 30,
    b: int = 20,
    eps: float | None = None,
    step_bound: int = 20,
    seed: int = 0,
) -> dict:
    """Cardinality box; every row value eps; C=n; require eps < w/C and kmax-b+1 <= step_bound."""
    assert n >= kmax >= b >= kmin >= 1
    C = n
    w = DIVERSITY_WEIGHT
    if eps is None:
        eps = 0.5 * (w / C)
    assert eps < w / C, "inverted requires eps < w/C"
    assert kmax - b + 1 <= step_bound, "RandomRepair must be able to finish the walk"
    mat = np.full((n, 1), float(eps), dtype=np.float64)
    lo = np.array([eps * kmin], dtype=np.float64)
    hi = np.array([eps * b], dtype=np.float64)
    K = kmax - kmin + 1
    a = kmax - b
    P = 500
    return {
        "name": f"inverted_n{n}_b{b}_s{seed}",
        "case": "inverted",
        "mat": mat,
        "lo": lo,
        "hi": hi,
        "kmin": kmin,
        "kmax": kmax,
        "food_ids": _ids_one_category_each(n),
        "meal_tags": np.zeros(n, dtype=np.int8),
        "has_meal_constraint": False,
        "eps": float(eps),
        "b": int(b),
        "w": float(w),
        "C": int(C),
        "step_bound": int(step_bound),
        "seed": int(seed),
        "predict": {
            # Five representatives: NSGA2 stands for the front-ordered class.
            "ever_hit_opt": ["NSGA2", "RVEA"],
            "ever_hit_note": "included when the run ever-hits; probability >= 1-(a/K)^P",
            "final_hit_opt": ["MA", "RandomRepair", "Greedy"],
            "final_violation_opt": ["MA", "RandomRepair", "Greedy"],
            "final_violation_value": 0.0,
            "excluded_from_final": ["NSGA2", "RVEA"],
            "algorithms": ["NSGA2", "RVEA", "MA", "RandomRepair", "Greedy"],
            "prob_ever_hit_lb": float(1.0 - (a / K) ** P),
            "prob_rvea_hyp_lb": float(1.0 - a * (1.0 - (a - 1) / K) ** P),
            "a": int(a),
            "K": int(K),
            "P": int(P),
        },
    }


def not_inverted_instance(
    n: int = 80,
    kmin: int = 5,
    kmax: int = 30,
    b: int = 20,
    step_bound: int = 20,
    seed: int = 0,
) -> dict:
    C = n
    w = DIVERSITY_WEIGHT
    eps = 2.0 * (w / C)
    assert eps > w / C
    mat = np.full((n, 1), float(eps), dtype=np.float64)
    return {
        "name": f"not_inverted_n{n}_b{b}_s{seed}",
        "case": "not_inverted",
        "mat": mat,
        "lo": np.array([eps * kmin]),
        "hi": np.array([eps * b]),
        "kmin": kmin,
        "kmax": kmax,
        "food_ids": _ids_one_category_each(n),
        "meal_tags": np.zeros(n, dtype=np.int8),
        "has_meal_constraint": False,
        "eps": float(eps),
        "b": int(b),
        "w": float(w),
        "C": int(C),
        "step_bound": int(step_bound),
        "seed": int(seed),
        "predict": {
            "ever_hit_opt": None,
            "final_hit_opt": None,
            "note": "observe only; inversion hypothesis false",
        },
    }


def empty_equal(n: int = 40, kmin: int = 5, kmax: int = 30, seed: int = 0) -> dict:
    """All rows equal; floor above kmax * max => empty. Equal marginal decrease."""
    mat = np.ones((n, 1), dtype=np.float64)
    lo = np.array([float(kmax) + 1.0])
    hi = np.array([float(kmax) + 10.0])
    return {
        "name": f"empty_equal_n{n}_s{seed}",
        "case": "empty_equal",
        "mat": mat,
        "lo": lo,
        "hi": hi,
        "kmin": kmin,
        "kmax": kmax,
        "food_ids": np.arange(n, dtype=np.int32),
        "meal_tags": np.zeros(n, dtype=np.int8),
        "has_meal_constraint": False,
        "seed": int(seed),
        "predict": {
            "ever_hit_opt": "all_zero",
            "final_hit_opt": "all_zero",
            "first_hit": "undefined",
            "final_fsc": "all_zero",
        },
    }


def empty_unequal(n: int = 40, kmin: int = 5, kmax: int = 30, seed: int = 0) -> dict:
    mat = np.ones((n, 1), dtype=np.float64)
    mat[0, 0] = 2.0
    lo = np.array([float(kmax) * 2.0 + 1.0])
    hi = np.array([float(kmax) * 2.0 + 10.0])
    return {
        "name": f"empty_unequal_n{n}_s{seed}",
        "case": "empty_unequal",
        "mat": mat,
        "lo": lo,
        "hi": hi,
        "kmin": kmin,
        "kmax": kmax,
        "food_ids": np.arange(n, dtype=np.int32),
        "meal_tags": np.zeros(n, dtype=np.int8),
        "has_meal_constraint": False,
        "seed": int(seed),
        "predict": {
            "ever_hit_opt": "all_zero",
            "final_hit_opt": "all_zero",
            "first_hit": "undefined",
            "final_fsc": "all_zero",
        },
    }


def short_equal_gain(
    n: int = 40,
    kmin: int = 5,
    kmax: int = 30,
    floor: int = 16,
    step_bound: int = 20,
    seed: int = 0,
) -> dict:
    """Identical rows; box [floor, kmax]; walk length from kmin is floor-kmin <= step_bound."""
    assert floor - kmin <= step_bound
    mat = np.ones((n, 1), dtype=np.float64)
    return {
        "name": f"short_equal_n{n}_f{floor}_s{seed}",
        "case": "short_equal_gain",
        "mat": mat,
        "lo": np.array([float(floor)]),
        "hi": np.array([float(kmax)]),
        "kmin": kmin,
        "kmax": kmax,
        "food_ids": np.arange(n, dtype=np.int32),
        "meal_tags": np.zeros(n, dtype=np.int8),
        "has_meal_constraint": False,
        "step_bound": int(step_bound),
        "seed": int(seed),
        "predict": {
            "first_hit_opt": ["RandomRepair"],
            "final_hit_opt": ["RandomRepair"],
            "final_violation_opt": "final_hitters",
            "note": "unique first-hit only if RR count < other first-batch sizes",
        },
    }


def long_equal_gain(
    n: int = 40,
    kmin: int = 5,
    kmax: int = 30,
    floor: int = 28,
    step_bound: int = 20,
    seed: int = 0,
) -> dict:
    assert floor - kmin > step_bound
    mat = np.ones((n, 1), dtype=np.float64)
    return {
        "name": f"long_equal_n{n}_f{floor}_s{seed}",
        "case": "long_equal_gain",
        "mat": mat,
        "lo": np.array([float(floor)]),
        "hi": np.array([float(kmax)]),
        "kmin": kmin,
        "kmax": kmax,
        "food_ids": np.arange(n, dtype=np.int32),
        "meal_tags": np.zeros(n, dtype=np.int8),
        "has_meal_constraint": False,
        "step_bound": int(step_bound),
        "seed": int(seed),
        "predict": {"note": "observe only; walk longer than step bound"},
    }


def _sigma(total: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.maximum(0.0, lo - total).sum() + np.maximum(0.0, total - hi).sum())


def multi_inverted_instance(
    n: int = 80,
    kmin: int = 5,
    kmax: int = 30,
    b: int = 20,
    seed: int = 0,
    invert: bool = True,
) -> dict:
    """Two nutrients; feasible S of b ordinary rows; specialist creates one-row certificate.

    Ordinary rows are (1, 1). Box is [b, b] x [b, b] so S = first b rows is feasible.
    Specialist is row b with (delta, 0); T = S ∪ {specialist} has σ = delta.
    invert=True uses delta < w/C; invert=False uses delta > w/C.
    """
    assert n > b >= kmin and b + 1 <= kmax and n <= 100
    C = n
    w = DIVERSITY_WEIGHT
    threshold = w / C
    delta = 0.5 * threshold if invert else 2.0 * threshold
    mat = np.ones((n, 2), dtype=np.float64)
    mat[b, :] = (delta, 0.0)  # specialist; remaining rows stay (1,1)
    # rows b+1 .. n-1 also (1,1); S uses 0..b-1
    lo = np.array([float(b), float(b)], dtype=np.float64)
    hi = np.array([float(b), float(b)], dtype=np.float64)
    S = np.arange(b, dtype=np.int32)
    T = np.arange(b + 1, dtype=np.int32)
    sig_T = _sigma(mat[T].sum(axis=0), lo, hi)
    sig_S = _sigma(mat[S].sum(axis=0), lo, hi)
    assert sig_S == 0.0
    if invert:
        assert sig_T < threshold
    else:
        assert sig_T > threshold
    case = "multi_inverted" if invert else "multi_not_inverted"
    name = f"{case}_n{n}_b{b}_s{seed}"
    predict = {
        "certificate": {
            "S": list(map(int, S)),
            "specialist": int(b),
            "sigma_T": float(sig_T),
            "w_over_C": float(threshold),
            "inverted": bool(invert),
        },
        "algorithms": ["NSGA2", "RVEA", "MA", "RandomRepair", "Greedy"],
    }
    if invert:
        predict.update({
            "ever_hit_opt": ["NSGA2", "RVEA"],
            "final_hit_opt": ["MA"],
            "final_violation_opt": ["MA"],
            "excluded_from_final": ["NSGA2", "RVEA"],
            "observe_only": ["RandomRepair", "Greedy"],
            "note": "multi-nutrient Theorem: RR/Greedy not named",
        })
    else:
        predict.update({
            "ever_hit_opt": None,
            "final_hit_opt": None,
            "note": "observe only; one-row certificate fails (not inverted)",
        })
    return {
        "name": name,
        "case": case,
        "mat": mat,
        "lo": lo,
        "hi": hi,
        "kmin": kmin,
        "kmax": kmax,
        "food_ids": _ids_one_category_each(n),
        "meal_tags": np.zeros(n, dtype=np.int8),
        "has_meal_constraint": False,
        "eps": float(delta),
        "b": int(b),
        "w": float(w),
        "C": int(C),
        "step_bound": 20,
        "seed": int(seed),
        "predict": predict,
    }


def build_suite(seeds: list[int] | None = None) -> list[dict]:
    if seeds is None:
        seeds = list(range(5))
    out: list[dict] = []
    for s in seeds:
        out.append(empty_equal(seed=s))
        out.append(empty_unequal(seed=s))
        out.append(short_equal_gain(seed=s))
        out.append(long_equal_gain(seed=s))
        out.append(inverted_instance(n=80, b=20, seed=s))
        out.append(not_inverted_instance(n=80, b=20, seed=s))
        out.append(inverted_instance(n=90, b=18, seed=s + 100))
        out.append(inverted_instance(n=60, b=22, seed=s + 200))
    return out


def build_multi_suite(seeds: list[int] | None = None) -> list[dict]:
    if seeds is None:
        seeds = list(range(5))
    out: list[dict] = []
    for s in seeds:
        out.append(multi_inverted_instance(n=80, b=20, seed=s, invert=True))
        out.append(multi_inverted_instance(n=80, b=20, seed=s, invert=False))
        out.append(multi_inverted_instance(n=90, b=18, seed=s + 100, invert=True))
        out.append(multi_inverted_instance(n=60, b=22, seed=s + 200, invert=True))
        out.append(multi_inverted_instance(n=70, b=15, seed=s + 300, invert=True))
    return out


def _to_jsonable(inst: dict) -> dict:
    d = {k: v for k, v in inst.items() if k not in ("mat", "food_ids", "meal_tags", "lo", "hi")}
    d["mat_shape"] = list(inst["mat"].shape)
    d["lo"] = [float(x) for x in np.asarray(inst["lo"]).ravel()]
    d["hi"] = [float(x) for x in np.asarray(inst["hi"]).ravel()]
    d["food_ids_head"] = [int(x) for x in inst["food_ids"][:5]]
    return d


def _write_suite(suite: list[dict], root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    meta = []
    for inst in suite:
        path = root / f"{inst['name']}.npz"
        np.savez_compressed(
            path,
            mat=inst["mat"],
            lo=inst["lo"],
            hi=inst["hi"],
            food_ids=inst["food_ids"],
            meal_tags=inst["meal_tags"],
            kmin=inst["kmin"],
            kmax=inst["kmax"],
            has_meal_constraint=int(inst["has_meal_constraint"]),
            step_bound=int(inst.get("step_bound", 20)),
            eps=float(inst.get("eps", np.nan)),
            b=int(inst.get("b", -1)),
            seed=int(inst["seed"]),
        )
        meta.append(_to_jsonable(inst))
    (root / "suite_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    by = {}
    for m in meta:
        by[m["case"]] = by.get(m["case"], 0) + 1
    print(f"wrote {len(suite)} instances to {root}")
    print("by case:", by)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cases")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--suite", choices=("all", "multi"), default="all")
    args = ap.parse_args()
    if args.suite == "multi":
        _write_suite(build_multi_suite(list(range(args.seeds))), Path(args.out))
    else:
        _write_suite(build_suite(list(range(args.seeds))), Path(args.out))


if __name__ == "__main__":
    main()
