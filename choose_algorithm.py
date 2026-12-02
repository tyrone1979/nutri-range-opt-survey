"""Name an optimal algorithm from the matrix, the box, and the cardinality window.

The name is computed from those inputs and from operator features in the solver
source. None of the fourteen solvers is run.

Optimality is lexicographic under the shared protocol. Three comparisons are
used, in this order:

1. Highest hit rate inside 100000 evaluations.
2. Fewest evaluations until the first feasible subset.
3. Most feasible subsets retained in the returned population.

The third comparison is the size of the final feasible set. RandomRepair
stops each trajectory at the first feasible subset, so the subsets it retains
are entrance points. It is not the leader on this comparison once the first
two have tied. The ``fsc`` field of the eight index-crossover solvers sums
feasible individuals across generations, so that field is not the third
comparison.

Operator features, read from the implementations rather than fit to outcomes:

- RandomRepair takes one face-directed add or delete per evaluation, on either
  face, and stops at the first feasible subset. Its default step cap is 20
  (``simple_baselines.py``).
- GreedyConstruct only adds, and each added row scores up to 50 candidates,
  one evaluation each.
- Every population solver records a hit at the end of a batch. CTAEA is built
  with Das-Dennis ``n_partitions=12`` and no population argument, so that batch
  has 13 members (``baseline_algorithms.py``). The other population solvers use
  500.
- MemeticAlgorithm deletes the member whose removal moves the sum closest to
  the box center, and writes a saved feasible subset back if the final
  population lost it.
- RVEA assigns a population of 500 to those same 13 reference directions. When
  the second objective is constant, angle-penalized distance ranks by violation
  alone, so a child that unions the two specialist rows is kept.
- SPEA2's density term and MOEA/D's neighbor mating can discard that child.
- With a meal constraint the second objective is not constant, so this
  retention argument does not name RVEA.

Three theorems use only those features.

Theorem (face walk). Let ``s`` be the longest canonical face-directed walk
that reaches the box from every cardinality in the window. Each step changes
the selected set by one row. A deletion scores every selected row, so
RandomRepair's deletion matches it. An addition scores 30 uniform candidates,
not the whole pool (``simple_baselines.py``). The addition matches the
canonical step when at least ``n/30`` rows share the optimal gain, which holds
for every row when all rows are equal. Under that hypothesis, and when the
step cap is at least ``s``, RandomRepair's hitting cost from the same start
is ``s``. Greedy pays up to 50 evaluations per addition and cannot delete.
Population solvers report a hit only at the end of a batch. RandomRepair is
then optimal. If a walk cycles, or an addition is not covered by 30 draws, or
the cap is below ``s``, this theorem does not name RandomRepair.

Theorem (coupled extremes). Suppose some canonical walk cycles, every binding
ceiling has its box-center cardinality inside the window, and the single best
row on some positive floor already violates a binding ceiling. The feasible
subsets that remain are built from moderate rows. Deleting the member that
most reduces squared distance to the center is a descent on that distance, and
MemeticAlgorithm is the only solver that performs that deletion and then
restores a saved feasible subset. Greedy has no deletion. Index crossover of
the two extreme rows increases the ceiling violation, because each extreme row
already crosses it. The theorem gives MemeticAlgorithm the only descent
guarantee. Finite-sample hit rates are checked by experiment, not deduced.

Theorem (disjoint specialists). Suppose the walks cycle, the coupled-extreme
certificate is false, two floors have distinct maximizers, each maximizer lies
under every binding ceiling, the sum of those two rows violates a ceiling, and
some other subset that excludes both maximizers lies inside the box with a
legal cardinality. One index-list crossover can place both groups into one
child. An open upper bound puts the box center outside the window, so the
center-directed deletion points at infeasible rows. When the second objective
is constant, RVEA keeps the low-violation child; SPEA2 and MOEA/D need not.
The meal constraint makes the second objective vary, so this branch names MA.

Theorem (no feasible solution). If some floor exceeds the sum of the ``k_max``
largest entries, or some ceiling is below the sum of the ``k_min`` smallest
entries, the instance has no feasible solution. That is a property of the
matrix and the box, not of the solvers. All fourteen hit rates are then 0,
and an optimal algorithm still exists: the comparison that remains is the
violation of the returned subset. RandomRepair is the only solver that
deletes on an upper violation and adds on a lower violation, so it is optimal
on that comparison.

When the second objective varies because of a meal constraint, the constant-
objective hypothesis of the specialist theorem is false. MemeticAlgorithm
still adds, deletes, and restores a feasible subset, so that branch names MA.

When no certificate applies, the same retention argument names MA. One
trajectory of face-directed steps is already known not to be a proof in that
branch, and MA is the only solver that both edits either face and writes a
feasible subset back. The name is always one of the fourteen solvers.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence, Union

import numpy as np

Array = Union[Sequence[float], np.ndarray]

# RandomRepair scores this many uniform candidates on an addition.
ADD_CANDIDATES = 30
DEFAULT_REPAIR_CAP = 20
GREEDY_CANDIDATES = 50


def feasible_set_empty(matrix: np.ndarray, lower: np.ndarray, k_max: int, tol: float) -> bool:
    """True when some floor exceeds every sum of at most ``k_max`` rows."""
    largest = np.max(matrix, axis=0) * k_max
    return bool(np.any(lower > largest + tol))


def ceiling_set_empty(matrix: np.ndarray, upper: np.ndarray, k_min: int, tol: float) -> bool:
    """True when some ceiling is below every sum of at least ``k_min`` rows."""
    order = np.sort(matrix, axis=0)
    smallest = order[:k_min].sum(axis=0)
    return bool(np.any(smallest > upper + tol))


def _as_bounds(matrix: np.ndarray, lower: Array, upper: Array) -> tuple[np.ndarray, np.ndarray]:
    low = np.broadcast_to(np.asarray(lower, dtype=np.float64), (matrix.shape[1],)).copy()
    high = np.broadcast_to(np.asarray(upper, dtype=np.float64), (matrix.shape[1],)).copy()
    return low, high


def _require(constraints: Mapping, key: str):
    if key not in constraints:
        raise KeyError(key)
    return constraints[key]


def identical_rows(matrix: np.ndarray, tol: float) -> bool:
    return not bool(np.any(np.max(matrix, axis=0) - np.min(matrix, axis=0) > tol))


def mean_band(matrix: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> tuple[float, float]:
    """Return A = max L_j/mu_j and B = min U_j/mu_j. Rows must be identical."""
    mu = matrix[0]
    a = np.zeros(matrix.shape[1], dtype=np.float64)
    b = np.full(matrix.shape[1], np.inf)
    positive = mu > 1e-12
    a[positive] = lower[positive] / mu[positive]
    b[positive] = upper[positive] / mu[positive]
    a[lower <= 1e-12] = 0.0
    return float(a.max()), float(b.min())


def distance_to_band(k_min: int, k_max: int, band_low: float, band_high: float) -> Optional[float]:
    """D* when the mean-feasible interval meets the window, else None.

    Lemma, not the general naming rule: when every row is identical the face
    walk from cardinality ``k`` has length exactly the distance from ``k`` to
    the feasible band. A cap of that distance minus one misses the farthest
    start. Measured on equal rows with distance 11.
    """
    if band_low > k_max or band_high < k_min or band_low > band_high:
        return None
    lo = max(float(k_min), band_low)
    hi = min(float(k_max), band_high)
    return float(max(lo - k_min, k_max - hi, 0.0))


def _binding_ceilings(matrix: np.ndarray, upper: np.ndarray, k_max: int, tol: float) -> np.ndarray:
    """Ceilings that some legal subset can violate."""
    return upper < np.max(matrix, axis=0) * k_max - tol


def _violation(total: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.maximum(lower - total, 0.0).sum() + np.maximum(total - upper, 0.0).sum())


def face_walk_steps(
    matrix: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    k_start: int,
    k_min: int,
    k_max: int,
    tol: float,
    max_steps: int = 40,
) -> tuple[Optional[int], bool]:
    """Steps of the canonical face-directed walk, and whether 30 draws can take each addition.

    The start is the subset drawn by a fixed generator for that cardinality.
    The step count is ``None`` when the violation repeats or no legal face move
    remains. The boolean is false when some addition has fewer than ``n/30``
    optimal rows, so RandomRepair's candidate sample need not match the step.
    """
    rng = np.random.default_rng(k_start + 17)
    ind = list(rng.choice(matrix.shape[0], size=k_start, replace=False))
    seen: set[tuple[int, float]] = set()
    realized = True
    n = matrix.shape[0]
    for step in range(max_steps + 1):
        idx = np.asarray(ind, dtype=np.int32)
        total = matrix[idx].sum(axis=0)
        if np.all(total >= lower - tol) and np.all(total <= upper + tol):
            return step, realized
        state = (len(ind), round(_violation(total, lower, upper), 5))
        if state in seen:
            return None, False
        seen.add(state)
        below = lower - total
        above = total - upper
        if np.any(above > tol) and len(ind) > k_min:
            score = matrix[idx] @ np.maximum(above, 0.0)
            ind.pop(int(np.argmax(score)))
        elif np.any(below > tol) and len(ind) < k_max:
            need = np.maximum(below, 0.0)
            gains = matrix @ need
            gains[idx] = -1e300
            best = float(np.max(gains))
            n_best = int(np.sum(gains >= best - tol))
            if n > ADD_CANDIDATES and n_best * ADD_CANDIDATES < n:
                realized = False
            ind.append(int(np.argmax(gains)))
        else:
            return None, False
    return None, False


def walk_length(
    matrix: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    k_min: int,
    k_max: int,
    tol: float,
) -> tuple[Optional[int], bool]:
    """Longest canonical walk, and whether RandomRepair can realize every addition."""
    longest = 0
    realized = True
    for k in range(k_min, k_max + 1):
        steps, step_ok = face_walk_steps(matrix, lower, upper, k, k_min, k_max, tol)
        if steps is None:
            return None, False
        longest = max(longest, steps)
        realized = realized and step_ok
    return longest, realized


def center_inside_window(
    matrix: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    k_min: int,
    k_max: int,
    tol: float,
) -> bool:
    """True when every binding ceiling has its midpoint cardinality in the window."""
    ceilings = np.where(_binding_ceilings(matrix, upper, k_max, tol))[0]
    if ceilings.size == 0:
        return False
    mu = np.maximum(matrix.mean(axis=0), 1e-12)
    for j in ceilings:
        midpoint = 0.5 * (max(float(lower[j]), 0.0) + float(upper[j])) / mu[j]
        if midpoint < k_min - tol or midpoint > k_max + tol:
            return False
    return True


def extremes_coupled(
    matrix: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    k_min: int,
    k_max: int,
    tol: float,
) -> bool:
    """True when a floor's best row already crosses a binding ceiling."""
    if not center_inside_window(matrix, lower, upper, k_min, k_max, tol):
        return False
    ceilings = _binding_ceilings(matrix, upper, k_max, tol)
    floors = np.where(lower > tol)[0]
    for j in floors:
        row = matrix[int(np.argmax(matrix[:, j]))]
        if np.any(row[ceilings] > upper[ceilings] + tol):
            return True
    return False


def _witness_excludes(
    matrix: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    k_min: int,
    k_max: int,
    banned: Sequence[int],
    tol: float,
) -> bool:
    """True when a feasible subset avoids ``banned`` rows. Constructive certificate."""
    chosen: list[int] = []
    total = np.zeros(matrix.shape[1], dtype=np.float64)
    blocked = np.zeros(matrix.shape[0], dtype=bool)
    blocked[list(banned)] = True
    for _ in range(k_max):
        legal = k_min <= len(chosen) <= k_max
        if legal and np.all(total >= lower - tol) and np.all(total <= upper + tol):
            return True
        need = np.maximum(lower - total, 0.0)
        score = matrix @ need
        score[blocked] = -1e300
        if chosen:
            score[np.asarray(chosen, dtype=np.int32)] = -1e300
        order = np.argsort(-score)
        placed = False
        for i in order[:300]:
            if score[i] <= 0.0:
                break
            trial = total + matrix[i]
            if np.all(trial <= upper + tol):
                chosen.append(int(i))
                total = trial
                placed = True
                break
        if not placed:
            return False
    return bool(
        k_min <= len(chosen) <= k_max
        and np.all(total >= lower - tol)
        and np.all(total <= upper + tol)
    )


def disjoint_specialists(
    matrix: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    k_min: int,
    k_max: int,
    tol: float,
) -> bool:
    """True when two floor maximizers are each legal, their sum is not, and another subset is."""
    floors = [j for j in range(matrix.shape[1]) if lower[j] > tol]
    ceilings = _binding_ceilings(matrix, upper, k_max, tol)
    if len(floors) < 2 or not np.any(ceilings):
        return False
    for a in range(len(floors)):
        for b in range(a + 1, len(floors)):
            j, ell = floors[a], floors[b]
            ij = int(np.argmax(matrix[:, j]))
            il = int(np.argmax(matrix[:, ell]))
            if ij == il:
                continue
            row_j = matrix[ij]
            row_l = matrix[il]
            each_ok = np.all(row_j <= upper + tol) and np.all(row_l <= upper + tol)
            pair_bad = np.any(row_j + row_l > upper + tol)
            if each_ok and pair_bad and _witness_excludes(
                matrix, lower, upper, k_min, k_max, (ij, il), tol
            ):
                return True
    return False


def classify(constraints: Mapping, features: Mapping) -> str:
    """Return the optimal algorithm. Always one of the fourteen names.

    ``constraints`` holds ``lower``, ``upper``, ``k_min``, ``k_max`` and ``tol``.
    Optional ``repair_cap`` overrides the default step cap of 20.
    Optional ``has_meal_constraint`` records that the second objective varies.
    ``features`` holds ``matrix``.
    """
    matrix = np.asarray(features["matrix"], dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix.reshape(-1, 1)
    lower, upper = _as_bounds(matrix, constraints["lower"], constraints["upper"])
    k_min = int(_require(constraints, "k_min"))
    k_max = int(_require(constraints, "k_max"))
    tol = float(_require(constraints, "tol"))
    if not k_min <= k_max <= matrix.shape[0] or k_min < 1:
        raise ValueError("cardinality window does not fit the matrix")
    # The instance has no feasible solution. Hit rates tie at 0; the optimal
    # algorithm is the one that still reduces the violation from either face.
    if np.any(upper + tol < lower):
        return "RandomRepair"
    if feasible_set_empty(matrix, lower, k_max, tol) or ceiling_set_empty(matrix, upper, k_min, tol):
        return "RandomRepair"
    cap = float(constraints.get("repair_cap", DEFAULT_REPAIR_CAP))
    steps, realized = walk_length(matrix, lower, upper, k_min, k_max, tol)
    if steps is not None and realized and steps <= cap + tol:
        return "RandomRepair"
    meal = bool(constraints.get("has_meal_constraint", False))
    if extremes_coupled(matrix, lower, upper, k_min, k_max, tol):
        return "MA"
    if disjoint_specialists(matrix, lower, upper, k_min, k_max, tol) and not meal:
        return "RVEA"
    return "MA"


def choose_algorithm(constraints: Mapping, features: Mapping) -> str:
    """Return the optimal algorithm."""
    return classify(constraints, features)


def _self_check() -> None:
    tol = 1e-8
    equal = np.ones((80, 1))
    base = {"k_min": 5, "k_max": 30, "tol": tol}
    assert classify({**base, "lower": [50.0], "upper": [1e6]}, {"matrix": equal}) == "RandomRepair"
    assert classify({**base, "lower": [16.0], "upper": [30.0]}, {"matrix": equal}) == "RandomRepair"
    # Cap 10 cannot finish the 11-step walk, so the full-budget editor is named.
    assert classify(
        {**base, "lower": [16.0], "upper": [30.0], "repair_cap": 10},
        {"matrix": equal},
    ) == "MA"
    # Each floor maximizer is under the ceiling; together they cross it.
    # Six moderate rows meet both floors without either maximizer.
    mix = np.vstack([
        np.array([[7.9, 0.2], [0.2, 7.9]]),
        np.repeat([[1.0, 1.0]], 6, axis=0),
    ])
    named = classify(
        {"lower": [6.0, 6.0], "upper": [8.0, 8.0], "k_min": 4, "k_max": 6, "tol": tol},
        {"matrix": mix},
    )
    assert named == "RVEA", named
    meal_named = classify(
        {
            "lower": [6.0, 6.0], "upper": [8.0, 8.0],
            "k_min": 4, "k_max": 6, "tol": tol, "has_meal_constraint": True,
        },
        {"matrix": mix},
    )
    assert meal_named == "MA", meal_named
    print("self-check ok", GREEDY_CANDIDATES)


if __name__ == "__main__":
    _self_check()
