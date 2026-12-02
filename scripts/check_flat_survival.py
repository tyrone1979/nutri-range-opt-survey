"""Check RVEA and NSGA-II survival when the second objective is constant."""
import numpy as np
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.rvea import RVEA
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.util.ref_dirs import get_reference_directions


class Flat(Problem):
    def __init__(self):
        super().__init__(n_var=1, n_obj=2, n_constr=0, xl=0.0, xu=1.0)

    def _evaluate(self, x, out, *args, **kwargs):
        out["F"] = np.column_stack([x[:, 0] ** 2, np.full(len(x), -3.0)])


def feasible(X):
    return (X[:, 0] >= 0.5) & (X[:, 0] <= 0.6)


def trace(name, algorithm, n_gen=200):
    algorithm.setup(Flat(), termination=("n_gen", n_gen), seed=1)
    ever = False
    first_x = None
    for gen in range(n_gen):
        algorithm.next()
        X = algorithm.pop.get("X")
        ever = ever or bool(feasible(X).any())
        if gen in (0, 1, 18, 19, 20, 21, 50, n_gen - 1):
            print(f"{name} gen={gen + 1} size={len(X)} feasible={int(feasible(X).sum())} "
                  f"x={np.round(np.sort(X[:, 0])[:3], 4).tolist()}", flush=True)
        if gen == 19:
            first_x = X[:, 0].copy()
    X = algorithm.pop.get("X")
    print(f"{name} ever_hit={ever} final_hit={bool(feasible(X).any())} final_size={len(X)}", flush=True)
    return first_x, X[:, 0]


dirs = get_reference_directions("das-dennis", 2, n_partitions=12)
print("first ref dir", dirs[0].tolist(), "count", len(dirs))
print("argmin with nan", int(np.argmin(np.array([0.3, np.nan, 0.1]))))
trace("RVEA", RVEA(ref_dirs=dirs, pop_size=500))
trace("NSGA2", NSGA2(pop_size=500))
