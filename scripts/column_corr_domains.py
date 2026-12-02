"""Column-correlation summaries for the three coefficient matrices.

Pearson correlation of the columns actually used. Reports the off-diagonal
mean absolute correlation and the condition number of the correlation matrix.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import common as cm


def summarize(name: str, mat: np.ndarray, cols: list[str]) -> None:
    x = np.asarray(mat, dtype=np.float64)
    x = x[np.isfinite(x).all(axis=1)]
    corr = np.corrcoef(x, rowvar=False)
    off = corr[~np.eye(corr.shape[0], dtype=bool)]
    ev = np.linalg.eigvalsh(corr)
    print(f"\n{name} n={x.shape[0]} p={x.shape[1]}")
    print("cols:", ", ".join(cols))
    print(f"mean |off|={np.mean(np.abs(off)):.3f}  median |off|={np.median(np.abs(off)):.3f}")
    print(f"min off={off.min():.3f}  max off={off.max():.3f}")
    print(f"eig min={ev.min():.4f} max={ev.max():.3f} cond={ev.max() / ev.min():.2f}")
    with np.printoptions(precision=2, suppress=True, linewidth=120):
        print(corr)


def main() -> None:
    food, _, nutrients, _ = cm.load_data(
        str(ROOT / "data/nhanes.csv"),
        str(ROOT / "data/food_type.csv"),
        str(ROOT / "data/target.csv"),
    )
    summarize("food", food, list(nutrients))

    def load(rel: str, cols: list[str]) -> np.ndarray:
        for base in (ROOT / "data/candidates", ROOT / "backup/formula_plan_20261126/data/candidates"):
            path = base / rel
            if path.is_file():
                frame = pd.read_csv(path, usecols=cols)
                for c in cols:
                    frame[c] = pd.to_numeric(frame[c], errors="coerce")
                frame = frame.dropna()
                if rel.startswith("fueleconomy"):
                    frame = frame[(frame[cols] > 0).all(axis=1)]
                return frame[cols].to_numpy(dtype=np.float64)
        raise FileNotFoundError(rel)

    sp_cols = [
        "energy", "acousticness", "valence", "danceability", "speechiness", "instrumentalness",
    ]
    vh_cols = ["city08", "co2TailpipeGpm", "displ", "fuelCost08"]
    summarize("spotify", load("spotify/spotify_songs.csv", sp_cols), sp_cols)
    summarize("vehicles", load("fueleconomy/vehicles.csv", vh_cols), vh_cols)


if __name__ == "__main__":
    main()
