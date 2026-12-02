#!/usr/bin/env python3
"""G1a gate on completed train_fit_v2 targets (4 algos x R=5 each).

Exit 0 = pass (continue), 2 = not enough complete targets yet,
Exit 1 = fail gate (should stop training).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw" / "family_labels_train_fit_v2.csv.partial.csv"
FEAT = ROOT / "results" / "formula" / "instance_features.csv"
OUT = ROOT / "results" / "formula" / "gate_train_fit_v2.json"

TRAIN_REPS = ["SMSEMOA", "MOEAD", "CTAEA", "Greedy"]
ALGO_TO_FAMILY = {
    "SMSEMOA": "A_dominance",
    "MOEAD": "B_reference",
    "CTAEA": "C_feasibility",
    "Greedy": "D_constructive",
}
FAMILY_ORDER = ["A_dominance", "B_reference", "C_feasibility", "D_constructive"]
REPS = 5
# gates
MIN_COMPLETE = int(__import__("os").environ.get("GATE_MIN_COMPLETE", "80"))
MIN_PP_OVER_MAJ = float(__import__("os").environ.get("GATE_MIN_PP", "0.05"))  # +5pp on CV
MIN_CLASS_FRAC = float(__import__("os").environ.get("GATE_MIN_CLASS_FRAC", "0.03"))


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"] == "ok"]
    g = ok.groupby(["target_idx", "algorithm"], as_index=False).agg(
        ever_hit=("ever_hit", "mean"),
        final_hit=("final_hit", "mean"),
        final_fsc=("final_fsc", "mean"),
        n_reps=("rep", "count"),
    )
    if "final_fsc_ratio" in ok.columns:
        r = ok.groupby(["target_idx", "algorithm"], as_index=False)["final_fsc_ratio"].mean()
        g = g.merge(r, on=["target_idx", "algorithm"], how="left")
    else:
        g["final_fsc_ratio"] = g["final_fsc"] / 500.0
    return g


def complete_targets(df: pd.DataFrame) -> list[int]:
    ok = df[df["status"] == "ok"]
    counts = ok.groupby(["target_idx", "algorithm"]).size().unstack(fill_value=0)
    for a in TRAIN_REPS:
        if a not in counts.columns:
            counts[a] = 0
    mask = (counts[TRAIN_REPS] >= REPS).all(axis=1)
    return sorted(int(i) for i in counts.index[mask])


def lex_label(sub: pd.DataFrame) -> str:
    rows = []
    for algo, fam in ALGO_TO_FAMILY.items():
        s = sub[sub["algorithm"] == algo]
        if s.empty:
            rows.append((fam, -1.0, -1.0, -1.0))
            continue
        r = s.iloc[0]
        ratio = float(r["final_fsc_ratio"]) if np.isfinite(r["final_fsc_ratio"]) else 0.0
        rows.append((fam, float(r["ever_hit"]), float(r["final_hit"]), ratio))
    best = max(rows, key=lambda t: (t[1], t[2], t[3]))
    tied = [t[0] for t in rows if (t[1], t[2], t[3]) == (best[1], best[2], best[3])]
    if "C_feasibility" in tied:
        return "C_feasibility"
    for fam in FAMILY_ORDER:
        if fam in tied:
            return fam
    return best[0]


def main():
    if not RAW.exists():
        print("NO_PARTIAL", flush=True)
        sys.exit(2)
    df = pd.read_csv(RAW)
    done = complete_targets(df)
    print(f"complete_targets={len(done)} min_required={MIN_COMPLETE}", flush=True)
    if len(done) < MIN_COMPLETE:
        payload = {"status": "wait", "n_complete": len(done), "min_complete": MIN_COMPLETE}
        OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        sys.exit(2)

    agg = aggregate(df)
    agg = agg[agg["target_idx"].isin(done)]
    labels = []
    for tid, sub in agg.groupby("target_idx"):
        labels.append({"target_idx": int(tid), "best_family": lex_label(sub)})
    lab = pd.DataFrame(labels)
    counts = lab["best_family"].value_counts().to_dict()
    print("label_counts", counts, flush=True)

    # collapse / rare class checks
    fracs = {k: v / len(lab) for k, v in counts.items()}
    n_classes = len(counts)
    majority = lab["best_family"].value_counts().idxmax()
    maj_acc = float((lab["best_family"] == majority).mean())

    fail_reasons = []
    if n_classes < 3:
        fail_reasons.append(f"too_few_classes={n_classes}")
    for fam, fr in fracs.items():
        if fr < MIN_CLASS_FRAC and fam != majority:
            # only warn for tiny non-majority; hard fail if majority > 0.85
            pass
    if maj_acc >= 0.85:
        fail_reasons.append(f"majority_collapse={maj_acc:.3f}")

    feats = pd.read_csv(FEAT)
    data = lab.merge(feats, on="target_idx", how="inner")
    keep = [
        c
        for c in [
            "m",
            "band_mean",
            "band_min",
            "rel_lo_mean",
            "rel_hi_mean",
            "rel_band_mean",
            "log_box_vol_proxy",
            "sigma_p50",
            "sigma_p10",
            "frac_zero_lo",
        ]
        if c in data.columns and data[c].std(ddof=0) > 1e-12
    ]
    X = data[keep]
    y = data["best_family"].to_numpy()
    # need >=2 classes for clf
    if len(set(y)) < 2:
        fail_reasons.append("single_class_labels")
        payload = {
            "status": "fail",
            "reasons": fail_reasons,
            "n_complete": len(done),
            "label_counts": counts,
            "majority_acc": maj_acc,
        }
        OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("GATE_FAIL", payload, flush=True)
        sys.exit(1)

    Z = StandardScaler().fit_transform(X)
    skf = StratifiedKFold(n_splits=min(5, min(pd.Series(y).value_counts())), shuffle=True, random_state=42)
    folds = []
    for tr, va in skf.split(Z, y):
        if len(set(y[tr])) < 2:
            continue
        clf = LogisticRegression(solver="lbfgs", max_iter=4000, C=1.0, random_state=42)
        clf.fit(Z[tr], y[tr])
        folds.append(float((clf.predict(Z[va]) == y[va]).mean()))
    cv_acc = float(np.mean(folds)) if folds else 0.0
    pp = cv_acc - maj_acc
    print(f"cv_acc={cv_acc:.3f} majority={maj_acc:.3f} pp={pp:+.3f}", flush=True)

    if pp < MIN_PP_OVER_MAJ:
        fail_reasons.append(f"cv_pp_below_gate={pp:.3f}<{MIN_PP_OVER_MAJ}")

    status = "fail" if fail_reasons else "pass"
    payload = {
        "status": status,
        "n_complete": len(done),
        "label_counts": counts,
        "fracs": fracs,
        "majority": majority,
        "majority_acc": maj_acc,
        "cv_acc": cv_acc,
        "pp_over_majority": pp,
        "min_pp_gate": MIN_PP_OVER_MAJ,
        "reasons": fail_reasons,
        "features": keep,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("GATE_", status.upper(), json.dumps(payload), flush=True)
    sys.exit(1 if status == "fail" else 0)


if __name__ == "__main__":
    main()
