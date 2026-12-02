#!/usr/bin/env python3
"""Re-label with lex=(ever,final) [no fsc], reuse features, refit mnlogit + baselines."""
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
sys.path.insert(0, str(ROOT / "scripts"))
from fit_family_formula import (  # noqa: E402
    FEATURE_NAMES,
    FAMILY_ORDER,
    accuracy,
    bootstrap_ci,
    fit_rule_m_band,
    labels_from_raw,
    predict_rule_m_band,
)

PREREG = ROOT / "results" / "prereg"
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "formula"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Relabeling with lex=(ever_hit, final_hit, final_fsc_ratio)...", flush=True)
    train_lab = labels_from_raw(RAW / "family_labels_train_fit.csv")
    hold_lab = labels_from_raw(RAW / "family_labels_holdout_eval.csv")
    print("train:", train_lab["best_family"].value_counts().to_dict(), flush=True)
    print("hold :", hold_lab["best_family"].value_counts().to_dict(), flush=True)

    feats = pd.read_csv(OUT / "instance_features.csv")
    train = train_lab.merge(feats, on="target_idx", how="inner")
    hold = hold_lab.merge(feats, on="target_idx", how="inner")
    train.to_csv(OUT / "train_fit_labeled.csv", index=False)
    hold.to_csv(OUT / "holdout_eval_labeled.csv", index=False)
    # archive previous-lex labels for comparison
    train_lab.to_csv(OUT / "train_fit_labels_lex_ever_final.csv", index=False)
    hold_lab.to_csv(OUT / "holdout_labels_lex_ever_final.csv", index=False)

    Xtr = train[FEATURE_NAMES]
    ytr = train["best_family"].to_numpy()
    Xho = hold[FEATURE_NAMES]
    yho = hold["best_family"].to_numpy()
    keep = [c for c in FEATURE_NAMES if Xtr[c].std(ddof=0) > 1e-12]
    dropped = [c for c in FEATURE_NAMES if c not in keep]
    print("active", keep, "dropped", dropped, flush=True)

    scaler = StandardScaler()
    Ztr = scaler.fit_transform(Xtr[keep])
    Zho = scaler.transform(Xho[keep])
    classes = sorted(set(ytr.tolist()), key=lambda c: FAMILY_ORDER.index(c))
    print("classes", classes, flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_C, best_cv = None, -1.0
    cv_rows = []
    for C in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
        folds = []
        for tr_i, va_i in skf.split(Ztr, ytr):
            clf = LogisticRegression(solver="lbfgs", max_iter=4000, C=C, random_state=42)
            clf.fit(Ztr[tr_i], ytr[tr_i])
            folds.append(accuracy(ytr[va_i], clf.predict(Ztr[va_i])))
        mean_cv = float(np.mean(folds))
        cv_rows.append({"C": C, "cv_acc": mean_cv, "cv_std": float(np.std(folds))})
        print(f"  C={C}: CV={mean_cv:.3f}±{np.std(folds):.3f}", flush=True)
        if mean_cv > best_cv:
            best_cv, best_C = mean_cv, C

    clf = LogisticRegression(solver="lbfgs", max_iter=4000, C=best_C, random_state=42)
    clf.fit(Ztr, ytr)
    pred_tr = clf.predict(Ztr)
    pred_ho = clf.predict(Zho)

    coef_df = pd.DataFrame(clf.coef_, index=list(clf.classes_), columns=keep)
    coef_df.insert(0, "intercept", clf.intercept_)
    coef_df.to_csv(OUT / "formula_coefficients.csv")
    (OUT / "formula_mnlogit.json").write_text(
        json.dumps(
            {
                "lex": ["ever_hit", "final_hit", "final_fsc_ratio"],
                "C": best_C,
                "cv_acc": best_cv,
                "classes": list(clf.classes_),
                "features": keep,
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
                "intercept": clf.intercept_.tolist(),
                "coef": clf.coef_.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(cv_rows).to_csv(OUT / "formula_cv_C.csv", index=False)

    majority = train["best_family"].value_counts().idxmax()
    fam_means = []
    for fam in FAMILY_ORDER:
        ratio = (
            float(train[f"{fam}_fsc_ratio"].mean())
            if f"{fam}_fsc_ratio" in train.columns
            else float(train[f"{fam}_fsc"].mean()) / 500.0
        )
        fam_means.append(
            (
                fam,
                float(train[f"{fam}_ever"].mean()),
                float(train[f"{fam}_final"].mean()),
                ratio,
                float(train[f"{fam}_fsc"].mean()),
            )
        )
    # best_rep: same lex as labels (ever, final, fsc_ratio)
    best_rep = max(fam_means, key=lambda t: (t[1], t[2], t[3]))[0]
    rule = fit_rule_m_band(Xtr, ytr, seed=42)
    baselines = {
        "majority": majority,
        "best_rep": best_rep,
        "rule_m_band": rule,
        "fam_means": [
            {"family": a, "ever": b, "final": c, "fsc_ratio": d, "fsc": e}
            for a, b, c, d, e in fam_means
        ],
        "lex": ["ever_hit", "final_hit", "final_fsc_ratio"],
    }
    (OUT / "baselines_fit.json").write_text(json.dumps(baselines, indent=2), encoding="utf-8")

    results = []
    for name, pred in [
        ("formula_mnlogit", pred_ho),
        ("majority", np.full(len(yho), majority)),
        ("best_rep", np.full(len(yho), best_rep)),
        ("rule_m_band", predict_rule_m_band(Xho, rule)),
    ]:
        acc = accuracy(yho, pred)
        boot, lo, hi = bootstrap_ci(yho, pred)
        results.append(
            {
                "model": name,
                "holdout_acc": acc,
                "boot_mean": boot,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "n": int(len(yho)),
            }
        )
        print(f"holdout {name}: {acc:.3f} CI=[{lo:.3f},{hi:.3f}]", flush=True)
        print(pd.crosstab(yho, pred, rownames=["true"], colnames=["pred"]), flush=True)

    results.append(
        {
            "model": "formula_mnlogit_train",
            "holdout_acc": accuracy(ytr, pred_tr),
            "boot_mean": None,
            "ci95_lo": None,
            "ci95_hi": None,
            "n": int(len(ytr)),
        }
    )
    pd.DataFrame(results).to_csv(OUT / "holdout_metrics.csv", index=False)
    pred_tbl = hold[["target_idx", "best_family"]].copy()
    pred_tbl["pred_formula"] = pred_ho
    pred_tbl["pred_majority"] = majority
    pred_tbl["pred_best_rep"] = best_rep
    pred_tbl["pred_rule_m_band"] = predict_rule_m_band(Xho, rule)
    pred_tbl.to_csv(OUT / "holdout_predictions.csv", index=False)

    summary = {
        "lex": ["ever_hit", "final_hit", "final_fsc_ratio"],
        "lex_note": "B1: third key is final_fsc_ratio (not raw fsc, not FFG)",
        "train_n": int(len(train)),
        "holdout_n": int(len(hold)),
        "train_label_counts": train["best_family"].value_counts().to_dict(),
        "holdout_label_counts": hold["best_family"].value_counts().to_dict(),
        "dropped_features": dropped,
        "active_features": keep,
        "best_C": best_C,
        "cv_acc": best_cv,
        "holdout_metrics": results,
        "baselines": baselines,
        "unfavorable_note": (
            "B_reference has zero wins under new lex"
            if "B_reference" not in classes
            else None
        ),
    }
    (OUT / "fit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2)[:1800], flush=True)


if __name__ == "__main__":
    main()
