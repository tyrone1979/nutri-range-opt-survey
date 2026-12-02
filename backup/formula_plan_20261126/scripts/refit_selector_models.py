#!/usr/bin/env python3
"""Refit family selector with stronger learners (train-CV only; holdout once).

Primary candidate set: XGBoost, RandomForest, balanced multinomial logistic.
Keeps original mnlogit as reference row. Does not recompute features/labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "formula"
FAMILY_ORDER = ["A_dominance", "B_reference", "C_feasibility", "D_constructive"]


def bootstrap_ci(y_true, y_pred, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    accs = [(y_true[ix] == y_pred[ix]).mean() for ix in (rng.integers(0, n, n) for _ in range(n_boot))]
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return float(np.mean(accs)), float(lo), float(hi)


def encode(y, labels):
    return np.array([labels.index(v) for v in y], dtype=np.int32)


def decode(codes, labels):
    return np.array([labels[int(c)] for c in codes])


def cv_accuracy(make_clf, X, y, y_code=None, encode_y=False, labels=None):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    target = y_code if encode_y else y
    scores = []
    for tr, va in skf.split(X, target):
        clf = make_clf()
        clf.fit(X[tr] if not hasattr(X, "iloc") else X.iloc[tr], target[tr])
        pred = clf.predict(X[va] if not hasattr(X, "iloc") else X.iloc[va])
        if encode_y:
            pred = decode(pred, labels)
            true = decode(target[va], labels)
        else:
            true = target[va]
        scores.append(accuracy_score(true, pred))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    summary = json.loads((OUT / "fit_summary.json").read_text(encoding="utf-8"))
    feats = summary["active_features"]
    train = pd.read_csv(OUT / "train_fit_labeled.csv")
    hold = pd.read_csv(OUT / "holdout_eval_labeled.csv")
    Xtr = train[feats]
    Xho = hold[feats]
    ytr = train["best_family"].to_numpy()
    yho = hold["best_family"].to_numpy()
    labels = sorted(set(ytr.tolist()), key=lambda c: FAMILY_ORDER.index(c))
    ytr_c = encode(ytr, labels)
    yho_c = encode(yho, labels)

    scaler = StandardScaler()
    Ztr = scaler.fit_transform(Xtr)
    Zho = scaler.transform(Xho)

    candidates = []

    # 1) reference: previous mnlogit C=1
    def make_mn():
        return LogisticRegression(solver="lbfgs", max_iter=4000, C=1.0, random_state=42)

    cv, sd = cv_accuracy(make_mn, Ztr, ytr)
    candidates.append({"id": "mnlogit_C1", "cv_acc": cv, "cv_std": sd, "kind": "linear"})

    # 2) balanced mnlogit — pick C by CV
    best_bal = None
    for C in [0.1, 0.3, 1.0, 3.0, 10.0]:
        def make(C=C):
            return LogisticRegression(
                solver="lbfgs", max_iter=4000, C=C, class_weight="balanced", random_state=42
            )
        cv, sd = cv_accuracy(make, Ztr, ytr)
        print(f"bal_mn C={C}: {cv:.3f}±{sd:.3f}", flush=True)
        if best_bal is None or cv > best_bal[0]:
            best_bal = (cv, sd, C)
    candidates.append(
        {
            "id": f"mnlogit_balanced_C{best_bal[2]}",
            "cv_acc": best_bal[0],
            "cv_std": best_bal[1],
            "kind": "linear",
            "C": best_bal[2],
        }
    )

    # 3) RandomForest grid
    best_rf = None
    for n_est, depth, cw in [
        (300, 4, None),
        (400, 6, None),
        (400, 6, "balanced"),
        (600, 8, "balanced_subsample"),
    ]:
        def make(n_est=n_est, depth=depth, cw=cw):
            return RandomForestClassifier(
                n_estimators=n_est,
                max_depth=depth,
                min_samples_leaf=3,
                class_weight=cw,
                random_state=42,
                n_jobs=4,
            )
        cv, sd = cv_accuracy(make, Xtr, ytr)
        print(f"RF n={n_est} d={depth} cw={cw}: {cv:.3f}±{sd:.3f}", flush=True)
        if best_rf is None or cv > best_rf[0]:
            best_rf = (cv, sd, n_est, depth, cw)
    candidates.append(
        {
            "id": f"rf_n{best_rf[2]}_d{best_rf[3]}_cw{best_rf[4]}",
            "cv_acc": best_rf[0],
            "cv_std": best_rf[1],
            "kind": "rf",
            "params": {"n_estimators": best_rf[2], "max_depth": best_rf[3], "class_weight": best_rf[4]},
        }
    )

    # 4) XGBoost grid
    best_xgb = None
    for n_est, depth, lr, spw in [
        (200, 3, 0.05, 1.0),
        (300, 4, 0.05, 1.0),
        (400, 5, 0.05, 1.0),
        (300, 4, 0.05, 2.0),
        (400, 5, 0.03, 3.0),
    ]:
        def make(n_est=n_est, depth=depth, lr=lr, spw=spw):
            return XGBClassifier(
                n_estimators=n_est,
                max_depth=depth,
                learning_rate=lr,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="multi:softprob",
                num_class=len(labels),
                eval_metric="mlogloss",
                scale_pos_weight=spw,  # mild; multiclass mostly ignores but kept for grid tag
                random_state=42,
                n_jobs=4,
            )
        cv, sd = cv_accuracy(make, Xtr, ytr_c, y_code=ytr_c, encode_y=True, labels=labels)
        print(f"XGB n={n_est} d={depth} lr={lr} spw={spw}: {cv:.3f}±{sd:.3f}", flush=True)
        if best_xgb is None or cv > best_xgb[0]:
            best_xgb = (cv, sd, n_est, depth, lr, spw)
    candidates.append(
        {
            "id": f"xgb_n{best_xgb[2]}_d{best_xgb[3]}_lr{best_xgb[4]}",
            "cv_acc": best_xgb[0],
            "cv_std": best_xgb[1],
            "kind": "xgb",
            "params": {
                "n_estimators": best_xgb[2],
                "max_depth": best_xgb[3],
                "learning_rate": best_xgb[4],
                "scale_pos_weight": best_xgb[5],
            },
        }
    )

    # Pick primary by train CV accuracy (trees preferred on ties via kind rank)
    kind_rank = {"xgb": 0, "rf": 1, "linear": 2}
    primary = max(candidates, key=lambda c: (c["cv_acc"], -kind_rank.get(c["kind"], 9)))
    print("PRIMARY by CV:", primary, flush=True)

    # Fit all final models for holdout table
    models = {}
    models["mnlogit_C1"] = make_mn().fit(Ztr, ytr)
    models[f"mnlogit_balanced_C{best_bal[2]}"] = LogisticRegression(
        solver="lbfgs", max_iter=4000, C=best_bal[2], class_weight="balanced", random_state=42
    ).fit(Ztr, ytr)
    models[candidates[-2]["id"]] = RandomForestClassifier(
        n_estimators=best_rf[2],
        max_depth=best_rf[3],
        min_samples_leaf=3,
        class_weight=best_rf[4],
        random_state=42,
        n_jobs=4,
    ).fit(Xtr, ytr)
    xgb = XGBClassifier(
        n_estimators=best_xgb[2],
        max_depth=best_xgb[3],
        learning_rate=best_xgb[4],
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=len(labels),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=4,
    ).fit(Xtr, ytr_c)
    models[candidates[-1]["id"]] = xgb

    # Baselines from previous fit
    base = json.loads((OUT / "baselines_fit.json").read_text(encoding="utf-8"))
    majority = base["majority"]
    best_rep = base["best_rep"]
    rule = base["rule_m_band"]

    def rule_pred(X):
        out = []
        for _, r in X.iterrows():
            if float(r["m"]) >= rule["m_star"]:
                out.append("A_dominance")
            elif float(r["rel_band_mean"]) <= rule["t_star"]:
                out.append("C_feasibility")
            elif float(r["rel_band_mean"]) >= rule["u_star"]:
                out.append("D_constructive")
            else:
                out.append("B_reference")
        return np.asarray(out)

    rows = []
    pred_tbl = hold[["target_idx", "best_family"]].copy()

    def add_row(name, pred, is_primary=False):
        acc = float(accuracy_score(yho, pred))
        bal = float(balanced_accuracy_score(yho, pred))
        mac = float(f1_score(yho, pred, average="macro", zero_division=0))
        boot, lo, hi = bootstrap_ci(yho, pred)
        rows.append(
            {
                "model": name,
                "primary": is_primary,
                "holdout_acc": acc,
                "holdout_balanced_acc": bal,
                "holdout_macro_f1": mac,
                "boot_mean": boot,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "n": int(len(yho)),
            }
        )
        pred_tbl[f"pred_{name}"] = pred
        print(
            f"holdout {name}: acc={acc:.3f} bal={bal:.3f} macF1={mac:.3f} CI=[{lo:.3f},{hi:.3f}]",
            flush=True,
        )
        print(pd.crosstab(yho, pred, rownames=["true"], colnames=["pred"]), flush=True)

    for name, clf in models.items():
        if name.startswith("mnlogit"):
            pred = clf.predict(Zho)
        elif name.startswith("xgb"):
            pred = decode(clf.predict(Xho), labels)
        else:
            pred = clf.predict(Xho)
        add_row(name, pred, is_primary=(name == primary["id"]))

    add_row("majority", np.full(len(yho), majority))
    add_row("best_rep", np.full(len(yho), best_rep))
    add_row("rule_m_band", rule_pred(hold))

    metrics = pd.DataFrame(rows).sort_values(["primary", "holdout_acc"], ascending=[False, False])
    metrics.to_csv(OUT / "holdout_metrics_refit.csv", index=False)
    pred_tbl.to_csv(OUT / "holdout_predictions_refit.csv", index=False)
    pd.DataFrame(candidates).to_csv(OUT / "selector_cv_candidates.csv", index=False)

    # Persist primary model
    primary_id = primary["id"]
    joblib.dump(
        {
            "model_id": primary_id,
            "kind": primary["kind"],
            "features": feats,
            "labels": labels,
            "scaler": scaler if primary["kind"] == "linear" else None,
            "model": models[primary_id],
        },
        OUT / "selector_primary.joblib",
    )

    payload = {
        "primary": primary,
        "candidates": candidates,
        "holdout_metrics": rows,
        "label_set": labels,
        "note": "Primary chosen by train CV only; holdout scored after selection.",
    }
    (OUT / "selector_refit_summary.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )

    # Update fit_summary pointer
    summary["primary_selector"] = primary
    summary["refit_holdout"] = rows
    (OUT / "fit_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("PRIMARY", primary_id, flush=True)


if __name__ == "__main__":
    main()
